//! Node state, and the checkpoint/restore mechanism (sections 4.3, 6.5).
//!
//! # State is not in the node
//!
//! Node state lives in a request-scoped [`RequestState`] keyed by instance path,
//! never in node instances. Section 4.3 arrives at this from speculation --
//! evaluating against a hypothesized prefix has to be rolled back afterward --
//! and D1 observes it is also the shape batching would later need. The practical
//! consequence is that a `Node` is `&self` everywhere: one instance can serve
//! many requests, and a node author has nowhere to stash a mutable field even by
//! accident.
//!
//! # No node implements checkpoint or restore
//!
//! The plan sketched `checkpoint`/`restore` as methods on `Node`. They are not,
//! deliberately. Section 9 rates *"`accept`-on-commit vs. speculative sampling
//! produces subtle state corruption"* a High risk, and per-node snapshot code is
//! precisely where that corruption would come from -- a field added to a state
//! struct and forgotten in its snapshot is invisible until a speculation is
//! discarded and the trajectory quietly diverges.
//!
//! So [`NodeState`] is a blanket impl over `Clone + PartialEq`: snapshotting is
//! `clone`, restoring is `clone_from`, and there is no per-node code to get
//! wrong. This is the same argument section 4.6 makes for commit being an
//! executor responsibility -- make the rule structural rather than something a
//! node could break. The property test in step 10.2 then exercises one
//! mechanism instead of N implementations.
//!
//! A node needing a cheaper snapshot than a deep clone -- a grammar parser stack
//! at M4, say -- gets it by making its state type's `Clone` cheap (an `Rc` and
//! copy-on-write), not by overriding a hook. That escape hatch is fully general,
//! which is why closing the trait costs nothing.

use std::any::{Any, type_name};
use std::collections::HashMap;
use std::fmt::{self, Debug};

use crate::backend::Backend;
use crate::node::{EvalCtx, EvalError, Node, NodeCtx, Outputs};
use crate::params::ParamValue;
use crate::path::InstancePath;
use crate::pool::SignalPool;
use crate::rng::{StreamPosition, StreamRng};
use crate::signal::{Signal, TokenId};
use crate::stream_key::StreamKey;

// -------------------------------------------------------------- node state

/// Whatever a stateful node needs to remember between evaluations.
///
/// Never implemented by hand: the blanket impl below covers every
/// `Clone + PartialEq + Debug + Send + 'static` type, which is every reasonable
/// state struct. See the module docs for why the trait is closed in practice.
pub trait NodeState: Any + Debug + Send {
    fn as_any(&self) -> &dyn Any;

    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// A detached copy, for a checkpoint.
    fn snapshot(&self) -> Box<dyn NodeState>;

    /// Overwrites `self` from a snapshot taken of the same type. Reuses `self`'s
    /// allocations, because restore runs on the speculation path once per
    /// discarded branch.
    fn restore_from(&mut self, source: &dyn NodeState);

    /// Type-erased equality. Exists for step 10.2's property test, which asserts
    /// `checkpoint -> ops -> restore` is a no-op and therefore has to compare
    /// two snapshots without knowing their type.
    fn state_eq(&self, other: &dyn NodeState) -> bool;
}

impl<T: Any + Clone + PartialEq + Debug + Send> NodeState for T {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn snapshot(&self) -> Box<dyn NodeState> {
        Box::new(self.clone())
    }

    fn restore_from(&mut self, source: &dyn NodeState) {
        self.clone_from(downcast::<T>(source));
    }

    fn state_eq(&self, other: &dyn NodeState) -> bool {
        other
            .as_any()
            .downcast_ref::<T>()
            .is_some_and(|other| self == other)
    }
}

/// Reads a state slot as the type its node expects.
///
/// Panics on a mismatch, which can only mean a slot index or an instance path
/// was crossed -- an executor bug, not anything a workflow can express.
#[track_caller]
pub(crate) fn downcast<T: Any>(state: &dyn NodeState) -> &T {
    state
        .as_any()
        .downcast_ref::<T>()
        .unwrap_or_else(|| mismatch::<T>(state))
}

#[track_caller]
pub(crate) fn downcast_mut<T: Any>(state: &mut dyn NodeState) -> &mut T {
    if state.as_any().downcast_ref::<T>().is_none() {
        mismatch::<T>(state);
    }
    state
        .as_any_mut()
        .downcast_mut::<T>()
        .expect("checked immediately above")
}

#[cold]
#[track_caller]
fn mismatch<T: Any>(state: &dyn NodeState) -> ! {
    panic!(
        "executor bug: node state is {state:?} but was accessed as {}. State slots are created \
         from the node that owns them, so a mismatch means a slot index or an instance path was \
         crossed.",
        type_name::<T>()
    )
}

// --------------------------------------------------------------- the slots

/// Position of a node in the request's state table. Assigned at load, in
/// scheduled order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeIndex(usize);

impl NodeIndex {
    pub fn get(self) -> usize {
        self.0
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum StateError {
    #[error(
        "two node instances share the path {path}; instance paths key node state and RNG \
         streams, so a collision would silently merge two nodes' state"
    )]
    DuplicatePath { path: InstancePath },
}

struct Slot {
    path: InstancePath,
    node_type: &'static str,
    /// `None` exactly when the node's contract declares it stateless.
    state: Option<Box<dyn NodeState>>,
    /// The state as constructed, kept so `reset` is the same operation as
    /// `restore` rather than a second code path that could disagree with it.
    initial: Option<Box<dyn NodeState>>,
    /// `None` exactly when the node's contract declares it deterministic.
    /// Keyed by [`StreamKey`], not by `path`, so that wrapping a region in a
    /// subgraph leaves the stream where it was (section 8).
    rng: Option<StreamRng>,
}

/// Everything one request mutates: node state and RNG streams.
///
/// The two are keyed differently, deliberately. State keys on instance path,
/// because it is rebuilt from scratch every request and structural position is
/// the right way to address it. Streams key on [`StreamKey`], because they must
/// survive an edit that moves a node -- section 8's refactor-safety criterion.
///
/// The node instances themselves are *not* here. They are immutable, shared, and
/// owned by the compiled graph; this table is what a request owns exclusively.
pub struct RequestState {
    seed: u64,
    slots: Vec<Slot>,
    by_path: HashMap<InstancePath, NodeIndex>,
}

impl RequestState {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            slots: Vec::new(),
            by_path: HashMap::new(),
        }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Registers a node instance, and derives its RNG stream if its contract
    /// declares one.
    ///
    /// Called once per inlined node at load. The returned index is how the
    /// scheduler addresses the slot thereafter; [`index_of`](Self::index_of)
    /// recovers it from a path for diagnostics and probe addressing.
    pub fn insert(
        &mut self,
        path: InstancePath,
        stream_key: &StreamKey,
        node: &dyn Node,
    ) -> Result<NodeIndex, StateError> {
        if self.by_path.contains_key(&path) {
            return Err(StateError::DuplicatePath { path });
        }

        let declaration = node.declaration();
        let state = node.init_state();
        assert_eq!(
            state.is_some(),
            declaration.contract.is_stateful,
            "node type {} declares is_stateful = {} but init_state returned {}. The contract \
             drives scheduling and checkpoint sizing, so the two must agree.",
            declaration.type_name,
            declaration.contract.is_stateful,
            if state.is_some() { "state" } else { "none" }
        );

        let index = NodeIndex(self.slots.len());
        self.slots.push(Slot {
            rng: declaration
                .contract
                .is_stochastic
                .then(|| StreamRng::derive(self.seed, stream_key)),
            initial: state.as_ref().map(|s| s.snapshot()),
            state,
            node_type: declaration.type_name,
            path: path.clone(),
        });
        self.by_path.insert(path, index);
        Ok(index)
    }

    pub fn index_of(&self, path: &InstancePath) -> Option<NodeIndex> {
        self.by_path.get(path).copied()
    }

    pub fn path_of(&self, index: NodeIndex) -> &InstancePath {
        &self.slots[index.0].path
    }

    /// Request start (section 6.5). Every node returns to its constructed state
    /// and every stream to word zero.
    pub fn reset(&mut self) {
        for slot in &mut self.slots {
            match (&mut slot.state, &slot.initial) {
                (Some(state), Some(initial)) => state.restore_from(initial.as_ref()),
                (None, None) => {}
                _ => unreachable!("a slot's state and its initial snapshot are created together"),
            }
            if let Some(rng) = &mut slot.rng {
                rng.rewind();
            }
        }
    }

    // -------------------------------------------------------- checkpointing

    /// Snapshots every node's state and stream position.
    ///
    /// Taken before a speculative branch runs and restored when it is discarded
    /// (section 6.5). Allocates one box per stateful node; if speculation
    /// profiling ever shows that matters, the fix is a `capture_into` that
    /// reuses an existing checkpoint's boxes, not a per-node hook.
    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            slots: self
                .slots
                .iter()
                .map(|slot| SlotSnapshot {
                    state: slot.state.as_ref().map(|s| s.snapshot()),
                    position: slot.rng.as_ref().map(StreamRng::position),
                })
                .collect(),
        }
    }

    #[track_caller]
    pub fn restore(&mut self, checkpoint: &Checkpoint) {
        assert_eq!(
            self.slots.len(),
            checkpoint.slots.len(),
            "checkpoint covers {} nodes but the request has {}; a checkpoint is only valid for \
             the graph it was taken from",
            checkpoint.slots.len(),
            self.slots.len()
        );

        for (slot, snapshot) in self.slots.iter_mut().zip(&checkpoint.slots) {
            if let (Some(state), Some(source)) = (&mut slot.state, &snapshot.state) {
                state.restore_from(source.as_ref());
            }
            if let (Some(rng), Some(position)) = (&mut slot.rng, snapshot.position) {
                rng.seek(position);
            }
        }
    }

    // ----------------------------------------------------------- evaluation

    /// Runs one node's `apply`, holding the executor's side of the contract.
    ///
    /// Two invariants are enforced here rather than trusted to nodes: input
    /// arity matches the node's declared ports, and *every* output port is
    /// written on every evaluation. The second is D11 -- there is no absent
    /// signal, so a node that emits nothing for a port is a bug that would
    /// otherwise surface as a stale handle much later.
    #[track_caller]
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &mut self,
        index: NodeIndex,
        node: &dyn Node,
        pool: &mut SignalPool,
        backend: &mut dyn Backend,
        inputs: &[Signal],
        params: &[ParamValue],
        outputs: &mut Vec<Signal>,
    ) -> Result<(), EvalError> {
        let ports = node.ports();
        let slot = Self::slot(&mut self.slots, index, node);
        assert_eq!(
            inputs.len(),
            ports.inputs().len(),
            "node {} ({}) declares {} input ports but was given {} signals",
            slot.path,
            slot.node_type,
            ports.inputs().len(),
            inputs.len()
        );

        outputs.clear();
        let mut ctx = EvalCtx::new(
            NodeCtx::new(
                &slot.path,
                slot.node_type,
                slot.state.as_deref_mut(),
                slot.rng.as_mut(),
            ),
            params,
            backend,
        );
        let mut sink = Outputs::new(&slot.path, slot.node_type, ports.outputs(), outputs);
        node.apply(&mut ctx, pool, inputs, &mut sink)?;

        assert_eq!(
            outputs.len(),
            ports.outputs().len(),
            "node {} ({}) declares {} output ports but emitted {} signals; every edge carries a \
             value on every evaluation (D11)",
            slot.path,
            slot.node_type,
            ports.outputs().len(),
            outputs.len()
        );
        Ok(())
    }

    /// Fires `accept` over a committed chunk as a **sequential fold**, one token
    /// at a time and in order (section 4.3).
    ///
    /// The loop lives here, not in the node, for the same reason commit does:
    /// `GrammarMask` must advance its parser one token at a time and
    /// `PenaltyField` needs each token individually, and a node handed the whole
    /// chunk could quietly process it out of order. A node implementing `accept`
    /// may assume it is called once per token, in order, and it is the executor
    /// that guarantees it.
    ///
    /// Parameters are deliberately unavailable here: commit is not an
    /// evaluation, so a signal-driven parameter has no defined value at this
    /// point.
    #[track_caller]
    pub fn accept(&mut self, index: NodeIndex, node: &dyn Node, tokens: &[TokenId]) {
        let slot = Self::slot(&mut self.slots, index, node);
        let mut ctx = NodeCtx::new(
            &slot.path,
            slot.node_type,
            slot.state.as_deref_mut(),
            slot.rng.as_mut(),
        );
        for &token in tokens {
            node.accept(&mut ctx, token);
        }
    }

    #[track_caller]
    fn slot<'a>(slots: &'a mut [Slot], index: NodeIndex, node: &dyn Node) -> &'a mut Slot {
        let slot = &mut slots[index.get()];
        let expected = node.declaration().type_name;
        assert_eq!(
            slot.node_type,
            expected,
            "slot {} holds state for a {} node but was addressed with a {} node",
            index.get(),
            slot.node_type,
            expected
        );
        slot
    }
}

// --------------------------------------------------------------- checkpoint

struct SlotSnapshot {
    state: Option<Box<dyn NodeState>>,
    position: Option<StreamPosition>,
}

/// A rollback point for the whole graph: every node's state and every stream
/// position (section 6.5).
pub struct Checkpoint {
    slots: Vec<SlotSnapshot>,
}

impl Checkpoint {
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

/// Structural equality over the whole snapshot. This is what step 10.2's
/// property test asserts: take a checkpoint, run arbitrary operations, restore,
/// take another, and the two must compare equal.
impl PartialEq for Checkpoint {
    fn eq(&self, other: &Self) -> bool {
        self.slots.len() == other.slots.len()
            && self.slots.iter().zip(&other.slots).all(|(a, b)| {
                a.position == b.position
                    && match (&a.state, &b.state) {
                        (Some(a), Some(b)) => a.state_eq(b.as_ref()),
                        (None, None) => true,
                        _ => false,
                    }
            })
    }
}

impl Debug for Checkpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Checkpoint")
            .field("nodes", &self.slots.len())
            .finish()
    }
}
