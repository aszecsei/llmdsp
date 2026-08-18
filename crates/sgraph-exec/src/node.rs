//! The node model (section 4.3).
//!
//! A node declares ports, parameters, a contract, and a cost class, and
//! implements two lifecycle hooks: `apply` per evaluation, and `accept` per
//! committed token. Everything else section 4.3 lists as a hook -- `reset`,
//! `checkpoint`, `restore` -- is handled uniformly by the executor over
//! [`NodeState`], for the reasons in that module's docs.
//!
//! # Nodes are immutable
//!
//! `apply` takes `&self`. All mutable state reaches the node through
//! [`NodeCtx`], which addresses a slot in the request's state table. A node
//! instance is therefore shareable across requests and has nowhere to hide
//! per-request state -- section 6.5's rule enforced by the signature rather than
//! by review.
//!
//! # Departure from the plan sketch
//!
//! The plan put `contract()` and `cost_class()` on the trait. They live on
//! [`NodeDeclaration`] instead, as static per-type data. Two reasons: the Canvas
//! needs both before any instance exists, to draw a palette and estimate cost;
//! and one source of truth beats an accessor that could disagree with the
//! registry. Ports stay per-instance, because a variable fan-out node like
//! `Split` decides its out-degree from a construction parameter.

use std::any::Any;
use std::borrow::Cow;
use std::fmt;
use std::ops::{Deref, DerefMut};

use sgraph_format::{Arity, Range, SignalKind};

use crate::backend::Backend;
use crate::params::{ParamError, ParamSpec, ParamType, ParamValue, ParamValues};
use crate::path::InstancePath;
use crate::pool::SignalPool;
use crate::registry::{BuildError, NodeConfig};
use crate::rng::StreamRng;
use crate::signal::{Signal, TokenId};
use crate::state::NodeState;

// ---------------------------------------------------------------- contract

/// How much of a candidate set has to be in order, either as what a node needs
/// or as what a set is known to have (section 6.5).
///
/// The two readings are the same values, so one type serves both: a node
/// *requires* `Top(40)`, and a set that has been partially sorted *guarantees*
/// `Top(40)`. [`satisfies`](SortRequirement::satisfies) is what relates them.
///
/// Sizes are upper bounds, not exact values. A gate whose `k` is signal-driven
/// cannot know at load what it will ask for, so it declares the largest it
/// could ever need -- its parameter's range maximum. Sorting more than turned
/// out to be necessary is slow; sorting less is wrong.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortRequirement {
    /// Order is irrelevant. As a guarantee: nothing is known about the order.
    None,
    /// Every candidate in descending-logit order.
    Full,
    /// The `k` largest, in order, at the front. The remainder may be in any
    /// order -- which is the whole point, since a partial sort of 40 out of
    /// 128k is a different operation from a full one.
    Top(usize),
    /// The `k` smallest, in order. The mirror of [`Top`](SortRequirement::Top),
    /// for a gate that trims from the tail.
    Bottom(usize),
}

impl SortRequirement {
    /// Whether a set with `self` as its guarantee can be handed to a node
    /// requiring `needed` without sorting first.
    pub fn satisfies(self, needed: SortRequirement) -> bool {
        match (self, needed) {
            (_, SortRequirement::None) => true,
            (SortRequirement::Full, _) => true,
            (SortRequirement::Top(have), SortRequirement::Top(want)) => have >= want,
            (SortRequirement::Bottom(have), SortRequirement::Bottom(want)) => have >= want,
            _ => false,
        }
    }

    /// The weakest requirement satisfying both.
    ///
    /// This is what sizes one sort to serve a whole run of nodes: section 6.5
    /// asks for a partial sort sized to the largest downstream `min_keep`, and
    /// merging the demands along the chain is how that number is found. Needing
    /// both ends collapses to [`Full`](SortRequirement::Full), since no partial
    /// sort delivers both.
    pub fn merge(self, other: SortRequirement) -> SortRequirement {
        use SortRequirement::*;
        match (self, other) {
            (None, other) | (other, None) => other,
            (Full, _) | (_, Full) => Full,
            (Top(a), Top(b)) => Top(a.max(b)),
            (Bottom(a), Bottom(b)) => Bottom(a.max(b)),
            (Top(_), Bottom(_)) | (Bottom(_), Top(_)) => Full,
        }
    }

    pub fn is_none(self) -> bool {
        matches!(self, SortRequirement::None)
    }
}

/// What the scheduler needs to know about a node without running it
/// (section 4.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Contract {
    /// How much order the node needs to do its job. The executor inserts a sort
    /// where this demands one and elides it where a predecessor already
    /// established the invariant (section 6.5).
    ///
    /// A size here is the *upper bound*: what the node might ask for at its
    /// parameter's widest. See [`sort_param`](Contract::sort_param) for how an
    /// instance narrows it.
    pub sort: SortRequirement,

    /// The parameter that decides how much of the set this node really needs.
    ///
    /// Without this a gate is stuck declaring its range maximum, and `Top-K`
    /// with a range up to the vocabulary would demand what is effectively a
    /// full sort -- making the whole schedule moot for the most common gate.
    /// Where the parameter is bound to a *literal*, the load knows the answer
    /// exactly and narrows `sort` to it. Where it is bound to an argument or
    /// driven by an edge, the value is not known until the request or the
    /// token, so the declared bound stands and the sort is conservatively wide.
    pub sort_param: Option<&'static str>,

    /// Whether a sorted candidate set is *still* sorted after this node runs.
    ///
    /// Not the same as "sort-stable" in the usual sense; this is about whether
    /// the node can reorder at all. `Temperature` scales every logit by the same
    /// positive factor, so the biggest stays the biggest -- true. `Apply` adds a
    /// different number to each, so a candidate can overtake -- false.
    ///
    /// **Declare `false` when unsure.** A node wrongly claiming to preserve
    /// order makes the executor skip a sort that was needed, and the node
    /// downstream then reads a set that merely looks ordered. That is a wrong
    /// distribution with no error anywhere. A wrongly conservative node only
    /// costs a sort.
    pub preserves_sorting: bool,

    /// After this node runs, `p` still sums to 1 across the candidate set --
    /// so a downstream node that needs normalization does not force a second
    /// pass.
    pub preserves_normalization: bool,

    /// The node keeps state between evaluations, so it participates in
    /// checkpoint, restore, and reset. Cross-checked against `init_state` when
    /// the node is registered in a request.
    pub is_stateful: bool,

    /// The node's outputs are computed from state alone, so its inputs impose
    /// no ordering within an evaluation.
    ///
    /// The token loop belongs to the executor, not to the graph: a graph is
    /// evaluated once per token and the harness runs it again for the next one.
    /// So an edge that appears to close a loop does not close one *within* an
    /// evaluation -- it carries a value from this token to the next, through
    /// state. A controller reads the surprisal of the token just drawn and
    /// steers the gate for the token after it, which is exactly what Mirostat
    /// does.
    ///
    /// Declaring this is what lets scheduling see that. A delay node's incoming
    /// edges are still type-checked and still have to be connected (D11); they
    /// simply do not say "run after". Without it the graph is a cycle and will
    /// not load, however sound the loop.
    ///
    /// Two obligations come with it. The node must genuinely not read its
    /// inputs when computing an output -- a `kp` term acting on the *current*
    /// error would make the declaration a lie, so a delay controller acts on
    /// the last one. And every input must be `scalar` or `bool`, checked at
    /// load, because the executor supplies zero on the first evaluation and
    /// there is no zero for a candidate set.
    pub is_delay: bool,

    /// The node draws randomness, so it is allocated an RNG stream and its
    /// stream position is checkpointed.
    ///
    /// Declared rather than inferred because two load-time checks need the
    /// answer before anything runs: whether a checkpoint must carry a position
    /// for this slot, and whether duplicating a subgraph without a
    /// `stream_salt` is a correlation worth rejecting (section 4.6) or a
    /// harmless copy of deterministic nodes.
    pub is_stochastic: bool,
}

impl Contract {
    /// Pointwise, order-independent, stateless, deterministic: the common case.
    ///
    /// Note `preserves_sorting: false`. The safe answer is the default, so a
    /// node that does preserve order has to say so deliberately.
    pub const PURE: Self = Self {
        sort: SortRequirement::None,
        sort_param: None,
        preserves_sorting: false,
        preserves_normalization: false,
        is_stateful: false,
        is_delay: false,
        is_stochastic: false,
    };
}

/// What a node costs, in the units section 5.1's meter reports.
///
/// Ordered by asymptotic weight at a large vocabulary: pointwise work, then a
/// full candidate-array copy, then a comparison sort, then a forward pass. The
/// ordering is what lets the scheduler take a max over a subgraph; turning these
/// into the scalar that `limits.max_cost_per_request` compares against is step
/// 4's problem and needs measurement, not a guessed weight table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CostClass {
    /// Pointwise over the candidate set. No allocation.
    Free,
    /// Allocates and fills a candidate set. Every one of these is a `Split`
    /// (section 4.2), which is why the fan-out is explicit in the graph.
    Copy,
    /// Orders the candidate set, for its own reasons rather than because the
    /// executor inserted one. Sorts the executor inserts are counted from the
    /// schedule, not from this.
    Sort,
    /// Triggers a forward pass on a scratch sequence (section 4.4).
    Decode,
}

// ------------------------------------------------------------------- ports

/// What a node does to the buffer arriving at an input port (section 4.2).
///
/// Only consulted for `dist`, where the buffer is expensive and mutable. A
/// candidate set admits one writer and any number of readers -- so a probe can
/// tap the path without forcing a full copy, while anything that changes the
/// set still has to be the only one doing so.
///
/// [`Mutates`](PortAccess::Mutates) is the default, and deliberately the unsafe
/// direction to get wrong in only one way: a node wrongly declared a reader
/// could scribble on a set another node is about to read, and nothing would
/// notice. A node wrongly declared a writer only forces a `Split` that was not
/// strictly needed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PortAccess {
    /// May change the set. At most one per producing port.
    #[default]
    Mutates,
    /// Observes without changing. Scheduled before the writer, so it sees the
    /// set as its producer left it.
    Reads,
}

/// One typed port on a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PortSpec {
    pub name: &'static str,
    pub kind: SignalKind,
    /// Meaningful only for `token_seq` (section 4.2). Checked at load, so the
    /// Canvas can refuse to wire a multi-token proposal into a node that means
    /// "the token".
    pub arity: Arity,

    /// What this node does to the buffer arriving here. Meaningful only for an
    /// input port carrying a `dist`.
    pub access: PortAccess,

    pub description: &'static str,
}

impl PortSpec {
    pub const fn new(name: &'static str, kind: SignalKind, description: &'static str) -> Self {
        Self {
            name,
            kind,
            arity: Arity::Any,
            access: PortAccess::Mutates,
            description,
        }
    }

    /// An input that observes without changing, so it does not need a `Split`
    /// of its own. Probes are the motivating case: tapping a candidate set to
    /// measure it should not cost a full copy.
    pub const fn reads(name: &'static str, kind: SignalKind, description: &'static str) -> Self {
        Self {
            name,
            kind,
            arity: Arity::Any,
            access: PortAccess::Reads,
            description,
        }
    }

    pub const fn exactly_one(name: &'static str, description: &'static str) -> Self {
        Self {
            name,
            kind: SignalKind::TokenSeq,
            arity: Arity::ExactlyOne,
            access: PortAccess::Mutates,
            description,
        }
    }
}

/// A node instance's ports.
///
/// `Cow` because most nodes have a fixed, `'static` port list, while a fan-out
/// node's out-degree comes from a construction parameter and has to be built.
/// The common case still costs no allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ports {
    inputs: Cow<'static, [PortSpec]>,
    outputs: Cow<'static, [PortSpec]>,
}

impl Ports {
    pub const fn fixed(inputs: &'static [PortSpec], outputs: &'static [PortSpec]) -> Self {
        Self {
            inputs: Cow::Borrowed(inputs),
            outputs: Cow::Borrowed(outputs),
        }
    }

    pub fn new(
        inputs: impl Into<Cow<'static, [PortSpec]>>,
        outputs: impl Into<Cow<'static, [PortSpec]>>,
    ) -> Self {
        Self {
            inputs: inputs.into(),
            outputs: outputs.into(),
        }
    }

    pub fn inputs(&self) -> &[PortSpec] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[PortSpec] {
        &self.outputs
    }

    pub fn input(&self, name: &str) -> Option<&PortSpec> {
        self.inputs.iter().find(|port| port.name == name)
    }

    pub fn output(&self, name: &str) -> Option<&PortSpec> {
        self.outputs.iter().find(|port| port.name == name)
    }

    /// Internal consistency of a node's own port list.
    ///
    /// Panics rather than erroring: these are assertions about code we wrote,
    /// discovered when a node type is registered or instantiated, not anything
    /// a workflow author can provoke.
    #[track_caller]
    pub fn validate(&self, type_name: &str) {
        check_port_names(type_name, "input", &self.inputs);
        check_port_names(type_name, "output", &self.outputs);
    }
}

#[track_caller]
fn check_port_names(type_name: &str, direction: &str, ports: &[PortSpec]) {
    for (index, port) in ports.iter().enumerate() {
        assert!(
            !port.name.is_empty(),
            "node type {type_name} has an unnamed {direction} port"
        );
        assert!(
            port.arity == Arity::Any || port.kind.has_arity(),
            "node type {type_name} declares an arity on {direction} port {:?}, which is a {:?}; \
             only token_seq ports carry one",
            port.name,
            port.kind
        );
        assert!(
            !ports[..index]
                .iter()
                .any(|earlier| earlier.name == port.name),
            "node type {type_name} declares two {direction} ports named {:?}",
            port.name
        );
    }
}

/// What a node type means to *load-time validation*, as opposed to what it
/// computes (section 4.6).
///
/// Most nodes are [`Ordinary`](NodeRole::Ordinary) and the validator treats
/// them uniformly. Three are structural: root conformance is stated in terms of
/// them, and a validator that matched on type names instead would be a set of
/// magic strings that no test node could ever stand in for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeRole {
    Ordinary,

    /// Obtains a distribution from a bound context. Root conformance requires
    /// at least one.
    LogitsSource,

    /// Surfaces a declared workflow input as a signal. Absent from root
    /// workflows, which declare no inputs.
    Input,

    /// Binds an internal signal to a declared workflow output. One per entry in
    /// `outputs`; in a root-conforming workflow the single one carries the
    /// `token_seq` the executor commits.
    Output,
}

// ------------------------------------------------------------- declaration

/// Builds a node instance from its resolved structural configuration.
pub type NodeFactory = fn(&NodeConfig<'_>) -> Result<Box<dyn Node>, BuildError>;

/// Everything static about a node *type*: what the registry holds and what the
/// Canvas draws from.
pub struct NodeDeclaration {
    /// As written in a workflow's `type` field, e.g. `"Temperature"`.
    pub type_name: &'static str,
    pub summary: &'static str,
    pub role: NodeRole,
    pub contract: Contract,
    pub cost_class: CostClass,
    pub params: &'static [ParamSpec],
    pub factory: NodeFactory,
}

/// Omits the factory pointer, which prints as an address and tells a reader
/// nothing a failing assertion needs.
impl fmt::Debug for NodeDeclaration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NodeDeclaration")
            .field("type_name", &self.type_name)
            .field("role", &self.role)
            .field("contract", &self.contract)
            .field("cost_class", &self.cost_class)
            .field("params", &self.params)
            .finish_non_exhaustive()
    }
}

impl NodeDeclaration {
    pub fn param(&self, name: &str) -> Option<&'static ParamSpec> {
        self.params.iter().find(|spec| spec.name == name)
    }

    /// Dynamic parameters, in declaration order. These are the ones an edge may
    /// drive and the ones that appear in [`ParamValues`].
    pub fn dynamic_params(&self) -> impl Iterator<Item = &'static ParamSpec> {
        self.params.iter().filter(|spec| spec.ty.is_dynamic())
    }

    /// Every declared parameter name, for a diagnostic that shows what was
    /// available instead of only what was wrong.
    pub fn param_names(&self) -> String {
        let names: Vec<&str> = self.params.iter().map(|spec| spec.name).collect();
        if names.is_empty() {
            "(none)".to_string()
        } else {
            names.join(", ")
        }
    }

    /// Internal consistency of a declaration. Panics for the same reason
    /// [`Ports::validate`] does.
    #[track_caller]
    pub fn validate(&self) {
        assert!(
            !self.type_name.is_empty(),
            "a node declaration has an empty type name"
        );

        for (index, spec) in self.params.iter().enumerate() {
            let type_name = self.type_name;
            assert!(
                !spec.name.is_empty(),
                "node type {type_name} has an unnamed parameter"
            );
            assert!(
                !self.params[..index]
                    .iter()
                    .any(|earlier| earlier.name == spec.name),
                "node type {type_name} declares two parameters named {:?}",
                spec.name
            );

            // A default outside its own range is unreachable by construction:
            // resolution validates every value against the range, so the node
            // could never run unbound.
            match spec.ty {
                ParamType::Float { default, range } => {
                    check_default_in_range(type_name, spec.name, default, range)
                }
                ParamType::Int { default, range } => {
                    check_default_in_range(type_name, spec.name, default as f64, range)
                }
                // A reference or a map declares no default and no range:
                // what it may carry comes from the workflow, not from here.
                ParamType::Bool { .. } | ParamType::Reference { .. } | ParamType::TokenMap => {}
                ParamType::Choice { default, variants } => {
                    assert!(
                        !variants.is_empty(),
                        "node type {type_name} parameter {:?} is a choice with no variants",
                        spec.name
                    );
                    assert!(
                        variants.contains(&default),
                        "node type {type_name} parameter {:?} defaults to {default:?}, which is \
                         not one of its variants {variants:?}",
                        spec.name
                    );
                }
            }
        }
    }
}

#[track_caller]
fn check_default_in_range(type_name: &str, param: &str, default: f64, range: Range) {
    assert!(
        range.min <= range.max,
        "node type {type_name} parameter {param:?} declares an empty range [{}, {}]",
        range.min,
        range.max
    );
    assert!(
        range.contains(default),
        "node type {type_name} parameter {param:?} defaults to {default}, outside its own range \
         [{}, {}]",
        range.min,
        range.max
    );
}

// -------------------------------------------------------------------- node

pub trait Node: Send + Sync {
    fn declaration(&self) -> &'static NodeDeclaration;

    /// This instance's ports. Fixed for most node types; derived from a
    /// construction parameter for a variable fan-out.
    fn ports(&self) -> &Ports;

    /// The node's state as constructed. Must be `Some` exactly when the
    /// declaration's contract says `is_stateful`; the request state table
    /// asserts that.
    fn init_state(&self) -> Option<Box<dyn NodeState>> {
        None
    }

    /// One evaluation. Reads `inputs` positionally in declared port order and
    /// emits one signal per declared output port, in order.
    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError>;

    /// One committed token, in order (section 4.3). The executor drives the
    /// fold; a node may assume it is called once per token and never on a
    /// speculative sample.
    fn accept(&self, ctx: &mut NodeCtx<'_>, token: TokenId) {
        let _ = (ctx, token);
    }
}

// ----------------------------------------------------------------- context

/// A node's handle on its own mutable state during one hook call.
///
/// Available to both `apply` and `accept`. Parameters are not, because commit is
/// not an evaluation -- see [`EvalCtx`].
pub struct NodeCtx<'a> {
    path: &'a InstancePath,
    node_type: &'static str,
    state: Option<&'a mut dyn NodeState>,
    rng: Option<&'a mut StreamRng>,
}

impl<'a> NodeCtx<'a> {
    pub fn new(
        path: &'a InstancePath,
        node_type: &'static str,
        state: Option<&'a mut dyn NodeState>,
        rng: Option<&'a mut StreamRng>,
    ) -> Self {
        Self {
            path,
            node_type,
            state,
            rng,
        }
    }

    pub fn path(&self) -> &InstancePath {
        self.path
    }

    pub fn node_type(&self) -> &'static str {
        self.node_type
    }

    #[track_caller]
    pub fn state<T: Any>(&self) -> &T {
        crate::state::downcast(self.state_slot())
    }

    #[track_caller]
    pub fn state_mut<T: Any>(&mut self) -> &mut T {
        let node_type = self.node_type;
        let slot = self
            .state
            .as_deref_mut()
            .unwrap_or_else(|| stateless(node_type));
        crate::state::downcast_mut(slot)
    }

    /// This instance's random stream (section 6.5).
    ///
    /// Panics for a node whose contract does not declare `is_stochastic`: no
    /// stream was derived for it, and silently deriving one on demand would
    /// make a checkpoint that omits its position wrong.
    #[track_caller]
    pub fn rng(&mut self) -> &mut StreamRng {
        let node_type = self.node_type;
        self.rng
            .as_deref_mut()
            .unwrap_or_else(|| deterministic(node_type))
    }

    /// Tags a parameter rejection with the node that produced it.
    pub fn param_error(&self, param: &'static str, source: ParamError) -> EvalError {
        EvalError::Param {
            path: self.path.clone(),
            node_type: self.node_type,
            param,
            source,
        }
    }

    /// A node that thresholds on probability mass was handed logits.
    pub fn not_normalized(&self) -> EvalError {
        EvalError::NotNormalized {
            path: self.path.clone(),
            node_type: self.node_type,
        }
    }

    /// Section 4.3's `on_empty: error` outcome: a field or mask emptied a
    /// candidate set that a later node still has to sample from.
    pub fn empty_distribution(&self, cause: &'static str) -> EvalError {
        EvalError::EmptyDistribution {
            path: self.path.clone(),
            node_type: self.node_type,
            cause,
        }
    }

    #[track_caller]
    fn state_slot(&self) -> &dyn NodeState {
        self.state
            .as_deref()
            .unwrap_or_else(|| stateless(self.node_type))
    }
}

#[cold]
#[track_caller]
fn deterministic(node_type: &str) -> ! {
    panic!(
        "node type {node_type} drew from its RNG stream, but its contract declares \
         is_stochastic = false, so no stream was derived for it"
    )
}

#[cold]
#[track_caller]
fn stateless(node_type: &str) -> ! {
    panic!(
        "node type {node_type} read its state, but its contract declares is_stateful = false so \
         no state slot was allocated"
    )
}

/// [`NodeCtx`] plus what only an evaluation has: resolved parameter values and
/// the backend.
///
/// Derefs to `NodeCtx`, so `apply` reaches state and RNG the same way `accept`
/// does while the extra capability stays visible in the signature. Neither
/// parameters nor the backend appear in `accept`, and for the same reason:
/// commit is not an evaluation, so there is no distribution to read and no
/// defined value for a signal-driven parameter.
pub struct EvalCtx<'a> {
    node: NodeCtx<'a>,
    params: ParamValues<'a>,
    backend: &'a mut dyn Backend,
}

impl<'a> EvalCtx<'a> {
    pub fn new(node: NodeCtx<'a>, params: &'a [ParamValue], backend: &'a mut dyn Backend) -> Self {
        Self {
            node,
            params: ParamValues::new(params),
            backend,
        }
    }

    pub fn params(&self) -> ParamValues<'a> {
        self.params
    }

    /// The backend this request runs against.
    ///
    /// A source reads the row the executor already decoded; `Decode` at M5 runs
    /// its own pass on a forked sequence. Section 7 puts both above the sampler
    /// layer, which is why they reach a node through here rather than through
    /// anything the backend's own chain provides.
    pub fn backend(&mut self) -> &mut dyn Backend {
        self.backend
    }
}

impl<'a> Deref for EvalCtx<'a> {
    type Target = NodeCtx<'a>;

    fn deref(&self) -> &Self::Target {
        &self.node
    }
}

impl DerefMut for EvalCtx<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.node
    }
}

// ----------------------------------------------------------------- outputs

/// Where a node writes its results.
///
/// Emission is positional and checked against the declared port kind on the
/// spot. A node that emits the wrong type would otherwise be caught downstream
/// by [`Signal::expect_dist`](crate::Signal::expect_dist) and friends, naming
/// the innocent consumer instead of the node at fault.
pub struct Outputs<'a> {
    path: &'a InstancePath,
    node_type: &'static str,
    specs: &'a [PortSpec],
    buf: &'a mut Vec<Signal>,
}

impl<'a> Outputs<'a> {
    pub fn new(
        path: &'a InstancePath,
        node_type: &'static str,
        specs: &'a [PortSpec],
        buf: &'a mut Vec<Signal>,
    ) -> Self {
        buf.clear();
        Self {
            path,
            node_type,
            specs,
            buf,
        }
    }

    #[track_caller]
    pub fn emit(&mut self, signal: Signal) {
        let index = self.buf.len();
        let spec = self.specs.get(index).unwrap_or_else(|| {
            panic!(
                "node {} ({}) emitted {} signals but declares {} output ports",
                self.path,
                self.node_type,
                index + 1,
                self.specs.len()
            )
        });
        assert_eq!(
            signal.kind(),
            spec.kind,
            "node {} ({}) emitted a {:?} on output port {:?}, which is declared {:?}",
            self.path,
            self.node_type,
            signal.kind(),
            spec.name,
            spec.kind
        );
        self.buf.push(signal);
    }

    pub fn emitted(&self) -> usize {
        self.buf.len()
    }

    pub fn expected(&self) -> usize {
        self.specs.len()
    }
}

// ------------------------------------------------------------------ errors

/// A failure during one graph evaluation.
///
/// Distinct from load-time [`BuildError`]: these are conditions a valid workflow
/// can still hit at request time, and they carry the instance path because a
/// graph may hold several instances of the same node type.
#[derive(Debug, Clone, thiserror::Error, PartialEq)]
pub enum EvalError {
    #[error("node {path} ({node_type}): parameter {param:?} {source}")]
    Param {
        path: InstancePath,
        node_type: &'static str,
        param: &'static str,
        #[source]
        source: ParamError,
    },

    #[error(
        "node {path} ({node_type}) needs probabilities, and the candidate set carries only \
         logits. Put a Softmax between them: where it runs changes the answer, so the executor \
         will not insert one for you."
    )]
    NotNormalized {
        path: InstancePath,
        node_type: &'static str,
    },

    #[error(
        "node {path} ({node_type}): {cause} emptied the candidate set. Set this node's on_empty \
         parameter to \"ignore\" or \"keep_top_1\" if that is intended."
    )]
    EmptyDistribution {
        path: InstancePath,
        node_type: &'static str,
        cause: &'static str,
    },
}
