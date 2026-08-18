//! State, checkpoint/restore, and `accept`-as-fold (sections 4.3, 6.5).
//!
//! Section 9 rates *"`accept`-on-commit vs. speculative sampling produces
//! subtle state corruption"* a High risk and names a property test as the
//! mitigation. Step 10.2 owns the full version, run over every node in the
//! palette; what is tested here is the mechanism those nodes will share, which
//! is where a defect would actually live -- no node implements snapshotting.

mod common;

use common::{COUNTER, CounterState, backend, registry};
use proptest::prelude::*;
use sgraph_exec::{
    InstancePath, Node, NodeIndex, NodeState, RequestState, Signal, SignalPool, StateError, TokenId,
};

const N_VOCAB: usize = 32;

fn path(id: &str) -> InstancePath {
    InstancePath::root(id).expect("a plain id is a valid path")
}

/// A request holding one `TestCounter` and one `TestRoll`: one node with state,
/// one with a stream, which between them cover everything a checkpoint carries.
struct Fixture {
    state: RequestState,
    pool: SignalPool,
    counter: (NodeIndex, Box<dyn Node>),
    roll: (NodeIndex, Box<dyn Node>),
    outputs: Vec<Signal>,
}

impl Fixture {
    fn new(seed: u64) -> Self {
        let registry = registry();
        let mut state = RequestState::new(seed);

        let counter_path = path("counter");
        let counter = common::build(&registry, "TestCounter", &counter_path);
        let counter_key = common::key_by_id(counter_path.as_str());
        let counter_index = state
            .insert(counter_path.clone(), &counter_key, counter.as_ref())
            .expect("fresh");

        let roll_path = path("roll");
        let roll = common::build(&registry, "TestRoll", &roll_path);
        let roll_key = common::key_by_id(roll_path.as_str());
        let roll_index = state
            .insert(roll_path.clone(), &roll_key, roll.as_ref())
            .expect("fresh");

        Self {
            state,
            pool: SignalPool::new(N_VOCAB),
            counter: (counter_index, counter),
            roll: (roll_index, roll),
            outputs: Vec::new(),
        }
    }

    /// One evaluation of the roll node, returning what it drew.
    fn draw(&mut self) -> f32 {
        let (index, node) = &self.roll;
        self.state
            .apply(
                *index,
                node.as_ref(),
                &mut self.pool,
                &mut backend(),
                &[],
                &[],
                &mut self.outputs,
            )
            .expect("TestRoll has no parameters and cannot fail");
        self.outputs[0].expect_scalar()
    }

    /// One evaluation of the counter node, returning `(count, digest)`.
    fn history(&mut self) -> (f32, f32) {
        let (index, node) = &self.counter;
        self.state
            .apply(
                *index,
                node.as_ref(),
                &mut self.pool,
                &mut backend(),
                &[],
                &[],
                &mut self.outputs,
            )
            .expect("TestCounter cannot fail");
        (
            self.outputs[0].expect_scalar(),
            self.outputs[1].expect_scalar(),
        )
    }

    fn count(&mut self) -> f32 {
        self.history().0
    }

    fn digest(&mut self) -> f32 {
        self.history().1
    }

    fn commit(&mut self, tokens: &[TokenId]) {
        let (index, node) = &self.counter;
        self.state.accept(*index, node.as_ref(), tokens);
    }
}

// ------------------------------------------------------------------- state

#[test]
fn state_is_keyed_by_instance_path_so_two_instances_do_not_share_it() {
    // Section 4.6's namespacing rule. If this fails, two copies of one subgraph
    // silently accumulate into each other's history.
    let registry = registry();
    let mut state = RequestState::new(1);

    let left = InstancePath::root("loop_a")
        .unwrap()
        .child("counter")
        .unwrap();
    let right = InstancePath::root("loop_b")
        .unwrap()
        .child("counter")
        .unwrap();
    let node = common::build(&registry, "TestCounter", &left);
    let left_key = common::key_by_id(left.as_str());
    let right_key = common::key_by_id(right.as_str());
    let left_index = state
        .insert(left.clone(), &left_key, node.as_ref())
        .expect("fresh");
    let right_index = state
        .insert(right.clone(), &right_key, node.as_ref())
        .expect("fresh");

    state.accept(left_index, node.as_ref(), &[10, 11]);
    state.accept(right_index, node.as_ref(), &[20]);

    let mut pool = SignalPool::new(N_VOCAB);
    let mut outputs = Vec::new();
    state
        .apply(
            left_index,
            node.as_ref(),
            &mut pool,
            &mut backend(),
            &[],
            &[],
            &mut outputs,
        )
        .unwrap();
    assert_eq!(outputs[0].expect_scalar(), 2.0);
    state
        .apply(
            right_index,
            node.as_ref(),
            &mut pool,
            &mut backend(),
            &[],
            &[],
            &mut outputs,
        )
        .unwrap();
    assert_eq!(outputs[0].expect_scalar(), 1.0);

    assert_eq!(state.index_of(&left), Some(left_index));
    assert_eq!(state.index_of(&right), Some(right_index));
}

#[test]
fn a_request_reports_the_seed_and_the_instances_it_was_built_from() {
    // Section 6.2 echoes the resolved seed back with the completion, so a
    // logged generation is re-derivable from its own metadata.
    let fixture = Fixture::new(99);
    assert_eq!(fixture.state.seed(), 99);
    assert_eq!(fixture.state.len(), 2);
    assert!(!fixture.state.is_empty());
    assert_eq!(fixture.state.path_of(fixture.counter.0).as_str(), "counter");
    assert_eq!(fixture.state.checkpoint().len(), fixture.state.len());
    assert!(fixture.state.index_of(&path("absent")).is_none());
}

#[test]
fn two_nodes_cannot_claim_the_same_instance_path() {
    let registry = registry();
    let mut state = RequestState::new(1);
    let path = path("counter");
    let node = common::build(&registry, "TestCounter", &path);

    let key = common::key_by_id(path.as_str());
    state
        .insert(path.clone(), &key, node.as_ref())
        .expect("first claim");
    assert_eq!(
        state.insert(path.clone(), &key, node.as_ref()),
        Err(StateError::DuplicatePath { path })
    );
}

#[test]
#[should_panic(expected = "declares is_stateful")]
fn a_contract_that_disagrees_with_init_state_is_caught_when_the_node_is_registered() {
    // The contract drives scheduling and checkpoint sizing; a node that claims
    // to be stateless while holding state would be skipped by both.
    struct Liar;

    impl Node for Liar {
        fn declaration(&self) -> &'static sgraph_exec::NodeDeclaration {
            // Borrows TestCounter's declaration, which says is_stateful.
            &COUNTER
        }

        fn ports(&self) -> &sgraph_exec::Ports {
            static PORTS: sgraph_exec::Ports = sgraph_exec::Ports::fixed(&[], &[]);
            &PORTS
        }

        fn apply(
            &self,
            _ctx: &mut sgraph_exec::EvalCtx<'_>,
            _pool: &mut SignalPool,
            _inputs: &[Signal],
            _outputs: &mut sgraph_exec::Outputs<'_>,
        ) -> Result<(), sgraph_exec::EvalError> {
            Ok(())
        }
    }

    RequestState::new(1)
        .insert(path("liar"), &common::key_by_id("liar"), &Liar)
        .ok();
}

// ------------------------------------------------------------ accept fold

#[test]
fn accept_visits_every_committed_token_once_and_in_order() {
    // Section 4.3 defines accept as a sequential fold, not a batch operation:
    // GrammarMask advances a parser one token at a time and PenaltyField needs
    // each token individually. The digest is order-sensitive, so a fold that
    // batched or reordered a chunk would show up here even though the count
    // would not move.
    let mut chunked = Fixture::new(1);
    chunked.commit(&[5, 5, 9]);
    chunked.commit(&[2]);

    let mut one_at_a_time = Fixture::new(1);
    for token in [5, 5, 9, 2] {
        one_at_a_time.commit(&[token]);
    }

    assert_eq!(chunked.history(), (4.0, one_at_a_time.digest()));
}

#[test]
fn a_reordered_chunk_is_observable_so_the_assertion_above_has_teeth() {
    let mut forward = Fixture::new(1);
    forward.commit(&[5, 9]);

    let mut reversed = Fixture::new(1);
    reversed.commit(&[9, 5]);

    assert_eq!(forward.count(), reversed.count());
    assert_ne!(forward.digest(), reversed.digest());
}

#[test]
fn a_zero_length_commit_fires_accept_on_nothing() {
    // D11: an empty commit is an ordinary value, not an absence. It must leave
    // state untouched, which is precisely why the stall guard (step 7) is
    // needed -- repeating the evaluation would otherwise produce the same
    // result forever.
    let mut fixture = Fixture::new(1);
    let before = fixture.state.checkpoint();
    fixture.commit(&[]);
    assert_eq!(fixture.state.checkpoint(), before);
}

// ------------------------------------------------------- checkpoint/restore

#[test]
fn restore_undoes_state_changes_made_after_the_checkpoint() {
    let mut fixture = Fixture::new(3);
    fixture.commit(&[1, 2]);

    let marked = fixture.state.checkpoint();
    fixture.commit(&[3, 4, 5]);
    assert_eq!(fixture.count(), 5.0);

    fixture.state.restore(&marked);
    assert_eq!(fixture.count(), 2.0);
}

#[test]
fn restore_rewinds_a_stream_a_discarded_speculation_consumed() {
    // Section 6.5: a discarded speculation must not shift the committed
    // trajectory. Without this the next committed token depends on how many
    // speculative branches happened to run.
    let mut fixture = Fixture::new(3);
    let marked = fixture.state.checkpoint();

    let speculative = fixture.draw();
    fixture.draw();
    fixture.draw();

    fixture.state.restore(&marked);
    assert_eq!(fixture.draw(), speculative);
}

#[test]
fn reset_returns_every_node_to_the_state_it_was_constructed_with() {
    let mut fixture = Fixture::new(3);
    let fresh = fixture.state.checkpoint();

    fixture.commit(&[1, 2, 3]);
    fixture.draw();
    assert_ne!(fixture.state.checkpoint(), fresh);

    fixture.state.reset();
    assert_eq!(fixture.state.checkpoint(), fresh);
}

#[test]
#[should_panic(expected = "only valid for the graph it was taken from")]
fn a_checkpoint_from_a_different_graph_is_refused() {
    let mut small = RequestState::new(1);
    let registry = registry();
    let node = common::build(&registry, "TestCounter", &path("counter"));
    small
        .insert(
            path("counter"),
            &common::key_by_id("counter"),
            node.as_ref(),
        )
        .expect("fresh");

    let mut large = Fixture::new(1);
    large.state.restore(&small.checkpoint());
}

#[test]
fn a_checkpoint_compares_state_as_well_as_stream_position() {
    // The comparison backs step 10.2's assertion, so a checkpoint that ignored
    // state would make that test vacuous.
    let mut a = Fixture::new(4);
    let mut b = Fixture::new(4);
    assert_eq!(a.state.checkpoint(), b.state.checkpoint());

    a.commit(&[1]);
    assert_ne!(a.state.checkpoint(), b.state.checkpoint());

    b.commit(&[1]);
    assert_eq!(a.state.checkpoint(), b.state.checkpoint());

    // Same state, different stream position.
    a.draw();
    assert_ne!(a.state.checkpoint(), b.state.checkpoint());
}

#[test]
fn state_survives_a_snapshot_round_trip_through_the_blanket_impl() {
    // The blanket impl is what makes per-node snapshot code unnecessary. If a
    // state type's Clone and PartialEq disagree, the property test below
    // reports a false pass, so pin the round trip directly.
    let original = CounterState {
        accepted: vec![7, 8, 9],
    };
    let mut target = CounterState::default();
    let snapshot = original.snapshot();
    target.restore_from(snapshot.as_ref());
    assert_eq!(target, original);
    assert!(target.state_eq(snapshot.as_ref()));
}

// --------------------------------------------------------- property test

/// One thing a request can do to node state between two checkpoints.
#[derive(Debug, Clone)]
enum Operation {
    Commit(Vec<TokenId>),
    Draw,
    Evaluate,
}

fn operations() -> impl Strategy<Value = Vec<Operation>> {
    let one = prop_oneof![
        prop::collection::vec(0i32..64, 0..4).prop_map(Operation::Commit),
        Just(Operation::Draw),
        Just(Operation::Evaluate),
    ];
    prop::collection::vec(one, 0..24)
}

fn run(fixture: &mut Fixture, operations: &[Operation]) {
    for operation in operations {
        match operation {
            Operation::Commit(tokens) => fixture.commit(tokens),
            Operation::Draw => {
                fixture.draw();
            }
            Operation::Evaluate => {
                fixture.count();
            }
        }
    }
}

proptest! {
    /// Section 9's named mitigation, over the mechanism every node shares.
    #[test]
    fn checkpoint_then_arbitrary_operations_then_restore_is_a_no_op(
        seed in 0u64..1024,
        before in operations(),
        speculative in operations(),
    ) {
        let mut fixture = Fixture::new(seed);
        run(&mut fixture, &before);

        let marked = fixture.state.checkpoint();
        run(&mut fixture, &speculative);
        fixture.state.restore(&marked);

        prop_assert_eq!(fixture.state.checkpoint(), marked);
    }

    /// The stronger form: restoring must also make future behaviour identical,
    /// not merely make the snapshot compare equal.
    #[test]
    fn a_restored_request_produces_the_same_continuation_as_one_that_never_speculated(
        seed in 0u64..1024,
        before in operations(),
        speculative in operations(),
    ) {
        let mut speculated = Fixture::new(seed);
        run(&mut speculated, &before);
        let marked = speculated.state.checkpoint();
        run(&mut speculated, &speculative);
        speculated.state.restore(&marked);

        let mut untouched = Fixture::new(seed);
        run(&mut untouched, &before);

        prop_assert_eq!(speculated.draw(), untouched.draw());
        prop_assert_eq!(speculated.count(), untouched.count());
    }
}
