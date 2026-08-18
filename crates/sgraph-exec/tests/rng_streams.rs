//! Per-instance RNG stream tests (sections 4.6, 6.5).
//!
//! Section 8's refactor-safety criterion and section 9's "subgraph extraction
//! changes behavior via seed or state namespacing" risk both reduce to how
//! streams are derived. The properties below are that derivation stated as
//! assertions.

mod common;

use common::registry;
use rand::RngCore;
use sgraph_exec::{InstancePath, RequestState, SignalPool, StreamPosition, StreamRng};

const N_VOCAB: usize = 32;

fn path(id: &str) -> InstancePath {
    InstancePath::root(id).expect("a plain id is a valid path")
}

fn first_draw(seed: u64, path: &InstancePath) -> u64 {
    StreamRng::derive(seed, path).next_u64()
}

// ----------------------------------------------------------- derivation

#[test]
fn the_same_seed_and_path_derive_the_same_stream() {
    // The floor of reproducibility (section 8): a published workflow re-run on
    // the same seed must land in the same place.
    assert_eq!(first_draw(42, &path("sample")), first_draw(42, &path("sample")));
}

#[test]
fn different_instances_of_the_same_node_type_get_different_streams() {
    // Section 4.6: two instances of one control subgraph sharing a stream would
    // correlate their outputs in a way that is very hard to diagnose from
    // outside.
    let a = InstancePath::root("loop_a").unwrap().child("sample").unwrap();
    let b = InstancePath::root("loop_b").unwrap().child("sample").unwrap();
    assert_ne!(first_draw(42, &a), first_draw(42, &b));
}

#[test]
fn a_different_request_seed_gives_a_different_stream() {
    assert_ne!(first_draw(42, &path("sample")), first_draw(43, &path("sample")));
}

#[test]
fn paths_that_concatenate_the_same_way_still_derive_different_streams() {
    // "a/bc" and "ab/c" flatten to the same characters bar the separator. The
    // separator is reserved and cannot appear in a segment, so the two byte
    // strings differ -- but assert it, because the derivation hashes the flat
    // path and an encoding change could quietly make them collide.
    let left = InstancePath::root("a").unwrap().child("bc").unwrap();
    let right = InstancePath::root("ab").unwrap().child("c").unwrap();
    assert_ne!(left, right);
    assert_ne!(first_draw(1, &left), first_draw(1, &right));
}

#[test]
fn a_path_decomposes_into_the_subgraph_instances_that_contain_it() {
    // Probe addressing and diagnostics both read a path back apart; the
    // encoding has to be reversible, not just injective.
    let nested = InstancePath::root("loop_a").unwrap().child("ctrl").unwrap();
    assert_eq!(nested.as_str(), "loop_a/ctrl");
    assert_eq!(nested.segments().collect::<Vec<_>>(), vec!["loop_a", "ctrl"]);
    assert_eq!(nested.leaf(), "ctrl");
    assert_eq!(nested.parent(), Some(path("loop_a")));
    assert_eq!(nested.depth(), 2);

    let root = path("ctrl");
    assert_eq!(root.leaf(), "ctrl");
    assert_eq!(root.parent(), None);
    assert_eq!(root.depth(), 1);
}

#[test]
fn a_node_id_may_not_contain_the_path_separator() {
    // Otherwise "a/b" as a root id and "a" containing "b" would derive the same
    // stream, and two unrelated nodes would share randomness.
    assert!(InstancePath::root("loop/sample").is_err());
    assert!(path("loop").child("a/b").is_err());
    assert!(InstancePath::root("").is_err());
}

// ------------------------------------------------------------- seeking

#[test]
fn a_stream_position_round_trips_through_seek() {
    // Checkpoint/restore is O(1) only because ChaCha seeks. If this ever fails,
    // restore has to replay instead, and the cost of speculation changes.
    let mut rng = StreamRng::derive(9, &path("sample"));
    rng.next_u64();

    let marked = rng.position();
    let expected = rng.next_u64();

    rng.next_u64();
    rng.seek(marked);
    assert_eq!(rng.next_u64(), expected);
}

#[test]
fn rewinding_returns_a_stream_to_where_it_was_derived() {
    let mut rng = StreamRng::derive(9, &path("sample"));
    let first = rng.next_u64();
    assert_ne!(rng.position(), StreamPosition::START);

    rng.rewind();
    assert_eq!(rng.position(), StreamPosition::START);
    assert_eq!(rng.next_u64(), first);
}

// -------------------------------------------- independence under editing

/// Draws once from the `TestRoll` instance at `target`, in a request whose
/// graph contains `paths`.
fn draw_from(seed: u64, paths: &[&str], target: &str) -> f32 {
    let registry = registry();
    let mut state = RequestState::new(seed);
    let mut pool = SignalPool::new(N_VOCAB);
    let mut nodes = Vec::new();

    for id in paths {
        let path = path(id);
        let node = common::build(&registry, "TestRoll", &path);
        let index = state.insert(path, node.as_ref()).expect("ids are unique");
        nodes.push((index, node));
    }

    let target_index = state.index_of(&path(target)).expect("target is in the graph");
    let (index, node) = nodes
        .iter()
        .find(|(index, _)| *index == target_index)
        .expect("indices come from the same insertion");

    let mut outputs = Vec::new();
    state.apply(*index, node.as_ref(), &mut pool, &[], &[], &mut outputs).expect("no params");
    outputs[0].expect_scalar()
}

#[test]
fn adding_a_node_elsewhere_does_not_perturb_an_existing_nodes_stream() {
    // Section 6.5 states this as a requirement, and section 8's refactor-safety
    // criterion depends on it. A scheme that split one stream sequentially in
    // traversal order would fail here, and the failure would look like "editing
    // an unrelated part of the graph changed my output".
    let before = draw_from(7, &["roll_a", "roll_b"], "roll_b");
    let after = draw_from(7, &["roll_a", "inserted", "roll_b"], "roll_b");
    assert_eq!(before, after);
}

#[test]
fn reordering_the_graph_does_not_perturb_a_nodes_stream() {
    let forward = draw_from(7, &["roll_a", "roll_b"], "roll_b");
    let reversed = draw_from(7, &["roll_b", "roll_a"], "roll_b");
    assert_eq!(forward, reversed);
}

#[test]
fn nesting_a_node_inside_a_subgraph_changes_its_stream() {
    // Pinned deliberately, because it is in tension with section 8's stated
    // refactor-safety criterion: extraction moves "sample" to "loop_a/sample",
    // which is a different instance path and therefore a different stream.
    //
    // Both properties cannot hold at once for a stochastic node -- section 4.6
    // requires two instances of a subgraph to differ, and difference is keyed on
    // exactly the segment extraction introduces. Step 10.1 has to decide which
    // way this resolves; see the handoff's open items. This test exists so the
    // decision is made deliberately rather than discovered as a golden-output
    // diff.
    let flat = path("sample");
    let nested = InstancePath::root("loop_a").unwrap().child("sample").unwrap();
    assert_ne!(first_draw(7, &flat), first_draw(7, &nested));
}
