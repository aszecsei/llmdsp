//! Per-instance RNG stream tests (sections 4.6, 6.5, 8).
//!
//! Section 8's refactor-safety criterion and section 9's "subgraph extraction
//! changes behavior via seed or state namespacing" risk both reduce to what a
//! stream keys on. The two properties that have to hold together are:
//!
//! - extracting a region into a subgraph leaves its streams alone, and
//! - two instances of one subgraph do not share streams.
//!
//! They pull in opposite directions, because extraction is precisely what
//! introduces the container that would distinguish two instances. The
//! reconciliation is that an unsalted subgraph reference is transparent; both
//! properties are asserted below.

mod common;

use common::{SNEAKY_ROLL, backend, key_by_id, registry};
use rand::RngCore;
use sgraph_exec::{
    InstancePath, NodeRegistry, RequestState, SignalPool, StreamKey, StreamPosition, StreamRng,
};
use sgraph_format::{Identity, Uid};

const N_VOCAB: usize = 32;

/// A stable minted identity, as the Canvas would write it.
const SAMPLE_UID: &str = "9f1c4d2e-0000-4000-8000-000000000001";
/// Salts a second and third instance of one subgraph would carry.
const SECOND_INSTANCE: &str = "9f1c4d2e-0000-4000-8000-0000000000aa";
const THIRD_INSTANCE: &str = "9f1c4d2e-0000-4000-8000-0000000000bb";

fn path(id: &str) -> InstancePath {
    InstancePath::root(id).expect("a plain id is a valid path")
}

fn uid(text: &str) -> Uid {
    text.parse().expect("a well-formed uid")
}

fn first_draw(seed: u64, key: &StreamKey) -> u64 {
    StreamRng::derive(seed, key).next_u64()
}

// -------------------------------------------------------------- derivation

#[test]
fn the_same_seed_and_key_derive_the_same_stream() {
    // The floor of reproducibility (section 8): a published workflow re-run on
    // the same seed must land in the same place.
    assert_eq!(
        first_draw(42, &key_by_id("sample")),
        first_draw(42, &key_by_id("sample"))
    );
}

#[test]
fn a_different_request_seed_gives_a_different_stream() {
    assert_ne!(
        first_draw(42, &key_by_id("sample")),
        first_draw(43, &key_by_id("sample"))
    );
}

#[test]
fn a_node_without_a_uid_falls_back_to_its_id() {
    let by_id = StreamKey::unsalted(Identity::Named("sample"));
    assert_eq!(by_id, key_by_id("sample"));
    assert_ne!(first_draw(1, &by_id), first_draw(1, &key_by_id("other")));
}

#[test]
fn a_node_id_shaped_like_a_uid_does_not_collide_with_that_uid() {
    // Node ids are arbitrary text and can be written to look exactly like a
    // minted uid. Without a tag separating the two spaces, a rename could land
    // one node on another node's stream.
    let minted = StreamKey::unsalted(Identity::Minted(&uid(SAMPLE_UID)));
    let named = StreamKey::unsalted(Identity::Named(SAMPLE_UID));

    assert_ne!(minted, named);
    assert_ne!(first_draw(1, &minted), first_draw(1, &named));
}

#[test]
fn renaming_a_node_that_carries_a_uid_leaves_its_stream_alone() {
    // The whole point of minting an identity: `id` is a label a user edits, and
    // editing a label must not move a stream.
    let sample = uid(SAMPLE_UID);
    let named_one_way = StreamKey::unsalted(Identity::Minted(&sample));
    let named_another = StreamKey::unsalted(Identity::Minted(&sample));

    assert_eq!(named_one_way, named_another);
    assert_ne!(key_by_id("before"), key_by_id("after"));
}

// ----------------------------------------------- extraction and duplication

#[test]
fn extracting_a_node_into_a_subgraph_preserves_its_stream() {
    // Section 8's refactor-safety criterion, at the level of the mechanism that
    // decides it. The new container carries no salt, so it contributes nothing
    // and the enclosed key is the string it already was.
    let sample = uid(SAMPLE_UID);
    let inline = StreamKey::unsalted(Identity::Minted(&sample));
    let extracted = inline.nested(None, Identity::Minted(&sample));

    assert_eq!(inline, extracted);
    assert_eq!(first_draw(7, &inline), first_draw(7, &extracted));
}

#[test]
fn extraction_stays_free_however_deeply_it_nests() {
    // Extracting an already-extracted region has to keep composing, or the
    // property holds once and then quietly stops.
    let sample = uid(SAMPLE_UID);
    let inline = StreamKey::unsalted(Identity::Minted(&sample));
    let once = inline.nested(None, Identity::Minted(&sample));
    let twice = once.nested(None, Identity::Minted(&sample));

    assert_eq!(first_draw(7, &inline), first_draw(7, &twice));
}

#[test]
fn a_second_instance_of_a_subgraph_gets_its_own_streams() {
    // Section 4.6: two instances of one control subgraph must not share a
    // stream, or their outputs correlate in a way that is very hard to diagnose
    // from outside. The child is content-addressed, so its nodes' uids are
    // shared; the salt on the copy is the only thing separating them.
    let sample = uid(SAMPLE_UID);
    let first = StreamKey::unsalted(Identity::Minted(&sample));
    let second = first.nested(Some(&uid(SECOND_INSTANCE)), Identity::Minted(&sample));

    assert_ne!(first_draw(7, &first), first_draw(7, &second));
}

#[test]
fn each_salted_instance_differs_from_every_other() {
    let sample = uid(SAMPLE_UID);
    let base = StreamKey::unsalted(Identity::Minted(&sample));
    let second = base.nested(Some(&uid(SECOND_INSTANCE)), Identity::Minted(&sample));
    let third = base.nested(Some(&uid(THIRD_INSTANCE)), Identity::Minted(&sample));

    assert_ne!(first_draw(7, &second), first_draw(7, &third));
    assert_ne!(first_draw(7, &base), first_draw(7, &third));
}

#[test]
fn two_nodes_inside_one_salted_instance_still_differ_from_each_other() {
    // The salt separates instances, not the nodes within one.
    let salt = uid(SECOND_INSTANCE);
    let base = StreamKey::unsalted(Identity::Named("container"));
    let left = base.nested(Some(&salt), Identity::Named("sample_a"));
    let right = base.nested(Some(&salt), Identity::Named("sample_b"));

    assert_ne!(first_draw(7, &left), first_draw(7, &right));
}

#[test]
fn a_key_encodes_unambiguously_so_two_distinct_keys_cannot_collide() {
    // Every variable-length field is length-prefixed. Without that, a salt and
    // an identity could run together into the same byte string and two nodes
    // would share randomness, with nothing downstream able to detect it.
    let salt = uid(SECOND_INSTANCE);
    let base = StreamKey::unsalted(Identity::Named("container"));

    assert_ne!(
        base.nested(Some(&salt), Identity::Named("ab")).encode(),
        base.nested(Some(&salt), Identity::Named("a")).encode()
    );
    assert_ne!(
        StreamKey::unsalted(Identity::Named("ab")).encode(),
        StreamKey::unsalted(Identity::Named("a")).encode()
    );
    // A salt present versus absent must not encode the same way either.
    assert_ne!(
        base.nested(Some(&salt), Identity::Named("x")).encode(),
        base.nested(None, Identity::Named("x")).encode()
    );
}

// ----------------------------------------------------------------- seeking

#[test]
fn a_stream_position_round_trips_through_seek() {
    // Checkpoint/restore is O(1) only because ChaCha seeks. If this ever fails,
    // restore has to replay instead, and the cost of speculation changes.
    let mut rng = StreamRng::derive(9, &key_by_id("sample"));
    rng.next_u64();

    let marked = rng.position();
    let expected = rng.next_u64();

    rng.next_u64();
    rng.seek(marked);
    assert_eq!(rng.next_u64(), expected);
}

#[test]
fn rewinding_returns_a_stream_to_where_it_was_derived() {
    let mut rng = StreamRng::derive(9, &key_by_id("sample"));
    let first = rng.next_u64();
    assert_ne!(rng.position(), StreamPosition::START);

    rng.rewind();
    assert_eq!(rng.position(), StreamPosition::START);
    assert_eq!(rng.next_u64(), first);
}

// ----------------------------------------------- independence under editing

/// Draws once from the `TestRoll` instance at `target`, in a request whose
/// graph contains `ids`.
fn draw_from(seed: u64, ids: &[&str], target: &str) -> f32 {
    let registry = registry();
    let mut state = RequestState::new(seed);
    let mut pool = SignalPool::new(N_VOCAB);
    let mut nodes = Vec::new();

    for id in ids {
        let path = path(id);
        let node = common::build(&registry, "TestRoll", &path);
        let index = state
            .insert(path, &key_by_id(id), node.as_ref())
            .expect("ids are unique");
        nodes.push((index, node));
    }

    let target_index = state
        .index_of(&path(target))
        .expect("target is in the graph");
    let (index, node) = nodes
        .iter()
        .find(|(index, _)| *index == target_index)
        .expect("indices come from the same insertion");

    let mut outputs = Vec::new();
    state
        .apply(
            *index,
            node.as_ref(),
            &mut pool,
            &mut backend(),
            &[],
            &[],
            &mut outputs,
        )
        .expect("no params");
    outputs[0].expect_scalar()
}

#[test]
fn adding_a_node_elsewhere_does_not_perturb_an_existing_nodes_stream() {
    // A scheme that split one stream sequentially in traversal order would fail
    // here, and the failure would read as "editing an unrelated part of the
    // graph changed my output".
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

// ------------------------------------------------------ declared randomness

#[test]
#[should_panic(expected = "is_stochastic = false")]
fn a_node_that_draws_without_declaring_it_is_caught_rather_than_handed_a_stream() {
    // Deriving one on demand would be worse than failing: the node's position
    // would be missing from every checkpoint, so a discarded speculation would
    // leave it advanced and the committed trajectory would shift.
    let mut registry = NodeRegistry::new();
    registry.register(&SNEAKY_ROLL);

    let path = path("sneaky");
    let node = common::build(&registry, "TestSneakyRoll", &path);
    let mut state = RequestState::new(1);
    let index = state
        .insert(path, &key_by_id("sneaky"), node.as_ref())
        .expect("fresh");

    let mut pool = SignalPool::new(N_VOCAB);
    let mut outputs = Vec::new();
    let _ = state.apply(
        index,
        node.as_ref(),
        &mut pool,
        &mut backend(),
        &[],
        &[],
        &mut outputs,
    );
}
