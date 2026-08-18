//! The backend contract, and the fake that stands in for one (sections 4.4,
//! 6.3, 7).
//!
//! Two things are under test. The sequence operations section 7 puts above the
//! sampler layer -- fork, batched decode, release, and the trailing truncate a
//! mid-chunk stop needs -- and the property that makes [`FakeBackend`] usable at
//! all: that a discarded speculation leaves the committed trajectory exactly
//! where it was.

mod common;

use common::registry;
use sgraph_exec::{
    Backend, BackendError, Capabilities, FakeBackend, LogitsFor, NoSubgraphs, Signal, SignalPool,
    check_capabilities, compile_root,
};
use sgraph_format::Workflow;

const N_VOCAB: usize = 32;

fn backend() -> FakeBackend {
    FakeBackend::new(N_VOCAB)
}

fn parse(source: &str) -> Workflow {
    serde_json::from_str(source).expect("workflow should parse")
}

// ------------------------------------------------------------------ decode

#[test]
fn a_forward_pass_advances_the_sequence_and_produces_one_row() {
    let mut backend = backend();
    let live = backend.live();

    assert_eq!(backend.decode(live, &[1, 2, 3], LogitsFor::Last), Ok(1));
    assert_eq!(backend.position(live), Ok(3));
    assert_eq!(backend.logits(0).len(), N_VOCAB);
    assert_eq!(backend.decodes(), 1);
}

#[test]
fn asking_for_every_position_produces_a_row_per_token() {
    // Section 4.4: `Decode` returns one distribution per input position, which
    // is what a lookahead branch reads.
    let mut backend = backend();
    let live = backend.live();

    assert_eq!(backend.decode(live, &[1, 2, 3], LogitsFor::All), Ok(3));
    assert_ne!(
        backend.logits(0),
        backend.logits(2),
        "each row follows a different prefix"
    );
}

#[test]
fn a_row_the_last_pass_did_not_produce_is_an_executor_bug() {
    let mut backend = backend();
    let live = backend.live();
    backend
        .decode(live, &[1], LogitsFor::Last)
        .expect("one token");

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| backend.logits(1)));
    assert!(result.is_err(), "row 1 was never computed");
}

#[test]
fn a_pass_over_no_tokens_is_refused() {
    // A zero-length commit does not decode at all; reaching here with an empty
    // batch means the executor lost track of that.
    let mut backend = backend();
    let live = backend.live();
    assert_eq!(
        backend.decode(live, &[], LogitsFor::Last),
        Err(BackendError::EmptyBatch)
    );
}

#[test]
fn decoding_an_unknown_sequence_is_refused() {
    let mut backend = backend();
    assert_eq!(
        backend.decode(99, &[1], LogitsFor::Last),
        Err(BackendError::UnknownSequence { seq: 99 })
    );
}

// ------------------------------------------------------------ determinism

#[test]
fn the_same_prefix_always_produces_the_same_row() {
    // The floor. Without this the fake could not support a determinism test of
    // any kind.
    let read = |tokens: &[i32]| {
        let mut backend = backend();
        let live = backend.live();
        backend
            .decode(live, tokens, LogitsFor::Last)
            .expect("decodes");
        backend.logits(0).to_vec()
    };
    assert_eq!(read(&[1, 2, 3]), read(&[1, 2, 3]));
    assert_ne!(read(&[1, 2, 3]), read(&[1, 2, 4]));
    assert_ne!(read(&[1, 2, 3]), read(&[3, 2, 1]), "order matters");
}

#[test]
fn a_discarded_speculation_leaves_the_committed_trajectory_untouched() {
    // Section 4.4's requirement, and the reason the fake derives rows from the
    // sequence rather than serving a queue: a queue would make the *number of
    // calls* observable, so forking and throwing the branch away would change
    // the next committed token and the test would fail against a fake that was
    // wrong rather than a design that was.
    let mut plain = backend();
    let live = plain.live();
    plain
        .decode(live, &[1, 2], LogitsFor::Last)
        .expect("decodes");
    let expected = plain.logits(0).to_vec();

    let mut speculated = backend();
    let live = speculated.live();
    let scratch = speculated.fork(live).expect("scratch supported");
    speculated
        .decode(scratch, &[1, 2, 9, 9, 9], LogitsFor::All)
        .expect("decodes");
    speculated.release(scratch).expect("scratch exists");
    speculated
        .decode(live, &[1, 2], LogitsFor::Last)
        .expect("decodes");

    assert_eq!(speculated.logits(0), expected.as_slice());
}

#[test]
fn a_scripted_row_pins_a_distribution_to_an_exact_prefix() {
    let mut backend = backend();
    let mut peaked = vec![0.0; N_VOCAB];
    peaked[7] = 99.0;
    backend.script(&[1, 2], peaked.clone());

    let live = backend.live();
    backend
        .decode(live, &[1, 2], LogitsFor::Last)
        .expect("decodes");
    assert_eq!(backend.logits(0), peaked.as_slice());

    // ...and only that prefix.
    let mut other = self::backend();
    let live = other.live();
    other
        .decode(live, &[1, 3], LogitsFor::Last)
        .expect("decodes");
    assert_ne!(other.logits(0), peaked.as_slice());
}

// ------------------------------------------------------- scratch sequences

#[test]
fn a_fork_starts_as_a_copy_and_then_diverges() {
    let mut backend = backend();
    let live = backend.live();
    backend
        .decode(live, &[1, 2], LogitsFor::Last)
        .expect("decodes");

    let scratch = backend.fork(live).expect("scratch supported");
    assert_eq!(backend.sequence(scratch), Ok([1, 2].as_slice()));

    backend
        .decode(scratch, &[3], LogitsFor::Last)
        .expect("decodes");
    assert_eq!(backend.position(scratch), Ok(3));
    assert_eq!(
        backend.position(live),
        Ok(2),
        "the live sequence is untouched"
    );
}

#[test]
fn forks_are_bounded_by_the_contexts_sequence_count() {
    // Section 4.4: scratch sequences preallocate, because `n_seq_max` is fixed
    // when the context is created. Running out is an error, not a wait.
    let mut backend = FakeBackend::new(N_VOCAB).with_parallel_sequences(3);
    let live = backend.live();

    backend.fork(live).expect("first scratch");
    backend.fork(live).expect("second scratch");
    assert_eq!(
        backend.fork(live),
        Err(BackendError::NoScratchSequence { max: 3 })
    );
}

#[test]
fn releasing_a_scratch_sequence_returns_its_slot() {
    let mut backend = FakeBackend::new(N_VOCAB).with_parallel_sequences(2);
    let live = backend.live();

    let scratch = backend.fork(live).expect("one slot");
    assert!(backend.fork(live).is_err(), "the slot is taken");

    backend.release(scratch).expect("exists");
    backend.fork(live).expect("the slot came back");
}

#[test]
fn the_live_sequence_cannot_be_released() {
    // It carries committed tokens. Releasing it would discard the generation.
    let mut backend = backend();
    let live = backend.live();
    assert!(backend.release(live).is_err());
}

#[test]
fn a_model_without_scratch_support_refuses_to_fork() {
    let mut backend = FakeBackend::new(N_VOCAB).without_scratch_sequences();
    let live = backend.live();
    assert_eq!(backend.fork(live), Err(BackendError::ScratchUnsupported));
}

// ----------------------------------------------------------- truncation

#[test]
fn truncating_drops_everything_past_the_cut() {
    // The mid-chunk stop path (section 4.6): a stop sequence landing inside a
    // committed chunk leaves tokens in memory past the cut, and they have to
    // come back out.
    let mut backend = backend();
    let live = backend.live();
    backend
        .decode(live, &[1, 2, 3, 4, 5], LogitsFor::Last)
        .expect("decodes");

    backend.truncate(live, 3).expect("within the sequence");
    assert_eq!(backend.sequence(live), Ok([1, 2, 3].as_slice()));
    assert_eq!(backend.position(live), Ok(3));
}

#[test]
fn truncating_to_the_current_end_is_a_no_op_rather_than_an_error() {
    // A chunk that was committed whole cuts at its own end, and the executor
    // should not have to special-case that.
    let mut backend = backend();
    let live = backend.live();
    backend
        .decode(live, &[1, 2], LogitsFor::Last)
        .expect("decodes");

    backend.truncate(live, 2).expect("the end is a valid cut");
    assert_eq!(backend.position(live), Ok(2));
}

#[test]
fn truncating_past_the_end_is_refused() {
    let mut backend = backend();
    let live = backend.live();
    backend
        .decode(live, &[1, 2], LogitsFor::Last)
        .expect("decodes");

    assert_eq!(
        backend.truncate(live, 5),
        Err(BackendError::PositionPastEnd {
            seq: live,
            length: 2,
            position: 5
        })
    );
}

// --------------------------------------------------------- capabilities

fn capabilities() -> Capabilities {
    backend().capabilities().clone()
}

fn workflow_requiring(constraints: &str) -> Workflow {
    parse(&format!(
        r#"{{ "schema_version": 1, "constraints": {constraints},
              "outputs": [ {{ "name": "out", "type": "token_seq" }} ] }}"#
    ))
}

#[test]
fn a_workflow_asking_for_nothing_runs_against_any_model() {
    assert_eq!(
        check_capabilities(&workflow_requiring("{}"), &capabilities()),
        vec![]
    );
}

#[test]
fn a_vocabulary_the_model_does_not_have_fails_at_load() {
    // Section 6.3: "not at token 200 with a garbled generation".
    let workflow = workflow_requiring(r#"{ "vocab_fingerprint": "llama-3-128k" }"#);
    let found = check_capabilities(&workflow, &capabilities());
    assert_eq!(found.len(), 1, "{found:#?}");
    assert!(
        found[0].to_string().contains("llama-3-128k"),
        "{}",
        found[0]
    );
}

#[test]
fn a_lookahead_deeper_than_the_context_allows_fails_at_load() {
    // Depth is static because the context fixes its sequence count at creation
    // (section 4.4), so this cannot resolve itself later.
    let workflow = workflow_requiring(r#"{ "max_lookahead": 9 }"#);
    let found = check_capabilities(&workflow, &capabilities());
    assert_eq!(found.len(), 1, "{found:#?}");
    assert!(found[0].to_string().contains("9"), "{}", found[0]);

    // Four slots, one of them live, so three are available.
    assert_eq!(
        check_capabilities(
            &workflow_requiring(r#"{ "max_lookahead": 3 }"#),
            &capabilities()
        ),
        vec![]
    );
}

#[test]
fn a_model_without_scratch_sequences_offers_no_lookahead_at_all() {
    let capabilities = FakeBackend::new(N_VOCAB)
        .without_scratch_sequences()
        .capabilities()
        .clone();
    assert_eq!(capabilities.scratch_slots(), 0);

    let found = check_capabilities(
        &workflow_requiring(r#"{ "max_lookahead": 1 }"#),
        &capabilities,
    );
    assert_eq!(found.len(), 1, "{found:#?}");

    // ...but a plain chain still runs, because it asks for none.
    assert_eq!(
        check_capabilities(
            &workflow_requiring(r#"{ "max_lookahead": 0 }"#),
            &capabilities
        ),
        vec![]
    );
}

#[test]
fn a_capability_the_model_lacks_fails_at_load() {
    let capabilities = FakeBackend::new(N_VOCAB)
        .without_scratch_sequences()
        .capabilities()
        .clone();
    let workflow = workflow_requiring(r#"{ "capabilities": ["scratch_sequences"] }"#);

    let found = check_capabilities(&workflow, &capabilities);
    assert_eq!(found.len(), 1, "{found:#?}");
    assert!(
        found[0].to_string().contains("scratch_sequences"),
        "{}",
        found[0]
    );
}

#[test]
fn a_capability_name_this_runtime_does_not_know_is_rejected() {
    // A closed set, so a typo is an error rather than a requirement silently
    // satisfied by nothing.
    let workflow = workflow_requiring(r#"{ "capabilities": ["scratch_sequnces"] }"#);
    let found = check_capabilities(&workflow, &capabilities());
    assert_eq!(found.len(), 1, "{found:#?}");
    assert!(
        found[0].to_string().contains("scratch_sequences"),
        "should list what it knows"
    );
}

// ------------------------------------------------------ reaching it from a node

#[test]
fn a_source_node_reads_the_row_the_executor_decoded() {
    // Section 7 puts the decode loop above the sampler layer, so a source
    // consumes what the runtime produced rather than running a pass of its own.
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "logits", "type": "TestLogits" },
        { "id": "pick",   "type": "TestSample" },
        { "id": "out",    "type": "TestOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "logits", "port": "dist" },  "to": { "node": "pick", "port": "dist" } },
        { "from": { "node": "pick",   "port": "token" }, "to": { "node": "out",  "port": "in" } }
      ]
    }"#;
    let graph = compile_root(&parse(source), &registry(), &NoSubgraphs).expect("valid");

    let mut backend = backend();
    let live = backend.live();
    backend
        .decode(live, &[1, 2], LogitsFor::Last)
        .expect("the executor decodes first");
    let expected: Vec<f32> = backend.logits(0).to_vec();

    let mut state = graph.request_state(7);
    let mut pool = SignalPool::new(N_VOCAB);
    let mut outputs = Vec::new();
    let node = graph.nodes()[0].node();
    let index = state.index_of(graph.nodes()[0].path()).expect("registered");

    state
        .apply(index, node, &mut pool, &mut backend, &[], &[], &mut outputs)
        .expect("the source cannot fail");

    let Signal::Dist(handle) = outputs[0] else {
        panic!("a source emits a dist")
    };
    let candidates = &pool.dist(handle).entries;
    assert_eq!(candidates.len(), N_VOCAB, "one candidate per token");
    assert_eq!(candidates[3].logit, expected[3]);
    assert_eq!(candidates[3].id, 3);
}

#[test]
fn the_pool_is_sized_from_the_model_rather_than_guessed() {
    // n_vocab is a property of the loaded model (section 6.3), so the pool that
    // holds the 512KB-per-field buffers takes its width from there rather than
    // from a constant someone has to remember to change.
    let backend = backend();
    let mut pool = SignalPool::new(backend.capabilities().n_vocab);

    assert_eq!(pool.n_vocab(), N_VOCAB);
    let field = pool.alloc_field(0.0);
    assert_eq!(pool.field(field).len(), N_VOCAB);
}
