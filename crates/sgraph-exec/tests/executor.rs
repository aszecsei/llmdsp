//! The commit path: decode, evaluate, commit, repeat (sections 4.6, 7).
//!
//! What the harness in the palette tests does not cover, because it is not the
//! executor: a variable-length commit, the accept fold firing on real state,
//! the stall guard, and the invariant that ties the model's sequence to the
//! request's output.

mod harness;

use harness::{N_VOCAB, args, compile, no_args};
use sgraph_exec::{
    Backend, CompiledGraph, Executor, FakeBackend, NoSubgraphs, Request, RunError, StartError,
    StopReason, palette,
};
use sgraph_format::Limits;

/// The ordinary case: one token per evaluation.
const CHAIN: &str = r#"{
  "schema_version": 1,
  "outputs": [ { "name": "out", "type": "token_seq" } ],
  "nodes": [
    { "id": "src",  "type": "Logits" },
    { "id": "norm", "type": "Softmax" },
    { "id": "pick", "type": "Sample" },
    { "id": "out",  "type": "Output", "params": { "port": { "value": "out" } } }
  ],
  "edges": [
    { "from": { "node": "src",  "port": "out" }, "to": { "node": "norm", "port": "in" } },
    { "from": { "node": "norm", "port": "out" }, "to": { "node": "pick", "port": "in" } },
    { "from": { "node": "pick", "port": "out" }, "to": { "node": "out",  "port": "in" } }
  ]
}"#;

/// A graph whose proposal length and contents the test decides.
///
/// `count` chooses the chunk length, including zero; `token` and `stride`
/// choose what is in it, so a particular token can be placed at a particular
/// position.
fn proposing(count: i64, token: i64, stride: i64) -> String {
    format!(
        r#"{{
  "schema_version": 1,
  "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
  "nodes": [
    {{ "id": "src",  "type": "Logits" }},
    {{ "id": "norm", "type": "Softmax" }},
    {{ "id": "pick", "type": "Sample" }},
    {{ "id": "draft", "type": "MultiTokenSource",
      "params": {{ "count": {{ "value": {count} }}, "token": {{ "value": {token} }},
                   "stride": {{ "value": {stride} }} }} }},
    {{ "id": "out",  "type": "Output", "params": {{ "port": {{ "value": "out" }} }} }}
  ],
  "edges": [
    {{ "from": {{ "node": "src",   "port": "out" }}, "to": {{ "node": "norm", "port": "in" }} }},
    {{ "from": {{ "node": "norm",  "port": "out" }}, "to": {{ "node": "pick", "port": "in" }} }},
    {{ "from": {{ "node": "draft", "port": "out" }}, "to": {{ "node": "out",  "port": "in" }} }}
  ]
}}"#
    )
}

/// The proposal is a `MultiTokenSource`, so the sampler's own draw goes
/// nowhere -- which is itself worth having in the suite: an output nothing
/// reads is released by its producer, and the pool assertion in `evaluate`
/// would catch it if it were not.
const PROMPT: [i32; 2] = [1, 2];

fn backend() -> FakeBackend {
    FakeBackend::new(N_VOCAB)
}

fn request(max_tokens: usize) -> Request {
    Request::new(PROMPT.to_vec(), max_tokens).with_seed(11)
}

// ------------------------------------------------------------- the ordinary

#[test]
fn a_plain_chain_commits_one_token_per_evaluation() {
    let graph = compile(CHAIN);
    let mut backend = backend();
    let mut executor =
        Executor::start(&graph, &mut backend, &request(5)).expect("a root-conforming graph starts");

    let done = executor.run().expect("a plain chain cannot stall");

    assert_eq!(done.tokens.len(), 5);
    assert_eq!(done.stop, StopReason::MaxTokens);
    assert_eq!(
        done.evaluations, 5,
        "one evaluation per token, and none once the budget is spent"
    );
}

#[test]
fn the_live_sequence_holds_the_prompt_and_exactly_what_was_committed() {
    // The invariant the whole loop is built around. Anything reading the
    // request's final state -- a follow-up turn, a golden diff -- depends on
    // the sequence and the output being the same list of tokens.
    let graph = compile(CHAIN);
    let mut backend = backend();
    let committed = {
        let mut executor = Executor::start(&graph, &mut backend, &request(4)).expect("starts");
        executor.run().expect("runs").tokens
    };

    let live = backend.live();
    assert_eq!(
        backend.position(live).expect("the live sequence exists"),
        PROMPT.len() + committed.len()
    );
}

#[test]
fn a_second_request_over_one_backend_reproduces_the_first() {
    // Request start clears the sequence and rebuilds the state table, so
    // nothing the previous request left behind can reach this one. Section 8's
    // reproducibility floor, across requests rather than across processes.
    let graph = compile(CHAIN);
    let mut backend = backend();

    let first = Executor::start(&graph, &mut backend, &request(6))
        .expect("starts")
        .run()
        .expect("runs")
        .tokens;
    let second = Executor::start(&graph, &mut backend, &request(6))
        .expect("starts")
        .run()
        .expect("runs")
        .tokens;

    assert_eq!(first, second);
}

// --------------------------------------------------- variable-length commit

#[test]
fn a_multi_token_proposal_commits_as_one_chunk() {
    // Section 7: variable-length commit is the runtime's job, not the backend's
    // sampler chain's. Three tokens from one evaluation, and one forward pass
    // covering all three.
    let graph = compile(&proposing(3, 5, 0));
    let mut backend = backend();
    let mut executor = Executor::start(&graph, &mut backend, &request(9)).expect("starts");

    let step = executor.step().expect("runs");

    assert_eq!(step.committed, vec![5, 5, 5]);
    assert_eq!(step.stop, None);
}

#[test]
fn the_budget_cuts_a_chunk_rather_than_overshooting_it() {
    // A chunk of three against a budget of seven: 3, 3, and then one token of
    // the third chunk. The remaining two are never committed and never decoded.
    let graph = compile(&proposing(3, 5, 0));
    let mut backend = backend();
    let mut executor = Executor::start(&graph, &mut backend, &request(7)).expect("starts");

    let done = executor.run().expect("runs");

    assert_eq!(done.tokens.len(), 7);
    assert_eq!(done.stop, StopReason::MaxTokens);
    assert_eq!(done.evaluations, 3);
}

#[test]
fn a_zero_length_commit_is_legal_and_leaves_the_sequence_where_it_was() {
    // D11: length zero is an ordinary value, not an absence. The evaluation
    // happened, the graph ran, and nothing was committed.
    let graph = compile(&proposing(0, 5, 0));
    let mut backend = backend();
    let step = {
        let mut executor = Executor::start(&graph, &mut backend, &request(4)).expect("starts");
        executor.step().expect("an empty commit is not an error")
    };

    assert!(step.committed.is_empty());
    assert_eq!(step.stop, None, "an empty commit does not end the request");

    let live = backend.live();
    assert_eq!(
        backend.position(live).expect("exists"),
        PROMPT.len(),
        "nothing was decoded, so the sequence is still the prompt"
    );
}

// ---------------------------------------------------------------- stopping

#[test]
fn a_stop_token_ends_the_request_without_committing_it() {
    // A stop token marks the end rather than being part of it, so it reaches
    // neither the output nor the sequence.
    let graph = compile(&proposing(1, 9, 0));
    let mut backend = backend();
    let done = {
        let mut executor =
            Executor::start(&graph, &mut backend, &request(5).stopping_at(&[9])).expect("starts");
        executor.run().expect("runs")
    };

    assert!(done.tokens.is_empty());
    assert_eq!(done.stop, StopReason::StopToken(9));

    let live = backend.live();
    assert_eq!(backend.position(live).expect("exists"), PROMPT.len());
}

#[test]
fn a_stop_landing_mid_chunk_commits_only_what_precedes_it() {
    // Section 4.6's variable-length commit at its most awkward: the chunk is
    // [4, 5, 6, 7] and the request ends at 6, so two tokens are committed and
    // the two after the cut are dropped before anything decodes them.
    let graph = compile(&proposing(4, 4, 1));
    let mut backend = backend();
    let done = {
        let mut executor =
            Executor::start(&graph, &mut backend, &request(20).stopping_at(&[6])).expect("starts");
        executor.run().expect("runs")
    };

    assert_eq!(done.tokens, vec![4, 5]);
    assert_eq!(done.stop, StopReason::StopToken(6));

    let live = backend.live();
    assert_eq!(
        backend.position(live).expect("exists"),
        PROMPT.len() + 2,
        "the tokens past the cut were never decoded, so there is nothing to take back out"
    );
}

#[test]
fn the_budget_wins_over_a_stop_token_beyond_it() {
    // The stop token sits at index 3 of the chunk and the budget runs out at
    // index 2, so the request was already over before the graph proposed it.
    let graph = compile(&proposing(4, 4, 1));
    let mut backend = backend();
    let mut executor =
        Executor::start(&graph, &mut backend, &request(2).stopping_at(&[7])).expect("starts");

    let done = executor.run().expect("runs");

    assert_eq!(done.tokens, vec![4, 5]);
    assert_eq!(done.stop, StopReason::MaxTokens);
}

#[test]
fn a_stopped_request_keeps_reporting_the_same_stop() {
    // So a caller streaming steps can read the stop off the value rather than
    // keeping a flag of its own.
    let graph = compile(CHAIN);
    let mut backend = backend();
    let mut executor = Executor::start(&graph, &mut backend, &request(1)).expect("starts");

    executor.run().expect("runs");
    let after = executor
        .step()
        .expect("stepping a finished request is not an error");

    assert!(after.committed.is_empty());
    assert_eq!(after.stop, Some(StopReason::MaxTokens));
}

// ------------------------------------------------------------- stall guard

#[test]
fn the_stall_guard_trips_at_the_declared_bound() {
    // Section 12 item 1's mechanism. A graph that commits nothing forever is
    // not an error on any one evaluation -- it is an error on the run of them.
    let limit = 3;
    let graph = compile(&proposing(0, 5, 0));
    let mut backend = backend();
    let mut executor = Executor::start(
        &graph,
        &mut backend,
        &request(20).with_limits(Limits {
            max_consecutive_empty_commits: limit,
            ..Limits::default()
        }),
    )
    .expect("starts");

    for permitted in 0..limit {
        let step = executor.step().unwrap_or_else(|error| {
            panic!("empty commit {permitted} is within the bound: {error}")
        });
        assert!(step.committed.is_empty());
    }

    let error = executor.step().expect_err("the bound is exceeded");
    assert_eq!(
        error,
        RunError::Stalled {
            empty_commits: limit + 1,
            limit
        }
    );
}

#[test]
fn a_workflow_declares_its_own_stall_tolerance() {
    // The limits ride on the artifact (D15), so the executor reads them from
    // the graph rather than from whoever happened to call it.
    let source = proposing(0, 5, 0).replace(
        r#""schema_version": 1,"#,
        r#""schema_version": 1,
          "limits": { "max_consecutive_empty_commits": 1, "probe_recording_depth": 1024 },"#,
    );
    let graph = compile(&source);
    assert_eq!(graph.limits().max_consecutive_empty_commits, 1);

    let mut backend = backend();
    let mut executor = Executor::start(&graph, &mut backend, &request(20)).expect("starts");

    executor.step().expect("one empty commit is tolerated");
    assert_eq!(
        executor.step().expect_err("the second is not"),
        RunError::Stalled {
            empty_commits: 2,
            limit: 1
        }
    );
}

// -------------------------------------------------------- the accept fold

/// The decomposition claim under a real commit loop: history is fed by the
/// executor, and the penalty derived from it is a pure function downstream.
const PENALIZED: &str = r#"{
  "schema_version": 1,
  "outputs": [ { "name": "out", "type": "token_seq" } ],
  "nodes": [
    { "id": "src",     "type": "Logits" },
    { "id": "history", "type": "AcceptHistory", "params": { "window": { "value": 8 } } },
    { "id": "penalty", "type": "PenaltyField",
      "params": { "presence": { "value": 4.0 }, "frequency": { "value": 0.0 } } },
    { "id": "apply",   "type": "Apply" },
    { "id": "norm",    "type": "Softmax" },
    { "id": "pick",    "type": "Sample" },
    { "id": "out",     "type": "Output", "params": { "port": { "value": "out" } } }
  ],
  "edges": [
    { "from": { "node": "history", "port": "out" }, "to": { "node": "penalty", "port": "history" } },
    { "from": { "node": "src",     "port": "out" }, "to": { "node": "apply",   "port": "dist" } },
    { "from": { "node": "penalty", "port": "out" }, "to": { "node": "apply",   "port": "field" } },
    { "from": { "node": "apply",   "port": "out" }, "to": { "node": "norm",    "port": "in" } },
    { "from": { "node": "norm",    "port": "out" }, "to": { "node": "pick",    "port": "in" } },
    { "from": { "node": "pick",    "port": "out" }, "to": { "node": "out",     "port": "in" } }
  ]
}"#;

#[test]
fn commit_feeds_the_accept_fold_and_a_penalty_pushes_the_run_apart() {
    // `AcceptHistory` sees a token only because the executor committed it, and
    // a presence penalty of 4 nats is enough that repeating a token is no
    // longer the likely outcome. Without the fold, every token would be drawn
    // from the same distribution.
    let graph = compile(PENALIZED);
    let mut backend = backend();
    let mut executor = Executor::start(&graph, &mut backend, &request(12)).expect("starts");

    let done = executor.run().expect("runs");
    let distinct: std::collections::BTreeSet<_> = done.tokens.iter().copied().collect();

    assert_eq!(done.tokens.len(), 12);
    assert!(
        distinct.len() > 1,
        "a penalty fed by commit should not produce twelve of one token: {:?}",
        done.tokens
    );
}

#[test]
fn a_multi_token_chunk_reaches_the_fold_one_token_at_a_time() {
    // Section 4.3: `accept` is a sequential fold and the executor owns the
    // loop, so a node cannot see a chunk out of order. Three tokens committed
    // at once must leave the history three entries longer.
    let source = PENALIZED.replace(
        r#"{ "id": "pick",    "type": "Sample" },"#,
        r#"{ "id": "pick",    "type": "Sample" },
    { "id": "draft",   "type": "MultiTokenSource",
      "params": { "count": { "value": 3 }, "token": { "value": 4 }, "stride": { "value": 1 } } },"#,
    );
    let source = source.replace(
        r#"{ "from": { "node": "pick",    "port": "out" }, "to": { "node": "out",     "port": "in" } }"#,
        r#"{ "from": { "node": "draft",   "port": "out" }, "to": { "node": "out",     "port": "in" } }"#,
    );

    let graph = compile(&source);
    let mut backend = backend();
    let mut executor = Executor::start(&graph, &mut backend, &request(6)).expect("starts");

    let done = executor.run().expect("runs");

    assert_eq!(done.tokens, vec![4, 5, 6, 4, 5, 6]);
    assert_eq!(done.evaluations, 2);
}

// ------------------------------------------------------------ buffer reuse

#[test]
fn buffers_are_recycled_rather_than_accumulated() {
    // Every evaluation ends with the pool empty -- `evaluate` asserts it -- so
    // a long run holds no more buffers at once than a short one. This is the
    // observable half of that: peak occupancy does not grow with token count.
    let peak = |max_tokens| {
        let graph = compile(PENALIZED);
        let mut backend = backend();
        let mut executor =
            Executor::start(&graph, &mut backend, &request(max_tokens)).expect("starts");
        executor.run().expect("runs");
        executor.stats().peak_live_dists
    };

    assert_eq!(peak(2), peak(40));
}

// ---------------------------------------------------------------- prefixes

#[test]
fn a_fresh_request_clears_whatever_the_last_one_left() {
    // The default, and what section 8's reproducibility rests on: a request
    // conditioned on its own prompt and nothing else.
    let graph = compile(CHAIN);
    let mut backend = backend();

    Executor::start(&graph, &mut backend, &request(5))
        .expect("starts")
        .run()
        .expect("runs");
    Executor::start(&graph, &mut backend, &request(3))
        .expect("starts")
        .run()
        .expect("runs");

    let live = backend.live();
    assert_eq!(
        backend.position(live).expect("exists"),
        PROMPT.len() + 3,
        "the second request's sequence holds its own prompt and its own tokens"
    );
}

#[test]
fn a_continued_request_extends_the_sequence_instead_of_replacing_it() {
    // What a second turn of a conversation needs: the prompt names only the
    // tokens that follow what is already there, so the prefill is one turn's
    // rather than the whole conversation's.
    let graph = compile(CHAIN);
    let mut backend = backend();

    let first = Executor::start(&graph, &mut backend, &request(5))
        .expect("starts")
        .run()
        .expect("runs")
        .tokens;

    let second = {
        let mut executor = Executor::start(
            &graph,
            &mut backend,
            &Request::new(vec![7], 4).with_seed(11).continuing(),
        )
        .expect("starts");
        executor.run().expect("runs").tokens
    };

    let live = backend.live();
    assert_eq!(
        backend.position(live).expect("exists"),
        PROMPT.len() + first.len() + 1 + second.len(),
        "prompt, first request's tokens, the continuation's own prompt, then its tokens"
    );
}

#[test]
fn a_continuation_of_nothing_is_an_ordinary_request() {
    // Continuing an empty sequence is not a special case: the kept prefix is
    // just zero tokens long.
    let graph = compile(CHAIN);
    let mut backend = backend();

    let done = {
        let mut executor = Executor::start(
            &graph,
            &mut backend,
            &Request::new(PROMPT.to_vec(), 3).with_seed(11).continuing(),
        )
        .expect("starts");
        executor.run().expect("runs")
    };

    assert_eq!(done.tokens.len(), 3);
    let live = backend.live();
    assert_eq!(backend.position(live).expect("exists"), PROMPT.len() + 3);
}

// ------------------------------------------------------------ the boundary

#[test]
fn an_empty_prompt_is_refused() {
    // A forward pass over an empty batch is not a thing, and the graph has
    // nothing to shape until one has run.
    let graph = compile(CHAIN);
    let mut backend = backend();

    let error = Executor::start(&graph, &mut backend, &Request::new(Vec::new(), 4))
        .expect_err("an empty prompt cannot start");

    assert_eq!(error, StartError::EmptyPrompt);
}

#[test]
fn a_graph_with_no_sink_cannot_be_executed() {
    // Root conformance is checked at load for a workflow compiled as a root.
    // A workflow compiled as an *embeddable* one has not been asked, so the
    // executor asks here rather than picking an arbitrary node to read from.
    const HEADLESS: &str = r#"{
      "schema_version": 1,
      "nodes": [
        { "id": "src",  "type": "Logits" },
        { "id": "norm", "type": "Softmax" }
      ],
      "edges": [
        { "from": { "node": "src", "port": "out" }, "to": { "node": "norm", "port": "in" } }
      ]
    }"#;
    let graph = compile_root_free(HEADLESS);
    let mut backend = backend();

    let error = Executor::start(&graph, &mut backend, &request(4))
        .expect_err("nothing names the tokens to commit");

    assert_eq!(error, StartError::NotRootConforming { found: 0 });
}

/// Compiles without section 4.6's root conformance profile, which is the only
/// way to obtain a graph with no `Output` at all.
fn compile_root_free(source: &str) -> CompiledGraph {
    sgraph_exec::compile(&harness::parse(source), &palette::registry(), &NoSubgraphs)
        .unwrap_or_else(|errors| panic!("should compile as a subgraph, got {errors:#?}"))
}

// ------------------------------------------------------------ the whole loop

/// Mirostat, run by the executor rather than by a test harness.
const MIROSTAT: &str = r#"{
  "schema_version": 1,
  "arguments": [
    { "name": "tau", "type": "float", "default": 3.0, "range": { "min": 0.1, "max": 10.0 } },
    { "name": "eta", "type": "float", "default": 0.5, "range": { "min": 0.0, "max": 2.0 } }
  ],
  "outputs": [ { "name": "out", "type": "token_seq" } ],
  "nodes": [
    { "id": "src",    "type": "Logits" },
    { "id": "norm",   "type": "Softmax" },
    { "id": "gate",   "type": "Top-K" },
    { "id": "renorm", "type": "Softmax" },
    { "id": "pick",   "type": "Sample" },
    { "id": "probe",  "type": "Surprisal" },
    { "id": "ctrl",   "type": "PI Controller",
      "params": { "target": { "$arg": "tau" }, "ki": { "$arg": "eta" },
                  "bias": { "value": 20.0 }, "integral_limit": { "value": 18.0 } } },
    { "id": "out",    "type": "Output", "params": { "port": { "value": "out" } } }
  ],
  "edges": [
    { "from": { "node": "src",    "port": "out" }, "to": { "node": "norm",   "port": "in" } },
    { "from": { "node": "norm",   "port": "out" }, "to": { "node": "gate",   "port": "in" } },
    { "from": { "node": "gate",   "port": "out" }, "to": { "node": "renorm", "port": "in" } },
    { "from": { "node": "renorm", "port": "out" }, "to": { "node": "pick",   "port": "in" } },
    { "from": { "node": "renorm", "port": "out" }, "to": { "node": "probe",  "port": "in" } },
    { "from": { "node": "pick",   "port": "out" }, "to": { "node": "probe",  "port": "token" } },
    { "from": { "node": "probe",  "port": "out" }, "to": { "node": "ctrl",   "port": "in" } },
    { "from": { "node": "ctrl",   "port": "out" }, "to": { "node": "gate",   "port": "k" } },
    { "from": { "node": "pick",   "port": "out" }, "to": { "node": "out",    "port": "in" } }
  ]
}"#;

#[test]
fn a_feedback_loop_survives_the_commit_path() {
    // The controller's input comes from a node scheduled *after* it, which only
    // works because the token loop belongs here. Running it through the real
    // executor is what shows the delay and the commit path agree: `accept`
    // folds the pending error in, and the next evaluation reads it.
    let graph = compile(MIROSTAT);
    let mut backend = backend();
    let mut executor = Executor::start(
        &graph,
        &mut backend,
        &Request::new(PROMPT.to_vec(), 16)
            .with_seed(11)
            .with_args(args(&[("tau", 3.0), ("eta", 0.5)])),
    )
    .expect("starts");

    let done = executor.run().expect("the loop closes and runs");

    assert_eq!(done.tokens.len(), 16);
    assert_eq!(done.evaluations, 16);
}

#[test]
fn a_graph_taking_no_arguments_still_resolves_its_parameters() {
    let graph = compile(CHAIN);
    let mut backend = backend();
    let mut executor =
        Executor::start(&graph, &mut backend, &request(1).with_args(no_args())).expect("starts");

    assert_eq!(executor.run().expect("runs").tokens.len(), 1);
}
