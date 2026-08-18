//! `LlamaBackend` against a real model (step 8).
//!
//! Every test here is `#[ignore]`d, because every one of them needs a GGUF that
//! is not in the repository and a forward pass that is not free. That is the
//! whole reason `FakeBackend` exists: the graph semantics are checked in
//! `sgraph-exec` in milliseconds, and what is left over -- the things only a
//! real model can answer -- is here.
//!
//! ```text
//! cargo test -p sgraph-llama -- --ignored
//! SGRAPH_TEST_MODEL=/path/to/model.gguf cargo test -p sgraph-llama -- --ignored
//! ```

use std::path::PathBuf;

use sgraph_exec::{Backend, BackendError, Executor, LogitsFor, NoSubgraphs, Request, palette};
use sgraph_llama::{ChatMessage, Context, ContextParams, LlamaBackend, Model};

/// Where the model comes from. An env var first, so the suite is not tied to
/// one file; the checked-in default is the model the M0 work has been run
/// against.
fn model_path() -> PathBuf {
    std::env::var("SGRAPH_TEST_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("../../models/MiniCPM5-1B-Q8_0.gguf"))
}

fn model() -> Model {
    let path = model_path();
    Model::load(&path, gpu_layers()).unwrap_or_else(|error| {
        panic!(
            "these tests need a model; set SGRAPH_TEST_MODEL or place one at {}: {error}",
            path.display()
        )
    })
}

/// CPU by default, so a machine without CUDA still runs the suite. Section 8's
/// byte-identical criteria are per-backend for exactly this reason: CPU and
/// CUDA reduce in different orders and their logits differ in the last places.
fn gpu_layers() -> i32 {
    std::env::var("SGRAPH_GPU_LAYERS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0)
}

fn context(model: &Model, params: ContextParams) -> Context<'_> {
    Context::new(model, params).expect("a context of this size fits")
}

fn small() -> ContextParams {
    ContextParams {
        n_ctx: 512,
        n_seq_max: 3,
        n_batch: 512,
    }
}

// ----------------------------------------------------------- capabilities

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn capabilities_describe_the_loaded_model() {
    let model = model();
    let vocab_size = model.vocab().n_tokens() as usize;
    let backend = LlamaBackend::new(&model, context(&model, small()));

    let capabilities = backend.capabilities();
    assert_eq!(capabilities.n_vocab, vocab_size);
    assert_eq!(capabilities.max_parallel_sequences, 3);
    assert!(capabilities.supports_scratch_sequences);
    assert_eq!(
        capabilities.scratch_slots(),
        2,
        "one of the three slots is the live sequence"
    );
    assert!(
        capabilities.vocab_fingerprint.starts_with("sha256:"),
        "{}",
        capabilities.vocab_fingerprint
    );
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn the_vocabulary_fingerprint_does_not_depend_on_the_context() {
    // It identifies what a `dist` is scoped to (section 4.2), so two contexts
    // over one model must agree -- otherwise a workflow pinning a vocabulary
    // would pass or fail depending on how the runtime happened to be
    // configured.
    let model = model();
    let wide = LlamaBackend::new(&model, context(&model, small()));
    let narrow = LlamaBackend::new(
        &model,
        context(
            &model,
            ContextParams {
                n_ctx: 256,
                n_seq_max: 1,
                n_batch: 64,
            },
        ),
    );

    assert_eq!(
        wide.capabilities().vocab_fingerprint,
        narrow.capabilities().vocab_fingerprint
    );
}

// -------------------------------------------------------------- decoding

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn a_decoded_prompt_produces_a_distribution_the_model_believes() {
    // The one thing no fake can check: that the row coming back is this
    // model's answer to this prompt, in the order the graph will read it.
    let model = model();
    let prompt = model
        .vocab()
        .tokenize("The capital of France is", true)
        .expect("tokenizes");
    let mut backend = LlamaBackend::new(&model, context(&model, small()));

    let rows = backend
        .decode(backend.live(), &prompt, LogitsFor::Last)
        .expect("decodes");
    assert_eq!(rows, 1, "the ordinary generation step wants one row");

    let logits = backend.logits(0);
    assert_eq!(logits.len(), model.vocab().n_tokens() as usize);

    let peak = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(id, _)| id as i32)
        .expect("a non-empty vocabulary");
    let piece = model.vocab().token_to_piece(peak);
    assert!(
        piece.contains("Paris"),
        "expected the obvious continuation, got {piece:?}"
    );
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn a_prompt_longer_than_the_batch_is_split_transparently() {
    // Splitting is the executor's business only in that it must not be: a
    // caller asks for the last row and gets the last row, however many passes
    // that took.
    let model = model();
    let mut backend = LlamaBackend::new(
        &model,
        context(
            &model,
            ContextParams {
                n_ctx: 512,
                n_seq_max: 1,
                n_batch: 16,
            },
        ),
    );

    let prompt: Vec<i32> = std::iter::repeat_n(model.vocab().bos(), 40).collect();
    let rows = backend
        .decode(backend.live(), &prompt, LogitsFor::Last)
        .expect("splits across passes");

    assert_eq!(rows, 1);
    assert_eq!(
        backend.position(backend.live()).expect("exists"),
        prompt.len(),
        "every chunk landed in the sequence"
    );
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn asking_every_position_for_logits_past_the_batch_is_refused() {
    // A later chunk overwrites the rows an earlier one produced, so returning
    // some of them would be worse than not running.
    let model = model();
    let mut backend = LlamaBackend::new(
        &model,
        context(
            &model,
            ContextParams {
                n_ctx: 512,
                n_seq_max: 1,
                n_batch: 16,
            },
        ),
    );

    let prompt: Vec<i32> = std::iter::repeat_n(model.vocab().bos(), 40).collect();
    let error = backend
        .decode(backend.live(), &prompt, LogitsFor::All)
        .expect_err("cannot be served in one pass");

    assert!(matches!(error, BackendError::Refused { .. }), "{error:?}");
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn every_position_gets_its_own_row() {
    // What a lookahead branch reads (section 4.4): one distribution per input
    // position from a single pass, each of them the model's answer at that
    // point rather than a copy of the last.
    let model = model();
    let prompt = model
        .vocab()
        .tokenize("The capital of France is", true)
        .expect("tokenizes");
    let mut backend = LlamaBackend::new(&model, context(&model, small()));

    let rows = backend
        .decode(backend.live(), &prompt, LogitsFor::All)
        .expect("decodes");
    assert_eq!(rows, prompt.len());

    let first = backend.logits(0).to_vec();
    let last = backend.logits(rows - 1);
    assert_ne!(
        first.as_slice(),
        last,
        "a row per position, not the same row repeated"
    );
}

// ------------------------------------------------------------- sequences

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn truncating_takes_the_tail_back_out() {
    let model = model();
    let prompt: Vec<i32> = std::iter::repeat_n(model.vocab().bos(), 6).collect();
    let mut backend = LlamaBackend::new(&model, context(&model, small()));
    let live = backend.live();
    backend
        .decode(live, &prompt, LogitsFor::Last)
        .expect("decodes");

    backend
        .truncate(live, 2)
        .expect("a partial cut is supported");

    assert_eq!(backend.position(live).expect("exists"), 2);
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn truncating_past_the_end_names_both_lengths() {
    let model = model();
    let prompt: Vec<i32> = std::iter::repeat_n(model.vocab().bos(), 4).collect();
    let mut backend = LlamaBackend::new(&model, context(&model, small()));
    let live = backend.live();
    backend
        .decode(live, &prompt, LogitsFor::Last)
        .expect("decodes");

    let error = backend
        .truncate(live, 9)
        .expect_err("there is no position 9");

    assert_eq!(
        error,
        BackendError::PositionPastEnd {
            seq: live,
            length: 4,
            position: 9
        }
    );
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn a_fork_starts_as_a_copy_and_advancing_it_leaves_the_live_sequence_alone() {
    // Section 4.4's argument for why lookahead may work where `Rollback` could
    // not: a branch is a whole separate sequence, and discarding it is removal
    // of the whole thing rather than of a tail.
    let model = model();
    let prompt: Vec<i32> = std::iter::repeat_n(model.vocab().bos(), 3).collect();
    let mut backend = LlamaBackend::new(&model, context(&model, small()));
    let live = backend.live();
    backend
        .decode(live, &prompt, LogitsFor::Last)
        .expect("decodes");

    let branch = backend.fork(live).expect("a slot is free");
    assert_ne!(branch, live);
    assert_eq!(
        backend.position(branch).expect("exists"),
        3,
        "a fork starts where its parent is"
    );

    backend
        .decode(branch, &[model.vocab().bos()], LogitsFor::Last)
        .expect("decodes into the branch");
    assert_eq!(backend.position(branch).expect("exists"), 4);
    assert_eq!(
        backend.position(live).expect("exists"),
        3,
        "the live sequence is untouched"
    );

    backend.release(branch).expect("a fork can be discarded");
    assert_eq!(
        backend.position(live).expect("exists"),
        3,
        "and discarding it leaves the live sequence where it was"
    );
    assert_eq!(
        backend.position(branch).expect_err("the slot is gone"),
        BackendError::UnknownSequence { seq: branch }
    );
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn a_released_slot_can_be_forked_again() {
    let model = model();
    let mut backend = LlamaBackend::new(&model, context(&model, small()));
    let live = backend.live();
    backend
        .decode(live, &[model.vocab().bos()], LogitsFor::Last)
        .expect("decodes");

    let first = backend.fork(live).expect("a slot is free");
    backend.release(first).expect("discarded");
    let second = backend.fork(live).expect("the slot came back");

    assert_eq!(first, second);
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn forking_past_the_slot_count_is_refused_rather_than_queued() {
    // `n_seq_max` is fixed when the context is created, which is exactly why
    // section 4.4 requires a workflow's lookahead depth to be known at load.
    let model = model();
    let mut backend = LlamaBackend::new(
        &model,
        context(
            &model,
            ContextParams {
                n_ctx: 256,
                n_seq_max: 2,
                n_batch: 256,
            },
        ),
    );
    let live = backend.live();
    backend
        .decode(live, &[model.vocab().bos()], LogitsFor::Last)
        .expect("decodes");

    backend.fork(live).expect("the one scratch slot");
    let error = backend.fork(live).expect_err("and there is not a second");

    assert_eq!(error, BackendError::NoScratchSequence { max: 2 });
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn the_live_sequence_is_not_a_fork_to_discard() {
    let model = model();
    let mut backend = LlamaBackend::new(&model, context(&model, small()));
    let live = backend.live();

    let error = backend.release(live).expect_err("it carries the commit");

    assert!(matches!(error, BackendError::Refused { .. }), "{error:?}");
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn a_sequence_that_was_never_allocated_is_refused() {
    let model = model();
    let backend = LlamaBackend::new(&model, context(&model, small()));

    assert_eq!(
        backend.position(2).expect_err("nothing forked it"),
        BackendError::UnknownSequence { seq: 2 }
    );
}

// ------------------------------------------------------------ end to end

/// The smallest workflow that samples: source, normalize, draw, commit.
const CHAIN: &str = r#"{
  "schema_version": 1,
  "arguments": [
    { "name": "temperature", "type": "float", "default": 0.8,
      "range": { "min": 0.001, "max": 8.0 } }
  ],
  "outputs": [ { "name": "out", "type": "token_seq" } ],
  "nodes": [
    { "id": "src",  "type": "Logits" },
    { "id": "temp", "type": "Temperature", "params": { "value": { "$arg": "temperature" } } },
    { "id": "norm", "type": "Softmax" },
    { "id": "pick", "type": "Sample" },
    { "id": "out",  "type": "Output", "params": { "port": { "value": "out" } } }
  ],
  "edges": [
    { "from": { "node": "src",  "port": "out" }, "to": { "node": "temp", "port": "in" } },
    { "from": { "node": "temp", "port": "out" }, "to": { "node": "norm", "port": "in" } },
    { "from": { "node": "norm", "port": "out" }, "to": { "node": "pick", "port": "in" } },
    { "from": { "node": "pick", "port": "out" }, "to": { "node": "out",  "port": "in" } }
  ]
}"#;

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn the_executor_generates_through_a_real_model() {
    // What step 8 is for: the same executor that runs against `FakeBackend`,
    // now driving llama.cpp. The sequence invariant is asserted inside
    // `Executor::step`, so reaching the end of this at all is most of the
    // claim; the rest is that the tokens are real and render as text.
    let model = model();
    let workflow: sgraph_format::Workflow = serde_json::from_str(CHAIN).expect("parses");
    let graph = sgraph_exec::compile_root(&workflow, &palette::registry(), &NoSubgraphs)
        .unwrap_or_else(|errors| panic!("should compile: {errors:#?}"));

    let prompt = model
        .vocab()
        .tokenize("The capital of France is", true)
        .expect("tokenizes");
    let mut backend = LlamaBackend::new(&model, context(&model, small()));

    let done = {
        let mut executor = Executor::start(
            &graph,
            &mut backend,
            &Request::new(prompt.clone(), 12)
                .with_seed(7)
                // Near zero, so the draw is effectively the peak and the
                // continuation is the model's rather than the sampler's.
                .with_args([("temperature".to_string(), 0.01)].into_iter().collect()),
        )
        .expect("starts");
        executor.run().expect("generates")
    };

    assert_eq!(done.tokens.len(), 12);
    assert_eq!(done.evaluations, 12);
    assert_eq!(
        backend.position(backend.live()).expect("exists"),
        prompt.len() + done.tokens.len(),
        "the model's sequence is the prompt plus what was committed"
    );

    // The check that positions and sequence ids are right rather than merely
    // consistent: a graph fed the wrong row, or tokens committed at the wrong
    // position, still satisfies every structural assertion above and produces
    // text that means nothing.
    let text: String = done
        .tokens
        .iter()
        .map(|token| model.vocab().token_to_piece(*token))
        .collect();
    assert!(
        text.contains("Paris"),
        "expected the obvious continuation, got {text:?}"
    );
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn one_seed_and_one_prompt_reproduce_exactly() {
    // Section 8's floor, against a real model rather than a fake one. Per
    // backend: CPU and CUDA reduce in different orders, so this compares two
    // runs on the same one.
    let model = model();
    let workflow: sgraph_format::Workflow = serde_json::from_str(CHAIN).expect("parses");
    let graph = sgraph_exec::compile_root(&workflow, &palette::registry(), &NoSubgraphs)
        .unwrap_or_else(|errors| panic!("should compile: {errors:#?}"));
    let prompt = model
        .vocab()
        .tokenize("The capital of France is", true)
        .expect("tokenizes");

    let generate = |backend: &mut LlamaBackend<'_>| {
        let mut executor = Executor::start(
            &graph,
            backend,
            &Request::new(prompt.clone(), 8)
                .with_seed(7)
                .with_args([("temperature".to_string(), 0.8)].into_iter().collect()),
        )
        .expect("starts");
        executor.run().expect("generates").tokens
    };

    let mut backend = LlamaBackend::new(&model, context(&model, small()));
    let first = generate(&mut backend);
    let second = generate(&mut backend);

    assert_eq!(first, second);
}

// ------------------------------------------------------------------- chat

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn a_conversation_renders_through_the_models_own_template() {
    let model = model();
    let rendered = model
        .render_chat(
            &[ChatMessage::system("Be brief."), ChatMessage::user("Hello")],
            true,
        )
        .expect("a chat model renders");

    assert!(rendered.contains("Be brief."), "{rendered:?}");
    assert!(rendered.contains("Hello"), "{rendered:?}");
    assert!(
        rendered.trim_end().ends_with("assistant"),
        "an opened reply ends where the assistant starts speaking: {rendered:?}"
    );
}

#[test]
fn a_conversation_is_a_list_of_roles_and_content() {
    // No model needed: the constructors are the whole surface.
    assert_eq!(ChatMessage::user("hi").role, "user");
    assert_eq!(ChatMessage::assistant("ho").content, "ho");
    assert_eq!(ChatMessage::system("x"), ChatMessage::new("system", "x"));
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn a_chat_prompt_begins_with_the_models_bos() {
    // The bug this method exists for. llama.cpp matches a chat template to a
    // built-in family rather than interpreting the model's Jinja, so a template
    // that opens with `bos_token` loses it -- and the tokenizer will not put it
    // back, because it declares `add_bos = false` on the assumption that the
    // template did. Without this the first token the model samples is the end
    // of its own turn.
    let model = model();
    let tokens = model
        .tokenize_chat(&[ChatMessage::user("Hello")], true)
        .expect("renders and tokenizes");

    assert_eq!(tokens.first().copied(), Some(model.vocab().bos()));
    assert_eq!(
        tokens.iter().filter(|t| **t == model.vocab().bos()).count(),
        1,
        "and exactly one, not one per rendering"
    );
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn the_tokens_that_end_a_turn_are_more_than_the_end_of_sequence() {
    // A chat-tuned model ends a turn on something that is usually neither EOS
    // nor EOT, which is why the whole set is what a request stops at.
    let model = model();
    let ending = model.vocab().end_of_generation_tokens();

    assert!(ending.contains(&model.vocab().eos()), "{ending:?}");
    assert!(
        ending.len() > 1,
        "a chat model ends a turn on more than one token: {ending:?}"
    );
}
