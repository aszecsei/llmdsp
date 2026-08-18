//! `sgraph run`: generate from a model, shaped by a workflow.
//!
//! # Where the checks happen, and why they are in this order
//!
//! Parse, then load, then check against the model, then run. Loading asks
//! whether the workflow is coherent; `check_capabilities` asks whether *this*
//! model can run it, and the same file may pass against one model and fail
//! against another. Section 6.3 requires that second question be answered
//! before generation rather than "at token 200 with a garbled generation", and
//! this is the only caller in the codebase that is in a position to ask it.
//!
//! # stdout is the generation, stderr is the commentary
//!
//! So `sgraph run ... > out.txt` gives the text and nothing else, and a
//! progress note never lands in a golden fixture.

use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use sgraph_exec::{Backend, Executor, Request, StopReason, TokenId, palette};
use sgraph_llama::{ContextParams, Detokenizer, LlamaBackend, Model};

use crate::report;
use crate::source::{Source, parse_args};

#[derive(Debug, clap::Args)]
pub struct Args {
    /// The GGUF to sample from.
    #[arg(long, short)]
    pub model: PathBuf,

    /// The workflow deciding how to sample.
    #[arg(long, short)]
    pub workflow: PathBuf,

    /// Text to condition on.
    #[arg(long, short)]
    pub prompt: String,

    /// A workflow a subgraph reference may resolve to. Repeatable.
    #[arg(long = "subgraph", value_name = "FILE")]
    pub subgraphs: Vec<PathBuf>,

    /// A workflow argument, as `name=value`. Repeatable.
    #[arg(long = "arg", value_name = "NAME=VALUE")]
    pub arguments: Vec<String>,

    #[arg(long, default_value_t = 128)]
    pub max_tokens: usize,

    /// Fixes every RNG stream in the graph: one seed, one completion.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,

    /// A token id that ends generation. Repeatable, and additional to the
    /// model's own end-of-sequence token.
    #[arg(long = "stop", value_name = "TOKEN")]
    pub stop: Vec<TokenId>,

    /// Generate past the tokens the model uses to end a generation.
    #[arg(long)]
    pub ignore_eos: bool,

    /// Context window. The same default `chat` uses, so the two do not
    /// surprise each other.
    #[arg(long, default_value_t = 8192)]
    pub ctx: u32,

    /// Sequence slots. Fixed at context creation, so it bounds the lookahead
    /// depth a workflow may declare.
    #[arg(long, default_value_t = 1)]
    pub seq_max: u32,

    /// Layers to offload. Negative offloads all of them; zero is CPU only.
    #[arg(long, default_value_t = -1, allow_negative_numbers = true)]
    pub gpu_layers: i32,

    /// Emit one JSON record instead of streaming text.
    ///
    /// Everything needed to reproduce the completion: the workflow hash, the
    /// seed, the resolved arguments, and the tokens.
    #[arg(long)]
    pub json: bool,
}

pub fn execute(args: &Args) -> Result<()> {
    let source = Source::read(&args.workflow, &args.subgraphs)?;
    let hash = source.hash()?;

    let model = Model::load(&args.model, args.gpu_layers)
        .with_context(|| format!("could not load {}", args.model.display()))?;
    let context = sgraph_llama::Context::new(
        &model,
        ContextParams {
            n_ctx: args.ctx,
            n_seq_max: args.seq_max,
            ..ContextParams::default()
        },
    )?;
    let mut backend = LlamaBackend::new(&model, context);

    // Section 6.3: does *this* model satisfy what the workflow requires?
    let unmet = sgraph_exec::check_capabilities(&source.workflow, backend.capabilities());
    if !unmet.is_empty() {
        report::faults(&unmet);
        bail!("this model cannot run this workflow");
    }

    let graph = sgraph_exec::compile_root(&source.workflow, &palette::registry(), &source.library)
        .map_err(|errors| {
            report::faults(&errors);
            anyhow::anyhow!("this workflow cannot run")
        })?;

    let resolved = parse_args(&source.workflow, &args.arguments)?;
    let prompt = model.vocab().tokenize(&args.prompt, true)?;

    let mut request = Request::new(prompt.clone(), args.max_tokens)
        .with_seed(args.seed)
        .with_args(resolved.clone())
        .stopping_at(&args.stop);
    if !args.ignore_eos {
        // The whole set rather than EOS alone: a chat-tuned model ends a turn
        // on something that is often neither EOS nor EOT, and stopping only at
        // EOS runs straight through the end of the reply.
        request = request.stopping_at(&model.vocab().end_of_generation_tokens());
    }

    let mut executor = Executor::start(&graph, &mut backend, &request)?;
    let mut detokenizer = Detokenizer::new(model.vocab());
    let mut text = String::new();

    let stop = loop {
        let step = executor.step()?;
        for token in step.committed {
            let piece = detokenizer.push(token);
            if !args.json {
                // Streamed rather than collected, because a chunk is committed
                // the moment the graph produces it and waiting for the whole
                // completion to print it would hide that.
                print!("{piece}");
                std::io::stdout().flush()?;
            }
            text.push_str(&piece);
        }
        if let Some(stop) = step.stop {
            break stop;
        }
    };
    text.push_str(&detokenizer.flush());

    if args.json {
        let record = serde_json::json!({
            "workflow": hash.as_str(),
            "seed": args.seed,
            "arguments": resolved,
            "prompt_tokens": prompt,
            "tokens": executor.tokens(),
            "text": text,
            "stop": describe(stop),
            "evaluations": executor.evaluations(),
        });
        println!("{}", serde_json::to_string_pretty(&record)?);
    } else {
        println!();
        eprintln!(
            "\n{} tokens in {} evaluations, {}",
            executor.tokens().len(),
            executor.evaluations(),
            describe(stop)
        );
    }
    Ok(())
}

fn describe(stop: StopReason) -> String {
    match stop {
        StopReason::StopToken(token) => format!("stopped at token {token}"),
        StopReason::MaxTokens => "reached the token limit".to_string(),
    }
}
