//! `sgraph chat`: a conversation, shaped by a workflow.
//!
//! # What this is, and what it is deliberately not
//!
//! Each turn is an independent request over a shared KV cache. That is the
//! shape a `/v1/chat/completions` endpoint has: the client sends the whole
//! message list and gets one completion back, and the server holds no sampler
//! state between calls -- prefix caching is an optimization on the model's
//! memory and nothing else. Building the REPL that way now means the endpoint
//! later is the same code with a different front door, rather than a rewrite of
//! whatever a stateful REPL turned into.
//!
//! The visible consequence is that node state does not span turns. A penalty
//! fed by `AcceptHistory` sees the reply it is inside and not the conversation
//! around it, and a controller's integral starts each reply at rest. For a
//! stateless endpoint that is the correct semantics rather than a shortcoming;
//! a graph that wants conversation-scoped memory needs a node whose state the
//! *session* owns, which is not something M0 has a place for.
//!
//! # Reusing the cache without pretending to understand it
//!
//! Every turn renders the whole conversation and tokenizes it, then keeps
//! whatever leading run of tokens the sequence already holds and decodes only
//! the rest. Comparing tokens rather than trusting the template is what makes
//! this safe: detokenizing a reply and re-tokenizing it is not the identity, so
//! the shared prefix is usually a little shorter than "everything before this
//! turn", and finding that out by comparison costs nothing.

use std::io::{BufRead, Write};
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use sgraph_exec::{Backend, CompiledGraph, Executor, Request, TokenId, palette};
use sgraph_llama::{ChatMessage, ContextParams, Detokenizer, LlamaBackend, Model};

use crate::report;
use crate::source::{Source, parse_args};

#[derive(Debug, clap::Args)]
pub struct Args {
    /// The GGUF to chat with. It needs a chat template, which is to say it
    /// needs to be a chat model.
    #[arg(long, short)]
    pub model: PathBuf,

    /// The workflow deciding how to sample each reply.
    #[arg(long, short)]
    pub workflow: PathBuf,

    /// A workflow a subgraph reference may resolve to. Repeatable.
    #[arg(long = "subgraph", value_name = "FILE")]
    pub subgraphs: Vec<PathBuf>,

    /// A workflow argument, as `name=value`. Repeatable.
    #[arg(long = "arg", value_name = "NAME=VALUE")]
    pub arguments: Vec<String>,

    /// The system message the conversation opens with.
    #[arg(long, short)]
    pub system: Option<String>,

    /// The longest a single reply may run.
    #[arg(long, default_value_t = 512)]
    pub max_tokens: usize,

    /// Fixes the whole session: the same seed and the same messages produce the
    /// same transcript.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,

    /// Context window. A conversation accumulates, so this is the ceiling on
    /// how long one can get before it has to be reset.
    #[arg(long, default_value_t = 8192)]
    pub ctx: u32,

    /// Layers to offload. Negative offloads all of them; zero is CPU only.
    #[arg(long, default_value_t = -1, allow_negative_numbers = true)]
    pub gpu_layers: i32,
}

pub fn execute(args: &Args) -> Result<()> {
    let source = Source::read(&args.workflow, &args.subgraphs)?;
    let model = Model::load(&args.model, args.gpu_layers)
        .with_context(|| format!("could not load {}", args.model.display()))?;

    if model.chat_template().is_none() {
        bail!(
            "{} carries no chat template, so it has no turn structure to render. `sgraph run` \
             continues a plain prompt, which is what a base model is for",
            args.model.display()
        );
    }

    let context = sgraph_llama::Context::new(
        &model,
        ContextParams {
            n_ctx: args.ctx,
            n_seq_max: 1,
            ..ContextParams::default()
        },
    )?;
    let mut backend = LlamaBackend::new(&model, context);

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
    let ends_a_turn = model.vocab().end_of_generation_tokens();

    let mut session = Session {
        messages: args.system.iter().map(ChatMessage::system).collect(),
        in_sequence: Vec::new(),
        turn: 0,
    };
    let opening = session.messages.len();

    eprintln!(
        "{} tokens of context, replying through {}. /reset clears the conversation, /exit ends it.",
        args.ctx,
        args.workflow.display()
    );

    let stdin = std::io::stdin();
    let mut line = String::new();
    loop {
        eprint!("\n> ");
        std::io::stderr().flush()?;

        line.clear();
        if stdin.lock().read_line(&mut line)? == 0 {
            eprintln!();
            break;
        }
        match line.trim() {
            "" => continue,
            "/exit" | "/quit" => break,
            "/reset" => {
                session.messages.truncate(opening);
                session.in_sequence.clear();
                session.turn = 0;
                let live = backend.live();
                backend.truncate(live, 0)?;
                eprintln!("(cleared)");
                continue;
            }
            message => session.messages.push(ChatMessage::user(message)),
        }

        // A failed turn ends the turn, not the session -- but it can leave the
        // model's memory holding part of a prefill, so the conversation is
        // dropped back to a state nothing is assumed about.
        if let Err(error) = session.reply(
            &model,
            &mut backend,
            &graph,
            &resolved,
            &ends_a_turn,
            args.max_tokens,
            args.seed,
        ) {
            eprintln!("\nthis turn failed: {error:#}");
            session.messages.pop();
            session.in_sequence.clear();
            let live = backend.live();
            backend.truncate(live, 0)?;
        }
    }
    Ok(())
}

struct Session {
    messages: Vec<ChatMessage>,
    /// The tokens the model's memory currently holds, so the next turn can tell
    /// how much of its prompt is already there.
    in_sequence: Vec<TokenId>,
    turn: u64,
}

impl Session {
    #[allow(clippy::too_many_arguments)]
    fn reply(
        &mut self,
        model: &Model,
        backend: &mut LlamaBackend<'_>,
        graph: &CompiledGraph,
        arguments: &sgraph_format::ResolvedArgs,
        ends_a_turn: &[TokenId],
        max_tokens: usize,
        seed: u64,
    ) -> Result<()> {
        let wanted = model.tokenize_chat(&self.messages, true)?;
        if wanted.is_empty() {
            bail!("the rendered conversation tokenized to nothing");
        }

        // Never keep the whole thing: the graph reads the row the last decode
        // produced, so the final token has to be one this turn decoded.
        let keep = shared_prefix(&self.in_sequence, &wanted).min(wanted.len() - 1);
        let live = backend.live();
        backend.truncate(live, keep)?;

        let request = Request::new(wanted[keep..].to_vec(), max_tokens)
            .continuing()
            .with_seed(turn_seed(seed, self.turn))
            .with_args(arguments.clone())
            .stopping_at(ends_a_turn);

        let mut detokenizer = Detokenizer::new(model.vocab());
        let mut reply = String::new();
        let mut executor = Executor::start(graph, backend, &request)?;

        loop {
            let step = executor.step()?;
            for token in step.committed {
                let piece = detokenizer.push(token);
                print!("{piece}");
                std::io::stdout().flush()?;
                reply.push_str(&piece);
            }
            if step.stop.is_some() {
                break;
            }
        }
        reply.push_str(&detokenizer.flush());
        println!();

        let generated = executor.tokens().to_vec();
        eprintln!("({} tokens, {keep} reused)", generated.len());

        self.in_sequence = wanted;
        self.in_sequence.extend_from_slice(&generated);
        self.messages.push(ChatMessage::assistant(reply));
        self.turn += 1;
        Ok(())
    }
}

/// How much of `wanted` the sequence already holds.
fn shared_prefix(have: &[TokenId], wanted: &[TokenId]) -> usize {
    have.iter().zip(wanted).take_while(|(a, b)| a == b).count()
}

/// The seed for one turn of a session.
///
/// Not the session seed itself: a request rebuilds its RNG streams from word
/// zero, so every turn would draw the same sequence of variates from the same
/// stream. The distributions differ, so the tokens do too, but the correlation
/// is real and costs nothing to remove. Derived rather than random, so a
/// session with a fixed seed still replays exactly.
///
/// SplitMix64's finalizer over the turn index times the 64-bit golden ratio,
/// which is the standard way to spread a small counter across the whole word.
fn turn_seed(session: u64, turn: u64) -> u64 {
    let mut z = session ^ turn.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_in_the_sequence_means_nothing_to_reuse() {
        assert_eq!(shared_prefix(&[], &[1, 2, 3]), 0);
    }

    #[test]
    fn a_continued_conversation_reuses_its_own_opening() {
        // The ordinary case: this turn's prompt begins with the last one.
        assert_eq!(shared_prefix(&[1, 2, 3], &[1, 2, 3, 4, 5]), 3);
    }

    #[test]
    fn the_prefix_stops_at_the_first_difference() {
        // What a re-tokenized reply does: the text is the same and the tokens
        // are not, from some point onward.
        assert_eq!(shared_prefix(&[1, 2, 9, 4], &[1, 2, 3, 4]), 2);
    }

    #[test]
    fn a_sequence_longer_than_the_prompt_reuses_only_the_prompt() {
        // After `/reset`, or after a turn was edited away.
        assert_eq!(shared_prefix(&[1, 2, 3, 4], &[1, 2]), 2);
    }

    #[test]
    fn each_turn_draws_from_a_different_stream() {
        let seeds: std::collections::BTreeSet<u64> =
            (0..8).map(|turn| turn_seed(11, turn)).collect();
        assert_eq!(seeds.len(), 8, "a turn index must not collide with another");
    }

    #[test]
    fn a_session_seed_replays_exactly() {
        assert_eq!(turn_seed(11, 3), turn_seed(11, 3));
        assert_ne!(turn_seed(11, 3), turn_seed(12, 3));
    }
}
