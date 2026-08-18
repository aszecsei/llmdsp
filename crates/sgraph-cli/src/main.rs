//! The M0 runner: `run`, `validate`, `hash` (step 9).
//!
//! Three questions a sampler graph raises before anyone trusts it. What does it
//! do? Is it well formed, and what will it cost? And which artifact, exactly,
//! produced this output? The last one is `hash`, and it is why D15 exists.

mod chat;
mod report;
mod run;
mod source;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use sgraph_exec::{Backend, LoadError, palette};
use sgraph_llama::{ContextParams, LlamaBackend, LogLevel, Model};

use crate::source::Source;

#[derive(Parser)]
#[command(
    name = "sgraph",
    version,
    about = "Run, check, and pin sampler graphs."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,

    /// Everything llama.cpp has to say about loading the model.
    #[arg(long, short, global = true, conflicts_with = "quiet")]
    verbose: bool,

    /// Nothing from llama.cpp, not even warnings.
    #[arg(long, short, global = true)]
    quiet: bool,
}

#[derive(Subcommand)]
enum Command {
    /// Generate from a model, shaped by a workflow.
    Run(run::Args),

    /// Hold a conversation, shaped by a workflow.
    Chat(chat::Args),

    /// Load a workflow and report everything wrong with it.
    Validate(ValidateArgs),

    /// Print a workflow's content hash (D15).
    Hash(HashArgs),
}

#[derive(Debug, clap::Args)]
struct ValidateArgs {
    workflow: PathBuf,

    /// A workflow a subgraph reference may resolve to. Repeatable.
    #[arg(long = "subgraph", value_name = "FILE")]
    subgraphs: Vec<PathBuf>,

    /// Also check what the workflow requires against what this model provides
    /// (section 6.3). Loads the model, so it is opt-in.
    #[arg(long, short)]
    model: Option<PathBuf>,

    /// Check as an embeddable subgraph rather than as a root.
    ///
    /// Root conformance is a property of the interface, not of the file
    /// (section 4.6): a workflow that declares inputs is a perfectly good
    /// subgraph and only fails as a root.
    #[arg(long)]
    embeddable: bool,
}

#[derive(Debug, clap::Args)]
struct HashArgs {
    workflow: PathBuf,

    /// Print the first twelve hex digits. Never use this for identity.
    #[arg(long)]
    short: bool,
}

fn main() -> Result<ExitCode> {
    let cli = Cli::parse();

    // Set before anything loads a model, which is where llama.cpp produces
    // several hundred lines of tensor inventory and backend probing. A caller
    // streaming a generation cannot filter that after the fact.
    sgraph_llama::set_log_level(match (cli.verbose, cli.quiet) {
        (true, _) => LogLevel::Everything,
        (_, true) => LogLevel::Silent,
        _ => LogLevel::Warnings,
    });

    match cli.command {
        Command::Run(args) => run::execute(&args).map(|()| ExitCode::SUCCESS),
        Command::Chat(args) => chat::execute(&args).map(|()| ExitCode::SUCCESS),
        Command::Validate(args) => validate(&args),
        Command::Hash(args) => hash(&args).map(|()| ExitCode::SUCCESS),
    }
}

/// Reports every fault at once, then the cost of what survived.
///
/// Exits non-zero when the workflow will not run, so this is usable in a
/// pre-commit hook without parsing its output.
fn validate(args: &ValidateArgs) -> Result<ExitCode> {
    let source = Source::read(&args.workflow, &args.subgraphs)?;
    let registry = palette::registry();

    let loaded = if args.embeddable {
        sgraph_exec::load(&source.workflow, &registry, &source.library)
    } else {
        sgraph_exec::load_root(&source.workflow, &registry, &source.library)
    };

    // A fatal error comes back on its own, because nothing after it could be
    // checked. Rendering it in the same shape as the rest means a caller has
    // one thing to read either way.
    let loaded = match loaded {
        Ok(loaded) => loaded,
        Err(fatal) => {
            report::faults(&[fatal]);
            return Ok(ExitCode::FAILURE);
        }
    };

    let mut faults = loaded.errors().to_vec();
    if let Some(path) = &args.model {
        faults.extend(against_model(&source, path)?);
    }
    if !faults.is_empty() {
        report::faults(&faults);
        return Ok(ExitCode::FAILURE);
    }

    println!("{}", source.hash()?.as_str());
    match loaded.into_runnable() {
        Ok(graph) => report::cost(&graph),
        Err(errors) => {
            // Unreachable via the checks above; reported rather than
            // unwrapped, because a panic here would be the least useful
            // possible way to learn that the two disagreed.
            report::faults(&errors);
            return Ok(ExitCode::FAILURE);
        }
    }
    Ok(ExitCode::SUCCESS)
}

/// Section 6.3, asked of a specific model.
fn against_model(source: &Source, path: &Path) -> Result<Vec<LoadError>> {
    let model =
        Model::load(path, 0).with_context(|| format!("could not load {}", path.display()))?;
    // A single sequence and a minimal context: nothing here decodes, and the
    // capabilities being checked are properties of the model and of the slot
    // count, both of which are known without a large allocation.
    let context = sgraph_llama::Context::new(
        &model,
        ContextParams {
            n_ctx: 32,
            n_seq_max: 1,
            n_batch: 32,
        },
    )?;
    let backend = LlamaBackend::new(&model, context);
    Ok(sgraph_exec::check_capabilities(
        &source.workflow,
        backend.capabilities(),
    ))
}

/// The artifact's identity (D15).
///
/// Over the parsed workflow rather than the file bytes, so reformatting the
/// JSON does not change it and reordering a key does not either.
fn hash(args: &HashArgs) -> Result<()> {
    let source = Source::read(&args.workflow, &[])?;
    let hash = source.hash()?;

    // A subgraph reference stores the child's hash inline, so canonicalizing
    // the parent already covers it -- but only if the child on disk is the one
    // the parent pinned, which nothing has checked here.
    if !source.workflow.subgraph_refs().is_empty() {
        eprintln!(
            "note: this workflow embeds {} subgraph(s) by hash; `validate --subgraph` is what \
             checks the files on disk still match",
            source.workflow.subgraph_refs().len()
        );
    }

    if args.short {
        println!("{}", hash.short());
    } else {
        println!("{}", hash.as_str());
    }
    Ok(())
}
