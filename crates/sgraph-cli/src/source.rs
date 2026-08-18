//! Reading workflows off disk (section 4.6, D8).
//!
//! There is one format, so a subgraph is a workflow file like any other. What
//! differs is how it is loaded: a root is checked against the conformance
//! profile, a child only has to be coherent. That distinction lives in
//! `sgraph-exec`; this module's job is to get the files into memory and to
//! index the children by the hash a reference has to pin.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use sgraph_exec::WorkflowLibrary;
use sgraph_format::{ArgType, ArgValue, ContentHash, ResolvedArgs, Workflow};

/// A workflow and everything it can embed.
pub struct Source {
    pub workflow: Workflow,
    pub library: WorkflowLibrary,
}

impl Source {
    /// Reads the root and each subgraph, keying the children by their actual
    /// content hash.
    ///
    /// Nothing checks here that a `$ref` resolves; expansion reports a missing
    /// or mismatched child by hash, which is a better message than anything
    /// this could produce from a file list.
    pub fn read(root: &Path, subgraphs: &[PathBuf]) -> Result<Self> {
        let mut library = WorkflowLibrary::new();
        for path in subgraphs {
            library.insert(parse(path)?);
        }
        Ok(Self {
            workflow: parse(root)?,
            library,
        })
    }

    pub fn hash(&self) -> Result<ContentHash> {
        ContentHash::of(&self.workflow).context("workflow could not be canonicalized for hashing")
    }
}

fn parse(path: &Path) -> Result<Workflow> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("could not read {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("could not parse {}", path.display()))
}

/// Turns `--arg name=value` into the argument map a request carries.
///
/// Parsed against the *declaration* rather than guessed from the text, so
/// `--arg k=1` is an int where the workflow says int and a float where it says
/// float, instead of depending on whether the user happened to type a decimal
/// point.
pub fn parse_args(workflow: &Workflow, supplied: &[String]) -> Result<ResolvedArgs> {
    let mut values: BTreeMap<String, ArgValue> = BTreeMap::new();

    for entry in supplied {
        let Some((name, text)) = entry.split_once('=') else {
            bail!("expected --arg name=value, got {entry:?}");
        };
        let Some(decl) = workflow.find_argument(name) else {
            let declared: Vec<&str> = workflow
                .arguments
                .iter()
                .map(|argument| argument.name.as_str())
                .collect();
            bail!(
                "this workflow declares no argument {name:?}; it declares {}",
                if declared.is_empty() {
                    "none".to_string()
                } else {
                    declared.join(", ")
                }
            );
        };

        let value =
            match decl.ty {
                ArgType::Bool => ArgValue::Bool(text.parse().with_context(|| {
                    format!("argument {name:?} is a bool, and {text:?} is not")
                })?),
                ArgType::Int => ArgValue::Int(text.parse().with_context(|| {
                    format!("argument {name:?} is an int, and {text:?} is not")
                })?),
                ArgType::Float => ArgValue::Float(text.parse().with_context(|| {
                    format!("argument {name:?} is a float, and {text:?} is not")
                })?),
            };
        values.insert(name.to_string(), value);
    }

    // Ranges, derived expressions, and anything left unsupplied are the
    // format's business, not the parser's.
    sgraph_format::resolve(&workflow.arguments, &values).map_err(Into::into)
}
