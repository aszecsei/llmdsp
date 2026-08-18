//! What the user is told about a workflow before it runs.
//!
//! Two things, and the second is why this is a module rather than a `println!`.
//!
//! Faults are reported *all at once*, because the fatal / non-fatal split
//! exists precisely so a graph mid-edit can be told everything wrong with it in
//! one pass instead of one error per run.
//!
//! Cost is reported per class rather than as one number. Section 4.4 names
//! forward passes per token as the figure that must be legible before a graph
//! runs; section 5.1 asks for sorts and copies alongside it. Collapsing them
//! into a score would need a weight table nobody has measured.

use sgraph_exec::{CompiledGraph, LoadError};

/// Prints every fault, and says whether anything can run afterwards.
///
/// A fatal error arrives alone -- nothing after it is trustworthy enough to
/// report -- so the count is worth saying out loud only when there is more than
/// one.
pub fn faults(errors: &[LoadError]) {
    match errors.len() {
        0 => {}
        1 => eprintln!("1 problem:"),
        n => eprintln!("{n} problems:"),
    }
    for (position, error) in errors.iter().enumerate() {
        eprintln!("  {}. {error}", position + 1);
    }
    if errors.iter().any(LoadError::is_fatal) {
        eprintln!(
            "\nThis one is fatal: nothing after it can be checked, so there may be more to \
             find once it is fixed."
        );
    }
}

/// Section 5.1's cost meter, before a single token is generated.
pub fn cost(graph: &CompiledGraph) {
    let cost = graph.cost();
    println!("nodes             {}", graph.len());
    // Not the same number: a scheduled sort is an operation with no node behind
    // it, and a node whose sort was elided is a node with one fewer operation.
    println!("operations        {}", cost.operations());
    println!("forward passes    {} per token", cost.forward_passes());
    println!("candidate sorts   {}", cost.sorts);
    println!("candidate copies  {}", cost.copies);

    // Where the sorts land is the actionable half: a full sort of a 128k
    // vocabulary and a partial sort of forty are the same line in a summary and
    // nothing alike in a profile.
    for (node, requirement) in graph.sorts() {
        println!(
            "  sort {requirement:?} before {} ({})",
            node.path(),
            node.node().declaration().type_name
        );
    }
}
