//! Sort insertion and elision (sections 5.1, 6.5).
//!
//! Sorting 128k candidates is the expensive thing a graph does that the author
//! did not ask for, so the executor has to do it as rarely and as narrowly as
//! it can -- and section 5.1 needs the answer *before* the graph runs, not as
//! unexplained slowness afterwards.
//!
//! Two claims are under test. That a sort is inserted exactly where the set is
//! not already ordered enough, and that when one is inserted it is sized to
//! everything it will serve rather than to the first node that asked.

mod common;

use common::registry;
use sgraph_exec::{CompiledGraph, NoSubgraphs, SortRequirement, compile_root};
use sgraph_format::Workflow;

fn parse(source: &str) -> Workflow {
    serde_json::from_str(source).expect("workflow should parse")
}

/// A root-conforming chain through the given node ids, in order.
fn chain(stages: &[(&str, &str)]) -> String {
    let mut nodes = vec![r#"{ "id": "logits", "type": "TestLogits" }"#.to_string()];
    let mut edges = Vec::new();
    let mut previous = ("logits".to_string(), "dist".to_string());

    for (id, node_type) in stages {
        nodes.push(format!(r#"{{ "id": "{id}", "type": "{node_type}" }}"#));
        edges.push(format!(
            r#"{{ "from": {{ "node": "{}", "port": "{}" }}, "to": {{ "node": "{id}", "port": "dist" }} }}"#,
            previous.0, previous.1
        ));
        previous = (id.to_string(), "dist".to_string());
    }

    nodes.push(r#"{ "id": "pick", "type": "TestSample" }"#.to_string());
    edges.push(format!(
        r#"{{ "from": {{ "node": "{}", "port": "{}" }}, "to": {{ "node": "pick", "port": "dist" }} }}"#,
        previous.0, previous.1
    ));
    nodes.push(
        r#"{ "id": "out", "type": "TestOutput", "params": { "port": { "value": "out" } } }"#
            .to_string(),
    );
    edges.push(
        r#"{ "from": { "node": "pick", "port": "token" }, "to": { "node": "out", "port": "in" } }"#
            .to_string(),
    );

    format!(
        r#"{{
  "schema_version": 1,
  "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
  "nodes": [ {} ],
  "edges": [ {} ]
}}"#,
        nodes.join(",\n    "),
        edges.join(",\n    ")
    )
}

fn compile(source: &str) -> CompiledGraph {
    compile_root(&parse(source), &registry(), &NoSubgraphs)
        .unwrap_or_else(|errors| panic!("should compile, got {errors:#?}"))
}

/// Every sort the executor will perform, as `(node, how much)`.
fn sorts(graph: &CompiledGraph) -> Vec<(String, SortRequirement)> {
    graph
        .sorts()
        .map(|(node, requirement)| (node.path().as_str().to_string(), requirement))
        .collect()
}

// ------------------------------------------------------------- insertion

#[test]
fn a_chain_that_needs_no_order_is_never_sorted() {
    // The flat parameter case. Nothing in it reads by rank, so a sort would be
    // pure waste.
    let graph = compile(&chain(&[("scale", "TestScale")]));
    assert_eq!(sorts(&graph), vec![]);
    assert_eq!(graph.cost().sorts, 0);
}

#[test]
fn a_sort_is_inserted_before_the_node_that_needs_one() {
    let graph = compile(&chain(&[("k", "TestTopK")]));
    assert_eq!(
        sorts(&graph),
        vec![("k".to_string(), SortRequirement::Top(40))]
    );
    assert_eq!(graph.cost().sorts, 1);
}

#[test]
fn a_source_guarantees_nothing_so_the_first_gate_always_sorts() {
    // A node with no candidate input has nothing to preserve, so a graph cannot
    // start out ordered by accident.
    let graph = compile(&chain(&[("scale", "TestScale"), ("k", "TestTopK")]));
    assert_eq!(
        sorts(&graph),
        vec![("k".to_string(), SortRequirement::Top(40))]
    );
}

// --------------------------------------------------------------- elision

#[test]
fn a_second_gate_reuses_the_order_the_first_left_behind() {
    // `TestTopK` preserves order, so by the time the narrower gate runs the set
    // is still ranked and no second sort is needed.
    let graph = compile(&chain(&[("wide", "TestTopP"), ("narrow", "TestTopK")]));
    assert_eq!(
        sorts(&graph),
        vec![("wide".to_string(), SortRequirement::Top(100))]
    );
    assert_eq!(graph.cost().sorts, 1, "one sort, not two");
}

#[test]
fn an_order_preserving_node_between_two_gates_does_not_force_a_resort() {
    let graph = compile(&chain(&[
        ("k", "TestTopK"),
        ("scale", "TestScale"),
        ("p", "TestTopP"),
    ]));
    assert_eq!(graph.cost().sorts, 1, "{:?}", sorts(&graph));
}

#[test]
fn a_node_that_can_reorder_forces_the_next_gate_to_sort_again() {
    // The whole reason `preserves_sorting` is declared rather than assumed. A
    // penalty adds a different number to each candidate, so anything can
    // overtake anything and the earlier sort is worthless.
    let graph = compile(&chain(&[
        ("k", "TestTopK"),
        ("penalty", "TestPenalty"),
        ("p", "TestTopP"),
    ]));
    assert_eq!(
        sorts(&graph),
        vec![
            ("k".to_string(), SortRequirement::Top(40)),
            ("p".to_string(), SortRequirement::Top(100)),
        ]
    );
    assert_eq!(graph.cost().sorts, 2);
}

// ----------------------------------------------------------------- sizing

#[test]
fn one_sort_is_sized_to_the_widest_gate_it_will_serve() {
    // Section 6.5's "partial sort sized to the largest downstream min_keep".
    // Sizing to the *first* gate would find 40, then discover the next needs
    // 100 and sort all over again.
    let graph = compile(&chain(&[("narrow", "TestTopK"), ("wide", "TestTopP")]));
    assert_eq!(
        sorts(&graph),
        vec![("narrow".to_string(), SortRequirement::Top(100))],
        "the 40-gate's sort is widened to cover the 100-gate behind it"
    );
}

#[test]
fn look_ahead_stops_at_the_node_that_can_reorder() {
    // Widening past a node that scrambles the order would buy nothing, since
    // the far gate has to sort again regardless.
    let graph = compile(&chain(&[
        ("narrow", "TestTopK"),
        ("penalty", "TestPenalty"),
        ("wide", "TestTopP"),
    ]));
    assert_eq!(
        sorts(&graph),
        vec![
            ("narrow".to_string(), SortRequirement::Top(40)),
            ("wide".to_string(), SortRequirement::Top(100)),
        ],
        "the first sort stays narrow because the second is unavoidable"
    );
}

#[test]
fn needing_both_ends_of_the_ranking_collapses_to_a_full_sort() {
    // No partial sort delivers the largest and the smallest at once, so the
    // merge has to give up rather than quietly serve one of them.
    let graph = compile(&chain(&[("head", "TestTopK"), ("tail", "TestTrimTail")]));
    assert_eq!(
        sorts(&graph),
        vec![("head".to_string(), SortRequirement::Full)]
    );
}

// ------------------------------------------------------------- the algebra

#[test]
fn a_wider_guarantee_satisfies_a_narrower_requirement_and_not_the_reverse() {
    use SortRequirement::*;

    assert!(Top(100).satisfies(Top(40)));
    assert!(!Top(40).satisfies(Top(100)));
    assert!(Top(40).satisfies(Top(40)));

    assert!(Full.satisfies(Top(128_000)));
    assert!(Full.satisfies(Bottom(9)));
    assert!(!Top(128_000).satisfies(Full));

    // Opposite ends never substitute for one another.
    assert!(!Top(100).satisfies(Bottom(1)));
    assert!(!Bottom(100).satisfies(Top(1)));

    // Anything at all satisfies "no requirement", including nothing.
    assert!(None.satisfies(None));
    assert!(Top(1).satisfies(None));
    assert!(!None.satisfies(Top(1)));
}

#[test]
fn merging_demands_takes_the_wider_and_gives_up_on_opposite_ends() {
    use SortRequirement::*;

    assert_eq!(Top(40).merge(Top(100)), Top(100));
    assert_eq!(Bottom(3).merge(Bottom(9)), Bottom(9));
    assert_eq!(None.merge(Top(40)), Top(40));
    assert_eq!(Top(40).merge(None), Top(40));
    assert_eq!(Full.merge(Top(40)), Full);
    assert_eq!(Top(40).merge(Bottom(40)), Full);
}

#[test]
fn a_merge_is_always_strong_enough_for_both_of_its_inputs() {
    use SortRequirement::*;

    let all = [None, Full, Top(1), Top(40), Top(100), Bottom(1), Bottom(40)];
    for a in all {
        for b in all {
            let merged = a.merge(b);
            assert!(merged.satisfies(a), "{merged:?} should cover {a:?}");
            assert!(merged.satisfies(b), "{merged:?} should cover {b:?}");
        }
    }
}

// ------------------------------------------------------------ conservatism

#[test]
fn the_default_contract_claims_no_order_is_preserved() {
    // The safe answer is the default. A node wrongly claiming to preserve order
    // makes the executor skip a sort that was needed, and the node downstream
    // reads a set that merely looks ranked -- a wrong distribution with no
    // error anywhere. Being wrongly conservative only costs a sort.
    let contract = sgraph_exec::Contract::PURE;
    assert!(!contract.preserves_sorting);
    assert_eq!(contract.sort, SortRequirement::None);
}

#[test]
fn a_graph_reports_where_its_sorts_are_before_it_runs() {
    // Section 5.1: the cost has to be legible from the compiled graph, not
    // discovered by running it.
    let graph = compile(&chain(&[
        ("k", "TestTopK"),
        ("penalty", "TestPenalty"),
        ("p", "TestTopP"),
    ]));
    let cost = graph.cost();

    assert_eq!(cost.sorts, 2);
    assert_eq!(cost.forward_passes(), 1);
    assert_eq!(
        graph
            .sorts()
            .map(|(node, _)| node.path().as_str())
            .collect::<Vec<_>>(),
        vec!["k", "p"]
    );
}
