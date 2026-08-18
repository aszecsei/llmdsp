//! Sharing a candidate set between one writer and many readers (section 4.2).
//!
//! Section 4.2 makes `dist` fan-out explicit so the copy cost is visible. But a
//! probe does not copy anything -- it measures a set and emits a number -- and
//! charging it a full candidate-array copy would make measuring the thing this
//! product exists to make visible the most expensive operation in the graph.
//!
//! So a set admits one writer and any number of readers, and the readers are
//! scheduled first. Both halves matter: without the ordering a probe would
//! sometimes measure the set after the writer changed it, and which one it got
//! would depend on how the topological sort happened to break a tie.

mod common;

use common::registry;
use sgraph_exec::{LoadError, NoSubgraphs, PortAccess, compile_root, palette};
use sgraph_format::Workflow;

fn parse(source: &str) -> Workflow {
    serde_json::from_str(source).expect("workflow should parse")
}

fn errors(source: &str) -> Vec<LoadError> {
    compile_root(&parse(source), &registry(), &NoSubgraphs).expect_err("should be rejected")
}

/// `logits` feeds a writer and however many readers are spliced in.
fn shared(extra_nodes: &str, extra_edges: &str) -> String {
    format!(
        r#"{{
  "schema_version": 1,
  "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
  "nodes": [
    {{ "id": "src",   "type": "TestLogits" }},
    {{ "id": "scale", "type": "TestScale" }},
    {{ "id": "pick",  "type": "TestSample" }},
    {{ "id": "out",   "type": "TestOutput", "params": {{ "port": {{ "value": "out" }} }} }}{extra_nodes}
  ],
  "edges": [
    {{ "from": {{ "node": "src",   "port": "dist" }},  "to": {{ "node": "scale", "port": "dist" }} }},
    {{ "from": {{ "node": "scale", "port": "dist" }},  "to": {{ "node": "pick",  "port": "dist" }} }},
    {{ "from": {{ "node": "pick",  "port": "token" }}, "to": {{ "node": "out",   "port": "in" }} }}{extra_edges}
  ]
}}"#
    )
}

fn order(source: &str) -> Vec<String> {
    compile_root(&parse(source), &registry(), &NoSubgraphs)
        .unwrap_or_else(|errors| panic!("should compile, got {errors:#?}"))
        .nodes()
        .iter()
        .map(|node| node.path().as_str().to_string())
        .collect()
}

// ------------------------------------------------------------- the default

#[test]
fn a_port_is_a_writer_unless_it_says_otherwise() {
    // The safe direction: a node wrongly declared a reader could scribble on a
    // set another node is about to read, and nothing would notice. Wrongly
    // declared a writer only forces a Split that was not needed.
    assert_eq!(PortAccess::default(), PortAccess::Mutates);
    assert_eq!(
        palette::TEMPERATURE.contract.sort,
        sgraph_exec::SortRequirement::None,
        "sanity: the palette node this test reasons about"
    );
}

#[test]
fn two_writers_on_one_set_still_need_a_split() {
    // Unchanged by the relaxation, and the reason the relaxation is safe.
    let found = errors(&shared(
        r#",
    { "id": "other", "type": "TestScale" }"#,
        r#",
    { "from": { "node": "src", "port": "dist" }, "to": { "node": "other", "port": "dist" } }"#,
    ));
    assert!(
        found
            .iter()
            .any(|e| matches!(e, LoadError::ImplicitDistFanOut { .. })),
        "{found:#?}"
    );
    assert!(
        found.iter().any(|e| e.to_string().contains("Split")),
        "the message should say what to do about it: {found:#?}"
    );
}

// -------------------------------------------------------------- sharing

#[test]
fn a_reader_may_share_a_set_with_the_writer() {
    // No Split, so no copy: the whole point.
    let graph = compile_root(
        &parse(&shared(
            r#",
    { "id": "probe", "type": "TestProbe" }"#,
            r#",
    { "from": { "node": "src", "port": "dist" }, "to": { "node": "probe", "port": "dist" } }"#,
        )),
        &registry(),
        &NoSubgraphs,
    )
    .unwrap_or_else(|errors| panic!("a reader needs no Split, got {errors:#?}"));

    assert_eq!(
        graph.cost().copies,
        0,
        "measuring a set must not cost a copy"
    );
}

#[test]
fn several_readers_may_share_one_set() {
    let graph = compile_root(
        &parse(&shared(
            r#",
    { "id": "a", "type": "TestProbe" },
    { "id": "b", "type": "TestProbe" },
    { "id": "c", "type": "TestProbe" }"#,
            r#",
    { "from": { "node": "src", "port": "dist" }, "to": { "node": "a", "port": "dist" } },
    { "from": { "node": "src", "port": "dist" }, "to": { "node": "b", "port": "dist" } },
    { "from": { "node": "src", "port": "dist" }, "to": { "node": "c", "port": "dist" } }"#,
        )),
        &registry(),
        &NoSubgraphs,
    )
    .unwrap_or_else(|errors| panic!("readers do not compete, got {errors:#?}"));

    assert_eq!(graph.cost().copies, 0);
}

// -------------------------------------------------------------- ordering

#[test]
fn a_reader_is_scheduled_before_the_writer_it_shares_with() {
    // Otherwise the probe measures the set after the scale changed it, and
    // which one it got would come down to how the topological sort broke a tie.
    let schedule = order(&shared(
        r#",
    { "id": "probe", "type": "TestProbe" }"#,
        r#",
    { "from": { "node": "src", "port": "dist" }, "to": { "node": "probe", "port": "dist" } }"#,
    ));

    let probe = schedule
        .iter()
        .position(|id| id == "probe")
        .expect("scheduled");
    let scale = schedule
        .iter()
        .position(|id| id == "scale")
        .expect("scheduled");
    assert!(
        probe < scale,
        "probe should observe the set as its source left it: {schedule:?}"
    );
}

#[test]
fn every_reader_is_scheduled_before_the_writer() {
    let schedule = order(&shared(
        r#",
    { "id": "a", "type": "TestProbe" },
    { "id": "b", "type": "TestProbe" }"#,
        r#",
    { "from": { "node": "src", "port": "dist" }, "to": { "node": "a", "port": "dist" } },
    { "from": { "node": "src", "port": "dist" }, "to": { "node": "b", "port": "dist" } }"#,
    ));

    let scale = schedule
        .iter()
        .position(|id| id == "scale")
        .expect("scheduled");
    for reader in ["a", "b"] {
        let at = schedule
            .iter()
            .position(|id| id == reader)
            .expect("scheduled");
        assert!(
            at < scale,
            "{reader} should run before the writer: {schedule:?}"
        );
    }
}

#[test]
fn a_graph_demanding_both_orders_at_once_is_reported_as_a_cycle() {
    // The probe reads the set `scale` writes, so it must run first -- and it
    // also waits on a scalar derived from `scale`, so it must run last. The
    // cycle is the honest answer; quietly picking an order would make the
    // probe's reading depend on which one the scheduler happened to like.
    let source = shared(
        r#",
    { "id": "probe", "type": "TestProbeThrough" },
    { "id": "tail",  "type": "TestAcceptOne" }"#,
        r#",
    { "from": { "node": "src",   "port": "dist" },  "to": { "node": "probe", "port": "dist" } },
    { "from": { "node": "pick",  "port": "token" }, "to": { "node": "tail",  "port": "token" } },
    { "from": { "node": "tail",  "port": "id" },    "to": { "node": "probe", "port": "gate" } }"#,
    );
    let found = errors(&source);
    assert!(
        found.iter().any(|e| matches!(e, LoadError::Cycle { .. })),
        "{found:#?}"
    );
}

// ---------------------------------------------------------------- liveness

#[test]
fn the_writer_still_releases_the_buffer_the_readers_shared() {
    // Liveness takes the last consumer, and the writer is last by construction,
    // so the buffer is freed once and after everyone has finished with it.
    let graph = compile_root(
        &parse(&shared(
            r#",
    { "id": "probe", "type": "TestProbe" }"#,
            r#",
    { "from": { "node": "src", "port": "dist" }, "to": { "node": "probe", "port": "dist" } }"#,
        )),
        &registry(),
        &NoSubgraphs,
    )
    .expect("valid");

    let index = |id: &str| {
        graph
            .nodes()
            .iter()
            .position(|n| n.path().as_str() == id)
            .unwrap()
    };
    let src = index("src");
    let released_by: Vec<&str> = graph
        .nodes()
        .iter()
        .filter(|node| node.releases().iter().any(|r| r.node == src && r.port == 0))
        .map(|node| node.path().as_str())
        .collect();

    assert_eq!(
        released_by,
        vec!["scale"],
        "released once, by the last reader of the set"
    );
}
