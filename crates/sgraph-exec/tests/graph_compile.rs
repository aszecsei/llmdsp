//! Load-time validation and scheduling (sections 4.2, 4.6, 6.5).
//!
//! Every rejection here is something the Canvas will render and
//! `/v1/workflows/validate` will return, so the assertions are as much about
//! *which* diagnostic comes back as about the fact that one does. A validator
//! that rejects the right graphs with the wrong message is a validator users
//! work around rather than learn from.

mod common;

use common::registry;
use sgraph_exec::{CompiledGraph, LoadError, NodeRegistry, PortSource, compile, compile_root};
use sgraph_format::{SignalKind, Workflow};

/// The flat parameter case section 9 insists must stay trivial: source, a
/// pointwise stage, a sampler, a sink.
const STRAIGHT_CHAIN: &str = r#"{
  "schema_version": 1,
  "outputs": [ { "name": "out", "type": "token_seq" } ],
  "nodes": [
    { "id": "src",   "type": "TestLogits" },
    { "id": "scale", "type": "TestScale" },
    { "id": "pick",  "type": "TestSample" },
    { "id": "out",   "type": "TestOutput" }
  ],
  "edges": [
    { "from": { "node": "src",   "port": "dist" },  "to": { "node": "scale", "port": "dist" } },
    { "from": { "node": "scale", "port": "dist" },  "to": { "node": "pick",  "port": "dist" } },
    { "from": { "node": "pick",  "port": "token" }, "to": { "node": "out",   "port": "in" } }
  ]
}"#;

fn parse(source: &str) -> Workflow {
    serde_json::from_str(source).expect("workflow should parse")
}

fn compile_ok(source: &str) -> CompiledGraph {
    compile_root(&parse(source), &registry()).expect("workflow should compile")
}

fn compile_err(source: &str) -> LoadError {
    compile_root(&parse(source), &registry()).expect_err("workflow should be rejected")
}

/// The id of the node at `index` in evaluation order.
fn id_at(graph: &CompiledGraph, index: usize) -> &str {
    graph.nodes()[index].path().as_str()
}

// -------------------------------------------------------------- the happy path

#[test]
fn a_straight_chain_compiles_and_stays_a_four_node_graph() {
    // Section 9: "the flat parameter case must be a three-node graph, not a
    // ceremony". Four here only because sampling is its own node.
    let graph = compile_ok(STRAIGHT_CHAIN);
    assert_eq!(graph.len(), 4);
    assert!(!graph.is_empty());
}

#[test]
fn nodes_are_stored_in_evaluation_order_however_the_file_lists_them() {
    // Declaration order is an authoring artifact. If it leaked into evaluation
    // order, moving a line in a .sgraph file would change the output.
    let shuffled = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "out",   "type": "TestOutput" },
        { "id": "pick",  "type": "TestSample" },
        { "id": "scale", "type": "TestScale" },
        { "id": "src",   "type": "TestLogits" }
      ],
      "edges": [
        { "from": { "node": "src",   "port": "dist" },  "to": { "node": "scale", "port": "dist" } },
        { "from": { "node": "scale", "port": "dist" },  "to": { "node": "pick",  "port": "dist" } },
        { "from": { "node": "pick",  "port": "token" }, "to": { "node": "out",   "port": "in" } }
      ]
    }"#;

    for source in [STRAIGHT_CHAIN, shuffled] {
        let graph = compile_ok(source);
        let order: Vec<&str> = (0..graph.len()).map(|index| id_at(&graph, index)).collect();
        assert_eq!(order, vec!["src", "scale", "pick", "out"]);
    }
}

#[test]
fn every_input_reads_a_node_that_has_already_run() {
    // The invariant the executor relies on instead of a readiness check: a
    // source always points at a lower index.
    let graph = compile_ok(STRAIGHT_CHAIN);
    for (index, node) in graph.nodes().iter().enumerate() {
        for source in node.inputs() {
            assert!(
                source.node < index,
                "{} reads from index {} but runs at {index}",
                node.path(),
                source.node
            );
        }
    }
}

#[test]
fn edges_resolve_to_the_ports_they_name() {
    let graph = compile_ok(STRAIGHT_CHAIN);
    let scale = &graph.nodes()[1];
    assert_eq!(scale.inputs(), [PortSource { node: 0, port: 0 }]);
    assert!(scale.param_sources().is_empty());
}

#[test]
fn the_request_state_table_lines_up_with_evaluation_order() {
    // A node's position in the graph is its NodeIndex. Building the table
    // through the graph is what guarantees that rather than leaving it to
    // whoever writes the executor loop.
    let graph = compile_ok(STRAIGHT_CHAIN);
    let state = graph.request_state(7);
    assert_eq!(state.len(), graph.len());
    for (index, node) in graph.nodes().iter().enumerate() {
        assert_eq!(state.index_of(node.path()).map(|i| i.get()), Some(index));
    }
}

// ------------------------------------------------------------ edge checking

#[test]
fn an_edge_carrying_the_wrong_signal_type_is_rejected_with_both_types() {
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "src", "type": "TestLogits" },
        { "id": "out", "type": "TestOutput" }
      ],
      "edges": [
        { "from": { "node": "src", "port": "dist" }, "to": { "node": "out", "port": "in" } }
      ]
    }"#;
    assert_eq!(
        compile_err(source),
        LoadError::SignalTypeMismatch {
            from: "src.dist".to_string(),
            to: "out.in".to_string(),
            produced: SignalKind::Dist,
            expected: SignalKind::TokenSeq,
        }
    );
}

#[test]
fn a_multi_token_proposal_cannot_feed_a_port_that_means_the_token() {
    // Section 4.2's arity, which exists so the Canvas can refuse this wiring
    // rather than let it fail at the first evaluation that proposes two tokens.
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "many", "type": "TestMultiToken" },
        { "id": "one",  "type": "TestAcceptOne" }
      ],
      "edges": [
        { "from": { "node": "many", "port": "tokens" }, "to": { "node": "one", "port": "token" } }
      ]
    }"#;
    assert!(matches!(compile_err(source), LoadError::ArityMismatch { .. }));
}

#[test]
fn a_single_token_producer_may_feed_a_port_that_accepts_any_number() {
    // The permissive direction: exactly one is a legal value wherever any
    // number is accepted, so this must not be rejected.
    let graph = compile_ok(STRAIGHT_CHAIN);
    assert_eq!(id_at(&graph, 3), "out");
}

#[test]
fn an_unknown_port_names_the_ports_the_node_actually_has() {
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "src", "type": "TestLogits" },
        { "id": "out", "type": "TestOutput" }
      ],
      "edges": [
        { "from": { "node": "src", "port": "logits" }, "to": { "node": "out", "port": "in" } }
      ]
    }"#;
    let LoadError::UnknownOutputPort { available, .. } = compile_err(source) else {
        panic!("expected an unknown-port error");
    };
    assert_eq!(available, "dist");
}

#[test]
fn an_edge_to_a_node_that_does_not_exist_is_rejected() {
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [ { "id": "src", "type": "TestLogits" } ],
      "edges": [
        { "from": { "node": "src", "port": "dist" }, "to": { "node": "ghost", "port": "in" } }
      ]
    }"#;
    assert_eq!(compile_err(source), LoadError::UnknownEdgeNode { id: "ghost".to_string() });
}

#[test]
fn an_unconnected_input_port_is_rejected_because_there_is_no_absent_signal() {
    // D11 at load time. A node whose input never arrives has no value to read,
    // and the type system offers nothing to stand in for one.
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "src", "type": "TestLogits" },
        { "id": "out", "type": "TestOutput" }
      ],
      "edges": []
    }"#;
    assert_eq!(
        compile_err(source),
        LoadError::PortNotConnected { target: "out.in".to_string() }
    );
}

#[test]
fn a_port_fed_by_two_edges_is_rejected() {
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "src",  "type": "TestLogits" },
        { "id": "one",  "type": "TestSample" },
        { "id": "two",  "type": "TestMultiToken" },
        { "id": "out",  "type": "TestOutput" }
      ],
      "edges": [
        { "from": { "node": "src", "port": "dist" },   "to": { "node": "one", "port": "dist" } },
        { "from": { "node": "one", "port": "token" },  "to": { "node": "out", "port": "in" } },
        { "from": { "node": "two", "port": "tokens" }, "to": { "node": "out", "port": "in" } }
      ]
    }"#;
    assert_eq!(
        compile_err(source),
        LoadError::PortDrivenTwice { target: "out.in".to_string() }
    );
}

#[test]
fn a_dist_may_not_fan_out_without_an_explicit_split() {
    // Section 4.2 justifies this on UX grounds -- make the copy cost visible --
    // and it is also what makes pool liveness decidable, since every dist
    // handle then has exactly one consumer.
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "src",  "type": "TestLogits" },
        { "id": "a",    "type": "TestSample" },
        { "id": "b",    "type": "TestScale" },
        { "id": "out",  "type": "TestOutput" }
      ],
      "edges": [
        { "from": { "node": "src", "port": "dist" },  "to": { "node": "a", "port": "dist" } },
        { "from": { "node": "src", "port": "dist" },  "to": { "node": "b", "port": "dist" } },
        { "from": { "node": "a",   "port": "token" }, "to": { "node": "out", "port": "in" } }
      ]
    }"#;
    assert_eq!(
        compile_err(source),
        LoadError::ImplicitDistFanOut { port: "src.dist".to_string(), consumers: 2 }
    );
}

// --------------------------------------------------------- driven parameters

#[test]
fn an_edge_may_terminate_at_a_dynamic_parameter() {
    // Section 4.5's highest-precedence resolution mode. The parameter is not a
    // port, so this is the only way the graph can express it.
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "src",   "type": "TestLogits" },
        { "id": "knob",  "type": "TestRoll" },
        { "id": "scale", "type": "TestScale" },
        { "id": "pick",  "type": "TestSample" },
        { "id": "out",   "type": "TestOutput" }
      ],
      "edges": [
        { "from": { "node": "src",   "port": "dist" },  "to": { "node": "scale", "port": "dist" } },
        { "from": { "node": "knob",  "port": "value" }, "to": { "node": "scale", "port": "factor" } },
        { "from": { "node": "scale", "port": "dist" },  "to": { "node": "pick",  "port": "dist" } },
        { "from": { "node": "pick",  "port": "token" }, "to": { "node": "out",   "port": "in" } }
      ]
    }"#;
    let graph = compile_ok(source);
    let scale = graph
        .nodes()
        .iter()
        .find(|node| node.path().as_str() == "scale")
        .expect("declared");
    assert_eq!(scale.param_sources().len(), 1);
    assert_eq!(scale.param_sources()[0].param, "factor");
    // Driving `factor` leaves nothing else to resolve on this node.
    assert_eq!(scale.undriven_params().count(), 0);
}

#[test]
fn a_parameter_cannot_be_driven_by_a_dist() {
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "src",   "type": "TestLogits" },
        { "id": "scale", "type": "TestScale" },
        { "id": "pick",  "type": "TestSample" },
        { "id": "out",   "type": "TestOutput" }
      ],
      "edges": [
        { "from": { "node": "src",   "port": "dist" },  "to": { "node": "scale", "port": "factor" } },
        { "from": { "node": "scale", "port": "dist" },  "to": { "node": "pick",  "port": "dist" } },
        { "from": { "node": "pick",  "port": "token" }, "to": { "node": "out",   "port": "in" } }
      ]
    }"#;
    assert!(matches!(compile_err(source), LoadError::ParamNotDrivable { .. }));
}

#[test]
fn a_structural_parameter_is_not_a_wiring_target() {
    // No signal type carries a variant, so `on_empty` is fixed at construction
    // and must not appear among the things an edge can terminate at.
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "src",  "type": "TestLogits" },
        { "id": "knob", "type": "TestRoll" },
        { "id": "gate", "type": "TestRequireNonEmpty" },
        { "id": "pick", "type": "TestSample" },
        { "id": "out",  "type": "TestOutput" }
      ],
      "edges": [
        { "from": { "node": "src",  "port": "dist" },  "to": { "node": "gate", "port": "dist" } },
        { "from": { "node": "knob", "port": "value" }, "to": { "node": "gate", "port": "on_empty" } },
        { "from": { "node": "gate", "port": "dist" },  "to": { "node": "pick", "port": "dist" } },
        { "from": { "node": "pick", "port": "token" }, "to": { "node": "out",  "port": "in" } }
      ]
    }"#;
    let LoadError::UnknownInputPort { available, .. } = compile_err(source) else {
        panic!("a choice parameter should not be a wiring target");
    };
    assert_eq!(available, "dist", "on_empty must not be offered as a target");
}

// ------------------------------------------------------------------ cycles

#[test]
fn a_cycle_on_the_dist_path_is_reported_with_every_node_in_the_loop() {
    // "There is a cycle at node X" is not enough to find one in a graph of any
    // size, which is why the whole strongly connected component is walked
    // rather than the first back-edge reported.
    //
    // Compiled as a subgraph: a closed loop has no source and no sink, so root
    // conformance would reject it before scheduling ever ran.
    let source = r#"{
      "schema_version": 1,
      "inputs":  [ { "name": "in",  "type": "dist" } ],
      "outputs": [ { "name": "out", "type": "dist" } ],
      "nodes": [
        { "id": "a", "type": "TestScale" },
        { "id": "b", "type": "TestScale" }
      ],
      "edges": [
        { "from": { "node": "a", "port": "dist" }, "to": { "node": "b", "port": "dist" } },
        { "from": { "node": "b", "port": "dist" }, "to": { "node": "a", "port": "dist" } }
      ]
    }"#;
    let LoadError::Cycle { cycle } = compile(&parse(source), &registry()).expect_err("a loop")
    else {
        panic!("expected a cycle error");
    };
    assert!(cycle.contains(&"a".to_string()), "{cycle:?}");
    assert!(cycle.contains(&"b".to_string()), "{cycle:?}");
    assert_eq!(cycle.first(), cycle.last(), "a cycle should be reported closed: {cycle:?}");
}

// ------------------------------------------------------------ stream keys

#[test]
fn two_stochastic_nodes_that_would_share_a_stream_are_rejected() {
    // The one invariant that covers every route to a shared stream. Two nodes
    // cannot share an id in one workflow, so this is provoked with a uid --
    // which is exactly what a careless copy-paste in the Canvas would produce.
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "src",  "type": "TestLogits" },
        { "id": "one",  "uid": "9f1c4d2e-0000-4000-8000-000000000001", "type": "TestSample" },
        { "id": "two",  "uid": "9f1c4d2e-0000-4000-8000-000000000001", "type": "TestRoll" },
        { "id": "out",  "type": "TestOutput" }
      ],
      "edges": [
        { "from": { "node": "src", "port": "dist" },  "to": { "node": "one", "port": "dist" } },
        { "from": { "node": "one", "port": "token" }, "to": { "node": "out", "port": "in" } }
      ]
    }"#;
    assert_eq!(
        compile_err(source),
        LoadError::StreamKeyCollision { first: "one".to_string(), second: "two".to_string() }
    );
}

#[test]
fn deterministic_nodes_sharing_an_identity_are_left_alone() {
    // Nothing is drawn, so nothing correlates. Rejecting this would teach
    // people to add salts reflexively.
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "src", "type": "TestLogits" },
        { "id": "a",   "uid": "9f1c4d2e-0000-4000-8000-00000000000a", "type": "TestScale" },
        { "id": "b",   "uid": "9f1c4d2e-0000-4000-8000-00000000000a", "type": "TestScale" },
        { "id": "pick", "type": "TestSample" },
        { "id": "out", "type": "TestOutput" }
      ],
      "edges": [
        { "from": { "node": "src",  "port": "dist" },  "to": { "node": "a",    "port": "dist" } },
        { "from": { "node": "a",    "port": "dist" },  "to": { "node": "b",    "port": "dist" } },
        { "from": { "node": "b",    "port": "dist" },  "to": { "node": "pick", "port": "dist" } },
        { "from": { "node": "pick", "port": "token" }, "to": { "node": "out",  "port": "in" } }
      ]
    }"#;
    assert_eq!(compile_ok(source).len(), 5);
}

// ------------------------------------------------------- root conformance

#[test]
fn a_root_workflow_may_not_declare_inputs() {
    let source = r#"{
      "schema_version": 1,
      "inputs":  [ { "name": "in",  "type": "dist" } ],
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [ { "id": "src", "type": "TestLogits" } ],
      "edges": []
    }"#;
    assert_eq!(compile_err(source), LoadError::RootHasInputs { count: 1 });
}

#[test]
fn a_root_workflow_declares_exactly_one_output() {
    let source = r#"{
      "schema_version": 1,
      "outputs": [],
      "nodes": [ { "id": "src", "type": "TestLogits" } ],
      "edges": []
    }"#;
    assert_eq!(compile_err(source), LoadError::RootOutputCount { count: 0 });
}

#[test]
fn a_root_workflows_output_is_a_token_seq() {
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "probe", "type": "scalar" } ],
      "nodes": [ { "id": "src", "type": "TestLogits" } ],
      "edges": []
    }"#;
    assert_eq!(
        compile_err(source),
        LoadError::RootOutputType { name: "probe".to_string(), found: SignalKind::Scalar }
    );
}

#[test]
fn a_root_workflow_needs_a_logits_source() {
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "many", "type": "TestMultiToken" },
        { "id": "out",  "type": "TestOutput" }
      ],
      "edges": [
        { "from": { "node": "many", "port": "tokens" }, "to": { "node": "out", "port": "in" } }
      ]
    }"#;
    assert_eq!(compile_err(source), LoadError::RootHasNoSource);
}

#[test]
fn a_workflow_that_is_not_root_conforming_is_still_a_valid_subgraph() {
    // Section 4.6 makes conformance a property of the interface, not the file.
    // A workflow that fails it is embeddable, which is what makes muxing two
    // complete samplers expressible without a special case.
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "probe", "type": "scalar" } ],
      "nodes": [
        { "id": "many", "type": "TestMultiToken" },
        { "id": "one",  "type": "TestAcceptOne" }
      ],
      "edges": []
    }"#;
    let workflow = parse(source);
    assert!(compile_root(&workflow, &registry()).is_err());

    // ...but only because of its interface. Its wiring still has to be sound:
    // `one.token` is unconnected here.
    assert!(matches!(
        compile(&workflow, &registry()),
        Err(LoadError::PortNotConnected { .. })
    ));
}

// ----------------------------------------------------------------- basics

#[test]
fn an_unknown_node_type_is_reported_against_the_node_that_names_it() {
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [ { "id": "temp", "type": "Temperature" } ],
      "edges": []
    }"#;
    let LoadError::Build { id, .. } = compile_err(source) else {
        panic!("expected a build error naming the node");
    };
    assert_eq!(id, "temp");
}

#[test]
fn two_nodes_may_not_share_an_id() {
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "src", "type": "TestLogits" },
        { "id": "src", "type": "TestLogits" }
      ],
      "edges": []
    }"#;
    assert_eq!(compile_err(source), LoadError::DuplicateNodeId { id: "src".to_string() });
}

#[test]
fn a_node_id_containing_the_path_separator_is_rejected_at_load() {
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [ { "id": "loop/src", "type": "TestLogits" } ],
      "edges": []
    }"#;
    assert!(matches!(compile_err(source), LoadError::NodeId { .. }));
}

#[test]
fn a_future_schema_version_is_refused_before_anything_else_is_examined() {
    let source = r#"{ "schema_version": 99, "nodes": [ { "id": "?", "type": "Nope" } ] }"#;
    assert_eq!(compile_err(source), LoadError::SchemaVersion { found: 99, expected: 1 });
}

#[test]
fn a_subgraph_reference_is_refused_with_a_message_that_says_why() {
    // Temporary: inlining is the next piece of load-time work. The message says
    // so rather than reading as "subgraphs are unsupported".
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "loop_a",
          "subgraph": "sha256:0000000000000000000000000000000000000000000000000000000000000000" }
      ],
      "edges": []
    }"#;
    assert_eq!(
        compile_err(source),
        LoadError::SubgraphNotInlined { id: "loop_a".to_string() }
    );
}

#[test]
fn an_empty_registry_reports_that_it_has_nothing_rather_than_a_bare_miss() {
    let workflow = parse(STRAIGHT_CHAIN);
    let error = compile_root(&workflow, &NodeRegistry::new()).expect_err("nothing is registered");
    assert!(
        error.to_string().contains("no node types are registered"),
        "an empty palette should say so rather than trail off: {error}"
    );
}
