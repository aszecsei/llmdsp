//! Load-time validation and scheduling (sections 4.2, 4.6, 6.5).
//!
//! Every rejection here is something the Canvas will render and
//! `/v1/workflows/validate` will return, so the assertions are as much about
//! *which* diagnostic comes back as about the fact that one does. A validator
//! that rejects the right graphs with the wrong message is a validator users
//! work around rather than learn from.

mod common;

use common::registry;
use sgraph_exec::{
    BindingError, CompiledGraph, LoadError, NoSubgraphs, NodeRegistry, ParamBinding, ParamPlan,
    PortSource, compile, compile_root, load, load_root,
};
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
    { "id": "out",   "type": "TestOutput", "params": { "port": { "value": "out" } } }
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
    compile_root(&parse(source), &registry(), &NoSubgraphs).expect("workflow should compile")
}

/// Every reason the workflow will not run.
fn errors(source: &str) -> Vec<LoadError> {
    compile_root(&parse(source), &registry(), &NoSubgraphs)
        .expect_err("workflow should be rejected")
}

/// As above, without the root conformance profile.
fn only_embeddable_error(source: &str) -> LoadError {
    let mut found =
        compile(&parse(source), &registry(), &NoSubgraphs).expect_err("should be rejected");
    assert_eq!(
        found.len(),
        1,
        "expected exactly one diagnostic, got {found:#?}"
    );
    found.remove(0)
}

/// The single reason, asserting there is exactly one. Most of the cases below
/// have one mistake and must report one message; a cascade of consequential
/// errors is itself a defect.
fn only_error(source: &str) -> LoadError {
    let mut found = errors(source);
    assert_eq!(
        found.len(),
        1,
        "expected exactly one diagnostic, got {found:#?}"
    );
    found.remove(0)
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
        { "id": "out",   "type": "TestOutput", "params": { "port": { "value": "out" } } },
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
    // Nothing binds `factor`, so it plans to its declared default.
    assert_eq!(
        scale.params(),
        [ParamPlan {
            param: "factor",
            binding: ParamBinding::Literal(1.0)
        }]
    );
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
        { "id": "out", "type": "TestOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "src", "port": "dist" }, "to": { "node": "out", "port": "in" } }
      ]
    }"#;
    assert_eq!(
        only_error(source),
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
    // Compiled as a subgraph: this fragment has no Logits source, and root
    // conformance is a separate question from whether the wiring type-checks.
    assert!(matches!(
        only_embeddable_error(source),
        LoadError::ArityMismatch { .. }
    ));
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
        { "id": "out", "type": "TestOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "src", "port": "logits" }, "to": { "node": "out", "port": "in" } }
      ]
    }"#;
    let LoadError::UnknownOutputPort { available, .. } = only_error(source) else {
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
    assert_eq!(
        only_error(source),
        LoadError::UnknownEdgeNode {
            id: "ghost".to_string()
        }
    );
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
        { "id": "out", "type": "TestOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": []
    }"#;
    assert_eq!(
        only_error(source),
        LoadError::PortNotConnected {
            target: "out.in".to_string()
        }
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
        { "id": "out",  "type": "TestOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "src", "port": "dist" },   "to": { "node": "one", "port": "dist" } },
        { "from": { "node": "one", "port": "token" },  "to": { "node": "out", "port": "in" } },
        { "from": { "node": "two", "port": "tokens" }, "to": { "node": "out", "port": "in" } }
      ]
    }"#;
    assert_eq!(
        only_error(source),
        LoadError::PortDrivenTwice {
            target: "out.in".to_string()
        }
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
        { "id": "out",  "type": "TestOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "src", "port": "dist" },  "to": { "node": "a", "port": "dist" } },
        { "from": { "node": "src", "port": "dist" },  "to": { "node": "b", "port": "dist" } },
        { "from": { "node": "a",   "port": "token" }, "to": { "node": "out", "port": "in" } }
      ]
    }"#;
    assert_eq!(
        only_error(source),
        LoadError::ImplicitDistFanOut {
            port: "src.dist".to_string(),
            consumers: 2
        }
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
        { "id": "out",   "type": "TestOutput", "params": { "port": { "value": "out" } } }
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
    let factor = scale.param("factor").expect("declared");
    assert!(
        matches!(factor.binding, ParamBinding::Edge(_)),
        "an edge outranks everything else: {factor:?}"
    );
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
        { "id": "out",   "type": "TestOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "src",   "port": "dist" },  "to": { "node": "scale", "port": "factor" } },
        { "from": { "node": "scale", "port": "dist" },  "to": { "node": "pick",  "port": "dist" } },
        { "from": { "node": "pick",  "port": "token" }, "to": { "node": "out",   "port": "in" } }
      ]
    }"#;
    // Two problems, and both are real: the dist went to a parameter, and the
    // input port it should have gone to is therefore empty.
    let found = errors(source);
    assert!(
        found
            .iter()
            .any(|e| matches!(e, LoadError::ParamNotDrivable { .. })),
        "{found:#?}"
    );
    assert!(
        found
            .iter()
            .any(|e| matches!(e, LoadError::PortNotConnected { .. })),
        "{found:#?}"
    );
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
        { "id": "out",  "type": "TestOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "src",  "port": "dist" },  "to": { "node": "gate", "port": "dist" } },
        { "from": { "node": "knob", "port": "value" }, "to": { "node": "gate", "port": "on_empty" } },
        { "from": { "node": "gate", "port": "dist" },  "to": { "node": "pick", "port": "dist" } },
        { "from": { "node": "pick", "port": "token" }, "to": { "node": "out",  "port": "in" } }
      ]
    }"#;
    let LoadError::UnknownInputPort { available, .. } = only_error(source) else {
        panic!("a choice parameter should not be a wiring target");
    };
    assert_eq!(
        available, "dist",
        "on_empty must not be offered as a target"
    );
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
    let mut found = compile(&parse(source), &registry(), &NoSubgraphs).expect_err("a loop");
    assert_eq!(found.len(), 1, "{found:#?}");
    let LoadError::Cycle { cycle } = found.remove(0) else {
        panic!("expected a cycle error");
    };
    assert!(cycle.contains(&"a".to_string()), "{cycle:?}");
    assert!(cycle.contains(&"b".to_string()), "{cycle:?}");
    assert_eq!(
        cycle.first(),
        cycle.last(),
        "a cycle should be reported closed: {cycle:?}"
    );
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
        { "id": "out",  "type": "TestOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "src", "port": "dist" },  "to": { "node": "one", "port": "dist" } },
        { "from": { "node": "one", "port": "token" }, "to": { "node": "out", "port": "in" } }
      ]
    }"#;
    assert_eq!(
        only_error(source),
        LoadError::StreamKeyCollision {
            first: "one".to_string(),
            second: "two".to_string()
        }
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
        { "id": "out", "type": "TestOutput", "params": { "port": { "value": "out" } } }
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
    assert_eq!(only_error(source), LoadError::RootHasInputs { count: 1 });
}

#[test]
fn a_root_workflow_declares_exactly_one_output() {
    let source = r#"{
      "schema_version": 1,
      "outputs": [],
      "nodes": [ { "id": "src", "type": "TestLogits" } ],
      "edges": []
    }"#;
    assert_eq!(only_error(source), LoadError::RootOutputCount { count: 0 });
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
        only_error(source),
        LoadError::RootOutputType {
            name: "probe".to_string(),
            found: SignalKind::Scalar
        }
    );
}

#[test]
fn a_root_workflow_needs_a_logits_source() {
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "many", "type": "TestMultiToken" },
        { "id": "out",  "type": "TestOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "many", "port": "tokens" }, "to": { "node": "out", "port": "in" } }
      ]
    }"#;
    assert_eq!(only_error(source), LoadError::RootHasNoSource);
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
    assert!(compile_root(&workflow, &registry(), &NoSubgraphs).is_err());

    // ...but only because of its interface. Its wiring still has to be sound:
    // `one.token` is unconnected here.
    let embedded =
        compile(&workflow, &registry(), &NoSubgraphs).expect_err("wiring is still unsound");
    assert!(
        embedded
            .iter()
            .any(|e| matches!(e, LoadError::PortNotConnected { .. })),
        "{embedded:#?}"
    );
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
    let LoadError::Build { id, .. } = only_error(source) else {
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
    assert_eq!(
        only_error(source),
        LoadError::DuplicateNodeId {
            id: "src".to_string()
        }
    );
}

#[test]
fn a_node_id_containing_the_path_separator_is_rejected_at_load() {
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [ { "id": "loop/src", "type": "TestLogits" } ],
      "edges": []
    }"#;
    assert!(matches!(only_error(source), LoadError::NodeId { .. }));
}

#[test]
fn a_future_schema_version_is_refused_before_anything_else_is_examined() {
    let source = r#"{ "schema_version": 99, "nodes": [ { "id": "?", "type": "Nope" } ] }"#;
    assert_eq!(
        only_error(source),
        LoadError::SchemaVersion {
            found: 99,
            expected: 1
        }
    );
}

#[test]
fn a_subgraph_reference_that_nothing_resolves_is_fatal() {
    // Part of the graph is simply missing, so nothing downstream is
    // trustworthy and the one message is the honest answer.
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "loop_a",
          "subgraph": "sha256:0000000000000000000000000000000000000000000000000000000000000000" }
      ],
      "edges": []
    }"#;
    let found = errors(source);
    assert_eq!(found.len(), 1, "{found:#?}");
    assert!(found[0].is_fatal());
    assert!(
        matches!(found[0], LoadError::SubgraphNotFound { .. }),
        "{found:#?}"
    );
}

#[test]
fn an_empty_registry_reports_that_it_has_nothing_rather_than_a_bare_miss() {
    let workflow = parse(STRAIGHT_CHAIN);
    let found = compile_root(&workflow, &NodeRegistry::new(), &NoSubgraphs)
        .expect_err("nothing is registered");
    assert_eq!(found.len(), 1, "an unbuildable node is fatal: {found:#?}");
    assert!(
        found[0]
            .to_string()
            .contains("no node types are registered"),
        "an empty palette should say so rather than trail off: {}",
        found[0]
    );
}

// ------------------------------------------------------------ error model
//
// Fatal errors stop the load and are reported alone, because nothing after
// the first is trustworthy. Everything else leaves a document worth showing
// someone, so it is collected and the workflow still loads.

/// Three independent mistakes: a type mismatch, an unconnected port on a
/// different node, and a stream key shared by two stochastic nodes.
const THREE_PROBLEMS: &str = r#"{
  "schema_version": 1,
  "outputs": [ { "name": "out", "type": "token_seq" } ],
  "nodes": [
    { "id": "src",  "type": "TestLogits" },
    { "id": "one",  "uid": "9f1c4d2e-0000-4000-8000-000000000001", "type": "TestRoll" },
    { "id": "two",  "uid": "9f1c4d2e-0000-4000-8000-000000000001", "type": "TestRoll" },
    { "id": "gate", "type": "TestRequireNonEmpty" },
    { "id": "out",  "type": "TestOutput", "params": { "port": { "value": "out" } } }
  ],
  "edges": [
    { "from": { "node": "src", "port": "dist" },  "to": { "node": "out", "port": "in" } }
  ]
}"#;

#[test]
fn every_non_fatal_problem_is_reported_at_once() {
    // A user fixing one error per recompile is a user who stops using the
    // validator, so section 5.1's surface wants the whole list.
    let found = errors(THREE_PROBLEMS);
    assert!(
        found
            .iter()
            .any(|e| matches!(e, LoadError::SignalTypeMismatch { .. })),
        "{found:#?}"
    );
    assert!(
        found
            .iter()
            .any(|e| matches!(e, LoadError::PortNotConnected { .. })),
        "{found:#?}"
    );
    assert!(
        found
            .iter()
            .any(|e| matches!(e, LoadError::StreamKeyCollision { .. })),
        "{found:#?}"
    );
    assert!(
        found.iter().all(|e| !e.is_fatal()),
        "none of these stop the load: {found:#?}"
    );
}

#[test]
fn a_workflow_with_non_fatal_problems_still_loads() {
    // The distinction the whole model turns on: these stop it running, not
    // reading. The Canvas has to be able to open a graph mid-edit and show the
    // faults rather than refuse the file.
    let loaded =
        load_root(&parse(THREE_PROBLEMS), &registry(), &NoSubgraphs).expect("nothing fatal here");
    assert!(!loaded.is_runnable());
    assert_eq!(loaded.nodes().len(), 5);
    assert_eq!(loaded.nodes()[0].id(), "src");

    let reported = loaded.errors().len();
    let returned = loaded.into_runnable().expect_err("not runnable");
    assert_eq!(
        returned.len(),
        reported,
        "into_runnable must return what it reported"
    );
}

#[test]
fn a_clean_workflow_loads_with_nothing_to_report() {
    let loaded = load_root(&parse(STRAIGHT_CHAIN), &registry(), &NoSubgraphs).expect("valid");
    assert!(loaded.is_runnable());
    assert!(loaded.errors().is_empty());
    assert_eq!(loaded.into_runnable().expect("runnable").len(), 4);
}

#[test]
fn a_fatal_error_stops_the_load_and_is_reported_alone() {
    // Two nodes share an id *and* the graph has other problems. Nothing after
    // the duplicate is trustworthy -- every edge naming that id is ambiguous --
    // so the one message is the honest answer.
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "scalar" } ],
      "nodes": [
        { "id": "src", "type": "TestLogits" },
        { "id": "src", "type": "TestLogits" },
        { "id": "out", "type": "TestOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "ghost", "port": "x" }, "to": { "node": "out", "port": "in" } }
      ]
    }"#;
    let fatal =
        load_root(&parse(source), &registry(), &NoSubgraphs).expect_err("duplicate ids are fatal");
    assert!(fatal.is_fatal());
    assert_eq!(
        fatal,
        LoadError::DuplicateNodeId {
            id: "src".to_string()
        }
    );

    // At the API boundary it is simply a one-element list, so a caller has a
    // single shape to handle.
    assert_eq!(
        errors(source),
        vec![LoadError::DuplicateNodeId {
            id: "src".to_string()
        }]
    );
}

#[test]
fn a_rejected_edge_does_not_also_report_its_target_as_unconnected() {
    // The cascade this suppresses: the author plainly meant to connect that
    // port, so telling them it is empty adds nothing to telling them the types
    // disagree.
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "src", "type": "TestLogits" },
        { "id": "out", "type": "TestOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "src", "port": "dist" }, "to": { "node": "out", "port": "in" } }
      ]
    }"#;
    let found = errors(source);
    assert_eq!(
        found.len(),
        1,
        "one mistake should give one message: {found:#?}"
    );
}

#[test]
fn independent_cycles_are_each_reported() {
    // One pass over the strongly connected components finds them all, so a
    // graph with two knots does not need two rounds of fixing.
    let source = r#"{
      "schema_version": 1,
      "inputs":  [ { "name": "in",  "type": "dist" } ],
      "outputs": [ { "name": "out", "type": "dist" } ],
      "nodes": [
        { "id": "a", "type": "TestScale" },
        { "id": "b", "type": "TestScale" },
        { "id": "c", "type": "TestScale" },
        { "id": "d", "type": "TestScale" }
      ],
      "edges": [
        { "from": { "node": "a", "port": "dist" }, "to": { "node": "b", "port": "dist" } },
        { "from": { "node": "b", "port": "dist" }, "to": { "node": "a", "port": "dist" } },
        { "from": { "node": "c", "port": "dist" }, "to": { "node": "d", "port": "dist" } },
        { "from": { "node": "d", "port": "dist" }, "to": { "node": "c", "port": "dist" } }
      ]
    }"#;
    let found = compile(&parse(source), &registry(), &NoSubgraphs).expect_err("two loops");
    let cycles: Vec<&LoadError> = found
        .iter()
        .filter(|e| matches!(e, LoadError::Cycle { .. }))
        .collect();
    assert_eq!(cycles.len(), 2, "{found:#?}");
}

#[test]
fn several_root_conformance_clauses_can_fail_together() {
    // The clauses are independent where they can be, so a workflow is told
    // everything about its interface at once rather than one clause per fix.
    let source = r#"{
      "schema_version": 1,
      "inputs":  [ { "name": "in", "type": "dist" } ],
      "outputs": [],
      "nodes": [ { "id": "many", "type": "TestMultiToken" } ],
      "edges": []
    }"#;
    let found = errors(source);
    assert!(
        found.contains(&LoadError::RootHasInputs { count: 1 }),
        "{found:#?}"
    );
    assert!(
        found.contains(&LoadError::RootOutputCount { count: 0 }),
        "{found:#?}"
    );
    assert!(found.contains(&LoadError::RootHasNoSource), "{found:#?}");
}

#[test]
fn a_workflow_that_only_fails_conformance_still_loads_as_a_subgraph() {
    // Same document, two questions. This is what makes muxing two complete
    // samplers expressible without a special case (section 4.6).
    let source = r#"{
      "schema_version": 1,
      "inputs":  [ { "name": "in",  "type": "dist" } ],
      "outputs": [ { "name": "out", "type": "dist" } ],
      "nodes": [ { "id": "scale", "type": "TestScale" } ],
      "edges": []
    }"#;
    let as_root = load_root(&parse(source), &registry(), &NoSubgraphs).expect("nothing fatal");
    assert!(!as_root.is_runnable());

    // As a subgraph its only remaining fault is the unconnected input, which
    // the child's own `inputs` will feed once inlining exists.
    let embedded = load(&parse(source), &registry(), &NoSubgraphs).expect("nothing fatal");
    assert_eq!(
        embedded.errors(),
        [LoadError::PortNotConnected {
            target: "scale.dist".to_string()
        }]
    );
}

// ---------------------------------------------------------------- bindings
//
// Section 4.5's three resolution modes, decided once at load. A `choice` is
// structural and narrows text to a declared variant; everything else is
// dynamic and resolves to a number.

/// A chain whose gate takes an `on_empty` binding and whose scale takes a
/// numeric one.
fn bound_chain(gate_params: &str, scale_params: &str) -> String {
    format!(
        r#"{{
      "schema_version": 1,
      "arguments": [
        {{ "name": "factor", "type": "float", "default": 1.0,
           "range": {{ "min": 0.0, "max": 2.0 }} }},
        {{ "name": "wide",   "type": "float", "default": 1.0,
           "range": {{ "min": 0.0, "max": 99.0 }} }}
      ],
      "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
      "nodes": [
        {{ "id": "src",   "type": "TestLogits" }},
        {{ "id": "gate",  "type": "TestRequireNonEmpty"{gate_params} }},
        {{ "id": "scale", "type": "TestScale"{scale_params} }},
        {{ "id": "pick",  "type": "TestSample" }},
        {{ "id": "out",   "type": "TestOutput", "params": {{ "port": {{ "value": "out" }} }} }}
      ],
      "edges": [
        {{ "from": {{ "node": "src",   "port": "dist" }},  "to": {{ "node": "gate",  "port": "dist" }} }},
        {{ "from": {{ "node": "gate",  "port": "dist" }},  "to": {{ "node": "scale", "port": "dist" }} }},
        {{ "from": {{ "node": "scale", "port": "dist" }},  "to": {{ "node": "pick",  "port": "dist" }} }},
        {{ "from": {{ "node": "pick",  "port": "token" }}, "to": {{ "node": "out",   "port": "in" }} }}
      ]
    }}"#
    )
}

fn plan_for(graph: &CompiledGraph, node: &str, param: &str) -> ParamBinding {
    graph
        .nodes()
        .iter()
        .find(|compiled| compiled.path().as_str() == node)
        .expect("declared")
        .param(param)
        .expect("declared")
        .binding
        .clone()
}

#[test]
fn a_choice_parameter_is_bound_by_naming_one_of_its_variants() {
    // The reason a binding admits text at all. Before this the mode could only
    // be written as a magic number, which would put it in the content hash and
    // on the Canvas node face as one.
    let graph = compile_ok(&bound_chain(
        r#", "params": { "on_empty": { "value": "ignore" } }"#,
        "",
    ));
    assert_eq!(graph.len(), 5);
}

#[test]
fn a_choice_bound_to_an_undeclared_variant_lists_the_ones_that_exist() {
    let found = errors(&bound_chain(
        r#", "params": { "on_empty": { "value": "keep_top_1" } }"#,
        "",
    ));
    assert_eq!(found.len(), 1, "{found:#?}");
    let LoadError::Binding { id, param, source } = &found[0] else {
        panic!("expected a binding error, got {found:#?}");
    };
    assert_eq!((id.as_str(), param.as_str()), ("gate", "on_empty"));
    assert_eq!(
        *source,
        BindingError::UnknownVariant {
            variant: "keep_top_1".to_string(),
            variants: "error, ignore".to_string(),
        }
    );
}

#[test]
fn a_choice_cannot_be_bound_to_a_number() {
    let found = errors(&bound_chain(
        r#", "params": { "on_empty": { "value": 1 } }"#,
        "",
    ));
    assert!(
        found.iter().any(|e| matches!(
            e,
            LoadError::Binding {
                source: BindingError::NotAVariant { .. },
                ..
            }
        )),
        "{found:#?}"
    );
}

#[test]
fn a_choice_cannot_be_bound_to_an_argument_because_arguments_are_numeric() {
    let found = errors(&bound_chain(
        r#", "params": { "on_empty": { "$arg": "factor" } }"#,
        "",
    ));
    assert!(
        found.iter().any(|e| matches!(
            e,
            LoadError::Binding {
                source: BindingError::StructuralFromArgument { .. },
                ..
            }
        )),
        "{found:#?}"
    );
}

#[test]
fn a_numeric_parameter_cannot_be_bound_to_text() {
    let found = errors(&bound_chain(
        "",
        r#", "params": { "factor": { "value": "loud" } }"#,
    ));
    assert!(
        found.iter().any(|e| matches!(
            e,
            LoadError::Binding {
                source: BindingError::NotANumber { .. },
                ..
            }
        )),
        "{found:#?}"
    );
}

#[test]
fn a_literal_is_checked_against_the_parameters_range_at_load() {
    // Not at the request that happens to use it: the value is written into the
    // artifact, so the artifact is what is wrong.
    let found = errors(&bound_chain(
        "",
        r#", "params": { "factor": { "value": 99.0 } }"#,
    ));
    assert!(
        found.iter().any(|e| matches!(
            e,
            LoadError::Binding {
                source: BindingError::Value(_),
                ..
            }
        )),
        "{found:#?}"
    );
}

#[test]
fn an_unbound_parameter_plans_to_its_declared_default() {
    let graph = compile_ok(&bound_chain("", ""));
    assert_eq!(
        plan_for(&graph, "scale", "factor"),
        ParamBinding::Literal(1.0)
    );
}

#[test]
fn a_literal_binding_plans_to_that_value() {
    let graph = compile_ok(&bound_chain(
        "",
        r#", "params": { "factor": { "value": 1.5 } }"#,
    ));
    assert_eq!(
        plan_for(&graph, "scale", "factor"),
        ParamBinding::Literal(1.5)
    );
}

#[test]
fn an_argument_binding_plans_to_the_argument() {
    let graph = compile_ok(&bound_chain(
        "",
        r#", "params": { "factor": { "$arg": "factor" } }"#,
    ));
    assert_eq!(
        plan_for(&graph, "scale", "factor"),
        ParamBinding::Argument("factor".to_string())
    );
}

#[test]
fn an_argument_that_ranges_wider_than_the_parameter_fails_at_load() {
    // Section 4.6's containment check, at the root rather than across a
    // subgraph boundary: a request could otherwise supply a value the parameter
    // rejects, and the failure would arrive per-request rather than per-file.
    let found = errors(&bound_chain(
        "",
        r#", "params": { "factor": { "$arg": "wide" } }"#,
    ));
    assert!(
        found.iter().any(|e| matches!(
            e,
            LoadError::Binding {
                source: BindingError::RangeNotContained { .. },
                ..
            }
        )),
        "{found:#?}"
    );
}

#[test]
fn a_binding_to_an_undeclared_argument_lists_what_is_declared() {
    let found = errors(&bound_chain(
        "",
        r#", "params": { "factor": { "$arg": "nope" } }"#,
    ));
    let Some(LoadError::Binding {
        source: BindingError::UnknownArgument { declared, .. },
        ..
    }) = found.first()
    else {
        panic!("expected an unknown-argument error, got {found:#?}");
    };
    assert_eq!(declared, "factor, wide");
}

#[test]
fn a_binding_naming_no_parameter_is_reported_once() {
    // Once, not twice: the structural pass skips it precisely so the binding
    // pass can be the single place that reports it.
    let found = errors(&bound_chain(
        "",
        r#", "params": { "gain": { "value": 1.0 } }"#,
    ));
    assert_eq!(found.len(), 1, "{found:#?}");
    assert!(
        matches!(
            &found[0],
            LoadError::Binding { param, source: BindingError::UnknownParam { .. }, .. }
                if param == "gain"
        ),
        "{found:#?}"
    );
}

#[test]
fn an_edge_outranks_a_literal_written_alongside_it() {
    // Section 4.5's precedence, and not an error: a workflow may carry a
    // literal for a parameter an edge also drives, and the signal simply wins.
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "src",   "type": "TestLogits" },
        { "id": "knob",  "type": "TestRoll" },
        { "id": "scale", "type": "TestScale", "params": { "factor": { "value": 1.5 } } },
        { "id": "pick",  "type": "TestSample" },
        { "id": "out",   "type": "TestOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "src",   "port": "dist" },  "to": { "node": "scale", "port": "dist" } },
        { "from": { "node": "knob",  "port": "value" }, "to": { "node": "scale", "port": "factor" } },
        { "from": { "node": "scale", "port": "dist" },  "to": { "node": "pick",  "port": "dist" } },
        { "from": { "node": "pick",  "port": "token" }, "to": { "node": "out",   "port": "in" } }
      ]
    }"#;
    let graph = compile_ok(source);
    assert!(matches!(
        plan_for(&graph, "scale", "factor"),
        ParamBinding::Edge(_)
    ));
}

#[test]
fn a_rejected_binding_falls_back_to_the_default_so_the_rest_still_compiles() {
    // A bad binding stops the workflow running, not the rest of it being
    // checked. Two independent faults here, and both are reported.
    let source = bound_chain(
        r#", "params": { "on_empty": { "value": "keep_top_1" } }"#,
        r#", "params": { "factor": { "value": 99.0 } }"#,
    );
    let loaded = load_root(&parse(&source), &registry(), &NoSubgraphs).expect("nothing fatal");
    assert_eq!(loaded.errors().len(), 2, "{:#?}", loaded.errors());
    assert_eq!(loaded.nodes().len(), 5, "the graph is still fully built");
}
