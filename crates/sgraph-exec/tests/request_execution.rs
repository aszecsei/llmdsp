//! Per-request parameter values, cost, and buffer liveness (sections 4.4, 4.5,
//! 5.1).
//!
//! What a compiled graph owes an executor that does not exist yet: the values
//! each node reads, what the graph costs before it is run, and when each buffer
//! may go back to the pool.

mod common;

use std::collections::BTreeMap;

use common::registry;
use sgraph_exec::{
    CompiledGraph, CostClass, NoSubgraphs, ParamValue, PortSource, Signal, compile_root,
};
use sgraph_format::{ResolvedArgs, Workflow, resolve};

fn parse(source: &str) -> Workflow {
    serde_json::from_str(source).expect("workflow should parse")
}

fn compile(source: &str) -> (CompiledGraph, Workflow) {
    let workflow = parse(source);
    let graph = compile_root(&workflow, &registry(), &NoSubgraphs)
        .unwrap_or_else(|errors| panic!("should compile, got {errors:#?}"));
    (graph, workflow)
}

fn args(workflow: &Workflow, supplied: &[(&str, f64)]) -> ResolvedArgs {
    let supplied = supplied
        .iter()
        .map(|(name, value)| (name.to_string(), sgraph_format::ArgValue::Float(*value)))
        .collect::<BTreeMap<_, _>>();
    resolve(&workflow.arguments, &supplied).expect("arguments resolve")
}

fn index_of(graph: &CompiledGraph, path: &str) -> usize {
    graph
        .nodes()
        .iter()
        .position(|node| node.path().as_str() == path)
        .expect("declared")
}

/// `logits -> scale -> pick -> out`, with `scale.factor` bound as named.
fn chain(binding: &str) -> String {
    format!(
        r#"{{
  "schema_version": 1,
  "arguments": [
    {{ "name": "strength", "type": "float", "default": 0.5,
       "range": {{ "min": 0.0, "max": 8.0 }} }},
    {{ "name": "loose", "type": "float", "default": 0.5 }}
  ],
  "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
  "nodes": [
    {{ "id": "logits", "type": "TestLogits" }},
    {{ "id": "scale",  "type": "TestScale"{binding} }},
    {{ "id": "pick",   "type": "TestSample" }},
    {{ "id": "out",    "type": "TestOutput", "params": {{ "port": {{ "value": "out" }} }} }}
  ],
  "edges": [
    {{ "from": {{ "node": "logits", "port": "dist" }},  "to": {{ "node": "scale", "port": "dist" }} }},
    {{ "from": {{ "node": "scale",  "port": "dist" }},  "to": {{ "node": "pick",  "port": "dist" }} }},
    {{ "from": {{ "node": "pick",   "port": "token" }}, "to": {{ "node": "out",   "port": "in" }} }}
  ]
}}"#
    )
}

// ------------------------------------------------------- request resolution

#[test]
fn a_literal_bound_parameter_resolves_to_what_the_workflow_wrote() {
    let (graph, workflow) = compile(&chain(r#", "params": { "factor": { "value": 2.5 } }"#));
    let params = graph
        .resolve_params(&args(&workflow, &[]))
        .expect("resolves");

    assert_eq!(
        params.values(index_of(&graph, "scale")),
        [ParamValue {
            name: "factor",
            value: 2.5
        }]
    );
}

#[test]
fn an_argument_bound_parameter_resolves_to_what_the_request_supplied() {
    // Once, at the request boundary -- not per token. Section 4.5 says argument
    // resolution happens there and never mid-generation.
    let (graph, workflow) = compile(&chain(
        r#", "params": { "factor": { "$arg": "strength" } }"#,
    ));

    let params = graph
        .resolve_params(&args(&workflow, &[("strength", 3.0)]))
        .expect("resolves");
    assert_eq!(params.values(index_of(&graph, "scale"))[0].value, 3.0);

    let params = graph
        .resolve_params(&args(&workflow, &[]))
        .expect("resolves");
    assert_eq!(
        params.values(index_of(&graph, "scale"))[0].value,
        0.5,
        "the declared default"
    );
}

#[test]
fn an_unbound_parameter_resolves_to_its_declared_default() {
    let (graph, workflow) = compile(&chain(""));
    let params = graph
        .resolve_params(&args(&workflow, &[]))
        .expect("resolves");
    assert_eq!(params.values(index_of(&graph, "scale"))[0].value, 1.0);
}

#[test]
fn an_argument_with_no_declared_range_is_checked_when_it_is_read() {
    // Containment could not be proven at load, because `loose` declares no
    // range. That is exactly why the value is rechecked here rather than
    // trusted.
    let (graph, workflow) = compile(&chain(r#", "params": { "factor": { "$arg": "loose" } }"#));

    graph
        .resolve_params(&args(&workflow, &[("loose", 4.0)]))
        .expect("inside the parameter range");
    let rejected = graph
        .resolve_params(&args(&workflow, &[("loose", 99.0)]))
        .expect_err("outside the parameter's 0-8");
    assert!(rejected.to_string().contains("scale"), "{rejected}");
}

// ---------------------------------------------------------- signal-driven

/// `knob -> scale.factor`, so the parameter changes every evaluation.
const DRIVEN: &str = r#"{
  "schema_version": 1,
  "outputs": [ { "name": "out", "type": "token_seq" } ],
  "nodes": [
    { "id": "logits", "type": "TestLogits" },
    { "id": "knob",   "type": "TestRoll" },
    { "id": "scale",  "type": "TestScale", "params": { "factor": { "value": 2.0 } } },
    { "id": "pick",   "type": "TestSample" },
    { "id": "out",    "type": "TestOutput", "params": { "port": { "value": "out" } } }
  ],
  "edges": [
    { "from": { "node": "logits", "port": "dist" },  "to": { "node": "scale", "port": "dist" } },
    { "from": { "node": "knob",   "port": "value" }, "to": { "node": "scale", "port": "factor" } },
    { "from": { "node": "scale",  "port": "dist" },  "to": { "node": "pick",  "port": "dist" } },
    { "from": { "node": "pick",   "port": "token" }, "to": { "node": "out",   "port": "in" } }
  ]
}"#;

/// Signals as an executor would hold them: per node, what it emitted.
fn outputs_with(graph: &CompiledGraph, knob: f32) -> Vec<Vec<Signal>> {
    let mut outputs = vec![Vec::new(); graph.len()];
    outputs[index_of(graph, "knob")] = vec![Signal::Scalar(knob)];
    outputs
}

#[test]
fn a_signal_driven_parameter_is_read_from_the_graph_each_evaluation() {
    let (graph, workflow) = compile(DRIVEN);
    let mut params = graph
        .resolve_params(&args(&workflow, &[]))
        .expect("resolves");
    let scale = index_of(&graph, "scale");

    params
        .refresh(&graph, scale, &outputs_with(&graph, 3.0))
        .expect("in range");
    assert_eq!(params.values(scale)[0].value, 3.0);

    params
        .refresh(&graph, scale, &outputs_with(&graph, 0.5))
        .expect("in range");
    assert_eq!(
        params.values(scale)[0].value,
        0.5,
        "the value must not stick"
    );
}

#[test]
fn a_signal_outranks_the_literal_written_beside_it() {
    // Section 4.5's precedence, observed at the value rather than the plan: the
    // workflow says 2.0 and the edge says 3.0.
    let (graph, workflow) = compile(DRIVEN);
    let mut params = graph
        .resolve_params(&args(&workflow, &[]))
        .expect("resolves");
    let scale = index_of(&graph, "scale");

    params
        .refresh(&graph, scale, &outputs_with(&graph, 3.0))
        .expect("in range");
    assert_eq!(params.values(scale)[0].value, 3.0);
}

#[test]
fn a_signal_delivering_an_out_of_range_value_is_an_error_at_that_evaluation() {
    // An edge can deliver anything at any time, which no load-time check can
    // prevent. The failure names the node so a graph of any size can be
    // debugged from the message.
    let (graph, workflow) = compile(DRIVEN);
    let mut params = graph
        .resolve_params(&args(&workflow, &[]))
        .expect("resolves");
    let scale = index_of(&graph, "scale");

    let error = params
        .refresh(&graph, scale, &outputs_with(&graph, 99.0))
        .expect_err("TestScale accepts 0-8");
    assert!(error.to_string().contains("scale"), "{error}");
    assert!(error.to_string().contains("factor"), "{error}");
}

// ------------------------------------------------------------------- cost

#[test]
fn cost_counts_a_forward_pass_per_decode_node_and_nothing_else() {
    // Section 4.4 makes passes-per-token the figure that must be legible before
    // the first token, and that one needs no weight table to be exact.
    let (graph, _) = compile(&chain(""));
    let cost = graph.cost();

    assert_eq!(cost.forward_passes(), 1, "one TestLogits");
    assert_eq!(cost.decodes, 1);
    assert_eq!(cost.operations(), 4);
    assert_eq!(cost.worst(), Some(CostClass::Decode));
}

#[test]
fn a_second_source_doubles_the_forward_passes() {
    // Section 4.4: "a graph with one lookahead branch runs at least 2x the
    // forward passes of a plain chain". Whatever else it costs, that is the
    // number that must not arrive as unexplained slowness.
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "a",     "type": "TestLogits" },
        { "id": "b",     "type": "TestLogits" },
        { "id": "pick",  "type": "TestSample" },
        { "id": "probe", "type": "TestSample" },
        { "id": "one",   "type": "TestAcceptOne" },
        { "id": "out",   "type": "TestOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "a",     "port": "dist" },  "to": { "node": "pick",  "port": "dist" } },
        { "from": { "node": "b",     "port": "dist" },  "to": { "node": "probe", "port": "dist" } },
        { "from": { "node": "probe", "port": "token" }, "to": { "node": "one",   "port": "token" } },
        { "from": { "node": "pick",  "port": "token" }, "to": { "node": "out",   "port": "in" } }
      ]
    }"#;
    let graph = compile_root(&parse(source), &registry(), &NoSubgraphs)
        .unwrap_or_else(|errors| panic!("should compile, got {errors:#?}"));

    assert_eq!(graph.cost().forward_passes(), 2);
    assert_eq!(compile(&chain("")).0.cost().forward_passes(), 1);
}

#[test]
fn an_empty_graph_has_no_worst_class() {
    let (graph, _) = compile(&chain(""));
    assert_eq!(graph.cost().worst(), Some(CostClass::Decode));
    assert_eq!(sgraph_exec::CostEstimate::default().worst(), None);
}

// -------------------------------------------------------------- liveness

#[test]
fn a_buffer_is_released_after_the_last_node_that_reads_it() {
    // Computed from the graph rather than refcounted, which section 4.2's
    // single-consumer rule for dist is what makes possible.
    let (graph, _) = compile(&chain(""));
    let logits = index_of(&graph, "logits");
    let scale = index_of(&graph, "scale");

    assert_eq!(
        graph.nodes()[scale].releases(),
        [PortSource {
            node: logits,
            port: 0
        }],
        "logits' dist dies once scale has read it"
    );
}

#[test]
fn an_output_nothing_reads_is_released_by_its_own_producer() {
    // Otherwise a branch that goes nowhere leaks for the whole evaluation.
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "logits", "type": "TestLogits" },
        { "id": "split",  "type": "TestSplit" },
        { "id": "pick",   "type": "TestSample" },
        { "id": "out",    "type": "TestOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "logits", "port": "dist" },  "to": { "node": "split", "port": "dist" } },
        { "from": { "node": "split",  "port": "a" },     "to": { "node": "pick",  "port": "dist" } },
        { "from": { "node": "pick",   "port": "token" }, "to": { "node": "out",   "port": "in" } }
      ]
    }"#;
    let graph = compile_root(&parse(source), &registry(), &NoSubgraphs).expect("valid");
    let split = index_of(&graph, "split");

    // Port `b` feeds nothing, so `split` releases it itself.
    assert!(
        graph.nodes()[split].releases().contains(&PortSource {
            node: split,
            port: 1
        }),
        "{:?}",
        graph.nodes()[split].releases()
    );
}

#[test]
fn every_output_is_released_exactly_once_somewhere() {
    // The property the pool depends on: its live count returns to zero at the
    // end of an evaluation, and no buffer is freed twice.
    let (graph, _) = compile(&chain(""));

    let mut seen: Vec<PortSource> = Vec::new();
    for node in graph.nodes() {
        seen.extend_from_slice(node.releases());
    }

    let expected: usize = graph
        .nodes()
        .iter()
        .map(|node| node.node().ports().outputs().len())
        .sum();
    assert_eq!(
        seen.len(),
        expected,
        "one release per output port: {seen:?}"
    );

    seen.sort_by_key(|source| (source.node, source.port));
    seen.dedup();
    assert_eq!(seen.len(), expected, "and no output released twice");
}

#[test]
fn a_release_never_precedes_the_node_that_reads_the_buffer() {
    let (graph, _) = compile(DRIVEN);

    for (index, node) in graph.nodes().iter().enumerate() {
        for released in node.releases() {
            assert!(
                released.node <= index,
                "{} releases a buffer produced later at {}",
                node.path(),
                released.node
            );
        }
    }
}

#[test]
fn a_parameter_driving_edge_keeps_its_source_alive_too() {
    // A scalar feeding a parameter is a reader like any other; forgetting it
    // would free the buffer under a node still due to read it.
    let (graph, _) = compile(DRIVEN);
    let knob = index_of(&graph, "knob");
    let scale = index_of(&graph, "scale");

    assert!(
        graph.nodes()[scale].releases().contains(&PortSource {
            node: knob,
            port: 0
        }),
        "{:?}",
        graph.nodes()[scale].releases()
    );
}

// -------------------------------------------------------- continuous knobs

#[test]
fn a_signal_driving_an_int_parameter_is_rounded() {
    // A control signal is continuous and an `int` knob is not, and a controller
    // driving one is the ordinary case -- Mirostat computes its `k` from a
    // real-valued estimate. Rejecting the fraction would make a controller
    // unable to drive any integer knob at all.
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "logits", "type": "TestLogits" },
        { "id": "knob",   "type": "TestRoll" },
        { "id": "gate",   "type": "TestCounted" },
        { "id": "pick",   "type": "TestSample" },
        { "id": "out",    "type": "TestOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "logits", "port": "dist" },  "to": { "node": "gate", "port": "dist" } },
        { "from": { "node": "knob",   "port": "value" }, "to": { "node": "gate", "port": "count" } },
        { "from": { "node": "gate",   "port": "dist" },  "to": { "node": "pick", "port": "dist" } },
        { "from": { "node": "pick",   "port": "token" }, "to": { "node": "out",  "port": "in" } }
      ]
    }"#;
    let (graph, workflow) = compile(source);
    let mut params = graph
        .resolve_params(&args(&workflow, &[]))
        .expect("resolves");
    let gate = index_of(&graph, "gate");

    let mut outputs = vec![Vec::new(); graph.len()];
    outputs[index_of(&graph, "knob")] = vec![Signal::Scalar(3.4)];
    params.refresh(&graph, gate, &outputs).expect("rounds down");
    assert_eq!(params.values(gate)[0].value, 3.0);

    outputs[index_of(&graph, "knob")] = vec![Signal::Scalar(3.6)];
    params.refresh(&graph, gate, &outputs).expect("rounds up");
    assert_eq!(params.values(gate)[0].value, 4.0);
}

#[test]
fn a_fractional_literal_on_an_int_parameter_is_still_rejected() {
    // That one is someone being wrong rather than a control loop doing its job,
    // and it is written into the artifact where it can be fixed.
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "logits", "type": "TestLogits" },
        { "id": "gate",   "type": "TestCounted", "params": { "count": { "value": 3.5 } } },
        { "id": "pick",   "type": "TestSample" },
        { "id": "out",    "type": "TestOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "logits", "port": "dist" },  "to": { "node": "gate", "port": "dist" } },
        { "from": { "node": "gate",   "port": "dist" },  "to": { "node": "pick", "port": "dist" } },
        { "from": { "node": "pick",   "port": "token" }, "to": { "node": "out",  "port": "in" } }
      ]
    }"#;
    let errors =
        compile_root(&parse(source), &registry(), &NoSubgraphs).expect_err("3.5 is not an integer");
    assert!(
        errors
            .iter()
            .any(|e| e.to_string().contains("not an integer")),
        "{errors:#?}"
    );
}
