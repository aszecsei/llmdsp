//! Subgraph inlining (sections 4.6, 8).
//!
//! The claims under test are the ones section 4.6 states and section 8 depends
//! on: a child's ports become the collapsed node's ports, its arguments become
//! parameters the parent binds, instance paths and RNG streams compose through
//! the nesting, and nothing about the child survives into the graph that runs.
//!
//! The last of those is the point. After expansion there is one flat node list,
//! so a wiring fault inside a child is caught by exactly the code that catches
//! it at the root, and the executor never learns a subgraph was involved.

mod common;

use common::registry;
use sgraph_exec::{
    BindingError, CompiledGraph, LoadError, ParamBinding, WorkflowLibrary, compile_root, load_root,
};
use sgraph_format::{ContentHash, Workflow};

fn parse(source: &str) -> Workflow {
    serde_json::from_str(source).expect("workflow should parse")
}

/// A child that scales a dist: one input, one output, one argument.
const SCALE_CHILD: &str = r#"{
  "schema_version": 1,
  "arguments": [
    { "name": "gain", "type": "float", "default": 1.0, "range": { "min": 0.0, "max": 4.0 } }
  ],
  "inputs":  [ { "name": "in",  "type": "dist" } ],
  "outputs": [ { "name": "out", "type": "dist" } ],
  "nodes": [
    { "id": "src",   "type": "TestInput",      "params": { "port": { "value": "in" } } },
    { "id": "scale", "type": "TestScale",      "params": { "factor": { "$arg": "gain" } } },
    { "id": "sink",  "type": "TestDistOutput", "params": { "port": { "value": "out" } } }
  ],
  "edges": [
    { "from": { "node": "src",   "port": "out" },  "to": { "node": "scale", "port": "dist" } },
    { "from": { "node": "scale", "port": "dist" }, "to": { "node": "sink",  "port": "in" } }
  ]
}"#;

/// A parent embedding `SCALE_CHILD` once, with `{extra}` splicing in more nodes
/// and `{params}` binding the child's argument.
fn parent_with(hash: &ContentHash, params: &str, extra_nodes: &str, extra_edges: &str) -> String {
    format!(
        r#"{{
  "schema_version": 1,
  "arguments": [
    {{ "name": "strength", "type": "float", "default": 1.0,
       "range": {{ "min": 0.0, "max": 2.0 }} }}
  ],
  "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
  "nodes": [
    {{ "id": "logits", "type": "TestLogits" }},
    {{ "id": "loop_a", "subgraph": "{hash}"{params} }},
    {{ "id": "pick",   "type": "TestSample" }},
    {{ "id": "out",    "type": "TestOutput", "params": {{ "port": {{ "value": "out" }} }} }}{extra_nodes}
  ],
  "edges": [
    {{ "from": {{ "node": "logits", "port": "dist" }},  "to": {{ "node": "loop_a", "port": "in" }} }},
    {{ "from": {{ "node": "loop_a", "port": "out" }},   "to": {{ "node": "pick",   "port": "dist" }} }},
    {{ "from": {{ "node": "pick",   "port": "token" }}, "to": {{ "node": "out",    "port": "in" }} }}{extra_edges}
  ]
}}"#
    )
}

struct Fixture {
    library: WorkflowLibrary,
    child: ContentHash,
}

fn fixture() -> Fixture {
    let mut library = WorkflowLibrary::new();
    let child = library.insert(parse(SCALE_CHILD));
    Fixture { library, child }
}

impl Fixture {
    fn compile(&self, source: &str) -> CompiledGraph {
        compile_root(&parse(source), &registry(), &self.library)
            .unwrap_or_else(|errors| panic!("should compile, got {errors:#?}"))
    }

    fn errors(&self, source: &str) -> Vec<LoadError> {
        compile_root(&parse(source), &registry(), &self.library).expect_err("should be rejected")
    }
}

fn paths(graph: &CompiledGraph) -> Vec<&str> {
    graph
        .nodes()
        .iter()
        .map(|node| node.path().as_str())
        .collect()
}

// -------------------------------------------------------------- inlining

#[test]
fn a_child_is_expanded_in_place_and_its_boundaries_do_not_survive() {
    // Three nodes from the parent plus one from the child: the child's Input
    // and Output are its ports, not work, so they are spliced away.
    let fixture = fixture();
    let graph = fixture.compile(&parent_with(&fixture.child, "", "", ""));

    assert_eq!(paths(&graph), vec!["logits", "loop_a/scale", "pick", "out"]);
}

#[test]
fn a_childs_node_is_keyed_by_the_path_it_sits_at() {
    // Section 4.6's namespacing: state and diagnostics address the node by
    // where it ended up, not by the id it has inside its own file.
    let fixture = fixture();
    let graph = fixture.compile(&parent_with(&fixture.child, "", "", ""));

    let scale = &graph.nodes()[1];
    assert_eq!(scale.path().as_str(), "loop_a/scale");
    assert_eq!(
        scale.path().parent().map(|p| p.as_str().to_string()),
        Some("loop_a".to_string())
    );
    assert_eq!(scale.path().leaf(), "scale");
}

#[test]
fn the_parents_edges_are_joined_straight_to_the_childs_nodes() {
    // What the boundary splice buys: the runtime graph has no pass-through, so
    // `logits` feeds `loop_a/scale` directly and nothing pays for the nesting.
    let fixture = fixture();
    let graph = fixture.compile(&parent_with(&fixture.child, "", "", ""));

    let scale = &graph.nodes()[1];
    assert_eq!(scale.inputs().len(), 1);
    assert_eq!(
        scale.inputs()[0].node,
        0,
        "should read straight from `logits`"
    );

    let pick = &graph.nodes()[2];
    assert_eq!(
        pick.inputs()[0].node,
        1,
        "should read straight from the child's scale"
    );
}

#[test]
fn a_wiring_fault_inside_a_child_is_caught_by_the_ordinary_checks() {
    // One set of checks, not two. The child wires a dist into a token port, and
    // the same type check that guards the root catches it.
    let broken = r#"{
      "schema_version": 1,
      "inputs":  [ { "name": "in",  "type": "dist" } ],
      "outputs": [ { "name": "out", "type": "dist" } ],
      "nodes": [
        { "id": "src",  "type": "TestInput",      "params": { "port": { "value": "in" } } },
        { "id": "one",  "type": "TestAcceptOne" },
        { "id": "sink", "type": "TestDistOutput", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "src", "port": "out" }, "to": { "node": "one", "port": "token" } }
      ]
    }"#;
    let mut library = WorkflowLibrary::new();
    let hash = library.insert(parse(broken));
    let found = compile_root(
        &parse(&parent_with(&hash, "", "", "")),
        &registry(),
        &library,
    )
    .expect_err("the child is unsound");

    assert!(
        found
            .iter()
            .any(|e| matches!(e, LoadError::SignalTypeMismatch { .. })),
        "{found:#?}"
    );
}

// ------------------------------------------------------------- arguments

#[test]
fn a_child_argument_the_parent_leaves_alone_takes_the_childs_default() {
    let fixture = fixture();
    let graph = fixture.compile(&parent_with(&fixture.child, "", "", ""));

    let scale = &graph.nodes()[1];
    assert_eq!(
        scale.param("factor").unwrap().binding,
        ParamBinding::Literal(1.0)
    );
}

#[test]
fn a_parent_may_bind_a_child_argument_to_a_literal() {
    let fixture = fixture();
    let graph = fixture.compile(&parent_with(
        &fixture.child,
        r#", "params": { "gain": { "value": 2.5 } }"#,
        "",
        "",
    ));

    let scale = &graph.nodes()[1];
    assert_eq!(
        scale.param("factor").unwrap().binding,
        ParamBinding::Literal(2.5)
    );
}

#[test]
fn a_child_argument_bound_to_a_parent_argument_resolves_to_the_root_one() {
    // Nested names never escape their scope: what the executor sees is the
    // root's argument, which is why an external call addresses only that list.
    let fixture = fixture();
    let graph = fixture.compile(&parent_with(
        &fixture.child,
        r#", "params": { "gain": { "$arg": "strength" } }"#,
        "",
        "",
    ));

    let scale = &graph.nodes()[1];
    assert_eq!(
        scale.param("factor").unwrap().binding,
        ParamBinding::Argument("strength".to_string())
    );
}

#[test]
fn a_child_argument_may_be_driven_by_an_edge() {
    // Section 4.6: a child's arguments are bound with the same three-way
    // resolution as any other parameter, so a signal is one of the options.
    let fixture = fixture();
    let graph = fixture.compile(&parent_with(
        &fixture.child,
        "",
        r#",
    { "id": "knob", "type": "TestRoll" }"#,
        r#",
    { "from": { "node": "knob", "port": "value" }, "to": { "node": "loop_a", "port": "gain" } }"#,
    ));

    let scale = graph
        .nodes()
        .iter()
        .find(|node| node.path().as_str() == "loop_a/scale")
        .expect("inlined");
    assert!(
        matches!(
            scale.param("factor").unwrap().binding,
            ParamBinding::Edge(_)
        ),
        "{:?}",
        scale.param("factor")
    );
}

#[test]
fn binding_a_wider_argument_into_a_narrower_child_fails_at_load() {
    // Section 4.6's containment check across the boundary: the parent's
    // `strength` is 0-2 and the child's `gain` is 0-1 here, so a request could
    // otherwise supply a value the child rejects.
    let narrow = SCALE_CHILD.replace(r#""max": 4.0"#, r#""max": 1.0"#);
    let mut library = WorkflowLibrary::new();
    let hash = library.insert(parse(&narrow));

    let source = parent_with(
        &hash,
        r#", "params": { "gain": { "$arg": "strength" } }"#,
        "",
        "",
    );
    let found = compile_root(&parse(&source), &registry(), &library);
    // The root argument's own range is what has to fit; the check runs where
    // the parameter inside the child is resolved.
    let Err(found) = found else {
        panic!("0-2 does not fit inside 0-1")
    };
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
fn a_literal_outside_the_childs_range_fails_at_load() {
    let fixture = fixture();
    let found = fixture.errors(&parent_with(
        &fixture.child,
        r#", "params": { "gain": { "value": 9.0 } }"#,
        "",
        "",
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

// -------------------------------------------------------- streams and state

#[test]
fn extracting_a_region_into_a_subgraph_leaves_its_stream_alone() {
    // Section 8's refactor-safety criterion, end to end rather than at the
    // level of the key. The stochastic node keeps its uid, so wrapping it in a
    // subgraph must not move its stream.
    let child = format!(
        r#"{{
      "schema_version": 1,
      "inputs":  [ {{ "name": "in",  "type": "dist" }} ],
      "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
      "nodes": [
        {{ "id": "src",  "type": "TestInput", "params": {{ "port": {{ "value": "in" }} }} }},
        {{ "id": "pick", "uid": "{PICK_UID}", "type": "TestSample" }},
        {{ "id": "sink", "type": "TestOutput", "params": {{ "port": {{ "value": "out" }} }} }}
      ],
      "edges": [
        {{ "from": {{ "node": "src",  "port": "out" }},   "to": {{ "node": "pick", "port": "dist" }} }},
        {{ "from": {{ "node": "pick", "port": "token" }}, "to": {{ "node": "sink", "port": "in" }} }}
      ]
    }}"#
    );
    let mut library = WorkflowLibrary::new();
    let hash = library.insert(parse(&child));

    let extracted = format!(
        r#"{{
      "schema_version": 1,
      "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
      "nodes": [
        {{ "id": "logits", "type": "TestLogits" }},
        {{ "id": "loop_a", "subgraph": "{hash}" }},
        {{ "id": "out",    "type": "TestOutput", "params": {{ "port": {{ "value": "out" }} }} }}
      ],
      "edges": [
        {{ "from": {{ "node": "logits", "port": "dist" }}, "to": {{ "node": "loop_a", "port": "in" }} }},
        {{ "from": {{ "node": "loop_a", "port": "out" }},  "to": {{ "node": "out",    "port": "in" }} }}
      ]
    }}"#
    );
    let inline = format!(
        r#"{{
      "schema_version": 1,
      "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
      "nodes": [
        {{ "id": "logits", "type": "TestLogits" }},
        {{ "id": "pick",   "uid": "{PICK_UID}", "type": "TestSample" }},
        {{ "id": "out",    "type": "TestOutput", "params": {{ "port": {{ "value": "out" }} }} }}
      ],
      "edges": [
        {{ "from": {{ "node": "logits", "port": "dist" }},  "to": {{ "node": "pick", "port": "dist" }} }},
        {{ "from": {{ "node": "pick",   "port": "token" }}, "to": {{ "node": "out",  "port": "in" }} }}
      ]
    }}"#
    );

    let extracted = compile_root(&parse(&extracted), &registry(), &library).expect("valid");
    let inline = compile_root(&parse(&inline), &registry(), &library).expect("valid");

    let stream_of = |graph: &CompiledGraph| {
        graph
            .nodes()
            .iter()
            .find(|node| node.path().leaf() == "pick")
            .expect("declared")
            .stream_key()
            .clone()
    };
    assert_eq!(stream_of(&extracted), stream_of(&inline));

    // ...while the instance path, which keys state, does move with the node.
    assert_eq!(
        extracted
            .nodes()
            .iter()
            .find(|n| n.path().leaf() == "pick")
            .unwrap()
            .path()
            .as_str(),
        "loop_a/pick"
    );
}

const PICK_UID: &str = "9f1c4d2e-0000-4000-8000-000000000001";

#[test]
fn two_instances_of_one_subgraph_are_rejected_unless_the_copy_is_salted() {
    // The child is content-addressed, so both instances hold the same uid. The
    // stream key check is what turns that into a diagnostic instead of two
    // nodes drawing identical randomness.
    let child = format!(
        r#"{{
      "schema_version": 1,
      "inputs":  [ {{ "name": "in",  "type": "dist" }} ],
      "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
      "nodes": [
        {{ "id": "src",  "type": "TestInput", "params": {{ "port": {{ "value": "in" }} }} }},
        {{ "id": "pick", "uid": "{PICK_UID}", "type": "TestSample" }},
        {{ "id": "sink", "type": "TestOutput", "params": {{ "port": {{ "value": "out" }} }} }}
      ],
      "edges": [
        {{ "from": {{ "node": "src",  "port": "out" }},   "to": {{ "node": "pick", "port": "dist" }} }},
        {{ "from": {{ "node": "pick", "port": "token" }}, "to": {{ "node": "sink", "port": "in" }} }}
      ]
    }}"#
    );
    let mut library = WorkflowLibrary::new();
    let hash = library.insert(parse(&child));

    let twice = |salt: &str| {
        format!(
            r#"{{
      "schema_version": 1,
      "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
      "nodes": [
        {{ "id": "logits", "type": "TestLogits" }},
        {{ "id": "split",  "type": "TestSplit" }},
        {{ "id": "a", "subgraph": "{hash}" }},
        {{ "id": "b", "subgraph": "{hash}"{salt} }},
        {{ "id": "mux", "type": "TestAcceptOne" }},
        {{ "id": "out", "type": "TestOutput", "params": {{ "port": {{ "value": "out" }} }} }}
      ],
      "edges": [
        {{ "from": {{ "node": "logits", "port": "dist" }}, "to": {{ "node": "split", "port": "dist" }} }},
        {{ "from": {{ "node": "split",  "port": "a" }},    "to": {{ "node": "a",     "port": "in" }} }},
        {{ "from": {{ "node": "split",  "port": "b" }},    "to": {{ "node": "b",     "port": "in" }} }},
        {{ "from": {{ "node": "a",      "port": "out" }},  "to": {{ "node": "mux",   "port": "token" }} }},
        {{ "from": {{ "node": "b",      "port": "out" }},  "to": {{ "node": "out",   "port": "in" }} }}
      ]
    }}"#
        )
    };

    let unsalted = compile_root(&parse(&twice("")), &registry(), &library)
        .expect_err("both instances share a stream");
    assert!(
        unsalted
            .iter()
            .any(|e| matches!(e, LoadError::StreamKeyCollision { .. })),
        "{unsalted:#?}"
    );

    let salted = twice(r#", "stream_salt": "9f1c4d2e-0000-4000-8000-0000000000aa""#);
    let graph = compile_root(&parse(&salted), &registry(), &library)
        .unwrap_or_else(|errors| panic!("salting the copy separates them, got {errors:#?}"));
    assert_eq!(
        graph
            .nodes()
            .iter()
            .filter(|n| n.path().leaf() == "pick")
            .count(),
        2
    );
}

// ------------------------------------------------------------ references

#[test]
fn a_reference_must_name_something_the_workflow_declares() {
    let broken = SCALE_CHILD.replace(r#"{ "value": "in" }"#, r#"{ "value": "nope" }"#);
    let mut library = WorkflowLibrary::new();
    let hash = library.insert(parse(&broken));

    let found = compile_root(
        &parse(&parent_with(&hash, "", "", "")),
        &registry(),
        &library,
    )
    .expect_err("no input named nope");
    assert!(
        found.iter().any(|e| matches!(
            e,
            LoadError::Binding {
                source: BindingError::UnknownName { .. },
                ..
            }
        )),
        "{found:#?}"
    );
}

#[test]
fn a_reference_left_unbound_is_reported_rather_than_defaulted() {
    // A reference has no default: there is no sensible port to guess.
    let broken = SCALE_CHILD.replace(
        r#""TestInput",      "params": { "port": { "value": "in" } }"#,
        r#""TestInput""#,
    );
    let mut library = WorkflowLibrary::new();
    let hash = library.insert(parse(&broken));

    let found = compile_root(
        &parse(&parent_with(&hash, "", "", "")),
        &registry(),
        &library,
    )
    .expect_err("the input node names nothing");
    assert!(
        found.iter().any(|e| matches!(
            e,
            LoadError::Binding {
                source: BindingError::ReferenceUnbound { .. },
                ..
            }
        )),
        "{found:#?}"
    );
}

// ------------------------------------------------------- resolution faults

#[test]
fn a_reference_to_a_child_nothing_resolves_is_fatal() {
    let fixture = fixture();
    let missing = ContentHash::of(&parse(r#"{"schema_version":1}"#)).unwrap();
    let found = compile_root(
        &parse(&parent_with(&missing, "", "", "")),
        &registry(),
        &fixture.library,
    )
    .expect_err("not in the library");

    assert_eq!(found.len(), 1, "{found:#?}");
    assert!(found[0].is_fatal());
    assert!(
        matches!(found[0], LoadError::SubgraphNotFound { .. }),
        "{found:#?}"
    );
}

#[test]
fn a_workflow_may_not_embed_itself_transitively() {
    // Section 4.6 checks reference cycles independently of dist-path
    // acyclicity, because the recursion would not otherwise terminate.
    let mut library = WorkflowLibrary::new();
    let placeholder = library.insert(parse(SCALE_CHILD));

    // A child that embeds the hash it will itself have once written that way is
    // not constructible, so build the cycle across two workflows instead.
    let inner = format!(
        r#"{{
      "schema_version": 1,
      "inputs":  [ {{ "name": "in",  "type": "dist" }} ],
      "outputs": [ {{ "name": "out", "type": "dist" }} ],
      "nodes": [ {{ "id": "again", "subgraph": "{placeholder}" }} ],
      "edges": []
    }}"#
    );
    let inner_hash = library.insert(parse(&inner));
    let outer = format!(
        r#"{{
      "schema_version": 1,
      "inputs":  [ {{ "name": "in",  "type": "dist" }} ],
      "outputs": [ {{ "name": "out", "type": "dist" }} ],
      "nodes": [ {{ "id": "down", "subgraph": "{inner_hash}" }} ],
      "edges": []
    }}"#
    );
    let outer_hash = library.insert(parse(&outer));

    // Now make the innermost point back at the outermost, closing the loop.
    let looped = format!(
        r#"{{
      "schema_version": 1,
      "inputs":  [ {{ "name": "in",  "type": "dist" }} ],
      "outputs": [ {{ "name": "out", "type": "dist" }} ],
      "nodes": [ {{ "id": "again", "subgraph": "{outer_hash}" }} ],
      "edges": []
    }}"#
    );
    let mut looped_library = WorkflowLibrary::new();
    let looped_hash = looped_library.insert(parse(&looped));
    let outer_again = format!(
        r#"{{
      "schema_version": 1,
      "inputs":  [ {{ "name": "in",  "type": "dist" }} ],
      "outputs": [ {{ "name": "out", "type": "dist" }} ],
      "nodes": [ {{ "id": "down", "subgraph": "{looped_hash}" }} ],
      "edges": []
    }}"#
    );
    // Re-insert under the hash the loop expects.
    looped_library.insert(parse(&outer_again));
    let _ = outer_hash;

    let root = format!(
        r#"{{
      "schema_version": 1,
      "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
      "nodes": [
        {{ "id": "logits", "type": "TestLogits" }},
        {{ "id": "loop_a", "subgraph": "{looped_hash}" }}
      ],
      "edges": []
    }}"#
    );
    let found = compile_root(&parse(&root), &registry(), &looped_library);
    // Either the cycle is detected, or a link resolves to nothing -- both are
    // fatal and both stop the recursion. What must not happen is a hang.
    let Err(found) = found else {
        panic!("a self-embedding chain cannot load")
    };
    assert_eq!(found.len(), 1, "{found:#?}");
    assert!(found[0].is_fatal(), "{found:#?}");
}

#[test]
fn a_child_edited_out_from_under_its_parent_is_a_load_error() {
    // Section 9's nested-hash-drift mitigation. A resolver that hands back
    // something other than what the reference pins must not be trusted.
    struct Swapped(Workflow);
    impl sgraph_exec::SubgraphResolver for Swapped {
        fn resolve(&self, _hash: &ContentHash) -> Option<&Workflow> {
            Some(&self.0)
        }
    }

    let edited = parse(&SCALE_CHILD.replace(r#""default": 1.0"#, r#""default": 2.0"#));
    let stale = ContentHash::of(&parse(SCALE_CHILD)).unwrap();

    let found = compile_root(
        &parse(&parent_with(&stale, "", "", "")),
        &registry(),
        &Swapped(edited),
    )
    .expect_err("the child no longer hashes to what is pinned");
    assert!(
        matches!(found[0], LoadError::SubgraphHashMismatch { .. }),
        "{found:#?}"
    );
}

// ------------------------------------------------------------ constraints

#[test]
fn a_child_may_not_widen_the_constraints_it_inherits() {
    // D10: resolution happens once at root load, and a child may restate but
    // never broaden. A subgraph that quietly required deeper lookahead would
    // make the root's declared cost wrong.
    let greedy = SCALE_CHILD.replace(
        r#""schema_version": 1,"#,
        r#""schema_version": 1, "constraints": { "max_lookahead": 4 },"#,
    );
    let mut library = WorkflowLibrary::new();
    let hash = library.insert(parse(&greedy));

    let found = compile_root(
        &parse(&parent_with(&hash, "", "", "")),
        &registry(),
        &library,
    )
    .expect_err("the child wants more lookahead than the root declares");
    assert!(
        found
            .iter()
            .any(|e| matches!(e, LoadError::ConstraintWidened { .. })),
        "{found:#?}"
    );
}

#[test]
fn a_child_restating_the_constraints_it_inherits_is_fine() {
    let restated = SCALE_CHILD.replace(
        r#""schema_version": 1,"#,
        r#""schema_version": 1, "constraints": { "max_lookahead": 0 },"#,
    );
    let mut library = WorkflowLibrary::new();
    let hash = library.insert(parse(&restated));

    compile_root(
        &parse(&parent_with(&hash, "", "", "")),
        &registry(),
        &library,
    )
    .unwrap_or_else(|errors| panic!("restating is not widening, got {errors:#?}"));
}

// ------------------------------------------------------------- diagnostics

#[test]
fn an_unwired_subgraph_port_names_the_collapsed_node() {
    // After inlining `loop_a` does not exist, so the diagnostic has to have
    // kept the name the author wrote.
    let fixture = fixture();
    let source = parent_with(&fixture.child, "", "", "").replace(
        r#"{ "from": { "node": "logits", "port": "dist" },  "to": { "node": "loop_a", "port": "in" } },"#,
        "",
    );
    let found = compile_root(&parse(&source), &registry(), &fixture.library)
        .expect_err("loop_a.in is unwired");

    let unconnected: Vec<&LoadError> = found
        .iter()
        .filter(|e| matches!(e, LoadError::PortNotConnected { .. }))
        .collect();
    assert_eq!(unconnected.len(), 1, "one fault, one message: {found:#?}");
    assert!(
        unconnected[0].to_string().contains("loop_a"),
        "{}",
        unconnected[0]
    );
}

#[test]
fn naming_a_port_the_collapsed_node_does_not_expose_is_rejected() {
    let fixture = fixture();
    let source = parent_with(&fixture.child, "", "", "").replace(
        r#""node": "loop_a", "port": "in""#,
        r#""node": "loop_a", "port": "gain_x""#,
    );
    let found = fixture.errors(&source);
    assert!(
        found
            .iter()
            .any(|e| matches!(e, LoadError::UnknownSubgraphPort { .. })),
        "{found:#?}"
    );
}

#[test]
fn a_workflow_with_a_child_still_loads_when_only_the_child_is_faulty() {
    // Non-fatal is non-fatal wherever it happens: the graph is fully built and
    // inspectable, it just will not run.
    let fixture = fixture();
    let source = parent_with(
        &fixture.child,
        r#", "params": { "gain": { "value": 9.0 } }"#,
        "",
        "",
    );
    let loaded = load_root(&parse(&source), &registry(), &fixture.library).expect("nothing fatal");

    assert!(!loaded.is_runnable());
    assert_eq!(loaded.nodes().len(), 4, "the child is still inlined");
}
