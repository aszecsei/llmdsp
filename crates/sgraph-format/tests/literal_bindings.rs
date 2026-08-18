//! Literal parameter bindings (sections 4.3, 4.5).
//!
//! A binding admits text; a workflow *argument* does not. The asymmetry is the
//! point: an argument is a knob with a range and there is no string-typed knob,
//! while a node parameter may be a closed set of names -- section 4.3's
//! `on_empty: {error | ignore | keep_top_1}`. Which strings are acceptable is
//! not decided here; the runtime narrows text against the node's declaration.

use std::collections::BTreeMap;

use sgraph_format::{ArgType, ArgValue, Binding, ContentHash, LiteralValue, Workflow, resolve};

fn parse(source: &str) -> Workflow {
    serde_json::from_str(source).expect("workflow should parse")
}

fn binding_of(workflow: &Workflow, node: &str, param: &str) -> Binding {
    workflow
        .find_node(node)
        .expect("declared")
        .params
        .get(param)
        .expect("bound")
        .clone()
}

fn workflow_with(params: &str) -> String {
    format!(
        r#"{{
  "schema_version": 1,
  "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
  "nodes": [ {{ "id": "gate", "type": "Constrain", "params": {params} }} ]
}}"#
    )
}

#[test]
fn a_binding_may_be_written_as_text() {
    let workflow = parse(&workflow_with(
        r#"{ "on_empty": { "value": "keep_top_1" } }"#,
    ));
    assert_eq!(
        binding_of(&workflow, "gate", "on_empty"),
        Binding::Literal {
            value: LiteralValue::Text("keep_top_1".to_string())
        }
    );
}

#[test]
fn numbers_and_booleans_still_read_as_themselves() {
    // The untagged arms must not steal each other's shapes: an integer stays an
    // integer rather than becoming a float, and neither becomes text.
    let workflow = parse(&workflow_with(
        r#"{ "k": { "value": 40 }, "alpha": { "value": 0.5 }, "keep": { "value": true } }"#,
    ));
    assert_eq!(
        binding_of(&workflow, "gate", "k"),
        Binding::Literal {
            value: LiteralValue::Int(40)
        }
    );
    assert_eq!(
        binding_of(&workflow, "gate", "alpha"),
        Binding::Literal {
            value: LiteralValue::Float(0.5)
        }
    );
    assert_eq!(
        binding_of(&workflow, "gate", "keep"),
        Binding::Literal {
            value: LiteralValue::Bool(true)
        }
    );
}

#[test]
fn an_argument_reference_is_still_distinguishable_from_a_literal() {
    let workflow = parse(&workflow_with(r#"{ "alpha": { "$arg": "plausibility" } }"#));
    assert_eq!(
        binding_of(&workflow, "gate", "alpha"),
        Binding::Argument {
            arg: "plausibility".to_string()
        }
    );
}

#[test]
fn a_literal_reads_as_a_number_only_when_it_is_one() {
    assert_eq!(LiteralValue::Int(3).as_f64(), Some(3.0));
    assert_eq!(LiteralValue::Bool(true).as_f64(), Some(1.0));
    assert_eq!(LiteralValue::Bool(false).as_f64(), Some(0.0));
    assert_eq!(LiteralValue::Text("error".to_string()).as_f64(), None);

    assert_eq!(
        LiteralValue::Text("error".to_string()).as_text(),
        Some("error")
    );
    assert_eq!(LiteralValue::Int(3).as_text(), None);
}

#[test]
fn arguments_stay_numeric_even_though_bindings_do_not() {
    // ArgType has no string, so admitting text into ArgValue would create a
    // declarable argument type nothing could validate. The wider literal type
    // belongs to bindings alone.
    let workflow = parse(
        r#"{
      "schema_version": 1,
      "arguments": [
        { "name": "temperature", "type": "float", "default": 0.8,
          "range": { "min": 0.0, "max": 4.0 } }
      ],
      "outputs": [ { "name": "out", "type": "token_seq" } ]
    }"#,
    );
    let declared = &workflow.arguments[0];
    assert_eq!(declared.ty, ArgType::Float);

    let supplied = BTreeMap::from([("temperature".to_string(), ArgValue::Float(1.2))]);
    let resolved = resolve(&workflow.arguments, &supplied).expect("in range");
    assert_eq!(resolved["temperature"], 1.2);
}

#[test]
fn a_text_binding_round_trips_and_changes_the_content_hash() {
    // The mode a node runs in decides its output, so two workflows differing
    // only in it are different artifacts -- D15's argument again.
    let ignore = parse(&workflow_with(r#"{ "on_empty": { "value": "ignore" } }"#));
    let error = parse(&workflow_with(r#"{ "on_empty": { "value": "error" } }"#));
    assert_ne!(
        ContentHash::of(&ignore).unwrap(),
        ContentHash::of(&error).unwrap()
    );

    let written = serde_json::to_string(&ignore).expect("serializes");
    assert_eq!(
        ContentHash::of(&parse(&written)).unwrap(),
        ContentHash::of(&ignore).unwrap()
    );
}

#[test]
fn describing_a_literal_quotes_text_and_leaves_numbers_bare() {
    // Used in diagnostics, where "got 1" and "got \"1\"" are the difference
    // between a number bound to a choice and a variant that does not exist.
    assert_eq!(LiteralValue::Int(1).describe(), "1");
    assert_eq!(LiteralValue::Text("1".to_string()).describe(), "\"1\"");
    assert_eq!(LiteralValue::Bool(false).describe(), "false");
}
