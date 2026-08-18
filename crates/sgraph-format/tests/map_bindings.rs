//! Map-valued parameter bindings (section 4.3).
//!
//! `BiasField` takes a token-to-float map, and JSON object keys are strings. So
//! the integer keys are parsed and checked here rather than carried as text and
//! reinterpreted somewhere later, where a bad one would surface as a missing
//! bias rather than a malformed file.

use sgraph_format::{Binding, ContentHash, LiteralValue, Workflow};

fn parse(source: &str) -> Result<Workflow, serde_json::Error> {
    serde_json::from_str(source)
}

fn workflow_with(params: &str) -> String {
    format!(
        r#"{{
  "schema_version": 1,
  "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
  "nodes": [ {{ "id": "bias", "type": "BiasField", "params": {params} }} ]
}}"#
    )
}

fn binding_of(workflow: &Workflow, param: &str) -> Binding {
    workflow
        .find_node("bias")
        .expect("declared")
        .params
        .get(param)
        .expect("bound")
        .clone()
}

#[test]
fn a_binding_may_be_written_as_a_token_keyed_map() {
    let workflow = parse(&workflow_with(
        r#"{ "bias": { "value": { "1234": -0.5, "99": 2.0 } } }"#,
    ))
    .expect("parses");

    let Binding::Literal {
        value: LiteralValue::Map(map),
    } = binding_of(&workflow, "bias")
    else {
        panic!("expected a map");
    };
    assert_eq!(map.get(&1234), Some(&-0.5));
    assert_eq!(map.get(&99), Some(&2.0));
    assert_eq!(map.len(), 2);
}

#[test]
fn a_key_that_is_not_an_integer_names_itself_in_the_error() {
    // The whole reason this is not a map of strings. Untagged deserialization
    // would have reported "did not match any variant", which for one bad key in
    // a hundred is uselessly vague.
    let error = parse(&workflow_with(
        r#"{ "bias": { "value": { "hello": 1.0 } } }"#,
    ))
    .expect_err("not a token id");
    let message = error.to_string();
    assert!(message.contains("hello"), "{message}");
    assert!(message.contains("token id"), "{message}");
}

#[test]
fn a_value_that_is_not_a_number_is_refused() {
    let error = parse(&workflow_with(
        r#"{ "bias": { "value": { "1": "loud" } } }"#,
    ))
    .expect_err("bias values are numbers");
    assert!(!error.to_string().is_empty());
}

#[test]
fn a_map_reads_as_a_map_and_as_nothing_else() {
    let map = LiteralValue::Map([(1i64, 2.0f64)].into_iter().collect());
    assert!(map.as_map().is_some());
    assert_eq!(map.as_f64(), None, "a map is not a number");
    assert_eq!(map.as_text(), None, "nor a variant name");

    assert_eq!(LiteralValue::Int(1).as_map(), None);
    assert_eq!(LiteralValue::Text("1".to_string()).as_map(), None);
}

#[test]
fn the_other_literal_shapes_still_read_as_themselves() {
    // Hand-written deserialization is where an integer quietly becoming a float
    // would slip in, so pin every arm.
    let workflow = parse(&workflow_with(
        r#"{ "k": { "value": 40 }, "a": { "value": 0.5 },
             "b": { "value": true }, "m": { "value": "error" } }"#,
    ))
    .expect("parses");

    assert_eq!(
        binding_of(&workflow, "k"),
        Binding::Literal {
            value: LiteralValue::Int(40)
        }
    );
    assert_eq!(
        binding_of(&workflow, "a"),
        Binding::Literal {
            value: LiteralValue::Float(0.5)
        }
    );
    assert_eq!(
        binding_of(&workflow, "b"),
        Binding::Literal {
            value: LiteralValue::Bool(true)
        }
    );
    assert_eq!(
        binding_of(&workflow, "m"),
        Binding::Literal {
            value: LiteralValue::Text("error".to_string())
        }
    );
}

#[test]
fn an_argument_reference_is_still_not_a_map() {
    let workflow = parse(&workflow_with(r#"{ "bias": { "$arg": "strength" } }"#)).expect("parses");
    assert_eq!(
        binding_of(&workflow, "bias"),
        Binding::Argument {
            arg: "strength".to_string()
        }
    );
}

#[test]
fn a_map_round_trips_through_serialization() {
    let source = workflow_with(r#"{ "bias": { "value": { "7": 1.5, "3": -2.0 } } }"#);
    let workflow = parse(&source).expect("parses");

    let written = serde_json::to_string(&workflow).expect("serializes");
    let reread = parse(&written).expect("reparses");
    assert_eq!(reread, workflow);
}

#[test]
fn the_map_a_workflow_carries_changes_its_content_hash() {
    // A bias decides which tokens can be drawn, so it decides the output, so
    // two workflows differing only in it are different artifacts -- D15 again.
    let one = parse(&workflow_with(r#"{ "bias": { "value": { "7": 1.5 } } }"#)).expect("parses");
    let other = parse(&workflow_with(r#"{ "bias": { "value": { "7": 2.5 } } }"#)).expect("parses");
    assert_ne!(
        ContentHash::of(&one).unwrap(),
        ContentHash::of(&other).unwrap()
    );

    // ...while the order a writer happened to emit the keys in does not.
    let forwards = parse(&workflow_with(
        r#"{ "bias": { "value": { "3": 1.0, "7": 2.0 } } }"#,
    ))
    .unwrap();
    let backwards = parse(&workflow_with(
        r#"{ "bias": { "value": { "7": 2.0, "3": 1.0 } } }"#,
    ))
    .unwrap();
    assert_eq!(
        ContentHash::of(&forwards).unwrap(),
        ContentHash::of(&backwards).unwrap()
    );
}

#[test]
fn the_same_token_twice_is_refused_rather_than_silently_resolved() {
    // JSON gives no way to say which was meant, and picking one would put a
    // coin flip inside the content hash.
    let error = parse(&workflow_with(
        r#"{ "bias": { "value": { "7": 1.0, "7": 2.0 } } }"#,
    ))
    .expect_err("ambiguous");
    assert!(error.to_string().contains("twice"), "{error}");
}
