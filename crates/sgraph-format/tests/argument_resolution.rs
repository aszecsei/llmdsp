//! Argument resolution tests (section 4.5).
//!
//! Section 4.5 is emphatic that validation is strict and happens at the request
//! boundary, not mid-generation. These pin that: every bad input fails before
//! any token is produced, and the failure names what went wrong.

use std::collections::BTreeMap;

use sgraph_format::{ArgError, ArgType, ArgValue, ArgumentDecl, DerivedExpr, Range, resolve};

fn decl(name: &str, ty: ArgType) -> ArgumentDecl {
    ArgumentDecl {
        name: name.to_string(),
        ty,
        default: None,
        range: None,
        description: None,
        derived: None,
    }
}

fn with_default(name: &str, default: f64) -> ArgumentDecl {
    ArgumentDecl {
        default: Some(ArgValue::Float(default)),
        ..decl(name, ArgType::Float)
    }
}

fn derived(name: &str, source: &str) -> ArgumentDecl {
    ArgumentDecl {
        derived: Some(DerivedExpr::parse(source).expect("test expression should parse")),
        ..decl(name, ArgType::Float)
    }
}

fn ranged(mut d: ArgumentDecl, min: f64, max: f64) -> ArgumentDecl {
    d.range = Some(Range { min, max });
    d
}

fn supplied(pairs: &[(&str, f64)]) -> BTreeMap<String, ArgValue> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), ArgValue::Float(*v)))
        .collect()
}

// ------------------------------------------------------------- direct args

#[test]
fn supplied_value_overrides_the_declared_default() {
    let decls = [with_default("temperature", 0.8)];
    let got = resolve(&decls, &supplied(&[("temperature", 0.2)])).unwrap();
    assert_eq!(got["temperature"], 0.2);
}

#[test]
fn default_applies_when_the_argument_is_omitted() {
    let decls = [with_default("temperature", 0.8)];
    let got = resolve(&decls, &BTreeMap::new()).unwrap();
    assert_eq!(got["temperature"], 0.8);
}

#[test]
fn missing_argument_with_no_default_is_an_error() {
    let decls = [decl("guidance", ArgType::Float)];
    assert_eq!(
        resolve(&decls, &BTreeMap::new()).unwrap_err(),
        ArgError::Missing {
            name: "guidance".into()
        }
    );
}

#[test]
fn unknown_argument_is_rejected_and_lists_what_is_declared() {
    let decls = [
        with_default("temperature", 0.8),
        with_default("guidance", 1.0),
    ];
    let err = resolve(&decls, &supplied(&[("tempreature", 0.5)])).unwrap_err();

    // The typo case is the common one, so the message must be actionable.
    let ArgError::Unknown { name, declared } = &err else {
        panic!("expected Unknown, got {err:?}");
    };
    assert_eq!(name, "tempreature");
    assert_eq!(declared, "guidance, temperature");
}

#[test]
fn out_of_range_is_rejected_at_the_boundary() {
    let decls = [ranged(with_default("temperature", 0.8), 0.0, 4.0)];

    assert!(
        resolve(&decls, &supplied(&[("temperature", 4.0)])).is_ok(),
        "range is inclusive"
    );
    assert_eq!(
        resolve(&decls, &supplied(&[("temperature", 4.1)])).unwrap_err(),
        ArgError::OutOfRange {
            name: "temperature".into(),
            value: 4.1,
            min: 0.0,
            max: 4.0
        }
    );
}

#[test]
fn declared_types_are_enforced() {
    let ints = [ArgumentDecl {
        default: Some(ArgValue::Int(4)),
        ..decl("top_k", ArgType::Int)
    }];
    assert!(resolve(&ints, &supplied(&[("top_k", 40.0)])).is_ok());
    assert!(matches!(
        resolve(&ints, &supplied(&[("top_k", 40.5)])).unwrap_err(),
        ArgError::NotAnInteger { .. }
    ));

    let bools = [ArgumentDecl {
        default: Some(ArgValue::Bool(true)),
        ..decl("greedy", ArgType::Bool)
    }];
    assert!(resolve(&bools, &supplied(&[("greedy", 0.0)])).is_ok());
    assert!(matches!(
        resolve(&bools, &supplied(&[("greedy", 2.0)])).unwrap_err(),
        ArgError::NotABool { .. }
    ));
}

// ------------------------------------------------------------ derived args

/// The exact case from the power-vs-temperature discussion: raising a
/// distribution to a power is temperature 1/power, and expressing the knob as
/// "power" needs only division -- no exponentiation in the grammar.
#[test]
fn power_knob_maps_to_temperature_by_plain_division() {
    let decls = [
        with_default("power", 1.5),
        derived("temperature", "1 / power"),
    ];

    let got = resolve(&decls, &BTreeMap::new()).unwrap();
    assert!((got["temperature"] - 1.0 / 1.5).abs() < 1e-12);

    let got = resolve(&decls, &supplied(&[("power", 2.0)])).unwrap();
    assert_eq!(got["temperature"], 0.5);
}

#[test]
fn derived_arguments_resolve_in_dependency_order_regardless_of_declaration_order() {
    // `c` is declared before the `b` it depends on, which in turn depends on `a`.
    let decls = [
        derived("c", "b * 2"),
        derived("b", "a + 1"),
        with_default("a", 3.0),
    ];

    let got = resolve(&decls, &BTreeMap::new()).unwrap();
    assert_eq!(got["a"], 3.0);
    assert_eq!(got["b"], 4.0);
    assert_eq!(got["c"], 8.0);
}

#[test]
fn clamping_composes_through_a_derived_argument() {
    let decls = [
        with_default("raw", 9.0),
        derived("clamped", "min(max(raw, 0), 1)"),
    ];
    assert_eq!(resolve(&decls, &BTreeMap::new()).unwrap()["clamped"], 1.0);
    assert_eq!(
        resolve(&decls, &supplied(&[("raw", -5.0)])).unwrap()["clamped"],
        0.0
    );
}

#[test]
fn a_derived_argument_cannot_be_supplied() {
    let decls = [
        with_default("power", 1.5),
        derived("temperature", "1 / power"),
    ];
    assert_eq!(
        resolve(&decls, &supplied(&[("temperature", 0.7)])).unwrap_err(),
        ArgError::SuppliedDerived {
            name: "temperature".into()
        }
    );
}

#[test]
fn a_derived_argument_cannot_also_declare_a_default() {
    // A default would be silently ignored, which is exactly the class of
    // shadowing the Canvas badge exists to prevent.
    let decls = [ArgumentDecl {
        default: Some(ArgValue::Float(0.5)),
        ..derived("temperature", "1 / 2")
    }];
    assert_eq!(
        resolve(&decls, &BTreeMap::new()).unwrap_err(),
        ArgError::DerivedWithDefault {
            name: "temperature".into()
        }
    );
}

#[test]
fn derived_cycles_are_detected_and_the_loop_is_named() {
    let decls = [
        derived("a", "b + 1"),
        derived("b", "c + 1"),
        derived("c", "a + 1"),
    ];
    let err = resolve(&decls, &BTreeMap::new()).unwrap_err();

    let ArgError::Cycle { cycle } = &err else {
        panic!("expected Cycle, got {err:?}")
    };
    assert_eq!(
        cycle.first(),
        cycle.last(),
        "cycle should close on itself: {cycle:?}"
    );
    assert!(
        cycle.len() >= 4,
        "cycle should name all participants: {cycle:?}"
    );
}

#[test]
fn a_self_referential_derived_argument_is_a_cycle() {
    let decls = [derived("a", "a + 1")];
    assert!(matches!(
        resolve(&decls, &BTreeMap::new()).unwrap_err(),
        ArgError::Cycle { .. }
    ));
}

#[test]
fn derived_reference_to_an_undeclared_argument_is_an_error() {
    let decls = [derived("temperature", "1 / nonexistent")];
    assert_eq!(
        resolve(&decls, &BTreeMap::new()).unwrap_err(),
        ArgError::DerivedReferencesUnknown {
            name: "temperature".into(),
            missing: "nonexistent".into()
        }
    );
}

#[test]
fn derived_evaluation_failure_surfaces_as_a_request_error_not_a_value() {
    // Totality again: division by zero cannot become an infinity that then
    // silently drives a node parameter.
    let decls = [
        with_default("denominator", 0.0),
        derived("ratio", "1 / denominator"),
    ];
    let err = resolve(&decls, &BTreeMap::new()).unwrap_err();
    assert!(matches!(err, ArgError::DerivedEval { .. }), "got {err:?}");
}

#[test]
fn a_derived_argument_is_range_checked_like_any_other() {
    let decls = [
        with_default("power", 0.1),
        ranged(derived("temperature", "1 / power"), 0.0, 4.0),
    ];
    // 1/0.1 == 10, outside [0, 4].
    assert!(matches!(
        resolve(&decls, &BTreeMap::new()).unwrap_err(),
        ArgError::OutOfRange { .. }
    ));
}

#[test]
fn resolution_returns_every_declared_argument() {
    // The resolved map is echoed in the API response (section 6.2), so it must
    // be complete -- a logged completion has to be re-derivable from it.
    let decls = [
        with_default("a", 1.0),
        with_default("b", 2.0),
        derived("c", "a + b"),
    ];
    let got = resolve(&decls, &BTreeMap::new()).unwrap();
    assert_eq!(got.len(), 3);
    assert_eq!(got["c"], 3.0);
}

#[test]
fn a_workflow_with_no_arguments_resolves_to_an_empty_map() {
    assert!(resolve(&[], &BTreeMap::new()).unwrap().is_empty());
}
