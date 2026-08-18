//! Tests for the derived-argument expression grammar (section 4.5, D2).
//!
//! The grammar's value is as much in what it rejects as in what it computes, so
//! the rejection cases carry equal weight here. Item 6 of the M0 suite.

use std::collections::HashMap;

use sgraph_format::{Expr, ExprError};

fn args(pairs: &[(&str, f64)]) -> HashMap<String, f64> {
    pairs.iter().map(|(k, v)| ((*k).to_string(), *v)).collect()
}

fn eval(source: &str, pairs: &[(&str, f64)]) -> Result<f64, ExprError> {
    Expr::parse(source)?.eval(&args(pairs))
}

// ------------------------------------------------------------- arithmetic

#[test]
fn evaluates_arithmetic_with_conventional_precedence() {
    assert_eq!(eval("2 + 3 * 4", &[]).unwrap(), 14.0);
    assert_eq!(eval("(2 + 3) * 4", &[]).unwrap(), 20.0);
    assert_eq!(eval("10 % 3", &[]).unwrap(), 1.0);
    assert_eq!(eval("1e-3 * 1000", &[]).unwrap(), 1.0);
}

#[test]
fn subtraction_is_left_associative() {
    // (10 - 2) - 1 == 7, whereas a right-associative parser would compute
    // 10 - (2 - 1) == 9. Same trap for division: (100/10)/2 == 5 against
    // 100/(10/2) == 20. This is the classic recursive-descent bug.
    assert_eq!(eval("10 - 2 - 1", &[]).unwrap(), 7.0);
    assert_eq!(eval("100 / 10 / 2", &[]).unwrap(), 5.0);
}

#[test]
fn unary_minus_nests_and_binds_tighter_than_binary_ops() {
    assert_eq!(eval("-5 + 2", &[]).unwrap(), -3.0);
    assert_eq!(eval("--5", &[]).unwrap(), 5.0);
    assert_eq!(eval("-temperature", &[("temperature", 0.8)]).unwrap(), -0.8);
}

#[test]
fn resolves_argument_references() {
    assert_eq!(
        eval(
            "temperature * 2 + guidance",
            &[("temperature", 0.5), ("guidance", 1.5)]
        )
        .unwrap(),
        2.5
    );
}

// ------------------------------------------------------------- min and max

#[test]
fn clamping_is_expressible_which_is_why_min_max_exist() {
    // Section 4.5: clamping is the dominant real use and is why min/max earn
    // their place while conditionals do not.
    let clamp = "min(max(x, 0.0), 1.0)";
    assert_eq!(eval(clamp, &[("x", -3.0)]).unwrap(), 0.0);
    assert_eq!(eval(clamp, &[("x", 0.42)]).unwrap(), 0.42);
    assert_eq!(eval(clamp, &[("x", 9.0)]).unwrap(), 1.0);
}

#[test]
fn min_max_are_two_ary_only() {
    let err = Expr::parse("min(1, 2, 3)").unwrap_err();
    assert!(
        matches!(err, ExprError::Expected { .. }),
        "three-ary min should be a parse error, got {err:?}"
    );
}

// ----------------------------------------------------- totality of eval

#[test]
fn division_by_zero_is_an_error_not_an_infinity() {
    assert_eq!(eval("1 / 0", &[]).unwrap_err(), ExprError::DivisionByZero);
    assert_eq!(eval("1 % 0", &[]).unwrap_err(), ExprError::DivisionByZero);
    assert_eq!(
        eval("x / y", &[("x", 1.0), ("y", 0.0)]).unwrap_err(),
        ExprError::DivisionByZero
    );
}

#[test]
fn overflow_to_infinity_is_an_error_not_a_value() {
    // Evaluation is total: a non-finite result never propagates as a value.
    let err = eval("big * big", &[("big", 1e308)]).unwrap_err();
    assert!(matches!(err, ExprError::NotFinite { .. }), "got {err:?}");
}

#[test]
fn unknown_argument_reference_is_an_error() {
    let err = eval("nope + 1", &[("temperature", 0.8)]).unwrap_err();
    assert_eq!(
        err,
        ExprError::UnknownArgument {
            name: "nope".to_string()
        }
    );
}

// ------------------------------------------------- deliberate exclusions

/// D2 closed the grammar on purpose. Each of these must fail, and must fail
/// with a message that says the construct is absent by design rather than
/// implying the syntax was merely wrong.
#[test]
fn conditionals_and_comparisons_are_rejected_by_name() {
    for source in ["a > b", "a < b", "a >= b", "a == b", "a != b"] {
        let err = Expr::parse(source).unwrap_err();
        assert!(
            matches!(err, ExprError::UnsupportedConstruct { construct } if construct.contains("comparison")),
            "{source:?} should name comparisons as unsupported, got {err:?}"
        );
    }

    for source in ["a ? b : c", "a && b", "a || b"] {
        let err = Expr::parse(source).unwrap_err();
        assert!(
            matches!(err, ExprError::UnsupportedConstruct { .. }),
            "{source:?} should be rejected as an unsupported construct, got {err:?}"
        );
    }
}

#[test]
fn user_defined_function_calls_are_rejected() {
    let err = Expr::parse("clamp(x, 0, 1)").unwrap_err();
    assert!(
        matches!(err, ExprError::UnsupportedConstruct { construct } if construct.contains("function")),
        "got {err:?}"
    );
}

#[test]
fn the_unsupported_message_points_at_the_graph_not_the_syntax() {
    // The error text is load-bearing: it is what stops an author concluding the
    // feature exists and they merely typed it wrong.
    let msg = Expr::parse("a > b").unwrap_err().to_string();
    assert!(
        msg.contains("Schmitt Trigger"),
        "message should redirect to the graph: {msg}"
    );
}

// ---------------------------------------------------------- malformed input

#[test]
fn malformed_expressions_are_rejected() {
    assert!(Expr::parse("1 +").is_err());
    assert!(Expr::parse("(1 + 2").is_err());
    assert!(Expr::parse("1 2").is_err());
    assert!(Expr::parse("").is_err());
    assert!(Expr::parse("@").is_err());
}

#[test]
fn trailing_input_is_rejected_rather_than_silently_ignored() {
    let err = Expr::parse("1 + 2)").unwrap_err();
    assert!(
        matches!(err, ExprError::TrailingInput { .. }),
        "got {err:?}"
    );
}

// ------------------------------------------------------------ introspection

#[test]
fn referenced_args_are_reported_deduplicated_for_cycle_detection() {
    let expr = Expr::parse("min(max(a, b), a * 2 + c)").unwrap();
    assert_eq!(expr.referenced_args(), vec!["a", "b", "c"]);
}

#[test]
fn referenced_args_is_empty_for_a_constant_expression() {
    assert!(
        Expr::parse("1 + 2 * 3")
            .unwrap()
            .referenced_args()
            .is_empty()
    );
}
