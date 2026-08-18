//! Node model tests (section 4.3).
//!
//! The claims under test are structural, not numeric. A node declares a
//! contract, a cost class, ports, and parameters; the executor holds it to all
//! four. Section 9 rates the two failure modes here High -- silent state
//! corruption and behaviour that changes under refactoring -- and both start
//! with a node getting away with something its declaration did not permit.

mod common;

use common::{COUNTER, MISTYPED, REQUIRE_NON_EMPTY, SCALE, SILENT, backend, registry};
use sgraph_exec::{
    BindingError, BuildError, Candidate, Contract, CostClass, EvalError, InstancePath, NodeConfig,
    NodeRegistry, ParamError, ParamSpec, ParamType, ParamValue, RequestState, Signal, SignalPool,
};
use sgraph_format::{Arity, Range, SignalKind};

const N_VOCAB: usize = 64;

fn path(id: &str) -> InstancePath {
    InstancePath::root(id).expect("a plain id is a valid path")
}

// -------------------------------------------------------------- declaration

#[test]
fn a_declaration_carries_its_contract_and_cost_class_without_an_instance() {
    // The Canvas draws a palette and estimates cost before anything is built,
    // so both live on the declaration rather than behind a trait method.
    assert!(COUNTER.contract.is_stateful);
    assert_eq!(COUNTER.cost_class, CostClass::Free);
    assert!(!SCALE.contract.is_stateful);
}

#[test]
fn cost_classes_order_by_weight_so_a_subgraph_can_report_its_worst() {
    assert!(CostClass::Free < CostClass::Copy);
    assert!(CostClass::Copy < CostClass::Sort);
    assert!(CostClass::Sort < CostClass::Decode);
}

#[test]
fn only_choice_parameters_are_structural() {
    let on_empty = REQUIRE_NON_EMPTY.param("on_empty").expect("declared");
    assert!(!on_empty.ty.is_dynamic());
    assert_eq!(REQUIRE_NON_EMPTY.dynamic_params().count(), 0);

    let factor = SCALE.param("factor").expect("declared");
    assert!(factor.ty.is_dynamic());
    assert_eq!(SCALE.dynamic_params().count(), 1);
}

#[test]
#[should_panic(expected = "outside its own range")]
fn a_default_outside_its_own_range_is_caught_at_registration() {
    // Unreachable by construction: every value is checked against the range, so
    // a node declared this way could never run with its parameter unbound.
    static BAD: sgraph_exec::NodeDeclaration = sgraph_exec::NodeDeclaration {
        type_name: "TestBadDefault",
        summary: "",
        role: sgraph_exec::NodeRole::Ordinary,
        contract: Contract::PURE,
        cost_class: CostClass::Free,
        params: &[ParamSpec {
            name: "k",
            ty: ParamType::Float {
                default: 9.0,
                range: Range { min: 0.0, max: 1.0 },
            },
            description: "",
        }],
        factory: |_| unreachable!("registration fails first"),
    };
    NodeRegistry::new().register(&BAD);
}

#[test]
#[should_panic(expected = "registered twice")]
fn registering_a_type_name_twice_panics_rather_than_shadowing() {
    NodeRegistry::new().register(&COUNTER).register(&COUNTER);
}

#[test]
fn an_unknown_node_type_names_the_palette_it_is_missing_from() {
    let registry = registry();
    let error = registry.get("Temperature").expect_err("not a fixture");
    let BuildError::UnknownNodeType { known, .. } = &error else {
        panic!("expected an unknown-type error, got {error}");
    };
    assert!(
        known.contains("TestCounter"),
        "the error should list what is available: {known}"
    );
    assert!(error.to_string().contains("Temperature"));
}

#[test]
fn a_token_seq_port_may_declare_an_arity_and_other_ports_may_not() {
    // Section 4.2: arity exists so the Canvas can refuse to wire a multi-token
    // proposal into a node that means "the token".
    let one = sgraph_exec::PortSpec::exactly_one("token", "");
    assert_eq!(one.arity, Arity::ExactlyOne);
    assert_eq!(one.kind, SignalKind::TokenSeq);
    assert_eq!(
        sgraph_exec::PortSpec::new("dist", SignalKind::Dist, "").arity,
        Arity::Any
    );
}

// ----------------------------------------------------- structural parameters

#[test]
fn a_choice_parameter_falls_back_to_its_declared_default() {
    let path = path("gate");
    let config = NodeConfig::new(&REQUIRE_NON_EMPTY, &path);
    assert_eq!(config.choice("on_empty"), "error");
}

#[test]
fn binding_an_undeclared_variant_fails_at_construction_and_lists_the_real_ones() {
    let path = path("gate");
    let mut config = NodeConfig::new(&REQUIRE_NON_EMPTY, &path);
    let error = config
        .set_choice("on_empty", "keep_top_1")
        .expect_err("not a declared variant");
    assert_eq!(
        error,
        BindingError::UnknownVariant {
            variant: "keep_top_1".to_string(),
            variants: "error, ignore".to_string(),
        }
    );
}

#[test]
fn a_choice_resolves_to_the_typed_enum_its_declaration_was_generated_from() {
    // The narrowing that makes a node's match exhaustive: the factory reads a
    // real type, so a declaration that grows a variant the node never handled
    // is a compile error rather than a panic on the first workflow using it.
    let path = path("gate");
    let mut config = NodeConfig::new(&REQUIRE_NON_EMPTY, &path);
    assert_eq!(
        config.choice_as::<common::OnEmpty>("on_empty"),
        common::OnEmpty::Error
    );

    config
        .set_choice("on_empty", "ignore")
        .expect("declared variant");
    assert_eq!(
        config.choice_as::<common::OnEmpty>("on_empty"),
        common::OnEmpty::Ignore
    );
}

#[test]
fn a_generated_variant_list_and_enum_cannot_disagree() {
    use sgraph_exec::ChoiceParam;
    for variant in common::OnEmpty::VARIANTS {
        let parsed = common::OnEmpty::from_variant(variant).expect("declared variants parse");
        assert_eq!(parsed.as_variant(), *variant);
    }
    assert_eq!(common::OnEmpty::from_variant("nope"), None);
}

#[test]
fn a_dynamic_parameter_cannot_be_fixed_at_construction() {
    // Freezing one would silently override section 4.5's precedence, where a
    // connected edge outranks everything else on every evaluation.
    let path = path("scale");
    let mut config = NodeConfig::new(&SCALE, &path);
    let error = config
        .set_choice("factor", "1.0")
        .expect_err("factor is dynamic");
    assert!(
        matches!(error, BindingError::NotANumber { .. }),
        "got {error}"
    );
}

#[test]
fn a_structural_parameter_changes_the_node_that_is_built() {
    let registry = registry();
    let path = path("gate");
    let mut pool = SignalPool::new(N_VOCAB);
    let empty = Signal::Dist(pool.alloc_dist());

    for (variant, expect_error) in [("error", true), ("ignore", false)] {
        let mut config = NodeConfig::new(&REQUIRE_NON_EMPTY, &path);
        config
            .set_choice("on_empty", variant)
            .expect("declared variant");
        let node = registry.instantiate(&config).expect("builds");

        let mut state = RequestState::new(7);
        let key = common::key_by_id(path.as_str());
        let index = state
            .insert(path.clone(), &key, node.as_ref())
            .expect("fresh path");
        let mut outputs = Vec::new();
        let result = state.apply(
            index,
            node.as_ref(),
            &mut pool,
            &mut backend(),
            &[empty],
            &[],
            &mut outputs,
        );

        assert_eq!(result.is_err(), expect_error, "on_empty = {variant}");
    }
}

// -------------------------------------------------------- dynamic parameters

#[test]
fn a_dynamic_parameter_is_rechecked_against_its_range_on_every_evaluation() {
    // A literal or argument is validated once at the request boundary. An edge
    // can deliver anything at any time, which is what this guards.
    let factor = SCALE.param("factor").expect("declared");
    assert_eq!(factor.check(2.0), Ok(()));
    assert_eq!(
        factor.check(9.0),
        Err(ParamError::OutOfRange {
            value: 9.0,
            min: 0.0,
            max: 8.0
        })
    );
    // Matched rather than compared: NaN is never equal to itself, which is
    // exactly why a range check alone would let it through.
    assert!(matches!(
        factor.check(f64::NAN),
        Err(ParamError::NotFinite { .. })
    ));
    assert!(matches!(
        factor.check(f64::INFINITY),
        Err(ParamError::NotFinite { .. })
    ));
}

#[test]
fn an_int_parameter_rejects_a_fractional_value_from_a_scalar_edge() {
    let spec = ParamSpec {
        name: "k",
        ty: ParamType::Int {
            default: 40,
            range: Range {
                min: 1.0,
                max: 100.0,
            },
        },
        description: "",
    };
    assert_eq!(spec.check(40.0), Ok(()));
    assert_eq!(
        spec.check(40.5),
        Err(ParamError::NotAnInteger { value: 40.5 })
    );
    assert_eq!(
        spec.check(0.0),
        Err(ParamError::OutOfRange {
            value: 0.0,
            min: 1.0,
            max: 100.0
        })
    );
}

#[test]
fn a_bool_parameter_admits_only_zero_and_one() {
    let spec = ParamSpec {
        name: "flag",
        ty: ParamType::Bool { default: false },
        description: "",
    };
    assert_eq!(spec.check(1.0), Ok(()));
    assert_eq!(spec.check(0.0), Ok(()));
    assert_eq!(spec.check(0.5), Err(ParamError::NotABool { value: 0.5 }));
}

#[test]
fn a_choice_parameter_cannot_be_driven_by_a_signal() {
    let on_empty = REQUIRE_NON_EMPTY.param("on_empty").expect("declared");
    assert_eq!(on_empty.check(0.0), Err(ParamError::NotDynamic));
    assert_eq!(on_empty.ty.default_value(), None);
}

#[test]
fn a_node_reads_the_value_resolved_for_this_evaluation_not_its_default() {
    let registry = registry();
    let path = path("scale");
    let node = common::build(&registry, "TestScale", &path);

    let mut pool = SignalPool::new(N_VOCAB);
    let handle = pool.alloc_dist();
    pool.dist_mut(handle).entries.push(Candidate {
        id: 3,
        logit: 2.0,
        p: 0.0,
    });

    let mut state = RequestState::new(1);
    let key = common::key_by_id(path.as_str());
    let index = state
        .insert(path.clone(), &key, node.as_ref())
        .expect("fresh path");
    let mut outputs = Vec::new();
    state
        .apply(
            index,
            node.as_ref(),
            &mut pool,
            &mut backend(),
            &[Signal::Dist(handle)],
            &[ParamValue {
                name: "factor",
                value: 3.0,
            }],
            &mut outputs,
        )
        .expect("in range");

    assert_eq!(pool.dist(handle).entries[0].logit, 6.0);
}

#[test]
#[should_panic(expected = "not resolved for this evaluation")]
fn reading_an_unresolved_parameter_is_an_executor_bug_and_says_so() {
    let registry = registry();
    let path = path("scale");
    let node = common::build(&registry, "TestScale", &path);

    let mut pool = SignalPool::new(N_VOCAB);
    let handle = Signal::Dist(pool.alloc_dist());
    let mut state = RequestState::new(1);
    let key = common::key_by_id(path.as_str());
    let index = state
        .insert(path.clone(), &key, node.as_ref())
        .expect("fresh path");
    let mut outputs = Vec::new();
    let _ = state.apply(
        index,
        node.as_ref(),
        &mut pool,
        &mut backend(),
        &[handle],
        &[],
        &mut outputs,
    );
}

// ------------------------------------------------------------ port contract

#[test]
#[should_panic(expected = "every edge carries a value on every evaluation")]
fn a_node_that_leaves_an_output_port_unwritten_is_caught_d11() {
    let registry = {
        let mut r = NodeRegistry::new();
        r.register(&SILENT);
        r
    };
    let path = path("silent");
    let node = common::build(&registry, "TestSilent", &path);

    let mut pool = SignalPool::new(N_VOCAB);
    let mut state = RequestState::new(1);
    let key = common::key_by_id(path.as_str());
    let index = state
        .insert(path.clone(), &key, node.as_ref())
        .expect("fresh path");
    let mut outputs = Vec::new();
    let _ = state.apply(
        index,
        node.as_ref(),
        &mut pool,
        &mut backend(),
        &[],
        &[],
        &mut outputs,
    );
}

#[test]
#[should_panic(expected = "TestMistyped")]
fn emitting_the_wrong_signal_type_names_the_node_at_fault_not_its_consumer() {
    // Without this the mismatch surfaces at the downstream expect_dist, which
    // names the innocent consumer.
    let registry = {
        let mut r = NodeRegistry::new();
        r.register(&MISTYPED);
        r
    };
    let path = path("mistyped");
    let node = common::build(&registry, "TestMistyped", &path);

    let mut pool = SignalPool::new(N_VOCAB);
    let mut state = RequestState::new(1);
    let key = common::key_by_id(path.as_str());
    let index = state
        .insert(path.clone(), &key, node.as_ref())
        .expect("fresh path");
    let mut outputs = Vec::new();
    let _ = state.apply(
        index,
        node.as_ref(),
        &mut pool,
        &mut backend(),
        &[],
        &[],
        &mut outputs,
    );
}

#[test]
#[should_panic(expected = "declares 1 input ports but was given 0")]
fn supplying_the_wrong_number_of_inputs_is_caught_before_the_node_runs() {
    let registry = registry();
    let path = path("scale");
    let node = common::build(&registry, "TestScale", &path);

    let mut pool = SignalPool::new(N_VOCAB);
    let mut state = RequestState::new(1);
    let key = common::key_by_id(path.as_str());
    let index = state
        .insert(path.clone(), &key, node.as_ref())
        .expect("fresh path");
    let mut outputs = Vec::new();
    let _ = state.apply(
        index,
        node.as_ref(),
        &mut pool,
        &mut backend(),
        &[],
        &[],
        &mut outputs,
    );
}

// ------------------------------------------------------------------ errors

#[test]
fn an_evaluation_error_names_the_instance_that_produced_it() {
    // A graph may hold several instances of one node type, so the type name
    // alone does not locate the failure.
    let registry = registry();
    let path = InstancePath::root("loop_a").unwrap().child("gate").unwrap();
    let node = common::build(&registry, "TestRequireNonEmpty", &path);

    let mut pool = SignalPool::new(N_VOCAB);
    let empty = Signal::Dist(pool.alloc_dist());
    let mut state = RequestState::new(1);
    let key = common::key_by_id(path.as_str());
    let index = state
        .insert(path.clone(), &key, node.as_ref())
        .expect("fresh path");
    let mut outputs = Vec::new();
    let error = state
        .apply(
            index,
            node.as_ref(),
            &mut pool,
            &mut backend(),
            &[empty],
            &[],
            &mut outputs,
        )
        .expect_err("on_empty defaults to error");

    assert_eq!(
        error,
        EvalError::EmptyDistribution {
            path,
            node_type: "TestRequireNonEmpty",
            cause: "the upstream stage",
        }
    );
    assert!(error.to_string().contains("loop_a/gate"), "{error}");
}
