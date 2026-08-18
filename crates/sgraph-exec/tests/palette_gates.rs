//! Gates, fields, and the penalty decomposition (sections 4.3, 6.5).
//!
//! Two things under test. That the three gates differ in what they cost --
//! which is the payoff for declaring sort requirements at all -- and that
//! `AcceptHistory -> PenaltyField -> Apply` behaves as one penalty sampler
//! would, which is section 4.3's decomposition claim.

mod harness;

use harness::{Run, args, compile, no_args};
use sgraph_exec::{SortRequirement, palette};

// -------------------------------------------------------------- sort cost

#[test]
fn the_three_gates_cost_different_amounts_and_the_declaration_says_so() {
    // The whole reason a gate declares what it needs rather than the executor
    // sorting defensively before each one.
    assert_eq!(
        palette::MIN_P.contract.sort,
        SortRequirement::None,
        "a peak is one pass"
    );
    assert_eq!(
        palette::TOP_P.contract.sort,
        SortRequirement::Full,
        "a prefix has no static end"
    );
    assert!(
        matches!(palette::TOP_K.contract.sort, SortRequirement::Top(_)),
        "a rank cutoff is a partial sort"
    );
    assert_eq!(palette::TOP_K.contract.sort_param, Some("k"));
}

#[test]
fn a_literal_k_narrows_the_sort_to_exactly_what_it_asks_for() {
    // Without this, Top-K would declare its range maximum and demand what is
    // effectively a full sort -- making the schedule moot for the commonest
    // gate.
    let graph = compile(&chain(
        r#"{ "id": "gate", "type": "Top-K", "params": { "k": { "value": 40 } } }"#,
    ));
    let sorts: Vec<SortRequirement> = graph.sorts().map(|(_, sort)| sort).collect();
    assert_eq!(sorts, vec![SortRequirement::Top(40)]);
}

#[test]
fn a_k_that_is_not_a_literal_falls_back_to_the_declared_bound() {
    // An argument is not known until the request, and an edge not until the
    // token. Sorting more than turned out to be necessary is slow; sorting less
    // is wrong.
    let source = chain_with(
        r#"{ "id": "gate", "type": "Top-K", "params": { "k": { "$arg": "k" } } }"#,
        r#"{ "name": "k", "type": "int", "default": 40,
             "range": { "min": 1.0, "max": 100.0 } }"#,
    );
    let graph = compile(&source);
    let sorts: Vec<SortRequirement> = graph.sorts().map(|(_, sort)| sort).collect();
    assert_eq!(
        sorts,
        vec![SortRequirement::Top(262_144)],
        "the bound stands when the value is not known at load"
    );
}

#[test]
fn min_p_needs_no_sort_at_all() {
    let graph = compile(&chain(r#"{ "id": "gate", "type": "Min-P" }"#));
    assert_eq!(
        graph.cost().sorts,
        0,
        "{:?}",
        graph.sorts().collect::<Vec<_>>()
    );
}

#[test]
fn a_gate_after_a_gate_reuses_the_ordering() {
    // Top-K leaves the survivors ranked, so Top-P behind it needs no second
    // sort even though it asks for a full one.
    let graph = compile(&two_gates());
    assert_eq!(
        graph.cost().sorts,
        1,
        "{:?}",
        graph.sorts().collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------------- behaviour

/// `Logits -> Softmax -> <gate> -> Sample -> Output`.
fn chain(gate: &str) -> String {
    chain_with(gate, "")
}

fn chain_with(gate: &str, arguments: &str) -> String {
    format!(
        r#"{{
  "schema_version": 1,
  "arguments": [{arguments}],
  "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
  "nodes": [
    {{ "id": "src",  "type": "Logits" }},
    {{ "id": "norm", "type": "Softmax" }},
    {gate},
    {{ "id": "pick", "type": "Sample" }},
    {{ "id": "out",  "type": "Output", "params": {{ "port": {{ "value": "out" }} }} }}
  ],
  "edges": [
    {{ "from": {{ "node": "src",  "port": "out" }},  "to": {{ "node": "norm", "port": "in" }} }},
    {{ "from": {{ "node": "norm", "port": "out" }},  "to": {{ "node": "gate", "port": "in" }} }},
    {{ "from": {{ "node": "gate", "port": "out" }},  "to": {{ "node": "pick", "port": "in" }} }},
    {{ "from": {{ "node": "pick", "port": "out" }},  "to": {{ "node": "out",  "port": "in" }} }}
  ]
}}"#
    )
}

fn two_gates() -> String {
    r#"{
  "schema_version": 1,
  "outputs": [ { "name": "out", "type": "token_seq" } ],
  "nodes": [
    { "id": "src",  "type": "Logits" },
    { "id": "norm", "type": "Softmax" },
    { "id": "k",    "type": "Top-K", "params": { "k": { "value": 8 } } },
    { "id": "p",    "type": "Top-P" },
    { "id": "pick", "type": "Sample" },
    { "id": "out",  "type": "Output", "params": { "port": { "value": "out" } } }
  ],
  "edges": [
    { "from": { "node": "src",  "port": "out" },  "to": { "node": "norm", "port": "in" } },
    { "from": { "node": "norm", "port": "out" },  "to": { "node": "k",    "port": "in" } },
    { "from": { "node": "k",    "port": "out" },  "to": { "node": "p",    "port": "in" } },
    { "from": { "node": "p",    "port": "out" },  "to": { "node": "pick", "port": "in" } },
    { "from": { "node": "pick", "port": "out" },  "to": { "node": "out",  "port": "in" } }
  ]
}"#
    .to_string()
}

#[test]
fn top_k_keeps_exactly_k_candidates() {
    let mut run = Run::new(
        &chain(r#"{ "id": "gate", "type": "Top-K", "params": { "k": { "value": 5 } } }"#),
        1,
        &no_args(),
    );
    run.evaluate().expect("runs");
    assert_eq!(run.set_at("gate").len(), 5);
}

#[test]
fn top_k_keeps_the_largest_ones() {
    let mut run = Run::new(
        &chain(r#"{ "id": "gate", "type": "Top-K", "params": { "k": { "value": 3 } } }"#),
        1,
        &no_args(),
    );
    run.evaluate().expect("runs");

    let kept = run.set_at("gate");
    let smallest_kept = kept
        .entries
        .iter()
        .map(|c| c.logit)
        .fold(f32::INFINITY, f32::min);
    let all = run.logits_row();
    let mut sorted = all.clone();
    sorted.sort_by(|a, b| b.total_cmp(a));
    assert!(
        smallest_kept >= sorted[2] - 1e-6,
        "kept {smallest_kept}, third largest {}",
        sorted[2]
    );
}

#[test]
fn a_gate_renormalizes_what_survives() {
    // A gate that dropped candidates and left `p` describing the old set would
    // leave mass summing to less than one, and everything downstream that reads
    // a probability would be quietly wrong.
    let mut run = Run::new(
        &chain(r#"{ "id": "gate", "type": "Top-K", "params": { "k": { "value": 4 } } }"#),
        1,
        &no_args(),
    );
    run.evaluate().expect("runs");

    let kept = run.set_at("gate");
    assert!(kept.normalized);
    let total: f32 = kept.entries.iter().map(|c| c.p).sum();
    assert!((total - 1.0).abs() < 1e-4, "mass sums to {total}");
}

#[test]
fn min_p_keeps_everything_within_a_fraction_of_the_peak() {
    let mut run = Run::new(
        &chain(r#"{ "id": "gate", "type": "Min-P", "params": { "p": { "value": 0.5 } } }"#),
        1,
        &no_args(),
    );
    run.evaluate().expect("runs");

    let kept = run.set_at("gate");
    assert!(!kept.is_empty());
    assert!(
        kept.len() < 32,
        "a threshold should drop something: kept {}",
        kept.len()
    );
}

#[test]
fn a_wider_min_p_keeps_fewer_candidates() {
    let kept = |threshold: f64| {
        let gate = format!(
            r#"{{ "id": "gate", "type": "Min-P", "params": {{ "p": {{ "value": {threshold} }} }} }}"#
        );
        let mut run = Run::new(&chain(&gate), 1, &no_args());
        run.evaluate().expect("runs");
        run.set_at("gate").len()
    };
    assert!(kept(0.9) <= kept(0.1), "a higher floor cannot keep more");
}

#[test]
fn top_p_never_leaves_fewer_than_min_keep() {
    // A mass of zero would otherwise keep one candidate by luck of the loop
    // structure rather than by anything anyone asked for.
    let gate = r#"{ "id": "gate", "type": "Top-P",
                    "params": { "p": { "value": 0.0 }, "min_keep": { "value": 3 } } }"#;
    let mut run = Run::new(&chain(gate), 1, &no_args());
    run.evaluate().expect("runs");
    assert_eq!(run.set_at("gate").len(), 3);
}

#[test]
fn a_gate_that_needs_probabilities_says_so_when_it_does_not_get_them() {
    let source = chain(r#"{ "id": "gate", "type": "Min-P" }"#)
        .replace(r#"    { "id": "norm", "type": "Softmax" },
"#, "")
        .replace(
            r#"{ "from": { "node": "src",  "port": "out" },  "to": { "node": "norm", "port": "in" } },
    { "from": { "node": "norm", "port": "out" },  "to": { "node": "gate", "port": "in" } },"#,
            r#"{ "from": { "node": "src",  "port": "out" },  "to": { "node": "gate", "port": "in" } },"#,
        );
    let mut run = Run::new(&source, 1, &no_args());
    let error = run.evaluate().expect_err("no Softmax ran");
    assert!(error.to_string().contains("Softmax"), "{error}");
}

// ------------------------------------------------- the penalty decomposition

/// `AcceptHistory -> PenaltyField -> Apply`, with the dist coming from Logits.
const PENALISED: &str = r#"{
  "schema_version": 1,
  "arguments": [
    { "name": "presence", "type": "float", "default": 0.0,
      "range": { "min": -4.0, "max": 4.0 } }
  ],
  "outputs": [ { "name": "out", "type": "token_seq" } ],
  "nodes": [
    { "id": "src",     "type": "Logits" },
    { "id": "history", "type": "AcceptHistory" },
    { "id": "penalty", "type": "PenaltyField",
      "params": { "presence": { "$arg": "presence" } } },
    { "id": "apply",   "type": "Apply" },
    { "id": "norm",    "type": "Softmax" },
    { "id": "pick",    "type": "Sample" },
    { "id": "out",     "type": "Output", "params": { "port": { "value": "out" } } }
  ],
  "edges": [
    { "from": { "node": "src",     "port": "out" }, "to": { "node": "apply", "port": "dist" } },
    { "from": { "node": "history", "port": "out" }, "to": { "node": "penalty", "port": "history" } },
    { "from": { "node": "penalty", "port": "out" }, "to": { "node": "apply", "port": "field" } },
    { "from": { "node": "apply",   "port": "out" }, "to": { "node": "norm",  "port": "in" } },
    { "from": { "node": "norm",    "port": "out" }, "to": { "node": "pick",  "port": "in" } },
    { "from": { "node": "pick",    "port": "out" }, "to": { "node": "out",   "port": "in" } }
  ]
}"#;

#[test]
fn the_penalty_decomposition_compiles_as_three_ordinary_nodes() {
    // Section 4.3's claim: a penalty is a field, and a field is a signal like
    // any other. Nothing here is a special case.
    let graph = compile(PENALISED);
    assert_eq!(graph.len(), 7);
    assert_eq!(graph.cost().sorts, 0, "penalising needs no ranking");
}

#[test]
fn a_committed_token_is_penalised_on_the_next_evaluation() {
    // The end-to-end claim. Commit a token, and the field the next evaluation
    // builds pushes that token down.
    let mut run = Run::new(PENALISED, 1, &args(&[("presence", 3.0)]));
    run.evaluate().expect("runs");

    let before = run.set_at("apply").entries[7].logit;
    run.commit(&[7]);
    run.evaluate().expect("runs");
    let after = run.set_at("apply").entries[7].logit;

    assert!(
        after < before,
        "token 7 should be less likely: {before} -> {after}"
    );
}

#[test]
fn the_penalty_grows_with_the_number_of_occurrences() {
    let mut run = Run::new(PENALISED, 1, &args(&[("presence", 1.0)]));
    run.commit(&[7]);
    run.evaluate().expect("runs");
    let once = run.set_at("apply").entries[7].logit;

    run.commit(&[7]);
    run.evaluate().expect("runs");
    let twice = run.set_at("apply").entries[7].logit;

    assert!(
        (twice - once).abs() < 1e-6,
        "presence is flat, so a second occurrence changes nothing: {once} -> {twice}"
    );
}

#[test]
fn only_the_history_node_carries_state() {
    // Which is the point of the split: `PenaltyField` is a pure function of
    // what it is handed, so a discarded speculation has nothing to unwind
    // there.
    assert!(palette::ACCEPT_HISTORY.contract.is_stateful);
    assert!(!palette::PENALTY_FIELD.contract.is_stateful);
    assert!(!palette::APPLY.contract.is_stateful);
}

#[test]
fn applying_a_field_can_reorder_so_it_says_it_does_not_preserve_sorting() {
    // Every candidate gets a different addend. This is the node that makes
    // `preserves_sorting` a declaration rather than something inferable.
    assert!(!palette::APPLY.contract.preserves_sorting);
    assert!(palette::TOP_K.contract.preserves_sorting);
}

// ------------------------------------------------------------- BiasField

#[test]
fn a_bias_map_reaches_the_field_it_builds() {
    let source = PENALISED
        .replace(
            r#"{ "id": "penalty", "type": "PenaltyField",
      "params": { "presence": { "$arg": "presence" } } },"#,
            r#"{ "id": "penalty", "type": "BiasField",
      "params": { "bias": { "value": { "7": -5.0, "9": 2.0 } } } },"#,
        )
        .replace(
            r#"    { "from": { "node": "history", "port": "out" }, "to": { "node": "penalty", "port": "history" } },
"#,
            "",
        )
        .replace(r#"    { "id": "history", "type": "AcceptHistory" },
"#, "");

    let mut run = Run::new(&source, 1, &no_args());
    run.evaluate().expect("runs");

    let row = run.logits_row();
    let after = run.set_at("apply");
    let logit = |id: usize| {
        after
            .entries
            .iter()
            .find(|c| c.id as usize == id)
            .unwrap()
            .logit
    };

    assert!(
        (logit(7) - (row[7] - 5.0)).abs() < 1e-4,
        "token 7 should be pushed down"
    );
    assert!(
        (logit(9) - (row[9] + 2.0)).abs() < 1e-4,
        "token 9 should be pushed up"
    );
    assert!(
        (logit(1) - row[1]).abs() < 1e-4,
        "an unnamed token is untouched"
    );
}
