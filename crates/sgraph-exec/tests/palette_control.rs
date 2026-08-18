//! Probes and closed-loop control (section 4.3).
//!
//! The claim these exist to support is section 4.3's largest: that Mirostat is
//! not a sampler but a probe, a controller, and a gate wired together.
//!
//! The loop closes. The edge from the probe back to the controller looks like a
//! cycle and is not one: a graph is evaluated once per token and the token loop
//! belongs to the executor, so that edge carries this token's measurement to
//! the next token's gate. The controller declares itself a delay, which is what
//! lets scheduling see that.

mod harness;

use harness::{N_VOCAB, Run, args, compile, no_args};
use sgraph_exec::palette;

// ------------------------------------------------------------------ probes

/// `Logits -> Softmax -> <probe> -> ...`, with the probe's reading kept alive
/// by driving the temperature of a stage nothing else uses.
fn probed(probe: &str) -> String {
    format!(
        r#"{{
  "schema_version": 1,
  "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
  "nodes": [
    {{ "id": "src",   "type": "Logits" }},
    {{ "id": "norm",  "type": "Softmax" }},
    {probe},
    {{ "id": "pick",  "type": "Sample" }},
    {{ "id": "out",   "type": "Output", "params": {{ "port": {{ "value": "out" }} }} }}
  ],
  "edges": [
    {{ "from": {{ "node": "src",   "port": "out" }}, "to": {{ "node": "norm",  "port": "in" }} }},
    {{ "from": {{ "node": "norm",  "port": "out" }}, "to": {{ "node": "probe", "port": "in" }} }},
    {{ "from": {{ "node": "norm",  "port": "out" }}, "to": {{ "node": "pick",  "port": "in" }} }},
    {{ "from": {{ "node": "pick",  "port": "out" }}, "to": {{ "node": "out",   "port": "in" }} }}
  ]
}}"#
    )
}

#[test]
fn a_probe_shares_the_set_it_measures_without_a_copy() {
    // The whole reason readers were relaxed. Measuring the thing this product
    // exists to make visible should not be the most expensive operation in the
    // graph.
    let graph = compile(&probed(r#"{ "id": "probe", "type": "Entropy" }"#));
    assert_eq!(graph.cost().copies, 0);
    assert_eq!(graph.cost().sorts, 0);
}

#[test]
fn entropy_is_zero_for_a_certainty_and_maximal_for_a_coin_flip() {
    let mut run = Run::new(
        &probed(r#"{ "id": "probe", "type": "Entropy" }"#),
        1,
        &no_args(),
    );
    run.script(&[1, 2], peaked());
    run.evaluate().expect("runs");
    let certain = run.scalar_at("probe");

    let mut run = Run::new(
        &probed(r#"{ "id": "probe", "type": "Entropy" }"#),
        1,
        &no_args(),
    );
    run.script(&[1, 2], flat());
    run.evaluate().expect("runs");
    let uniform = run.scalar_at("probe");

    assert!(
        certain < 0.01,
        "a near-certainty carries almost no information: {certain}"
    );
    let expected = (N_VOCAB as f32).log2();
    assert!(
        (uniform - expected).abs() < 0.01,
        "a uniform distribution over {N_VOCAB} carries log2({N_VOCAB}) = {expected}: {uniform}"
    );
}

#[test]
fn max_p_reports_the_peak() {
    let mut run = Run::new(
        &probed(r#"{ "id": "probe", "type": "Max-P" }"#),
        1,
        &no_args(),
    );
    run.script(&[1, 2], flat());
    run.evaluate().expect("runs");
    let peak = run.scalar_at("probe");
    assert!(
        (peak - 1.0 / N_VOCAB as f32).abs() < 1e-4,
        "a uniform peak is 1/n: {peak}"
    );
}

#[test]
fn a_probe_says_so_when_it_is_handed_logits() {
    let source = probed(r#"{ "id": "probe", "type": "Entropy" }"#)
        .replace(r#"    { "id": "norm",  "type": "Softmax" },
"#, "")
        .replace(
            r#"{ "from": { "node": "src",   "port": "out" }, "to": { "node": "norm",  "port": "in" } },
    { "from": { "node": "norm",  "port": "out" }, "to": { "node": "probe", "port": "in" } },
    { "from": { "node": "norm",  "port": "out" }, "to": { "node": "pick",  "port": "in" } },"#,
            r#"{ "from": { "node": "src",   "port": "out" }, "to": { "node": "probe", "port": "in" } },
    { "from": { "node": "src",   "port": "out" }, "to": { "node": "pick",  "port": "in" } },"#,
        );
    let mut run = Run::new(&source, 1, &no_args());
    let error = run.evaluate().expect_err("no Softmax ran");
    assert!(error.to_string().contains("Softmax"), "{error}");
}

// -------------------------------------------------------------- surprisal

/// `Sample` and `Surprisal` share the set, and `Surprisal` reads the token that
/// was drawn from it.
const MEASURED_DRAW: &str = r#"{
  "schema_version": 1,
  "outputs": [ { "name": "out", "type": "token_seq" } ],
  "nodes": [
    { "id": "src",   "type": "Logits" },
    { "id": "norm",  "type": "Softmax" },
    { "id": "pick",  "type": "Sample" },
    { "id": "probe", "type": "Surprisal" },
    { "id": "out",   "type": "Output", "params": { "port": { "value": "out" } } }
  ],
  "edges": [
    { "from": { "node": "src",  "port": "out" }, "to": { "node": "norm",  "port": "in" } },
    { "from": { "node": "norm", "port": "out" }, "to": { "node": "pick",  "port": "in" } },
    { "from": { "node": "norm", "port": "out" }, "to": { "node": "probe", "port": "in" } },
    { "from": { "node": "pick", "port": "out" }, "to": { "node": "probe", "port": "token" } },
    { "from": { "node": "pick", "port": "out" }, "to": { "node": "out",   "port": "in" } }
  ]
}"#;

#[test]
fn surprisal_measures_the_token_that_was_actually_drawn() {
    // Not the peak. The quantity Mirostat controls is the surprisal of the
    // emitted token, which is why this probe takes the token as well as the set.
    let mut run = Run::new(MEASURED_DRAW, 4, &no_args());
    run.evaluate().expect("runs");

    let drawn = run.committed()[0];
    let probability = run
        .set_at("norm")
        .entries
        .iter()
        .find(|candidate| candidate.id == drawn)
        .expect("the drawn token is in the set")
        .p;

    let expected = -probability.log2();
    assert!(
        (run.scalar_at("probe") - expected).abs() < 1e-3,
        "expected {expected}, got {}",
        run.scalar_at("probe")
    );
}

#[test]
fn measuring_a_draw_costs_no_copy() {
    // Two consumers on one set, neither of which changes it.
    let graph = compile(MEASURED_DRAW);
    assert_eq!(graph.cost().copies, 0);
}

// -------------------------------------------------------------- controller

/// A controller reading the surprisal of the drawn token. Open loop: its
/// output goes nowhere, because closing it is not yet expressible -- see
/// `a_closed_control_loop_is_rejected_as_a_cycle` below.
const CONTROLLED: &str = r#"{
  "schema_version": 1,
  "arguments": [
    { "name": "tau", "type": "float", "default": 3.0, "range": { "min": 0.1, "max": 10.0 } },
    { "name": "eta", "type": "float", "default": 0.5, "range": { "min": 0.0, "max": 2.0 } }
  ],
  "outputs": [ { "name": "out", "type": "token_seq" } ],
  "nodes": [
    { "id": "src",   "type": "Logits" },
    { "id": "norm",  "type": "Softmax" },
    { "id": "pick",  "type": "Sample" },
    { "id": "probe", "type": "Surprisal" },
    { "id": "ctrl",  "type": "PI Controller",
      "params": { "target": { "$arg": "tau" }, "ki": { "$arg": "eta" },
                  "bias": { "value": 20.0 }, "integral_limit": { "value": 18.0 } } },
    { "id": "out",   "type": "Output", "params": { "port": { "value": "out" } } }
  ],
  "edges": [
    { "from": { "node": "src",   "port": "out" }, "to": { "node": "norm",  "port": "in" } },
    { "from": { "node": "norm",  "port": "out" }, "to": { "node": "pick",  "port": "in" } },
    { "from": { "node": "norm",  "port": "out" }, "to": { "node": "probe", "port": "in" } },
    { "from": { "node": "pick",  "port": "out" }, "to": { "node": "probe", "port": "token" } },
    { "from": { "node": "probe", "port": "out" }, "to": { "node": "ctrl",  "port": "in" } },
    { "from": { "node": "pick",  "port": "out" }, "to": { "node": "out",   "port": "in" } }
  ]
}"#;

#[test]
fn a_controller_reads_a_probe_without_costing_a_copy() {
    let graph = compile(CONTROLLED);
    assert_eq!(graph.len(), 6);
    assert_eq!(
        graph.cost().copies,
        0,
        "the probe shares the set with the sampler"
    );
}

#[test]
fn the_integral_moves_on_commit_and_not_on_evaluation() {
    // Section 4.6's stall guard rests on evaluation being deterministic given
    // node state. A controller that integrated during `apply` would break that,
    // and a repeated evaluation after an empty commit would drift instead of
    // repeating.
    let mut run = Run::new(CONTROLLED, 7, &args(&[("tau", 3.0), ("eta", 0.5)]));

    run.evaluate().expect("runs");
    let first = run.scalar_at("ctrl");
    run.evaluate().expect("runs");
    assert_eq!(
        run.scalar_at("ctrl"),
        first,
        "re-evaluating must not move the loop"
    );

    run.commit(&[run.committed()[0]]);
    run.evaluate().expect("runs");
    assert_ne!(run.scalar_at("ctrl"), first, "committing must move it");
}

#[test]
fn a_zero_length_commit_leaves_the_loop_where_it_was() {
    // The case the stall guard exists for: nothing was emitted, so there is
    // nothing to integrate, and the next evaluation is identical.
    let mut run = Run::new(CONTROLLED, 7, &args(&[("tau", 3.0), ("eta", 0.5)]));
    run.evaluate().expect("runs");
    let before = run.scalar_at("ctrl");

    run.commit(&[]);
    run.evaluate().expect("runs");
    assert_eq!(run.scalar_at("ctrl"), before);
}

#[test]
fn the_controller_acts_on_the_previous_tokens_measurement() {
    // The delay, stated directly. `ctrl` runs before `probe` in evaluation
    // order, so what it folds in on commit is the measurement from the
    // evaluation before -- which is exactly Mirostat's one token of lag.
    let mut run = Run::new(CONTROLLED, 11, &args(&[("tau", 1.0), ("eta", 1.0)]));

    run.evaluate().expect("runs");
    let first = run.scalar_at("probe");

    // Nothing has been committed, so the controller is still at rest.
    assert_eq!(run.scalar_at("ctrl"), 20.0, "bias only, before any commit");

    run.evaluate().expect("runs");
    let token = run.committed()[0];
    run.commit(&[token]);
    run.evaluate().expect("runs");

    // error = tau - first, folded in once.
    let expected = 20.0 + (1.0 - first);
    assert!(
        (run.scalar_at("ctrl") - expected).abs() < 1e-3,
        "expected {expected}, got {}",
        run.scalar_at("ctrl")
    );
}

#[test]
fn the_controller_moves_against_the_error() {
    // Above the target it pulls down, below it pushes up. The direction is the
    // whole contract; the gains decide how fast.
    let mut run = Run::new(CONTROLLED, 11, &args(&[("tau", 1.0), ("eta", 1.0)]));

    run.evaluate().expect("runs");
    let measured = run.scalar_at("probe");

    run.evaluate().expect("runs");
    let before = run.scalar_at("ctrl");
    let token = run.committed()[0];
    run.commit(&[token]);
    run.evaluate().expect("runs");
    let after = run.scalar_at("ctrl");

    if measured > 1.0 {
        assert!(
            after < before,
            "above target should pull down: {before} -> {after}"
        );
    } else {
        assert!(
            after > before,
            "below target should push up: {before} -> {after}"
        );
    }
}

#[test]
fn the_integral_is_bounded_so_it_cannot_wind_up() {
    // Without anti-windup a controller whose output is clamped downstream keeps
    // accumulating against the wall, and takes just as long to unwind once the
    // error reverses.
    let mut run = Run::new(CONTROLLED, 3, &args(&[("tau", 10.0), ("eta", 2.0)]));
    for _ in 0..40 {
        run.evaluate().expect("runs");
        let token = run.committed()[0];
        run.commit(&[token]);
    }
    run.evaluate().expect("runs");

    // The clamp is on the accumulator, so the output is bounded by
    // `bias + ki * limit` -- 20 + 2 * 18 here. What matters is that it is
    // bounded at all: without anti-windup this grows for as long as the error
    // persists, and takes just as long to come back.
    let output = run.scalar_at("ctrl");
    let bound = 20.0 + 2.0 * 18.0;
    assert!(output <= bound + 1e-3, "output ran away to {output}");

    // ...and it has genuinely saturated rather than merely being slow.
    for _ in 0..40 {
        let token = run.committed()[0];
        run.commit(&[token]);
        run.evaluate().expect("runs");
    }
    assert!(
        (run.scalar_at("ctrl") - output).abs() < 1e-3,
        "twice as long should not move a saturated loop"
    );
}

/// Mirostat's shape, closed: the controller drives the gate, the gate feeds the
/// sampler, the probe measures the draw, and the measurement returns to the
/// controller for the next token.
const MIROSTAT: &str = r#"{
  "schema_version": 1,
  "arguments": [
    { "name": "tau", "type": "float", "default": 3.0, "range": { "min": 0.1, "max": 10.0 } },
    { "name": "eta", "type": "float", "default": 0.5, "range": { "min": 0.0, "max": 2.0 } }
  ],
  "outputs": [ { "name": "out", "type": "token_seq" } ],
  "nodes": [
    { "id": "src",    "type": "Logits" },
    { "id": "norm",   "type": "Softmax" },
    { "id": "gate",   "type": "Top-K" },
    { "id": "renorm", "type": "Softmax" },
    { "id": "pick",   "type": "Sample" },
    { "id": "probe",  "type": "Surprisal" },
    { "id": "ctrl",   "type": "PI Controller",
      "params": { "target": { "$arg": "tau" }, "ki": { "$arg": "eta" },
                  "bias": { "value": 20.0 }, "integral_limit": { "value": 18.0 } } },
    { "id": "out",    "type": "Output", "params": { "port": { "value": "out" } } }
  ],
  "edges": [
    { "from": { "node": "src",    "port": "out" }, "to": { "node": "norm",   "port": "in" } },
    { "from": { "node": "norm",   "port": "out" }, "to": { "node": "gate",   "port": "in" } },
    { "from": { "node": "gate",   "port": "out" }, "to": { "node": "renorm", "port": "in" } },
    { "from": { "node": "renorm", "port": "out" }, "to": { "node": "pick",   "port": "in" } },
    { "from": { "node": "renorm", "port": "out" }, "to": { "node": "probe",  "port": "in" } },
    { "from": { "node": "pick",   "port": "out" }, "to": { "node": "probe",  "port": "token" } },
    { "from": { "node": "probe",  "port": "out" }, "to": { "node": "ctrl",   "port": "in" } },
    { "from": { "node": "ctrl",   "port": "out" }, "to": { "node": "gate",   "port": "k" } },
    { "from": { "node": "pick",   "port": "out" }, "to": { "node": "out",    "port": "in" } }
  ]
}"#;

#[test]
fn mirostat_closes_the_loop_and_runs() {
    // Section 4.3's largest claim, wired up: a probe, a controller, and a gate.
    // The edge from the probe back to the controller looks like a cycle and is
    // not one -- the token loop is the executor's, so it carries this token's
    // measurement to the next token's gate.
    let mut run = Run::new(MIROSTAT, 5, &args(&[("tau", 3.0), ("eta", 0.5)]));

    for _ in 0..6 {
        run.evaluate().expect("runs");
        let token = run.committed()[0];
        run.commit(&[token]);
    }

    let graph = compile(MIROSTAT);
    assert_eq!(graph.len(), 8);
    assert_eq!(
        graph.cost().copies,
        0,
        "the probe shares the set with the sampler"
    );
}

#[test]
fn the_controller_runs_before_the_probe_that_feeds_it() {
    // What the delay buys, visible in the schedule: the feedback edge imposes
    // no order, so the controller can run first and drive the gate that
    // eventually produces its own next input.
    let graph = compile(MIROSTAT);
    let at = |id: &str| {
        graph
            .nodes()
            .iter()
            .position(|node| node.path().as_str() == id)
            .expect("declared")
    };
    assert!(
        at("ctrl") < at("gate"),
        "the controller drives the gate this token"
    );
    assert!(
        at("gate") < at("probe"),
        "the probe measures what the gate produced"
    );
    assert!(
        at("ctrl") < at("probe"),
        "and reads that measurement next token"
    );
}

#[test]
fn a_gate_driven_by_a_controller_takes_the_conservative_sort() {
    // `k` comes from an edge, so its value is not known until the token and the
    // declared bound stands.
    let graph = compile(MIROSTAT);
    let sorts: Vec<_> = graph
        .sorts()
        .map(|(node, sort)| (node.path().as_str(), sort))
        .collect();
    assert_eq!(sorts.len(), 1, "{sorts:?}");
    assert_eq!(sorts[0].0, "gate");
}

#[test]
fn a_delay_may_only_carry_a_number() {
    // The executor supplies zero on the first evaluation, before anything has
    // produced a value to carry forward. That exists for a number and a flag,
    // and not for a candidate set.
    let closed = MIROSTAT.replace(
        r#"{ "from": { "node": "probe",  "port": "out" }, "to": { "node": "ctrl",   "port": "in" } },"#,
        r#"{ "from": { "node": "norm",   "port": "out" }, "to": { "node": "ctrl",   "port": "in" } },"#,
    );
    let errors = sgraph_exec::compile_root(
        &harness::parse(&closed),
        &palette::registry(),
        &sgraph_exec::NoSubgraphs,
    )
    .expect_err("a dist cannot cross a delay");
    assert!(
        errors.iter().any(|e| e.to_string().contains("Dist")),
        "{errors:#?}"
    );
}

#[test]
fn only_the_controller_carries_state_in_the_loop() {
    assert!(palette::PI_CONTROLLER.contract.is_stateful);
    assert!(!palette::SURPRISAL.contract.is_stateful);
    assert!(!palette::ENTROPY.contract.is_stateful);
    assert!(!palette::MAX_P.contract.is_stateful);
}

// ------------------------------------------------------------- the palette

#[test]
fn the_whole_palette_registers_and_every_node_is_reachable_by_name() {
    let registry = palette::registry();
    for declaration in palette::declarations() {
        assert!(
            registry.get(declaration.type_name).is_ok(),
            "{} is declared but not registered",
            declaration.type_name
        );
    }
    assert_eq!(registry.len(), palette::declarations().len());
}

// --------------------------------------------------------------- fixtures

/// Almost all the mass on one token.
fn peaked() -> Vec<f32> {
    let mut row = vec![0.0; N_VOCAB];
    row[3] = 40.0;
    row
}

/// Every token equally likely.
fn flat() -> Vec<f32> {
    vec![1.0; N_VOCAB]
}
