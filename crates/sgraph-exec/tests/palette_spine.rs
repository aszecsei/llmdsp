//! The palette's dist path: source, amplitude, fan-out, sampling, sink
//! (section 4.3).
//!
//! These are the nodes a graph needs before it can do anything at all, so the
//! first thing under test is section 9's standard for the format itself -- that
//! the flat parameter case is a short graph rather than a ceremony.

use sgraph_exec::{
    Backend, CompiledGraph, EvalError, FakeBackend, LogitsFor, NoSubgraphs, RequestParams,
    RequestState, SampleMode, Signal, SignalPool, SortRequirement, compile_root, palette,
};
use sgraph_format::{ResolvedArgs, Workflow};

const N_VOCAB: usize = 32;

fn parse(source: &str) -> Workflow {
    serde_json::from_str(source).expect("workflow should parse")
}

fn compile(source: &str) -> CompiledGraph {
    compile_root(&parse(source), &palette::registry(), &NoSubgraphs)
        .unwrap_or_else(|errors| panic!("should compile, got {errors:#?}"))
}

/// Section 9: "the flat parameter case must be a three-node graph, not a
/// ceremony". Four here, because sampling is its own node.
const FLAT: &str = r#"{
  "schema_version": 1,
  "arguments": [
    { "name": "temperature", "type": "float", "default": 0.8,
      "range": { "min": 0.001, "max": 8.0 } }
  ],
  "outputs": [ { "name": "out", "type": "token_seq" } ],
  "nodes": [
    { "id": "src",  "type": "Logits" },
    { "id": "temp", "type": "Temperature", "params": { "value": { "$arg": "temperature" } } },
    { "id": "norm", "type": "Softmax" },
    { "id": "pick", "type": "Sample" },
    { "id": "out",  "type": "Output", "params": { "port": { "value": "out" } } }
  ],
  "edges": [
    { "from": { "node": "src",  "port": "out" },   "to": { "node": "temp", "port": "in" } },
    { "from": { "node": "temp", "port": "out" },   "to": { "node": "norm", "port": "in" } },
    { "from": { "node": "norm", "port": "out" },   "to": { "node": "pick", "port": "in" } },
    { "from": { "node": "pick", "port": "out" },   "to": { "node": "out",  "port": "in" } }
  ]
}"#;

/// Runs one evaluation of a compiled graph, the way the executor will.
struct Run {
    graph: CompiledGraph,
    state: RequestState,
    params: RequestParams,
    pool: SignalPool,
    backend: FakeBackend,
    outputs: Vec<Vec<Signal>>,
}

impl Run {
    fn new(source: &str, seed: u64, args: &ResolvedArgs) -> Self {
        let graph = compile(source);
        let mut backend = FakeBackend::new(N_VOCAB);
        let live = backend.live();
        backend
            .decode(live, &[1, 2], LogitsFor::Last)
            .expect("the executor decodes first");

        Self {
            state: graph.request_state(seed),
            params: graph.resolve_params(args).expect("arguments resolve"),
            pool: SignalPool::new(N_VOCAB),
            outputs: vec![Vec::new(); graph.len()],
            graph,
            backend,
        }
    }

    /// One pass over the graph in evaluation order, with the sort and parameter
    /// steps the executor owes each node.
    fn evaluate(&mut self) -> Result<(), EvalError> {
        for index in 0..self.graph.len() {
            let node = &self.graph.nodes()[index];

            let sort = node.sort_before();
            if !sort.is_none() {
                let handle =
                    self.outputs[node.inputs()[0].node][node.inputs()[0].port].expect_dist();
                let keep = match sort {
                    SortRequirement::Top(k) => Some(k),
                    _ => None,
                };
                self.pool.dist_mut(handle).sort_descending(keep);
            }

            self.params.refresh(&self.graph, index, &self.outputs)?;

            let inputs: Vec<Signal> = node
                .inputs()
                .iter()
                .map(|source| self.outputs[source.node][source.port])
                .collect();

            let mut emitted = Vec::new();
            let slot = self.state.index_of(node.path()).expect("registered");
            self.state.apply(
                slot,
                node.node(),
                &mut self.pool,
                &mut self.backend,
                &inputs,
                self.params.values(index),
                &mut emitted,
            )?;
            self.outputs[index] = emitted;
        }
        Ok(())
    }

    /// What the root `Output` was handed, which is what the executor commits.
    fn committed(&self) -> Vec<i32> {
        let sink = self.graph.len() - 1;
        let source = self.graph.nodes()[sink].inputs()[0];
        let handle = self.outputs[source.node][source.port].expect_token_seq();
        self.pool.token_seq(handle).to_vec()
    }
}

fn no_args() -> ResolvedArgs {
    ResolvedArgs::new()
}

fn args(pairs: &[(&str, f64)]) -> ResolvedArgs {
    pairs
        .iter()
        .map(|(name, value)| (name.to_string(), *value))
        .collect()
}

// ------------------------------------------------------------ the flat case

#[test]
fn the_flat_parameter_case_is_a_short_graph_and_runs() {
    // If this is ever a ceremony, the format is wrong rather than the graph.
    let mut run = Run::new(FLAT, 7, &args(&[("temperature", 0.8)]));
    assert_eq!(run.graph.len(), 5);

    run.evaluate().expect("a plain chain cannot fail");
    let committed = run.committed();
    assert_eq!(committed.len(), 1, "one token per evaluation");
    assert!(
        (0..N_VOCAB as i32).contains(&committed[0]),
        "a real token id"
    );
}

#[test]
fn the_flat_case_costs_one_forward_pass_and_no_sorts() {
    // Section 4.4's figure, before anything runs: nothing here reads by rank.
    let cost = compile(FLAT).cost();
    assert_eq!(cost.forward_passes(), 1);
    assert_eq!(cost.sorts, 0);
    assert_eq!(cost.copies, 0);
}

#[test]
fn the_same_seed_and_arguments_produce_the_same_token() {
    // The floor of section 8: a published configuration reproduces exactly.
    let token = |seed| {
        let mut run = Run::new(FLAT, seed, &args(&[("temperature", 0.8)]));
        run.evaluate().expect("runs");
        run.committed()
    };
    assert_eq!(token(7), token(7));
}

#[test]
fn temperature_reaches_the_graph_from_the_request() {
    // Section 4.5: arguments resolve once, at the request boundary. A different
    // temperature is a different distribution, so a different draw.
    let draw = |temperature| {
        let mut run = Run::new(FLAT, 7, &args(&[("temperature", temperature)]));
        run.evaluate().expect("runs");
        let norm = run
            .graph
            .nodes()
            .iter()
            .position(|n| n.path().as_str() == "norm")
            .unwrap();
        let handle = run.outputs[norm][0].expect_dist();
        run.pool.dist(handle).peak_probability()
    };
    // Sharpening concentrates mass; flattening spreads it.
    assert!(
        draw(0.2) > draw(4.0),
        "a lower temperature should peak higher"
    );
}

// -------------------------------------------------------------- amplitude

#[test]
fn softmax_produces_a_distribution_that_sums_to_one() {
    let mut run = Run::new(FLAT, 1, &args(&[("temperature", 1.0)]));
    run.evaluate().expect("runs");

    let norm = run
        .graph
        .nodes()
        .iter()
        .position(|n| n.path().as_str() == "norm")
        .unwrap();
    let handle = run.outputs[norm][0].expect_dist();
    let set = run.pool.dist(handle);

    assert!(set.normalized);
    let total: f32 = set.entries.iter().map(|c| c.p).sum();
    assert!((total - 1.0).abs() < 1e-4, "mass sums to {total}");
}

#[test]
fn softmax_survives_a_logit_large_enough_to_overflow_exp() {
    // Subtracting the peak first is the standard guard, and without it a logit
    // near 90 turns the whole distribution into NaN in f32.
    let mut set = sgraph_exec::CandidateSet::default();
    set.entries.push(sgraph_exec::Candidate {
        id: 0,
        logit: 200.0,
        p: 0.0,
    });
    set.entries.push(sgraph_exec::Candidate {
        id: 1,
        logit: 199.0,
        p: 0.0,
    });
    set.normalize();

    let total: f32 = set.entries.iter().map(|c| c.p).sum();
    assert!(total.is_finite(), "mass is {total}");
    assert!((total - 1.0).abs() < 1e-6);
    assert!(set.entries[0].p > set.entries[1].p);
}

#[test]
fn normalizing_an_empty_set_does_not_claim_it_is_a_distribution() {
    // There is no distribution over nothing, and saying otherwise would let a
    // gate downstream divide by a total of zero.
    let mut set = sgraph_exec::CandidateSet::default();
    set.normalize();
    assert!(!set.normalized);
}

#[test]
fn temperature_cannot_be_zero() {
    // Greedy decoding is a `Sample` mode (section 4.3), not a division by zero
    // here, so the range excludes it rather than the code special-casing it.
    let source = FLAT.replace(r#""min": 0.001"#, r#""min": 0.0"#);
    let workflow = parse(&source);
    let errors = compile_root(&workflow, &palette::registry(), &NoSubgraphs)
        .expect_err("0.0 does not fit inside the parameter's range");
    assert!(
        errors.iter().any(|e| e.to_string().contains("temp")),
        "{errors:#?}"
    );
}

// ---------------------------------------------------------------- sampling

#[test]
fn greedy_always_draws_the_largest_logit() {
    let source = FLAT.replace(
        r#"{ "id": "pick", "type": "Sample" }"#,
        r#"{ "id": "pick", "type": "Sample", "params": { "mode": { "value": "greedy" } } }"#,
    );
    let mut run = Run::new(&source, 1, &args(&[("temperature", 1.0)]));
    run.evaluate().expect("runs");

    let norm = run
        .graph
        .nodes()
        .iter()
        .position(|n| n.path().as_str() == "norm")
        .unwrap();
    let handle = run.outputs[norm][0].expect_dist();
    let peak = run
        .pool
        .dist(handle)
        .entries
        .iter()
        .max_by(|a, b| a.logit.total_cmp(&b.logit))
        .expect("non-empty")
        .id;

    assert_eq!(run.committed(), vec![peak]);
    // ...and it does not depend on the seed, being deterministic.
    let mut other = Run::new(&source, 999, &args(&[("temperature", 1.0)]));
    other.evaluate().expect("runs");
    assert_eq!(other.committed(), vec![peak]);
}

#[test]
fn sampling_by_distribution_needs_probabilities() {
    // The executor does not insert a Softmax: *where* it runs changes the
    // answer, since a temperature after it would leave `p` describing the wrong
    // distribution.
    let source = FLAT
        .replace(r#"    { "id": "norm", "type": "Softmax" },
"#, "")
        .replace(
            r#"{ "from": { "node": "temp", "port": "out" },   "to": { "node": "norm", "port": "in" } },
    { "from": { "node": "norm", "port": "out" },   "to": { "node": "pick", "port": "in" } },"#,
            r#"{ "from": { "node": "temp", "port": "out" },   "to": { "node": "pick", "port": "in" } },"#,
        );

    let mut run = Run::new(&source, 1, &args(&[("temperature", 1.0)]));
    let error = run.evaluate().expect_err("no Softmax ran");
    assert!(error.to_string().contains("Softmax"), "{error}");
}

#[test]
fn gumbel_needs_no_probabilities_and_still_draws() {
    // Which is why it is worth having alongside `dist`.
    let source = FLAT
        .replace(r#"    { "id": "norm", "type": "Softmax" },
"#, "")
        .replace(
            r#"{ "from": { "node": "temp", "port": "out" },   "to": { "node": "norm", "port": "in" } },
    { "from": { "node": "norm", "port": "out" },   "to": { "node": "pick", "port": "in" } },"#,
            r#"{ "from": { "node": "temp", "port": "out" },   "to": { "node": "pick", "port": "in" } },"#,
        )
        .replace(
            r#"{ "id": "pick", "type": "Sample" }"#,
            r#"{ "id": "pick", "type": "Sample", "params": { "mode": { "value": "gumbel" } } }"#,
        );

    let mut run = Run::new(&source, 3, &args(&[("temperature", 1.0)]));
    run.evaluate().expect("gumbel does not need normalization");
    assert_eq!(run.committed().len(), 1);
}

#[test]
fn every_sample_mode_the_declaration_offers_is_one_the_node_handles() {
    // The narrowing that makes this a compile-time question: the enum and the
    // declared variant list come from one macro, so a variant the node never
    // handled could not have been declared.
    for variant in SampleMode::VARIANTS {
        assert!(SampleMode::parse_variant(variant).is_some(), "{variant}");
    }
    assert_eq!(SampleMode::VARIANTS.len(), 3);
}

// ------------------------------------------------------------------- split

#[test]
fn a_split_copies_the_set_and_both_halves_carry_the_same_candidates() {
    let source = r#"{
      "schema_version": 1,
      "outputs": [ { "name": "out", "type": "token_seq" } ],
      "nodes": [
        { "id": "src",   "type": "Logits" },
        { "id": "fan",   "type": "Split" },
        { "id": "normA", "type": "Softmax" },
        { "id": "normB", "type": "Softmax" },
        { "id": "pick",  "type": "Sample" },
        { "id": "spare", "type": "Sample" },
        { "id": "out",   "type": "Output", "params": { "port": { "value": "out" } } }
      ],
      "edges": [
        { "from": { "node": "src",   "port": "out" }, "to": { "node": "fan",   "port": "in" } },
        { "from": { "node": "fan",   "port": "a" },   "to": { "node": "normA", "port": "in" } },
        { "from": { "node": "fan",   "port": "b" },   "to": { "node": "normB", "port": "in" } },
        { "from": { "node": "normA", "port": "out" }, "to": { "node": "pick",  "port": "in" } },
        { "from": { "node": "normB", "port": "out" }, "to": { "node": "spare", "port": "in" } },
        { "from": { "node": "pick",  "port": "out" }, "to": { "node": "out",   "port": "in" } }
      ]
    }"#;
    let mut run = Run::new(source, 5, &no_args());
    assert_eq!(
        run.graph.cost().copies,
        1,
        "one copy, and it is on the canvas"
    );

    run.evaluate().expect("runs");

    let index = |id: &str| {
        run.graph
            .nodes()
            .iter()
            .position(|n| n.path().as_str() == id)
            .unwrap()
    };
    let a = run.outputs[index("normA")][0].expect_dist();
    let b = run.outputs[index("normB")][0].expect_dist();
    assert_ne!(a, b, "two buffers, not one aliased handle");
    assert_eq!(run.pool.dist(a).entries, run.pool.dist(b).entries);
    assert_eq!(run.pool.stats().dist_copies, 1);
}

#[test]
fn two_sinks_on_one_dist_are_rejected_without_a_split() {
    // Section 4.2, enforced at load: the copy has to be a node someone placed.
    let source = FLAT.replace(
        r#"{ "from": { "node": "src",  "port": "out" },   "to": { "node": "temp", "port": "in" } },"#,
        r#"{ "from": { "node": "src",  "port": "out" },   "to": { "node": "temp", "port": "in" } },
    { "from": { "node": "src",  "port": "out" },   "to": { "node": "norm", "port": "in" } },"#,
    );
    let errors = compile_root(&parse(&source), &palette::registry(), &NoSubgraphs)
        .expect_err("an implicit fan-out");
    assert!(
        errors.iter().any(|e| e.to_string().contains("Split")),
        "{errors:#?}"
    );
}

// ------------------------------------------------------- sources and sinks

#[test]
fn a_constant_and_an_argument_differ_only_in_how_they_are_bound() {
    // Section 4.5's three-way resolution is the whole difference. They exist as
    // two types because they read differently on a canvas, and because a signal
    // can be routed where a parameter binding cannot.
    assert_eq!(palette::CONSTANT.params.len(), 1);
    assert_eq!(palette::ARGUMENT.params.len(), 1);
    assert_eq!(
        palette::CONSTANT.params[0].name,
        palette::ARGUMENT.params[0].name
    );
}

#[test]
fn a_source_establishes_no_ordering() {
    // Which is what makes the first gate in any chain sort, rather than a graph
    // starting out ranked by accident.
    assert_eq!(palette::LOGITS.contract.sort, SortRequirement::None);
    assert!(!palette::LOGITS.contract.preserves_sorting);
}

#[test]
fn temperature_and_softmax_preserve_ordering_and_split_preserves_both() {
    // Declared, not inferred. Scaling by a positive constant and taking a
    // monotone function of the logit both keep the biggest biggest; a copy
    // keeps whatever the original had.
    assert!(palette::TEMPERATURE.contract.preserves_sorting);
    assert!(!palette::TEMPERATURE.contract.preserves_normalization);
    assert!(palette::SOFTMAX.contract.preserves_sorting);
    assert!(palette::SOFTMAX.contract.preserves_normalization);
    assert!(palette::SPLIT.contract.preserves_sorting);
    assert!(palette::SPLIT.contract.preserves_normalization);
}

#[test]
fn the_palette_registers_without_a_malformed_declaration() {
    // Registration validates every declaration, so this is the whole palette's
    // internal consistency in one assertion.
    let registry = palette::registry();
    assert_eq!(registry.len(), palette::declarations().len());
    assert!(registry.get("Temperature").is_ok());
    assert!(registry.get("Nope").is_err());
}
