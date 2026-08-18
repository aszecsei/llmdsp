//! One evaluation of a compiled graph, driven the way the executor will drive
//! it (step 7).
//!
//! Deliberately not the executor, and not a wrapper around it. The real loop
//! releases every buffer as soon as its last reader has run, which is the whole
//! point of the liveness analysis -- and which would make `set_at` read a
//! recycled buffer. So this one keeps everything alive for the length of an
//! evaluation, so a palette test can assert on what a node actually computed
//! rather than only on what it declared. The commit path, the stall guard, and
//! the decode loop are `tests/executor.rs`.

#![allow(dead_code)]

use sgraph_exec::{
    Backend, CandidateSet, CompiledGraph, EvalError, FakeBackend, LogitsFor, NoSubgraphs, NodeRole,
    RequestParams, RequestState, Signal, SignalPool, SortRequirement, TokenId, compile_root,
    palette,
};
use sgraph_format::{ResolvedArgs, Workflow};

pub const N_VOCAB: usize = 32;

pub fn parse(source: &str) -> Workflow {
    serde_json::from_str(source).expect("workflow should parse")
}

pub fn compile(source: &str) -> CompiledGraph {
    compile_root(&parse(source), &palette::registry(), &NoSubgraphs)
        .unwrap_or_else(|errors| panic!("should compile, got {errors:#?}"))
}

pub fn no_args() -> ResolvedArgs {
    ResolvedArgs::new()
}

pub fn args(pairs: &[(&str, f64)]) -> ResolvedArgs {
    pairs
        .iter()
        .map(|(name, value)| (name.to_string(), *value))
        .collect()
}

pub struct Run {
    pub graph: CompiledGraph,
    pub state: RequestState,
    pub params: RequestParams,
    pub pool: SignalPool,
    pub backend: FakeBackend,
    pub outputs: Vec<Vec<Signal>>,
}

impl Run {
    pub fn new(source: &str, seed: u64, args: &ResolvedArgs) -> Self {
        let graph = compile(source);
        let mut backend = FakeBackend::new(N_VOCAB);
        let live = backend.live();
        backend
            .decode(live, &[1, 2], LogitsFor::Last)
            .expect("the executor decodes before the graph runs");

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
    pub fn evaluate(&mut self) -> Result<(), EvalError> {
        for index in 0..self.graph.len() {
            let node = &self.graph.nodes()[index];

            let sort = node.sort_before();
            if !sort.is_none() {
                let source = node.inputs()[0];
                let handle = self.outputs[source.node][source.port].expect_dist();
                let set = self.pool.dist_mut(handle);
                match sort {
                    SortRequirement::Full => set.sort_descending(None),
                    SortRequirement::Top(keep) => set.sort_descending(Some(keep)),
                    SortRequirement::Bottom(keep) => set.sort_ascending(Some(keep)),
                    SortRequirement::None => unreachable!("guarded above"),
                }
            }

            self.params.refresh(&self.graph, index, &self.outputs)?;

            // A delay node reads what its source produced on the *previous*
            // evaluation, which is still sitting in that slot because the
            // source has not run yet this time round. On the first evaluation
            // nothing has, so the executor supplies zero.
            let inputs: Vec<Signal> = node
                .inputs()
                .iter()
                .map(|source| {
                    self.outputs[source.node]
                        .get(source.port)
                        .copied()
                        .unwrap_or(Signal::Scalar(0.0))
                })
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

    /// Fires `accept` across every stateful node, as commit does.
    pub fn commit(&mut self, tokens: &[TokenId]) {
        for node in self.graph.nodes() {
            if !node.node().declaration().contract.is_stateful {
                continue;
            }
            let slot = self.state.index_of(node.path()).expect("registered");
            self.state.accept(slot, node.node(), tokens);
        }
    }

    fn index_of(&self, id: &str) -> usize {
        self.graph
            .nodes()
            .iter()
            .position(|node| node.path().as_str() == id)
            .unwrap_or_else(|| panic!("no node named {id:?}"))
    }

    /// The candidate set a node emitted.
    pub fn set_at(&self, id: &str) -> &CandidateSet {
        let index = self.index_of(id);
        self.pool.dist(self.outputs[index][0].expect_dist())
    }

    /// Pins the distribution the source will read.
    ///
    /// Resets the sequence and decodes the prefix again, so the row the graph
    /// sees is the scripted one rather than whatever the constructor produced.
    pub fn script(&mut self, prefix: &[TokenId], logits: Vec<f32>) {
        self.backend.script(prefix, logits);
        let live = self.backend.live();
        self.backend
            .truncate(live, 0)
            .expect("the live sequence exists");
        self.backend
            .decode(live, prefix, LogitsFor::Last)
            .expect("decodes");
    }

    /// The scalar a node emitted.
    pub fn scalar_at(&self, id: &str) -> f32 {
        let index = self.index_of(id);
        self.outputs[index][0].expect_scalar()
    }

    /// The row the backend produced, before any node touched it.
    pub fn logits_row(&self) -> Vec<f32> {
        self.backend.logits(0).to_vec()
    }

    /// What the root `Output` was handed, which is what the executor commits.
    ///
    /// Found by role rather than by position: the sink is not always last in
    /// evaluation order, since a probe reading the same set is ordered around
    /// the writer rather than around the sink.
    pub fn committed(&self) -> Vec<TokenId> {
        let sink = self
            .graph
            .nodes()
            .iter()
            .position(|node| node.node().declaration().role == NodeRole::Output)
            .expect("a root-conforming graph has an Output");
        let source = self.graph.nodes()[sink].inputs()[0];
        let handle = self.outputs[source.node][source.port].expect_token_seq();
        self.pool.token_seq(handle).to_vec()
    }
}
