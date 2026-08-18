//! The loop that turns a compiled graph into tokens (sections 4.6, 7).
//!
//! One iteration is: evaluate the graph against the current distribution, read
//! what the root `Output` proposed, cut the proposal where the request ends,
//! commit what survives, and decode it. Repeat.
//!
//! # Commit is variable-length, and zero is a length
//!
//! Section 4.6 makes commit an executor responsibility rather than a node's,
//! and D11 makes a zero-length proposal an ordinary value rather than an
//! absence. Both show up here: the executor reads a `token_seq` of any length,
//! including none, and a graph that proposes nothing is not an error -- it is a
//! graph that did not advance the sequence this evaluation. What *is* an error
//! is doing that forever, which is what
//! [`Limits::max_consecutive_empty_commits`] bounds.
//!
//! # The sequence is its prefix plus what was committed
//!
//! Held as an invariant at every point, and asserted: after each iteration
//! `backend.position(live)` equals what the sequence started with plus the
//! number of tokens emitted. That is what makes a request's final state
//! meaningful to anything that reads it afterwards -- a follow-up turn, a
//! checkpoint, a diff against a golden.
//!
//! "What it started with" is the prompt for an ordinary request, and the kept
//! prefix plus the prompt for one that [continues](Request::continuing) a
//! sequence another request left behind.
//!
//! Maintaining it is why the executor cuts the proposal *before* decoding
//! rather than appending the whole chunk and rolling the tail back out. The M0
//! plan expected a trailing `truncate` there; with this ordering there is
//! nothing to truncate, because the tokens past the cut were never decoded, and
//! not decoding them is strictly cheaper than decoding and removing them.
//! [`Backend::truncate`] is still what clears the live sequence at request
//! start, and it becomes load-bearing again the moment something puts tokens in
//! a sequence before the executor knows they are kept -- `Decode` at M5, and
//! draft verification after it.
//!
//! # What the loop owes each node, in order
//!
//! 1. **Sort.** [`CompiledNode::sort_before`] says how much of the candidate set
//!    to order, and a partial sort is the point of the whole schedule.
//! 2. **Refresh.** [`RequestParams::refresh`] fills the parameters an edge
//!    drives; the rest were resolved once, at the request boundary.
//! 3. **Apply.** Inputs gathered from [`CompiledNode::inputs`], which always
//!    name a node at a lower index.
//! 4. **Release.** [`CompiledNode::releases`] names the outputs whose last
//!    reader is this node, minus any buffer it re-emitted and so still holds.

use sgraph_format::{Limits, ResolvedArgs, SignalKind};

use crate::backend::{Backend, BackendError, LogitsFor, SeqId};
use crate::graph::CompiledGraph;
use crate::node::{EvalError, NodeRole, SortRequirement};
use crate::pool::{PoolStats, SignalPool};
use crate::request::RequestParams;
use crate::signal::{Signal, TokenId};
use crate::state::{NodeIndex, RequestState};

// ---------------------------------------------------------------- request

/// What the model's sequence already holds when a request starts.
///
/// A request is a self-contained unit of work either way -- fresh node state,
/// fresh streams, its own arguments. This is only about the KV cache, which is
/// the one thing worth carrying between two of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Prefix {
    /// Nothing. The sequence is cleared and the prompt is the whole context, so
    /// the request depends on nothing but its own record -- which is what
    /// section 8's reproducibility rests on.
    #[default]
    Fresh,

    /// Whatever is there. The prompt extends the sequence rather than replacing
    /// it, so the second turn of a conversation costs one turn's prefill
    /// instead of the whole conversation's.
    ///
    /// The caller owns the correspondence: nothing here can check that what is
    /// in the sequence is really a prefix of what this request means to
    /// condition on, because the sequence holds tokens and the intent is
    /// somewhere else entirely. A caller that gets it wrong gets a generation
    /// conditioned on the wrong thing, silently. Truncate to the shared prefix
    /// before starting, and hand over only what follows it.
    Kept,
}

/// One generation request: what to condition on, and when to stop.
///
/// Separate from the workflow, which says *how* to sample. The same graph
/// serves every request; this is what changes between them.
#[derive(Debug, Clone)]
pub struct Request {
    prompt: Vec<TokenId>,
    max_tokens: usize,
    seed: u64,
    args: ResolvedArgs,
    stop_tokens: Vec<TokenId>,
    limits: Option<Limits>,
    prefix: Prefix,
}

impl Request {
    /// `max_tokens` is required rather than defaulted: the stall guard bounds a
    /// graph that commits *nothing*, and nothing bounds a graph that happily
    /// commits forever. A caller has to say where the end is.
    pub fn new(prompt: Vec<TokenId>, max_tokens: usize) -> Self {
        Self {
            prompt,
            max_tokens,
            seed: 0,
            args: ResolvedArgs::new(),
            stop_tokens: Vec::new(),
            limits: None,
            prefix: Prefix::Fresh,
        }
    }

    /// Keeps what the sequence already holds instead of clearing it.
    ///
    /// The prompt then names only the tokens that follow it. See [`Prefix`] for
    /// what the caller takes on by saying so.
    pub fn continuing(mut self) -> Self {
        self.prefix = Prefix::Kept;
        self
    }

    /// Fixes every RNG stream in the graph (section 8). Two requests with the
    /// same seed, prompt, and arguments produce the same tokens.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// The workflow's declared arguments, resolved (section 4.5).
    pub fn with_args(mut self, args: ResolvedArgs) -> Self {
        self.args = args;
        self
    }

    /// Tokens that end the request. A stop token is *not* committed: it marks
    /// the end rather than being part of it, so it reaches neither the output
    /// nor the sequence.
    pub fn stopping_at(mut self, tokens: &[TokenId]) -> Self {
        self.stop_tokens.extend_from_slice(tokens);
        self
    }

    /// Overrides the workflow's own limits for this request (D12).
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = Some(limits);
        self
    }
}

// ----------------------------------------------------------------- results

/// Why the executor stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The graph proposed a token the request declared as terminal.
    StopToken(TokenId),
    /// The token budget is spent. Where this landed inside a proposal, the
    /// tokens past the cut were dropped rather than committed.
    MaxTokens,
}

/// What one iteration committed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    /// The tokens committed, in order. Empty is a legal outcome (D11).
    pub committed: Vec<TokenId>,
    /// Set when this iteration ended the request.
    pub stop: Option<StopReason>,
}

/// A finished request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Completion {
    pub tokens: Vec<TokenId>,
    pub stop: StopReason,
    /// Graph evaluations performed. Higher than `tokens.len()` exactly when
    /// some evaluation committed more or fewer than one token.
    pub evaluations: usize,
}

#[derive(Debug, Clone, thiserror::Error, PartialEq)]
pub enum StartError {
    #[error(
        "a request needs at least one prompt token: a forward pass over an empty batch is not a \
         thing, and the graph has nothing to shape until one has run"
    )]
    EmptyPrompt,

    #[error(
        "an executable graph needs exactly one Output to read committed tokens from, and this \
         one has {found}. Compile with compile_root to have section 4.6's root conformance \
         checked at load instead of here"
    )]
    NotRootConforming { found: usize },

    #[error(transparent)]
    Params(#[from] EvalError),

    #[error(transparent)]
    Backend(#[from] BackendError),
}

#[derive(Debug, Clone, thiserror::Error, PartialEq)]
pub enum RunError {
    #[error(
        "the graph committed nothing {empty_commits} times in a row, past the {limit} that \
         limits.max_consecutive_empty_commits allows: the sequence is not advancing and nothing \
         suggests it will. A zero-length commit is legal (D11); a run of them is a stall"
    )]
    Stalled { empty_commits: u32, limit: u32 },

    #[error(transparent)]
    Eval(#[from] EvalError),

    #[error(transparent)]
    Backend(#[from] BackendError),
}

// ---------------------------------------------------------------- executor

/// Drives one request over one backend.
///
/// Borrows both for its lifetime, which is what keeps the backend's sequence
/// state and the executor's idea of it from drifting: nothing else can decode
/// into the live sequence while a request is in flight.
pub struct Executor<'a> {
    graph: &'a CompiledGraph,
    backend: &'a mut dyn Backend,
    limits: Limits,

    state: RequestState,
    params: RequestParams,
    pool: SignalPool,
    /// What each node emitted, indexed the way the graph is. Retained across
    /// evaluations because a delay node reads the previous one (see
    /// [`Contract::is_delay`](crate::Contract::is_delay)).
    outputs: Vec<Vec<Signal>>,

    /// Scratch, reused per node rather than allocated per node per token.
    inputs: Vec<Signal>,
    /// The `token_seq` the sink was handed, copied out before it is released.
    proposal: Vec<TokenId>,

    /// The node the committed sequence is read from.
    sink: usize,
    /// Each node's state slot, resolved once.
    slots: Vec<NodeIndex>,
    /// Positions of the stateful nodes, so the commit fold walks only those.
    stateful: Vec<usize>,
    /// For each node the executor sorts before, which input port carries the
    /// candidate set the sort applies to.
    sort_input: Vec<Option<usize>>,

    live: SeqId,
    /// What the sequence holds before the first token is committed: whatever
    /// was kept, plus the prompt.
    base_length: usize,
    max_tokens: usize,
    stop_tokens: Vec<TokenId>,

    emitted: Vec<TokenId>,
    empty_streak: u32,
    evaluations: usize,
    stop: Option<StopReason>,
}

impl<'a> Executor<'a> {
    /// Prepares a request: fresh node state, resolved arguments, and a live
    /// sequence holding the prompt and nothing else.
    ///
    /// Clearing the sequence is section 6.5's request start, and it is what
    /// makes running two requests over one backend well-defined rather than
    /// dependent on what the previous one left behind.
    pub fn start(
        graph: &'a CompiledGraph,
        backend: &'a mut dyn Backend,
        request: &Request,
    ) -> Result<Self, StartError> {
        if request.prompt.is_empty() {
            return Err(StartError::EmptyPrompt);
        }

        let sinks: Vec<usize> = graph
            .nodes()
            .iter()
            .enumerate()
            .filter(|(_, node)| node.node().declaration().role == NodeRole::Output)
            .map(|(index, _)| index)
            .collect();
        let [sink] = sinks[..] else {
            return Err(StartError::NotRootConforming { found: sinks.len() });
        };

        let state = graph.request_state(request.seed);
        let slots = graph
            .nodes()
            .iter()
            .map(|node| {
                state
                    .index_of(node.path())
                    .expect("request_state registers every node in the graph")
            })
            .collect();
        let stateful = graph
            .nodes()
            .iter()
            .enumerate()
            .filter(|(_, node)| node.node().declaration().contract.is_stateful)
            .map(|(index, _)| index)
            .collect();
        let sort_input = graph.nodes().iter().map(dist_input_to_sort).collect();

        let live = backend.live();
        let kept = match request.prefix {
            Prefix::Fresh => {
                backend.truncate(live, 0)?;
                0
            }
            Prefix::Kept => backend.position(live)?,
        };
        backend.decode(live, &request.prompt, LogitsFor::Last)?;

        Ok(Self {
            params: graph.resolve_params(&request.args)?,
            pool: SignalPool::new(backend.capabilities().n_vocab),
            outputs: vec![Vec::new(); graph.len()],
            inputs: Vec::new(),
            proposal: Vec::new(),
            limits: request
                .limits
                .clone()
                .unwrap_or_else(|| graph.limits().clone()),
            state,
            slots,
            stateful,
            sort_input,
            sink,
            live,
            base_length: kept + request.prompt.len(),
            max_tokens: request.max_tokens,
            stop_tokens: request.stop_tokens.clone(),
            emitted: Vec::new(),
            empty_streak: 0,
            evaluations: 0,
            stop: None,
            graph,
            backend,
        })
    }

    /// Runs to completion.
    pub fn run(&mut self) -> Result<Completion, RunError> {
        loop {
            let step = self.step()?;
            if let Some(stop) = step.stop {
                return Ok(Completion {
                    tokens: self.emitted.clone(),
                    stop,
                    evaluations: self.evaluations,
                });
            }
        }
    }

    /// One iteration: evaluate, cut, commit, decode.
    ///
    /// Idempotent once the request has stopped, so a caller streaming steps can
    /// notice the stop on the value rather than by keeping its own flag.
    pub fn step(&mut self) -> Result<Step, RunError> {
        if let Some(stop) = self.stop {
            return Ok(Step {
                committed: Vec::new(),
                stop: Some(stop),
            });
        }
        if self.emitted.len() >= self.max_tokens {
            return Ok(self.halt(StopReason::MaxTokens));
        }

        self.evaluate()?;
        self.evaluations += 1;

        let (cut, stop) = self.cut();
        let committed = self.proposal[..cut].to_vec();
        self.commit(&committed);
        self.emitted.extend_from_slice(&committed);

        // Decoded here rather than at the top of the next iteration so that the
        // sequence matches the output at every observable point, including
        // after the last one. The cost is one forward pass per request whose
        // logits nothing reads.
        if !committed.is_empty() {
            self.backend
                .decode(self.live, &committed, LogitsFor::Last)?;
        }
        debug_assert_eq!(
            self.backend.position(self.live).unwrap_or_default(),
            self.base_length + self.emitted.len(),
            "the live sequence must hold its prefix, the prompt, and exactly what was committed"
        );

        if stop.is_none() {
            self.guard_against_stalling(committed.is_empty())?;
        }
        self.stop = stop;
        Ok(Step { committed, stop })
    }

    /// Tokens committed so far, which is the request's output.
    pub fn tokens(&self) -> &[TokenId] {
        &self.emitted
    }

    /// Graph evaluations performed so far. What [`Completion::evaluations`]
    /// reports at the end, available to a caller stepping the loop itself.
    pub fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// Pool counters feeding section 5.1's cost meter. Read after a run to see
    /// what the graph actually cost, as against what [`CompiledGraph::cost`]
    /// predicted before it ran.
    pub fn stats(&self) -> PoolStats {
        self.pool.stats()
    }

    // ------------------------------------------------------------ internals

    /// One pass over the graph in evaluation order.
    fn evaluate(&mut self) -> Result<(), RunError> {
        let graph = self.graph;

        for index in 0..graph.len() {
            let node = &graph.nodes()[index];

            if let Some(port) = self.sort_input[index] {
                let source = node.inputs()[port];
                let handle = self.outputs[source.node][source.port].expect_dist();
                let set = self.pool.dist_mut(handle);
                match node.sort_before() {
                    SortRequirement::Full => set.sort_descending(None),
                    SortRequirement::Top(keep) => set.sort_descending(Some(keep)),
                    SortRequirement::Bottom(keep) => set.sort_ascending(Some(keep)),
                    SortRequirement::None => unreachable!("a port is recorded only for a sort"),
                }
            }

            self.params.refresh(graph, index, &self.outputs)?;

            let (inputs, outputs) = (&mut self.inputs, &self.outputs);
            inputs.clear();
            inputs.extend(node.inputs().iter().map(|source| {
                // A delay node's source has not run yet this evaluation, so
                // this reads the previous one. On the first evaluation nothing
                // has run at all, and the executor supplies zero -- which is
                // why a delay input is restricted to scalar and bool.
                outputs[source.node]
                    .get(source.port)
                    .copied()
                    .unwrap_or(Signal::Scalar(0.0))
            }));

            self.state.apply(
                self.slots[index],
                node.node(),
                &mut self.pool,
                &mut *self.backend,
                &self.inputs,
                self.params.values(index),
                &mut self.outputs[index],
            )?;

            // Read before the sink releases what it was handed.
            if index == self.sink {
                let source = node.inputs()[0];
                let handle = self.outputs[source.node][source.port].expect_token_seq();
                let (proposal, pool) = (&mut self.proposal, &self.pool);
                proposal.clear();
                proposal.extend_from_slice(pool.token_seq(handle));
            }

            for release in node.releases() {
                let signal = self.outputs[release.node][release.port];
                // A node that mutates in place re-emits the handle it was
                // given, and that buffer is still in flight. Its remaining life
                // is covered by the entry for the output it was re-emitted as,
                // so releasing it here would free a live buffer. The node's own
                // unread outputs are exempt from the check: those it really does
                // own, even where it emitted the same handle twice.
                if release.node != index && self.outputs[index].contains(&signal) {
                    continue;
                }
                self.pool.release(signal);
            }
        }

        assert_eq!(
            self.pool.live_buffers(),
            0,
            "every buffer allocated during an evaluation is released by its last reader before \
             the evaluation ends; a leak here means the liveness analysis missed an output"
        );
        Ok(())
    }

    /// Where the request ends inside a proposal, and why.
    ///
    /// A stop token wins only where it falls inside the remaining budget --
    /// past that the request was already over, and the reason should say so.
    fn cut(&self) -> (usize, Option<StopReason>) {
        let budget = self.max_tokens - self.emitted.len();
        let stop_at = self
            .proposal
            .iter()
            .position(|token| self.stop_tokens.contains(token));

        match stop_at {
            Some(at) if at < budget => (at, Some(StopReason::StopToken(self.proposal[at]))),
            _ if self.proposal.len() > budget => (budget, Some(StopReason::MaxTokens)),
            _ => (self.proposal.len(), None),
        }
    }

    /// Fires `accept` across every stateful node.
    ///
    /// Per node rather than per token, which is the same result either way:
    /// nodes cannot observe each other's state, and
    /// [`RequestState::accept`] already folds a chunk one token at a time and in
    /// order, which is the guarantee section 4.3 actually makes.
    fn commit(&mut self, tokens: &[TokenId]) {
        if tokens.is_empty() {
            return;
        }
        let (state, graph, stateful) = (&mut self.state, self.graph, &self.stateful);
        for &index in stateful {
            state.accept(self.slots[index], graph.nodes()[index].node(), tokens);
        }
    }

    fn guard_against_stalling(&mut self, was_empty: bool) -> Result<(), RunError> {
        if !was_empty {
            self.empty_streak = 0;
            return Ok(());
        }
        self.empty_streak += 1;
        if self.empty_streak > self.limits.max_consecutive_empty_commits {
            return Err(RunError::Stalled {
                empty_commits: self.empty_streak,
                limit: self.limits.max_consecutive_empty_commits,
            });
        }
        Ok(())
    }

    fn halt(&mut self, stop: StopReason) -> Step {
        self.stop = Some(stop);
        Step {
            committed: Vec::new(),
            stop: Some(stop),
        }
    }
}

/// Reports where the request has got to, not the graph it is running: the node
/// list is a trait object per entry and prints nothing useful.
impl std::fmt::Debug for Executor<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Executor")
            .field("nodes", &self.graph.len())
            .field("committed", &self.emitted.len())
            .field("evaluations", &self.evaluations)
            .field("stop", &self.stop)
            .finish()
    }
}

/// Which input port carries the candidate set a node's scheduled sort applies
/// to, for the nodes that have one scheduled.
///
/// Found by signal kind rather than assumed to be port zero: a node may declare
/// its `dist` second, and section 4.2 gives it exactly one either way.
fn dist_input_to_sort(node: &crate::graph::CompiledNode) -> Option<usize> {
    if node.sort_before().is_none() {
        return None;
    }
    let port = node
        .node()
        .ports()
        .inputs()
        .iter()
        .position(|port| port.kind == SignalKind::Dist);
    Some(port.unwrap_or_else(|| {
        panic!(
            "executor bug: node {} ({}) has a sort scheduled before it but declares no dist \
             input, so there is nothing to sort",
            node.path(),
            node.node().declaration().type_name
        )
    }))
}
