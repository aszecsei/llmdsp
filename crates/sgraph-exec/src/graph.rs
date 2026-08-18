//! Load-time validation and scheduling (sections 4.6, 6.5).
//!
//! Turns a [`Workflow`] -- a document that parsed -- into a [`CompiledGraph`],
//! which is a graph that will run. Everything section 5.1's validation surface
//! renders and section 6.1's `/v1/workflows/validate` returns comes from here,
//! so a rejection names the clause it failed rather than reporting that
//! something was wrong.
//!
//! # Loading and running are different questions
//!
//! Most problems with a workflow stop it *running* without stopping it
//! *loading*. An unconnected port, a type mismatch, a cycle -- each of those
//! leaves a perfectly inspectable document that the Canvas should render with
//! its faults marked, not refuse to open. So [`load`] returns a [`Loaded`] that
//! carries the node list *and* everything wrong with it, and only
//! [`Loaded::into_runnable`] insists on a clean bill.
//!
//! A few problems are different in kind: we cannot proceed at all. An unknown
//! schema version means we do not know how to read the document; a duplicate
//! node id means every edge naming it is ambiguous; a node that fails to build
//! has no ports, so no edge touching it can be checked. These are **fatal**
//! ([`LoadError::is_fatal`]), reported one at a time because nothing after the
//! first is trustworthy. At the API boundary a fatal error is simply a
//! single-element list, so callers have one shape to handle.
//!
//! Non-fatal errors are collected, and deliberately de-duplicated against each
//! other: an edge rejected for a type mismatch does not *also* report its
//! target port as unconnected, because the author's intent was plain and the
//! second message only adds noise.
//!
//! # Topological order is the storage order
//!
//! Nodes are permuted into evaluation order and stored that way, so every
//! [`PortSource`] refers to a *lower* index than the node reading it. That
//! turns "inputs are ready" from a scheduling invariant the executor has to
//! maintain into an ordering property that holds by construction, and it is
//! what lets buffer liveness be computed at load rather than refcounted at
//! runtime.
//!
//! # Inlining happens first
//!
//! Subgraph references are expanded by [`crate::expand`] before anything here
//! runs, so this module only ever sees a flat node list. That is deliberate:
//! there is one set of checks, and a wiring fault inside a child is caught by
//! exactly the code that catches it at the root.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use petgraph::algo::tarjan_scc;
use petgraph::graph::{DiGraph, NodeIndex as PetIndex};
use sgraph_format::{Arity, Limits, SignalKind, Workflow};

use crate::backend::Capabilities;
use crate::expand::{Endpoint, Expansion, FlatEdge, ScopedBinding, SubgraphResolver, expand};
use crate::node::{CostClass, Node, NodeRole, PortAccess, PortSpec, SortRequirement};
use crate::params::{BindingError, NarrowedLiteral, ParamSpec};
use crate::path::{InstancePath, PathError};
use crate::registry::{BuildError, NodeRegistry};
use crate::state::RequestState;
use crate::stream_key::StreamKey;

// ------------------------------------------------------------------ errors

/// Why a workflow that parsed cannot be run.
///
/// Every variant names the node, port, or clause at fault. A diagnostic that
/// says only "invalid graph" would push the user back into the Canvas to guess,
/// which is the failure mode section 5.1 exists to prevent.
#[derive(Debug, Clone, thiserror::Error, PartialEq)]
pub enum LoadError {
    // -------------------------------------------------------------- fatal
    #[error("workflow declares schema_version {found}, but this runtime speaks version {expected}")]
    SchemaVersion { found: u32, expected: u32 },

    #[error("node id {id:?} is not usable as an instance path segment: {source}")]
    NodeId {
        id: String,
        #[source]
        source: PathError,
    },

    #[error(
        "two nodes share the id {id:?}; ids address nodes in every edge, so one would shadow the other"
    )]
    DuplicateNodeId { id: String },

    #[error("node {id:?}: {source}")]
    Build {
        id: String,
        #[source]
        source: BuildError,
    },

    #[error("node {id:?} embeds subgraph {hash}, which nothing resolves")]
    SubgraphNotFound { id: String, hash: String },

    #[error(
        "node {id:?} pins subgraph {expected}, but what resolved hashes to {found}. A child \
         edited out from under its parent would otherwise be a silently different sampler."
    )]
    SubgraphHashMismatch {
        id: String,
        expected: String,
        found: String,
    },

    #[error("node {id:?} embeds a subgraph that transitively embeds itself: {}", .cycle.join(" -> "))]
    SubgraphCycle { id: String, cycle: Vec<String> },

    // ---------------------------------------------------------- non-fatal
    #[error("node {id:?} parameter {param:?}: {source}")]
    Binding {
        id: String,
        param: String,
        #[source]
        source: BindingError,
    },

    #[error("edge refers to node {id:?}, which this workflow does not declare")]
    UnknownEdgeNode { id: String },

    #[error(
        "{endpoint} names no port on that subgraph; a collapsed node exposes exactly the \
         child\'s declared inputs, outputs, and arguments"
    )]
    UnknownSubgraphPort { endpoint: String },

    #[error("subgraph {id:?} {detail} (D10: a child may restate constraints, never widen them)")]
    ConstraintWidened { id: String, detail: String },

    #[error("node {id:?} ({node_type}) has no output port named {port:?}; it has: {available}")]
    UnknownOutputPort {
        id: String,
        node_type: &'static str,
        port: String,
        available: String,
    },

    #[error(
        "node {id:?} ({node_type}) has no input port or drivable parameter named {port:?}; \
         it has: {available}"
    )]
    UnknownInputPort {
        id: String,
        node_type: &'static str,
        port: String,
        available: String,
    },

    #[error(
        "edge {from} -> {to} carries a {produced:?} into a port declared {expected:?}; \
         signal types are checked at load so a mismatch cannot reach a node"
    )]
    SignalTypeMismatch {
        from: String,
        to: String,
        produced: SignalKind,
        expected: SignalKind,
    },

    #[error(
        "edge {from} -> {to} may deliver several tokens, but that port means \"the token\" \
         and declares exactly_one"
    )]
    ArityMismatch { from: String, to: String },

    #[error(
        "edge {from} -> {to} drives parameter {param:?} with a {produced:?}; only scalar and \
         bool signals can drive a parameter (section 4.5)"
    )]
    ParamNotDrivable {
        from: String,
        to: String,
        param: String,
        produced: SignalKind,
    },

    #[error("{target} is fed by more than one edge; every port carries exactly one value (D11)")]
    PortDrivenTwice { target: String },

    #[error(
        "input port {target} is not connected. Every edge carries a value on every evaluation \
         (D11), so there is no such thing as an unconnected input."
    )]
    PortNotConnected { target: String },

    #[error(
        "node {id:?} ({node_type}) is a delay, and its input {port:?} is a {found:?}. A delay \
         carries a value from one token to the next, and the executor supplies zero on the \
         first evaluation -- which exists for scalar and bool and not for anything else."
    )]
    DelayInputNotScalar {
        id: String,
        node_type: &'static str,
        port: String,
        found: SignalKind,
    },

    #[error(
        "output port {port} feeds {consumers} nodes that each change the candidate set, and a \
         dist admits one writer. Readers may share it freely; a second writer needs an explicit \
         Split (section 4.2), which is what makes the copy cost visible."
    )]
    ImplicitDistFanOut { port: String, consumers: usize },

    #[error("the dist path contains a cycle: {}", .cycle.join(" -> "))]
    Cycle { cycle: Vec<String> },

    #[error(
        "nodes {first} and {second} derive the same RNG stream. Give one of them a distinct \
         uid, or salt the subgraph instance that contains it, or they will draw identical \
         randomness (section 4.6)."
    )]
    StreamKeyCollision { first: String, second: String },

    #[error(
        "not root-conforming: a root workflow declares no inputs, because it obtains \
         distributions from Logits sources bound to contexts rather than from a caller. \
         This one declares {count}."
    )]
    RootHasInputs { count: usize },

    #[error(
        "not root-conforming: a root workflow declares exactly one output, and this one declares {count}"
    )]
    RootOutputCount { count: usize },

    #[error(
        "not root-conforming: a root workflow's single output is a token_seq, and {name:?} is a {found:?}"
    )]
    RootOutputType { name: String, found: SignalKind },

    #[error(
        "not root-conforming: a root workflow contains at least one Logits source, and this one contains none"
    )]
    RootHasNoSource,

    #[error(
        "this workflow is scoped to vocabulary {required:?}, and the loaded model is {model:?}"
    )]
    VocabMismatch { required: String, model: String },

    #[error(
        "this workflow declares a lookahead depth of {required}, and the loaded model offers          {available} scratch sequence(s). Depth is static because the context fixes its sequence          count at creation (section 4.4), so this cannot resolve itself at run time."
    )]
    LookaheadExceedsSequences { required: u32, available: u32 },

    #[error("this workflow requires capability {name:?}, which the loaded model does not provide")]
    CapabilityMissing { name: String },

    #[error("this runtime knows no capability named {name:?}; it understands: {known}")]
    UnknownCapability { name: String, known: String },
}

impl LoadError {
    /// Whether this error stops the load itself, rather than merely stopping
    /// the graph from running.
    ///
    /// Fatal means analysis cannot continue in any useful way, so reporting it
    /// alone is honest and reporting anything alongside it would be guesswork:
    ///
    /// - the schema version is not one we know how to read;
    /// - a node id is duplicated, so every edge naming it is ambiguous, or is
    ///   unusable as a path segment, so the node has no identity;
    /// - a node could not be built, so it has no ports and no edge touching it
    ///   can be type-checked -- and excluding it would turn every such edge
    ///   into a false "no such node" report;
    /// - a subgraph could not be resolved, pinned a hash it does not have, or
    ///   embeds itself, so part of the graph is missing or unbounded.
    ///
    /// Everything else leaves a document worth showing someone.
    pub fn is_fatal(&self) -> bool {
        matches!(
            self,
            LoadError::SchemaVersion { .. }
                | LoadError::NodeId { .. }
                | LoadError::DuplicateNodeId { .. }
                | LoadError::Build { .. }
                | LoadError::SubgraphNotFound { .. }
                | LoadError::SubgraphHashMismatch { .. }
                | LoadError::SubgraphCycle { .. }
        )
    }
}

// ------------------------------------------------------------- the graph

/// Where one input port or driven parameter gets its value.
///
/// `node` indexes into [`CompiledGraph::nodes`], and is always less than the
/// index of the node holding this source -- see the module docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PortSource {
    pub node: usize,
    pub port: usize,
}

/// Where one dynamic parameter gets its value, decided once at load.
///
/// Section 4.5's precedence -- signal, then argument, then literal -- is
/// resolved here and nowhere else, so a node cannot read the wrong source and
/// the Canvas has one place to read the resolution mode from.
#[derive(Debug, Clone, PartialEq)]
pub enum ParamBinding {
    /// A connected `scalar`/`bool` edge, re-evaluated every token.
    Edge(PortSource),
    /// A workflow argument, resolved once at the request boundary.
    Argument(String),
    /// A literal written in the workflow, or the parameter's declared default
    /// where nothing bound it.
    Literal(f64),
}

/// One dynamic parameter and how it resolves.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamPlan {
    pub param: &'static str,
    pub binding: ParamBinding,
}

/// One node, built and identified, before it is known whether the graph around
/// it is sound.
pub struct LoadedNode {
    id: String,
    path: InstancePath,
    stream_key: StreamKey,
    node: Box<dyn Node>,
}

impl LoadedNode {
    pub fn new(id: String, path: InstancePath, stream_key: StreamKey, node: Box<dyn Node>) -> Self {
        Self {
            id,
            path,
            stream_key,
            node,
        }
    }

    /// How this node reads in a diagnostic: its instance path, which after
    /// inlining is the only name that locates it uniquely.
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn path(&self) -> &InstancePath {
        &self.path
    }

    pub fn stream_key(&self) -> &StreamKey {
        &self.stream_key
    }

    pub fn node(&self) -> &dyn Node {
        self.node.as_ref()
    }
}

impl fmt::Debug for LoadedNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedNode")
            .field("id", &self.id)
            .field("type", &self.node.declaration().type_name)
            .finish()
    }
}

pub struct CompiledNode {
    path: InstancePath,
    stream_key: StreamKey,
    node: Box<dyn Node>,
    inputs: Vec<PortSource>,
    params: Vec<ParamPlan>,
    releases: Vec<PortSource>,
    sort_before: SortRequirement,
}

impl CompiledNode {
    pub fn path(&self) -> &InstancePath {
        &self.path
    }

    pub fn stream_key(&self) -> &StreamKey {
        &self.stream_key
    }

    pub fn node(&self) -> &dyn Node {
        self.node.as_ref()
    }

    /// One entry per declared input port, in declared order -- which is the
    /// order `apply` reads its `inputs` slice.
    pub fn inputs(&self) -> &[PortSource] {
        &self.inputs
    }

    /// Every dynamic parameter, in declaration order, with how it resolves.
    pub fn params(&self) -> &[ParamPlan] {
        &self.params
    }

    pub fn param(&self, name: &str) -> Option<&ParamPlan> {
        self.params.iter().find(|plan| plan.param == name)
    }

    /// The sort the executor must perform on this node's candidate set before
    /// running it, or [`SortRequirement::None`] where a predecessor already
    /// left the set ordered enough (section 6.5).
    ///
    /// Sized to the largest demand along the run of nodes it will serve, not
    /// just to this node's own, so one sort covers a whole stretch of the chain
    /// rather than each node re-sorting for itself.
    pub fn sort_before(&self) -> SortRequirement {
        self.sort_before
    }

    /// Outputs whose last reader is this node, so their buffers may go back to
    /// the pool once it has run (section 4.2).
    ///
    /// Computed here rather than refcounted at runtime, which section 4.2's
    /// single-consumer rule for `dist` is what makes possible. One caveat the
    /// executor must honour: a node that mutates in place re-emits the handle it
    /// was given, and that buffer is still in flight. Releasing it because its
    /// *producer's* last reader has run would free a live buffer -- loudly,
    /// thanks to the pool's generation counter, but wrongly. So the executor
    /// skips any handle the node just emitted; the buffer's remaining life is
    /// covered by the entry for the output it was re-emitted as.
    pub fn releases(&self) -> &[PortSource] {
        &self.releases
    }
}

/// Renders the graph's shape rather than its node objects, which are trait
/// objects and have nothing useful to print.
impl fmt::Debug for CompiledNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledNode")
            .field("path", &self.path.as_str())
            .field("type", &self.node.declaration().type_name)
            .field("inputs", &self.inputs)
            .field("params", &self.params)
            .field("releases", &self.releases)
            .field("sort_before", &self.sort_before)
            .finish()
    }
}

/// A workflow that will run: instantiated nodes in evaluation order, with every
/// edge resolved to an index.
pub struct CompiledGraph {
    nodes: Vec<CompiledNode>,
    limits: Limits,
}

/// What a graph costs to evaluate once, in the units section 5.1 reports.
///
/// Counts per class rather than one number, deliberately. Section 4.4 names
/// forward passes per token as the figure that must be legible before a graph
/// is run, and that one is exact: a `decode` node is a pass and nothing else is.
/// Sorts and copies are the other two readouts section 5.1 asks for. Collapsing
/// all three into the scalar `limits.max_cost_per_request` compares against
/// would need a weight table, and there is no measurement behind one yet.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CostEstimate {
    pub free: u32,
    pub copies: u32,
    pub sorts: u32,
    pub decodes: u32,
}

impl CostEstimate {
    /// Forward passes per evaluation. Section 4.4: "a graph with one lookahead
    /// branch runs at least 2x the forward passes of a plain chain", and this is
    /// what makes that legible before the first token.
    pub fn forward_passes(&self) -> u32 {
        self.decodes
    }

    /// Everything the executor does in one evaluation, across all four
    /// classes.
    ///
    /// Not a node count: a sort the schedule inserted is an operation with no
    /// node behind it, and a node whose sort was elided is a node with one
    /// fewer operation. Those are the two cases the whole sort schedule exists
    /// to create, so the number that counts operations must not be read as
    /// counting nodes.
    pub fn operations(&self) -> u32 {
        self.free + self.copies + self.sorts + self.decodes
    }

    /// The most expensive class present, or `None` for an empty graph. What a
    /// subgraph reports to the graph embedding it.
    pub fn worst(&self) -> Option<CostClass> {
        [
            (self.decodes, CostClass::Decode),
            (self.sorts, CostClass::Sort),
            (self.copies, CostClass::Copy),
            (self.free, CostClass::Free),
        ]
        .into_iter()
        .find(|(count, _)| *count > 0)
        .map(|(_, class)| class)
    }

    fn add(&mut self, class: CostClass) {
        let counter = match class {
            CostClass::Free => &mut self.free,
            CostClass::Copy => &mut self.copies,
            CostClass::Sort => &mut self.sorts,
            CostClass::Decode => &mut self.decodes,
        };
        *counter += 1;
    }
}

impl CompiledGraph {
    /// Nodes in topological order.
    pub fn nodes(&self) -> &[CompiledNode] {
        &self.nodes
    }

    /// The bounds the workflow declared for itself (D15).
    ///
    /// Carried on the graph rather than handed to the executor separately,
    /// because these are authored *with* the workflow and hashed with it: a
    /// graph run under someone else's limits would be a different artifact than
    /// the one whose hash was pinned.
    pub fn limits(&self) -> &Limits {
        &self.limits
    }

    /// What one evaluation of this graph costs.
    ///
    /// Counts *operations*, not nodes, which is why sorts come from the
    /// schedule rather than from anyone's declared class: a sort the executor
    /// elided is not a cost, and one it inserted is, whether or not a node
    /// wanted it.
    pub fn cost(&self) -> CostEstimate {
        let mut estimate = CostEstimate::default();
        for node in &self.nodes {
            estimate.add(node.node().declaration().cost_class);
            if !node.sort_before.is_none() {
                estimate.sorts += 1;
            }
        }
        estimate
    }

    /// Every sort the executor will perform, with the node it runs before.
    /// What section 5.1's meter reads to show where the cost is.
    pub fn sorts(&self) -> impl Iterator<Item = (&CompiledNode, SortRequirement)> {
        self.nodes
            .iter()
            .filter(|node| !node.sort_before.is_none())
            .map(|node| (node, node.sort_before))
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Builds this graph's per-request state table.
    ///
    /// Slot order matches node order, so a node's position here *is* its
    /// [`NodeIndex`](crate::NodeIndex). Constructing the table through this
    /// method rather than by hand is what guarantees that.
    pub fn request_state(&self, seed: u64) -> RequestState {
        let mut state = RequestState::new(seed);
        for compiled in &self.nodes {
            state
                .insert(
                    compiled.path.clone(),
                    &compiled.stream_key,
                    compiled.node.as_ref(),
                )
                .expect("compile assigns each node a distinct instance path");
        }
        state
    }
}

impl fmt::Debug for CompiledGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(&self.nodes).finish()
    }
}

// ------------------------------------------------------------------ loaded

/// A workflow that could be read, together with everything wrong with it.
///
/// Obtainable whenever no *fatal* error occurred, which is the common case even
/// for a graph mid-edit. The node list is real -- built, identified, ready to
/// inspect -- and [`errors`](Self::errors) says why it will not run.
pub struct Loaded {
    nodes: Vec<LoadedNode>,
    wiring: Wiring,
    params: Vec<Vec<ParamPlan>>,
    limits: Limits,
    /// `None` only when a cycle prevented one, which is itself an error.
    order: Option<Vec<usize>>,
    errors: Vec<LoadError>,
}

impl Loaded {
    /// The nodes, in the order the workflow declared them.
    pub fn nodes(&self) -> &[LoadedNode] {
        &self.nodes
    }

    /// Everything preventing this workflow from running. Empty means runnable.
    pub fn errors(&self) -> &[LoadError] {
        &self.errors
    }

    pub fn is_runnable(&self) -> bool {
        self.errors.is_empty()
    }

    /// Schedules the graph, or reports every reason it cannot be.
    pub fn into_runnable(self) -> Result<CompiledGraph, Vec<LoadError>> {
        if !self.errors.is_empty() {
            return Err(self.errors);
        }
        let order = self
            .order
            .expect("an unschedulable graph records a cycle error");
        Ok(assemble(
            self.nodes,
            self.wiring,
            self.params,
            &order,
            self.limits,
        ))
    }
}

impl fmt::Debug for Loaded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Loaded")
            .field("nodes", &self.nodes.len())
            .field("errors", &self.errors)
            .finish()
    }
}

// ----------------------------------------------------------------- entry

/// Reads a workflow that may be embedded as a subgraph.
///
/// Root conformance is *not* checked: section 4.6 makes it a property of the
/// interface, not of the file, and a workflow that fails it is still a
/// perfectly good subgraph.
pub fn load(
    workflow: &Workflow,
    registry: &NodeRegistry,
    resolver: &impl SubgraphResolver,
) -> Result<Loaded, LoadError> {
    load_inner(workflow, registry, resolver, Profile::Embeddable)
}

/// Reads a workflow that will be executed directly, adding section 4.6's root
/// conformance profile to the errors reported.
pub fn load_root(
    workflow: &Workflow,
    registry: &NodeRegistry,
    resolver: &impl SubgraphResolver,
) -> Result<Loaded, LoadError> {
    load_inner(workflow, registry, resolver, Profile::Root)
}

/// [`load`] followed by [`Loaded::into_runnable`], with a fatal error rendered
/// as the single-element list every other failure already is.
pub fn compile(
    workflow: &Workflow,
    registry: &NodeRegistry,
    resolver: &impl SubgraphResolver,
) -> Result<CompiledGraph, Vec<LoadError>> {
    load(workflow, registry, resolver)
        .map_err(|fatal| vec![fatal])?
        .into_runnable()
}

/// [`load_root`] followed by [`Loaded::into_runnable`].
pub fn compile_root(
    workflow: &Workflow,
    registry: &NodeRegistry,
    resolver: &impl SubgraphResolver,
) -> Result<CompiledGraph, Vec<LoadError>> {
    load_root(workflow, registry, resolver)
        .map_err(|fatal| vec![fatal])?
        .into_runnable()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Profile {
    Embeddable,
    Root,
}

fn load_inner(
    workflow: &Workflow,
    registry: &NodeRegistry,
    resolver: &impl SubgraphResolver,
    profile: Profile,
) -> Result<Loaded, LoadError> {
    if workflow.schema_version != sgraph_format::CURRENT_SCHEMA_VERSION {
        return Err(LoadError::SchemaVersion {
            found: workflow.schema_version,
            expected: sgraph_format::CURRENT_SCHEMA_VERSION,
        });
    }

    let mut errors = Vec::new();
    let expansion = expand(workflow, registry, resolver, &mut errors)?;
    let Expansion {
        nodes,
        edges,
        bindings,
        dropped,
    } = expansion;

    let wiring = resolve_edges(&edges, &nodes, &dropped, &mut errors);
    let params = resolve_bindings(workflow, &nodes, &bindings, &wiring, &mut errors);
    let order = schedule(&nodes, &wiring, &mut errors);
    check_stream_keys(&nodes, &mut errors);
    if profile == Profile::Root {
        check_root_conformance(workflow, &nodes, &mut errors);
    }

    debug_assert!(
        !errors.iter().any(LoadError::is_fatal),
        "a fatal error must return immediately rather than join the collected list"
    );
    Ok(Loaded {
        nodes,
        wiring,
        params,
        limits: workflow.limits.clone(),
        order,
        errors,
    })
}

// ------------------------------------------------------------------ edges

/// What an edge terminates at on the consuming node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum SinkKey {
    /// A declared input port, by index.
    Port(usize),
    /// A dynamic parameter, driven per evaluation (section 4.5).
    Param(&'static str),
}

/// Every edge that resolved, keyed so a second edge into one sink is a
/// collision rather than a silent overwrite.
#[derive(Default)]
struct Wiring {
    into: BTreeMap<(usize, SinkKey), PortSource>,
    /// Per (producer node index, output port): the consumers that change the
    /// buffer, and the ones that only read it.
    writers: BTreeMap<(usize, usize), Vec<usize>>,
    readers: BTreeMap<(usize, usize), Vec<usize>>,
}

fn resolve_edges(
    edges: &[FlatEdge],
    built: &[LoadedNode],
    dropped: &HashSet<Endpoint>,
    errors: &mut Vec<LoadError>,
) -> Wiring {
    let mut wiring = Wiring::default();
    // Sinks an edge tried to reach. A port whose edge was rejected is not also
    // reported as unconnected: the author's intent was plain, and the second
    // message would only add noise to the first. Inlining seeds this with the
    // sinks whose feeding boundary was never wired, which it has already
    // reported against the collapsed node.
    let mut attempted: HashSet<(usize, SinkKey)> = HashSet::new();
    for endpoint in dropped {
        if let Ok(sink) = find_sink(&built[endpoint.node], &endpoint.port) {
            attempted.insert((endpoint.node, sink));
        }
    }

    for edge in edges {
        let sink = find_sink(&built[edge.to.node], &edge.to.port);
        let sink = match sink {
            Ok(sink) => {
                attempted.insert((edge.to.node, sink));
                sink
            }
            Err(error) => {
                errors.push(error);
                continue;
            }
        };
        let out_port = match find_output(&built[edge.from.node], &edge.from.port) {
            Ok(port) => port,
            Err(error) => {
                errors.push(error);
                continue;
            }
        };

        let out_spec = &built[edge.from.node].node().ports().outputs()[out_port];
        let compatible = match sink {
            SinkKey::Port(in_port) => {
                let in_spec = &built[edge.to.node].node().ports().inputs()[in_port];
                check_port_compatibility(&edge.from_label, &edge.to_label, out_spec, in_spec)
            }
            SinkKey::Param(param) => {
                check_param_drivable(&edge.from_label, &edge.to_label, param, out_spec)
            }
        };
        if let Err(error) = compatible {
            errors.push(error);
            continue;
        }

        let resolved = PortSource {
            node: edge.from.node,
            port: out_port,
        };
        if wiring.into.insert((edge.to.node, sink), resolved).is_some() {
            errors.push(LoadError::PortDrivenTwice {
                target: edge.to_label.clone(),
            });
            continue;
        }
        let consumers = match sink {
            SinkKey::Port(in_port) => {
                match built[edge.to.node].node().ports().inputs()[in_port].access {
                    PortAccess::Mutates => &mut wiring.writers,
                    PortAccess::Reads => &mut wiring.readers,
                }
            }
            // A parameter reads a scalar; it cannot change a candidate set.
            SinkKey::Param(_) => &mut wiring.readers,
        };
        consumers
            .entry((edge.from.node, out_port))
            .or_default()
            .push(edge.to.node);
    }

    check_every_input_connected(built, &wiring, &attempted, errors);
    check_dist_fan_out(built, &wiring, errors);
    check_delay_inputs(built, errors);
    wiring
}

/// A delay node's inputs must be `scalar` or `bool`.
///
/// The executor supplies zero on the first evaluation, before anything has
/// produced a value to carry forward. That exists for a number and a flag; it
/// does not exist for a candidate set, a field, or a mask.
fn check_delay_inputs(built: &[LoadedNode], errors: &mut Vec<LoadError>) {
    for node in built
        .iter()
        .filter(|n| n.node().declaration().contract.is_delay)
    {
        for port in node.node().ports().inputs() {
            if !matches!(port.kind, SignalKind::Scalar | SignalKind::Bool) {
                errors.push(LoadError::DelayInputNotScalar {
                    id: node.id().to_string(),
                    node_type: node.node().declaration().type_name,
                    port: port.name.to_string(),
                    found: port.kind,
                });
            }
        }
    }
}

fn check_port_compatibility(
    from: &str,
    to: &str,
    out_spec: &PortSpec,
    in_spec: &PortSpec,
) -> Result<(), LoadError> {
    if out_spec.kind != in_spec.kind {
        return Err(LoadError::SignalTypeMismatch {
            from: from.to_string(),
            to: to.to_string(),
            produced: out_spec.kind,
            expected: in_spec.kind,
        });
    }
    // A producer that may emit several tokens cannot feed a port that means
    // "the token". The reverse is fine: exactly one is a legal value wherever
    // any number is accepted.
    if in_spec.arity == Arity::ExactlyOne && out_spec.arity != Arity::ExactlyOne {
        return Err(LoadError::ArityMismatch {
            from: from.to_string(),
            to: to.to_string(),
        });
    }
    Ok(())
}

fn check_param_drivable(
    from: &str,
    to: &str,
    param: &'static str,
    out_spec: &PortSpec,
) -> Result<(), LoadError> {
    if matches!(out_spec.kind, SignalKind::Scalar | SignalKind::Bool) {
        Ok(())
    } else {
        Err(LoadError::ParamNotDrivable {
            from: from.to_string(),
            to: to.to_string(),
            param: param.to_string(),
            produced: out_spec.kind,
        })
    }
}

fn find_output(producer: &LoadedNode, port: &str) -> Result<usize, LoadError> {
    let ports = producer.node().ports();
    ports
        .outputs()
        .iter()
        .position(|spec| spec.name == port)
        .ok_or_else(|| LoadError::UnknownOutputPort {
            id: producer.id().to_string(),
            node_type: producer.node().declaration().type_name,
            port: port.to_string(),
            available: names(ports.outputs().iter().map(|spec| spec.name)),
        })
}

/// Resolves an edge's destination, which is either an input port or a dynamic
/// parameter. Ports are tried first, so a parameter sharing a port's name can
/// never shadow it.
fn find_sink(consumer: &LoadedNode, port: &str) -> Result<SinkKey, LoadError> {
    let ports = consumer.node().ports();
    if let Some(index) = ports.inputs().iter().position(|spec| spec.name == port) {
        return Ok(SinkKey::Port(index));
    }

    let declaration = consumer.node().declaration();
    if let Some(spec) = declaration.param(port).filter(|spec| spec.ty.is_dynamic()) {
        return Ok(SinkKey::Param(spec.name));
    }

    Err(LoadError::UnknownInputPort {
        id: consumer.id().to_string(),
        node_type: declaration.type_name,
        port: port.to_string(),
        available: names(
            ports
                .inputs()
                .iter()
                .map(|spec| spec.name)
                .chain(declaration.dynamic_params().map(|spec| spec.name)),
        ),
    })
}

fn check_every_input_connected(
    built: &[LoadedNode],
    wiring: &Wiring,
    attempted: &HashSet<(usize, SinkKey)>,
    errors: &mut Vec<LoadError>,
) {
    for (index, b) in built.iter().enumerate() {
        for (port, spec) in b.node().ports().inputs().iter().enumerate() {
            let key = (index, SinkKey::Port(port));
            if !wiring.into.contains_key(&key) && !attempted.contains(&key) {
                errors.push(LoadError::PortNotConnected {
                    target: format!("{}.{}", b.id(), spec.name),
                });
            }
        }
    }
}

/// Section 4.2: a `dist` may only fan out through an explicit `Split`.
///
/// The rule is justified in the PRD on UX grounds -- make the copy cost
/// visible -- and it is also what makes pool liveness decidable, since every
/// dist handle then has exactly one consumer.
fn check_dist_fan_out(built: &[LoadedNode], wiring: &Wiring, errors: &mut Vec<LoadError>) {
    for (&(node, port), writers) in &wiring.writers {
        let spec = &built[node].node().ports().outputs()[port];
        if spec.kind == SignalKind::Dist && writers.len() > 1 {
            errors.push(LoadError::ImplicitDistFanOut {
                port: format!("{}.{}", built[node].id(), spec.name),
                consumers: writers.len(),
            });
        }
    }
}

fn names<'a>(iter: impl Iterator<Item = &'a str>) -> String {
    let collected: Vec<&str> = iter.collect();
    if collected.is_empty() {
        "(none)".to_string()
    } else {
        collected.join(", ")
    }
}

// -------------------------------------------------------------- bindings

/// Decides where every dynamic parameter gets its value, and reports every
/// binding that cannot be honoured.
///
/// Section 4.5's precedence lives here: a connected edge outranks an argument,
/// which outranks a literal, and a parameter nothing binds takes its declared
/// default. Resolving it in one place is what stops a node reading the wrong
/// source, and what lets the Canvas show a resolution mode on the node face
/// without recomputing the rule.
fn resolve_bindings(
    root: &Workflow,
    built: &[LoadedNode],
    bindings: &[BTreeMap<String, ScopedBinding>],
    wiring: &Wiring,
    errors: &mut Vec<LoadError>,
) -> Vec<Vec<ParamPlan>> {
    let mut plans = Vec::with_capacity(built.len());

    for (index, node) in built.iter().enumerate() {
        let declaration = node.node().declaration();
        let written = &bindings[index];

        let mut plan = Vec::new();
        for spec in declaration.dynamic_params() {
            let binding = if let Some(source) = wiring.into.get(&(index, SinkKey::Param(spec.name)))
            {
                // Highest precedence. A literal or argument written alongside is
                // not an error; section 4.5 says the signal simply wins.
                ParamBinding::Edge(*source)
            } else {
                match written.get(spec.name) {
                    Some(ScopedBinding::Argument(argument)) => {
                        match check_argument(root, spec, argument) {
                            Ok(()) => ParamBinding::Argument(argument.clone()),
                            Err(source) => {
                                errors.push(LoadError::Binding {
                                    id: node.id().to_string(),
                                    param: spec.name.to_string(),
                                    source,
                                });
                                ParamBinding::Literal(default_of(spec))
                            }
                        }
                    }
                    Some(ScopedBinding::Literal(value)) => match spec.narrow(value) {
                        Ok(NarrowedLiteral::Number(number)) => ParamBinding::Literal(number),
                        Ok(
                            NarrowedLiteral::Variant(_)
                            | NarrowedLiteral::Reference(..)
                            | NarrowedLiteral::Map(_),
                        ) => {
                            unreachable!("a dynamic parameter narrows to a number")
                        }
                        Err(source) => {
                            errors.push(LoadError::Binding {
                                id: node.id().to_string(),
                                param: spec.name.to_string(),
                                source,
                            });
                            ParamBinding::Literal(default_of(spec))
                        }
                    },
                    None => ParamBinding::Literal(default_of(spec)),
                }
            };
            plan.push(ParamPlan {
                param: spec.name,
                binding,
            });
        }
        plans.push(plan);
    }

    plans
}

fn default_of(spec: &ParamSpec) -> f64 {
    spec.ty
        .default_value()
        .expect("a dynamic parameter has a numeric default")
}

/// Static range containment across a binding (section 4.6).
///
/// Binding an argument that ranges wider than the parameter accepts fails at
/// load, not at the request that happens to exceed it. Where either side
/// declares no range there is nothing to prove statically, and the per-request
/// check still catches a bad value.
fn check_argument(root: &Workflow, spec: &ParamSpec, argument: &str) -> Result<(), BindingError> {
    let Some(declared) = root.find_argument(argument) else {
        let mut names: Vec<&str> = root.arguments.iter().map(|a| a.name.as_str()).collect();
        names.sort_unstable();
        return Err(BindingError::UnknownArgument {
            argument: argument.to_string(),
            declared: if names.is_empty() {
                "(none)".to_string()
            } else {
                names.join(", ")
            },
        });
    };

    let (Some(argument_range), Some(param_range)) = (declared.range, spec.range()) else {
        return Ok(());
    };
    if argument_range.is_contained_by(&param_range) {
        Ok(())
    } else {
        Err(BindingError::RangeNotContained {
            argument: argument.to_string(),
            argument_min: argument_range.min,
            argument_max: argument_range.max,
            param_min: param_range.min,
            param_max: param_range.max,
        })
    }
}

// --------------------------------------------------------------- schedule

/// Topological order, or `None` plus one error per cycle found.
fn schedule(
    built: &[LoadedNode],
    wiring: &Wiring,
    errors: &mut Vec<LoadError>,
) -> Option<Vec<usize>> {
    let mut graph: DiGraph<usize, ()> = DiGraph::new();
    let indices: Vec<PetIndex> = (0..built.len())
        .map(|index| graph.add_node(index))
        .collect();
    for (&(consumer, _), source) in &wiring.into {
        // A delay node computes its outputs from state, so its inputs say
        // nothing about order. The value they carry reaches it on the *next*
        // evaluation -- the token loop is the executor's, and this is where
        // that shows up in the schedule.
        if built[consumer].node().declaration().contract.is_delay {
            continue;
        }
        graph.add_edge(indices[source.node], indices[consumer], ());
    }

    // A reader shares a buffer with the one node allowed to change it, so it
    // has to run first or it observes the change. Ordering them here makes that
    // a property of the schedule rather than a rule the executor could break.
    // If some other path already forces the writer first, the resulting cycle is
    // the honest answer: the graph asks for both orders at once, and quietly
    // picking one would make the reading depend on how a tie was broken.
    for (port, readers) in &wiring.readers {
        let Some(writers) = wiring.writers.get(port) else {
            continue;
        };
        for writer in writers {
            for reader in readers.iter().filter(|reader| *reader != writer) {
                graph.add_edge(indices[*reader], indices[*writer], ());
            }
        }
    }

    // Tarjan rather than toposort's own error, for two reasons: a strongly
    // connected component names every node in the loop, where "there is a cycle
    // at node X" does not locate one in a graph of any size; and it finds every
    // independent cycle in one pass rather than only the first.
    let mut cyclic = false;
    for component in tarjan_scc(&graph) {
        let is_cycle = component.len() > 1
            || component
                .first()
                .is_some_and(|&node| graph.find_edge(node, node).is_some());
        if is_cycle {
            cyclic = true;
            let mut cycle: Vec<String> = component
                .iter()
                .map(|&node| built[graph[node]].id().to_string())
                .collect();
            cycle.reverse();
            if let Some(first) = cycle.first().cloned() {
                cycle.push(first);
            }
            errors.push(LoadError::Cycle { cycle });
        }
    }
    if cyclic {
        return None;
    }

    let order = petgraph::algo::toposort(&graph, None)
        .expect("acyclicity was just established by the component walk above");
    Some(order.into_iter().map(|node| graph[node]).collect())
}

// ------------------------------------------------------------- stream keys

/// Every stochastic node must draw from a distinct stream (section 4.6).
///
/// This is the one check that covers every way two nodes could share
/// randomness: a duplicated subgraph instance whose copy was never salted, two
/// nodes minted with the same uid, or two nodes falling back to the same id.
/// Gated on `is_stochastic`, so duplicating a deterministic subgraph raises
/// nothing.
fn check_stream_keys(built: &[LoadedNode], errors: &mut Vec<LoadError>) {
    let mut seen: HashMap<&StreamKey, &str> = HashMap::new();
    for b in built
        .iter()
        .filter(|b| b.node().declaration().contract.is_stochastic)
    {
        // Every later collision is reported against the first claimant, so N
        // copies give N-1 errors rather than one per pair.
        if let Some(first) = seen.insert(b.stream_key(), b.id()) {
            errors.push(LoadError::StreamKeyCollision {
                first: first.to_string(),
                second: b.id().to_string(),
            });
        }
    }
}

// -------------------------------------------------------- root conformance

/// Capability names a workflow may require of a model (section 6.3).
///
/// A closed set, so a typo is a load error rather than a requirement silently
/// satisfied by nothing.
pub const KNOWN_CAPABILITIES: &[&str] = &["scratch_sequences"];

/// Checks a workflow's `constraints` against what the loaded model can do
/// (section 6.3).
///
/// Separate from [`load`] because it asks a different question. Loading is
/// about whether the workflow is coherent; this is about whether *this* model
/// can run it, and the same file may pass against one model and fail against
/// another. Section 6.3's requirement is that it fails here rather than "at
/// token 200 with a garbled generation".
pub fn check_capabilities(workflow: &Workflow, capabilities: &Capabilities) -> Vec<LoadError> {
    let mut errors = Vec::new();
    let constraints = &workflow.constraints;

    if let Some(required) = &constraints.vocab_fingerprint {
        if *required != capabilities.vocab_fingerprint {
            errors.push(LoadError::VocabMismatch {
                required: required.clone(),
                model: capabilities.vocab_fingerprint.clone(),
            });
        }
    }

    for name in &constraints.capabilities {
        if !KNOWN_CAPABILITIES.contains(&name.as_str()) {
            errors.push(LoadError::UnknownCapability {
                name: name.clone(),
                known: KNOWN_CAPABILITIES.join(", "),
            });
            continue;
        }
        let provided = match name.as_str() {
            "scratch_sequences" => capabilities.supports_scratch_sequences,
            _ => unreachable!("checked against the known set above"),
        };
        if !provided {
            errors.push(LoadError::CapabilityMissing { name: name.clone() });
        }
    }

    // A depth of zero asks for nothing, so a model without scratch sequences
    // runs a plain chain perfectly well.
    if constraints.max_lookahead > capabilities.scratch_slots() {
        errors.push(LoadError::LookaheadExceedsSequences {
            required: constraints.max_lookahead,
            available: capabilities.scratch_slots(),
        });
    }

    errors
}

/// The root conformance profile of section 4.6, clause by clause.
///
/// Clauses are independent where they can be: a workflow may be told at once
/// that it declares inputs *and* has no source. The output type is the one
/// dependent case, since there is nothing to type-check unless there is exactly
/// one output.
fn check_root_conformance(workflow: &Workflow, built: &[LoadedNode], errors: &mut Vec<LoadError>) {
    if !workflow.inputs.is_empty() {
        errors.push(LoadError::RootHasInputs {
            count: workflow.inputs.len(),
        });
    }

    match workflow.outputs.as_slice() {
        [output] if output.signal.kind != SignalKind::TokenSeq => {
            errors.push(LoadError::RootOutputType {
                name: output.name.clone(),
                found: output.signal.kind,
            });
        }
        [_] => {}
        outputs => errors.push(LoadError::RootOutputCount {
            count: outputs.len(),
        }),
    }

    let has_source = built
        .iter()
        .any(|b| b.node().declaration().role == NodeRole::LogitsSource);
    if !has_source {
        errors.push(LoadError::RootHasNoSource);
    }
}

// --------------------------------------------------------------- assemble

/// Permutes into evaluation order and rewrites every index to match.
fn assemble(
    built: Vec<LoadedNode>,
    wiring: Wiring,
    params: Vec<Vec<ParamPlan>>,
    order: &[usize],
    limits: Limits,
) -> CompiledGraph {
    let mut rank = vec![0usize; built.len()];
    for (position, &original) in order.iter().enumerate() {
        rank[original] = position;
    }

    // A placeholder is safe only because every input port is known to be
    // connected by now: an unconnected one is an error, and an errored load
    // never reaches here.
    let placeholder = PortSource { node: 0, port: 0 };
    let mut inputs: Vec<Vec<PortSource>> = built
        .iter()
        .map(|b| vec![placeholder; b.node.ports().inputs().len()])
        .collect();

    for ((consumer, sink), source) in wiring.into {
        let rewritten = PortSource {
            node: rank[source.node],
            port: source.port,
        };
        if let SinkKey::Port(port) = sink {
            inputs[consumer][port] = rewritten;
        }
    }

    // Edge-driven plans still hold pre-permutation indices, so rewrite them the
    // same way the ports were.
    let mut params = params;
    for plan in params.iter_mut().flatten() {
        if let ParamBinding::Edge(source) = &mut plan.binding {
            *source = PortSource {
                node: rank[source.node],
                port: source.port,
            };
        }
    }

    let mut pending: Vec<Option<CompiledNode>> = built
        .into_iter()
        .zip(inputs)
        .zip(params)
        .map(|((b, inputs), params)| {
            Some(CompiledNode {
                path: b.path,
                stream_key: b.stream_key,
                node: b.node,
                inputs,
                params,
                releases: Vec::new(),
                sort_before: SortRequirement::None,
            })
        })
        .collect();

    let mut nodes: Vec<CompiledNode> = order
        .iter()
        .map(|&original| {
            pending[original]
                .take()
                .expect("each index appears exactly once in a topo order")
        })
        .collect();

    assign_releases(&mut nodes);
    assign_sorts(&mut nodes);

    debug_assert!(
        nodes.iter().enumerate().all(|(position, node)| {
            // A delay node reads the previous evaluation, so its sources are
            // deliberately unordered with respect to it.
            node.node().declaration().contract.is_delay
                || (node.inputs.iter().all(|source| source.node < position)
                    && node.params.iter().all(|plan| match &plan.binding {
                        ParamBinding::Edge(source) => source.node < position,
                        _ => true,
                    }))
        }),
        "every source must be produced earlier in evaluation order"
    );

    CompiledGraph { nodes, limits }
}

/// Records, against each node, the outputs whose last reader it is.
///
/// An output nothing reads is released by its own producer, so a buffer never
/// outlives the evaluation that made it even when a branch goes nowhere.
fn assign_releases(nodes: &mut [CompiledNode]) {
    let mut last_reader: Vec<Vec<usize>> = nodes
        .iter()
        .map(|node| vec![usize::MAX; node.node().ports().outputs().len()])
        .collect();

    for (index, node) in nodes.iter().enumerate() {
        // A delay node reads the previous evaluation's value, so it does not
        // keep this evaluation's buffer alive.
        if node.node().declaration().contract.is_delay {
            continue;
        }
        let driven = node.params.iter().filter_map(|plan| match &plan.binding {
            ParamBinding::Edge(source) => Some(source),
            _ => None,
        });
        for source in node.inputs.iter().chain(driven) {
            let reader = &mut last_reader[source.node][source.port];
            *reader = if *reader == usize::MAX {
                index
            } else {
                (*reader).max(index)
            };
        }
    }

    for (producer, ports) in last_reader.into_iter().enumerate() {
        for (port, reader) in ports.into_iter().enumerate() {
            let at = if reader == usize::MAX {
                producer
            } else {
                reader
            };
            nodes[at].releases.push(PortSource {
                node: producer,
                port,
            });
        }
    }
}

/// Decides where the executor sorts, and how much (section 6.5).
///
/// Two passes over the evaluation order.
///
/// **Backwards, to size.** A node's demand is its own requirement merged with
/// whatever its successor demands, but only while the order survives: a node
/// that does not preserve sorting is where the chain stops, because nothing it
/// emits is ordered anyway. This is what section 6.5 means by sizing a partial
/// sort to the largest downstream `min_keep` -- one sort of 100 rather than a
/// sort of 40 followed by another of 100.
///
/// Section 4.2's rule that a `dist` has exactly one consumer is what makes the
/// walk well-defined: the dist path is a chain per branch, so "its successor"
/// is a single node rather than a set.
///
/// **Forwards, to elide.** Track what each set actually guarantees and insert a
/// sort only where the guarantee falls short. A node with no candidate input
/// guarantees nothing, so a source's output starts unordered.
fn assign_sorts(nodes: &mut [CompiledNode]) {
    // Which node consumes each node's dist output, if any.
    let mut consumer: Vec<Option<usize>> = vec![None; nodes.len()];
    for (index, node) in nodes.iter().enumerate() {
        for source in node.inputs.iter() {
            if dist_port(nodes, source.node, source.port) {
                consumer[source.node] = Some(index);
            }
        }
    }

    let mut demand: Vec<SortRequirement> = vec![SortRequirement::None; nodes.len()];
    for index in (0..nodes.len()).rev() {
        let own = effective_sort(&nodes[index]);
        let inherited = match consumer[index] {
            Some(next) if nodes[index].node().declaration().contract.preserves_sorting => {
                demand[next]
            }
            _ => SortRequirement::None,
        };
        demand[index] = own.merge(inherited);
    }

    let mut guarantee: Vec<SortRequirement> = vec![SortRequirement::None; nodes.len()];
    for index in 0..nodes.len() {
        let contract = nodes[index].node().declaration().contract;

        // What this node receives: the weakest guarantee across its candidate
        // inputs, and nothing at all if it has none.
        let mut incoming: Option<SortRequirement> = None;
        for source in nodes[index].inputs.iter() {
            if !dist_port(nodes, source.node, source.port) {
                continue;
            }
            let from = guarantee[source.node];
            incoming = Some(match incoming {
                Some(current) if current.satisfies(from) => from,
                Some(current) => current,
                None => from,
            });
        }
        let incoming = incoming.unwrap_or(SortRequirement::None);

        // Insert at the node that actually requires order, not at the first
        // one the demand reached. A sort placed earlier is correct but wasteful:
        // a gate in between may have thrown most of the set away, and sorting
        // what survives is cheaper than sorting what did not.
        let own = effective_sort(&nodes[index]);
        let sort_before = if incoming.satisfies(own) {
            SortRequirement::None
        } else {
            demand[index]
        };
        nodes[index].sort_before = sort_before;

        let established = if sort_before.is_none() {
            incoming
        } else {
            sort_before
        };
        guarantee[index] = if contract.preserves_sorting && !established.is_none() {
            established
        } else {
            SortRequirement::None
        };
    }
}

/// What this node actually needs, given how its sizing parameter was bound.
///
/// A declared size is an upper bound. Where a literal pins the value the load
/// knows it exactly, so `Top-K` at 40 asks for 40 rather than for its range
/// maximum. Anything else -- an argument, an edge -- is not known until the
/// request or the token, and the bound stands.
fn effective_sort(node: &CompiledNode) -> SortRequirement {
    let contract = node.node().declaration().contract;
    let Some(param) = contract.sort_param else {
        return contract.sort;
    };
    let Some(ParamBinding::Literal(value)) = node.param(param).map(|plan| &plan.binding) else {
        return contract.sort;
    };

    let asked = (*value).max(0.0) as usize;
    match contract.sort {
        // Never widened past the declared bound: the parameter was range
        // checked at load, so this only guards against a declaration whose
        // bound and range disagree.
        SortRequirement::Top(bound) => SortRequirement::Top(asked.min(bound)),
        SortRequirement::Bottom(bound) => SortRequirement::Bottom(asked.min(bound)),
        other => other,
    }
}

fn dist_port(nodes: &[CompiledNode], node: usize, port: usize) -> bool {
    nodes[node].node().ports().outputs()[port].kind == SignalKind::Dist
}
