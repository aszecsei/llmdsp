//! Load-time validation and scheduling (sections 4.6, 6.5).
//!
//! Turns a [`Workflow`] -- a document that parsed -- into a [`CompiledGraph`],
//! which is a graph that will run. Everything section 5.1's validation surface
//! renders and section 6.1's `/v1/workflows/validate` returns comes from here,
//! so a rejection names the clause it failed rather than reporting that
//! something was wrong.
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
//! # What is not here yet
//!
//! Subgraph inlining. A `subgraph` node is currently rejected; resolving a
//! child by content hash, composing instance paths and stream keys through it,
//! binding arguments across the boundary with range containment, and
//! inheriting constraints (D10) are the next piece of step 4. Everything below
//! is written so that inlining produces the same flat node list this does,
//! rather than a second execution path.

use std::collections::{BTreeMap, HashMap};

use petgraph::algo::tarjan_scc;
use petgraph::graph::{DiGraph, NodeIndex as PetIndex};
use sgraph_format::{Arity, NodeBody, SignalKind, Workflow};

use crate::node::{Node, NodeRole};
use crate::params::ParamType;
use crate::path::{InstancePath, PathError};
use crate::registry::{BuildError, NodeConfig, NodeRegistry};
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
    #[error("workflow declares schema_version {found}, but this runtime speaks version {expected}")]
    SchemaVersion { found: u32, expected: u32 },

    #[error("node id {id:?} is not usable as an instance path segment: {source}")]
    NodeId {
        id: String,
        #[source]
        source: PathError,
    },

    #[error("two nodes share the id {id:?}; ids address nodes in every edge, so one would shadow the other")]
    DuplicateNodeId { id: String },

    #[error("node {id:?}: {source}")]
    Build {
        id: String,
        #[source]
        source: BuildError,
    },

    #[error(
        "node {id:?} embeds a subgraph, which this runtime cannot yet inline. Subgraph \
         resolution is the next piece of load-time work; a flat workflow loads today."
    )]
    SubgraphNotInlined { id: String },

    #[error("edge refers to node {id:?}, which this workflow does not declare")]
    UnknownEdgeNode { id: String },

    #[error("node {id:?} ({node_type}) has no output port named {port:?}; it has: {available}")]
    UnknownOutputPort { id: String, node_type: &'static str, port: String, available: String },

    #[error(
        "node {id:?} ({node_type}) has no input port or drivable parameter named {port:?}; \
         it has: {available}"
    )]
    UnknownInputPort { id: String, node_type: &'static str, port: String, available: String },

    #[error(
        "edge {from} -> {to} carries a {produced:?} into a port declared {expected:?}; \
         signal types are checked at load so a mismatch cannot reach a node"
    )]
    SignalTypeMismatch { from: String, to: String, produced: SignalKind, expected: SignalKind },

    #[error(
        "edge {from} -> {to} may deliver several tokens, but that port means \"the token\" \
         and declares exactly_one"
    )]
    ArityMismatch { from: String, to: String },

    #[error(
        "edge {from} -> {to} drives parameter {param:?} with a {produced:?}; only scalar and \
         bool signals can drive a parameter (section 4.5)"
    )]
    ParamNotDrivable { from: String, to: String, param: String, produced: SignalKind },

    #[error("{target} is fed by more than one edge; every port carries exactly one value (D11)")]
    PortDrivenTwice { target: String },

    #[error(
        "input port {target} is not connected. Every edge carries a value on every evaluation \
         (D11), so there is no such thing as an unconnected input."
    )]
    PortNotConnected { target: String },

    #[error(
        "output port {port} feeds {consumers} consumers, but a dist may only fan out through \
         an explicit Split (section 4.2), which is what makes the copy cost visible"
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

    // ------------------------------------------------ root conformance
    #[error(
        "not root-conforming: a root workflow declares no inputs, because it obtains \
         distributions from Logits sources bound to contexts rather than from a caller. \
         This one declares {count}."
    )]
    RootHasInputs { count: usize },

    #[error("not root-conforming: a root workflow declares exactly one output, and this one declares {count}")]
    RootOutputCount { count: usize },

    #[error("not root-conforming: a root workflow's single output is a token_seq, and {name:?} is a {found:?}")]
    RootOutputType { name: String, found: SignalKind },

    #[error("not root-conforming: a root workflow contains at least one Logits source, and this one contains none")]
    RootHasNoSource,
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

/// A dynamic parameter driven by a connected edge, which outranks any argument
/// or literal binding (section 4.5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamSource {
    pub param: &'static str,
    pub source: PortSource,
}

pub struct CompiledNode {
    path: InstancePath,
    stream_key: StreamKey,
    node: Box<dyn Node>,
    inputs: Vec<PortSource>,
    param_sources: Vec<ParamSource>,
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

    pub fn param_sources(&self) -> &[ParamSource] {
        &self.param_sources
    }
}

/// Renders the graph's shape rather than its node objects, which are trait
/// objects and have nothing useful to print.
impl std::fmt::Debug for CompiledNode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledNode")
            .field("path", &self.path.as_str())
            .field("type", &self.node.declaration().type_name)
            .field("inputs", &self.inputs)
            .field("param_sources", &self.param_sources)
            .finish()
    }
}

/// A workflow that will run: instantiated nodes in evaluation order, with every
/// edge resolved to an index.
pub struct CompiledGraph {
    nodes: Vec<CompiledNode>,
}

impl std::fmt::Debug for CompiledGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(&self.nodes).finish()
    }
}

impl CompiledGraph {
    /// Nodes in topological order.
    pub fn nodes(&self) -> &[CompiledNode] {
        &self.nodes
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
                .insert(compiled.path.clone(), &compiled.stream_key, compiled.node.as_ref())
                .expect("compile assigns each node a distinct instance path");
        }
        state
    }
}

// ----------------------------------------------------------------- compile

/// Validates and schedules a workflow that may be embedded as a subgraph.
///
/// Root conformance is *not* checked: section 4.6 makes it a property of the
/// interface, not of the file, and a workflow that fails it is still a
/// perfectly good subgraph.
pub fn compile(workflow: &Workflow, registry: &NodeRegistry) -> Result<CompiledGraph, LoadError> {
    if workflow.schema_version != sgraph_format::CURRENT_SCHEMA_VERSION {
        return Err(LoadError::SchemaVersion {
            found: workflow.schema_version,
            expected: sgraph_format::CURRENT_SCHEMA_VERSION,
        });
    }

    let built = instantiate(workflow, registry)?;
    let wiring = resolve_edges(workflow, &built)?;
    let order = schedule(&built, &wiring)?;
    check_stream_keys(&built)?;

    Ok(assemble(built, wiring, &order))
}

/// Validates and schedules a workflow that will be executed directly.
///
/// Runs [`compile`] and then the root conformance profile (section 4.6),
/// reporting the specific clause that failed.
pub fn compile_root(
    workflow: &Workflow,
    registry: &NodeRegistry,
) -> Result<CompiledGraph, LoadError> {
    let graph = compile(workflow, registry)?;
    check_root_conformance(workflow, &graph)?;
    Ok(graph)
}

/// The root conformance profile of section 4.6, clause by clause.
pub fn check_root_conformance(
    workflow: &Workflow,
    graph: &CompiledGraph,
) -> Result<(), LoadError> {
    if !workflow.inputs.is_empty() {
        return Err(LoadError::RootHasInputs { count: workflow.inputs.len() });
    }

    let [output] = workflow.outputs.as_slice() else {
        return Err(LoadError::RootOutputCount { count: workflow.outputs.len() });
    };
    if output.signal.kind != SignalKind::TokenSeq {
        return Err(LoadError::RootOutputType {
            name: output.name.clone(),
            found: output.signal.kind,
        });
    }

    let has_source = graph
        .nodes
        .iter()
        .any(|compiled| compiled.node.declaration().role == NodeRole::LogitsSource);
    if !has_source {
        return Err(LoadError::RootHasNoSource);
    }

    Ok(())
}

// ------------------------------------------------------------ instantiate

/// One node, built, before edges are resolved or order is decided.
struct Built {
    id: String,
    path: InstancePath,
    stream_key: StreamKey,
    node: Box<dyn Node>,
}

fn instantiate(workflow: &Workflow, registry: &NodeRegistry) -> Result<Vec<Built>, LoadError> {
    let mut built: Vec<Built> = Vec::with_capacity(workflow.nodes.len());
    let mut seen: HashMap<&str, ()> = HashMap::new();

    for instance in &workflow.nodes {
        if seen.insert(instance.id.as_str(), ()).is_some() {
            return Err(LoadError::DuplicateNodeId { id: instance.id.clone() });
        }

        let node_type = match &instance.body {
            NodeBody::Type { node_type } => node_type,
            NodeBody::Subgraph { .. } => {
                return Err(LoadError::SubgraphNotInlined { id: instance.id.clone() });
            }
        };

        let path = InstancePath::root(&instance.id)
            .map_err(|source| LoadError::NodeId { id: instance.id.clone(), source })?;

        let declaration = registry
            .get(node_type)
            .map_err(|source| LoadError::Build { id: instance.id.clone(), source })?;
        let config = NodeConfig::new(declaration, &path);
        let node = registry
            .instantiate(&config)
            .map_err(|source| LoadError::Build { id: instance.id.clone(), source })?;

        built.push(Built {
            id: instance.id.clone(),
            stream_key: StreamKey::unsalted(instance.identity()),
            path,
            node,
        });
    }

    Ok(built)
}

// ------------------------------------------------------------------ edges

/// What an edge terminates at on the consuming node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sink {
    /// A declared input port, by index.
    Port(usize),
    /// A dynamic parameter, driven per evaluation (section 4.5).
    Param(&'static str),
}

/// Every edge, resolved to indices and checked.
struct Wiring {
    /// Keyed by (consumer node index, sink), so a second edge into one sink is
    /// a collision rather than a silent overwrite.
    into: BTreeMap<(usize, SinkKey), PortSource>,
    /// Outgoing edge count per (producer node index, output port).
    fan_out: BTreeMap<(usize, usize), usize>,
}

/// `Sink` ordered for use as a map key. `&'static str` orders by content, which
/// is what we want for a stable diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SinkKey {
    Port(usize),
    Param(&'static str),
}

impl From<Sink> for SinkKey {
    fn from(sink: Sink) -> Self {
        match sink {
            Sink::Port(index) => SinkKey::Port(index),
            Sink::Param(name) => SinkKey::Param(name),
        }
    }
}

fn resolve_edges(workflow: &Workflow, built: &[Built]) -> Result<Wiring, LoadError> {
    let index_of: HashMap<&str, usize> =
        built.iter().enumerate().map(|(index, b)| (b.id.as_str(), index)).collect();

    let mut wiring = Wiring { into: BTreeMap::new(), fan_out: BTreeMap::new() };

    for edge in &workflow.edges {
        let from_index = *index_of
            .get(edge.from.node.as_str())
            .ok_or_else(|| LoadError::UnknownEdgeNode { id: edge.from.node.clone() })?;
        let to_index = *index_of
            .get(edge.to.node.as_str())
            .ok_or_else(|| LoadError::UnknownEdgeNode { id: edge.to.node.clone() })?;

        let producer = &built[from_index];
        let consumer = &built[to_index];

        let (out_port, out_spec) = find_output(producer, &edge.from.port)?;
        let sink = find_sink(consumer, &edge.to.port)?;

        let from = format!("{}.{}", edge.from.node, edge.from.port);
        let to = format!("{}.{}", edge.to.node, edge.to.port);

        match sink {
            Sink::Port(in_port) => {
                let in_spec = &consumer.node.ports().inputs()[in_port];
                if out_spec.kind != in_spec.kind {
                    return Err(LoadError::SignalTypeMismatch {
                        from,
                        to,
                        produced: out_spec.kind,
                        expected: in_spec.kind,
                    });
                }
                // A producer that may emit several tokens cannot feed a port
                // that means "the token". The reverse is fine: exactly one is
                // a legal value wherever any number is accepted.
                if in_spec.arity == Arity::ExactlyOne && out_spec.arity != Arity::ExactlyOne {
                    return Err(LoadError::ArityMismatch { from, to });
                }
            }
            Sink::Param(param) => {
                if !matches!(out_spec.kind, SignalKind::Scalar | SignalKind::Bool) {
                    return Err(LoadError::ParamNotDrivable {
                        from,
                        to,
                        param: param.to_string(),
                        produced: out_spec.kind,
                    });
                }
            }
        }

        let source = PortSource { node: from_index, port: out_port };
        if wiring.into.insert((to_index, sink.into()), source).is_some() {
            return Err(LoadError::PortDrivenTwice { target: to });
        }
        *wiring.fan_out.entry((from_index, out_port)).or_insert(0) += 1;
    }

    check_every_input_connected(built, &wiring)?;
    check_dist_fan_out(built, &wiring)?;
    Ok(wiring)
}

fn find_output<'a>(
    producer: &'a Built,
    port: &str,
) -> Result<(usize, &'a crate::node::PortSpec), LoadError> {
    let ports = producer.node.ports();
    ports
        .outputs()
        .iter()
        .position(|spec| spec.name == port)
        .map(|index| (index, &ports.outputs()[index]))
        .ok_or_else(|| LoadError::UnknownOutputPort {
            id: producer.id.clone(),
            node_type: producer.node.declaration().type_name,
            port: port.to_string(),
            available: names(ports.outputs().iter().map(|spec| spec.name)),
        })
}

/// Resolves an edge's destination, which is either an input port or a dynamic
/// parameter. Ports are tried first, so a parameter sharing a port's name can
/// never shadow it.
fn find_sink(consumer: &Built, port: &str) -> Result<Sink, LoadError> {
    let ports = consumer.node.ports();
    if let Some(index) = ports.inputs().iter().position(|spec| spec.name == port) {
        return Ok(Sink::Port(index));
    }

    let declaration = consumer.node.declaration();
    if let Some(spec) = declaration.param(port).filter(|spec| spec.ty.is_dynamic()) {
        return Ok(Sink::Param(spec.name));
    }

    let available = names(
        ports
            .inputs()
            .iter()
            .map(|spec| spec.name)
            .chain(declaration.dynamic_params().map(|spec| spec.name)),
    );
    Err(LoadError::UnknownInputPort {
        id: consumer.id.clone(),
        node_type: declaration.type_name,
        port: port.to_string(),
        available,
    })
}

fn check_every_input_connected(built: &[Built], wiring: &Wiring) -> Result<(), LoadError> {
    for (index, b) in built.iter().enumerate() {
        for (port, spec) in b.node.ports().inputs().iter().enumerate() {
            if !wiring.into.contains_key(&(index, SinkKey::Port(port))) {
                return Err(LoadError::PortNotConnected {
                    target: format!("{}.{}", b.id, spec.name),
                });
            }
        }
    }
    Ok(())
}

/// Section 4.2: a `dist` may only fan out through an explicit `Split`.
///
/// The rule is justified in the PRD on UX grounds -- make the copy cost
/// visible -- and it is also what makes pool liveness decidable, since every
/// dist handle then has exactly one consumer.
fn check_dist_fan_out(built: &[Built], wiring: &Wiring) -> Result<(), LoadError> {
    for (&(node, port), &consumers) in &wiring.fan_out {
        let spec = &built[node].node.ports().outputs()[port];
        if spec.kind == SignalKind::Dist && consumers > 1 {
            return Err(LoadError::ImplicitDistFanOut {
                port: format!("{}.{}", built[node].id, spec.name),
                consumers,
            });
        }
    }
    Ok(())
}

fn names<'a>(iter: impl Iterator<Item = &'a str>) -> String {
    let collected: Vec<&str> = iter.collect();
    if collected.is_empty() { "(none)".to_string() } else { collected.join(", ") }
}

// --------------------------------------------------------------- schedule

/// Topological order, or the cycle that prevents one.
fn schedule(built: &[Built], wiring: &Wiring) -> Result<Vec<usize>, LoadError> {
    let mut graph: DiGraph<usize, ()> = DiGraph::new();
    let indices: Vec<PetIndex> = (0..built.len()).map(|index| graph.add_node(index)).collect();
    for (&(consumer, _), source) in &wiring.into {
        graph.add_edge(indices[source.node], indices[consumer], ());
    }

    // Tarjan rather than toposort's own error, because a strongly connected
    // component names every node in the loop. "There is a cycle at node X" is
    // not enough to find it in a graph of any size.
    for component in tarjan_scc(&graph) {
        let is_cycle = component.len() > 1
            || component
                .first()
                .is_some_and(|&node| graph.find_edge(node, node).is_some());
        if is_cycle {
            let mut cycle: Vec<String> =
                component.iter().map(|&node| built[graph[node]].id.clone()).collect();
            cycle.reverse();
            if let Some(first) = cycle.first().cloned() {
                cycle.push(first);
            }
            return Err(LoadError::Cycle { cycle });
        }
    }

    let order = petgraph::algo::toposort(&graph, None)
        .expect("acyclicity was just established by the component walk above");
    Ok(order.into_iter().map(|node| graph[node]).collect())
}

// -------------------------------------------------------------- stream keys

/// Every stochastic node must draw from a distinct stream (section 4.6).
///
/// This is the one check that covers every way two nodes could share
/// randomness: a duplicated subgraph instance whose copy was never salted, two
/// nodes minted with the same uid, or two nodes falling back to the same id.
/// Gated on `is_stochastic`, so duplicating a deterministic subgraph raises
/// nothing.
fn check_stream_keys(built: &[Built]) -> Result<(), LoadError> {
    let mut seen: HashMap<&StreamKey, &str> = HashMap::new();
    for b in built.iter().filter(|b| b.node.declaration().contract.is_stochastic) {
        if let Some(first) = seen.insert(&b.stream_key, &b.id) {
            return Err(LoadError::StreamKeyCollision {
                first: first.to_string(),
                second: b.id.clone(),
            });
        }
    }
    Ok(())
}

// --------------------------------------------------------------- assemble

/// Permutes into evaluation order and rewrites every index to match.
fn assemble(built: Vec<Built>, wiring: Wiring, order: &[usize]) -> CompiledGraph {
    let mut rank = vec![0usize; built.len()];
    for (position, &original) in order.iter().enumerate() {
        rank[original] = position;
    }

    // A placeholder is safe only because every input port is known to be
    // connected by now; check_every_input_connected ran during edge
    // resolution, so each of these is overwritten below.
    let placeholder = PortSource { node: 0, port: 0 };
    let mut inputs: Vec<Vec<PortSource>> =
        built.iter().map(|b| vec![placeholder; b.node.ports().inputs().len()]).collect();
    let mut param_sources: Vec<Vec<ParamSource>> = vec![Vec::new(); built.len()];

    for ((consumer, sink), source) in wiring.into {
        let rewritten = PortSource { node: rank[source.node], port: source.port };
        match sink {
            SinkKey::Port(port) => inputs[consumer][port] = rewritten,
            SinkKey::Param(param) => {
                param_sources[consumer].push(ParamSource { param, source: rewritten })
            }
        }
    }

    let mut pending: Vec<Option<CompiledNode>> = built
        .into_iter()
        .zip(inputs)
        .zip(param_sources)
        .map(|((b, inputs), param_sources)| {
            Some(CompiledNode {
                path: b.path,
                stream_key: b.stream_key,
                node: b.node,
                inputs,
                param_sources,
            })
        })
        .collect();

    let nodes: Vec<CompiledNode> = order
        .iter()
        .map(|&original| {
            pending[original].take().expect("each index appears exactly once in a topo order")
        })
        .collect();

    debug_assert!(
        nodes.iter().enumerate().all(|(position, node)| {
            node.inputs.iter().all(|source| source.node < position)
                && node.param_sources.iter().all(|driven| driven.source.node < position)
        }),
        "every source must be produced earlier in evaluation order"
    );

    CompiledGraph { nodes }
}

/// Dynamic parameters not driven by an edge, for step 4's remaining binding
/// work. Exposed here because the set is decided at load: a parameter either
/// has an incoming edge or it does not, and that never changes per request.
impl CompiledNode {
    pub fn undriven_params(&self) -> impl Iterator<Item = &'static ParamType> {
        self.node
            .declaration()
            .dynamic_params()
            .filter(|spec| !self.param_sources.iter().any(|driven| driven.param == spec.name))
            .map(|spec| &spec.ty)
    }
}
