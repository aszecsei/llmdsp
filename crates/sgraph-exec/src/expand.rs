//! Subgraph inlining (section 4.6, "Instantiation").
//!
//! A subgraph reference is expanded in place, so what reaches scheduling is one
//! flat node list with no notion of nesting left in it. Nesting survives only in
//! the two things that must remember it: the [`InstancePath`] that keys node
//! state, and the salt chain that keys RNG streams.
//!
//! # Boundaries are spliced out
//!
//! A child's declared `inputs` and `outputs` are, inside the child, `Input` and
//! `Output` nodes. Those nodes *are* the collapsed node's ports: an edge
//! arriving at `loop_a.in` targets the same slot the child's `Input("in")`
//! leaves, and one pass at the end joins each boundary's predecessor to its
//! successors. So the runtime graph carries no pass-through nodes, and chains --
//! one subgraph's output feeding another's input -- resolve by following the
//! links transitively.
//!
//! The root's own `Output` is **not** a boundary. Section 4.6 makes it the thing
//! the executor commits, so it stays a real node; the same node type is a
//! boundary only when something embeds it.
//!
//! # Arguments compose through scopes
//!
//! A child's `arguments` become parameters the parent binds, so a `$arg`
//! written inside a child names the *child's* argument. Expansion carries a
//! scope per level mapping each declared argument to what it finally resolves
//! to, so a node three levels down ends up bound to a root argument or a
//! constant with no runtime indirection left over. That is also why external
//! calls address only the root's argument list: nested names never escape their
//! scope.
//!
//! An argument the parent drives with an edge gets a boundary of its own, and
//! every use inside the child becomes an edge from it. Uniform with ports, and
//! it means a driven argument fans out to as many nodes as read it.

use std::collections::{BTreeMap, HashMap, HashSet};

use sgraph_format::{
    ArgValue, ArgumentDecl, Binding, Constraints, ContentHash, LiteralValue, NodeBody,
    NodeInstance, Range, Uid, Workflow,
};

use crate::graph::{LoadError, LoadedNode};
use crate::node::{NodeDeclaration, NodeRole};
use crate::params::{BindingError, NameSpace, NarrowedLiteral, ParamType};
use crate::path::InstancePath;
use crate::registry::{NodeConfig, NodeRegistry};
use crate::stream_key::StreamKey;

// --------------------------------------------------------------- resolving

/// Finds the child workflow a subgraph reference names.
///
/// A reference pins the child's content hash (section 4.6), and expansion
/// verifies what came back actually hashes to it. That is section 9's
/// nested-hash-drift mitigation: a child edited out from under a parent is a
/// load error rather than a silently different sampler.
pub trait SubgraphResolver {
    fn resolve(&self, hash: &ContentHash) -> Option<&Workflow>;
}

/// Workflows in memory, keyed by the hash they actually have.
#[derive(Default)]
pub struct WorkflowLibrary {
    by_hash: HashMap<ContentHash, Workflow>,
}

impl WorkflowLibrary {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a workflow, returning the hash a reference to it must pin.
    pub fn insert(&mut self, workflow: Workflow) -> ContentHash {
        let hash = ContentHash::of(&workflow).expect("a parsed workflow canonicalizes");
        self.by_hash.insert(hash.clone(), workflow);
        hash
    }

    pub fn len(&self) -> usize {
        self.by_hash.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_hash.is_empty()
    }
}

impl SubgraphResolver for WorkflowLibrary {
    fn resolve(&self, hash: &ContentHash) -> Option<&Workflow> {
        self.by_hash.get(hash)
    }
}

/// Nothing to resolve. A flat workflow loads against this.
pub struct NoSubgraphs;

impl SubgraphResolver for NoSubgraphs {
    fn resolve(&self, _hash: &ContentHash) -> Option<&Workflow> {
        None
    }
}

// ------------------------------------------------------------------ output

/// One end of an edge in the expanded graph: a node index and a port name.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Endpoint {
    pub node: usize,
    pub port: String,
}

impl Endpoint {
    fn new(node: usize, port: impl Into<String>) -> Self {
        Self {
            node,
            port: port.into(),
        }
    }
}

/// An edge in the flat graph, with how it read in the workflow that declared
/// it -- which after inlining is the only way to point at it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlatEdge {
    pub from: Endpoint,
    pub to: Endpoint,
    pub from_label: String,
    pub to_label: String,
}

/// What a node's parameter binding resolves to once every enclosing scope has
/// been applied.
#[derive(Debug, Clone, PartialEq)]
pub enum ScopedBinding {
    Literal(LiteralValue),
    /// A *root* argument name. Nested argument names are resolved away.
    Argument(String),
}

/// The flat graph, with nesting resolved away.
pub struct Expansion {
    pub nodes: Vec<LoadedNode>,
    pub edges: Vec<FlatEdge>,
    /// Per node, in the same order, its resolved parameter bindings.
    pub bindings: Vec<BTreeMap<String, ScopedBinding>>,
    /// Sinks whose edge was dropped because the boundary feeding it was never
    /// connected. Reported already; recorded so the connectivity check does not
    /// report the same fault a second time from the other end.
    pub dropped: HashSet<Endpoint>,
}

// ------------------------------------------------------------------- slots

enum Slot {
    Real(Box<LoadedNode>, BTreeMap<String, ScopedBinding>),
    /// A child's `Input`, `Output`, or edge-driven argument. Carries how it
    /// reads in a diagnostic, since the collapsed node will not exist after
    /// splicing.
    Boundary {
        label: String,
    },
    /// A node that could not be built. Keeps indices stable without pretending
    /// the node exists.
    Absent,
}

/// A subgraph reference's ports, as boundary slot indices.
#[derive(Default)]
struct Interface {
    inputs: BTreeMap<String, usize>,
    outputs: BTreeMap<String, usize>,
    arguments: BTreeMap<String, usize>,
}

enum Local {
    Slot(usize),
    Collapsed(Interface),
}

/// What one level's declared arguments resolve to.
type Scope = BTreeMap<String, Bound>;

#[derive(Debug, Clone)]
enum Bound {
    Value(ScopedBinding),
    /// The parent drives it with a signal; every use inside becomes an edge
    /// from this boundary.
    Signal(usize),
}

struct Expander<'a, R: SubgraphResolver> {
    registry: &'a NodeRegistry,
    resolver: &'a R,
    root_constraints: Constraints,
    /// The root's declared argument ranges. Containment across a boundary
    /// compares against these, because a nested `$arg` has already been
    /// resolved to the root argument it finally names.
    root_ranges: BTreeMap<String, Option<Range>>,
    slots: Vec<Slot>,
    edges: Vec<FlatEdge>,
    errors: &'a mut Vec<LoadError>,
}

/// Expands a workflow and everything it embeds into one flat graph.
pub fn expand<R: SubgraphResolver>(
    workflow: &Workflow,
    registry: &NodeRegistry,
    resolver: &R,
    errors: &mut Vec<LoadError>,
) -> Result<Expansion, LoadError> {
    // The root's arguments resolve to themselves; every nested scope maps onto
    // this one.
    let scope: Scope = workflow
        .arguments
        .iter()
        .map(|argument| {
            (
                argument.name.clone(),
                Bound::Value(ScopedBinding::Argument(argument.name.clone())),
            )
        })
        .collect();

    let mut expander = Expander {
        registry,
        resolver,
        root_constraints: workflow.constraints.clone(),
        root_ranges: workflow
            .arguments
            .iter()
            .map(|argument| (argument.name.clone(), argument.range))
            .collect(),
        slots: Vec::new(),
        edges: Vec::new(),
        errors,
    };

    let mut chain = Vec::new();
    expander.level(workflow, None, &[], &scope, &mut chain, true)?;
    Ok(expander.splice())
}

impl<R: SubgraphResolver> Expander<'_, R> {
    /// Expands one workflow, returning the ports its caller wires into.
    ///
    /// `is_root` decides whether `Output` nodes are real or boundaries: the same
    /// node type means "commit this" at the root and "this is the port" inside
    /// a child.
    fn level(
        &mut self,
        workflow: &Workflow,
        path: Option<&InstancePath>,
        salts: &[Uid],
        scope: &Scope,
        chain: &mut Vec<ContentHash>,
        is_root: bool,
    ) -> Result<Interface, LoadError> {
        let mut interface = Interface::default();
        let mut local: HashMap<&str, Local> = HashMap::new();
        let mut seen: HashSet<&str> = HashSet::new();

        for instance in &workflow.nodes {
            if !seen.insert(instance.id.as_str()) {
                return Err(LoadError::DuplicateNodeId {
                    id: qualify(path, &instance.id),
                });
            }

            let node_path = match path {
                Some(parent) => parent.child(&instance.id),
                None => InstancePath::root(&instance.id),
            }
            .map_err(|source| LoadError::NodeId {
                id: qualify(path, &instance.id),
                source,
            })?;

            let entry = match &instance.body {
                NodeBody::Subgraph {
                    subgraph,
                    stream_salt,
                } => Local::Collapsed(self.subgraph(
                    workflow,
                    instance,
                    subgraph,
                    stream_salt.as_ref(),
                    &node_path,
                    salts,
                    scope,
                    chain,
                )?),
                NodeBody::Type { .. } => Local::Slot(self.leaf(
                    workflow,
                    instance,
                    &node_path,
                    salts,
                    scope,
                    is_root,
                    &mut interface,
                )?),
            };
            local.insert(instance.id.as_str(), entry);
        }

        self.wire(workflow, &local, path);
        Ok(interface)
    }

    /// Builds one ordinary node, or registers it as a boundary port.
    #[allow(clippy::too_many_arguments)]
    fn leaf(
        &mut self,
        workflow: &Workflow,
        instance: &NodeInstance,
        node_path: &InstancePath,
        salts: &[Uid],
        scope: &Scope,
        is_root: bool,
        interface: &mut Interface,
    ) -> Result<usize, LoadError> {
        let id = node_path.as_str().to_string();
        let NodeBody::Type { node_type } = &instance.body else {
            unreachable!("called only for a type node");
        };
        let declaration = self
            .registry
            .get(node_type)
            .map_err(|source| LoadError::Build {
                id: id.clone(),
                source,
            })?;

        // Inside a child an Input or Output *is* the port. At the root there are
        // no inputs, and the single Output is what the executor commits.
        if !is_root && matches!(declaration.role, NodeRole::Input | NodeRole::Output) {
            let name = match self.bound_name(&id, instance, declaration, workflow) {
                Some(name) => name,
                None => {
                    self.slots.push(Slot::Absent);
                    return Ok(self.slots.len() - 1);
                }
            };
            let index = self.push_boundary(format!("{id} ({name})"));
            match declaration.role {
                NodeRole::Input => interface.inputs.insert(name.clone(), index),
                NodeRole::Output => interface.outputs.insert(name.clone(), index),
                _ => unreachable!("matched above"),
            };
            return Ok(index);
        }

        let index = self.slots.len();
        let mut config = NodeConfig::new(declaration, node_path);
        let mut bindings = BTreeMap::new();
        let mut signal_bound: Vec<(String, usize)> = Vec::new();
        let mut buildable = true;

        for (name, binding) in &instance.params {
            let Some(spec) = declaration.param(name) else {
                self.binding_error(
                    &id,
                    name,
                    BindingError::UnknownParam {
                        available: declaration.param_names(),
                    },
                );
                continue;
            };

            if spec.ty.is_dynamic() {
                // Planned after edges are known: a signal outranks whatever is
                // written here (section 4.5).
                match resolve_scoped(binding, scope) {
                    Ok(Bound::Value(resolved)) => {
                        bindings.insert(name.clone(), resolved);
                    }
                    Ok(Bound::Signal(boundary)) => {
                        signal_bound.push((spec.name.to_string(), boundary));
                    }
                    Err(source) => self.binding_error(&id, name, source),
                }
                continue;
            }

            // Structural: needed before the node exists.
            let outcome = match binding {
                Binding::Argument { .. } => Err(BindingError::StructuralFromArgument {
                    kind: match spec.ty {
                        ParamType::Reference { .. } => "reference",
                        _ => "choice",
                    },
                }),
                Binding::Literal { value } => spec.narrow(value),
            };
            match outcome {
                Ok(NarrowedLiteral::Variant(declared)) => config.fix_choice(spec.name, declared),
                Ok(NarrowedLiteral::Reference(text, space)) => {
                    match check_declares(workflow, space, text) {
                        Ok(()) => config.fix_reference(spec.name, text),
                        Err(source) => {
                            self.binding_error(&id, spec.name, source);
                            buildable = false;
                        }
                    }
                }
                Ok(NarrowedLiteral::Map(map)) => config.fix_map(spec.name, map.clone()),
                Ok(NarrowedLiteral::Number(_)) => {
                    unreachable!("a structural parameter never narrows to a number")
                }
                Err(source) => {
                    self.binding_error(&id, name, source);
                    if matches!(spec.ty, ParamType::Reference { .. }) {
                        buildable = false;
                    }
                }
            }
        }

        // A reference has no default, so an unbound one leaves nothing to build
        // from. Report and stand a dead slot in its place rather than panic
        // inside the factory.
        for spec in declaration.params {
            if let ParamType::Reference { space } = spec.ty {
                if !instance.params.contains_key(spec.name) {
                    self.binding_error(
                        &id,
                        spec.name,
                        BindingError::ReferenceUnbound {
                            space: space.describe(),
                        },
                    );
                    buildable = false;
                }
            }
        }

        if !buildable {
            self.slots.push(Slot::Absent);
            return Ok(index);
        }

        let node = self
            .registry
            .instantiate(&config)
            .map_err(|source| LoadError::Build {
                id: id.clone(),
                source,
            })?;

        self.slots.push(Slot::Real(
            Box::new(LoadedNode::new(
                id.clone(),
                node_path.clone(),
                StreamKey::new(salts.to_vec(), instance.identity()),
                node,
            )),
            bindings,
        ));

        // A parameter reading an edge-driven argument becomes an ordinary edge
        // from the boundary the parent wired.
        for (param, boundary) in signal_bound {
            let to_label = format!("{id}.{param}");
            self.edges.push(FlatEdge {
                from: Endpoint::new(boundary, "out"),
                to: Endpoint::new(index, param),
                from_label: self.label_of(boundary),
                to_label,
            });
        }

        Ok(index)
    }

    #[allow(clippy::too_many_arguments)]
    fn subgraph(
        &mut self,
        parent: &Workflow,
        instance: &NodeInstance,
        hash: &ContentHash,
        salt: Option<&Uid>,
        node_path: &InstancePath,
        salts: &[Uid],
        scope: &Scope,
        chain: &mut Vec<ContentHash>,
    ) -> Result<Interface, LoadError> {
        let id = node_path.as_str().to_string();

        // Section 4.6: a workflow may not embed itself transitively. Checked on
        // references, independently of `dist`-path acyclicity.
        if chain.contains(hash) {
            let mut cycle: Vec<String> = chain.iter().map(|h| h.short().to_string()).collect();
            cycle.push(hash.short().to_string());
            return Err(LoadError::SubgraphCycle { id, cycle });
        }

        let Some(child) = self.resolver.resolve(hash) else {
            return Err(LoadError::SubgraphNotFound {
                id,
                hash: hash.to_string(),
            });
        };

        // Section 9's nested-hash-drift mitigation: a child edited out from
        // under its parent is a load error, not a different sampler.
        let actual = ContentHash::of(child).map_err(|_| LoadError::SubgraphNotFound {
            id: id.clone(),
            hash: hash.to_string(),
        })?;
        if actual != *hash {
            return Err(LoadError::SubgraphHashMismatch {
                id,
                expected: hash.to_string(),
                found: actual.to_string(),
            });
        }

        self.check_constraints(&id, &child.constraints);

        // An argument the parent drives with an edge needs a boundary before the
        // child is expanded, so uses inside can point at it.
        let driven: HashSet<&str> = parent
            .edges
            .iter()
            .filter(|edge| edge.to.node == instance.id)
            .map(|edge| edge.to.port.as_str())
            .collect();

        let mut arguments = BTreeMap::new();
        let mut child_scope = Scope::new();
        for argument in &child.arguments {
            let bound = if driven.contains(argument.name.as_str()) {
                let boundary = self.push_boundary(format!("{id}.{}", argument.name));
                arguments.insert(argument.name.clone(), boundary);
                Bound::Signal(boundary)
            } else {
                self.bind_child_argument(&id, instance, argument, scope)
            };
            child_scope.insert(argument.name.clone(), bound);
        }

        let mut child_salts = salts.to_vec();
        child_salts.extend(salt.cloned());

        chain.push(hash.clone());
        let result = self.level(
            child,
            Some(node_path),
            &child_salts,
            &child_scope,
            chain,
            false,
        );
        chain.pop();

        let mut interface = result?;
        interface.arguments = arguments;
        Ok(interface)
    }

    /// Resolves what the parent bound one of the child's arguments to.
    fn bind_child_argument(
        &mut self,
        id: &str,
        instance: &NodeInstance,
        argument: &ArgumentDecl,
        scope: &Scope,
    ) -> Bound {
        let fallback = Bound::Value(ScopedBinding::Literal(LiteralValue::Float(0.0)));
        match instance.params.get(&argument.name) {
            Some(binding) => {
                match resolve_scoped(binding, scope).and_then(|bound| {
                    self.check_containment(&bound, argument)?;
                    Ok(bound)
                }) {
                    Ok(bound) => bound,
                    Err(source) => {
                        self.binding_error(id, &argument.name, source);
                        fallback
                    }
                }
            }
            // Section 4.6: the child's declared default applies where the parent
            // binds nothing.
            None => match &argument.default {
                Some(default) => Bound::Value(ScopedBinding::Literal(match default {
                    ArgValue::Bool(b) => LiteralValue::Bool(*b),
                    ArgValue::Int(i) => LiteralValue::Int(*i),
                    ArgValue::Float(f) => LiteralValue::Float(*f),
                })),
                None => {
                    self.binding_error(
                        id,
                        &argument.name,
                        BindingError::ChildArgumentUnbound {
                            argument: argument.name.clone(),
                        },
                    );
                    fallback
                }
            },
        }
    }

    /// Section 4.6's containment check, across a subgraph boundary: passing an
    /// argument with range 0-4 into a child declaring 0-2 fails at load, not at
    /// the request that happens to exceed it.
    fn check_containment(
        &self,
        bound: &Bound,
        child_argument: &ArgumentDecl,
    ) -> Result<(), BindingError> {
        let Some(child_range) = child_argument.range else {
            return Ok(());
        };

        match bound {
            Bound::Value(ScopedBinding::Literal(value)) => {
                let Some(number) = value.as_f64() else {
                    return Err(BindingError::NotANumber {
                        text: value.as_text().unwrap_or_default().to_string(),
                    });
                };
                if child_range.contains(number) {
                    Ok(())
                } else {
                    Err(BindingError::Value(crate::params::ParamError::OutOfRange {
                        value: number,
                        min: child_range.min,
                        max: child_range.max,
                    }))
                }
            }
            Bound::Value(ScopedBinding::Argument(name)) => {
                // Where either side declares no range there is nothing to prove
                // statically, and the per-request check still catches a bad
                // value.
                let Some(Some(outer)) = self.root_ranges.get(name) else {
                    return Ok(());
                };
                if outer.is_contained_by(&child_range) {
                    Ok(())
                } else {
                    Err(BindingError::RangeNotContained {
                        argument: name.clone(),
                        argument_min: outer.min,
                        argument_max: outer.max,
                        param_min: child_range.min,
                        param_max: child_range.max,
                    })
                }
            }
            // A signal is checked on every evaluation, so there is no static
            // range to contain.
            Bound::Signal(_) => Ok(()),
        }
    }

    /// D10: a child inherits the root's constraints and may restate them, but
    /// never more broadly.
    fn check_constraints(&mut self, id: &str, child: &Constraints) {
        let root = &self.root_constraints;

        if let Some(fingerprint) = &child.vocab_fingerprint {
            if root.vocab_fingerprint.as_ref() != Some(fingerprint) {
                self.errors.push(LoadError::ConstraintWidened {
                    id: id.to_string(),
                    detail: format!(
                        "declares vocabulary {fingerprint:?}, which is not the resolved {}",
                        root.vocab_fingerprint
                            .as_deref()
                            .map(|f| format!("{f:?}"))
                            .unwrap_or_else(|| "(none)".to_string())
                    ),
                });
            }
        }

        for capability in &child.capabilities {
            if !root.capabilities.contains(capability) {
                self.errors.push(LoadError::ConstraintWidened {
                    id: id.to_string(),
                    detail: format!(
                        "requires capability {capability:?}, which the root does not require"
                    ),
                });
            }
        }

        if child.max_lookahead > root.max_lookahead {
            self.errors.push(LoadError::ConstraintWidened {
                id: id.to_string(),
                detail: format!(
                    "declares max_lookahead {}, wider than the resolved {}",
                    child.max_lookahead, root.max_lookahead
                ),
            });
        }
    }

    /// Turns one level's declared edges into flat ones.
    fn wire(
        &mut self,
        workflow: &Workflow,
        local: &HashMap<&str, Local>,
        path: Option<&InstancePath>,
    ) {
        for edge in &workflow.edges {
            let from_label = format!("{}.{}", qualify(path, &edge.from.node), edge.from.port);
            let to_label = format!("{}.{}", qualify(path, &edge.to.node), edge.to.port);

            let from = match local.get(edge.from.node.as_str()) {
                Some(Local::Slot(index)) => Some(Endpoint::new(*index, edge.from.port.clone())),
                Some(Local::Collapsed(interface)) => interface
                    .outputs
                    .get(&edge.from.port)
                    .map(|slot| Endpoint::new(*slot, "out")),
                None => None,
            };
            let to = match local.get(edge.to.node.as_str()) {
                Some(Local::Slot(index)) => Some(Endpoint::new(*index, edge.to.port.clone())),
                Some(Local::Collapsed(interface)) => interface
                    .inputs
                    .get(&edge.to.port)
                    .or_else(|| interface.arguments.get(&edge.to.port))
                    .map(|slot| Endpoint::new(*slot, "in")),
                None => None,
            };

            match (from, to) {
                (Some(from), Some(to)) => self.edges.push(FlatEdge {
                    from,
                    to,
                    from_label,
                    to_label,
                }),
                (from, to) => {
                    // A missing end is either a node this level does not declare
                    // or a port the collapsed node does not expose. Reported
                    // here, since after splicing neither exists to point at.
                    if from.is_none() {
                        self.unknown_end(local, &edge.from.node, &from_label);
                    }
                    if to.is_none() {
                        self.unknown_end(local, &edge.to.node, &to_label);
                    }
                }
            }
        }
    }

    fn unknown_end(&mut self, local: &HashMap<&str, Local>, node: &str, endpoint: &str) {
        if local.contains_key(node) {
            self.errors.push(LoadError::UnknownSubgraphPort {
                endpoint: endpoint.to_string(),
            });
        } else {
            self.errors.push(LoadError::UnknownEdgeNode {
                id: node.to_string(),
            });
        }
    }

    /// The declared name a boundary node binds, from its reference parameter.
    fn bound_name(
        &mut self,
        id: &str,
        instance: &NodeInstance,
        declaration: &'static NodeDeclaration,
        workflow: &Workflow,
    ) -> Option<String> {
        let spec = declaration.params.iter().find(|spec| {
            matches!(
                spec.ty,
                ParamType::Reference {
                    space: NameSpace::Input | NameSpace::Output
                }
            )
        })?;
        let ParamType::Reference { space } = spec.ty else {
            unreachable!("matched above")
        };

        match instance.params.get(spec.name) {
            Some(Binding::Literal { value }) => match value.as_text() {
                // A boundary names a port the same way any reference does, and
                // is held to the same check: naming a port the child does not
                // declare would otherwise surface as the *parent's* edge
                // failing to find it.
                Some(text) => match check_declares(workflow, space, text) {
                    Ok(()) => Some(text.to_string()),
                    Err(source) => {
                        self.binding_error(id, spec.name, source);
                        None
                    }
                },
                None => {
                    self.binding_error(
                        id,
                        spec.name,
                        BindingError::NotAName {
                            space: space.describe(),
                            found: value.describe(),
                        },
                    );
                    None
                }
            },
            Some(Binding::Argument { .. }) => {
                self.binding_error(
                    id,
                    spec.name,
                    BindingError::StructuralFromArgument { kind: "reference" },
                );
                None
            }
            None => {
                self.binding_error(
                    id,
                    spec.name,
                    BindingError::ReferenceUnbound {
                        space: space.describe(),
                    },
                );
                None
            }
        }
    }

    fn push_boundary(&mut self, label: String) -> usize {
        self.slots.push(Slot::Boundary { label });
        self.slots.len() - 1
    }

    fn label_of(&self, slot: usize) -> String {
        match &self.slots[slot] {
            Slot::Boundary { label } => label.clone(),
            Slot::Real(node, _) => node.id().to_string(),
            Slot::Absent => "(a node that failed to build)".to_string(),
        }
    }

    fn binding_error(&mut self, id: &str, param: &str, source: BindingError) {
        self.errors.push(LoadError::Binding {
            id: id.to_string(),
            param: param.to_string(),
            source,
        });
    }

    /// Joins each boundary's predecessor to its successors and drops it.
    fn splice(self) -> Expansion {
        let is_boundary = |slot: &Slot| matches!(slot, Slot::Boundary { .. });

        // What feeds each boundary. A second edge into one is the same fault as
        // a second edge into any port.
        let mut feeds: HashMap<usize, Endpoint> = HashMap::new();
        for edge in &self.edges {
            if !is_boundary(&self.slots[edge.to.node]) {
                continue;
            }
            if feeds.insert(edge.to.node, edge.from.clone()).is_some() {
                self.errors.push(LoadError::PortDrivenTwice {
                    target: self.label_of(edge.to.node),
                });
            }
        }

        // Follow chains: one subgraph's output may feed another's input.
        let trace = |mut endpoint: Endpoint| -> Result<Endpoint, usize> {
            let mut guard = 0;
            while is_boundary(&self.slots[endpoint.node]) {
                let unconnected = endpoint.node;
                endpoint = feeds.get(&endpoint.node).cloned().ok_or(unconnected)?;
                guard += 1;
                assert!(
                    guard <= self.slots.len(),
                    "boundary links are acyclic by construction"
                );
            }
            Ok(endpoint)
        };

        let mut edges = Vec::new();
        let mut dropped = HashSet::new();
        let mut reported: HashSet<usize> = HashSet::new();
        let mut unconnected = Vec::new();
        for edge in &self.edges {
            if is_boundary(&self.slots[edge.to.node]) {
                continue;
            }
            match trace(edge.from.clone()) {
                Ok(from) => edges.push(FlatEdge {
                    from,
                    to: edge.to.clone(),
                    from_label: edge.from_label.clone(),
                    to_label: edge.to_label.clone(),
                }),
                Err(slot) => {
                    if reported.insert(slot) {
                        unconnected.push(slot);
                    }
                    dropped.insert(edge.to.clone());
                }
            }
        }
        for slot in unconnected {
            self.errors.push(LoadError::PortNotConnected {
                target: self.label_of(slot),
            });
        }

        // Compact: only real nodes survive, and every index moves.
        let mut rank = vec![usize::MAX; self.slots.len()];
        let mut nodes = Vec::new();
        let mut bindings = Vec::new();
        for (index, slot) in self.slots.into_iter().enumerate() {
            if let Slot::Real(node, node_bindings) = slot {
                rank[index] = nodes.len();
                nodes.push(*node);
                bindings.push(node_bindings);
            }
        }

        let remap = |endpoint: &Endpoint| Endpoint::new(rank[endpoint.node], endpoint.port.clone());
        let edges = edges
            .into_iter()
            .filter(|edge| rank[edge.from.node] != usize::MAX && rank[edge.to.node] != usize::MAX)
            .map(|edge| FlatEdge {
                from: remap(&edge.from),
                to: remap(&edge.to),
                from_label: edge.from_label,
                to_label: edge.to_label,
            })
            .collect();
        let dropped = dropped
            .iter()
            .filter(|endpoint| rank[endpoint.node] != usize::MAX)
            .map(remap)
            .collect();

        Expansion {
            nodes,
            edges,
            bindings,
            dropped,
        }
    }
}

fn qualify(path: Option<&InstancePath>, id: &str) -> String {
    match path {
        Some(parent) => format!("{parent}/{id}"),
        None => id.to_string(),
    }
}

fn resolve_scoped(binding: &Binding, scope: &Scope) -> Result<Bound, BindingError> {
    match binding {
        Binding::Literal { value } => Ok(Bound::Value(ScopedBinding::Literal(value.clone()))),
        Binding::Argument { arg } => scope.get(arg).cloned().ok_or_else(|| {
            let declared: Vec<&str> = scope.keys().map(String::as_str).collect();
            BindingError::UnknownArgument {
                argument: arg.clone(),
                declared: if declared.is_empty() {
                    "(none)".to_string()
                } else {
                    declared.join(", ")
                },
            }
        }),
    }
}

/// Whether the workflow declares the name a reference parameter binds.
fn check_declares(workflow: &Workflow, space: NameSpace, name: &str) -> Result<(), BindingError> {
    let declared: Vec<&str> = match space {
        NameSpace::Input => workflow.inputs.iter().map(|p| p.name.as_str()).collect(),
        NameSpace::Output => workflow.outputs.iter().map(|p| p.name.as_str()).collect(),
        NameSpace::Argument => workflow.arguments.iter().map(|a| a.name.as_str()).collect(),
    };
    if declared.contains(&name) {
        Ok(())
    } else {
        Err(BindingError::UnknownName {
            space: space.describe(),
            name: name.to_string(),
            declared: if declared.is_empty() {
                "(none)".to_string()
            } else {
                declared.join(", ")
            },
        })
    }
}
