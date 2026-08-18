//! Per-request parameter values (section 4.5).
//!
//! Section 4.5's three sources resolve at three different rates, and this is
//! where that pays off. A literal is fixed when the workflow is written; an
//! argument is fixed when the request arrives; only a signal changes per
//! evaluation. So argument and literal values are computed once, at the request
//! boundary, and the per-token work is limited to the parameters an edge
//! actually drives.
//!
//! Ranges are rechecked here for the same reason the split exists. A literal
//! was checked at load and an argument against its own declaration, but where
//! an argument declares no range there was nothing to prove statically -- and a
//! signal can deliver anything at any time.

use sgraph_format::ResolvedArgs;

use crate::graph::{CompiledGraph, CompiledNode, ParamBinding};
use crate::node::EvalError;
use crate::params::{ParamSpec, ParamType, ParamValue};
use crate::signal::Signal;

/// Every node's parameter values for one request.
///
/// Indexed by the node's position in the graph, which is also its
/// [`NodeIndex`](crate::NodeIndex) -- see [`CompiledGraph::request_state`].
#[derive(Debug)]
pub struct RequestParams {
    slots: Vec<Vec<ParamValue>>,
}

impl CompiledGraph {
    /// Resolves every literal- and argument-bound parameter, once.
    ///
    /// Signal-driven entries are left at their declared default until
    /// [`RequestParams::refresh`] fills them for an evaluation, so a node can
    /// never observe a stale value from a previous token: the executor refreshes
    /// immediately before it runs.
    pub fn resolve_params(&self, args: &ResolvedArgs) -> Result<RequestParams, EvalError> {
        let mut slots = Vec::with_capacity(self.len());

        for node in self.nodes() {
            let declaration = node.node().declaration();
            let mut values = Vec::with_capacity(node.params().len());

            for plan in node.params() {
                let spec = declaration
                    .param(plan.param)
                    .expect("a plan names a parameter its own declaration carries");
                let value = match &plan.binding {
                    ParamBinding::Literal(value) => *value,
                    ParamBinding::Argument(name) => {
                        let value = *args.get(name).unwrap_or_else(|| {
                            panic!(
                                "executor bug: node {} reads argument {name:?}, which the \
                                 resolved argument map does not carry. Load-time validation \
                                 established it is declared, so these came from another workflow.",
                                node.path()
                            )
                        });
                        check(node, spec, value)?;
                        value
                    }
                    // Filled per evaluation. The default stands in so the slot
                    // is never uninitialised.
                    ParamBinding::Edge(_) => spec
                        .ty
                        .default_value()
                        .expect("a dynamic parameter has a numeric default"),
                };
                values.push(ParamValue {
                    name: plan.param,
                    value,
                });
            }
            slots.push(values);
        }

        Ok(RequestParams { slots })
    }
}

impl RequestParams {
    /// One node's values, as [`RequestState::apply`](crate::RequestState::apply)
    /// takes them.
    pub fn values(&self, node: usize) -> &[ParamValue] {
        &self.slots[node]
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Reads the signal-driven parameters of one node from what the graph has
    /// produced so far.
    ///
    /// `outputs` is indexed the way the graph is, so `outputs[i]` holds node
    /// `i`'s emitted signals. Every source is at a lower index than the node
    /// reading it, so the values it needs have always been produced.
    pub fn refresh(
        &mut self,
        graph: &CompiledGraph,
        node: usize,
        outputs: &[Vec<Signal>],
    ) -> Result<(), EvalError> {
        let compiled = &graph.nodes()[node];
        let declaration = compiled.node().declaration();

        for (slot, plan) in self.slots[node].iter_mut().zip(compiled.params()) {
            let ParamBinding::Edge(source) = &plan.binding else {
                continue;
            };
            debug_assert!(
                source.node < node,
                "a source runs before the node reading it"
            );

            // A delay node's source has not run yet this evaluation, so this
            // reads the previous one -- and on the first evaluation there is
            // nothing, which the executor supplies as zero.
            let signal = outputs[source.node]
                .get(source.port)
                .copied()
                .unwrap_or(Signal::Scalar(0.0));
            let value = match signal {
                Signal::Scalar(value) => f64::from(value),
                Signal::Bool(value) => f64::from(value),
                other => unreachable!(
                    "load-time validation admits only scalar and bool into a parameter, got {:?}",
                    other.kind()
                ),
            };

            let spec = declaration
                .param(plan.param)
                .expect("a plan names a parameter its own declaration carries");

            // A signal is continuous and an `int` knob is not, and a controller
            // driving one is the ordinary case rather than a mistake -- Mirostat
            // computes its `k` from a real-valued estimate. So a signal is
            // rounded to nearest here, while a *literal* written as 40.5 is
            // still rejected at load: that one is someone being wrong, not a
            // control loop doing its job.
            let value = match spec.ty {
                ParamType::Int { .. } => value.round(),
                _ => value,
            };

            check(compiled, spec, value)?;
            slot.value = value;
        }

        Ok(())
    }
}

fn check(node: &CompiledNode, spec: &ParamSpec, value: f64) -> Result<(), EvalError> {
    spec.check(value).map_err(|source| EvalError::Param {
        path: node.path().clone(),
        node_type: node.node().declaration().type_name,
        param: spec.name,
        source,
    })
}
