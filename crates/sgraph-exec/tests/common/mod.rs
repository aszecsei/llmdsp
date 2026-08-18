//! Test-only nodes, built strictly from `sgraph-exec`'s public API.
//!
//! Being outside the crate is the point: if the node model needs crate
//! internals to implement, the M0 palette would be the only thing that could
//! ever be a node.
//!
//! These are not palette nodes. Each exists to exercise one structural claim in
//! section 4.3 and nothing else:
//!
//! | Node | Claim |
//! |---|---|
//! | `TestCounter` | stateful, `accept` as a sequential fold |
//! | `TestScale` | a dynamic parameter, read per evaluation |
//! | `TestRoll` | a per-instance RNG stream, checkpointed |
//! | `TestRequireNonEmpty` | a structural `choice` parameter and a runtime error |

#![allow(dead_code)]

use rand::RngCore;
use sgraph_exec::{
    Contract, CostClass, EvalCtx, EvalError, Node, NodeConfig, NodeCtx, NodeDeclaration,
    NodeRegistry, NodeState, Outputs, ParamSpec, ParamType, PortSpec, Ports, Signal, SignalPool,
    TokenId,
};
use sgraph_format::{Range, SignalKind};

/// A registry holding every fixture node below.
pub fn registry() -> NodeRegistry {
    let mut registry = NodeRegistry::new();
    registry
        .register(&COUNTER)
        .register(&SCALE)
        .register(&ROLL)
        .register(&REQUIRE_NON_EMPTY);
    registry
}

// ----------------------------------------------------------- TestCounter

/// Every token this instance has been told about, in commit order. A `Vec`
/// rather than a count so a fold that reordered or dropped tokens is visible.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CounterState {
    pub accepted: Vec<TokenId>,
}

impl CounterState {
    /// An order-sensitive fold over the accepted tokens.
    ///
    /// A count alone cannot distinguish a fold that visited tokens out of order
    /// from one that did not, and section 4.3 promises order.
    pub fn digest(&self) -> f32 {
        self.accepted.iter().fold(1i64, |acc, &token| (acc * 31 + i64::from(token)) % 1_000_003)
            as f32
    }
}

pub static COUNTER: NodeDeclaration = NodeDeclaration {
    type_name: "TestCounter",
    summary: "Emits how many tokens have been committed since reset.",
    contract: Contract {
        requires_sorted: false,
        preserves_normalization: false,
        is_stateful: true,
        is_stochastic: false,
    },
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| Ok(Box::new(Counter)),
};

static COUNTER_PORTS: Ports = Ports::fixed(
    &[],
    &[
        PortSpec::new("count", SignalKind::Scalar, "Tokens committed so far."),
        PortSpec::new("digest", SignalKind::Scalar, "Order-sensitive fold over those tokens."),
    ],
);

struct Counter;

impl Node for Counter {
    fn declaration(&self) -> &'static NodeDeclaration {
        &COUNTER
    }

    fn ports(&self) -> &Ports {
        &COUNTER_PORTS
    }

    fn init_state(&self) -> Option<Box<dyn NodeState>> {
        Some(Box::new(CounterState::default()))
    }

    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        _pool: &mut SignalPool,
        _inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let state = ctx.state::<CounterState>();
        outputs.emit(Signal::Scalar(state.accepted.len() as f32));
        outputs.emit(Signal::Scalar(state.digest()));
        Ok(())
    }

    fn accept(&self, ctx: &mut NodeCtx<'_>, token: TokenId) {
        ctx.state_mut::<CounterState>().accepted.push(token);
    }
}

// ------------------------------------------------------------- TestScale

pub static SCALE: NodeDeclaration = NodeDeclaration {
    type_name: "TestScale",
    summary: "Multiplies every candidate logit by a factor.",
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[ParamSpec {
        name: "factor",
        ty: ParamType::Float { default: 1.0, range: Range { min: 0.0, max: 8.0 } },
        description: "Logit multiplier.",
    }],
    factory: |_| Ok(Box::new(Scale)),
};

static SCALE_PORTS: Ports = Ports::fixed(
    &[PortSpec::new("dist", SignalKind::Dist, "Candidates to scale.")],
    &[PortSpec::new("dist", SignalKind::Dist, "The same candidates, scaled.")],
);

struct Scale;

impl Node for Scale {
    fn declaration(&self) -> &'static NodeDeclaration {
        &SCALE
    }

    fn ports(&self) -> &Ports {
        &SCALE_PORTS
    }

    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let factor = ctx.params().float("factor") as f32;
        let handle = inputs[0].expect_dist();
        // In place, and the same handle out: a dist has exactly one consumer
        // (section 4.2), so there is nothing else that could still be reading it.
        for candidate in &mut pool.dist_mut(handle).entries {
            candidate.logit *= factor;
        }
        outputs.emit(Signal::Dist(handle));
        Ok(())
    }
}

// -------------------------------------------------------------- TestRoll

pub static ROLL: NodeDeclaration = NodeDeclaration {
    type_name: "TestRoll",
    summary: "Draws one number from this instance's RNG stream.",
    contract: Contract { is_stochastic: true, ..Contract::PURE },
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| Ok(Box::new(Roll)),
};

static ROLL_PORTS: Ports =
    Ports::fixed(&[], &[PortSpec::new("value", SignalKind::Scalar, "The drawn value.")]);

struct Roll;

impl Node for Roll {
    fn declaration(&self) -> &'static NodeDeclaration {
        &ROLL
    }

    fn ports(&self) -> &Ports {
        &ROLL_PORTS
    }

    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        _pool: &mut SignalPool,
        _inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let draw = ctx.rng().next_u32();
        outputs.emit(Signal::Scalar(draw as f32));
        Ok(())
    }
}

// ---------------------------------------------------- TestRequireNonEmpty

/// Section 4.3's `on_empty`, in the smallest node that can carry it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OnEmpty {
    Error,
    Ignore,
}

pub static REQUIRE_NON_EMPTY: NodeDeclaration = NodeDeclaration {
    type_name: "TestRequireNonEmpty",
    summary: "Passes a dist through, optionally failing when it is empty.",
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[ParamSpec {
        name: "on_empty",
        ty: ParamType::Choice { default: "error", variants: &["error", "ignore"] },
        description: "What to do when the candidate set is empty.",
    }],
    factory: |config| {
        // Resolved to a closed enum here rather than compared as a string on
        // every evaluation: that is the point of a structural parameter.
        let on_empty = match config.choice("on_empty") {
            "error" => OnEmpty::Error,
            "ignore" => OnEmpty::Ignore,
            other => unreachable!("choice resolution admitted an undeclared variant {other:?}"),
        };
        Ok(Box::new(RequireNonEmpty { on_empty }))
    },
};

static REQUIRE_NON_EMPTY_PORTS: Ports = Ports::fixed(
    &[PortSpec::new("dist", SignalKind::Dist, "Candidates to check.")],
    &[PortSpec::new("dist", SignalKind::Dist, "The same candidates.")],
);

struct RequireNonEmpty {
    on_empty: OnEmpty,
}

impl Node for RequireNonEmpty {
    fn declaration(&self) -> &'static NodeDeclaration {
        &REQUIRE_NON_EMPTY
    }

    fn ports(&self) -> &Ports {
        &REQUIRE_NON_EMPTY_PORTS
    }

    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let handle = inputs[0].expect_dist();
        if self.on_empty == OnEmpty::Error && pool.dist(handle).is_empty() {
            return Err(ctx.empty_distribution("the upstream stage"));
        }
        outputs.emit(Signal::Dist(handle));
        Ok(())
    }
}

// ------------------------------------------------------- misbehaving nodes

/// Emits nothing, though it declares an output port. D11 says every edge
/// carries a value on every evaluation, so this must be caught.
pub static SILENT: NodeDeclaration = NodeDeclaration {
    type_name: "TestSilent",
    summary: "Declares an output port and never writes it.",
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| Ok(Box::new(Silent)),
};

struct Silent;

impl Node for Silent {
    fn declaration(&self) -> &'static NodeDeclaration {
        &SILENT
    }

    fn ports(&self) -> &Ports {
        &ROLL_PORTS
    }

    fn apply(
        &self,
        _ctx: &mut EvalCtx<'_>,
        _pool: &mut SignalPool,
        _inputs: &[Signal],
        _outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        Ok(())
    }
}

/// Draws from the RNG while declaring itself deterministic. No stream is
/// derived for such a node, so this must fail loudly rather than get one.
pub static SNEAKY_ROLL: NodeDeclaration = NodeDeclaration {
    type_name: "TestSneakyRoll",
    summary: "Draws randomness its contract does not declare.",
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| Ok(Box::new(SneakyRoll)),
};

struct SneakyRoll;

impl Node for SneakyRoll {
    fn declaration(&self) -> &'static NodeDeclaration {
        &SNEAKY_ROLL
    }

    fn ports(&self) -> &Ports {
        &ROLL_PORTS
    }

    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        _pool: &mut SignalPool,
        _inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let draw = ctx.rng().next_u32();
        outputs.emit(Signal::Scalar(draw as f32));
        Ok(())
    }
}

/// Emits a `bool` on a port declared `scalar`.
pub static MISTYPED: NodeDeclaration = NodeDeclaration {
    type_name: "TestMistyped",
    summary: "Emits the wrong signal type on its declared port.",
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| Ok(Box::new(Mistyped)),
};

struct Mistyped;

impl Node for Mistyped {
    fn declaration(&self) -> &'static NodeDeclaration {
        &MISTYPED
    }

    fn ports(&self) -> &Ports {
        &ROLL_PORTS
    }

    fn apply(
        &self,
        _ctx: &mut EvalCtx<'_>,
        _pool: &mut SignalPool,
        _inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        outputs.emit(Signal::Bool(true));
        Ok(())
    }
}

// ------------------------------------------------------------- convenience

/// Builds one node of the given type, with no structural parameters bound.
pub fn build(
    registry: &NodeRegistry,
    type_name: &str,
    path: &sgraph_exec::InstancePath,
) -> Box<dyn Node> {
    let declaration = registry.get(type_name).expect("fixture type is registered");
    registry.instantiate(&NodeConfig::new(declaration, path)).expect("fixture builds")
}

/// A stream key for a node with no uid and no enclosing salted subgraph -- the
/// shape a plain hand-written workflow produces.
pub fn key_by_id(id: &str) -> sgraph_exec::StreamKey {
    sgraph_exec::StreamKey::unsalted(sgraph_format::Identity::Named(id))
}
