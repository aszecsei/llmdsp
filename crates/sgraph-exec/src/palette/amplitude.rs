//! Pointwise operations on the candidate set (section 4.3).

use sgraph_format::{Range, SignalKind};

use crate::node::{
    Contract, CostClass, EvalCtx, EvalError, Node, NodeDeclaration, NodeRole, Outputs, PortSpec,
    Ports,
};
use crate::params::{ParamSpec, ParamType};
use crate::pool::SignalPool;
use crate::signal::Signal;

// ------------------------------------------------------------- Temperature

/// Logit scaling. Companding.
///
/// The PRD calls it companding deliberately: raising a normalized distribution
/// to the power alpha and renormalizing *is* temperature `1/alpha`, so a knob
/// labelled "power" is this node with a derived argument of plain division, and
/// the expression grammar needs no exponentiation to express it.
pub static TEMPERATURE: NodeDeclaration = NodeDeclaration {
    type_name: "Temperature",
    summary: "Divides every logit by a factor.",
    role: NodeRole::Ordinary,
    contract: Contract {
        // Dividing by a positive constant cannot reorder: the biggest logit
        // stays the biggest, so a sort upstream survives.
        preserves_sorting: true,
        // It does not: `p` was computed from the old logits.
        preserves_normalization: false,
        ..Contract::PURE
    },
    cost_class: CostClass::Free,
    params: &[ParamSpec {
        name: "value",
        // The range excludes zero rather than special-casing it. Temperature
        // zero is greedy decoding, which section 4.3 makes a `Sample` mode --
        // a different node, not a division by zero here.
        ty: ParamType::Float {
            default: 1.0,
            range: Range {
                min: 0.001,
                max: 8.0,
            },
        },
        description: "Divisor. Below one sharpens, above one flattens.",
    }],
    factory: |_| Ok(Box::new(Temperature)),
};

static DIST_THROUGH: Ports = Ports::fixed(
    &[PortSpec::new("in", SignalKind::Dist, "Candidates.")],
    &[PortSpec::new(
        "out",
        SignalKind::Dist,
        "The same candidates, rescaled.",
    )],
);

struct Temperature;

impl Node for Temperature {
    fn declaration(&self) -> &'static NodeDeclaration {
        &TEMPERATURE
    }

    fn ports(&self) -> &Ports {
        &DIST_THROUGH
    }

    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let value = ctx.params().float("value") as f32;
        let handle = inputs[0].expect_dist();

        // In place, and the same handle out: a dist has exactly one consumer
        // (section 4.2), so nothing else can still be reading this buffer.
        let set = pool.dist_mut(handle);
        for candidate in &mut set.entries {
            candidate.logit /= value;
        }
        set.normalized = false;

        outputs.emit(Signal::Dist(handle));
        Ok(())
    }
}

// ----------------------------------------------------------------- Softmax

/// Turns logits into probabilities, and marks the set normalized.
///
/// Every gate that thresholds on mass -- Top-P, Min-P -- needs this to have run.
/// The scheduler does not insert it the way it inserts sorts: normalization is
/// cheap and idempotent, but *where* it runs changes the answer, since a
/// temperature applied after it would leave `p` describing the wrong
/// distribution.
pub static SOFTMAX: NodeDeclaration = NodeDeclaration {
    type_name: "Softmax",
    summary: "Fills in probabilities from logits.",
    role: NodeRole::Ordinary,
    contract: Contract {
        // Monotone in the logit, so the ranking is untouched.
        preserves_sorting: true,
        preserves_normalization: true,
        ..Contract::PURE
    },
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| Ok(Box::new(Softmax)),
};

struct Softmax;

impl Node for Softmax {
    fn declaration(&self) -> &'static NodeDeclaration {
        &SOFTMAX
    }

    fn ports(&self) -> &Ports {
        &DIST_THROUGH
    }

    fn apply(
        &self,
        _ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let handle = inputs[0].expect_dist();
        pool.dist_mut(handle).normalize();
        outputs.emit(Signal::Dist(handle));
        Ok(())
    }
}
