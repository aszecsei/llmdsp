//! Closed-loop control (section 4.3).

use sgraph_format::{Range, SignalKind};

use crate::node::{
    Contract, CostClass, EvalCtx, EvalError, Node, NodeCtx, NodeDeclaration, NodeRole, Outputs,
    PortSpec, Ports,
};
use crate::params::{ParamSpec, ParamType};
use crate::pool::SignalPool;
use crate::signal::{Signal, TokenId};
use crate::state::NodeState;

/// Drives a measured value toward a target.
///
/// Mirostat, decomposed. The published algorithm is one loop with the probe,
/// the controller, and the gate fused together; here they are three nodes, and
/// the controller is the ordinary part -- which is the claim section 4.3 makes
/// about the whole design.
///
/// # It is a delay, and that is what closes the loop
///
/// Its output is computed from state alone, never from the measurement arriving
/// this evaluation. That is what `is_delay` declares, and it is the whole
/// reason a control loop can be wired at all: the token loop belongs to the
/// executor, so an edge from the probe back to here does not close a cycle
/// *within* an evaluation -- it carries this token's measurement to the next
/// one.
///
/// It also happens to be what Mirostat does. Sample a token, measure its
/// surprisal, update the estimate, and use the estimate for the token after.
/// Exactly one token of delay.
///
/// The proportional term therefore acts on the *last* error rather than the
/// current one. A `kp` reading the measurement as it arrived would make the
/// delay declaration a lie, and the scheduler would have been told it could
/// ignore an ordering constraint that mattered.
///
/// # When the integral moves
///
/// On **commit**, not on evaluation. Section 4.6's stall guard rests on
/// evaluation being deterministic given node state, and node state changing
/// only on `accept`; a controller that integrated during `apply` would quietly
/// break that, and a repeated evaluation after an empty commit would drift
/// instead of repeating.
///
/// So `apply` *latches* the error it saw and `accept` folds it in, once per
/// committed token. Latching cannot affect an output before a commit, so
/// re-evaluating still gives the same answer.
pub static PI_CONTROLLER: NodeDeclaration = NodeDeclaration {
    type_name: "PI Controller",
    summary: "Steers a measurement toward a target.",
    role: NodeRole::Ordinary,
    contract: Contract {
        is_stateful: true,
        is_delay: true,
        ..Contract::PURE
    },
    cost_class: CostClass::Free,
    params: &[
        ParamSpec {
            name: "target",
            ty: ParamType::Float {
                default: 3.0,
                range: Range {
                    min: -1.0e6,
                    max: 1.0e6,
                },
            },
            description: "The value to steer toward.",
        },
        ParamSpec {
            name: "kp",
            ty: ParamType::Float {
                default: 0.0,
                range: Range {
                    min: -1.0e3,
                    max: 1.0e3,
                },
            },
            description: "Proportional gain: responds to the previous error.",
        },
        ParamSpec {
            name: "ki",
            ty: ParamType::Float {
                default: 1.0,
                range: Range {
                    min: -1.0e3,
                    max: 1.0e3,
                },
            },
            description: "Integral gain: responds to accumulated error.",
        },
        ParamSpec {
            name: "bias",
            ty: ParamType::Float {
                default: 0.0,
                range: Range {
                    min: -1.0e6,
                    max: 1.0e6,
                },
            },
            // Mirostat starts its estimate at twice the target rather than at
            // zero, and a controller with no resting value could not express
            // that.
            description: "Where the output sits with no accumulated error.",
        },
        ParamSpec {
            name: "integral_limit",
            ty: ParamType::Float {
                default: 100.0,
                range: Range {
                    min: 0.0,
                    max: 1.0e6,
                },
            },
            // Anti-windup. Without it a controller whose output is clamped
            // downstream keeps accumulating against a wall, and takes just as
            // long to unwind once the error reverses.
            description: "How far the accumulated error may run.",
        },
    ],
    factory: |_| Ok(Box::new(PiController)),
};

static CONTROLLER_PORTS: Ports = Ports::fixed(
    &[PortSpec::new("in", SignalKind::Scalar, "The measurement.")],
    &[PortSpec::new("out", SignalKind::Scalar, "The correction.")],
);

/// Everything the output is computed from, so that none of it is the
/// measurement arriving this evaluation.
#[derive(Debug, Clone, PartialEq, Default)]
struct Loop {
    /// Accumulated error. Moves on commit.
    integral: f32,
    /// The error the last committed token produced, which the proportional
    /// term acts on.
    last: f32,
    /// The error this evaluation saw, waiting for a commit to fold it in.
    pending: f32,
    limit: f32,
}

struct PiController;

impl Node for PiController {
    fn declaration(&self) -> &'static NodeDeclaration {
        &PI_CONTROLLER
    }

    fn ports(&self) -> &Ports {
        &CONTROLLER_PORTS
    }

    fn init_state(&self) -> Option<Box<dyn NodeState>> {
        Some(Box::new(Loop::default()))
    }

    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        _pool: &mut SignalPool,
        inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let params = ctx.params();
        let target = params.float("target") as f32;
        let kp = params.float("kp") as f32;
        let ki = params.float("ki") as f32;
        let bias = params.float("bias") as f32;
        let limit = params.float("integral_limit") as f32;

        let measured = inputs[0].expect_scalar();
        let error = target - measured;

        let state = ctx.state_mut::<Loop>();
        state.pending = error;
        state.limit = limit;
        // From state only. Reading `error` here would contradict `is_delay`.
        let (integral, last) = (state.integral, state.last);

        outputs.emit(Signal::Scalar(bias + kp * last + ki * integral));
        Ok(())
    }

    fn accept(&self, ctx: &mut NodeCtx<'_>, _token: TokenId) {
        let state = ctx.state_mut::<Loop>();
        state.integral = (state.integral + state.pending).clamp(-state.limit, state.limit);
        state.last = state.pending;
    }
}
