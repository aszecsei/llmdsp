//! Explicit fan-out (section 4.2).

use sgraph_format::SignalKind;

use crate::node::{
    Contract, CostClass, EvalCtx, EvalError, Node, NodeDeclaration, NodeRole, Outputs, PortSpec,
    Ports,
};
use crate::pool::SignalPool;
use crate::signal::Signal;

/// Copies a candidate set so it can feed two consumers.
///
/// The one way a `dist` fans out. Section 4.2 justifies that on UX grounds --
/// a full candidate-array copy is the expensive thing a graph does, and it
/// should be a node someone placed rather than something the runtime did
/// quietly. It also turns out to be what makes pool liveness decidable, since
/// every other `dist` handle then has exactly one consumer.
///
/// Two-way only for now. Section 4.3 describes N copies, which needs a
/// parameter that decides the node's *shape* -- and `NodeConfig` currently
/// resolves only choices and references at construction, not counts. Chaining
/// two of these gives three outputs at the same total copy cost, so nothing is
/// unreachable in the meantime.
pub static SPLIT: NodeDeclaration = NodeDeclaration {
    type_name: "Split",
    summary: "Copies a candidate set for a second consumer.",
    role: NodeRole::Ordinary,
    contract: Contract {
        // A copy is a copy: whatever the input guaranteed, both outputs
        // guarantee.
        preserves_sorting: true,
        preserves_normalization: true,
        ..Contract::PURE
    },
    cost_class: CostClass::Copy,
    params: &[],
    factory: |_| Ok(Box::new(Split)),
};

static SPLIT_PORTS: Ports = Ports::fixed(
    &[PortSpec::new("in", SignalKind::Dist, "Candidates to copy.")],
    &[
        PortSpec::new("a", SignalKind::Dist, "The original."),
        PortSpec::new("b", SignalKind::Dist, "A copy."),
    ],
);

struct Split;

impl Node for Split {
    fn declaration(&self) -> &'static NodeDeclaration {
        &SPLIT
    }

    fn ports(&self) -> &Ports {
        &SPLIT_PORTS
    }

    fn apply(
        &self,
        _ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let source = inputs[0].expect_dist();
        // Counted by the pool, so section 5.1's meter reads copy cost from
        // where it is incurred rather than from a parallel tally that can drift.
        let copy = pool.copy_dist(source);

        outputs.emit(Signal::Dist(source));
        outputs.emit(Signal::Dist(copy));
        Ok(())
    }
}
