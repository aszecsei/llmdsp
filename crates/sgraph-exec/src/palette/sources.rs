//! Sources and the sink (section 4.3).
//!
//! Where signals enter a graph and where the one that matters leaves it.

use sgraph_format::SignalKind;

use crate::node::{
    Contract, CostClass, EvalCtx, EvalError, Node, NodeDeclaration, NodeRole, Outputs, PortSpec,
    Ports, SortRequirement,
};
use crate::params::{NameSpace, ParamSpec, ParamType};
use crate::pool::SignalPool;
use crate::signal::{Candidate, Signal, TokenId};

// ------------------------------------------------------------------ Logits

/// Forward pass output for a bound context.
///
/// Reads the row the executor already produced rather than running a pass of
/// its own: section 7 puts the decode loop above the sampler layer, so a source
/// consumes what the runtime decoded. `Decode` at M5 is the node that runs its
/// own pass, on a forked sequence.
pub static LOGITS: NodeDeclaration = NodeDeclaration {
    type_name: "Logits",
    summary: "The model's distribution for the current position.",
    role: NodeRole::LogitsSource,
    // Nothing is ordered on the way out of the model, and a full-vocabulary
    // set is what the rest of the graph narrows.
    contract: Contract::PURE,
    cost_class: CostClass::Decode,
    params: &[],
    factory: |_| Ok(Box::new(Logits)),
};

static LOGITS_PORTS: Ports = Ports::fixed(
    &[],
    &[PortSpec::new(
        "out",
        SignalKind::Dist,
        "Every token, with its logit.",
    )],
);

struct Logits;

impl Node for Logits {
    fn declaration(&self) -> &'static NodeDeclaration {
        &LOGITS
    }

    fn ports(&self) -> &Ports {
        &LOGITS_PORTS
    }

    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        _inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let handle = pool.alloc_dist();
        // Copied out because the row borrows the backend, and filling the pool
        // needs it free. At 128k this is the one unavoidable copy per token;
        // everything after it works in place.
        let row: Vec<f32> = ctx.backend().logits(0).to_vec();

        let candidates = &mut pool.dist_mut(handle).entries;
        candidates.reserve(row.len());
        for (id, logit) in row.into_iter().enumerate() {
            candidates.push(Candidate {
                id: id as TokenId,
                logit,
                p: 0.0,
            });
        }

        outputs.emit(Signal::Dist(handle));
        Ok(())
    }
}

// ------------------------------------------------- Constant and Argument

/// A static scalar.
pub static CONSTANT: NodeDeclaration = NodeDeclaration {
    type_name: "Constant",
    summary: "A fixed number, on the scalar bus.",
    role: NodeRole::Ordinary,
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[ParamSpec {
        name: "value",
        ty: ParamType::Float {
            default: 0.0,
            range: WIDE,
        },
        description: "The number to emit.",
    }],
    factory: |_| {
        Ok(Box::new(Scalar {
            declaration: &CONSTANT,
        }))
    },
};

/// Surfaces a workflow argument as a signal (section 4.5).
///
/// Mechanically the same node as [`CONSTANT`]: both emit whatever their `value`
/// parameter resolved to, and section 4.5's three-way resolution is what makes
/// the difference -- a literal binding gives a constant, an `$arg` binding
/// gives an argument. They are separate types because they read differently on
/// a canvas, and because section 4.5 has the node face show its resolution
/// mode.
///
/// Why the node exists at all, when any parameter can already be bound to an
/// argument: a *signal* can be routed. It can be crossfaded, compared,
/// thresholded by a Schmitt trigger, fed to a controller. A parameter binding
/// can only sit on the parameter it binds.
pub static ARGUMENT: NodeDeclaration = NodeDeclaration {
    type_name: "Argument",
    summary: "A workflow argument, on the scalar bus.",
    role: NodeRole::Ordinary,
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[ParamSpec {
        name: "value",
        ty: ParamType::Float {
            default: 0.0,
            range: WIDE,
        },
        description: "Bind this to the argument to surface.",
    }],
    factory: |_| {
        Ok(Box::new(Scalar {
            declaration: &ARGUMENT,
        }))
    },
};

/// Wide enough not to be the thing that rejects a legitimate value, since these
/// two nodes carry whatever the graph around them means by a number.
const WIDE: sgraph_format::Range = sgraph_format::Range {
    min: -1.0e9,
    max: 1.0e9,
};

static SCALAR_PORTS: Ports = Ports::fixed(
    &[],
    &[PortSpec::new("out", SignalKind::Scalar, "The value.")],
);

struct Scalar {
    declaration: &'static NodeDeclaration,
}

impl Node for Scalar {
    fn declaration(&self) -> &'static NodeDeclaration {
        self.declaration
    }

    fn ports(&self) -> &Ports {
        &SCALAR_PORTS
    }

    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        _pool: &mut SignalPool,
        _inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let value = ctx.params().float("value") as f32;
        outputs.emit(Signal::Scalar(value));
        Ok(())
    }
}

// ------------------------------------------------------- Input and Output

/// Surfaces a declared workflow input as a signal.
///
/// Absent from root workflows, which declare no inputs (section 4.6). Inside a
/// child it *is* the port: inlining splices it away and joins the parent's edge
/// straight to whatever read it, so this node never runs.
pub static INPUT: NodeDeclaration = NodeDeclaration {
    type_name: "Input",
    summary: "A declared workflow input.",
    role: NodeRole::Input,
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[ParamSpec {
        name: "port",
        ty: ParamType::Reference {
            space: NameSpace::Input,
        },
        description: "Which declared input this surfaces.",
    }],
    factory: |_| {
        Ok(Box::new(Boundary {
            declaration: &INPUT,
            ports: &INPUT_PORTS,
        }))
    },
};

/// Binds an internal signal to a declared workflow output.
///
/// One per entry in `outputs`. In a root-conforming workflow the single one
/// carries the `token_seq` the executor commits, which is why it stays a real
/// node there while inlining splices away the ones inside a child.
pub static OUTPUT: NodeDeclaration = NodeDeclaration {
    type_name: "Output",
    summary: "What leaves the workflow.",
    role: NodeRole::Output,
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[ParamSpec {
        name: "port",
        ty: ParamType::Reference {
            space: NameSpace::Output,
        },
        description: "Which declared output this binds.",
    }],
    factory: |_| {
        Ok(Box::new(Boundary {
            declaration: &OUTPUT,
            ports: &OUTPUT_PORTS,
        }))
    },
};

static INPUT_PORTS: Ports = Ports::fixed(
    &[],
    &[PortSpec::new(
        "out",
        SignalKind::Dist,
        "The value the caller supplied.",
    )],
);

static OUTPUT_PORTS: Ports = Ports::fixed(
    &[PortSpec::new(
        "in",
        SignalKind::TokenSeq,
        "What the executor commits.",
    )],
    &[],
);

/// Both boundary shapes. `apply` runs only for a root `Output`, where the
/// executor reads the committed sequence from the input it was handed rather
/// than from anything this returns.
struct Boundary {
    declaration: &'static NodeDeclaration,
    ports: &'static Ports,
}

impl Node for Boundary {
    fn declaration(&self) -> &'static NodeDeclaration {
        self.declaration
    }

    fn ports(&self) -> &Ports {
        self.ports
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

// -------------------------------------------------------------- sort hints

/// `Logits` establishes nothing about order, which is what makes the first gate
/// in any chain sort.
const _: () = assert!(matches!(LOGITS.contract.sort, SortRequirement::None));
