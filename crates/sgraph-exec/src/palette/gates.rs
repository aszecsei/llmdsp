//! Truncation (section 4.3).
//!
//! Three gates that differ in what they need to know before they can decide.
//! `Top-K` needs a ranking, `Top-P` needs a ranking *and* probabilities,
//! `Min-P` needs only probabilities -- and that difference is exactly what the
//! sort schedule reads, so the cheapest gate genuinely costs less.
//!
//! All three renormalize what survives. A gate that dropped candidates and left
//! `p` describing the old set would leave mass summing to less than one, and
//! everything downstream that reads a probability would be quietly wrong.

use sgraph_format::{Range, SignalKind};

use crate::node::{
    Contract, CostClass, EvalCtx, EvalError, Node, NodeDeclaration, NodeRole, Outputs, PortSpec,
    Ports, SortRequirement,
};
use crate::params::{ParamSpec, ParamType};
use crate::pool::SignalPool;
use crate::signal::Signal;

/// The widest vocabulary v1 targets. A gate's `k` can range up to it, and that
/// bound is what a gate falls back to when its `k` is not a literal.
const MAX_VOCAB: usize = 262_144;

static DIST_THROUGH: Ports = Ports::fixed(
    &[PortSpec::new("in", SignalKind::Dist, "Candidates.")],
    &[PortSpec::new("out", SignalKind::Dist, "What survived.")],
);

/// Renormalizes if the set arrived normalized, and reports emptiness.
fn finish(
    ctx: &EvalCtx<'_>,
    pool: &mut SignalPool,
    handle: crate::signal::DistHandle,
    cause: &'static str,
) -> Result<(), EvalError> {
    let set = pool.dist_mut(handle);
    if set.is_empty() {
        return Err(ctx.empty_distribution(cause));
    }
    if set.normalized {
        set.normalize();
    }
    Ok(())
}

// -------------------------------------------------------------------- Top-K

/// Keeps the `k` largest.
pub static TOP_K: NodeDeclaration = NodeDeclaration {
    type_name: "Top-K",
    summary: "Keeps the k highest-scoring candidates.",
    role: NodeRole::Ordinary,
    contract: Contract {
        // The bound, narrowed to the literal where there is one. A gate at
        // k = 40 then costs a partial sort of 40 rather than of the vocabulary.
        sort: SortRequirement::Top(MAX_VOCAB),
        sort_param: Some("k"),
        // Dropping the tail leaves the survivors in the order they were in.
        preserves_sorting: true,
        preserves_normalization: true,
        ..Contract::PURE
    },
    cost_class: CostClass::Free,
    params: &[ParamSpec {
        name: "k",
        ty: ParamType::Int {
            default: 40,
            range: Range {
                min: 1.0,
                max: MAX_VOCAB as f64,
            },
        },
        description: "How many to keep.",
    }],
    factory: |_| Ok(Box::new(TopK)),
};

struct TopK;

impl Node for TopK {
    fn declaration(&self) -> &'static NodeDeclaration {
        &TOP_K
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
        let keep = ctx.params().int("k").max(0) as usize;
        let handle = inputs[0].expect_dist();

        let set = pool.dist_mut(handle);
        // The scheduler guaranteed at least this many are in place and ranked,
        // so the tail can go without looking at it.
        set.entries.truncate(keep);

        finish(ctx, pool, handle, "Top-K")?;
        outputs.emit(Signal::Dist(handle));
        Ok(())
    }
}

// -------------------------------------------------------------------- Top-P

/// Keeps the smallest prefix whose probabilities reach `p`.
pub static TOP_P: NodeDeclaration = NodeDeclaration {
    type_name: "Top-P",
    summary: "Keeps candidates up to a cumulative probability mass.",
    role: NodeRole::Ordinary,
    contract: Contract {
        // A full sort, and no parameter narrows it. Where the prefix ends
        // depends on the distribution rather than on any declared number: a
        // peaked one stops after three candidates and a flat one runs to the
        // tail, and nothing at load can tell which this will be.
        sort: SortRequirement::Full,
        preserves_sorting: true,
        preserves_normalization: true,
        ..Contract::PURE
    },
    // Free, not Sort: the ordering this gate needs is done by the executor and
    // counted from the schedule. Declaring it here too would count it twice.
    cost_class: CostClass::Free,
    params: &[
        ParamSpec {
            name: "p",
            ty: ParamType::Float {
                default: 0.95,
                range: Range { min: 0.0, max: 1.0 },
            },
            description: "Mass to keep.",
        },
        ParamSpec {
            name: "min_keep",
            ty: ParamType::Int {
                default: 1,
                range: Range {
                    min: 1.0,
                    max: MAX_VOCAB as f64,
                },
            },
            description: "Never leave fewer than this many.",
        },
    ],
    factory: |_| Ok(Box::new(TopP)),
};

struct TopP;

impl Node for TopP {
    fn declaration(&self) -> &'static NodeDeclaration {
        &TOP_P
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
        let target = ctx.params().float("p") as f32;
        let floor = ctx.params().int("min_keep").max(1) as usize;
        let handle = inputs[0].expect_dist();

        if !pool.dist(handle).normalized {
            return Err(ctx.not_normalized());
        }

        let set = pool.dist_mut(handle);
        let mut cumulative = 0.0;
        let mut keep = 0;
        for candidate in &set.entries {
            keep += 1;
            cumulative += candidate.p;
            if cumulative >= target {
                break;
            }
        }
        set.entries.truncate(keep.max(floor));

        finish(ctx, pool, handle, "Top-P")?;
        outputs.emit(Signal::Dist(handle));
        Ok(())
    }
}

// -------------------------------------------------------------------- Min-P

/// Keeps candidates within a factor of the most likely one.
pub static MIN_P: NodeDeclaration = NodeDeclaration {
    type_name: "Min-P",
    summary: "Keeps candidates above a fraction of the peak probability.",
    role: NodeRole::Ordinary,
    contract: Contract {
        // The cheap one, and the reason the schedule is worth having: a peak
        // and a threshold are both single passes, so this gate needs no
        // ordering at all.
        sort: SortRequirement::None,
        // Filtering keeps the survivors in whatever order they were in.
        preserves_sorting: true,
        preserves_normalization: true,
        ..Contract::PURE
    },
    cost_class: CostClass::Free,
    params: &[ParamSpec {
        name: "p",
        ty: ParamType::Float {
            default: 0.05,
            range: Range { min: 0.0, max: 1.0 },
        },
        description: "Fraction of the peak a candidate must reach.",
    }],
    factory: |_| Ok(Box::new(MinP)),
};

struct MinP;

impl Node for MinP {
    fn declaration(&self) -> &'static NodeDeclaration {
        &MIN_P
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
        let base = ctx.params().float("p") as f32;
        let handle = inputs[0].expect_dist();

        if !pool.dist(handle).normalized {
            return Err(ctx.not_normalized());
        }

        let set = pool.dist_mut(handle);
        let threshold = set.peak_probability() * base;
        set.entries.retain(|candidate| candidate.p >= threshold);

        finish(ctx, pool, handle, "Min-P")?;
        outputs.emit(Signal::Dist(handle));
        Ok(())
    }
}
