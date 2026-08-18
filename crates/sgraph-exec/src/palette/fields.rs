//! Fields, and the node that applies one (section 4.3).
//!
//! Section 4.3 splits penalties into `AcceptHistory -> PenaltyField -> Apply`,
//! the same decomposition it applies to Mirostat, and it buys the same thing:
//! a penalty vector becomes a first-class signal that can be scaled, summed, or
//! crossfaded, instead of three parameters buried inside one sampler.
//!
//! The split also puts the state in exactly one place. `AcceptHistory` is the
//! only stateful node of the three; `PenaltyField` is a pure function of the
//! sequence it is handed, so it has nothing to checkpoint and nothing to get
//! wrong when a speculation is discarded.

use sgraph_format::{Range, SignalKind, TokenMap};

use crate::choice_param;
use crate::node::{
    Contract, CostClass, EvalCtx, EvalError, Node, NodeDeclaration, NodeRole, Outputs, PortSpec,
    Ports,
};
use crate::params::{ParamSpec, ParamType};
use crate::pool::SignalPool;
use crate::signal::Signal;

// --------------------------------------------------------------- BiasField

/// A fixed per-token offset, as a field.
///
/// Covers logit bias. The map is a parameter rather than a request argument
/// because a workflow that bans a set of tokens is an artifact worth publishing
/// and hashing; per-request bias would need a map-typed *argument*, which is a
/// separate decision.
pub static BIAS_FIELD: NodeDeclaration = NodeDeclaration {
    type_name: "BiasField",
    summary: "A fixed offset for named tokens.",
    role: NodeRole::Ordinary,
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[ParamSpec {
        name: "bias",
        ty: ParamType::TokenMap,
        description: "Token id to offset. Everything unnamed gets zero.",
    }],
    factory: |config| {
        Ok(Box::new(BiasField {
            bias: config.map("bias").clone(),
        }))
    },
};

static FIELD_SOURCE_PORTS: Ports = Ports::fixed(
    &[],
    &[PortSpec::new(
        "out",
        SignalKind::Field,
        "One offset per token.",
    )],
);

struct BiasField {
    bias: TokenMap,
}

impl Node for BiasField {
    fn declaration(&self) -> &'static NodeDeclaration {
        &BIAS_FIELD
    }

    fn ports(&self) -> &Ports {
        &FIELD_SOURCE_PORTS
    }

    fn apply(
        &self,
        _ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        _inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        // Dense and fully defined: a field has no unset entries, because the
        // totality invariant admits no absent values (D11).
        let handle = pool.alloc_field(0.0);
        let n_vocab = pool.n_vocab();
        let field = pool.field_mut(handle);
        for (token, bias) in &self.bias {
            // A bias naming a token this model does not have is ignored rather
            // than fatal: the same workflow may be published against several
            // vocabularies, and one stale id should not make it unloadable.
            if let Ok(index) = usize::try_from(*token) {
                if index < n_vocab {
                    field[index] = *bias as f32;
                }
            }
        }
        outputs.emit(Signal::Field(handle));
        Ok(())
    }
}

// ------------------------------------------------------------ PenaltyField

/// Presence and frequency penalties, as a field.
///
/// A pure function of the tokens it is handed. Both are computed in one pass,
/// because they read the same counts and splitting them into two nodes would
/// mean two passes over the history for no expressive gain.
///
/// **Not repetition penalty.** Section 4.3 lists it alongside these two, but
/// the usual formulation is multiplicative -- divide a positive logit by the
/// penalty, multiply a negative one -- and an *additive* field cannot express
/// that. Expressing it would need either a node that multiplies a dist by a
/// field, or a penalty node that takes the candidate set rather than producing
/// a field, and neither is in the v1 palette. Offering a `repetition`
/// parameter that quietly did something else would be worse than not offering
/// one.
pub static PENALTY_FIELD: NodeDeclaration = NodeDeclaration {
    type_name: "PenaltyField",
    summary: "Penalties for tokens that already appeared.",
    role: NodeRole::Ordinary,
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[
        ParamSpec {
            name: "presence",
            ty: ParamType::Float {
                default: 0.0,
                range: Range {
                    min: -4.0,
                    max: 4.0,
                },
            },
            description: "Flat penalty for having appeared at all.",
        },
        ParamSpec {
            name: "frequency",
            ty: ParamType::Float {
                default: 0.0,
                range: Range {
                    min: -4.0,
                    max: 4.0,
                },
            },
            description: "Penalty per occurrence.",
        },
    ],
    factory: |_| Ok(Box::new(PenaltyField)),
};

static PENALTY_PORTS: Ports = Ports::fixed(
    &[PortSpec::new(
        "history",
        SignalKind::TokenSeq,
        "Tokens already committed.",
    )],
    &[PortSpec::new(
        "out",
        SignalKind::Field,
        "One penalty per token.",
    )],
);

struct PenaltyField;

impl Node for PenaltyField {
    fn declaration(&self) -> &'static NodeDeclaration {
        &PENALTY_FIELD
    }

    fn ports(&self) -> &Ports {
        &PENALTY_PORTS
    }

    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let presence = ctx.params().float("presence") as f32;
        let frequency = ctx.params().float("frequency") as f32;

        let history: Vec<i32> = pool.token_seq(inputs[0].expect_token_seq()).to_vec();
        let handle = pool.alloc_field(0.0);
        let n_vocab = pool.n_vocab();

        let mut counts = vec![0u32; n_vocab];
        for token in history {
            if let Ok(index) = usize::try_from(token) {
                if index < n_vocab {
                    counts[index] += 1;
                }
            }
        }

        let field = pool.field_mut(handle);
        for (token, count) in counts.into_iter().enumerate() {
            if count == 0 {
                continue;
            }
            // Negative because a field is *added* to a logit, and a penalty
            // makes a token less likely.
            field[token] = -(presence + frequency * count as f32);
        }

        outputs.emit(Signal::Field(handle));
        Ok(())
    }
}

// -------------------------------------------------------------------- Apply

choice_param! {
    /// What to do when a field empties the candidate set (section 4.3).
    pub enum OnEmpty {
        /// Fail the request. The default, because an empty set means nothing
        /// downstream can sample and the cause is worth knowing.
        Error => "error",
        /// Leave the set as it was.
        Ignore => "ignore",
        /// Keep the single best candidate, whatever the field said.
        KeepTop1 => "keep_top_1",
    }
}

/// Adds a field to a candidate set, in logit space.
pub static APPLY: NodeDeclaration = NodeDeclaration {
    type_name: "Apply",
    summary: "Adds a field to every candidate's logit.",
    role: NodeRole::Ordinary,
    contract: Contract {
        // Every candidate gets a *different* addend, so anything can overtake
        // anything. This is the node that makes `preserves_sorting` a
        // declaration rather than something inferable.
        preserves_sorting: false,
        preserves_normalization: false,
        ..Contract::PURE
    },
    cost_class: CostClass::Free,
    params: &[ParamSpec {
        name: "on_empty",
        ty: ParamType::Choice {
            default: OnEmpty::Error.variant(),
            variants: OnEmpty::VARIANTS,
        },
        description: "What to do if nothing survives.",
    }],
    factory: |config| {
        Ok(Box::new(Apply {
            on_empty: config.choice_as("on_empty"),
        }))
    },
};

static APPLY_PORTS: Ports = Ports::fixed(
    &[
        PortSpec::new("dist", SignalKind::Dist, "Candidates."),
        PortSpec::reads("field", SignalKind::Field, "What to add."),
    ],
    &[PortSpec::new(
        "out",
        SignalKind::Dist,
        "The adjusted candidates.",
    )],
);

struct Apply {
    on_empty: OnEmpty,
}

impl Node for Apply {
    fn declaration(&self) -> &'static NodeDeclaration {
        &APPLY
    }

    fn ports(&self) -> &Ports {
        &APPLY_PORTS
    }

    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let dist = inputs[0].expect_dist();
        let field: Vec<f32> = pool.field(inputs[1].expect_field()).to_vec();

        // Kept in case every candidate turns out to be inadmissible, which is
        // the whole reason `on_empty` exists.
        let best = pool
            .dist(dist)
            .entries
            .iter()
            .max_by(|a, b| a.logit.total_cmp(&b.logit))
            .copied();

        let set = pool.dist_mut(dist);
        for candidate in &mut set.entries {
            if let Some(offset) = field.get(candidate.id as usize) {
                candidate.logit += offset;
            }
        }
        // A field carrying -inf removes a candidate outright, which is how a
        // mask expressed as a field bans a token.
        set.entries.retain(|candidate| candidate.logit.is_finite());
        set.normalized = false;

        if set.is_empty() {
            match self.on_empty {
                OnEmpty::Error => return Err(ctx.empty_distribution("the field")),
                OnEmpty::Ignore => {}
                OnEmpty::KeepTop1 => {
                    if let Some(best) = best {
                        set.entries.push(best);
                    }
                }
            }
        }

        outputs.emit(Signal::Dist(dist));
        Ok(())
    }
}
