//! Turning a distribution into a token (section 4.3).

use rand::Rng;
use sgraph_format::SignalKind;

use crate::choice_param;
use crate::node::{
    Contract, CostClass, EvalCtx, EvalError, Node, NodeDeclaration, NodeRole, Outputs, PortSpec,
    Ports,
};
use crate::params::{ParamSpec, ParamType};
use crate::pool::SignalPool;
use crate::signal::Signal;

choice_param! {
    /// How a token is drawn.
    pub enum SampleMode {
        /// In proportion to `p`. The ordinary case.
        Distribution => "dist",
        /// The largest logit, every time. Temperature zero, expressed as a mode
        /// rather than as a division by zero.
        Greedy => "greedy",
        /// Gumbel-max: add Gumbel noise to each logit and take the largest.
        /// Equivalent to `dist` in expectation, and reaches the same answer
        /// without needing normalized probabilities.
        Gumbel => "gumbel",
    }
}

/// Draws one token from a distribution.
pub static SAMPLE: NodeDeclaration = NodeDeclaration {
    type_name: "Sample",
    summary: "Draws one token.",
    role: NodeRole::Ordinary,
    contract: Contract {
        // Declared for the type, not the instance: `greedy` draws nothing, but
        // a contract describes what a node *might* do, and being wrong the
        // other way would leave a drawing node with no checkpoint slot.
        is_stochastic: true,
        ..Contract::PURE
    },
    cost_class: CostClass::Free,
    params: &[ParamSpec {
        name: "mode",
        ty: ParamType::Choice {
            default: SampleMode::Distribution.variant(),
            variants: SampleMode::VARIANTS,
        },
        description: "How to draw.",
    }],
    factory: |config| {
        Ok(Box::new(Sample {
            mode: config.choice_as("mode"),
        }))
    },
};

static SAMPLE_PORTS: Ports = Ports::fixed(
    // Reads: a draw does not change the set. Declaring it as a writer would
    // force a Split before any probe measuring the same set, which is exactly
    // the shape Mirostat needs.
    &[PortSpec::reads(
        "in",
        SignalKind::Dist,
        "Candidates to draw from.",
    )],
    &[PortSpec::exactly_one("out", "The drawn token.")],
);

struct Sample {
    mode: SampleMode,
}

impl Node for Sample {
    fn declaration(&self) -> &'static NodeDeclaration {
        &SAMPLE
    }

    fn ports(&self) -> &Ports {
        &SAMPLE_PORTS
    }

    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let handle = inputs[0].expect_dist();
        if pool.dist(handle).is_empty() {
            return Err(ctx.empty_distribution("the stage before this one"));
        }

        let token = match self.mode {
            SampleMode::Greedy => {
                let set = pool.dist(handle);
                set.entries
                    .iter()
                    .max_by(|a, b| a.logit.total_cmp(&b.logit))
                    .expect("checked non-empty")
                    .id
            }
            SampleMode::Gumbel => {
                // -ln(-ln(u)) added to each logit, then argmax. Needs no
                // normalization, which is why it is worth having alongside
                // `dist`.
                let mut best = (f32::NEG_INFINITY, 0);
                for index in 0..pool.dist(handle).len() {
                    let uniform: f32 = ctx.rng().random_range(f32::MIN_POSITIVE..1.0);
                    let noise = -(-uniform.ln()).ln();
                    let candidate = pool.dist(handle).entries[index];
                    let score = candidate.logit + noise;
                    if score > best.0 {
                        best = (score, candidate.id);
                    }
                }
                best.1
            }
            SampleMode::Distribution => {
                let set = pool.dist(handle);
                if !set.normalized {
                    return Err(ctx.not_normalized());
                }
                let target: f32 = ctx.rng().random_range(0.0..1.0);
                let set = pool.dist(handle);
                let mut cumulative = 0.0;
                let mut chosen = set.entries.last().expect("checked non-empty").id;
                for candidate in &set.entries {
                    cumulative += candidate.p;
                    if cumulative >= target {
                        chosen = candidate.id;
                        break;
                    }
                }
                chosen
            }
        };

        // The input is not released here. Buffer liveness is scheduled from
        // the graph (section 4.2), and a node freeing its own input would free
        // it twice.
        outputs.emit(Signal::TokenSeq(pool.alloc_token_seq_from(&[token])));
        Ok(())
    }
}
