//! Transparent taps on the `dist` path (section 4.3).
//!
//! A probe measures a candidate set and emits a number. It changes nothing, so
//! its input port declares `Reads` and it shares the set with whatever else
//! consumes it -- no `Split`, no copy. Charging a full candidate-array copy to
//! measure the thing this product exists to make visible would have been a poor
//! trade.
//!
//! All three need probabilities. Section 4.3 groups them as probes on the dist
//! path, and every one of them is a statement about mass rather than about
//! logits, so a `Softmax` has to have run.

use sgraph_format::SignalKind;

use crate::node::{
    Contract, CostClass, EvalCtx, EvalError, Node, NodeDeclaration, NodeRole, Outputs, PortSpec,
    Ports,
};
use crate::pool::SignalPool;
use crate::signal::Signal;

static PROBE_PORTS: Ports = Ports::fixed(
    &[PortSpec::reads(
        "in",
        SignalKind::Dist,
        "The set to measure.",
    )],
    &[PortSpec::new("out", SignalKind::Scalar, "The measurement.")],
);

/// Shannon entropy in bits.
///
/// The breadth of a distribution: zero when one token is certain, `log2(n)`
/// when `n` are equally likely.
pub static ENTROPY: NodeDeclaration = NodeDeclaration {
    type_name: "Entropy",
    summary: "How spread out the distribution is, in bits.",
    role: NodeRole::Ordinary,
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| Ok(Box::new(Entropy)),
};

struct Entropy;

impl Node for Entropy {
    fn declaration(&self) -> &'static NodeDeclaration {
        &ENTROPY
    }

    fn ports(&self) -> &Ports {
        &PROBE_PORTS
    }

    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let set = pool.dist(inputs[0].expect_dist());
        if !set.normalized {
            return Err(ctx.not_normalized());
        }

        // Terms at p = 0 contribute nothing and would be NaN, so they are
        // skipped rather than clamped.
        let bits: f32 = set
            .entries
            .iter()
            .filter(|candidate| candidate.p > 0.0)
            .map(|candidate| -candidate.p * candidate.p.log2())
            .sum();

        outputs.emit(Signal::Scalar(bits));
        Ok(())
    }
}

/// The probability of the most likely token.
pub static MAX_P: NodeDeclaration = NodeDeclaration {
    type_name: "Max-P",
    summary: "How likely the most likely token is.",
    role: NodeRole::Ordinary,
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| Ok(Box::new(MaxP)),
};

struct MaxP;

impl Node for MaxP {
    fn declaration(&self) -> &'static NodeDeclaration {
        &MAX_P
    }

    fn ports(&self) -> &Ports {
        &PROBE_PORTS
    }

    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let set = pool.dist(inputs[0].expect_dist());
        if !set.normalized {
            return Err(ctx.not_normalized());
        }
        outputs.emit(Signal::Scalar(set.peak_probability()));
        Ok(())
    }
}

/// How surprising a particular token was, in bits: `-log2 p`.
///
/// Takes the token as well as the set, which the other two do not. Section 4.3
/// groups it with them as a probe, but the quantity Mirostat controls is the
/// surprisal of the token that was actually *drawn* -- so it reads the set a
/// `Sample` drew from and the token it produced. Measuring the set alone would
/// give the surprisal of the peak, which is a different number and not the one
/// that closes the loop.
pub static SURPRISAL: NodeDeclaration = NodeDeclaration {
    type_name: "Surprisal",
    summary: "How surprising the drawn token was, in bits.",
    role: NodeRole::Ordinary,
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| Ok(Box::new(Surprisal)),
};

static SURPRISAL_PORTS: Ports = Ports::fixed(
    &[
        PortSpec::reads("in", SignalKind::Dist, "The set the token came from."),
        PortSpec::exactly_one("token", "The token to measure."),
    ],
    &[PortSpec::new(
        "out",
        SignalKind::Scalar,
        "Surprisal in bits.",
    )],
);

struct Surprisal;

impl Node for Surprisal {
    fn declaration(&self) -> &'static NodeDeclaration {
        &SURPRISAL
    }

    fn ports(&self) -> &Ports {
        &SURPRISAL_PORTS
    }

    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let set = pool.dist(inputs[0].expect_dist());
        if !set.normalized {
            return Err(ctx.not_normalized());
        }

        let tokens = pool.token_seq(inputs[1].expect_token_seq());
        // A zero-length proposal is a legal value (D11), and nothing was drawn,
        // so there is no surprisal to report. Zero is the honest answer: it is
        // what a certainty would have measured.
        let Some(token) = tokens.first().copied() else {
            outputs.emit(Signal::Scalar(0.0));
            return Ok(());
        };

        let probability = set
            .entries
            .iter()
            .find(|candidate| candidate.id == token)
            .map(|candidate| candidate.p)
            .unwrap_or(0.0);

        // A token a gate had already removed has probability zero and infinite
        // surprisal. Reporting infinity would poison a controller downstream,
        // so it is reported as the largest finite surprisal the set can carry.
        let bits = if probability > 0.0 {
            -probability.log2()
        } else {
            f32::MAX.log2()
        };

        outputs.emit(Signal::Scalar(bits));
        Ok(())
    }
}
