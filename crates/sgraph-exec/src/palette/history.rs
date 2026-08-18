//! Committed tokens, remembered (sections 4.3, 6.5).

use std::collections::VecDeque;

use sgraph_format::{Range, SignalKind};

use crate::node::{
    Contract, CostClass, EvalCtx, EvalError, Node, NodeCtx, NodeDeclaration, NodeRole, Outputs,
    PortSpec, Ports,
};
use crate::params::{ParamSpec, ParamType};
use crate::pool::SignalPool;
use crate::signal::{Signal, TokenId};

/// How far back any instance can remember. The buffer is sized to this so that
/// a `window` driven by an edge cannot ask for more history than was kept.
const MAX_WINDOW: usize = 8192;

/// A ring buffer of committed tokens.
///
/// The only stateful node in the penalty decomposition, and the one place
/// `accept` does any work. `PenaltyField` downstream is a pure function of what
/// this emits, so a discarded speculation has nothing to unwind there -- which
/// is the point of splitting them.
pub static ACCEPT_HISTORY: NodeDeclaration = NodeDeclaration {
    type_name: "AcceptHistory",
    summary: "The tokens committed so far.",
    role: NodeRole::Ordinary,
    contract: Contract {
        is_stateful: true,
        ..Contract::PURE
    },
    cost_class: CostClass::Free,
    params: &[ParamSpec {
        name: "window",
        ty: ParamType::Int {
            default: 64,
            range: Range {
                min: 0.0,
                max: MAX_WINDOW as f64,
            },
        },
        description: "How many recent tokens to emit.",
    }],
    factory: |_| Ok(Box::new(AcceptHistory)),
};

static HISTORY_PORTS: Ports = Ports::fixed(
    &[],
    &[PortSpec::new(
        "out",
        SignalKind::TokenSeq,
        "Recent committed tokens, oldest first.",
    )],
);

/// Everything this instance has been told about, newest last.
///
/// Bounded by [`MAX_WINDOW`] rather than by the `window` parameter, because
/// that parameter may be signal-driven: a graph that widens its window
/// mid-generation should see the history it would have had, not a buffer that
/// happened to be trimmed to yesterday's setting.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct History {
    tokens: VecDeque<TokenId>,
}

struct AcceptHistory;

impl Node for AcceptHistory {
    fn declaration(&self) -> &'static NodeDeclaration {
        &ACCEPT_HISTORY
    }

    fn ports(&self) -> &Ports {
        &HISTORY_PORTS
    }

    fn init_state(&self) -> Option<Box<dyn crate::state::NodeState>> {
        Some(Box::new(History::default()))
    }

    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        _inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let window = ctx.params().int("window").max(0) as usize;
        let history = ctx.state::<History>();

        let handle = pool.alloc_token_seq();
        let recent = pool.token_seq_mut(handle);
        recent.extend(
            history
                .tokens
                .iter()
                .skip(history.tokens.len().saturating_sub(window)),
        );

        outputs.emit(Signal::TokenSeq(handle));
        Ok(())
    }

    fn accept(&self, ctx: &mut NodeCtx<'_>, token: TokenId) {
        // One token, in order. The executor drives the fold (section 4.3), so
        // this cannot see a chunk out of order even if it wanted to.
        let history = ctx.state_mut::<History>();
        history.tokens.push_back(token);
        while history.tokens.len() > MAX_WINDOW {
            history.tokens.pop_front();
        }
    }
}

// ------------------------------------------------------------- test-only

/// Emits a fixed proposal every evaluation, including an empty one.
///
/// Section 9 asks for a synthetic multi-token source in M0 so the
/// variable-length commit path is exercised without waiting for `NGramDraft`,
/// and so the stall guard has something that actually stalls. It is in the
/// palette rather than in a test file because the commit tests are integration
/// tests and need a registered node type, and because a workflow that reproduces
/// a stall is worth being able to check in.
///
/// `stride` exists because a chunk of one repeated token cannot put a *stop*
/// token anywhere except the front, and a stop landing in the middle of a chunk
/// is precisely the case section 4.6 asks the commit path to get right.
pub static MULTI_TOKEN_SOURCE: NodeDeclaration = NodeDeclaration {
    type_name: "MultiTokenSource",
    summary: "Test-only: proposes a fixed number of tokens, possibly none.",
    role: NodeRole::Ordinary,
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[
        ParamSpec {
            name: "count",
            ty: ParamType::Int {
                default: 1,
                // Zero is the point: a zero-length commit is a legal value
                // (D11), and the stall guard exists because it does not advance
                // the sequence.
                range: Range {
                    min: 0.0,
                    max: 64.0,
                },
            },
            description: "How many tokens to propose.",
        },
        ParamSpec {
            name: "token",
            ty: ParamType::Int {
                default: 1,
                range: Range {
                    min: 0.0,
                    max: 1.0e6,
                },
            },
            description: "The first token of the proposal.",
        },
        ParamSpec {
            name: "stride",
            ty: ParamType::Int {
                default: 0,
                range: Range {
                    min: 0.0,
                    max: 1.0e6,
                },
            },
            description: "How much each successive token increases by.",
        },
    ],
    factory: |_| Ok(Box::new(MultiTokenSource)),
};

static MULTI_TOKEN_PORTS: Ports = Ports::fixed(
    &[],
    &[PortSpec::new(
        "out",
        SignalKind::TokenSeq,
        "The proposal, of any length including zero.",
    )],
);

struct MultiTokenSource;

impl Node for MultiTokenSource {
    fn declaration(&self) -> &'static NodeDeclaration {
        &MULTI_TOKEN_SOURCE
    }

    fn ports(&self) -> &Ports {
        &MULTI_TOKEN_PORTS
    }

    fn apply(
        &self,
        ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        _inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let count = ctx.params().int("count").max(0) as usize;
        let first = ctx.params().int("token") as TokenId;
        let stride = ctx.params().int("stride") as TokenId;

        let handle = pool.alloc_token_seq();
        pool.token_seq_mut(handle)
            .extend((0..count as TokenId).map(|step| first + step * stride));

        outputs.emit(Signal::TokenSeq(handle));
        Ok(())
    }
}
