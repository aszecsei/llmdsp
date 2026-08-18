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
    Candidate, Contract, CostClass, EvalCtx, EvalError, FakeBackend, NameSpace, Node, NodeConfig,
    NodeCtx, NodeDeclaration, NodeRegistry, NodeRole, NodeState, Outputs, ParamSpec, ParamType,
    PortSpec, Ports, Signal, SignalPool, SortRequirement, TokenId,
};
use sgraph_format::{Range, SignalKind};

/// A backend for a test that does not care what the distribution is. Fresh
/// each time, so nothing leaks between assertions.
pub fn backend() -> FakeBackend {
    FakeBackend::new(N_VOCAB)
}

/// Small enough to read in a failure message, large enough that a gate has
/// something to gate.
pub const N_VOCAB: usize = 32;

/// A registry holding every fixture node below.
pub fn registry() -> NodeRegistry {
    let mut registry = NodeRegistry::new();
    registry
        .register(&COUNTER)
        .register(&SCALE)
        .register(&ROLL)
        .register(&REQUIRE_NON_EMPTY)
        .register(&LOGITS)
        .register(&SAMPLE)
        .register(&OUTPUT)
        .register(&MULTI_TOKEN)
        .register(&ACCEPT_ONE)
        .register(&INPUT)
        .register(&DIST_OUTPUT)
        .register(&SPLIT)
        .register(&TOP_K)
        .register(&TOP_P)
        .register(&PENALTY)
        .register(&TRIM_TAIL)
        .register(&PROBE)
        .register(&PROBE_THROUGH)
        .register(&COUNTED);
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
        self.accepted.iter().fold(1i64, |acc, &token| {
            (acc * 31 + i64::from(token)) % 1_000_003
        }) as f32
    }
}

pub static COUNTER: NodeDeclaration = NodeDeclaration {
    type_name: "TestCounter",
    summary: "Emits how many tokens have been committed since reset.",
    role: NodeRole::Ordinary,
    contract: Contract {
        is_stateful: true,
        ..Contract::PURE
    },
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| Ok(Box::new(Counter)),
};

static COUNTER_PORTS: Ports = Ports::fixed(
    &[],
    &[
        PortSpec::new("count", SignalKind::Scalar, "Tokens committed so far."),
        PortSpec::new(
            "digest",
            SignalKind::Scalar,
            "Order-sensitive fold over those tokens.",
        ),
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
    role: NodeRole::Ordinary,
    // Temperature's shape: every logit scaled by the same non-negative factor,
    // so the biggest stays the biggest and a sort upstream survives.
    contract: Contract {
        preserves_sorting: true,
        ..Contract::PURE
    },
    cost_class: CostClass::Free,
    params: &[ParamSpec {
        name: "factor",
        ty: ParamType::Float {
            default: 1.0,
            range: Range { min: 0.0, max: 8.0 },
        },
        description: "Logit multiplier.",
    }],
    factory: |_| Ok(Box::new(Scale)),
};

static SCALE_PORTS: Ports = Ports::fixed(
    &[PortSpec::new(
        "dist",
        SignalKind::Dist,
        "Candidates to scale.",
    )],
    &[PortSpec::new(
        "dist",
        SignalKind::Dist,
        "The same candidates, scaled.",
    )],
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
    role: NodeRole::Ordinary,
    contract: Contract {
        is_stochastic: true,
        ..Contract::PURE
    },
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| Ok(Box::new(Roll)),
};

static ROLL_PORTS: Ports = Ports::fixed(
    &[],
    &[PortSpec::new(
        "value",
        SignalKind::Scalar,
        "The drawn value.",
    )],
);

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

sgraph_exec::choice_param! {
    /// Section 4.3's `on_empty`, in the smallest node that can carry it.
    ///
    /// Declared through the macro so the variant list the parameter advertises
    /// and the enum the factory matches on come from one source.
    pub enum OnEmpty {
        Error => "error",
        Ignore => "ignore",
    }
}

pub static REQUIRE_NON_EMPTY: NodeDeclaration = NodeDeclaration {
    type_name: "TestRequireNonEmpty",
    summary: "Passes a dist through, optionally failing when it is empty.",
    role: NodeRole::Ordinary,
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[ParamSpec {
        name: "on_empty",
        ty: ParamType::Choice {
            default: OnEmpty::Error.variant(),
            variants: OnEmpty::VARIANTS,
        },
        description: "What to do when the candidate set is empty.",
    }],
    factory: |config| {
        // A typed enum, not a string compared on every evaluation. The match in
        // `apply` is exhaustive, so adding a variant to the declaration without
        // handling it is a compile error.
        Ok(Box::new(RequireNonEmpty {
            on_empty: config.choice_as("on_empty"),
        }))
    },
};

static REQUIRE_NON_EMPTY_PORTS: Ports = Ports::fixed(
    &[PortSpec::new(
        "dist",
        SignalKind::Dist,
        "Candidates to check.",
    )],
    &[PortSpec::new(
        "dist",
        SignalKind::Dist,
        "The same candidates.",
    )],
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

/// Explicit `dist` fan-out (section 4.2). Two copies, so the cost is a node on
/// the canvas rather than something the runtime does silently.
pub static SPLIT: NodeDeclaration = NodeDeclaration {
    type_name: "TestSplit",
    summary: "Copies a dist so it can feed two consumers.",
    role: NodeRole::Ordinary,
    contract: Contract::PURE,
    cost_class: CostClass::Copy,
    params: &[],
    factory: |_| Ok(Box::new(Split)),
};

static SPLIT_PORTS: Ports = Ports::fixed(
    &[PortSpec::new(
        "dist",
        SignalKind::Dist,
        "Candidates to copy.",
    )],
    &[
        PortSpec::new("a", SignalKind::Dist, "The first copy."),
        PortSpec::new("b", SignalKind::Dist, "The second copy."),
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
        outputs.emit(Signal::Dist(pool.copy_dist(source)));
        outputs.emit(Signal::Dist(source));
        Ok(())
    }
}

// ------------------------------------------------------- misbehaving nodes

/// Emits nothing, though it declares an output port. D11 says every edge
/// carries a value on every evaluation, so this must be caught.
pub static SILENT: NodeDeclaration = NodeDeclaration {
    type_name: "TestSilent",
    summary: "Declares an output port and never writes it.",
    role: NodeRole::Ordinary,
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
    role: NodeRole::Ordinary,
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
    role: NodeRole::Ordinary,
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
    registry
        .instantiate(&NodeConfig::new(declaration, path))
        .expect("fixture builds")
}

/// A stream key for a node with no uid and no enclosing salted subgraph -- the
/// shape a plain hand-written workflow produces.
pub fn key_by_id(id: &str) -> sgraph_exec::StreamKey {
    sgraph_exec::StreamKey::unsalted(sgraph_format::Identity::Named(id))
}

// ------------------------------------------------------------- sorting
//
// Enough of the gate and field shapes to exercise section 6.5's insertion and
// elision without waiting for the real palette.

/// Keeps the 40 largest. Needs them found and ordered; leaves what survives in
/// order.
pub static TOP_K: NodeDeclaration = NodeDeclaration {
    type_name: "TestTopK",
    summary: "Keeps the 40 largest candidates.",
    role: NodeRole::Ordinary,
    contract: Contract {
        sort: SortRequirement::Top(40),
        preserves_sorting: true,
        ..Contract::PURE
    },
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| {
        Ok(Box::new(PassThrough {
            declaration: &TOP_K,
        }))
    },
};

/// A wider gate, so a chain of the two can be served by one sort.
pub static TOP_P: NodeDeclaration = NodeDeclaration {
    type_name: "TestTopP",
    summary: "Keeps candidates up to a cumulative mass, needing 100 in order.",
    role: NodeRole::Ordinary,
    contract: Contract {
        sort: SortRequirement::Top(100),
        preserves_sorting: true,
        ..Contract::PURE
    },
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| {
        Ok(Box::new(PassThrough {
            declaration: &TOP_P,
        }))
    },
};

/// Adds a different number to each candidate, so anything can overtake
/// anything. The reason `preserves_sorting` has to be declared rather than
/// assumed.
pub static PENALTY: NodeDeclaration = NodeDeclaration {
    type_name: "TestPenalty",
    summary: "Adds a per-candidate penalty, which can reorder.",
    role: NodeRole::Ordinary,
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| {
        Ok(Box::new(PassThrough {
            declaration: &PENALTY,
        }))
    },
};

/// Reads the tail rather than the head, so its demand cannot merge with a
/// `Top` one.
pub static TRIM_TAIL: NodeDeclaration = NodeDeclaration {
    type_name: "TestTrimTail",
    summary: "Reads the 20 smallest candidates.",
    role: NodeRole::Ordinary,
    contract: Contract {
        sort: SortRequirement::Bottom(20),
        preserves_sorting: true,
        ..Contract::PURE
    },
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| {
        Ok(Box::new(PassThrough {
            declaration: &TRIM_TAIL,
        }))
    },
};

static DIST_THROUGH_PORTS: Ports = Ports::fixed(
    &[PortSpec::new("dist", SignalKind::Dist, "Candidates in.")],
    &[PortSpec::new("dist", SignalKind::Dist, "Candidates out.")],
);

struct PassThrough {
    declaration: &'static NodeDeclaration,
}

impl Node for PassThrough {
    fn declaration(&self) -> &'static NodeDeclaration {
        self.declaration
    }

    fn ports(&self) -> &Ports {
        &DIST_THROUGH_PORTS
    }

    fn apply(
        &self,
        _ctx: &mut EvalCtx<'_>,
        _pool: &mut SignalPool,
        inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        outputs.emit(inputs[0]);
        Ok(())
    }
}

// ------------------------------------------------------- structural roles
//
// Root conformance (section 4.6) is stated in terms of Logits sources and
// Output sinks. The validator matches on NodeRole rather than on type names,
// so these three stand in for the real palette without it existing yet.

pub static LOGITS: NodeDeclaration = NodeDeclaration {
    type_name: "TestLogits",
    summary: "Stands in for a forward pass on a bound context.",
    role: NodeRole::LogitsSource,
    contract: Contract::PURE,
    cost_class: CostClass::Decode,
    params: &[],
    factory: |_| Ok(Box::new(Logits)),
};

static LOGITS_PORTS: Ports = Ports::fixed(
    &[],
    &[PortSpec::new(
        "dist",
        SignalKind::Dist,
        "The model's distribution.",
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
        // Reads the row the executor already decoded, rather than running a
        // pass of its own. Section 7 puts the decode loop above the sampler
        // layer, so a source consumes what the runtime produced.
        let handle = pool.alloc_dist();
        let row: Vec<f32> = ctx.backend().logits(0).to_vec();
        let candidates = &mut pool.dist_mut(handle).entries;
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

/// `dist -> token_seq` of length one. Stochastic, so it also exercises the
/// stream-key uniqueness check.
pub static SAMPLE: NodeDeclaration = NodeDeclaration {
    type_name: "TestSample",
    summary: "Draws one token from a distribution.",
    role: NodeRole::Ordinary,
    contract: Contract {
        is_stochastic: true,
        ..Contract::PURE
    },
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| Ok(Box::new(Sample)),
};

static SAMPLE_PORTS: Ports = Ports::fixed(
    &[PortSpec::new(
        "dist",
        SignalKind::Dist,
        "Candidates to draw from.",
    )],
    &[PortSpec::exactly_one("token", "The drawn token.")],
);

struct Sample;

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
        let token = ctx.rng().next_u32() as TokenId;
        // Not released here: liveness is scheduled from the graph, so a node
        // freeing its own input would free it twice.
        let _ = inputs;
        outputs.emit(Signal::TokenSeq(pool.alloc_token_seq_from(&[token])));
        Ok(())
    }
}

pub static OUTPUT: NodeDeclaration = NodeDeclaration {
    type_name: "TestOutput",
    summary: "Binds a signal to the workflow's declared output.",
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
    factory: |_| Ok(Box::new(Output)),
};

/// A child's `dist` output. Same role; a separate fixture only because a port
/// carries one signal type and these tests need both.
pub static DIST_OUTPUT: NodeDeclaration = NodeDeclaration {
    type_name: "TestDistOutput",
    summary: "Binds a dist to the workflow's declared output.",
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
        Ok(Box::new(DistBoundary {
            ports: &DIST_OUT_PORTS,
        }))
    },
};

/// Surfaces a declared workflow input as a signal. Absent from root workflows,
/// which declare no inputs.
pub static INPUT: NodeDeclaration = NodeDeclaration {
    type_name: "TestInput",
    summary: "Surfaces a declared workflow input.",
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
        Ok(Box::new(DistBoundary {
            ports: &DIST_IN_PORTS,
        }))
    },
};

static DIST_OUT_PORTS: Ports = Ports::fixed(
    &[PortSpec::new(
        "in",
        SignalKind::Dist,
        "The signal to expose.",
    )],
    &[],
);

static DIST_IN_PORTS: Ports = Ports::fixed(
    &[],
    &[PortSpec::new(
        "out",
        SignalKind::Dist,
        "The exposed signal.",
    )],
);

/// Both boundary shapes. Spliced away during inlining, so `apply` runs only
/// when such a node sits at the root, where it is the executor's commit point.
struct DistBoundary {
    ports: &'static Ports,
}

impl Node for DistBoundary {
    fn declaration(&self) -> &'static NodeDeclaration {
        if self.ports.outputs().is_empty() {
            &DIST_OUTPUT
        } else {
            &INPUT
        }
    }

    fn ports(&self) -> &Ports {
        self.ports
    }

    fn apply(
        &self,
        _ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        match inputs.first() {
            Some(signal) => outputs.emit(*signal),
            None => outputs.emit(Signal::Dist(pool.alloc_dist())),
        }
        Ok(())
    }
}

static OUTPUT_PORTS: Ports = Ports::fixed(
    &[PortSpec::new(
        "in",
        SignalKind::TokenSeq,
        "What the executor commits.",
    )],
    &[],
);

struct Output;

impl Node for Output {
    fn declaration(&self) -> &'static NodeDeclaration {
        &OUTPUT
    }

    fn ports(&self) -> &Ports {
        &OUTPUT_PORTS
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

/// Emits a proposal of unbounded length -- section 9's synthetic multi-token
/// source, in the smallest form the arity check needs.
pub static MULTI_TOKEN: NodeDeclaration = NodeDeclaration {
    type_name: "TestMultiToken",
    summary: "Proposes several tokens at once.",
    role: NodeRole::Ordinary,
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| Ok(Box::new(MultiToken)),
};

static MULTI_TOKEN_PORTS: Ports = Ports::fixed(
    &[],
    &[PortSpec::new(
        "tokens",
        SignalKind::TokenSeq,
        "The proposal.",
    )],
);

struct MultiToken;

impl Node for MultiToken {
    fn declaration(&self) -> &'static NodeDeclaration {
        &MULTI_TOKEN
    }

    fn ports(&self) -> &Ports {
        &MULTI_TOKEN_PORTS
    }

    fn apply(
        &self,
        _ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        _inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        outputs.emit(Signal::TokenSeq(pool.alloc_token_seq_from(&[1, 2, 3])));
        Ok(())
    }
}

/// Means "the token", so its input declares `exactly_one`.
pub static ACCEPT_ONE: NodeDeclaration = NodeDeclaration {
    type_name: "TestAcceptOne",
    summary: "Reads a single token.",
    role: NodeRole::Ordinary,
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| Ok(Box::new(AcceptOne)),
};

static ACCEPT_ONE_PORTS: Ports = Ports::fixed(
    &[PortSpec::exactly_one("token", "Exactly one token.")],
    &[PortSpec::new("id", SignalKind::Scalar, "That token's id.")],
);

struct AcceptOne;

impl Node for AcceptOne {
    fn declaration(&self) -> &'static NodeDeclaration {
        &ACCEPT_ONE
    }

    fn ports(&self) -> &Ports {
        &ACCEPT_ONE_PORTS
    }

    fn apply(
        &self,
        _ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let tokens = pool.token_seq(inputs[0].expect_token_seq());
        let id = tokens.first().copied().unwrap_or_default();
        outputs.emit(Signal::Scalar(id as f32));
        Ok(())
    }
}

/// A dist stage with an int knob, for testing how a continuous signal reaches
/// a discrete parameter.
pub static COUNTED: NodeDeclaration = NodeDeclaration {
    type_name: "TestCounted",
    summary: "Passes a dist through, with an integer knob.",
    role: NodeRole::Ordinary,
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[ParamSpec {
        name: "count",
        ty: ParamType::Int {
            default: 1,
            range: sgraph_format::Range {
                min: 0.0,
                max: 64.0,
            },
        },
        description: "A discrete knob.",
    }],
    factory: |_| {
        Ok(Box::new(PassThrough {
            declaration: &COUNTED,
        }))
    },
};

// ------------------------------------------------------------ read-only taps
//
// A probe measures a candidate set and emits a number. It changes nothing, so
// its input port declares `Reads` and it can share a set with the one node
// allowed to write it.

pub static PROBE: NodeDeclaration = NodeDeclaration {
    type_name: "TestProbe",
    summary: "Measures a candidate set without changing it.",
    role: NodeRole::Ordinary,
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| {
        Ok(Box::new(Probe {
            declaration: &PROBE,
            ports: &PROBE_PORTS,
        }))
    },
};

/// The same, but its scalar can be wired onward -- enough to build a graph that
/// asks to run both before and after the writer.
pub static PROBE_THROUGH: NodeDeclaration = NodeDeclaration {
    type_name: "TestProbeThrough",
    summary: "A probe whose reading drives something downstream.",
    role: NodeRole::Ordinary,
    contract: Contract::PURE,
    cost_class: CostClass::Free,
    params: &[],
    factory: |_| {
        Ok(Box::new(Probe {
            declaration: &PROBE_THROUGH,
            ports: &PROBE_THROUGH_PORTS,
        }))
    },
};

/// A reader that also takes a scalar, so it can be made to depend on something
/// downstream of the writer it shares with -- the only way to ask for both
/// orders at once.
static PROBE_THROUGH_PORTS: Ports = Ports::fixed(
    &[
        PortSpec::reads("dist", SignalKind::Dist, "The set to measure."),
        PortSpec::new("gate", SignalKind::Scalar, "Anything this must run after."),
    ],
    &[PortSpec::new("out", SignalKind::Scalar, "The measurement.")],
);

static PROBE_PORTS: Ports = Ports::fixed(
    &[PortSpec::reads(
        "dist",
        SignalKind::Dist,
        "The set to measure.",
    )],
    &[PortSpec::new("out", SignalKind::Scalar, "The measurement.")],
);

struct Probe {
    declaration: &'static NodeDeclaration,
    ports: &'static Ports,
}

impl Node for Probe {
    fn declaration(&self) -> &'static NodeDeclaration {
        self.declaration
    }

    fn ports(&self) -> &Ports {
        self.ports
    }

    fn apply(
        &self,
        _ctx: &mut EvalCtx<'_>,
        pool: &mut SignalPool,
        inputs: &[Signal],
        outputs: &mut Outputs<'_>,
    ) -> Result<(), EvalError> {
        let set = pool.dist(inputs[0].expect_dist());
        outputs.emit(Signal::Scalar(set.len() as f32));
        Ok(())
    }
}
