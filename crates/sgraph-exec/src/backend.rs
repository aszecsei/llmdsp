//! The inference backend, as the executor sees it (sections 6.3, 7).
//!
//! `sgraph-exec` never depends on `sgraph-llama`. Section 3.3 rules out other
//! backends as a *goal* while section 7 wants the contracts to port, and a trait
//! satisfies both at no cost. The real payoff is testing: [`FakeBackend`] runs
//! the entire M0 suite in milliseconds with no GGUF and no GPU, and the three
//! tests the PRD names as risk mitigations -- refactor safety, the
//! checkpoint/restore property test, the stall test -- are pure graph semantics
//! that want nothing else.
//!
//! # What sits above the sampler layer
//!
//! Section 7 is explicit that three things belong to the runtime rather than to
//! the backend's own sampler chain, and they are what this trait exposes:
//! multi-context sources, scratch sequence management, and variable-length
//! commit. Everything here is in service of one of those.
//!
//! # Logits are borrowed, and the borrow checker enforces it
//!
//! `decode` fills a buffer that the next `decode` overwrites -- llama.cpp works
//! exactly this way, and pretending otherwise would mean copying a
//! 128k-entry row per token. [`Backend::logits`] borrows `&self` while
//! [`Backend::decode`] takes `&mut self`, so holding a row across a decode is a
//! compile error rather than a subtly wrong distribution.

use crate::signal::TokenId;

/// A sequence in the backend's memory. The live one carries committed tokens;
/// the rest are scratch, forked for speculation (section 4.4).
pub type SeqId = u32;

/// What a model can do, checked against what a workflow requires (section 6.3).
///
/// Concrete fields rather than a bag of strings, because section 6.3 names
/// exactly these four and each is checked differently: a fingerprint must
/// match, a count must be sufficient, a flag must be present.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capabilities {
    pub n_vocab: usize,

    /// Identifies the vocabulary a `dist`, `field`, or `mask` is scoped to.
    /// Reserved in the type system for v2 multi-model work (section 4.2) and
    /// checked here against a workflow that pins one.
    pub vocab_fingerprint: String,

    /// Fixed when the context is created, which is what forces section 4.4's
    /// lookahead depth to be static: scratch sequences cannot be conjured
    /// mid-request.
    pub max_parallel_sequences: u32,

    /// Whether sequences can be forked at all. Gates `Decode`.
    pub supports_scratch_sequences: bool,
}

impl Capabilities {
    /// Scratch sequences available alongside the live one.
    pub fn scratch_slots(&self) -> u32 {
        if self.supports_scratch_sequences {
            self.max_parallel_sequences.saturating_sub(1)
        } else {
            0
        }
    }
}

/// Which positions in a batch should produce a distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitsFor {
    /// The final token only. The ordinary generation step, and the cheap case:
    /// asking for every row costs a full output projection per position.
    Last,
    /// Every token in the batch. What a lookahead branch reads, since section
    /// 4.4's `Decode` returns one distribution per input position.
    All,
}

#[derive(Debug, Clone, thiserror::Error, PartialEq)]
pub enum BackendError {
    #[error("sequence {seq} does not exist, or has already been released")]
    UnknownSequence { seq: SeqId },

    #[error(
        "no scratch sequence is free: the context was created with {max} parallel sequences, \
         and a workflow's lookahead depth is checked against that at load"
    )]
    NoScratchSequence { max: u32 },

    #[error("this model does not support scratch sequences, so it cannot fork one")]
    ScratchUnsupported,

    #[error("a forward pass needs at least one token")]
    EmptyBatch,

    #[error("sequence {seq} holds {length} tokens, so position {position} is past its end")]
    PositionPastEnd {
        seq: SeqId,
        length: usize,
        position: usize,
    },

    #[error("the backend refused a forward pass: {reason}")]
    Refused { reason: String },
}

/// One forward pass, and the sequence management around it.
///
/// Object-safe on purpose: the executor holds one behind a `&mut dyn Backend`
/// and nodes reach it through [`NodeCtx`](crate::NodeCtx).
pub trait Backend {
    fn capabilities(&self) -> &Capabilities;

    /// The sequence carrying committed tokens.
    fn live(&self) -> SeqId;

    /// Appends `tokens` to `seq` and runs one forward pass over them.
    ///
    /// Returns how many rows of logits were produced: one for `Last`, one per
    /// token for `All`. Invalidates every row from the previous call.
    fn decode(
        &mut self,
        seq: SeqId,
        tokens: &[TokenId],
        wants: LogitsFor,
    ) -> Result<usize, BackendError>;

    /// One row from the most recent [`decode`](Backend::decode), as
    /// `n_vocab` scores.
    ///
    /// Panics on a row the last decode did not produce: rows come from that
    /// call's own return value, so asking for another is an executor bug.
    fn logits(&self, row: usize) -> &[f32];

    /// A copy of `seq` that speculation can advance without disturbing it.
    ///
    /// Section 4.4 argues this may work where the retired `Rollback` node could
    /// not, because discarding a fork is whole-sequence removal rather than
    /// partial removal from the tail -- the operation recurrent architectures
    /// actually support. Unverified against Mamba and RWKV; the capability flag
    /// stays until it is.
    fn fork(&mut self, from: SeqId) -> Result<SeqId, BackendError>;

    /// Discards a forked sequence and returns its slot.
    fn release(&mut self, seq: SeqId) -> Result<(), BackendError>;

    /// Drops everything from `position` onward.
    ///
    /// The variable-length commit path (section 4.6): a stop sequence landing
    /// mid-chunk means tokens are already in memory past the cut, and they have
    /// to come back out.
    fn truncate(&mut self, seq: SeqId, position: usize) -> Result<(), BackendError>;

    /// How many tokens `seq` holds.
    fn position(&self, seq: SeqId) -> Result<usize, BackendError>;
}
