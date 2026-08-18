//! llama.cpp behind the executor's [`Backend`] trait (sections 6.3, 7).
//!
//! The dependency points this way on purpose. `sgraph-exec` defines the trait
//! and never depends on this crate, so almost the entire M0 suite runs against
//! `FakeBackend` in milliseconds with no GGUF and no GPU. This module is the
//! only place the two meet.
//!
//! # What this adapter owns that the wrapper does not
//!
//! Sequence *slots*. `Context` will copy, truncate, and clear any sequence id
//! it is handed; deciding which ids exist, which one is live, and which are
//! free for speculation is policy, and policy belongs here. `n_seq_max` is
//! fixed when the context is created, which is what makes section 4.4's
//! lookahead depth static rather than something a graph can ask for at run
//! time.
//!
//! # Positions are not tracked twice
//!
//! [`Backend::position`] reads `llama_memory_seq_pos_max` rather than a counter
//! this struct keeps. The executor asserts that number against what it
//! committed on every iteration, and a mirrored count would only ever agree
//! with itself -- the assertion is worth having precisely because it compares
//! against the model's own idea of the sequence.

use std::collections::BTreeSet;

use sgraph_exec::{Backend, BackendError, Capabilities, LogitsFor, SeqId, TokenId};
use sha2::{Digest, Sha256};

use crate::error::LlamaError;
use crate::{Context, Model, OutputPositions, Vocab};

/// The sequence carrying committed tokens. Slot zero by convention, so a
/// context created with `n_seq_max = 1` is a perfectly good non-speculating
/// backend rather than a special case.
const LIVE: SeqId = 0;

pub struct LlamaBackend<'m> {
    context: Context<'m>,
    capabilities: Capabilities,
    /// Sequence slots currently in use, always including [`LIVE`].
    allocated: BTreeSet<SeqId>,
    /// What the last decode asked for, which is how a row index maps back to a
    /// position in that batch.
    last_request: LogitsFor,
    /// Tokens in the last decoded batch. With [`LogitsFor::All`] this is also
    /// the number of rows.
    last_batch: usize,
}

impl<'m> LlamaBackend<'m> {
    /// Wraps a context, deriving the capabilities a workflow is checked
    /// against (section 6.3).
    ///
    /// Takes the model as well as the context because the vocabulary
    /// fingerprint is a property of the model, and computing it is the one
    /// non-trivial thing that happens here.
    pub fn new(model: &'m Model, context: Context<'m>) -> Self {
        let vocab = model.vocab();
        Self {
            capabilities: Capabilities {
                n_vocab: vocab.n_tokens() as usize,
                vocab_fingerprint: fingerprint(&vocab),
                max_parallel_sequences: context.n_seq_max(),
                // llama.cpp copies sequences for every architecture it exposes
                // through `seq_cp`. Section 4.4 flags recurrent models as the
                // case that may not hold, and this flag is where that would be
                // reported once it has actually been tried against one.
                supports_scratch_sequences: true,
            },
            context,
            allocated: BTreeSet::from([LIVE]),
            last_request: LogitsFor::Last,
            last_batch: 0,
        }
    }

    /// The wrapped context, for the things above the sampler layer that are
    /// nobody else's business -- tokenizing a prompt, rendering a token.
    pub fn context(&self) -> &Context<'m> {
        &self.context
    }

    fn check(&self, seq: SeqId) -> Result<(), BackendError> {
        if self.allocated.contains(&seq) {
            return Ok(());
        }
        Err(BackendError::UnknownSequence { seq })
    }

    /// The lowest free slot, or `None` when every one is in use.
    fn free_slot(&self) -> Option<SeqId> {
        (0..self.capabilities.max_parallel_sequences).find(|slot| !self.allocated.contains(slot))
    }
}

impl Backend for LlamaBackend<'_> {
    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn live(&self) -> SeqId {
        LIVE
    }

    fn decode(
        &mut self,
        seq: SeqId,
        tokens: &[TokenId],
        wants: LogitsFor,
    ) -> Result<usize, BackendError> {
        self.check(seq)?;
        if tokens.is_empty() {
            return Err(BackendError::EmptyBatch);
        }

        let at = self.context.sequence_length(seq as i32);
        let rows = self
            .context
            .decode(
                seq as i32,
                tokens,
                at as i32,
                match wants {
                    LogitsFor::Last => OutputPositions::Last,
                    LogitsFor::All => OutputPositions::All,
                },
            )
            .map_err(refused)?;

        self.last_request = wants;
        self.last_batch = tokens.len();
        Ok(rows)
    }

    fn logits(&self, row: usize) -> &[f32] {
        // Rows are stored in batch order, so a row index is a batch index --
        // except for `Last`, where the single row belongs to the final token
        // and -1 names it without the caller doing that arithmetic.
        let index = match self.last_request {
            LogitsFor::Last => {
                assert_eq!(
                    row, 0,
                    "the last decode asked for one row and was asked for row {row}"
                );
                -1
            }
            LogitsFor::All => {
                assert!(
                    row < self.last_batch,
                    "the last decode produced {} rows and was asked for row {row}",
                    self.last_batch
                );
                row as i32
            }
        };
        self.context
            .logits_ith(index)
            .unwrap_or_else(|error| panic!("executor bug: {error}"))
    }

    fn fork(&mut self, from: SeqId) -> Result<SeqId, BackendError> {
        self.check(from)?;
        if !self.capabilities.supports_scratch_sequences {
            return Err(BackendError::ScratchUnsupported);
        }

        let slot = self.free_slot().ok_or(BackendError::NoScratchSequence {
            max: self.capabilities.max_parallel_sequences,
        })?;
        self.context.copy_sequence(from as i32, slot as i32);
        self.allocated.insert(slot);
        Ok(slot)
    }

    fn release(&mut self, seq: SeqId) -> Result<(), BackendError> {
        self.check(seq)?;
        if seq == LIVE {
            return Err(BackendError::Refused {
                reason: "the live sequence carries the committed tokens and is not a fork to \
                         discard"
                    .to_string(),
            });
        }
        self.context.clear_sequence(seq as i32);
        self.allocated.remove(&seq);
        Ok(())
    }

    fn truncate(&mut self, seq: SeqId, position: usize) -> Result<(), BackendError> {
        self.check(seq)?;

        let length = self.context.sequence_length(seq as i32);
        if position > length {
            return Err(BackendError::PositionPastEnd {
                seq,
                length,
                position,
            });
        }
        if !self.context.truncate_sequence(seq as i32, position) {
            return Err(refused(LlamaError::PartialRemovalUnsupported {
                seq,
                position,
            }));
        }
        Ok(())
    }

    fn position(&self, seq: SeqId) -> Result<usize, BackendError> {
        self.check(seq)?;
        Ok(self.context.sequence_length(seq as i32))
    }
}

fn refused(error: LlamaError) -> BackendError {
    BackendError::Refused {
        reason: error.to_string(),
    }
}

/// Identifies the vocabulary a `dist`, `field`, or `mask` is scoped to
/// (section 4.2).
///
/// Over the token pieces rather than over the model file: two quantizations of
/// one model share a vocabulary and should compare equal, and a fine-tune that
/// adds tokens should not. Lengths are hashed alongside the bytes so that
/// adjacent pieces cannot be re-split into the same stream.
fn fingerprint(vocab: &Vocab<'_>) -> String {
    let count = vocab.n_tokens();
    let mut digest = Sha256::new();
    digest.update(b"sgraph.vocab.v1");
    digest.update(count.to_le_bytes());
    for token in 0..count {
        let piece = vocab.token_to_piece(token);
        digest.update((piece.len() as u32).to_le_bytes());
        digest.update(piece.as_bytes());
    }
    format!("sha256:{:x}", digest.finalize())
}
