//! A backend with no model behind it, for the tests that are about graph
//! semantics rather than about inference.
//!
//! Almost the whole M0 suite runs here: refactor safety, the checkpoint/restore
//! property test, the stall test. None of them needs a real distribution, all of
//! them need determinism, and running them in milliseconds with no GGUF and no
//! GPU is what makes them worth running on every commit.
//!
//! # Logits come from the sequence, not from a script
//!
//! The obvious fake serves a queue of prepared rows. That one is unusable here:
//! section 4.4 requires that a discarded speculation not shift the committed
//! trajectory, and a queue makes the *number of calls* observable, so forking
//! and throwing away a branch would change what the next committed token is.
//! The test would then fail against a fake that was wrong rather than a design
//! that was.
//!
//! So a row is a pure function of the tokens preceding it. Fork freely, decode
//! speculatively, discard: the live sequence sees exactly what it would have
//! seen. Where a test needs a specific distribution, [`FakeBackend::script`]
//! pins one to an exact prefix, which keeps that property.

use std::collections::BTreeMap;

use crate::backend::{Backend, BackendError, Capabilities, LogitsFor, SeqId};
use crate::signal::TokenId;

const LIVE: SeqId = 0;

/// FNV-1a. Chosen for being trivially reproducible across platforms and
/// toolchains, which `DefaultHasher` explicitly is not.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// SplitMix64's finalizer: every output bit depends on every input bit, which
/// is what the FNV accumulator alone does not give.
fn avalanche(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub struct FakeBackend {
    capabilities: Capabilities,
    sequences: BTreeMap<SeqId, Vec<TokenId>>,
    next_seq: SeqId,
    scripted: BTreeMap<Vec<TokenId>, Vec<f32>>,
    buffer: Vec<f32>,
    rows: usize,
    decodes: u64,
}

impl FakeBackend {
    /// A model with `n_vocab` tokens, four sequence slots, and scratch support.
    pub fn new(n_vocab: usize) -> Self {
        assert!(n_vocab > 0, "n_vocab must be positive, got {n_vocab}");
        Self {
            capabilities: Capabilities {
                n_vocab,
                vocab_fingerprint: format!("fake-{n_vocab}"),
                max_parallel_sequences: 4,
                supports_scratch_sequences: true,
            },
            sequences: BTreeMap::from([(LIVE, Vec::new())]),
            next_seq: LIVE + 1,
            scripted: BTreeMap::new(),
            buffer: Vec::new(),
            rows: 0,
            decodes: 0,
        }
    }

    pub fn with_parallel_sequences(mut self, sequences: u32) -> Self {
        assert!(sequences >= 1, "a backend needs at least the live sequence");
        self.capabilities.max_parallel_sequences = sequences;
        self
    }

    /// A model that cannot fork, so `Decode` is unavailable (section 6.3).
    pub fn without_scratch_sequences(mut self) -> Self {
        self.capabilities.supports_scratch_sequences = false;
        self
    }

    pub fn with_vocab_fingerprint(mut self, fingerprint: impl Into<String>) -> Self {
        self.capabilities.vocab_fingerprint = fingerprint.into();
        self
    }

    /// Pins the distribution that follows an exact token prefix.
    ///
    /// Still a function of the sequence, so the determinism the module docs
    /// describe survives.
    pub fn script(&mut self, prefix: &[TokenId], logits: Vec<f32>) -> &mut Self {
        assert_eq!(
            logits.len(),
            self.capabilities.n_vocab,
            "a scripted row must cover the whole vocabulary"
        );
        self.scripted.insert(prefix.to_vec(), logits);
        self
    }

    /// Forward passes run so far. Section 4.4 makes passes-per-token the figure
    /// that has to be legible, so tests assert on it directly.
    pub fn decodes(&self) -> u64 {
        self.decodes
    }

    /// The tokens a sequence holds, for a test that wants to see what commit
    /// and truncation actually did.
    pub fn sequence(&self, seq: SeqId) -> Result<&[TokenId], BackendError> {
        self.sequences
            .get(&seq)
            .map(Vec::as_slice)
            .ok_or(BackendError::UnknownSequence { seq })
    }

    /// The row that follows `prefix`, whatever produced it.
    fn row_into(&self, prefix: &[TokenId], out: &mut Vec<f32>) {
        if let Some(scripted) = self.scripted.get(prefix) {
            out.extend_from_slice(scripted);
            return;
        }

        let mut hash = FNV_OFFSET;
        for token in prefix {
            hash ^= *token as u64;
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        for token in 0..self.capabilities.n_vocab {
            // Avalanche before sampling the high bits. FNV alone does not carry
            // a difference in the low bits all the way up, so mixing the token
            // in with a single multiply produced 32 logits agreeing to five
            // decimal places -- a uniform distribution, against which every
            // gate keeps everything and no test of one means anything.
            let spread = avalanche(hash ^ (token as u64));
            out.push(((spread >> 40) as f32) / 1_048_576.0 - 8.0);
        }
    }
}

impl Backend for FakeBackend {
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
        if tokens.is_empty() {
            return Err(BackendError::EmptyBatch);
        }
        if !self.sequences.contains_key(&seq) {
            return Err(BackendError::UnknownSequence { seq });
        }

        let start = self.sequences[&seq].len();
        self.sequences
            .get_mut(&seq)
            .expect("checked above")
            .extend_from_slice(tokens);

        let sequence = self.sequences[&seq].clone();
        let rows: Vec<usize> = match wants {
            LogitsFor::Last => vec![sequence.len()],
            LogitsFor::All => (start + 1..=sequence.len()).collect(),
        };

        let mut buffer = std::mem::take(&mut self.buffer);
        buffer.clear();
        for end in &rows {
            self.row_into(&sequence[..*end], &mut buffer);
        }
        self.buffer = buffer;

        self.rows = rows.len();
        self.decodes += 1;
        Ok(self.rows)
    }

    #[track_caller]
    fn logits(&self, row: usize) -> &[f32] {
        assert!(
            row < self.rows,
            "the last forward pass produced {} rows, so row {row} was never computed",
            self.rows
        );
        let width = self.capabilities.n_vocab;
        &self.buffer[row * width..(row + 1) * width]
    }

    fn fork(&mut self, from: SeqId) -> Result<SeqId, BackendError> {
        if !self.capabilities.supports_scratch_sequences {
            return Err(BackendError::ScratchUnsupported);
        }
        let source = self
            .sequences
            .get(&from)
            .cloned()
            .ok_or(BackendError::UnknownSequence { seq: from })?;

        let max = self.capabilities.max_parallel_sequences;
        if self.sequences.len() as u32 >= max {
            return Err(BackendError::NoScratchSequence { max });
        }

        let seq = self.next_seq;
        self.next_seq += 1;
        self.sequences.insert(seq, source);
        Ok(seq)
    }

    fn release(&mut self, seq: SeqId) -> Result<(), BackendError> {
        if seq == LIVE {
            return Err(BackendError::Refused {
                reason: "the live sequence carries committed tokens and cannot be released"
                    .to_string(),
            });
        }
        self.sequences
            .remove(&seq)
            .map(|_| ())
            .ok_or(BackendError::UnknownSequence { seq })
    }

    fn truncate(&mut self, seq: SeqId, position: usize) -> Result<(), BackendError> {
        let tokens = self
            .sequences
            .get_mut(&seq)
            .ok_or(BackendError::UnknownSequence { seq })?;
        if position > tokens.len() {
            return Err(BackendError::PositionPastEnd {
                seq,
                length: tokens.len(),
                position,
            });
        }
        tokens.truncate(position);
        Ok(())
    }

    fn position(&self, seq: SeqId) -> Result<usize, BackendError> {
        self.sequences
            .get(&seq)
            .map(Vec::len)
            .ok_or(BackendError::UnknownSequence { seq })
    }
}
