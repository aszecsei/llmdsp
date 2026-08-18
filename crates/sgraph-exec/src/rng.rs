//! Per-instance RNG streams (section 6.5, "Seeding").
//!
//! One stream per node instance, derived from `(request_seed, instance_path)`.
//! Two properties follow from deriving rather than splitting sequentially:
//!
//! - **Adding a node elsewhere does not perturb an existing node's stream.**
//!   Section 8's refactor-safety criterion -- extract a region into a subgraph,
//!   embed it, get byte-identical output -- is exactly this property. A
//!   sequentially-split scheme would tie every stream to graph traversal order,
//!   and extraction changes that order.
//! - **A discarded speculation must not shift the committed trajectory.** Stream
//!   position is part of checkpointed state, so a speculative branch that
//!   consumed randomness rewinds with everything else.
//!
//! ChaCha8 is used because it seeks: `set_word_pos` restores an exact position
//! rather than replaying, which is what makes checkpoint/restore O(1) instead of
//! O(tokens consumed).

use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sha2::{Digest, Sha256};

use crate::path::InstancePath;

/// Domain separation tag for stream derivation.
///
/// Versioned because it is *the* input to every stochastic node: changing the
/// derivation changes every generated token on every existing seed. If it ever
/// needs to change, bump the version rather than editing in place, so a golden
/// output that suddenly differs points at this constant.
const DERIVATION_DOMAIN: &[u8] = b"sgraph.rng.v1";

/// A position in a stream, in 32-bit words. Part of checkpointed state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct StreamPosition(u128);

impl StreamPosition {
    pub const START: Self = Self(0);
}

/// One node instance's random stream.
///
/// Implements [`RngCore`], so nodes use the ordinary `rand` combinators and
/// never see the derivation or the seeking.
#[derive(Debug, Clone)]
pub struct StreamRng {
    inner: ChaCha8Rng,
}

impl StreamRng {
    /// Derives this instance's stream. The hash is what decouples streams from
    /// each other: flipping any bit of the seed or any byte of the path gives an
    /// unrelated key, so no ordering relationship between instances survives.
    pub fn derive(request_seed: u64, path: &InstancePath) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(DERIVATION_DOMAIN);
        // The seed is fixed-width and the path is length-prefixed, so the
        // concatenation is injective: no (seed, path) pair can produce the same
        // byte string as another, and appending a field later cannot alias
        // either.
        hasher.update(request_seed.to_le_bytes());
        hasher.update((path.as_str().len() as u64).to_le_bytes());
        hasher.update(path.as_str().as_bytes());
        let seed: [u8; 32] = hasher.finalize().into();

        Self { inner: ChaCha8Rng::from_seed(seed) }
    }

    pub fn position(&self) -> StreamPosition {
        StreamPosition(self.inner.get_word_pos())
    }

    /// Seeks to a previously recorded position. Skipped when already there,
    /// because seeking forces a block regeneration and restore runs over every
    /// node whether it drew randomness or not.
    pub fn seek(&mut self, position: StreamPosition) {
        if self.position() != position {
            self.inner.set_word_pos(position.0);
        }
    }

    /// Returns to the start of the stream. This is what `reset` on request start
    /// means for randomness (section 6.5).
    pub fn rewind(&mut self) {
        self.seek(StreamPosition::START);
    }
}

impl RngCore for StreamRng {
    fn next_u32(&mut self) -> u32 {
        self.inner.next_u32()
    }

    fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        self.inner.fill_bytes(dst);
    }
}
