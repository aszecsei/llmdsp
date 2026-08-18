//! What a node's RNG stream keys on (sections 4.6, 6.5, 8).
//!
//! Not the instance path. The path is where a node *sits*, and that moves: wrap
//! a region in a subgraph and every enclosed node gains a segment. Section 8
//! requires exactly that edit to leave output byte-identical, so the path is the
//! wrong key -- see [`crate::path`], which still keys node *state*, where
//! structural position is the right answer because state is rebuilt per request
//! and never crosses an edit.
//!
//! A stream key is instead:
//!
//! 1. the salts of the enclosing subgraph instances, outermost first, **with
//!    unsalted instances omitted entirely**, and
//! 2. the node's own [`Identity`] -- its minted uid, or its id if it has none.
//!
//! Omitting unsalted instances is what makes extraction free. A freshly
//! extracted subgraph carries no salt, contributes nothing, and the enclosed
//! keys are the same strings they were when the region was inline. Duplicating
//! that instance mints a salt on the copy, and only then do the two diverge.
//!
//! # The load-time invariant
//!
//! **Every stochastic node in a fully inlined graph must have a distinct stream
//! key.** That single check covers every way two nodes could end up sharing
//! randomness -- a duplicated subgraph instance whose copy was never salted,
//! two nodes minted with the same uid, or two nodes in *different* child
//! workflows that both fall back to the same id. A collision is a load error
//! naming both instances, with the salt as the fix.
//!
//! The check is gated on `is_stochastic`, so duplicating a subgraph of purely
//! deterministic nodes needs no salt and raises nothing -- the collision is
//! only meaningful where randomness is actually drawn. Implementing it belongs
//! to step 4, which is where subgraph references are resolved and inlined.

use sgraph_format::{Identity, Uid};

/// The complete input to [`StreamRng::derive`](crate::rng::StreamRng::derive),
/// built once per node at load.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StreamKey {
    salts: Vec<Uid>,
    identity: String,
}

impl StreamKey {
    /// `salts` are the enclosing subgraph instances' salts, outermost first.
    /// Pass only the ones that exist: an unsalted instance is transparent and
    /// must not contribute a placeholder, or extraction would stop being free.
    pub fn new(salts: Vec<Uid>, identity: Identity<'_>) -> Self {
        Self {
            salts,
            identity: identity.encode(),
        }
    }

    /// A node in the root workflow, or one whose enclosing instances are all
    /// unsalted -- which is the same key, and that is the point.
    pub fn unsalted(identity: Identity<'_>) -> Self {
        Self::new(Vec::new(), identity)
    }

    /// Extends this key with one more enclosing instance, innermost-last.
    /// A `None` salt is transparent and leaves the key untouched.
    pub fn nested(&self, salt: Option<&Uid>, identity: Identity<'_>) -> Self {
        let mut salts = self.salts.clone();
        salts.extend(salt.cloned());
        Self {
            salts,
            identity: identity.encode(),
        }
    }

    pub fn salts(&self) -> &[Uid] {
        &self.salts
    }

    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// The unambiguous byte string this key hashes as.
    ///
    /// Every variable-length field is length-prefixed, so no two distinct keys
    /// can produce the same bytes -- a stream collision would be two nodes
    /// sharing randomness, which section 4.6 forbids and which nothing
    /// downstream could detect.
    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend((self.salts.len() as u64).to_le_bytes());
        for salt in &self.salts {
            let salt = salt.as_str().as_bytes();
            bytes.extend((salt.len() as u64).to_le_bytes());
            bytes.extend(salt);
        }
        let identity = self.identity.as_bytes();
        bytes.extend((identity.len() as u64).to_le_bytes());
        bytes.extend(identity);
        bytes
    }
}
