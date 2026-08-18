//! Content hashing: a workflow's identity for caching, telemetry, and
//! reproducibility (section 4.1).
//!
//! SHA-256 over RFC 8785 canonical JSON (JCS). Canonicalization is what makes
//! the hash a property of the *workflow* rather than of whichever serializer
//! wrote the file: key order, whitespace, and number formatting all normalize
//! before hashing.
//!
//! The hash covers every block, **including `limits`** (D15) -- so two
//! workflows differing only in stall tolerance are distinct artifacts. It also
//! covers the hashes of referenced subgraphs, which requires no special
//! handling: a subgraph reference stores the child's `ContentHash` inline in
//! the node body, so canonicalizing the parent necessarily includes it. That is
//! the mechanism behind "parent hash includes child hashes" in section 9's
//! nested-hash-drift mitigation.

use std::{fmt, str::FromStr};

use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};

pub const HASH_PREFIX: &str = "sha256:";
const HEX_LEN: usize = 64;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum HashError {
    #[error("content hash must start with {HASH_PREFIX:?}, got {got:?}")]
    MissingPrefix { got: String },

    #[error("content hash must have {HEX_LEN} hex digits, got {got} in {text:?}")]
    BadLength { got: usize, text: String },

    #[error("content hash contains a non-hex character {ch:?}")]
    NotHex { ch: char },

    #[error("workflow could not be canonicalized for hashing: {0}")]
    Canonicalize(String),
}

/// A `sha256:<64 hex>` content hash.
///
/// Stored canonically lowercase so that equality is byte equality and the type
/// cannot represent the same hash two ways.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, JsonSchema)]
#[schemars(with = "String")]
pub struct ContentHash(String);

impl ContentHash {
    /// Hashes any serializable value via its JCS canonical form.
    pub fn of<T: Serialize + ?Sized>(value: &T) -> Result<Self, HashError> {
        let canonical =
            serde_jcs::to_vec(value).map_err(|e| HashError::Canonicalize(e.to_string()))?;
        Ok(Self::of_canonical_bytes(&canonical))
    }

    /// Hashes bytes that are already canonical. Separate from [`Self::of`] so
    /// tests can pin the canonicalization and the digest independently.
    pub fn of_canonical_bytes(bytes: &[u8]) -> Self {
        let digest = Sha256::digest(bytes);
        Self(format!("{HASH_PREFIX}{digest:x}"))
    }

    /// The full `sha256:...` form.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Just the hex digits, without the algorithm prefix.
    pub fn hex(&self) -> &str {
        &self.0[HASH_PREFIX.len()..]
    }

    /// A short prefix for display. Never use this for identity.
    pub fn short(&self) -> &str {
        &self.hex()[..12]
    }
}

impl FromStr for ContentHash {
    type Err = HashError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let Some(hex) = text.strip_prefix(HASH_PREFIX) else {
            return Err(HashError::MissingPrefix {
                got: text.to_string(),
            });
        };
        if hex.len() != HEX_LEN {
            return Err(HashError::BadLength {
                got: hex.len(),
                text: text.to_string(),
            });
        }
        if let Some(ch) = hex.chars().find(|c| !c.is_ascii_hexdigit()) {
            return Err(HashError::NotHex { ch });
        }
        Ok(Self(format!("{HASH_PREFIX}{}", hex.to_ascii_lowercase())))
    }
}

impl fmt::Display for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Serialize for ContentHash {
    fn serialize<S: Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for ContentHash {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        let text = String::deserialize(de)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

/// The canonical JSON bytes a workflow hashes over. Exposed so the Canvas and
/// CLI can show exactly what was hashed when a hash is disputed.
pub fn canonical_bytes<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, HashError> {
    serde_jcs::to_vec(value).map_err(|e| HashError::Canonicalize(e.to_string()))
}
