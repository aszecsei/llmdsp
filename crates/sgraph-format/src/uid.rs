//! Stable node identity (section 4.6, "Namespacing").
//!
//! A node's `id` is a human-readable label: it names ports in `edges` and is
//! what a reader sees. It is *not* a stable identity -- renaming a node is an
//! ordinary edit, and wrapping a region in a subgraph changes every enclosed
//! node's structural position.
//!
//! Neither may disturb an RNG stream. Section 8 requires that extracting a
//! region into a subgraph and embedding it produce byte-identical output, and
//! section 9 rates "subgraph extraction changes behavior via seed or state
//! namespacing" a High risk. So a node may carry a `uid`, minted once when the
//! node is created and preserved verbatim through every later edit, and streams
//! key on that instead of on where the node happens to sit.
//!
//! # Why the same type is also the subgraph stream salt
//!
//! A uid alone does not finish the job. Extraction introduces a *container*
//! node that did not exist before, and a child workflow is content-addressed --
//! two instances of one subgraph contain the same uids and would therefore
//! share streams, which is exactly the correlation section 4.6 forbids.
//!
//! The resolution is that a subgraph reference is **transparent** to stream
//! derivation unless it declares a `stream_salt`. Extraction leaves it absent,
//! so the extracted node's key is unchanged; duplicating an instance mints a
//! salt on the copy, so the two diverge. Absent is the identity element, which
//! makes the common case free and the dangerous case checkable: two references
//! to the same child that both omit a salt are a load error rather than a
//! silent correlation.
//!
//! Both are the same kind of value -- an opaque minted token -- so they are the
//! same type.

use std::{fmt, str::FromStr};

use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

const HYPHEN_POSITIONS: [usize; 4] = [8, 13, 18, 23];
const UID_LEN: usize = 36;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum UidError {
    #[error("a uid is {UID_LEN} characters in 8-4-4-4-12 form, got {got} in {text:?}")]
    BadLength { got: usize, text: String },

    #[error("uid {text:?} has no hyphen at position {position}; the form is 8-4-4-4-12")]
    MisplacedHyphen { text: String, position: usize },

    #[error("uid {text:?} contains a non-hex character {ch:?}")]
    NotHex { text: String, ch: char },
}

/// An opaque minted identity token, in canonical UUID form.
///
/// Stored lowercase so equality is byte equality and the same uid cannot be
/// written two ways -- which matters more than usual here, because the uid is
/// covered by the content hash and a case difference would otherwise produce
/// two hashes for one workflow.
///
/// Minting needs a random source and belongs to whatever creates nodes: the
/// Canvas at M2, and `sgraph` subcommands before then. Nothing in the format
/// layer mints, so nothing here needs an RNG.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, JsonSchema)]
#[schemars(with = "String")]
pub struct Uid(String);

impl Uid {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl FromStr for Uid {
    type Err = UidError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        if text.len() != UID_LEN {
            return Err(UidError::BadLength {
                got: text.len(),
                text: text.to_string(),
            });
        }
        for position in HYPHEN_POSITIONS {
            if text.as_bytes()[position] != b'-' {
                return Err(UidError::MisplacedHyphen {
                    text: text.to_string(),
                    position,
                });
            }
        }
        let bad = text
            .char_indices()
            .find(|(index, ch)| !HYPHEN_POSITIONS.contains(index) && !ch.is_ascii_hexdigit());
        if let Some((_, ch)) = bad {
            return Err(UidError::NotHex {
                text: text.to_string(),
                ch,
            });
        }
        Ok(Self(text.to_ascii_lowercase()))
    }
}

impl fmt::Display for Uid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Serialize for Uid {
    fn serialize<S: Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for Uid {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        let text = String::deserialize(de)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

/// What a node's RNG stream keys on (section 6.5).
///
/// Two shapes, distinguished because a node id is arbitrary text and could
/// otherwise be written to look exactly like a uid. The tag in
/// [`encode`](Self::encode) is what keeps the two spaces apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Identity<'a> {
    /// The node carries a minted uid, so its stream survives renaming and
    /// re-nesting.
    Minted(&'a Uid),

    /// The node has no uid, so its id stands in. Stable enough for a
    /// hand-written workflow, where any edit changes the content hash and
    /// invalidates a golden anyway; the Canvas always writes a uid.
    Named(&'a str),
}

impl Identity<'_> {
    /// The tagged byte string this identity contributes to stream derivation.
    pub fn encode(&self) -> String {
        match self {
            Identity::Minted(uid) => format!("uid:{uid}"),
            Identity::Named(id) => format!("id:{id}"),
        }
    }
}
