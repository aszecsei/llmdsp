//! Signal values and handles (section 4.2).
//!
//! # The totality invariant
//!
//! Every edge carries a value on every evaluation. There is no null, absent, or
//! optional signal of any type (D11). That is enforced here structurally rather
//! than by convention: [`Signal`] has no `None` variant and none of its payloads
//! are `Option`. Emptiness, where meaningful, is a *value* -- a zero-length
//! `token_seq` -- tested with `IsEmpty` and branched on with `Mux`.
//!
//! # Handles, not buffers
//!
//! `Signal` is `Copy` and small. The bulk payloads -- a 128k-entry candidate
//! array, a 512KB field, a 16KB mask -- live in a per-request
//! [`SignalPool`](crate::pool::SignalPool) and are addressed by handle. Section
//! 9 names copy cost as a High risk twice, so signals are pooled from the
//! outset; retrofitting this later would touch every node's `apply` signature.

use sgraph_format::SignalKind;

/// A vocabulary token id. Matches llama.cpp's `llama_token`, but declared here
/// so `sgraph-exec` stays free of any backend dependency.
pub type TokenId = i32;

/// One candidate in a `dist`.
///
/// `repr(C)` and field order match `llama_token_data { id, logit, p }` exactly.
/// This costs nothing in M0, where we never hand a candidate array back across
/// FFI, and buys a zero-copy handoff at M6 when the graph is registered as a
/// `llama_sampler_i` and receives a full-vocabulary array inbound -- which is
/// the milestone where copy cost bites hardest.
///
/// Upstream carries a `// TODO: consider SoA` on that struct. If they switch,
/// so do we; [`ASSERT_CANDIDATE_LAYOUT`] is what will notice.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct Candidate {
    pub id: TokenId,
    pub logit: f32,
    pub p: f32,
}

/// Layout guard for the M6 zero-copy handoff described on [`Candidate`].
const ASSERT_CANDIDATE_LAYOUT: () = {
    assert!(size_of::<Candidate>() == 12);
    assert!(align_of::<Candidate>() == 4);
};
const _: () = ASSERT_CANDIDATE_LAYOUT;

/// The `dist` payload: a candidate set plus the two invariant flags.
///
/// `sorted` and `normalized` are what let the executor elide sorts where a
/// predecessor already established the invariant (section 6.5), so they are
/// part of the value rather than something recomputed by inspection.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CandidateSet {
    pub entries: Vec<Candidate>,
    /// Descending by logit.
    pub sorted: bool,
    /// `p` sums to 1 across `entries`.
    pub normalized: bool,
}

impl CandidateSet {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Fills `p` from the logits and marks the set normalized.
    ///
    /// Subtracts the maximum first, which is the standard guard: a logit of 90
    /// overflows `exp` in f32 and turns the whole distribution into NaN, and
    /// shifting every logit by a constant leaves the softmax unchanged.
    ///
    /// An empty set is left empty and *not* marked normalized: there is no
    /// distribution over nothing, and claiming otherwise would let a gate
    /// downstream divide by a total of zero.
    pub fn normalize(&mut self) {
        if self.entries.is_empty() {
            return;
        }

        let peak = self
            .entries
            .iter()
            .map(|c| c.logit)
            .fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0f32;
        for candidate in &mut self.entries {
            candidate.p = (candidate.logit - peak).exp();
            total += candidate.p;
        }
        // `total` is at least 1.0, because the peak candidate contributes
        // exp(0), so this cannot divide by zero.
        for candidate in &mut self.entries {
            candidate.p /= total;
        }
        self.normalized = true;
    }

    /// The largest `p`, or zero for an empty set. Reading it is only meaningful
    /// once [`normalize`](Self::normalize) has run.
    pub fn peak_probability(&self) -> f32 {
        self.entries.iter().map(|c| c.p).fold(0.0, f32::max)
    }

    /// Orders by descending logit, or the leading `keep` of them.
    ///
    /// A partial sort where `keep` is smaller than the set, which at a 128k
    /// vocabulary is the difference the whole sort schedule exists to buy.
    pub fn sort_descending(&mut self, keep: Option<usize>) {
        self.sorted = true;
        self.sort_by_logit(keep, |a, b| {
            b.logit
                .partial_cmp(&a.logit)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    /// Orders by ascending logit, or the leading `keep` of them.
    ///
    /// What [`SortRequirement::Bottom`](crate::SortRequirement::Bottom) asks
    /// for: a gate trimming from the tail needs the *smallest* few in order and
    /// nothing else. `sorted` stays false afterwards, which is not a
    /// contradiction -- that flag names the descending order specifically, and
    /// this establishes the other one.
    pub fn sort_ascending(&mut self, keep: Option<usize>) {
        self.sorted = false;
        self.sort_by_logit(keep, |a, b| {
            a.logit
                .partial_cmp(&b.logit)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    /// The shared body of both: a partial sort when `keep` is smaller than the
    /// set, a full one otherwise. The two differ only in which end they bring
    /// to the front, so the selection logic lives here once.
    fn sort_by_logit(
        &mut self,
        keep: Option<usize>,
        compare: impl Fn(&Candidate, &Candidate) -> std::cmp::Ordering,
    ) {
        match keep {
            Some(keep) if keep < self.entries.len() => {
                self.entries.select_nth_unstable_by(keep, &compare);
                self.entries[..keep].sort_unstable_by(&compare);
            }
            _ => self.entries.sort_unstable_by(&compare),
        }
    }

    /// Clears contents while keeping the allocation. Flags reset to false
    /// because an empty set has established neither invariant.
    pub fn recycle(&mut self) {
        self.entries.clear();
        self.sorted = false;
        self.normalized = false;
    }
}

macro_rules! declare_handle {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $name {
            pub(crate) index: u32,
            pub(crate) generation: u32,
        }

        impl $name {
            pub(crate) fn new(index: u32, generation: u32) -> Self {
                Self { index, generation }
            }

            /// Slot index, for diagnostics only. Never use this for identity --
            /// slots are recycled and an index alone is ambiguous across
            /// generations.
            pub fn index(self) -> u32 {
                self.index
            }
        }
    };
}

declare_handle! {
    /// Handle to a [`CandidateSet`] in the pool.
    DistHandle
}
declare_handle! {
    /// Handle to a dense `float[n_vocab]`.
    FieldHandle
}
declare_handle! {
    /// Handle to an `n_vocab`-bit admissibility bitset.
    MaskHandle
}
declare_handle! {
    /// Handle to an ordered token sequence of length >= 0.
    TokenSeqHandle
}

/// A value on an edge. One of exactly six types (section 4.2).
///
/// Note the absence of any `None`, `Null`, or `Absent` variant, and that no
/// payload is an `Option`. That is D11 expressed in the type system: admitting
/// absence would push an optionality case into the contract of every node
/// downstream of every port.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Signal {
    Dist(DistHandle),
    Field(FieldHandle),
    Mask(MaskHandle),
    TokenSeq(TokenSeqHandle),
    Scalar(f32),
    Bool(bool),
}

impl Signal {
    pub fn kind(self) -> SignalKind {
        match self {
            Signal::Dist(_) => SignalKind::Dist,
            Signal::Field(_) => SignalKind::Field,
            Signal::Mask(_) => SignalKind::Mask,
            Signal::TokenSeq(_) => SignalKind::TokenSeq,
            Signal::Scalar(_) => SignalKind::Scalar,
            Signal::Bool(_) => SignalKind::Bool,
        }
    }

    /// Whether this signal owns a pooled buffer that must be released.
    /// `scalar` and `bool` are carried inline and own nothing.
    pub fn is_pooled(self) -> bool {
        !matches!(self, Signal::Scalar(_) | Signal::Bool(_))
    }
}

/// Accessors that fail loudly on a type mismatch.
///
/// Edge types are checked statically at load, so a mismatch here is an executor
/// bug rather than a user error -- which is why these panic with a precise
/// message instead of returning a `Result` that every node would have to thread
/// through its `apply`.
impl Signal {
    pub fn expect_dist(self) -> DistHandle {
        match self {
            Signal::Dist(h) => h,
            other => type_error("dist", other),
        }
    }

    pub fn expect_field(self) -> FieldHandle {
        match self {
            Signal::Field(h) => h,
            other => type_error("field", other),
        }
    }

    pub fn expect_mask(self) -> MaskHandle {
        match self {
            Signal::Mask(h) => h,
            other => type_error("mask", other),
        }
    }

    pub fn expect_token_seq(self) -> TokenSeqHandle {
        match self {
            Signal::TokenSeq(h) => h,
            other => type_error("token_seq", other),
        }
    }

    pub fn expect_scalar(self) -> f32 {
        match self {
            Signal::Scalar(v) => v,
            other => type_error("scalar", other),
        }
    }

    pub fn expect_bool(self) -> bool {
        match self {
            Signal::Bool(v) => v,
            other => type_error("bool", other),
        }
    }
}

#[cold]
#[track_caller]
fn type_error(expected: &str, got: Signal) -> ! {
    panic!(
        "executor bug: expected a {expected} signal but the edge carried {:?}. \
         Edge types are checked at load, so this is a scheduling or wiring fault \
         inside the executor, not a malformed workflow.",
        got.kind()
    )
}
