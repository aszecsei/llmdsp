//! The per-request signal pool.
//!
//! Bulk signal payloads are pooled rather than allocated per evaluation. At a
//! 128k vocabulary a single `field` is 512KB and a candidate array is ~1.5MB;
//! a graph evaluating tens of times per second cannot be allocating those
//! fresh. Section 9 lists sort and copy cost as a High risk, so this is
//! foundational rather than an optimization to add later.
//!
//! # Liveness is scheduled, not refcounted
//!
//! Buffers are returned to the pool by the executor at points computed from the
//! graph at load time, not by reference counting at runtime. Section 4.2's rule
//! that `dist` may only fan out through an explicit `Split` is what makes that
//! analyzable for the expensive case: every `dist` handle has exactly one
//! consumer, so its buffer frees the moment that consumer runs. The rule is
//! justified in the PRD on UX grounds -- make the copy cost visible -- and it
//! turns out to also be what makes pool lifetimes decidable.
//!
//! # Why handles carry a generation
//!
//! A mistake in that scheduling would otherwise reuse a live buffer and produce
//! a plausible but wrong distribution -- silently. Section 8 requires
//! byte-identical reproducibility and section 9 rates state corruption a High
//! risk, so handles carry a generation counter and stale access panics. The
//! cost is one `u32` comparison and four bytes per handle; the alternative is a
//! class of bug that produces wrong numbers rather than errors.

use fixedbitset::FixedBitSet;

use crate::signal::{
    CandidateSet, DistHandle, FieldHandle, MaskHandle, Signal, TokenId, TokenSeqHandle,
};

/// Contents cleared, allocation kept. Recycling the buffer is the entire point.
pub trait Recyclable {
    fn recycle(&mut self);
}

impl Recyclable for CandidateSet {
    fn recycle(&mut self) {
        CandidateSet::recycle(self);
    }
}

impl Recyclable for Vec<f32> {
    fn recycle(&mut self) {
        self.clear();
    }
}

impl Recyclable for Vec<TokenId> {
    fn recycle(&mut self) {
        self.clear();
    }
}

impl Recyclable for FixedBitSet {
    fn recycle(&mut self) {
        self.clear();
    }
}

struct Slot<T> {
    value: T,
    generation: u32,
    live: bool,
}

struct Arena<T> {
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
    live: usize,
    peak_live: usize,
    allocs: u64,
}

impl<T: Default + Recyclable> Arena<T> {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            live: 0,
            peak_live: 0,
            allocs: 0,
        }
    }

    fn alloc(&mut self) -> (u32, u32) {
        self.allocs += 1;
        self.live += 1;
        self.peak_live = self.peak_live.max(self.live);

        if let Some(index) = self.free.pop() {
            let slot = &mut self.slots[index as usize];
            slot.value.recycle();
            slot.live = true;
            return (index, slot.generation);
        }

        let index = u32::try_from(self.slots.len()).expect("pool slot count exceeds u32");
        self.slots.push(Slot {
            value: T::default(),
            generation: 0,
            live: true,
        });
        (index, 0)
    }

    #[track_caller]
    fn slot(&self, index: u32, generation: u32) -> &Slot<T> {
        let slot = self
            .slots
            .get(index as usize)
            .unwrap_or_else(|| stale("out-of-range slot", index, generation, 0));
        if !slot.live || slot.generation != generation {
            stale(
                "released or reused buffer",
                index,
                generation,
                slot.generation,
            );
        }
        slot
    }

    #[track_caller]
    fn get(&self, index: u32, generation: u32) -> &T {
        &self.slot(index, generation).value
    }

    #[track_caller]
    fn get_mut(&mut self, index: u32, generation: u32) -> &mut T {
        // Validate through the shared path so the diagnostic stays in one place.
        self.slot(index, generation);
        &mut self.slots[index as usize].value
    }

    /// Two distinct slots, both mutable. Used by nodes that read one buffer
    /// while writing another.
    #[track_caller]
    fn get_two_mut(&mut self, a: (u32, u32), b: (u32, u32)) -> (&mut T, &mut T) {
        self.slot(a.0, a.1);
        self.slot(b.0, b.1);
        assert_ne!(a.0, b.0, "get_two_mut requires two distinct buffers");

        let (lo, hi) = (a.0.min(b.0) as usize, a.0.max(b.0) as usize);
        let (left, right) = self.slots.split_at_mut(hi);
        let (low, high) = (&mut left[lo].value, &mut right[0].value);

        if a.0 < b.0 { (low, high) } else { (high, low) }
    }

    #[track_caller]
    fn release(&mut self, index: u32, generation: u32) {
        self.slot(index, generation);
        let slot = &mut self.slots[index as usize];
        slot.live = false;
        // Wrapping is fine: a collision needs 2^32 alloc/release cycles on one
        // slot within a single request.
        slot.generation = slot.generation.wrapping_add(1);
        self.free.push(index);
        self.live -= 1;
    }

    fn reset(&mut self) {
        self.free.clear();
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if slot.live {
                slot.live = false;
                slot.generation = slot.generation.wrapping_add(1);
            }
            self.free.push(index as u32);
        }
        self.live = 0;
    }
}

#[cold]
#[track_caller]
fn stale(what: &str, index: u32, generation: u32, actual: u32) -> ! {
    panic!(
        "executor bug: signal handle refers to a {what} \
         (slot {index}, handle generation {generation}, slot generation {actual}). \
         Buffer liveness is computed from the graph at load, so this means the \
         schedule released a buffer that was still reachable."
    )
}

/// Counters feeding the Canvas cost meter (section 5.1), which reports
/// candidate-array copies and sorts as first-class readouts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub dist_allocs: u64,
    /// Full candidate-array copies. Every one of these is a `Split`, which is
    /// exactly why section 4.2 makes fan-out explicit rather than implicit.
    pub dist_copies: u64,
    pub field_allocs: u64,
    pub mask_allocs: u64,
    pub token_seq_allocs: u64,
    pub peak_live_dists: usize,
    pub peak_live_fields: usize,
}

pub struct SignalPool {
    n_vocab: usize,
    dists: Arena<CandidateSet>,
    fields: Arena<Vec<f32>>,
    masks: Arena<FixedBitSet>,
    token_seqs: Arena<Vec<TokenId>>,
    dist_copies: u64,
}

impl SignalPool {
    pub fn new(n_vocab: usize) -> Self {
        assert!(n_vocab > 0, "n_vocab must be positive, got {n_vocab}");
        Self {
            n_vocab,
            dists: Arena::new(),
            fields: Arena::new(),
            masks: Arena::new(),
            token_seqs: Arena::new(),
            dist_copies: 0,
        }
    }

    pub fn n_vocab(&self) -> usize {
        self.n_vocab
    }

    // ------------------------------------------------------------ dist

    pub fn alloc_dist(&mut self) -> DistHandle {
        let (index, generation) = self.dists.alloc();
        DistHandle::new(index, generation)
    }

    /// A full candidate-array copy: the `Split` operation, counted for the cost
    /// meter because it is the expensive thing the graph makes visible.
    pub fn copy_dist(&mut self, source: DistHandle) -> DistHandle {
        let destination = self.alloc_dist();
        self.dist_copies += 1;

        let (src, dst) = self.dists.get_two_mut(
            (source.index, source.generation),
            (destination.index, destination.generation),
        );
        dst.entries.clear();
        dst.entries.extend_from_slice(&src.entries);
        dst.sorted = src.sorted;
        dst.normalized = src.normalized;

        destination
    }

    #[track_caller]
    pub fn dist(&self, handle: DistHandle) -> &CandidateSet {
        self.dists.get(handle.index, handle.generation)
    }

    #[track_caller]
    pub fn dist_mut(&mut self, handle: DistHandle) -> &mut CandidateSet {
        self.dists.get_mut(handle.index, handle.generation)
    }

    #[track_caller]
    pub fn dist_pair_mut(
        &mut self,
        a: DistHandle,
        b: DistHandle,
    ) -> (&mut CandidateSet, &mut CandidateSet) {
        self.dists
            .get_two_mut((a.index, a.generation), (b.index, b.generation))
    }

    // ----------------------------------------------------------- field

    /// A dense `float[n_vocab]`. Fully defined on allocation: a field has no
    /// unset entries, because the totality invariant admits no absent values.
    pub fn alloc_field(&mut self, fill: f32) -> FieldHandle {
        let n_vocab = self.n_vocab;
        let (index, generation) = self.fields.alloc();
        let buffer = self.fields.get_mut(index, generation);
        buffer.clear();
        buffer.resize(n_vocab, fill);
        FieldHandle::new(index, generation)
    }

    #[track_caller]
    pub fn field(&self, handle: FieldHandle) -> &[f32] {
        self.fields.get(handle.index, handle.generation)
    }

    #[track_caller]
    pub fn field_mut(&mut self, handle: FieldHandle) -> &mut [f32] {
        self.fields.get_mut(handle.index, handle.generation)
    }

    // ------------------------------------------------------------ mask

    /// An `n_vocab`-bit admissibility set. `admit_all` chooses the identity for
    /// the intersection that `Constrain` performs.
    pub fn alloc_mask(&mut self, admit_all: bool) -> MaskHandle {
        let n_vocab = self.n_vocab;
        let (index, generation) = self.masks.alloc();
        let mask = self.masks.get_mut(index, generation);
        mask.grow(n_vocab);
        mask.set_range(0..n_vocab, admit_all);
        MaskHandle::new(index, generation)
    }

    #[track_caller]
    pub fn mask(&self, handle: MaskHandle) -> &FixedBitSet {
        self.masks.get(handle.index, handle.generation)
    }

    #[track_caller]
    pub fn mask_mut(&mut self, handle: MaskHandle) -> &mut FixedBitSet {
        self.masks.get_mut(handle.index, handle.generation)
    }

    // ------------------------------------------------------- token_seq

    /// Allocates an empty sequence. Length zero is an ordinary value, not an
    /// absence (D11): it is what `IsEmpty` tests and what a stalled commit
    /// produces.
    pub fn alloc_token_seq(&mut self) -> TokenSeqHandle {
        let (index, generation) = self.token_seqs.alloc();
        TokenSeqHandle::new(index, generation)
    }

    pub fn alloc_token_seq_from(&mut self, tokens: &[TokenId]) -> TokenSeqHandle {
        let handle = self.alloc_token_seq();
        self.token_seq_mut(handle).extend_from_slice(tokens);
        handle
    }

    #[track_caller]
    pub fn token_seq(&self, handle: TokenSeqHandle) -> &[TokenId] {
        self.token_seqs.get(handle.index, handle.generation)
    }

    #[track_caller]
    pub fn token_seq_mut(&mut self, handle: TokenSeqHandle) -> &mut Vec<TokenId> {
        self.token_seqs.get_mut(handle.index, handle.generation)
    }

    // ---------------------------------------------------- lifecycle

    /// Returns a signal's buffer to the pool. `scalar` and `bool` own nothing
    /// and are accepted as no-ops so the executor can release uniformly.
    #[track_caller]
    pub fn release(&mut self, signal: Signal) {
        match signal {
            Signal::Dist(h) => self.dists.release(h.index, h.generation),
            Signal::Field(h) => self.fields.release(h.index, h.generation),
            Signal::Mask(h) => self.masks.release(h.index, h.generation),
            Signal::TokenSeq(h) => self.token_seqs.release(h.index, h.generation),
            Signal::Scalar(_) | Signal::Bool(_) => {}
        }
    }

    /// Releases everything, keeping allocations for the next request. Bumps the
    /// generation of every live slot, so any handle surviving a reset is caught
    /// rather than silently reading a recycled buffer.
    pub fn reset(&mut self) {
        self.dists.reset();
        self.fields.reset();
        self.masks.reset();
        self.token_seqs.reset();
    }

    /// Buffers currently checked out. The executor's schedule should drive this
    /// to zero at the end of every evaluation; a nonzero value means the
    /// liveness analysis is leaking.
    pub fn live_buffers(&self) -> usize {
        self.dists.live + self.fields.live + self.masks.live + self.token_seqs.live
    }

    pub fn stats(&self) -> PoolStats {
        PoolStats {
            dist_allocs: self.dists.allocs,
            dist_copies: self.dist_copies,
            field_allocs: self.fields.allocs,
            mask_allocs: self.masks.allocs,
            token_seq_allocs: self.token_seqs.allocs,
            peak_live_dists: self.dists.peak_live,
            peak_live_fields: self.fields.peak_live,
        }
    }
}
