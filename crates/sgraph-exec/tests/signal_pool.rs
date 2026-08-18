//! Signal pool tests (section 4.2, D11).
//!
//! Two classes of property here. First, that the pool actually pools -- if
//! allocations are not reused, the whole design premise is gone and nothing
//! else would notice. Second, that misuse panics rather than silently reading a
//! recycled buffer, because the failure mode this guards against produces
//! plausible wrong distributions rather than errors.

use sgraph_exec::{Candidate, Signal, SignalPool};
use sgraph_format::SignalKind;

const N_VOCAB: usize = 128;

fn pool() -> SignalPool {
    SignalPool::new(N_VOCAB)
}

fn candidate(id: i32, logit: f32) -> Candidate {
    Candidate { id, logit, p: 0.0 }
}

// ---------------------------------------------------------- representation

#[test]
fn candidate_layout_matches_llama_token_data() {
    // repr(C) { i32, f32, f32 }. If this changes, the M6 zero-copy handoff
    // silently becomes a reinterpretation of garbage.
    assert_eq!(size_of::<Candidate>(), 12);
    assert_eq!(align_of::<Candidate>(), 4);
}

#[test]
fn signal_is_small_and_copy() {
    // Handles, not buffers. A signal is passed around constantly; the payloads
    // it names are up to 1.5MB.
    assert!(
        size_of::<Signal>() <= 16,
        "Signal grew to {} bytes",
        size_of::<Signal>()
    );
    fn assert_copy<T: Copy>() {}
    assert_copy::<Signal>();
}

#[test]
fn every_signal_kind_is_representable_and_none_is_optional() {
    // D11 in the type system: there is no None variant, so the only way to
    // express "nothing here" is a zero-length token_seq, tested below.
    let mut pool = pool();
    let signals = [
        Signal::Dist(pool.alloc_dist()),
        Signal::Field(pool.alloc_field(0.0)),
        Signal::Mask(pool.alloc_mask(true)),
        Signal::TokenSeq(pool.alloc_token_seq()),
        Signal::Scalar(1.0),
        Signal::Bool(true),
    ];

    let kinds: Vec<SignalKind> = signals.iter().map(|s| s.kind()).collect();
    assert_eq!(
        kinds,
        vec![
            SignalKind::Dist,
            SignalKind::Field,
            SignalKind::Mask,
            SignalKind::TokenSeq,
            SignalKind::Scalar,
            SignalKind::Bool
        ]
    );
}

#[test]
fn an_empty_token_seq_is_an_ordinary_value() {
    // The "nothing here" case. Not an absence, not an error -- a length-zero
    // sequence that IsEmpty branches on and that a stalled commit produces.
    let mut pool = pool();
    let handle = pool.alloc_token_seq();
    assert_eq!(pool.token_seq(handle), &[] as &[i32]);
    assert!(pool.token_seq(handle).is_empty());
}

// ------------------------------------------------------------ pooling works

#[test]
fn releasing_a_buffer_returns_its_allocation_for_reuse() {
    let mut pool = pool();

    let first = pool.alloc_dist();
    pool.dist_mut(first)
        .entries
        .extend((0..1000).map(|i| candidate(i, i as f32)));
    let capacity = pool.dist(first).entries.capacity();
    assert!(capacity >= 1000);
    pool.release(Signal::Dist(first));

    let second = pool.alloc_dist();
    assert_eq!(
        pool.dist(second).entries.capacity(),
        capacity,
        "the allocation should be recycled, not freed -- that is the point of pooling"
    );
    assert!(
        pool.dist(second).entries.is_empty(),
        "but contents must be cleared"
    );
}

/// A recycled buffer inheriting `sorted` or `normalized` would let the executor
/// elide a sort it actually needs (section 6.5), producing a wrong answer with
/// no error anywhere. Worth its own test.
#[test]
fn recycling_clears_the_invariant_flags() {
    let mut pool = pool();

    let first = pool.alloc_dist();
    let set = pool.dist_mut(first);
    set.entries.push(candidate(1, 1.0));
    set.sorted = true;
    set.normalized = true;
    pool.release(Signal::Dist(first));

    let second = pool.alloc_dist();
    let set = pool.dist(second);
    assert!(!set.sorted, "an empty set has established no ordering");
    assert!(!set.normalized, "nor any normalization");
}

#[test]
fn live_buffer_count_tracks_allocation_and_release() {
    let mut pool = pool();
    assert_eq!(pool.live_buffers(), 0);

    let dist = Signal::Dist(pool.alloc_dist());
    let field = Signal::Field(pool.alloc_field(0.0));
    let mask = Signal::Mask(pool.alloc_mask(false));
    let seq = Signal::TokenSeq(pool.alloc_token_seq());
    assert_eq!(pool.live_buffers(), 4);

    for signal in [dist, field, mask, seq] {
        pool.release(signal);
    }
    assert_eq!(
        pool.live_buffers(),
        0,
        "the schedule must drive this to zero each evaluation"
    );
}

#[test]
fn scalars_and_bools_own_nothing() {
    let mut pool = pool();
    pool.release(Signal::Scalar(0.5));
    pool.release(Signal::Bool(true));
    assert_eq!(pool.live_buffers(), 0);
}

#[test]
fn reset_releases_everything_and_keeps_allocations() {
    let mut pool = pool();
    for _ in 0..4 {
        pool.alloc_dist();
    }
    assert_eq!(pool.live_buffers(), 4);

    pool.reset();
    assert_eq!(pool.live_buffers(), 0);

    // Slots are reusable afterwards.
    let handle = pool.alloc_dist();
    assert!(pool.dist(handle).is_empty());
}

// ------------------------------------------------------- full definedness

#[test]
fn a_field_is_fully_defined_on_allocation() {
    // Totality: a field has no unset entries.
    let mut pool = pool();
    let handle = pool.alloc_field(-1.5);
    let field = pool.field(handle);
    assert_eq!(field.len(), N_VOCAB);
    assert!(field.iter().all(|v| *v == -1.5));
}

#[test]
fn a_recycled_field_is_refilled_not_left_stale() {
    let mut pool = pool();
    let first = pool.alloc_field(9.0);
    pool.release(Signal::Field(first));

    let second = pool.alloc_field(0.0);
    let field = pool.field(second);
    assert_eq!(field.len(), N_VOCAB);
    assert!(
        field.iter().all(|v| *v == 0.0),
        "stale values must not survive recycling"
    );
}

#[test]
fn masks_allocate_to_either_identity() {
    let mut pool = pool();

    let all = pool.alloc_mask(true);
    assert_eq!(pool.mask(all).count_ones(0..N_VOCAB), N_VOCAB);

    let none = pool.alloc_mask(false);
    assert_eq!(pool.mask(none).count_ones(0..N_VOCAB), 0);
}

// ---------------------------------------------------------------- copying

#[test]
fn copy_dist_duplicates_contents_and_flags_and_is_counted() {
    let mut pool = pool();

    let source = pool.alloc_dist();
    let set = pool.dist_mut(source);
    set.entries.extend([candidate(7, 2.0), candidate(9, 1.0)]);
    set.sorted = true;
    set.normalized = false;

    assert_eq!(pool.stats().dist_copies, 0);
    let copy = pool.copy_dist(source);

    assert_eq!(pool.dist(copy).entries, pool.dist(source).entries);
    assert!(pool.dist(copy).sorted);
    assert!(!pool.dist(copy).normalized);
    assert_eq!(
        pool.stats().dist_copies,
        1,
        "every candidate-array copy is a Split, and the cost meter reports it"
    );

    // Independent buffers: mutating the copy must not touch the source.
    pool.dist_mut(copy).entries.clear();
    assert_eq!(pool.dist(source).entries.len(), 2);
}

#[test]
fn dist_pair_mut_yields_two_independent_buffers() {
    let mut pool = pool();
    let a = pool.alloc_dist();
    let b = pool.alloc_dist();

    let (first, second) = pool.dist_pair_mut(a, b);
    first.entries.push(candidate(1, 1.0));
    second.entries.push(candidate(2, 2.0));

    assert_eq!(pool.dist(a).entries[0].id, 1);
    assert_eq!(pool.dist(b).entries[0].id, 2);
}

#[test]
fn dist_pair_mut_returns_buffers_in_argument_order() {
    // Slot indices are ordered by allocation, so requesting them backwards
    // exercises the swap path.
    let mut pool = pool();
    let a = pool.alloc_dist();
    let b = pool.alloc_dist();

    let (second, first) = pool.dist_pair_mut(b, a);
    second.entries.push(candidate(20, 0.0));
    first.entries.push(candidate(10, 0.0));

    assert_eq!(pool.dist(a).entries[0].id, 10);
    assert_eq!(pool.dist(b).entries[0].id, 20);
}

// ------------------------------------------------- misuse fails loudly

#[test]
#[should_panic(expected = "released or reused buffer")]
fn using_a_released_handle_panics() {
    let mut pool = pool();
    let handle = pool.alloc_dist();
    pool.release(Signal::Dist(handle));
    let _ = pool.dist(handle);
}

#[test]
#[should_panic(expected = "released or reused buffer")]
fn a_stale_handle_does_not_alias_the_buffer_that_replaced_it() {
    // The dangerous case: the slot is live again, so without a generation the
    // stale handle would quietly read someone else's candidate set.
    let mut pool = pool();
    let stale = pool.alloc_dist();
    pool.release(Signal::Dist(stale));
    let _fresh = pool.alloc_dist();
    let _ = pool.dist(stale);
}

#[test]
#[should_panic(expected = "released or reused buffer")]
fn a_handle_does_not_survive_reset() {
    let mut pool = pool();
    let handle = pool.alloc_dist();
    pool.reset();
    let _ = pool.dist(handle);
}

#[test]
#[should_panic(expected = "two distinct buffers")]
fn dist_pair_mut_rejects_aliasing() {
    let mut pool = pool();
    let handle = pool.alloc_dist();
    let _ = pool.dist_pair_mut(handle, handle);
}

#[test]
#[should_panic(expected = "expected a dist signal")]
fn a_type_mismatch_names_both_types() {
    let mut pool = pool();
    let _ = Signal::TokenSeq(pool.alloc_token_seq()).expect_dist();
}

#[test]
#[should_panic(expected = "released or reused buffer")]
fn releasing_twice_panics() {
    let mut pool = pool();
    let handle = pool.alloc_dist();
    pool.release(Signal::Dist(handle));
    pool.release(Signal::Dist(handle));
}

// ------------------------------------------------------------------ stats

#[test]
fn stats_report_allocation_pressure_for_the_cost_meter() {
    let mut pool = pool();

    let a = pool.alloc_dist();
    let b = pool.alloc_dist();
    pool.alloc_field(0.0);
    pool.alloc_mask(true);
    pool.alloc_token_seq();
    pool.copy_dist(a);

    let stats = pool.stats();
    assert_eq!(stats.dist_allocs, 3, "two explicit plus one from the copy");
    assert_eq!(stats.dist_copies, 1);
    assert_eq!(stats.field_allocs, 1);
    assert_eq!(stats.mask_allocs, 1);
    assert_eq!(stats.token_seq_allocs, 1);
    assert_eq!(stats.peak_live_dists, 3);

    // Peak is a high-water mark, not a current count.
    pool.release(Signal::Dist(b));
    assert_eq!(pool.stats().peak_live_dists, 3);
}

// -------------------------------------------------------------- ordering

/// The partial sorts the schedule exists to buy (section 6.5). Only the named
/// end is ordered; the rest is left wherever selection put it, which is what
/// makes a `Top(40)` of 128k a different operation from a full sort.
fn scattered() -> Vec<Candidate> {
    [3.0, -1.0, 7.0, 0.5, -4.0, 2.0]
        .into_iter()
        .enumerate()
        .map(|(id, logit)| candidate(id as i32, logit))
        .collect()
}

#[test]
fn a_partial_descending_sort_orders_only_the_leading_k() {
    let mut set = sgraph_exec::CandidateSet {
        entries: scattered(),
        sorted: false,
        normalized: false,
    };

    set.sort_descending(Some(2));

    let logits: Vec<f32> = set.entries.iter().map(|c| c.logit).collect();
    assert_eq!(&logits[..2], &[7.0, 3.0], "the two largest, in order");
    assert!(
        logits[2..].iter().all(|logit| *logit <= 3.0),
        "and nothing larger left behind them: {logits:?}"
    );
    assert!(set.sorted);
}

#[test]
fn a_partial_ascending_sort_orders_only_the_trailing_k() {
    // What `SortRequirement::Bottom` asks for: a gate trimming from the tail
    // needs the smallest few and nothing else.
    let mut set = sgraph_exec::CandidateSet {
        entries: scattered(),
        sorted: false,
        normalized: false,
    };

    set.sort_ascending(Some(2));

    let logits: Vec<f32> = set.entries.iter().map(|c| c.logit).collect();
    assert_eq!(&logits[..2], &[-4.0, -1.0], "the two smallest, in order");
    assert!(
        logits[2..].iter().all(|logit| *logit >= -1.0),
        "and nothing smaller left behind them: {logits:?}"
    );
    assert!(
        !set.sorted,
        "`sorted` names the descending order specifically, and this is the other one"
    );
}

#[test]
fn asking_for_more_than_the_set_holds_sorts_all_of_it() {
    let mut set = sgraph_exec::CandidateSet {
        entries: scattered(),
        sorted: false,
        normalized: false,
    };

    set.sort_descending(Some(999));

    let logits: Vec<f32> = set.entries.iter().map(|c| c.logit).collect();
    assert_eq!(logits, vec![7.0, 3.0, 2.0, 0.5, -1.0, -4.0]);
}
