//! Executor: signal pool, node trait/registry, scheduling, commit. Steps 2-7.
//! Deliberately does not depend on sgraph-llama; it defines the Backend trait
//! that sgraph-llama implements, so the test suite can run on a FakeBackend.

pub mod pool;
pub mod signal;

pub use pool::{PoolStats, Recyclable, SignalPool};
pub use signal::{
    Candidate, CandidateSet, DistHandle, FieldHandle, MaskHandle, Signal, TokenId, TokenSeqHandle,
};
