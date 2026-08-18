//! The v1 node palette (section 4.3).
//!
//! Every node here is declaration plus implementation in one place, because the
//! two have to agree and splitting them is how they stop agreeing. The
//! declaration is what the scheduler reads -- contract, cost, ports, parameters
//! -- and the executor never sees anything else about a node.
//!
//! # What every node owes the scheduler
//!
//! Three declarations nothing can infer, each with a conservative answer:
//!
//! - **`preserves_sorting`**, false when unsure. A node wrongly claiming to
//!   preserve order makes the executor skip a needed sort, and the node
//!   downstream reads a set that merely looks ranked -- a wrong distribution
//!   with no error anywhere. Wrongly conservative only costs a sort.
//! - **`sort`**, sized as an upper bound. A gate whose `k` is signal-driven
//!   cannot know at load what it will ask for, so it declares the largest it
//!   could ever need: its parameter's range maximum.
//! - **`is_stochastic`**, true if the node might draw. A node that draws
//!   without declaring it panics rather than being handed a stream, because a
//!   stream with no checkpoint slot would survive a discarded speculation.

mod amplitude;
mod control;
mod fields;
mod gates;
mod history;
mod mixing;
mod probes;
mod sampling;
mod sources;

pub use amplitude::{SOFTMAX, TEMPERATURE};
pub use control::PI_CONTROLLER;
pub use fields::{APPLY, BIAS_FIELD, OnEmpty, PENALTY_FIELD};
pub use gates::{MIN_P, TOP_K, TOP_P};
pub use history::{ACCEPT_HISTORY, MULTI_TOKEN_SOURCE};
pub use mixing::SPLIT;
pub use probes::{ENTROPY, MAX_P, SURPRISAL};
pub use sampling::{SAMPLE, SampleMode};
pub use sources::{ARGUMENT, CONSTANT, INPUT, LOGITS, OUTPUT};

use crate::node::NodeDeclaration;
use crate::registry::NodeRegistry;

/// Every node this runtime provides.
///
/// One list, so the Canvas palette, the validator, and the documentation cannot
/// drift from one another.
pub fn declarations() -> Vec<&'static NodeDeclaration> {
    vec![
        &LOGITS,
        &CONSTANT,
        &ARGUMENT,
        &INPUT,
        &OUTPUT,
        &TEMPERATURE,
        &SOFTMAX,
        &SPLIT,
        &SAMPLE,
        &TOP_K,
        &TOP_P,
        &MIN_P,
        &BIAS_FIELD,
        &PENALTY_FIELD,
        &APPLY,
        &ACCEPT_HISTORY,
        &MULTI_TOKEN_SOURCE,
        &ENTROPY,
        &MAX_P,
        &SURPRISAL,
        &PI_CONTROLLER,
    ]
}

/// A registry holding the whole palette.
pub fn registry() -> NodeRegistry {
    let mut registry = NodeRegistry::new();
    for declaration in declarations() {
        registry.register(declaration);
    }
    registry
}
