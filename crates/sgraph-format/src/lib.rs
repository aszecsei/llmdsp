//! Workflow format: schema types, content hash (JCS / RFC 8785), the
//! derived-argument expression grammar, and load-time validation.
//!
//! There is one format, not a separate subgraph format (D8). What distinguishes
//! a workflow that can be executed directly from one that can only be embedded
//! is whether its interface satisfies the root conformance profile.

pub mod args;
pub mod error;
pub mod expr;
pub mod hash;
pub mod uid;
pub mod workflow;

pub use args::{ArgError, ResolvedArgs, resolve};
pub use error::{ExprError, ExprResult, Span};
pub use expr::{BinOp, Expr};
pub use hash::{ContentHash, HashError, canonical_bytes};
pub use uid::{Identity, Uid, UidError};
pub use workflow::{
    ArgType, ArgValue, ArgumentDecl, Arity, Binding, CURRENT_SCHEMA_VERSION, Constraints,
    DerivedExpr, Edge, Limits, LiteralValue, Metadata, NodeBody, NodeId, NodeInstance, PortDecl,
    PortRef, Range, SignalKind, SignalSpec, TokenMap, Workflow,
};
