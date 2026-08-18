//! Executor: signal pool, node trait/registry, scheduling, commit. Steps 2-7.
//! Deliberately does not depend on sgraph-llama; it defines the Backend trait
//! that sgraph-llama implements, so the test suite can run on a FakeBackend.

pub mod backend;
pub mod executor;
pub mod expand;
pub mod fake;
pub mod graph;
pub mod node;
pub mod palette;
pub mod params;
pub mod path;
pub mod pool;
pub mod registry;
pub mod request;
pub mod rng;
pub mod signal;
pub mod state;
pub mod stream_key;

pub use backend::{Backend, BackendError, Capabilities, LogitsFor, SeqId};
pub use executor::{Completion, Executor, Prefix, Request, RunError, StartError, Step, StopReason};
pub use expand::{
    Endpoint, Expansion, FlatEdge, NoSubgraphs, ScopedBinding, SubgraphResolver, WorkflowLibrary,
    expand,
};
pub use fake::FakeBackend;
pub use graph::{
    CompiledGraph, CompiledNode, CostEstimate, LoadError, Loaded, LoadedNode, ParamBinding,
    ParamPlan, PortSource, check_capabilities, compile, compile_root, load, load_root,
};
pub use node::{
    Contract, CostClass, EvalCtx, EvalError, Node, NodeCtx, NodeDeclaration, NodeFactory, NodeRole,
    Outputs, PortAccess, PortSpec, Ports, SortRequirement,
};
pub use palette::SampleMode;
pub use params::{
    BindingError, ChoiceParam, NameSpace, NarrowedLiteral, ParamError, ParamSpec, ParamType,
    ParamValue, ParamValues,
};
pub use path::{InstancePath, PathError};
pub use pool::{PoolStats, Recyclable, SignalPool};
pub use registry::{BuildError, NodeConfig, NodeRegistry};
pub use request::RequestParams;
pub use rng::{StreamPosition, StreamRng};
pub use signal::{
    Candidate, CandidateSet, DistHandle, FieldHandle, MaskHandle, Signal, TokenId, TokenSeqHandle,
};
pub use state::{Checkpoint, NodeIndex, NodeState, RequestState, StateError};
pub use stream_key::StreamKey;
