//! Instance paths (section 4.6, "Namespacing").
//!
//! Node state and RNG streams key on *instance path*, not node id:
//! `(request_seed, "loop_a/pi_ctrl")`. The PRD's reason is that two instances
//! of the same control subgraph must not share a stream, since their outputs
//! would then correlate in a way that is very hard to diagnose from outside.
//!
//! The path is also the input to RNG stream derivation, so its encoding has to
//! be unambiguous: distinct instances must never produce the same byte string.
//! A single reserved separator with no escape rule gets that, provided no
//! segment may contain it -- which is what [`InstancePath`] enforces on the way
//! in rather than trusting callers.

use std::fmt;

/// Separates instance path segments. Reserved: no node id may contain it.
pub const SEPARATOR: char = '/';

#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum PathError {
    #[error("node id is empty; every node needs an id to key its state and RNG stream on")]
    EmptySegment,

    #[error(
        "node id {id:?} contains '/', which is reserved as the instance path separator; \
         two different nestings would otherwise derive the same RNG stream"
    )]
    SeparatorInSegment { id: String },
}

/// The identity of one node instance in a fully inlined graph.
///
/// Cheap to clone but not free -- it owns a `String`. Nodes are inlined once at
/// load, so paths are built once and thereafter borrowed.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InstancePath(String);

impl InstancePath {
    /// A node in the root workflow. Its path is just its id.
    pub fn root(id: &str) -> Result<Self, PathError> {
        check_segment(id)?;
        Ok(Self(id.to_string()))
    }

    /// A node inside the subgraph instantiated at `self`.
    pub fn child(&self, id: &str) -> Result<Self, PathError> {
        check_segment(id)?;
        let mut path = String::with_capacity(self.0.len() + 1 + id.len());
        path.push_str(&self.0);
        path.push(SEPARATOR);
        path.push_str(id);
        Ok(Self(path))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Outermost first. The last segment is the node's own id.
    pub fn segments(&self) -> impl Iterator<Item = &str> {
        self.0.split(SEPARATOR)
    }

    /// The subgraph instance this node lives in, or `None` for a root node.
    pub fn parent(&self) -> Option<Self> {
        self.0
            .rsplit_once(SEPARATOR)
            .map(|(parent, _)| Self(parent.to_string()))
    }

    /// The node's own id, without its enclosing subgraph instances.
    pub fn leaf(&self) -> &str {
        self.0
            .rsplit_once(SEPARATOR)
            .map_or(self.0.as_str(), |(_, leaf)| leaf)
    }

    /// Subgraph nesting depth. A root node is at depth 1.
    pub fn depth(&self) -> usize {
        self.0.matches(SEPARATOR).count() + 1
    }
}

impl fmt::Display for InstancePath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

fn check_segment(id: &str) -> Result<(), PathError> {
    if id.is_empty() {
        return Err(PathError::EmptySegment);
    }
    if id.contains(SEPARATOR) {
        return Err(PathError::SeparatorInSegment { id: id.to_string() });
    }
    Ok(())
}
