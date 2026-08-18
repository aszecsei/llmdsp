//! Node parameters (sections 4.3, 4.5).
//!
//! Section 4.5 gives a parameter three possible sources, in precedence order:
//! a connected `scalar`/`bool` edge, a workflow argument, or a literal. Nodes
//! see none of that. The executor resolves all three into a plain number before
//! `apply` runs, so there is exactly one place where precedence is implemented
//! and a node cannot accidentally read the wrong source.
//!
//! # Dynamic and structural parameters
//!
//! A parameter whose type is `float`, `int`, or `bool` is *dynamic*: an edge can
//! drive it, so its value may change on every evaluation and its range must be
//! rechecked every time. A `choice` parameter -- section 4.3's
//! `on_empty: {error | ignore | keep_top_1}` is the motivating case -- is
//! *structural*: there is no signal type that carries a variant, so it is fixed
//! when the node is constructed and lives as a typed field on the node itself.
//!
//! That split is why [`ParamValues`] carries only dynamic parameters. A node
//! reading a choice reads its own field, which means the match is exhaustive at
//! compile time rather than a string comparison per token.

use sgraph_format::Range;

// ---------------------------------------------------------------- declared

/// A parameter's type, its validation range, and its default (section 4.3).
///
/// Default and range live inside the variant so that a `choice` cannot carry a
/// numeric default, and a `bool` cannot carry a range that would never be
/// checked.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ParamType {
    Float { default: f64, range: Range },
    Int { default: i64, range: Range },
    Bool { default: bool },
    Choice { default: &'static str, variants: &'static [&'static str] },
}

impl ParamType {
    /// Whether a connected `scalar`/`bool` edge may drive this parameter.
    pub fn is_dynamic(self) -> bool {
        !matches!(self, ParamType::Choice { .. })
    }

    /// The declared default as the number a dynamic parameter resolves to.
    /// `None` for `choice`, which has no numeric form.
    pub fn default_value(self) -> Option<f64> {
        match self {
            ParamType::Float { default, .. } => Some(default),
            ParamType::Int { default, .. } => Some(default as f64),
            ParamType::Bool { default } => Some(if default { 1.0 } else { 0.0 }),
            ParamType::Choice { .. } => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParamSpec {
    pub name: &'static str,
    pub ty: ParamType,
    pub description: &'static str,
}

/// Why a supplied parameter value was rejected.
///
/// Separate from the node's identity so the check has one implementation;
/// callers wrap it with the instance path that produced it.
#[derive(Debug, Clone, Copy, thiserror::Error, PartialEq)]
pub enum ParamError {
    #[error("{value} is outside the declared range [{min}, {max}]")]
    OutOfRange { value: f64, min: f64, max: f64 },

    #[error("{value} is not finite")]
    NotFinite { value: f64 },

    #[error("{value} is not an integer, and this parameter is declared int")]
    NotAnInteger { value: f64 },

    #[error("{value} is neither 0 nor 1, and this parameter is declared bool")]
    NotABool { value: f64 },

    #[error(
        "this parameter is a choice; no signal type carries a variant, so it is fixed when the \
         node is constructed and cannot be driven by an edge"
    )]
    NotDynamic,
}

impl ParamSpec {
    /// Validates a resolved value against the declaration.
    ///
    /// Runs on every evaluation for a signal-driven parameter, which is the
    /// whole reason it exists: a literal or argument value is checked once at
    /// the request boundary, but an edge can deliver anything at any time.
    pub fn check(&self, value: f64) -> Result<(), ParamError> {
        if !value.is_finite() {
            return Err(ParamError::NotFinite { value });
        }
        match self.ty {
            ParamType::Float { range, .. } => in_range(value, range),
            ParamType::Int { range, .. } => {
                if value.fract() != 0.0 {
                    return Err(ParamError::NotAnInteger { value });
                }
                in_range(value, range)
            }
            ParamType::Bool { .. } => {
                if value == 0.0 || value == 1.0 {
                    Ok(())
                } else {
                    Err(ParamError::NotABool { value })
                }
            }
            ParamType::Choice { .. } => Err(ParamError::NotDynamic),
        }
    }
}

fn in_range(value: f64, range: Range) -> Result<(), ParamError> {
    if range.contains(value) {
        Ok(())
    } else {
        Err(ParamError::OutOfRange { value, min: range.min, max: range.max })
    }
}

// ---------------------------------------------------------------- resolved

/// One dynamic parameter, already resolved and validated for this evaluation.
///
/// Stored as `f64` for the same reason [`ResolvedArgs`](sgraph_format::ResolvedArgs)
/// is: the declared type governs validation on the way in, not representation
/// once through.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParamValue {
    pub name: &'static str,
    pub value: f64,
}

/// The parameter values visible to one `apply` call.
///
/// Lookup is by name over a handful of entries. The linear scan is deliberate:
/// index-based access would be marginally faster and would silently read the
/// wrong parameter the first time a descriptor's parameter order changed, and
/// nothing in a per-token budget dominated by a 128k-entry sort will notice
/// three string comparisons.
#[derive(Debug, Clone, Copy)]
pub struct ParamValues<'a> {
    entries: &'a [ParamValue],
}

impl<'a> ParamValues<'a> {
    pub fn new(entries: &'a [ParamValue]) -> Self {
        Self { entries }
    }

    pub fn entries(&self) -> &'a [ParamValue] {
        self.entries
    }

    /// The raw resolved value.
    ///
    /// Panics rather than returning an error: parameter names come from the
    /// node's own declaration, which the executor used to build this set, so a
    /// miss is a mismatch between a node and its declaration rather than
    /// anything a workflow author can cause.
    #[track_caller]
    pub fn get(&self, name: &str) -> f64 {
        self.entries
            .iter()
            .find(|entry| entry.name == name)
            .unwrap_or_else(|| self.missing(name))
            .value
    }

    pub fn float(&self, name: &str) -> f64 {
        self.get(name)
    }

    /// The value of a parameter declared `int`. Integrality was established when
    /// the value was checked against its spec.
    #[track_caller]
    pub fn int(&self, name: &str) -> i64 {
        let value = self.get(name);
        debug_assert_eq!(value.fract(), 0.0, "parameter {name:?} passed its int check as {value}");
        value as i64
    }

    /// The value of a parameter declared `bool`. Likewise already checked.
    #[track_caller]
    pub fn bool(&self, name: &str) -> bool {
        let value = self.get(name);
        debug_assert!(
            value == 0.0 || value == 1.0,
            "parameter {name:?} passed its bool check as {value}"
        );
        value != 0.0
    }

    #[cold]
    #[track_caller]
    fn missing(&self, name: &str) -> ! {
        let supplied: Vec<&str> = self.entries.iter().map(|entry| entry.name).collect();
        panic!(
            "executor bug: node read parameter {name:?}, which was not resolved for this \
             evaluation. Resolved: [{}].",
            supplied.join(", ")
        )
    }
}
