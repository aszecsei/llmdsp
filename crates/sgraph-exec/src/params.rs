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
//!
//! # Narrowing text to a variant
//!
//! A binding may carry arbitrary text; a `choice` parameter accepts only its
//! declared variants. [`choice_param!`](crate::choice_param) generates the Rust
//! enum *and* the declared variant list from one source, so the two cannot
//! drift apart, and `from_variant` is the only crossing from text into the
//! enum. A node then matches exhaustively over a real type instead of comparing
//! strings with an `unreachable!` arm for the case where its declaration grew a
//! variant the node never handled.

use sgraph_format::{LiteralValue, Range};

// ---------------------------------------------------------------- declared

/// A parameter's type, its validation range, and its default (section 4.3).
///
/// Default and range live inside the variant so that a `choice` cannot carry a
/// numeric default, and a `bool` cannot carry a range that would never be
/// checked.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ParamType {
    Float {
        default: f64,
        range: Range,
    },
    Int {
        default: i64,
        range: Range,
    },
    Bool {
        default: bool,
    },
    Choice {
        default: &'static str,
        variants: &'static [&'static str],
    },
    /// A token-keyed map of offsets. Structural: no signal carries a map, and
    /// nothing per-evaluation would know what to do with one.
    TokenMap,

    /// Names something the *workflow* declares -- an input, an output, or an
    /// argument.
    ///
    /// Distinct from [`Choice`](ParamType::Choice) because the valid set is not
    /// fixed by the node type: an `Output` node binds one of whatever outputs
    /// the workflow around it happens to declare. Narrowing therefore happens
    /// against the document, at load, rather than against a `&'static` list.
    Reference {
        space: NameSpace,
    },
}

/// Which of a workflow's declaration lists a [`Reference`](ParamType::Reference)
/// parameter names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NameSpace {
    Input,
    Output,
    Argument,
}

impl NameSpace {
    pub fn describe(self) -> &'static str {
        match self {
            NameSpace::Input => "input",
            NameSpace::Output => "output",
            NameSpace::Argument => "argument",
        }
    }
}

impl ParamType {
    /// Whether a connected `scalar`/`bool` edge may drive this parameter.
    ///
    /// Only the numeric kinds. A variant and a declared name are both
    /// structural: no signal type carries either, so both are fixed when the
    /// node is constructed.
    pub fn is_dynamic(self) -> bool {
        matches!(
            self,
            ParamType::Float { .. } | ParamType::Int { .. } | ParamType::Bool { .. }
        )
    }

    /// The declared default as the number a dynamic parameter resolves to.
    /// `None` for `choice`, which has no numeric form.
    pub fn default_value(self) -> Option<f64> {
        match self {
            ParamType::Float { default, .. } => Some(default),
            ParamType::Int { default, .. } => Some(default as f64),
            ParamType::Bool { default } => Some(if default { 1.0 } else { 0.0 }),
            ParamType::Choice { .. } | ParamType::Reference { .. } | ParamType::TokenMap => None,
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
            ParamType::Choice { .. } | ParamType::Reference { .. } | ParamType::TokenMap => {
                Err(ParamError::NotDynamic)
            }
        }
    }
}

fn in_range(value: f64, range: Range) -> Result<(), ParamError> {
    if range.contains(value) {
        Ok(())
    } else {
        Err(ParamError::OutOfRange {
            value,
            min: range.min,
            max: range.max,
        })
    }
}

// -------------------------------------------------------------- narrowing

/// A closed set of variant names, paired with the Rust type representing them.
/// Implemented only by [`choice_param!`](crate::choice_param).
pub trait ChoiceParam: Sized + Copy + 'static {
    const VARIANTS: &'static [&'static str];

    /// The only crossing from arbitrary text into the enum.
    fn from_variant(variant: &str) -> Option<Self>;

    fn as_variant(self) -> &'static str;
}

/// Declares a `choice` parameter's variants once, as both a Rust enum and the
/// `&'static [&'static str]` a [`ParamSpec`] carries.
///
/// One source for both is the point. Written separately, a declaration that
/// gained a variant its factory never handled would compile fine and panic on
/// the first workflow that used it.
///
/// ```
/// use sgraph_exec::choice_param;
///
/// choice_param! {
///     /// What to do when the candidate set is empty (section 4.3).
///     pub enum OnEmpty {
///         Error => "error",
///         Ignore => "ignore",
///         KeepTop1 => "keep_top_1",
///     }
/// }
///
/// assert_eq!(OnEmpty::VARIANTS, ["error", "ignore", "keep_top_1"]);
/// assert_eq!(OnEmpty::parse_variant("keep_top_1"), Some(OnEmpty::KeepTop1));
/// assert_eq!(OnEmpty::parse_variant("keep_top1"), None);
/// assert_eq!(OnEmpty::Error.variant(), "error");
/// ```
#[macro_export]
macro_rules! choice_param {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident {
            $( $(#[$variant_meta:meta])* $variant:ident => $text:literal ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        $vis enum $name {
            $( $(#[$variant_meta])* $variant ),+
        }

        impl $name {
            /// Every declared variant, in declaration order. Usable in the
            /// `const` initializer of a `ParamSpec`.
            pub const VARIANTS: &'static [&'static str] = &[ $($text),+ ];

            /// The text this variant is written as. `const`, so a declaration
            /// can name its own default without repeating the string.
            pub const fn variant(self) -> &'static str {
                match self {
                    $( $name::$variant => $text, )+
                }
            }

            pub fn parse_variant(variant: &str) -> Option<Self> {
                match variant {
                    $( $text => Some($name::$variant), )+
                    _ => None,
                }
            }
        }

        impl $crate::params::ChoiceParam for $name {
            const VARIANTS: &'static [&'static str] = $name::VARIANTS;

            fn from_variant(variant: &str) -> Option<Self> {
                $name::parse_variant(variant)
            }

            fn as_variant(self) -> &'static str {
                self.variant()
            }
        }
    };
}

// --------------------------------------------------------------- bindings

/// Why a parameter binding written in a workflow cannot be honoured.
///
/// Separate from the node and parameter it applies to, so the check has one
/// implementation and the caller supplies the identity.
#[derive(Debug, Clone, thiserror::Error, PartialEq)]
pub enum BindingError {
    #[error("this node has no such parameter; it declares: {available}")]
    UnknownParam { available: String },

    #[error("expected one of its declared variants ({variants}), got {found}")]
    NotAVariant { found: String, variants: String },

    #[error("expected the name of a declared {space}, got {found}")]
    NotAName { space: &'static str, found: String },

    #[error("expected a map from token id to offset, got {found}")]
    NotAMap { found: String },

    #[error("this parameter takes a map, so it must be bound; nothing binds it")]
    MapUnbound,

    #[error("this workflow declares no {space} named {name:?}; it declares: {declared}")]
    UnknownName {
        space: &'static str,
        name: String,
        declared: String,
    },

    #[error("this parameter names a declared {space}, so it must be bound; nothing binds it")]
    ReferenceUnbound { space: &'static str },

    #[error("{variant:?} is not one of its declared variants ({variants})")]
    UnknownVariant { variant: String, variants: String },

    #[error("expected a number, got the text {text:?}; only a choice parameter takes text")]
    NotANumber { text: String },

    #[error("a {kind} parameter cannot come from an argument, because arguments are numeric")]
    StructuralFromArgument { kind: &'static str },

    #[error("{0}")]
    Value(#[from] ParamError),

    #[error("argument {argument:?} is not declared by this workflow; it declares: {declared}")]
    UnknownArgument { argument: String, declared: String },

    #[error("the child declares argument {argument:?} with no default, so the parent must bind it")]
    ChildArgumentUnbound { argument: String },

    #[error(
        "argument {argument:?} ranges over [{argument_min}, {argument_max}], wider than the \
         parameter's [{param_min}, {param_max}]; a request could otherwise supply a value this \
         parameter rejects"
    )]
    RangeNotContained {
        argument: String,
        argument_min: f64,
        argument_max: f64,
        param_min: f64,
        param_max: f64,
    },
}

/// A literal that has been checked against the parameter it binds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NarrowedLiteral<'a> {
    Number(f64),
    /// Borrowed from the *declaration*, not from the workflow text, so every
    /// later comparison is against a value that provably came from the closed
    /// set.
    Variant(&'static str),
    /// Text that is syntactically a name. Whether the workflow declares it is
    /// checked by the loader, which is the only place that knows.
    Reference(&'a str, NameSpace),
    /// A token-keyed map, already validated key by key at parse time.
    Map(&'a sgraph_format::TokenMap),
}

impl ParamSpec {
    /// The range this parameter validates against, if it declares one.
    pub fn range(&self) -> Option<Range> {
        match self.ty {
            ParamType::Float { range, .. } | ParamType::Int { range, .. } => Some(range),
            ParamType::Bool { .. }
            | ParamType::Choice { .. }
            | ParamType::Reference { .. }
            | ParamType::TokenMap => None,
        }
    }

    /// Narrows a literal to this parameter's declared type.
    pub fn narrow<'a>(&self, value: &'a LiteralValue) -> Result<NarrowedLiteral<'a>, BindingError> {
        match self.ty {
            ParamType::TokenMap => {
                value
                    .as_map()
                    .map(NarrowedLiteral::Map)
                    .ok_or_else(|| BindingError::NotAMap {
                        found: value.describe(),
                    })
            }
            ParamType::Reference { space } => {
                let Some(text) = value.as_text() else {
                    return Err(BindingError::NotAName {
                        space: space.describe(),
                        found: value.describe(),
                    });
                };
                Ok(NarrowedLiteral::Reference(text, space))
            }
            ParamType::Choice { variants, .. } => {
                let Some(text) = value.as_text() else {
                    return Err(BindingError::NotAVariant {
                        found: value.describe(),
                        variants: variants.join(", "),
                    });
                };
                variants
                    .iter()
                    .find(|candidate| **candidate == text)
                    .map(|declared| NarrowedLiteral::Variant(declared))
                    .ok_or_else(|| BindingError::UnknownVariant {
                        variant: text.to_string(),
                        variants: variants.join(", "),
                    })
            }
            _ => {
                let Some(number) = value.as_f64() else {
                    let text = value.as_text().unwrap_or_default().to_string();
                    return Err(BindingError::NotANumber { text });
                };
                self.check(number)?;
                Ok(NarrowedLiteral::Number(number))
            }
        }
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
        debug_assert_eq!(
            value.fract(),
            0.0,
            "parameter {name:?} passed its int check as {value}"
        );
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
