use std::fmt;

/// Position in an expression source string, for diagnostics that point at the
/// offending character rather than just naming the expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub offset: usize,
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "col {}", self.offset + 1)
    }
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum ExprError {
    #[error("unexpected character {ch:?} at {span}")]
    UnexpectedChar { ch: char, span: Span },

    #[error("unexpected end of expression; expected {expected}")]
    UnexpectedEnd { expected: &'static str },

    #[error("expected {expected} at {span}, found {found:?}")]
    Expected {
        expected: &'static str,
        span: Span,
        found: String,
    },

    #[error("trailing input at {span}: {rest:?}")]
    TrailingInput { span: Span, rest: String },

    #[error("malformed number {text:?} at {span}")]
    BadNumber { text: String, span: Span },

    /// Section 4.5's grammar is closed by design (D2). Naming the rejected
    /// construct matters more than usual here, because the natural reaction to
    /// "syntax error" is to assume the feature exists and the syntax is wrong.
    #[error(
        "{construct} is not part of the expression grammar (see D2); use a Schmitt Trigger and a Crossfade in the graph instead"
    )]
    UnsupportedConstruct { construct: &'static str },

    #[error("unknown argument {name:?} referenced in expression")]
    UnknownArgument { name: String },

    #[error("division by zero")]
    DivisionByZero,

    #[error("expression evaluated to {value}, which is not a finite number")]
    NotFinite { value: f64 },

    #[error("derived argument cycle: {}", .0.join(" -> "))]
    Cycle(Vec<String>),
}

pub type ExprResult<T> = Result<T, ExprError>;
