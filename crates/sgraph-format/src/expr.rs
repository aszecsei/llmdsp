//! The derived-argument expression grammar (section 4.5, D2).
//!
//! Deliberately closed and tiny:
//!
//! ```text
//! expr    := term (('+' | '-') term)*
//! term    := factor (('*' | '/' | '%') factor)*
//! factor  := '-' factor | primary
//! primary := number | arg_ref | 'min' '(' expr ',' expr ')'
//!          | 'max' '(' expr ',' expr ')' | '(' expr ')'
//! ```
//!
//! No comparisons, no ternary, no user functions, no loops, no I/O. Clamping is
//! the dominant real use and is `min(max(x, lo), hi)`, which is why min/max earn
//! their place and conditionals do not. Anything genuinely conditional belongs
//! in the graph as a Schmitt Trigger and a Crossfade, where it is visible and
//! inspectable, rather than hidden in a header string.
//!
//! Evaluation is *total*: division by zero and any non-finite result are errors,
//! never values that propagate.

use std::{collections::HashMap, fmt};

use crate::error::{ExprError, ExprResult, Span};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
}

impl BinOp {
    fn apply(self, lhs: f64, rhs: f64) -> ExprResult<f64> {
        let value = match self {
            BinOp::Add => lhs + rhs,
            BinOp::Sub => lhs - rhs,
            BinOp::Mul => lhs * rhs,
            BinOp::Div | BinOp::Rem if rhs == 0.0 => return Err(ExprError::DivisionByZero),
            BinOp::Div => lhs / rhs,
            BinOp::Rem => lhs % rhs,
        };
        finite(value)
    }

    fn symbol(self) -> char {
        match self {
            BinOp::Add => '+',
            BinOp::Sub => '-',
            BinOp::Mul => '*',
            BinOp::Div => '/',
            BinOp::Rem => '%',
        }
    }
}

fn finite(value: f64) -> ExprResult<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ExprError::NotFinite { value })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Literal(f64),
    Arg(String),
    Neg(Box<Expr>),
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Min(Box<Expr>, Box<Expr>),
    Max(Box<Expr>, Box<Expr>),
}

impl Expr {
    pub fn parse(source: &str) -> ExprResult<Self> {
        let tokens = lex(source)?;
        let mut parser = Parser {
            tokens: &tokens,
            pos: 0,
        };
        let expr = parser.parse_expr()?;
        if let Some(tok) = parser.peek() {
            return Err(ExprError::TrailingInput {
                span: tok.span,
                rest: source[tok.span.offset..].to_string(),
            });
        }
        Ok(expr)
    }

    /// Every argument name this expression reads. Used for cycle detection and
    /// for checking references resolve before any evaluation happens.
    pub fn referenced_args(&self) -> Vec<&str> {
        let mut out = Vec::new();
        self.walk(&mut |e| {
            if let Expr::Arg(name) = e {
                out.push(name.as_str());
            }
        });
        out.sort_unstable();
        out.dedup();
        out
    }

    fn walk<'a>(&'a self, f: &mut impl FnMut(&'a Expr)) {
        f(self);
        match self {
            Expr::Literal(_) | Expr::Arg(_) => {}
            Expr::Neg(inner) => inner.walk(f),
            Expr::Binary { lhs, rhs, .. } | Expr::Min(lhs, rhs) | Expr::Max(lhs, rhs) => {
                lhs.walk(f);
                rhs.walk(f);
            }
        }
    }

    pub fn eval(&self, args: &HashMap<String, f64>) -> ExprResult<f64> {
        match self {
            Expr::Literal(v) => Ok(*v),
            Expr::Arg(name) => args
                .get(name)
                .copied()
                .ok_or_else(|| ExprError::UnknownArgument { name: name.clone() }),
            Expr::Neg(inner) => finite(-inner.eval(args)?),
            Expr::Binary { op, lhs, rhs } => op.apply(lhs.eval(args)?, rhs.eval(args)?),
            // f64::min/max propagate the non-NaN operand, but both operands are
            // already checked finite by the time they get here.
            Expr::Min(a, b) => finite(a.eval(args)?.min(b.eval(args)?)),
            Expr::Max(a, b) => finite(a.eval(args)?.max(b.eval(args)?)),
        }
    }
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Expr::Literal(v) => write!(f, "{v}"),
            Expr::Arg(name) => write!(f, "{name}"),
            Expr::Neg(inner) => write!(f, "-({inner})"),
            Expr::Binary { op, lhs, rhs } => write!(f, "({lhs} {} {rhs})", op.symbol()),
            Expr::Min(a, b) => write!(f, "min({a}, {b})"),
            Expr::Max(a, b) => write!(f, "max({a}, {b})"),
        }
    }
}

// ------------------------------------------------------------------- lexer

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Number(f64),
    Ident(String),
    Op(BinOp),
    LParen,
    RParen,
    Comma,
}

#[derive(Debug, Clone)]
struct Token {
    tok: Tok,
    span: Span,
}

impl Token {
    fn describe(&self) -> String {
        match &self.tok {
            Tok::Number(v) => v.to_string(),
            Tok::Ident(s) => s.clone(),
            Tok::Op(o) => o.symbol().to_string(),
            Tok::LParen => "(".into(),
            Tok::RParen => ")".into(),
            Tok::Comma => ",".into(),
        }
    }
}

fn lex(source: &str) -> ExprResult<Vec<Token>> {
    let chars: Vec<char> = source.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;

    while i < chars.len() {
        let ch = chars[i];
        let span = Span { offset: i };

        if ch.is_whitespace() {
            i += 1;
            continue;
        }

        // Reject the constructs a reader is most likely to reach for, by name,
        // rather than emitting a bare syntax error that reads as "wrong syntax"
        // when the truth is "deliberately absent".
        let two: String = chars[i..(i + 2).min(chars.len())].iter().collect();
        let construct = match (ch, two.as_str()) {
            (_, "==") | (_, "!=") | (_, "<=") | (_, ">=") => Some("a comparison operator"),
            ('<', _) | ('>', _) => Some("a comparison operator"),
            (_, "&&") | (_, "||") => Some("a logical operator"),
            ('?', _) | (':', _) => Some("a conditional (ternary) expression"),
            _ => None,
        };
        if let Some(construct) = construct {
            return Err(ExprError::UnsupportedConstruct { construct });
        }

        match ch {
            '+' => out.push(Token {
                tok: Tok::Op(BinOp::Add),
                span,
            }),
            '-' => out.push(Token {
                tok: Tok::Op(BinOp::Sub),
                span,
            }),
            '*' => out.push(Token {
                tok: Tok::Op(BinOp::Mul),
                span,
            }),
            '/' => out.push(Token {
                tok: Tok::Op(BinOp::Div),
                span,
            }),
            '%' => out.push(Token {
                tok: Tok::Op(BinOp::Rem),
                span,
            }),
            '(' => out.push(Token {
                tok: Tok::LParen,
                span,
            }),
            ')' => out.push(Token {
                tok: Tok::RParen,
                span,
            }),
            ',' => out.push(Token {
                tok: Tok::Comma,
                span,
            }),
            c if c.is_ascii_digit() || c == '.' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    i += 1;
                }
                // Exponent notation, e.g. 1e-3.
                if i < chars.len() && (chars[i] == 'e' || chars[i] == 'E') {
                    let save = i;
                    i += 1;
                    if i < chars.len() && (chars[i] == '+' || chars[i] == '-') {
                        i += 1;
                    }
                    if i < chars.len() && chars[i].is_ascii_digit() {
                        while i < chars.len() && chars[i].is_ascii_digit() {
                            i += 1;
                        }
                    } else {
                        i = save;
                    }
                }
                let text: String = chars[start..i].iter().collect();
                let value = text.parse::<f64>().map_err(|_| ExprError::BadNumber {
                    text: text.clone(),
                    span,
                })?;
                out.push(Token {
                    tok: Tok::Number(finite(value)?),
                    span,
                });
                continue;
            }
            c if c.is_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                out.push(Token {
                    tok: Tok::Ident(chars[start..i].iter().collect()),
                    span,
                });
                continue;
            }
            other => return Err(ExprError::UnexpectedChar { ch: other, span }),
        }
        i += 1;
    }

    Ok(out)
}

// ------------------------------------------------------------------ parser

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&'a Token> {
        self.tokens.get(self.pos)
    }

    fn bump(&mut self) -> Option<&'a Token> {
        let tok = self.tokens.get(self.pos);
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn expect(&mut self, want: &Tok, expected: &'static str) -> ExprResult<()> {
        match self.bump() {
            Some(tok) if &tok.tok == want => Ok(()),
            Some(tok) => Err(ExprError::Expected {
                expected,
                span: tok.span,
                found: tok.describe(),
            }),
            None => Err(ExprError::UnexpectedEnd { expected }),
        }
    }

    fn parse_expr(&mut self) -> ExprResult<Expr> {
        let mut lhs = self.parse_term()?;
        while let Some(Token {
            tok: Tok::Op(op @ (BinOp::Add | BinOp::Sub)),
            ..
        }) = self.peek()
        {
            let op = *op;
            self.pos += 1;
            let rhs = self.parse_term()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> ExprResult<Expr> {
        let mut lhs = self.parse_factor()?;
        while let Some(Token {
            tok: Tok::Op(op @ (BinOp::Mul | BinOp::Div | BinOp::Rem)),
            ..
        }) = self.peek()
        {
            let op = *op;
            self.pos += 1;
            let rhs = self.parse_factor()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_factor(&mut self) -> ExprResult<Expr> {
        if let Some(Token {
            tok: Tok::Op(BinOp::Sub),
            ..
        }) = self.peek()
        {
            self.pos += 1;
            return Ok(Expr::Neg(Box::new(self.parse_factor()?)));
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> ExprResult<Expr> {
        let Some(token) = self.bump() else {
            return Err(ExprError::UnexpectedEnd {
                expected: "a number, argument, min/max, or an opening paren",
            });
        };

        match &token.tok {
            Tok::Number(v) => Ok(Expr::Literal(*v)),
            Tok::LParen => {
                let inner = self.parse_expr()?;
                self.expect(&Tok::RParen, "a closing paren")?;
                Ok(inner)
            }
            Tok::Ident(name) if name == "min" || name == "max" => {
                let is_min = name == "min";
                self.expect(&Tok::LParen, "an opening paren after min/max")?;
                let a = self.parse_expr()?;
                self.expect(&Tok::Comma, "a comma -- min/max are two-ary only")?;
                let b = self.parse_expr()?;
                self.expect(&Tok::RParen, "a closing paren")?;
                Ok(if is_min {
                    Expr::Min(Box::new(a), Box::new(b))
                } else {
                    Expr::Max(Box::new(a), Box::new(b))
                })
            }
            Tok::Ident(name) => {
                // A bare identifier followed by an open paren is a call attempt.
                if matches!(
                    self.peek(),
                    Some(Token {
                        tok: Tok::LParen,
                        ..
                    })
                ) {
                    return Err(ExprError::UnsupportedConstruct {
                        construct: "a user-defined function call",
                    });
                }
                Ok(Expr::Arg(name.clone()))
            }
            _ => Err(ExprError::Expected {
                expected: "a number, argument, min/max, or an opening paren",
                span: token.span,
                found: token.describe(),
            }),
        }
    }
}
