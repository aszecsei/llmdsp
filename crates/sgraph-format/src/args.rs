//! Argument resolution (section 4.5).
//!
//! Resolution happens once, at the request boundary -- never mid-generation.
//! Every failure here is a 400 at the API: unknown argument, out of range,
//! missing with no default, or a derived expression that cannot be evaluated
//! totally.
//!
//! Derived arguments are evaluated in dependency order. Cycles are a load-time
//! error rather than a stack overflow at request time.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::{
    error::ExprError,
    workflow::{ArgType, ArgValue, ArgumentDecl, Range},
};

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum ArgError {
    #[error("unknown argument {name:?}; this workflow declares: {declared}")]
    Unknown { name: String, declared: String },

    #[error(
        "argument {name:?} is derived and is computed from other arguments, so it cannot be supplied"
    )]
    SuppliedDerived { name: String },

    #[error("argument {name:?} has no default and was not supplied")]
    Missing { name: String },

    #[error("argument {name:?} = {value} is outside its declared range [{min}, {max}]")]
    OutOfRange {
        name: String,
        value: f64,
        min: f64,
        max: f64,
    },

    #[error("argument {name:?} is declared {expected:?} but got a non-integral value {value}")]
    NotAnInteger {
        name: String,
        expected: ArgType,
        value: f64,
    },

    #[error("argument {name:?} is declared bool but got {value}, which is neither 0 nor 1")]
    NotABool { name: String, value: f64 },

    #[error("derived argument {name:?} references {missing:?}, which is not declared")]
    DerivedReferencesUnknown { name: String, missing: String },

    #[error("derived argument {name:?} could not be evaluated: {source}")]
    DerivedEval {
        name: String,
        #[source]
        source: ExprError,
    },

    #[error("derived arguments form a cycle: {}", .cycle.join(" -> "))]
    Cycle { cycle: Vec<String> },

    #[error(
        "argument {name:?} declares both a default and a derived expression; a derived argument is computed, so a default would be silently ignored"
    )]
    DerivedWithDefault { name: String },
}

/// The resolved argument map: every declared argument, as an f64.
///
/// Values are stored as f64 uniformly because that is what node parameters and
/// the expression evaluator consume; `ArgType` governs validation on the way
/// in, not representation once through.
pub type ResolvedArgs = BTreeMap<String, f64>;

/// Resolves a request's argument map against a workflow's declarations.
///
/// The returned map is echoed in the API response, which is what makes a logged
/// completion re-derivable from its own metadata (section 6.2).
pub fn resolve(
    decls: &[ArgumentDecl],
    supplied: &BTreeMap<String, ArgValue>,
) -> Result<ResolvedArgs, ArgError> {
    let by_name: HashMap<&str, &ArgumentDecl> =
        decls.iter().map(|d| (d.name.as_str(), d)).collect();

    for decl in decls {
        if decl.derived.is_some() && decl.default.is_some() {
            return Err(ArgError::DerivedWithDefault {
                name: decl.name.clone(),
            });
        }
    }

    // Reject anything supplied that we cannot honour, before computing
    // anything. A request that names a nonexistent knob is a mistake worth
    // surfacing, not something to silently drop.
    for name in supplied.keys() {
        let Some(decl) = by_name.get(name.as_str()) else {
            let mut declared: Vec<&str> = by_name.keys().copied().collect();
            declared.sort_unstable();
            return Err(ArgError::Unknown {
                name: name.clone(),
                declared: if declared.is_empty() {
                    "(none)".to_string()
                } else {
                    declared.join(", ")
                },
            });
        };
        if decl.derived.is_some() {
            return Err(ArgError::SuppliedDerived { name: name.clone() });
        }
    }

    // Direct arguments first: supplied value, else declared default, else error.
    let mut resolved = ResolvedArgs::new();
    for decl in decls.iter().filter(|d| d.derived.is_none()) {
        let value = supplied
            .get(&decl.name)
            .or(decl.default.as_ref())
            .ok_or_else(|| ArgError::Missing {
                name: decl.name.clone(),
            })?
            .as_f64();

        check_type(decl, value)?;
        check_range(&decl.name, value, decl.range.as_ref())?;
        resolved.insert(decl.name.clone(), value);
    }

    for name in derivation_order(decls, &by_name)? {
        let decl = by_name[name.as_str()];
        let expr = decl
            .derived
            .as_ref()
            .expect("only derived arguments are ordered");

        let scope: HashMap<String, f64> = resolved.clone().into_iter().collect();
        let value = expr
            .ast()
            .eval(&scope)
            .map_err(|source| ArgError::DerivedEval {
                name: decl.name.clone(),
                source,
            })?;

        check_type(decl, value)?;
        check_range(&decl.name, value, decl.range.as_ref())?;
        resolved.insert(decl.name.clone(), value);
    }

    Ok(resolved)
}

fn check_range(name: &str, value: f64, range: Option<&Range>) -> Result<(), ArgError> {
    match range {
        Some(range) if !range.contains(value) => Err(ArgError::OutOfRange {
            name: name.to_string(),
            value,
            min: range.min,
            max: range.max,
        }),
        _ => Ok(()),
    }
}

fn check_type(decl: &ArgumentDecl, value: f64) -> Result<(), ArgError> {
    match decl.ty {
        ArgType::Float => Ok(()),
        ArgType::Int if value.fract() != 0.0 => Err(ArgError::NotAnInteger {
            name: decl.name.clone(),
            expected: ArgType::Int,
            value,
        }),
        ArgType::Int => Ok(()),
        ArgType::Bool if value != 0.0 && value != 1.0 => Err(ArgError::NotABool {
            name: decl.name.clone(),
            value,
        }),
        ArgType::Bool => Ok(()),
    }
}

/// Topologically orders derived arguments so each is evaluated after everything
/// it reads. Returns a cycle error rather than recursing forever.
fn derivation_order(
    decls: &[ArgumentDecl],
    by_name: &HashMap<&str, &ArgumentDecl>,
) -> Result<Vec<String>, ArgError> {
    #[derive(Clone, Copy, PartialEq)]
    enum Mark {
        InProgress,
        Done,
    }

    let mut marks: HashMap<&str, Mark> = HashMap::new();
    let mut order = Vec::new();
    let mut stack: Vec<&str> = Vec::new();

    // Iterative post-order DFS. `stack` doubles as the cycle witness, so the
    // error names the actual loop rather than just asserting one exists.
    fn visit<'a>(
        name: &'a str,
        by_name: &HashMap<&'a str, &'a ArgumentDecl>,
        marks: &mut HashMap<&'a str, Mark>,
        stack: &mut Vec<&'a str>,
        order: &mut Vec<String>,
    ) -> Result<(), ArgError> {
        match marks.get(name) {
            Some(Mark::Done) => return Ok(()),
            Some(Mark::InProgress) => {
                let start = stack.iter().position(|n| *n == name).unwrap_or(0);
                let mut cycle: Vec<String> = stack[start..].iter().map(|s| s.to_string()).collect();
                cycle.push(name.to_string());
                return Err(ArgError::Cycle { cycle });
            }
            None => {}
        }

        let decl = by_name[name];
        let Some(expr) = &decl.derived else {
            // A direct argument is already resolved; it terminates the walk.
            marks.insert(name, Mark::Done);
            return Ok(());
        };

        marks.insert(name, Mark::InProgress);
        stack.push(name);

        for referenced in expr.ast().referenced_args() {
            let Some((canonical, _)) = by_name.get_key_value(referenced) else {
                return Err(ArgError::DerivedReferencesUnknown {
                    name: decl.name.clone(),
                    missing: referenced.to_string(),
                });
            };
            visit(canonical, by_name, marks, stack, order)?;
        }

        stack.pop();
        marks.insert(name, Mark::Done);
        order.push(decl.name.clone());
        Ok(())
    }

    let derived: HashSet<&str> = decls
        .iter()
        .filter(|d| d.derived.is_some())
        .map(|d| d.name.as_str())
        .collect();

    for decl in decls.iter().filter(|d| d.derived.is_some()) {
        let (canonical, _) = by_name.get_key_value(decl.name.as_str()).expect("declared");
        visit(canonical, by_name, &mut marks, &mut stack, &mut order)?;
    }

    debug_assert!(order.iter().all(|n| derived.contains(n.as_str())));
    Ok(order)
}
