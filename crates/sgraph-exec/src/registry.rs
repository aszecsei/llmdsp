//! The node registry: type name to node instance (section 4.1).
//!
//! A workflow names node types as strings (`{"type": "Temperature"}`). The
//! registry is the only place that mapping exists, which is what makes the
//! runtime's palette a closed, enumerable set -- section 5.1's Canvas reads the
//! same list, and an unknown type is a load error naming what *is* available
//! rather than a silent no-op.
//!
//! # What the factory receives
//!
//! Only *structural* parameters (see [`crate::params`]): the ones no signal can
//! drive, which a node needs at construction because they decide its shape or
//! its behavior's discrete mode. Dynamic parameters are deliberately absent --
//! they are resolved per evaluation, so baking one into a node would freeze a
//! value section 4.5 says an edge may change every token.

use std::collections::BTreeMap;

use crate::node::{Node, NodeDeclaration};
use crate::params::ParamType;
use crate::path::InstancePath;

#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum BuildError {
    #[error("unknown node type {type_name:?}; this runtime provides: {known}")]
    UnknownNodeType { type_name: String, known: String },

    #[error("node type {node_type} has no parameter named {param:?}")]
    UnknownParam { node_type: &'static str, param: String },

    #[error(
        "node type {node_type} parameter {param:?} is not a choice, so it cannot be fixed at \
         construction; bind it as a literal, an argument, or an edge instead"
    )]
    NotAChoice { node_type: &'static str, param: String },

    #[error("node type {node_type} parameter {param:?} has no variant {variant:?}; it accepts: {variants}")]
    UnknownVariant { node_type: &'static str, param: &'static str, variant: String, variants: String },
}

/// The structural configuration one node instance is built from.
pub struct NodeConfig<'a> {
    declaration: &'static NodeDeclaration,
    path: &'a InstancePath,
    choices: BTreeMap<&'static str, &'static str>,
}

impl<'a> NodeConfig<'a> {
    pub fn new(declaration: &'static NodeDeclaration, path: &'a InstancePath) -> Self {
        Self { declaration, path, choices: BTreeMap::new() }
    }

    pub fn declaration(&self) -> &'static NodeDeclaration {
        self.declaration
    }

    /// The instance this node will occupy. Factories use it for diagnostics;
    /// it is *not* what state or RNG key on at construction time, since a node
    /// holds neither.
    pub fn path(&self) -> &InstancePath {
        self.path
    }

    /// Fixes a choice parameter, resolving the supplied text to the declared
    /// `&'static str` variant so downstream comparisons are pointer-shaped and
    /// an unknown variant fails here rather than at the first evaluation.
    pub fn set_choice(&mut self, param: &str, variant: &str) -> Result<(), BuildError> {
        let node_type = self.declaration.type_name;
        let spec = self.declaration.param(param).ok_or_else(|| BuildError::UnknownParam {
            node_type,
            param: param.to_string(),
        })?;

        let ParamType::Choice { variants, .. } = spec.ty else {
            return Err(BuildError::NotAChoice { node_type, param: param.to_string() });
        };

        let resolved = variants.iter().find(|candidate| **candidate == variant).ok_or_else(|| {
            BuildError::UnknownVariant {
                node_type,
                param: spec.name,
                variant: variant.to_string(),
                variants: variants.join(", "),
            }
        })?;

        self.choices.insert(spec.name, resolved);
        Ok(())
    }

    /// The variant a choice parameter resolved to, falling back to its declared
    /// default.
    ///
    /// Panics on a name the declaration does not carry: a factory reads its own
    /// node type's parameters, so a miss is a mismatch between the factory and
    /// the declaration beside it.
    #[track_caller]
    pub fn choice(&self, param: &str) -> &'static str {
        let spec = self.declaration.param(param).unwrap_or_else(|| {
            panic!(
                "node type {} has no parameter {param:?}; its factory and its declaration \
                 disagree",
                self.declaration.type_name
            )
        });
        let ParamType::Choice { default, .. } = spec.ty else {
            panic!(
                "node type {} parameter {param:?} is not a choice",
                self.declaration.type_name
            )
        };
        self.choices.get(spec.name).copied().unwrap_or(default)
    }
}

/// The runtime's node palette.
#[derive(Default)]
pub struct NodeRegistry {
    declarations: BTreeMap<&'static str, &'static NodeDeclaration>,
}

impl NodeRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a node type.
    ///
    /// Panics on a malformed or duplicate declaration. Both are bugs in the
    /// palette rather than anything a workflow can cause, and startup is where
    /// they should stop the process.
    #[track_caller]
    pub fn register(&mut self, declaration: &'static NodeDeclaration) -> &mut Self {
        declaration.validate();
        let previous = self.declarations.insert(declaration.type_name, declaration);
        assert!(
            previous.is_none(),
            "node type {} is registered twice; type names address nodes in every workflow file, \
             so the second registration would silently shadow the first",
            declaration.type_name
        );
        self
    }

    pub fn get(&self, type_name: &str) -> Result<&'static NodeDeclaration, BuildError> {
        self.declarations.get(type_name).copied().ok_or_else(|| {
            let known: Vec<&str> = self.type_names().collect();
            BuildError::UnknownNodeType {
                type_name: type_name.to_string(),
                // An empty registry would otherwise render as "provides: "
                // with nothing after it, which reads as a truncated message
                // rather than as the actual situation.
                known: if known.is_empty() {
                    "(nothing; no node types are registered)".to_string()
                } else {
                    known.join(", ")
                },
            }
        })
    }

    /// Registered type names, sorted. This is the palette the Canvas enumerates.
    pub fn type_names(&self) -> impl Iterator<Item = &'static str> {
        self.declarations.keys().copied()
    }

    pub fn len(&self) -> usize {
        self.declarations.len()
    }

    pub fn is_empty(&self) -> bool {
        self.declarations.is_empty()
    }

    /// Builds one node instance and checks the ports it produced.
    pub fn instantiate(&self, config: &NodeConfig<'_>) -> Result<Box<dyn Node>, BuildError> {
        let declaration = config.declaration();
        let node = (declaration.factory)(config)?;
        node.ports().validate(declaration.type_name);
        Ok(node)
    }
}
