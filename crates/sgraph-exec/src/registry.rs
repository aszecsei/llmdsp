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
use crate::params::{BindingError, ChoiceParam, NarrowedLiteral, ParamType};
use crate::path::InstancePath;

#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum BuildError {
    #[error("unknown node type {type_name:?}; this runtime provides: {known}")]
    UnknownNodeType { type_name: String, known: String },

    #[error("node type {node_type} rejected its configuration: {reason}")]
    Rejected {
        node_type: &'static str,
        reason: String,
    },
}

/// The structural configuration one node instance is built from.
pub struct NodeConfig<'a> {
    declaration: &'static NodeDeclaration,
    path: &'a InstancePath,
    choices: BTreeMap<&'static str, &'static str>,
    references: BTreeMap<&'static str, String>,
    maps: BTreeMap<&'static str, sgraph_format::TokenMap>,
}

impl<'a> NodeConfig<'a> {
    pub fn new(declaration: &'static NodeDeclaration, path: &'a InstancePath) -> Self {
        Self {
            declaration,
            path,
            choices: BTreeMap::new(),
            references: BTreeMap::new(),
            maps: BTreeMap::new(),
        }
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

    /// Fixes a choice parameter from the text a workflow wrote.
    ///
    /// The stored value is the declared `&'static str`, never the caller's, so
    /// every later comparison is against something that provably came from the
    /// declaration. An unknown variant fails here rather than at the first
    /// evaluation.
    pub fn set_choice(&mut self, param: &str, variant: &str) -> Result<(), BindingError> {
        let spec = self
            .declaration
            .param(param)
            .ok_or_else(|| BindingError::UnknownParam {
                available: self.declaration.param_names(),
            })?;

        match spec.narrow(&sgraph_format::LiteralValue::Text(variant.to_string()))? {
            NarrowedLiteral::Variant(declared) => {
                self.fix_choice(spec.name, declared);
                Ok(())
            }
            NarrowedLiteral::Number(_)
            | NarrowedLiteral::Reference(..)
            | NarrowedLiteral::Map(_) => Err(BindingError::NotANumber {
                text: variant.to_string(),
            }),
        }
    }

    /// Stores an already-narrowed variant. Infallible by construction: the only
    /// way to obtain the `&'static str` is [`ParamSpec::narrow`], which returns
    /// it from the declaration.
    pub fn fix_choice(&mut self, param: &'static str, variant: &'static str) {
        self.choices.insert(param, variant);
    }

    /// Stores the declared name a [`Reference`](crate::ParamType::Reference)
    /// parameter binds. The loader has already checked the workflow declares
    /// it, since only the loader can.
    pub fn fix_reference(&mut self, param: &'static str, name: impl Into<String>) {
        self.references.insert(param, name.into());
    }

    /// Stores an already-validated map. Its keys were checked as token ids
    /// when the workflow was parsed, which is the only place that can produce
    /// a message naming the offending key.
    pub fn fix_map(&mut self, param: &'static str, map: sgraph_format::TokenMap) {
        self.maps.insert(param, map);
    }

    /// The map a parameter binds, or an empty one where nothing bound it --
    /// which for an offset map is the identity rather than a missing value.
    pub fn map(&self, param: &str) -> &sgraph_format::TokenMap {
        static EMPTY: std::sync::LazyLock<sgraph_format::TokenMap> =
            std::sync::LazyLock::new(sgraph_format::TokenMap::new);
        self.maps.get(param).unwrap_or(&EMPTY)
    }

    /// The declared name a reference parameter binds.
    ///
    /// Panics when nothing bound it: a reference has no default, so a node that
    /// reaches construction without one means the loader let an unbound
    /// reference through.
    #[track_caller]
    pub fn reference(&self, param: &str) -> &str {
        self.references
            .get(param)
            .map(String::as_str)
            .unwrap_or_else(|| {
                panic!(
                    "node type {} parameter {param:?} names a declared input, output, or argument, \
                 but nothing bound it and a reference has no default",
                    self.declaration.type_name
                )
            })
    }

    /// The variant a choice parameter resolved to, as the typed enum its
    /// declaration was generated from.
    ///
    /// This is where narrowing pays off: the caller matches exhaustively over a
    /// real type, so a declaration that gains a variant the node never handled
    /// is a compile error rather than a panic on the first workflow using it.
    #[track_caller]
    pub fn choice_as<T: ChoiceParam>(&self, param: &str) -> T {
        let text = self.choice(param);
        T::from_variant(text).unwrap_or_else(|| {
            panic!(
                "node type {} declares variant {text:?} for parameter {param:?}, which its \
                 choice enum does not accept; the two were not generated together",
                self.declaration.type_name
            )
        })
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
