//! Workflow schema types (section 4.1).
//!
//! There is one format, not a separate subgraph format (D8). Every workflow
//! declares `inputs`, `arguments`, and `outputs`; whether it can be executed
//! directly is decided by the root conformance profile, not by its file type.
//!
//! Note that `inputs` and `arguments` are different things and both are needed
//! (D8): a control-loop subgraph needs a `dist` in and out, which no
//! request-time parameter can express.

use std::collections::BTreeMap;

use std::fmt;

use schemars::JsonSchema;
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

use crate::expr::Expr;
use crate::uid::{Identity, Uid};

// ------------------------------------------------------------------ signals

/// The six edge types of section 4.2, statically checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SignalKind {
    /// Candidate set: `(token_id, logit, p)[]` plus `sorted`/`normalized` flags.
    Dist,
    /// Dense vector over vocabulary, `float[n_vocab]`.
    Field,
    /// Bitset over vocabulary. Distinct from `field` on representation grounds:
    /// 16KB and one instruction per 64 tokens, against 512KB dense.
    Mask,
    /// Ordered token ids, length >= 0. Subsumes the single-token case.
    TokenSeq,
    /// One float per evaluation.
    Scalar,
    /// One boolean per evaluation.
    Bool,
}

impl SignalKind {
    /// Whether a vocabulary fingerprint is meaningful for this type. Reserved
    /// for v2 multi-model work and unenforced in v1, where a single model makes
    /// it trivially uniform.
    pub fn is_vocab_scoped(self) -> bool {
        matches!(
            self,
            SignalKind::Dist | SignalKind::Field | SignalKind::Mask
        )
    }

    /// Whether ports of this type declare an arity expectation.
    pub fn has_arity(self) -> bool {
        matches!(self, SignalKind::TokenSeq)
    }
}

/// Arity expectation on a `token_seq` port, checked at load so the Canvas can
/// reject wiring a multi-token proposal into a node that means "the token".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Arity {
    ExactlyOne,
    #[default]
    Any,
}

/// A signal type with its reserved type parameter.
///
/// The `vocab` slot is written into the schema now and left unenforced in v1
/// (section 4.2). Reserving it means multi-model mixing turns a fingerprint
/// mismatch into a load-time type error in v2 rather than a format break.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SignalSpec {
    #[serde(rename = "type")]
    pub kind: SignalKind,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab: Option<String>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arity: Option<Arity>,
}

impl SignalSpec {
    pub fn new(kind: SignalKind) -> Self {
        Self {
            kind,
            vocab: None,
            arity: None,
        }
    }
}

// -------------------------------------------------------------------- ports

/// A signal port on the workflow's own interface. Subgraph `inputs` become
/// ports on the collapsed node; root workflows declare none.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PortDecl {
    pub name: String,

    #[serde(flatten)]
    pub signal: SignalSpec,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

// ---------------------------------------------------------------- arguments

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ArgType {
    Float,
    Int,
    Bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ArgValue {
    Bool(bool),
    Int(i64),
    Float(f64),
}

impl ArgValue {
    /// Every argument value is representable as an f64 for expression
    /// evaluation; the declared `ArgType` governs validation, not storage.
    pub fn as_f64(self) -> f64 {
        match self {
            ArgValue::Bool(b) => {
                if b {
                    1.0
                } else {
                    0.0
                }
            }
            ArgValue::Int(i) => i as f64,
            ArgValue::Float(f) => f,
        }
    }
}

/// A derived argument's expression, kept alongside its source text.
///
/// The source is what round-trips through serialization and therefore what the
/// content hash covers; the AST is parsed once at deserialization so a
/// malformed expression is a load error rather than a request-time surprise.
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(with = "String")]
pub struct DerivedExpr {
    source: String,
    ast: Expr,
}

impl DerivedExpr {
    pub fn parse(source: impl Into<String>) -> crate::ExprResult<Self> {
        let source = source.into();
        let ast = Expr::parse(&source)?;
        Ok(Self { source, ast })
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn ast(&self) -> &Expr {
        &self.ast
    }
}

impl Serialize for DerivedExpr {
    fn serialize<S: Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_str(&self.source)
    }
}

impl<'de> Deserialize<'de> for DerivedExpr {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        let source = String::deserialize(de)?;
        DerivedExpr::parse(source).map_err(serde::de::Error::custom)
    }
}

/// An inclusive validation range. Participates in the static containment check
/// across subgraph boundaries (section 4.6): binding a 0-4 argument into a
/// child declaring 0-2 fails at load, not at the request that exceeds it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Range {
    pub min: f64,
    pub max: f64,
}

impl Range {
    pub fn contains(&self, value: f64) -> bool {
        value >= self.min && value <= self.max
    }

    /// Whether `self` fits entirely inside `outer`.
    pub fn is_contained_by(&self, outer: &Range) -> bool {
        self.min >= outer.min && self.max <= outer.max
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArgumentDecl {
    pub name: String,

    #[serde(rename = "type")]
    pub ty: ArgType,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<ArgValue>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<Range>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,

    /// An expression over other arguments, evaluated once at request time.
    /// Mutually exclusive with `default` in practice; validation enforces it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derived: Option<DerivedExpr>,
}

/// A token-keyed map, as JSON writes it: `{"1234": -0.5, "99": 2.0}`.
///
/// JSON object keys are strings, so the integer keys are parsed and validated
/// here rather than carried as text and reinterpreted later. A key that is not
/// an integer is a parse error naming the key, which is the whole reason this
/// is not a `BTreeMap<String, f64>`.
pub type TokenMap = BTreeMap<i64, f64>;

/// A literal written directly into a node parameter binding.
///
/// Distinct from [`ArgValue`], which stays numeric because [`ArgType`] is: a
/// workflow *argument* is a knob with a range, and there is no string-typed or
/// map-typed knob. A node *parameter* is a wider thing -- section 4.3's
/// `on_empty: {error | ignore | keep_top_1}` is a closed set of names, and its
/// `BiasField` is a token-to-float map -- so a binding admits shapes an
/// argument never could.
///
/// Which of those a given parameter accepts is not a question this layer can
/// answer. The node's declared parameter narrows the value at load, and one of
/// the wrong shape is a load error.
///
/// Deserialized by hand rather than as an untagged enum. Untagged reports
/// nothing better than "did not match any variant", which for a map with one
/// bad key is a uselessly vague message.
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(untagged)]
pub enum LiteralValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
    Map(TokenMap),
}

impl LiteralValue {
    /// The numeric reading, for a parameter declared float, int, or bool.
    /// `None` for anything that is not a single number.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            LiteralValue::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            LiteralValue::Int(i) => Some(*i as f64),
            LiteralValue::Float(f) => Some(*f),
            LiteralValue::Text(_) | LiteralValue::Map(_) => None,
        }
    }

    pub fn as_text(&self) -> Option<&str> {
        match self {
            LiteralValue::Text(text) => Some(text),
            _ => None,
        }
    }

    pub fn as_map(&self) -> Option<&TokenMap> {
        match self {
            LiteralValue::Map(map) => Some(map),
            _ => None,
        }
    }

    /// How this value reads in a diagnostic.
    pub fn describe(&self) -> String {
        match self {
            LiteralValue::Bool(b) => b.to_string(),
            LiteralValue::Int(i) => i.to_string(),
            LiteralValue::Float(f) => f.to_string(),
            LiteralValue::Text(text) => format!("{text:?}"),
            LiteralValue::Map(map) => format!("a map of {} entries", map.len()),
        }
    }
}

impl Serialize for LiteralValue {
    fn serialize<S: Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        match self {
            LiteralValue::Bool(b) => ser.serialize_bool(*b),
            LiteralValue::Int(i) => ser.serialize_i64(*i),
            LiteralValue::Float(f) => ser.serialize_f64(*f),
            LiteralValue::Text(text) => ser.serialize_str(text),
            LiteralValue::Map(map) => {
                // Back out as string keys, which is the only thing JSON has.
                // Canonicalization then orders them as strings, so the content
                // hash does not depend on how a writer sorted its integers.
                let mut entries = ser.serialize_map(Some(map.len()))?;
                for (key, value) in map {
                    entries.serialize_entry(&key.to_string(), value)?;
                }
                entries.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for LiteralValue {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        de.deserialize_any(LiteralValueVisitor)
    }
}

struct LiteralValueVisitor;

impl<'de> de::Visitor<'de> for LiteralValueVisitor {
    type Value = LiteralValue;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a number, a boolean, a variant name, or a map keyed by token id")
    }

    fn visit_bool<E: de::Error>(self, value: bool) -> Result<Self::Value, E> {
        Ok(LiteralValue::Bool(value))
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Self::Value, E> {
        Ok(LiteralValue::Int(value))
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Self::Value, E> {
        i64::try_from(value).map(LiteralValue::Int).map_err(|_| {
            de::Error::custom(format!("{value} does not fit in a signed 64-bit integer"))
        })
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Self::Value, E> {
        Ok(LiteralValue::Float(value))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(LiteralValue::Text(value.to_string()))
    }

    fn visit_map<M: de::MapAccess<'de>>(self, mut access: M) -> Result<Self::Value, M::Error> {
        let mut map = TokenMap::new();
        while let Some((key, value)) = access.next_entry::<String, f64>()? {
            // The validation this shape exists for: a key that is not an
            // integer names itself in the error rather than collapsing into
            // "did not match any variant".
            let token = key.parse::<i64>().map_err(|_| {
                de::Error::custom(format!(
                    "map keys are token ids, and {key:?} is not an integer"
                ))
            })?;
            if map.insert(token, value).is_some() {
                return Err(de::Error::custom(format!(
                    "token {token} appears twice, and JSON gives no way to say which was meant"
                )));
            }
        }
        Ok(LiteralValue::Map(map))
    }
}

// ----------------------------------------------------------------- bindings

/// How a node parameter gets its value (section 4.5).
///
/// A third resolution mode exists but is not representable here: a connected
/// `scalar`/`bool` edge drives the parameter per evaluation. That is expressed
/// as an edge rather than a binding, and it *overrides* whatever appears here.
/// Precedence is signal > argument > literal, which is why the Canvas shows the
/// resolution mode on the node face.
#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
#[serde(untagged)]
pub enum Binding {
    /// `{ "$arg": "temperature" }`
    Argument {
        #[serde(rename = "$arg")]
        arg: String,
    },
    /// `{ "value": 0.8 }`, or a variant name, or a token-keyed map, depending
    /// on what the parameter declares.
    Literal { value: LiteralValue },
}

/// Deserialized by hand for the same reason [`LiteralValue`] is: untagged
/// reports "did not match any variant", which would swallow the precise message
/// a malformed map produces one level down.
impl<'de> Deserialize<'de> for Binding {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        de.deserialize_map(BindingVisitor)
    }
}

struct BindingVisitor;

impl<'de> de::Visitor<'de> for BindingVisitor {
    type Value = Binding;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(r#"{"value": ...} or {"$arg": "name"}"#)
    }

    fn visit_map<M: de::MapAccess<'de>>(self, mut access: M) -> Result<Self::Value, M::Error> {
        let Some(key) = access.next_key::<String>()? else {
            return Err(de::Error::custom(
                r#"a binding needs one of "value" or "$arg", and this one is empty"#,
            ));
        };

        let binding = match key.as_str() {
            "$arg" => Binding::Argument {
                arg: access.next_value()?,
            },
            "value" => Binding::Literal {
                value: access.next_value()?,
            },
            other => {
                return Err(de::Error::custom(format!(
                    r#"a binding is written as "value" or "$arg", not {other:?}"#
                )));
            }
        };

        if let Some(extra) = access.next_key::<String>()? {
            return Err(de::Error::custom(format!(
                "a binding carries one of \"value\" or \"$arg\", and this one also has                  {extra:?}; a parameter takes its value from exactly one place (section 4.5)"
            )));
        }
        Ok(binding)
    }
}

// -------------------------------------------------------------------- nodes

pub type NodeId = String;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum NodeBody {
    /// A node from the runtime's registry, e.g. `Temperature`.
    Type {
        #[serde(rename = "type")]
        node_type: String,
    },
    /// An embedded child workflow. The reference pins the child's content hash
    /// (section 4.6); a mismatch at load is an error, which is what stops
    /// nested hashes drifting silently.
    Subgraph {
        subgraph: ContentHash,

        /// Disambiguates this instance's enclosed RNG streams from another
        /// instance of the same child.
        ///
        /// Absent is the identity element: an unsalted reference is
        /// *transparent* to stream derivation, so extracting a region into a
        /// subgraph leaves the enclosed streams exactly where they were, which
        /// is what section 8's refactor-safety criterion needs. A second
        /// instance mints one, because the child is content-addressed and its
        /// nodes' uids are therefore shared. Two references to one child that
        /// both omit a salt are a load error, not a silent correlation.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stream_salt: Option<Uid>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NodeInstance {
    pub id: NodeId,

    /// Stable identity, minted once when the node is created and preserved
    /// through every later edit (section 4.6). Optional: when absent the node's
    /// `id` stands in, which keeps a hand-written workflow free of ceremony.
    /// The Canvas always writes one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uid: Option<Uid>,

    #[serde(flatten)]
    pub body: NodeBody,

    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, Binding>,
}

impl NodeInstance {
    /// What this node's RNG stream keys on. See [`Identity`].
    pub fn identity(&self) -> Identity<'_> {
        match &self.uid {
            Some(uid) => Identity::Minted(uid),
            None => Identity::Named(&self.id),
        }
    }

    /// This node's stream salt, if it is a subgraph reference that declares one.
    pub fn stream_salt(&self) -> Option<&Uid> {
        match &self.body {
            NodeBody::Subgraph { stream_salt, .. } => stream_salt.as_ref(),
            NodeBody::Type { .. } => None,
        }
    }
}

// -------------------------------------------------------------------- edges

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
pub struct PortRef {
    pub node: NodeId,
    pub port: String,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
pub struct Edge {
    pub from: PortRef,
    pub to: PortRef,
}

// ------------------------------------------------- constraints and limits

/// Model requirements. Participate in load-time validation and are **not**
/// runtime-overridable (D12), since the executor sizes the scratch pool and
/// rejects incompatible models against them.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct Constraints {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab_fingerprint: Option<String>,

    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<String>,

    /// Statically declared lookahead depth. Scratch sequences preallocate to
    /// this, which is what makes cost knowable before the first forward pass.
    #[serde(default)]
    pub max_lookahead: u32,
}

/// Execution policy. Declared by the workflow so the artifact is
/// self-describing, and overridable per-request at the API (D12). Included in
/// the content hash (D15), so two workflows differing only in stall tolerance
/// are distinct artifacts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Limits {
    /// A zero-length commit is legal (D11) but does not advance the sequence.
    /// This bounds how many may occur consecutively before the request fails
    /// with a stall error.
    ///
    /// PROVISIONAL. Section 12 item 1 requires this default be calibrated
    /// against a real stalling graph from the M0 corpus and the basis
    /// documented. Step 10.3's stall test is where that number comes from; this
    /// value is a placeholder chosen to be obviously finite, not a result.
    pub max_consecutive_empty_commits: u32,

    /// Ring-buffer depth for probe recording, bounding the scrubbing memory
    /// risk on long generations.
    pub probe_recording_depth: u32,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cost_per_request: Option<f64>,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_consecutive_empty_commits: 8,
            probe_recording_depth: 1024,
            max_cost_per_request: None,
        }
    }
}

// ----------------------------------------------------------------- metadata

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct Metadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,

    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}

// ----------------------------------------------------------------- workflow

pub const CURRENT_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Workflow {
    pub schema_version: u32,

    #[serde(default)]
    pub metadata: Metadata,

    /// Empty for root workflows, which obtain distributions from `Logits`
    /// sources bound to contexts rather than from a caller.
    #[serde(default)]
    pub inputs: Vec<PortDecl>,

    #[serde(default)]
    pub arguments: Vec<ArgumentDecl>,

    #[serde(default)]
    pub outputs: Vec<PortDecl>,

    #[serde(default)]
    pub nodes: Vec<NodeInstance>,

    #[serde(default)]
    pub edges: Vec<Edge>,

    #[serde(default)]
    pub constraints: Constraints,

    #[serde(default)]
    pub limits: Limits,
}

impl Workflow {
    pub fn find_node(&self, id: &str) -> Option<&NodeInstance> {
        self.nodes.iter().find(|n| n.id == id)
    }

    pub fn find_argument(&self, name: &str) -> Option<&ArgumentDecl> {
        self.arguments.iter().find(|a| a.name == name)
    }

    /// Content hashes of every subgraph this workflow embeds directly.
    pub fn subgraph_refs(&self) -> Vec<&ContentHash> {
        self.nodes
            .iter()
            .filter_map(|n| match &n.body {
                NodeBody::Subgraph { subgraph, .. } => Some(subgraph),
                NodeBody::Type { .. } => None,
            })
            .collect()
    }
}

// ------------------------------------------------------------ content hash

pub use crate::hash::ContentHash;
