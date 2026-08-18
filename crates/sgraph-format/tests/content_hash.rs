//! Content hash tests (section 4.1, D15). Item 5 of the M0 suite.
//!
//! The hash is the workflow's identity for caching, telemetry, and
//! reproducibility, so the properties under test are: it depends on the
//! workflow's *meaning* and not on its serialized spelling, and it depends on
//! every block including `limits`.

use sgraph_format::{ContentHash, HashError, Limits, Workflow};

/// The flat-parameter case from section 9: "the flat parameter case must be a
/// three-node graph, not a ceremony". Used here as the baseline artifact.
const MIN_P_SOURCE: &str = r#"{
  "schema_version": 1,
  "metadata": { "name": "min-p" },
  "arguments": [
    { "name": "temperature", "type": "float", "default": 0.8, "range": { "min": 0.0, "max": 4.0 } }
  ],
  "outputs": [ { "name": "out", "type": "token_seq" } ],
  "nodes": [
    { "id": "src",  "type": "Logits" },
    { "id": "temp", "type": "Temperature", "params": { "value": { "$arg": "temperature" } } },
    { "id": "out",  "type": "Output" }
  ],
  "edges": [
    { "from": { "node": "src",  "port": "out" }, "to": { "node": "temp", "port": "in" } },
    { "from": { "node": "temp", "port": "out" }, "to": { "node": "out",  "port": "in" } }
  ]
}"#;

fn parse(source: &str) -> Workflow {
    serde_json::from_str(source).expect("workflow should parse")
}

fn hash(source: &str) -> ContentHash {
    ContentHash::of(&parse(source)).expect("workflow should hash")
}

// -------------------------------------------------- independence of spelling

#[test]
fn hash_is_independent_of_key_order() {
    let reordered = r#"{
      "edges": [
        { "to": { "port": "in", "node": "temp" }, "from": { "port": "out", "node": "src" } },
        { "to": { "port": "in", "node": "out" },  "from": { "port": "out", "node": "temp" } }
      ],
      "nodes": [
        { "type": "Logits", "id": "src" },
        { "params": { "value": { "$arg": "temperature" } }, "type": "Temperature", "id": "temp" },
        { "type": "Output", "id": "out" }
      ],
      "outputs": [ { "type": "token_seq", "name": "out" } ],
      "arguments": [
        { "range": { "max": 4.0, "min": 0.0 }, "default": 0.8, "type": "float", "name": "temperature" }
      ],
      "metadata": { "name": "min-p" },
      "schema_version": 1
    }"#;

    assert_eq!(hash(MIN_P_SOURCE), hash(reordered));
}

#[test]
fn hash_is_independent_of_whitespace_and_float_spelling() {
    // 0.8, 0.80 and 8e-1 are the same number; JCS normalizes the spelling.
    let respelled = MIN_P_SOURCE
        .replace("0.8", "8e-1")
        .replace("4.0", "4")
        .replace("0.0", "0");
    assert_eq!(hash(MIN_P_SOURCE), hash(&respelled));

    let compact = serde_json::to_string(&parse(MIN_P_SOURCE)).unwrap();
    assert_eq!(hash(MIN_P_SOURCE), hash(&compact));
}

#[test]
fn hash_survives_a_serialize_parse_round_trip() {
    let original = parse(MIN_P_SOURCE);
    let round_tripped: Workflow =
        serde_json::from_str(&serde_json::to_string(&original).unwrap()).unwrap();

    assert_eq!(original, round_tripped);
    assert_eq!(
        ContentHash::of(&original).unwrap(),
        ContentHash::of(&round_tripped).unwrap()
    );
}

// ------------------------------------------------------ dependence on meaning

/// D15: two workflows differing only in stall tolerance are distinct artifacts.
/// This is the whole reason `limits` sits inside the hash rather than beside it.
#[test]
fn editing_limits_changes_the_hash() {
    let mut workflow = parse(MIN_P_SOURCE);
    let before = ContentHash::of(&workflow).unwrap();

    workflow.limits.max_consecutive_empty_commits += 1;
    let after = ContentHash::of(&workflow).unwrap();

    assert_ne!(
        before, after,
        "a limit edit must dirty the hash; otherwise the reproducibility tuple is incomplete"
    );
}

#[test]
fn every_limit_field_participates() {
    let base = parse(MIN_P_SOURCE);
    let baseline = ContentHash::of(&base).unwrap();

    let variants = [
        Limits {
            max_consecutive_empty_commits: 99,
            ..Default::default()
        },
        Limits {
            probe_recording_depth: 99,
            ..Default::default()
        },
        Limits {
            max_cost_per_request: Some(1.5),
            ..Default::default()
        },
    ];

    for limits in variants {
        let mut workflow = base.clone();
        workflow.limits = limits.clone();
        assert_ne!(
            baseline,
            ContentHash::of(&workflow).unwrap(),
            "limits {limits:?} not hashed"
        );
    }
}

#[test]
fn editing_constraints_changes_the_hash() {
    let mut workflow = parse(MIN_P_SOURCE);
    let before = ContentHash::of(&workflow).unwrap();
    workflow.constraints.max_lookahead = 2;
    assert_ne!(before, ContentHash::of(&workflow).unwrap());
}

#[test]
fn editing_a_parameter_binding_changes_the_hash() {
    let rebound = MIN_P_SOURCE.replace(r#"{ "$arg": "temperature" }"#, r#"{ "value": 0.7 }"#);
    assert_ne!(hash(MIN_P_SOURCE), hash(&rebound));
}

/// Section 9's nested-hash-drift mitigation: the parent hash includes child
/// hashes. No special handling is needed -- a subgraph reference stores the
/// child hash inline, so canonicalizing the parent covers it.
#[test]
fn a_subgraph_reference_participates_in_the_parent_hash() {
    let zero = format!("sha256:{}", "0".repeat(64));
    let one = format!("sha256:{}", "1".repeat(64));

    let with = |child: &str| {
        format!(
            r#"{{ "schema_version": 1,
                  "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
                  "nodes": [ {{ "id": "child", "subgraph": "{child}" }} ] }}"#
        )
    };

    let a = parse(&with(&zero));
    let b = parse(&with(&one));

    assert_eq!(a.subgraph_refs().len(), 1);
    assert_ne!(
        ContentHash::of(&a).unwrap(),
        ContentHash::of(&b).unwrap(),
        "a changed child hash must change the parent hash, or pinning is worthless"
    );
}

// --------------------------------------------------------- hash type itself

#[test]
fn parses_and_normalizes_case() {
    let upper = format!("sha256:{}", "AB".repeat(32));
    let parsed: ContentHash = upper.parse().unwrap();
    assert_eq!(
        parsed.hex(),
        "ab".repeat(32),
        "hex should normalize to lowercase"
    );
    // Equality is byte equality, so the type must not represent one hash two ways.
    assert_eq!(
        parsed,
        upper.to_ascii_lowercase().parse::<ContentHash>().unwrap()
    );
}

#[test]
fn rejects_malformed_hashes() {
    let hex = "a".repeat(64);

    assert!(matches!(
        hex.parse::<ContentHash>(),
        Err(HashError::MissingPrefix { .. })
    ));
    assert!(matches!(
        format!("md5:{hex}").parse::<ContentHash>(),
        Err(HashError::MissingPrefix { .. })
    ));
    assert!(matches!(
        "sha256:abc".parse::<ContentHash>(),
        Err(HashError::BadLength { got: 3, .. })
    ));
    assert!(matches!(
        format!("sha256:{}z", "a".repeat(63)).parse::<ContentHash>(),
        Err(HashError::NotHex { ch: 'z' })
    ));
}

#[test]
fn hash_round_trips_through_serialization() {
    let workflow = parse(MIN_P_SOURCE);
    let original = ContentHash::of(&workflow).unwrap();

    let json = serde_json::to_string(&original).unwrap();
    assert_eq!(
        json,
        format!("\"{original}\""),
        "should serialize as a bare string"
    );

    let parsed: ContentHash = serde_json::from_str(&json).unwrap();
    assert_eq!(original, parsed);
    assert_eq!(parsed.short().len(), 12);
}

#[test]
fn digest_matches_an_independently_computed_sha256() {
    // Pins the digest itself, not just its stability: if the canonicalization
    // or the hash function is swapped, this fails loudly rather than silently
    // reissuing every artifact under new identities.
    let bytes = b"{}";
    let expected = "sha256:44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a";
    assert_eq!(ContentHash::of_canonical_bytes(bytes).as_str(), expected);
}
