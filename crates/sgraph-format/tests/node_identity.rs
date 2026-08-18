//! Stable node identity and subgraph stream salts (sections 4.6, 8).
//!
//! Two things are under test. That a `uid` is a canonical value, so one
//! identity cannot be spelled two ways and produce two content hashes. And that
//! both `uid` and `stream_salt` are *covered* by the hash -- they change which
//! tokens a workflow generates, so a workflow that differs only in them is a
//! different artifact, by the same argument D15 makes for `limits`.

use sgraph_format::{ContentHash, Identity, NodeBody, Uid, UidError, Workflow};

const SAMPLE_UID: &str = "9f1c4d2e-0000-4000-8000-000000000001";
const CHILD_HASH: &str = "sha256:0000000000000000000000000000000000000000000000000000000000000000";

fn parse(source: &str) -> Workflow {
    serde_json::from_str(source).expect("workflow should parse")
}

fn hash(source: &str) -> ContentHash {
    ContentHash::of(&parse(source)).expect("workflow should hash")
}

fn workflow_with(node: &str) -> String {
    format!(
        r#"{{
  "schema_version": 1,
  "outputs": [ {{ "name": "out", "type": "token_seq" }} ],
  "nodes": [ {node} ]
}}"#
    )
}

// ------------------------------------------------------------ the uid value

#[test]
fn a_uid_is_stored_canonically_lowercase() {
    // Equality is byte equality, and the uid is hashed. An uppercase spelling
    // that survived would give one workflow two content hashes.
    let upper: Uid = SAMPLE_UID.to_ascii_uppercase().parse().expect("valid");
    let lower: Uid = SAMPLE_UID.parse().expect("valid");
    assert_eq!(upper, lower);
    assert_eq!(upper.as_str(), SAMPLE_UID);
}

#[test]
fn a_malformed_uid_is_rejected_with_what_was_wrong() {
    assert!(matches!(
        "too-short".parse::<Uid>(),
        Err(UidError::BadLength { .. })
    ));
    assert!(matches!(
        "9f1c4d2e00000-4000-8000-000000000001".parse::<Uid>(),
        Err(UidError::MisplacedHyphen { .. })
    ));
    assert!(matches!(
        "9f1c4d2e-0000-4000-8000-00000000000z".parse::<Uid>(),
        Err(UidError::NotHex { ch: 'z', .. })
    ));
}

// -------------------------------------------------------------- in a node

#[test]
fn a_node_without_a_uid_identifies_by_its_id() {
    // Keeps a hand-written workflow free of ceremony. The Canvas always writes
    // a uid, so the fallback only ever applies to files nobody extracted from.
    let workflow = parse(&workflow_with(r#"{ "id": "temp", "type": "Temperature" }"#));
    let node = workflow.find_node("temp").expect("declared");
    assert_eq!(node.uid, None);
    assert_eq!(node.identity(), Identity::Named("temp"));
}

#[test]
fn a_node_with_a_uid_identifies_by_it_regardless_of_its_id() {
    let source = workflow_with(&format!(
        r#"{{ "id": "temp", "uid": "{SAMPLE_UID}", "type": "Temperature" }}"#
    ));
    let workflow = parse(&source);
    let node = workflow.find_node("temp").expect("declared");
    let uid: Uid = SAMPLE_UID.parse().expect("valid");
    assert_eq!(node.identity(), Identity::Minted(&uid));
}

#[test]
fn a_uid_and_an_id_encode_into_different_identity_spaces() {
    // A node id is arbitrary text and can be written to look exactly like a
    // uid; the encoding tag is what stops the two colliding.
    let uid: Uid = SAMPLE_UID.parse().expect("valid");
    assert_ne!(
        Identity::Minted(&uid).encode(),
        Identity::Named(SAMPLE_UID).encode()
    );
}

#[test]
fn only_a_subgraph_reference_can_carry_a_stream_salt() {
    let source = workflow_with(&format!(
        r#"{{ "id": "loop_b", "subgraph": "{CHILD_HASH}", "stream_salt": "{SAMPLE_UID}" }}"#
    ));
    let workflow = parse(&source);
    let node = workflow.find_node("loop_b").expect("declared");
    assert!(matches!(node.body, NodeBody::Subgraph { .. }));
    assert_eq!(node.stream_salt().map(Uid::as_str), Some(SAMPLE_UID));

    // A plain node has no place to put one, which is the point of keeping the
    // field inside the Subgraph variant.
    let plain = parse(&workflow_with(r#"{ "id": "temp", "type": "Temperature" }"#));
    assert_eq!(
        plain.find_node("temp").expect("declared").stream_salt(),
        None
    );
}

#[test]
fn an_unsalted_subgraph_reference_is_the_common_case_and_round_trips_clean() {
    // Absent is the identity element for stream derivation, so it must survive
    // a serialize/parse cycle as absent rather than as an explicit null.
    let source = workflow_with(&format!(
        r#"{{ "id": "loop_a", "subgraph": "{CHILD_HASH}" }}"#
    ));
    let workflow = parse(&source);
    assert_eq!(
        workflow
            .find_node("loop_a")
            .expect("declared")
            .stream_salt(),
        None
    );

    let written = serde_json::to_string(&workflow).expect("serializes");
    assert!(
        !written.contains("stream_salt"),
        "an absent salt should not be written: {written}"
    );
    assert_eq!(
        ContentHash::of(&parse(&written)).unwrap(),
        ContentHash::of(&workflow).unwrap()
    );
}

// ------------------------------------------------------------ hash coverage

#[test]
fn adding_a_uid_changes_the_content_hash() {
    // The uid decides which stream a stochastic node draws from, so it decides
    // the output. Two workflows differing only in it are different artifacts,
    // for exactly D15's reason.
    let without = hash(&workflow_with(r#"{ "id": "temp", "type": "Temperature" }"#));
    let with = hash(&workflow_with(&format!(
        r#"{{ "id": "temp", "uid": "{SAMPLE_UID}", "type": "Temperature" }}"#
    )));
    assert_ne!(without, with);
}

#[test]
fn changing_a_uid_changes_the_content_hash() {
    let one = hash(&workflow_with(&format!(
        r#"{{ "id": "temp", "uid": "{SAMPLE_UID}", "type": "Temperature" }}"#
    )));
    let other = hash(&workflow_with(
        r#"{ "id": "temp", "uid": "9f1c4d2e-0000-4000-8000-000000000002", "type": "Temperature" }"#,
    ));
    assert_ne!(one, other);
}

#[test]
fn salting_a_subgraph_instance_changes_the_content_hash() {
    // Duplicating an instance and salting the copy produces a genuinely
    // different generator, so it must not share the original's hash.
    let unsalted = hash(&workflow_with(&format!(
        r#"{{ "id": "loop_a", "subgraph": "{CHILD_HASH}" }}"#
    )));
    let salted = hash(&workflow_with(&format!(
        r#"{{ "id": "loop_a", "subgraph": "{CHILD_HASH}", "stream_salt": "{SAMPLE_UID}" }}"#
    )));
    assert_ne!(unsalted, salted);
}

#[test]
fn a_uids_spelling_does_not_change_the_content_hash() {
    // The counterpart to canonicalization: meaning decides the hash, spelling
    // does not.
    let lower = hash(&workflow_with(&format!(
        r#"{{ "id": "temp", "uid": "{SAMPLE_UID}", "type": "Temperature" }}"#
    )));
    let upper = hash(&workflow_with(&format!(
        r#"{{ "id": "temp", "uid": "{}", "type": "Temperature" }}"#,
        SAMPLE_UID.to_ascii_uppercase()
    )));
    assert_eq!(lower, upper);
}
