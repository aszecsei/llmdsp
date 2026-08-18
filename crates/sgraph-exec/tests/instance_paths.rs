//! Instance path tests (section 4.6, "Namespacing").
//!
//! A path addresses a node's *state slot*. That is a different job from
//! [`StreamKey`](sgraph_exec::StreamKey), which addresses its randomness, and
//! the two want opposite things: state is rebuilt every request and never
//! crosses an edit, so structural position is exactly the right key for it;
//! a stream has to survive edits, so it is keyed on minted identity instead.
//!
//! What a path still owes is that two distinct nodes never produce the same
//! one, since a collision would silently merge their state.

use sgraph_exec::{InstancePath, PathError};

fn path(id: &str) -> InstancePath {
    InstancePath::root(id).expect("a plain id is a valid path")
}

#[test]
fn a_path_decomposes_into_the_subgraph_instances_that_contain_it() {
    // Probe addressing and diagnostics both read a path back apart, so the
    // encoding has to be reversible, not merely injective.
    let nested = InstancePath::root("loop_a").unwrap().child("ctrl").unwrap();
    assert_eq!(nested.as_str(), "loop_a/ctrl");
    assert_eq!(
        nested.segments().collect::<Vec<_>>(),
        vec!["loop_a", "ctrl"]
    );
    assert_eq!(nested.leaf(), "ctrl");
    assert_eq!(nested.parent(), Some(path("loop_a")));
    assert_eq!(nested.depth(), 2);

    let root = path("ctrl");
    assert_eq!(root.leaf(), "ctrl");
    assert_eq!(root.parent(), None);
    assert_eq!(root.depth(), 1);
}

#[test]
fn a_node_id_may_not_contain_the_path_separator() {
    // Otherwise "a/b" as a root id and "b" inside "a" would produce the same
    // path, and two unrelated nodes would share a state slot.
    assert_eq!(
        InstancePath::root("loop/sample"),
        Err(PathError::SeparatorInSegment {
            id: "loop/sample".to_string()
        })
    );
    assert!(path("loop").child("a/b").is_err());
    assert_eq!(InstancePath::root(""), Err(PathError::EmptySegment));
}

#[test]
fn paths_that_flatten_alike_are_still_distinct() {
    // "a/bc" and "ab/c" differ only in where the separator falls. They must not
    // compare equal, and since the separator is reserved they cannot.
    let left = InstancePath::root("a").unwrap().child("bc").unwrap();
    let right = InstancePath::root("ab").unwrap().child("c").unwrap();
    assert_ne!(left, right);
}
