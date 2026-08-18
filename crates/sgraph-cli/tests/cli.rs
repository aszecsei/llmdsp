//! The runner, exercised as a program rather than as a library (step 9).
//!
//! Two groups. Everything about *reading* a workflow -- hashing it, reporting
//! its faults, resolving its subgraphs -- needs no model and runs on every
//! commit. Everything about generating from one is `#[ignore]`d, for the same
//! reason `sgraph-llama`'s tests are.
//!
//! ```text
//! cargo test -p sgraph-cli                  # no model
//! cargo test -p sgraph-cli -- --ignored     # needs a GGUF
//! ```

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

/// Fixtures live beside these tests; the corpus lives at the repository root
/// and is checked here because a corpus nothing validates is a corpus that
/// quietly rots.
const CHILD: &str = "tests/workflows/child.json";
const PARENT: &str = "tests/workflows/parent.json";
const UNCONNECTED: &str = "tests/workflows/unconnected.json";
const FUTURE: &str = "tests/workflows/future.json";
const FLAT: &str = "../../workflows/flat.sgraph.json";
const MIROSTAT: &str = "../../workflows/mirostat.sgraph.json";

struct Run {
    ok: bool,
    stdout: String,
    stderr: String,
}

fn sgraph(args: &[&str]) -> Run {
    let output = Command::new(env!("CARGO_BIN_EXE_sgraph"))
        .args(args)
        .output()
        .expect("the binary was built by the test harness");
    Run {
        ok: output.status.success(),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

// -------------------------------------------------------------------- hash

#[test]
fn the_hash_is_over_the_parsed_workflow_not_the_file_bytes() {
    // D15's whole point: reformatting a workflow, or writing its keys in
    // another order, is not a different artifact. A hash over the file would
    // say otherwise and every golden would break on a trip through a formatter.
    let original = std::fs::read_to_string(CHILD).expect("fixture exists");
    let parsed: serde_json::Value = serde_json::from_str(&original).expect("parses");

    let reformatted = std::env::temp_dir().join("sgraph-cli-reformatted.json");
    std::fs::write(
        &reformatted,
        serde_json::to_string(&parsed).expect("re-serializes"),
    )
    .expect("writes");

    let before = sgraph(&["hash", CHILD]);
    let after = sgraph(&["hash", reformatted.to_str().expect("utf-8 path")]);

    assert!(before.ok && after.ok);
    assert_eq!(before.stdout, after.stdout);
    assert!(before.stdout.starts_with("sha256:"), "{}", before.stdout);
}

#[test]
fn the_short_hash_is_the_leading_digits_of_the_full_one() {
    let full = sgraph(&["hash", FLAT]).stdout.trim().to_string();
    let short = sgraph(&["hash", "--short", FLAT]).stdout.trim().to_string();

    assert_eq!(short.len(), 12);
    assert!(
        full.strip_prefix("sha256:")
            .expect("prefixed")
            .starts_with(&short),
        "{full} does not begin with {short}"
    );
}

#[test]
fn hashing_a_workflow_that_embeds_one_says_the_files_were_not_checked() {
    // The hash covers the child, because the reference stores its hash inline.
    // It does not check that the child *on disk* is still that one, and saying
    // so is cheaper than someone finding out later.
    let run = sgraph(&["hash", PARENT]);

    assert!(run.ok);
    assert!(run.stderr.contains("validate --subgraph"), "{}", run.stderr);
}

// ---------------------------------------------------------------- validate

#[test]
fn a_sound_workflow_validates_and_reports_what_it_will_cost() {
    // Section 4.4 wants forward passes per token legible before anything runs;
    // section 5.1 wants sorts and copies alongside.
    let run = sgraph(&["validate", FLAT]);

    assert!(run.ok, "{}", run.stderr);
    assert!(
        run.stdout.contains("forward passes    1 per token"),
        "{}",
        run.stdout
    );
    assert!(run.stdout.contains("candidate copies  0"), "{}", run.stdout);
    assert!(
        run.stdout.contains("sort Full before gate (Top-P)"),
        "where the sort lands is the actionable half: {}",
        run.stdout
    );
}

#[test]
fn the_shipped_corpus_validates() {
    for workflow in [FLAT, MIROSTAT] {
        let run = sgraph(&["validate", workflow]);
        assert!(run.ok, "{workflow}: {}{}", run.stdout, run.stderr);
    }
}

#[test]
fn every_root_conformance_fault_is_reported_at_once() {
    // The fatal / non-fatal split exists so a graph mid-edit is told everything
    // wrong with it in one pass rather than one problem per run.
    let run = sgraph(&["validate", CHILD]);

    assert!(!run.ok, "a workflow declaring inputs is not a root");
    assert!(run.stderr.contains("2 problems"), "{}", run.stderr);
    assert!(run.stderr.contains("declares no inputs"), "{}", run.stderr);
    assert!(
        run.stderr.contains("at least one Logits source"),
        "{}",
        run.stderr
    );
}

#[test]
fn the_same_workflow_is_a_perfectly_good_subgraph() {
    // Section 4.6: root conformance is a property of the interface, not of the
    // file. One format, two profiles (D8).
    let run = sgraph(&["validate", "--embeddable", CHILD]);

    assert!(run.ok, "{}{}", run.stdout, run.stderr);
    assert!(
        run.stdout.contains("forward passes    0 per token"),
        "a subgraph with no source costs no pass of its own: {}",
        run.stdout
    );
}

#[test]
fn an_unconnected_input_is_a_fault_and_the_exit_code_says_so() {
    let run = sgraph(&["validate", UNCONNECTED]);

    assert!(!run.ok);
    assert!(
        run.stderr.contains("gate.in is not connected"),
        "{}",
        run.stderr
    );
}

#[test]
fn a_fatal_error_arrives_alone_and_says_there_may_be_more() {
    // Nothing after an unreadable schema version is trustworthy, so the load
    // stops there -- and a user told "1 problem" would otherwise reasonably
    // think fixing it is the end of the job.
    let run = sgraph(&["validate", FUTURE]);

    assert!(!run.ok);
    assert!(run.stderr.contains("schema_version 99"), "{}", run.stderr);
    assert!(run.stderr.contains("fatal"), "{}", run.stderr);
    assert!(run.stderr.contains("1 problem:"), "{}", run.stderr);
}

// --------------------------------------------------------------- subgraphs

#[test]
fn an_unresolved_subgraph_is_fatal_and_names_the_hash_it_wanted() {
    let run = sgraph(&["validate", PARENT]);

    assert!(!run.ok);
    assert!(
        run.stderr.contains("which nothing resolves"),
        "{}",
        run.stderr
    );
}

#[test]
fn a_resolved_subgraph_inlines_and_costs_what_the_flat_chain_costs() {
    // Extraction is a refactor, so it must not be a cost. Same node count, same
    // passes, same sorts, and no copy for crossing the boundary.
    let extracted = sgraph(&["validate", PARENT, "--subgraph", CHILD]);
    let flat = sgraph(&["validate", FLAT]);

    assert!(extracted.ok, "{}{}", extracted.stdout, extracted.stderr);

    let cost = |text: &str| {
        text.lines()
            .filter(|line| !line.starts_with("sha256:"))
            .map(|line| line.replace("tail/", ""))
            .collect::<Vec<_>>()
    };
    assert_eq!(cost(&extracted.stdout), cost(&flat.stdout));
}

#[test]
fn extraction_shows_up_in_the_instance_path() {
    // The one thing that *should* differ: an inlined node is addressed through
    // the instance that embedded it, which is what keeps two copies of one
    // child from sharing state.
    let run = sgraph(&["validate", PARENT, "--subgraph", CHILD]);

    assert!(run.stdout.contains("before tail/gate"), "{}", run.stdout);
}

// ------------------------------------------------------------------ errors

#[test]
fn a_missing_file_says_which_one() {
    let run = sgraph(&["hash", "tests/workflows/no-such-thing.json"]);

    assert!(!run.ok);
    assert!(run.stderr.contains("no-such-thing.json"), "{}", run.stderr);
}

#[test]
fn an_unparsable_workflow_names_the_file_and_the_problem() {
    let path = std::env::temp_dir().join("sgraph-cli-malformed.json");
    std::fs::write(&path, "{ \"schema_version\": ").expect("writes");

    let run = sgraph(&["hash", path.to_str().expect("utf-8 path")]);

    assert!(!run.ok);
    assert!(
        run.stderr.contains("sgraph-cli-malformed.json"),
        "{}",
        run.stderr
    );
}

// ---------------------------------------------------------------- generate

fn model() -> PathBuf {
    std::env::var("SGRAPH_TEST_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("../../models/MiniCPM5-1B-Q8_0.gguf"))
}

/// A completion, as `--json` records it. CPU and a small context, so this runs
/// on a machine with no CUDA.
fn generate_with(seed: &str, max_tokens: &str, extra: &[&str]) -> serde_json::Value {
    let model = model();
    let mut args = vec![
        "run",
        "--quiet",
        "--model",
        model.to_str().expect("utf-8 path"),
        "--prompt",
        "The capital of France is",
        "--seed",
        seed,
        "--max-tokens",
        max_tokens,
        "--gpu-layers",
        "0",
        "--ctx",
        "512",
        "--json",
    ];
    args.extend_from_slice(extra);

    let run = sgraph(&args);
    assert!(run.ok, "{}{}", run.stdout, run.stderr);
    serde_json::from_str(&run.stdout).expect("--json emits one record")
}

fn generate(extra: &[&str]) -> serde_json::Value {
    generate_with("42", "24", extra)
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn a_completion_records_everything_needed_to_reproduce_it() {
    // Section 6.2: a logged completion must be re-derivable from its own
    // metadata. That means the artifact, the seed, and the resolved arguments,
    // not just the text.
    let record = generate(&["--workflow", FLAT]);

    assert_eq!(
        record["workflow"],
        sgraph(&["hash", FLAT]).stdout.trim(),
        "the record names the artifact that produced it"
    );
    assert_eq!(record["seed"], 42);
    assert_eq!(record["arguments"]["temperature"], 0.8);
    assert_eq!(record["tokens"].as_array().expect("tokens").len(), 24);
    assert!(
        record["text"].as_str().expect("text").contains("Paris"),
        "{record:#}"
    );
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn extracting_a_region_into_a_subgraph_does_not_change_a_single_token() {
    // Section 8's headline criterion, end to end. The tail of the flat chain
    // moved into a child workflow; the seed is the same, so the tokens must be
    // too. That works only because streams key on minted identity rather than
    // on structural position, and because an unsalted reference is transparent
    // to stream derivation.
    let flat = generate(&["--workflow", FLAT]);
    let extracted = generate(&["--workflow", PARENT, "--subgraph", CHILD]);

    assert_eq!(flat["tokens"], extracted["tokens"]);
    assert_eq!(flat["text"], extracted["text"]);
    assert_ne!(
        flat["workflow"], extracted["workflow"],
        "two different artifacts, one trajectory"
    );
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn one_seed_and_one_prompt_reproduce_the_completion() {
    assert_eq!(
        generate(&["--workflow", MIROSTAT])["tokens"],
        generate(&["--workflow", MIROSTAT])["tokens"]
    );
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn a_different_seed_takes_a_different_path() {
    // The complement of reproducibility, and worth pinning: a fixed seed that
    // ignored the seed would pass every test above.
    let one = generate_with("42", "24", &["--workflow", FLAT]);
    let two = generate_with("43", "24", &["--workflow", FLAT]);

    assert_ne!(one["tokens"], two["tokens"]);
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn a_stop_token_ends_the_run_and_is_not_in_the_output() {
    let record = generate_with("42", "60", &["--workflow", FLAT, "--stop", "8181"]);

    let tokens: Vec<i64> = record["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|token| token.as_i64().expect("an id"))
        .collect();

    assert!(!tokens.contains(&8181), "{tokens:?}");
    assert_eq!(record["stop"], "stopped at token 8181");
}

// -------------------------------------------------------------------- chat

/// Drives a session by feeding it lines, the way a person would type them.
fn chat(turns: &[&str], extra: &[&str]) -> Run {
    let model = model();
    let mut args = vec![
        "chat",
        "--quiet",
        "--model",
        model.to_str().expect("utf-8 path"),
        "--workflow",
        FLAT,
        "--seed",
        "42",
        "--max-tokens",
        "24",
        "--gpu-layers",
        "0",
        "--ctx",
        "1024",
    ];
    args.extend_from_slice(extra);

    let mut child = Command::new(env!("CARGO_BIN_EXE_sgraph"))
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the binary was built by the test harness");
    {
        let stdin = child.stdin.as_mut().expect("piped");
        for turn in turns {
            writeln!(stdin, "{turn}").expect("writes");
        }
    }
    let output = child.wait_with_output().expect("finishes");
    Run {
        ok: output.status.success(),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

/// The `(N tokens, K reused)` note each turn ends with.
fn reused(stderr: &str) -> Vec<usize> {
    stderr
        .lines()
        .filter_map(|line| line.split_once(" tokens, "))
        .filter_map(|(_, tail)| tail.strip_suffix(" reused)"))
        .filter_map(|count| count.parse().ok())
        .collect()
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn a_conversation_reuses_the_cache_it_already_built() {
    // The reason a turn is cheap: everything before this turn is already in the
    // model's memory, so only the new part is prefilled. The first turn has
    // nothing to reuse and the second has most of what the first left.
    let run = chat(&["Name one color.", "And another."], &[]);

    assert!(run.ok, "{}", run.stderr);
    let reused = reused(&run.stderr);
    assert_eq!(reused.len(), 2, "two turns: {}", run.stderr);
    assert_eq!(reused[0], 0, "nothing was there to reuse");
    assert!(
        reused[1] > 0,
        "the second turn reuses the first: {reused:?}"
    );
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn reset_drops_the_conversation_and_the_cache_with_it() {
    let run = chat(&["Name one color.", "/reset", "And another."], &[]);

    assert!(run.ok, "{}", run.stderr);
    assert!(run.stderr.contains("(cleared)"), "{}", run.stderr);

    let reused = reused(&run.stderr);
    assert_eq!(reused.len(), 2);
    assert_eq!(
        reused[1], 0,
        "after a reset the next turn starts from nothing: {reused:?}"
    );
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn a_session_replies_on_stdout_and_says_everything_else_on_stderr() {
    // So a transcript can be piped somewhere without the prompts and the token
    // counts coming with it.
    let run = chat(&["Name one color."], &[]);

    assert!(run.ok, "{}", run.stderr);
    assert!(!run.stdout.trim().is_empty(), "the reply went somewhere");
    assert!(!run.stdout.contains("tokens,"), "{}", run.stdout);
    assert!(run.stderr.contains("> "), "the prompt is commentary");
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn a_system_message_opens_the_conversation_and_survives_a_reset() {
    let run = chat(
        &["Hello.", "/reset", "Hello again."],
        &["--system", "You always answer in exactly one word."],
    );

    assert!(run.ok, "{}", run.stderr);
    assert_eq!(reused(&run.stderr).len(), 2, "both turns ran");
}

#[test]
#[ignore = "needs a GGUF; run with --ignored"]
fn one_seed_and_one_script_replay_the_whole_session() {
    // Section 8, applied to a conversation rather than a completion: the same
    // seed and the same messages produce the same transcript, which is what
    // makes a chat bug reportable.
    let script = ["Name one color.", "And another."];

    assert_eq!(chat(&script, &[]).stdout, chat(&script, &[]).stdout);
}
