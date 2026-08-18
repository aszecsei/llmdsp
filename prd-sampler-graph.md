# PRD: Sampler Graph — Canvas & Runtime

**Status:** v1.0 — design settled, ready for M0 scoping
**Owner:** TBD
**Target backend:** llama.cpp (pinned), `llama_sampler_i` chain API

*Changes from v0.6: reproducibility unit defined explicitly; `limits` included in the content hash; collapse diff window set at 64 with warn-and-keep semantics; local-first telemetry posture added as §5.4. All design questions from the review pass are resolved in §11.*

---

## 1. Problem

Sampling is the last programmable stage of inference and the least programmable in practice. Every runtime exposes it as a flat parameter bag — `temperature`, `top_p`, `min_p`, `repeat_penalty` — with a fixed or string-configured order. This forecloses four things that practitioners demonstrably want:

1. **Non-serial topology.** CFG-style logit arithmetic and any two-source mix require fan-out and fan-in. The parameter bag has no way to express "run these two branches and combine them."
2. **Feedback and control.** Mirostat and adaptive-p exist because closed-loop control over surprisal works. They ship as monolithic samplers because there's no way to compose a probe, a controller, and an actuator from parts.
3. **Speculation.** Deciding what to emit at position *t* is often better informed by what the model would say at *t+1*. Every existing sampler is strictly causal and single-step, so this is unreachable without writing C++.
4. **Reproducible, shareable sampler configurations.** A sampler setup today is a set of CLI flags in a README, not an artifact with a version, a hash, and a test suite.

The mental model that fits this domain is a signal chain: typed nodes, explicit wiring, probes you can attach anywhere, and parameters that are either constants or live inputs. That model is well understood by anyone who has used a modular synthesizer, a DSP patcher (Max/Pd), or a shader graph. It is also, structurally, what llama.cpp's sampler chain already is — minus the parallelism, the feedback, and the lookahead.

## 2. Product

Two deliverables sharing one workflow format.

**A. Canvas** — a browser-based editor for authoring, inspecting, and testing sampler graphs, served by the Runtime at `/canvas`. Node palette, wiring, live distribution visualization, deterministic replay, A/B comparison, cost metering. Optimized for the inner loop: change a node, see the effect on the same prompt with the same seed, immediately.

**B. Runtime** — an HTTP server that loads a workflow file and executes it per token. Accepts a workflow reference plus an argument map; returns completions. OpenAI-compatible surface where it can be, extended where it can't.

The Canvas is the reason people adopt this. The Runtime is the reason they keep it. They ship as one binary: the Canvas is a static bundle served on a route, driving the same public API as any other client, which keeps it honest — a feature the Canvas can use is a feature the API exposes.

## 3. Scope

### 3.1 In scope (v1)

This is a **per-token distribution shaper with bounded sequence lookahead**. Graphs may run more than one forward pass per emitted token, may sample speculatively without committing, may commit more than one token per step, and may use multiple *contexts* of a single model.

That last clause is the load-bearing boundary. CFG is in scope: it is one model evaluated against a conditional and an unconditional prompt. Anything requiring a second set of weights is not.

### 3.2 Deferred to v2

- **Multi-model sampling.** Sidechaining a domain fine-tune against a generalist, contrastive decoding with a smaller amateur model, on-the-fly pseudo-MoE. The mechanism is nearly free once a second source exists — a second `Logits` node and the existing `Crossfade` — but the *usable* version needs a vocabulary-compatibility type system, a role-binding layer, and a defensible sidechain signal. Naive confidence gating fails badly here: a small fine-tune is typically overconfident out of domain, so gating on its entropy hands it control precisely when it is most wrong. Relative signals (KL between sources, log-ratio at the specialist's argmax) and a plausibility mask derived from the generalist are the likely shape. This deserves its own design pass, not a corner of this one.
- **Speculative decoding as a workflow pattern.** See §3.4 — scoped out for soundness reasons, not scheduling ones.
- **Unbounded / dynamic-depth search.** Beam search and tree attention are reachable from the v1 primitives. v1 restricts to statically declared depth so cost is knowable at load.
- **Request batching.** See §11, D1.

### 3.3 Non-goals

- Training, fine-tuning, or gradient anything.
- Backends other than llama.cpp. The node contracts are designed to port, but we will not abstract prematurely.
- Visual programming for anything other than sampling. Not a prompt-chaining tool, not an agent builder.

### 3.4 Speculative decoding, and why it is out

Standard speculative decoding has a draft model propose *k* tokens, the target verify all *k+1* positions in one batched pass, and a rejection test accept a prefix — with the guarantee that accepted output is distributed exactly as if sampled from the target alone. It is a transparent accelerator: pure throughput, no quality change.

That guarantee does not survive this product. Rejection sampling is exact only against a *fixed* target distribution at each position, but a `PenaltyField` or a PI controller makes the target at *t+2* a function of what was emitted at *t+1*, which the draft cannot know. Verifying *k* positions against distributions computed from stale node state silently breaks the exactness property that is the entire justification for the technique.

The fix is to re-evaluate the graph at each speculative position against the hypothesized prefix — cheap, since the graph costs far less than a forward pass — which is precisely why §4.3 requires checkpoint/restore. But the acceptance test, the variable-length commit, and the draft weights together make this a v2 feature.

**Two v1 consequences.** `Decode` takes a token sequence and returns one distribution per position, because that batching primitive is needed for independent lookahead branches regardless. And runtime-level speculative decoding is declared **incompatible with stateful graphs** — a hard incompatibility at load, not a warning, because the failure mode is silently non-exact output rather than an error.

n-gram / prompt-lookup drafting — proposing continuations found by suffix-matching the existing text, with no second model — becomes a v1.1 candidate. The commit path it needs is exposed in v1 (§11, D6).

## 4. Core concepts

### 4.1 Workflow

A workflow is a directed graph, serialized to a single file (`.sgraph`, JSON with a YAML-authoring option). It contains:

- `schema_version` — integer, for migration.
- `metadata` — name, description, author, free-form tags.
- `inputs` — signal ports the workflow consumes, typed per §4.2. Empty for root workflows.
- `arguments` — request-time parameter surface (§4.5).
- `outputs` — signal ports the workflow produces.
- `nodes` — instances with type, id, and parameter bindings.
- `edges` — typed connections between ports.
- `constraints` — model requirements: vocabulary fingerprint, capability flags, max lookahead depth. Participate in load-time validation and are **not** runtime-overridable, since the executor sizes the scratch pool and rejects incompatible models against them.
- `limits` — execution policy: `max_consecutive_empty_commits`, probe recording depth, per-request cost ceiling. Declared by the workflow so the artifact is self-describing, and **overridable per-request** at the API, which is what makes a stall-prone graph debuggable without editing and re-hashing it. Any override is echoed in the response (§6.2).

There is one workflow format, not a separate subgraph format. What distinguishes a workflow that can be executed directly from one that can only be embedded is whether its interface satisfies the **root conformance profile** (§4.6).

A workflow's **content hash** is its identity for caching, telemetry, and reproducibility. It covers every block above — including `limits`, so two workflows differing only in stall tolerance are distinct artifacts — and the hashes of any subgraphs referenced. The Canvas shows hash-dirty state when a limit is edited, the same as for any other change.

The **reproducibility unit** is the tuple `(content_hash, arguments, limit_overrides, prompt, seed, model_id)`. Any run is re-derivable from it and from nothing less; every logged completion carries all six (§6.2). Limits sit inside the hash precisely so that the tuple's fifth-wheel term — overrides — stays rare and visibly exceptional, used for debugging rather than as a normal configuration path.

### 4.2 Signals

Six edge types, statically checked:

| Type | Carries | Notes |
|---|---|---|
| `dist` | Candidate set: `(token_id, logit, p)[]`, plus `sorted` and `normalized` flags | The main bus. |
| `field` | Dense vector over vocabulary, `float[n_vocab]` | No normalization or candidate semantics. Logit bias, penalty vectors. |
| `mask` | Bitset over vocabulary | Boolean admissibility. Grammar, plausibility constraints. |
| `token_seq` | Ordered token ids, length ≥ 0 | Covers the single-token case. Accept history, proposals, committed output. |
| `scalar` | One float per evaluation | Probe outputs, control values, argument values. |
| `bool` | One boolean per evaluation | Gate/trigger lines. |

`dist` edges may only fan out through an explicit **Split** node, which makes the copy cost visible in the graph rather than hiding it in the executor. This is a deliberate UX decision: copying a 128k-entry candidate array is not free and the author should see it.

`mask` is a distinct type rather than a `field` of `-inf` entries on representation grounds. A bitset over a 128k vocabulary is 16KB and composes with one instruction per 64 tokens; the dense float equivalent is 512KB. Since copy and sort cost is a named risk (§9), grammar-scale constraints deserve the cheap representation. `mask → field` is an explicit cast taking a penalty value.

`token_seq` subsumes the single-token case rather than having both. Ports declare an arity expectation (`exactly_one`, `any`) checked at load, so the Canvas can still reject wiring a multi-token proposal into a node that means "the token."

**Totality invariant.** Every edge carries a value on every evaluation. There is no null, absent, or optional signal of any type. Emptiness, where meaningful, is a *value* — a zero-length `token_seq` — tested with `IsEmpty` and branched on with `Mux`. This is deliberate and load-bearing: admitting absence would push an optionality case into the contract of every node downstream of every port, and the error surface of that is far larger than the expressiveness it buys.

**Reserved for v2:** `dist`, `field`, and `mask` carry a vocabulary fingerprint as a type parameter, written into the schema now and unenforced in v1 where a single model makes it trivially uniform. Multi-model mixing turns fingerprint mismatch into a load-time type error rather than a runtime surprise, and reserving the slot avoids a format break.

### 4.3 Nodes

Every node declares:

- **Ports:** typed inputs and outputs, with arity for `token_seq`.
- **Parameters:** named, typed, each with a default and validation range.
- **Contract:** `requires_sorted`, `preserves_normalization`, `is_stateful`.
- **Cost class:** `free` (pointwise), `copy` (allocates a candidate set), `sort`, `decode` (triggers a forward pass). Cost aggregates up the graph and drives the Canvas meter (§5.1) and load-time budget checks.
- **Lifecycle hooks:** `apply` (per evaluation), `accept` (post-commit, receives the committed `token_seq`), `reset`, `checkpoint`, `restore`.

`checkpoint`/`restore` replace v0.2's `clone`. Any stateful node must be able to snapshot and roll back, because speculative evaluation runs the graph against hypothesized prefixes and must return to committed state afterward. This forces node state into an externally-held context struct rather than node members — see §11, D1, where that turns out to resolve the batching question too.

`accept` is fired by the executor on commit, not by any node (§4.6). It is defined as a **sequential fold** over the committed sequence, not a batch operation: `GrammarMask` must advance its parser one token at a time, and `PenaltyField` needs each token individually. A node implementing `accept` may assume it is called once per token, in order.

**v1 node palette:**

*Sources*
- **Logits** — forward pass output for a bound context. Multiple instances permitted; all must reference contexts of the same model in v1.
- **Constant** — static scalar.
- **Argument** — surfaces a workflow argument as a scalar/bool signal (§4.5).
- **Input** — surfaces a declared workflow input as a signal. Absent from root workflows, which declare no inputs.
- **AcceptHistory** — ring buffer of committed tokens. Emits `token_seq`.

*Amplitude (pointwise on the candidate set)*
- **Temperature** — logit scaling. Companding.
- **Softmax / Normalize** — sets `normalized`.
- **Apply** — `(dist, field) → dist`. Additive in logit space. Parameter `on_empty: {error | ignore | keep_top_1}`, defaulting to error, because a field carrying `-inf` entries can empty an already-truncated candidate set.
- **Constrain** — `(dist, mask) → dist`. Same `on_empty` handling.

*Field and mask construction*
- **BiasField** — token→float map to `field`. Covers logit bias.
- **PenaltyField** — `(token_seq) → field`. Repetition, presence, frequency.
- **PlausibilityMask** — `(dist) → mask`, admitting tokens above `α × max_p`.
- **GrammarMask** — `(token_seq) → mask` from a GBNF grammar. Stateful; parser position is checkpointed like any other node state. See §6.5 for why this belongs in the graph.
- **MaskToField** — cast, with a penalty parameter.

Splitting penalties into `AcceptHistory → PenaltyField → Apply` is the same decomposition this document applies to Mirostat, and it buys the same thing: penalty vectors become first-class signals that can be scaled, summed, or crossfaded.

*Gates and truncation*
- **Top-K** — hard threshold, keep N largest.
- **Top-P** — cumulative-mass gate.
- **Min-P** — peak-tracking gate (threshold = `p_max × p_base`).
- **Tapered Gate** — Tukey/Hann rolloff over the sorted tail instead of a cliff. Parameters: cutoff rank, taper width.

*Mixing*
- **Split** — explicit `dist` fan-out, N copies.
- **Mix** — weighted logit combination of two `dist` inputs. In v1 this serves CFG across two contexts of one model. Weight accepts a scalar input, so guidance strength can be dynamic. N-ary and cross-model mixing are v2.

*Speculation*
- **Sample** — `dist → token_seq` (length 1). Modes: `dist`, `greedy`, `gumbel`.
- **Decode** — `token_seq → dist[]`. One batched forward pass on a scratch sequence (§4.4), returning one distribution per input position. Cost class `decode`.
- **Mux** — `(token_seq, token_seq, bool) → token_seq`. Discrete selection; there is no blend between token ids. An explicit exception to the "prefer crossfade over hard switching" guidance in §5.5.
- **IsEmpty** — `token_seq → bool`. The branch primitive for zero-length sequences, given the totality invariant in §4.2.

*Probes (transparent tees on the `dist` path)*
- **Entropy**, **Surprisal**, **Max-P**, **Effective-N**, **Tail-Mass**, **KL** (`dist × dist → scalar`).

*Control*
- **PI Controller** — target, Kp, Ki. Mirostat, decomposed.
- **Schmitt Trigger** — scalar → bool with separate rise/fall thresholds and attack/release, so mode switching doesn't chatter at the boundary.
- **Crossfade** — blend two scalars under a control signal.

*Sinks*
- **Output** — binds an internal signal to a declared workflow output. One per entry in `outputs`. In a root-conforming workflow the single `Output` carries `token_seq` and is what the executor commits; the Canvas gives it distinct terminal chrome so it still reads as the end of the chain.

*Deferred*
- **GSP Smooth** (v1.1) — graph-spectral low-pass over a kNN graph on the embedding space. Requires an offline-built sparse operator keyed to the model's vocabulary; ships as a sidecar artifact with a fingerprint the workflow validates against.
- **NGramDraft** (v1.1) — suffix-match the existing text to propose a continuation `token_seq`. Weights-free self-speculation.
- **Length** (v1.1) — `token_seq → scalar`, for arithmetic on proposal size. Deferred deliberately: `IsEmpty` covers every branch v1 can construct, since v1 has no node that produces a proposal longer than one token. Shipping `Length` now would mean documenting and testing a node with no reachable use.
- **Retired:** the v0.1 **Rollback** node, superseded by speculation (§4.4). The v0.3 **Emit** node, superseded by root conformance (§4.6).

### 4.4 Speculation and scratch sequences

`Decode` must not perturb committed state, so the executor maintains a pool of **scratch sequences** forked from the live one. A speculative branch forks, decodes, is read by the graph, and is discarded when the token step completes.

Three consequences:

**Depth is static.** A workflow declares `max_lookahead` at load. Scratch sequences preallocate; cost per token is knowable before the first forward pass; the acyclic constraint on the `dist` path is unaffected because lookahead unrolls rather than loops.

**Cost is graph-visible.** A graph with one lookahead branch runs at least 2× the forward passes of a plain chain. This must be legible in the Canvas as a live figure, not discovered as unexplained slowness. With variable-length commit the denominator moves, so the meter reports both instantaneous and rolling passes-per-token.

**This may work where Rollback could not.** Discarding a scratch sequence is whole-sequence removal, not partial removal from the tail — the operation recurrent architectures actually support. If that holds against the backend's recurrent `seq_cp`/`seq_rm` semantics, speculation is available on Mamba and RWKV where Rollback was hard-gated. **Verify before relying on it**; the v1 capability flag stays in place until tested.

### 4.5 Arguments — the parameter surface

A workflow declares arguments in its header:

```yaml
arguments:
  - name: temperature
    type: float
    default: 0.8
    range: [0.0, 4.0]
    description: Output randomness
  - name: lookahead_weight
    type: float
    default: 0.0
    range: [0.0, 1.0]
```

Every node parameter is a **binding**, resolved in one of three ways:

1. **Static literal** — `{ "value": 0.8 }`
2. **Argument reference** — `{ "$arg": "temperature" }` — resolved once per request from the API call.
3. **Signal link** — the parameter is driven by an incoming `scalar`/`bool` edge, resolved per evaluation.

Precedence: a connected signal edge overrides an argument reference, which overrides a static literal. The Canvas shows the resolution mode on the node face (a small badge: constant / arg / live), because silently shadowed parameters are the single most likely source of "why isn't my knob doing anything." The badge propagates through collapsed subgraphs, so a subgraph input that is internally shadowed is visible from outside.

**Derived arguments** are expressions over other arguments, evaluated once at request time. The grammar is closed and deliberately small:

- Binary operators `+ - * / %`, unary minus, parentheses.
- `min(a, b)` and `max(a, b)`, two-ary only.
- Numeric literals and argument references.

No comparison operators, no ternary, no user-defined functions, no loops, no I/O. Clamping — the dominant real use — is `min(max(x, lo), hi)`, which is why min/max earn their place and conditionals don't. Anything genuinely conditional belongs in the graph as a `Schmitt Trigger` and a `Crossfade`, where it is visible and inspectable, rather than hidden in a header string.

Evaluation is total: division by zero, NaN, and out-of-range results are load-time or request-time errors, never propagated.

Validation is strict and happens at request boundary, not mid-generation: unknown argument → 400; out-of-range → 400; missing with no default → 400.

### 4.6 Conformance and composition

**Root conformance profile.** A workflow may be executed directly if and only if:

- `inputs` is empty — a root workflow obtains distributions from `Logits` sources bound to contexts, not from a caller.
- `outputs` contains exactly one entry, of type `token_seq`.
- At least one `Logits` source is present.

The runtime checks this at load and rejects non-conforming workflows with the specific clause that failed. Any other interface shape is embeddable but not directly runnable. A workflow that happens to conform can still be embedded — which makes muxing two complete samplers expressible without a special case.

**Commit.** The executor resolves the root `Output`, commits the resulting `token_seq` to the live sequence, and fires `accept` across all stateful nodes as a sequential fold. Commit is an executor responsibility, not a node behavior, which makes the "never on speculative sample" rule structural rather than something a node could get wrong.

Because commits may be multi-token, a chunk can overrun `max_tokens` or contain a stop sequence mid-chunk. The API truncates, and the runtime issues a trailing `seq_rm` for the tokens already written to KV past the cut. This path exists for stop strings today; variable-length commit makes it routine rather than exceptional.

**Stall guard.** A commit may be zero-length — the type admits it, and the totality invariant means we do not represent "no commit" any other way. But a zero-length commit does not advance the sequence, and since evaluation is deterministic given node state, and node state changes only on `accept`, repeating an evaluation after an empty commit yields the same result unless a stochastic node's RNG stream has advanced. Empty commits are therefore legal but bounded: the executor tracks consecutive empty commits per request and fails with a stall error past `limits.max_consecutive_empty_commits`, which the workflow declares and a request may override (§4.1). The override exists precisely for debugging a graph that stalls — raising the bound to observe several stalled evaluations in the Canvas beats editing the workflow and changing its hash. The Canvas marks empty commits distinctly on the scalar timeline, since a graph that stalls intermittently is otherwise indistinguishable from one that is merely slow.

**Constraint inheritance.** A child inherits `constraints` from the workflow that embeds it; resolution happens once, at root load. A child *may* restate constraints, in which case they are checked for compatibility with the resolved set and must be no broader — a subgraph cannot widen a vocabulary fingerprint or claim a capability the root does not require. This keeps the common case free of redundancy while leaving a subgraph independently validatable where an author wants that. A subgraph opened standalone in the Canvas resolves against the currently loaded model and is marked as unvalidated against any parent.

**Instantiation.** A subgraph reference carries the child's content hash. Its `inputs` become signal ports on the collapsed node; its `arguments` become parameters bound by the parent using the same three-way resolution as any other parameter, with the child's declared defaults applying when the parent binds nothing. External API calls address only the root workflow's argument list, so nested arguments cannot collide.

Where a parent binds `$arg` into a child argument, range containment is checked statically: passing an argument with range 0–4 into a child declaring 0–2 fails at load, not at the request that happens to exceed it.

**Namespacing.** Node state and RNG streams key on instance path, not node id — `(request_seed, "loop_a/pi_ctrl")`. Two instances of the same control subgraph must not share a stream, or their outputs correlate in a way that is very hard to diagnose from the outside.

**Cycles.** Subgraph references are checked for cycles independently of `dist`-path acyclicity. A workflow may not embed itself transitively.

## 5. Canvas requirements

### 5.1 Must have

- **Patch editing.** Drag nodes from a palette, wire ports, delete, duplicate, undo/redo. Type-incompatible connections rejected at drag time with a reason.
- **Live inspector.** Select any `dist` edge and see the distribution at that point in the graph, for the current evaluation. Default view: sorted log-probability bar plot, top ~50, with the gate threshold overlaid where one applies. This is the oscilloscope, and it is the single highest-value feature in the product. `field` and `mask` edges get their own views: top-magnitude entries for fields, admitted-count and sample for masks.
- **Cost meter.** Forward passes per emitted token — instantaneous and rolling — plus candidate-array copies and sorts, displayed live and recomputed on every edit. A first-class readout, not a profiler buried in a menu: a graph that silently costs 4× is the most likely way a user has a bad time.
- **Scalar timeline.** Any `scalar` probe plotted against token position. Entropy over a generation, with the controller's response beneath it, is how you debug a control loop.
- **Deterministic replay.** Pin prompt + seed + model. Re-run after any edit. Same inputs, same trajectory, so a diff in output is attributable to the edit.
- **Step and scrub.** Advance one token at a time. Scrub backward through a completed generation and inspect graph state at any step, including speculative branches that were sampled but not committed.
- **Argument panel.** Live controls for every declared argument, with derived arguments shown resolved.
- **Validation surface.** Graph-level errors always visible: root conformance failures, cycles on the `dist` path or in subgraph references, unnormalized input to a node requiring probabilities, arity mismatch on `token_seq` ports, argument range containment failures, lookahead depth exceeding budget, orphaned nodes.
- **Verified collapse.** Collapsing a selection into a subgraph automatically re-runs the pinned prompt and seed in both forms and diffs the first 64 committed tokens — a Canvas setting, not a workflow `limit`, since it must not dirty the artifact's hash, and tunable once collapse-outcome metrics (§5.4) show whether divergence ever appears past that window. Collapse is the moment the refactor bug gets introduced and the moment the author can still see why, so the check belongs here rather than only in CI. Built on the same machinery as A/B compare (§5.2). On divergence the Canvas **warns loudly and keeps the collapse**, attaching the diff to the node: blocking would leave the author stranded mid-refactor, and the defect is ours, not theirs. Divergence means instance-path namespacing failed on our side, the message says exactly that, and a one-click action assembles a report bundle (both forms, seed, model id, divergence position, optionally the prompt) for the author to inspect and submit. Collapse with no pinned run cannot be verified, which the Canvas states plainly rather than passing silently.
- **Export/import** the workflow file. Copy the content hash.

### 5.2 Should have

- **Subgraph authoring.** Collapse a selection into a child workflow, expand back, edit in place. The format supports composition from M0; the editing affordance can follow.
- **Bench harness.** Run a non-conforming workflow standalone by generating a throwaway parent supplying a `Logits` source and an `Output`. The harness is **ephemeral Canvas state**, never a persisted artifact — it exists so authors don't leave a temporary terminal node inside a workflow that might ship. Durable subgraph tests need no new format: a checked-in root-conforming wrapper is an ordinary workflow file, which is how CI exercises subgraphs (§8).
- **A/B compare.** Two graphs (or one graph, two argument sets) side by side, same prompt and seed, token-aligned output diff.
- **Node bypass.** Per-node mute, so you can hear what a stage is contributing without rewiring.
- **Presets.** Ship the classics as example workflows: plain top-p, min-p + temp, Mirostat-as-subgraph, CFG, grammar-constrained, one-step lookahead.

### 5.3 Won't have (v1)

Collaborative editing, cloud sync, accounts, a marketplace.

### 5.4 Local-first posture and telemetry

The runtime binds to loopback and holds a model and a user's prompts. Two features nonetheless want to send data outward — divergence reports from verified collapse, and usage metrics to calibrate defaults such as the collapse diff window and `max_consecutive_empty_commits`. Both are handled the same way, because a local-first tool making an unannounced outbound request is a worse failure than either feature is a win:

- **No silent egress.** Nothing leaves the machine without an explicit action in that session. There is no background reporter.
- **Copy-first.** Report bundles and metrics digests are generated locally, shown in full, and offered as clipboard or file first. Direct submission is a secondary button, never the default path.
- **Prompt content is opt-in per report.** A divergence bundle is diagnostic without it — both graph forms, the seed, and the position of divergence are usually sufficient — so prompt inclusion is a checkbox that defaults off.
- **Metrics are aggregate and opt-in at install.** Collapse outcomes, node type frequency, cost distributions. No prompts, no completions, no workflow bodies.

This is a constraint on the tuning loop, not an exemption from it: if opt-in participation is too low to calibrate a default, the default is chosen from our own test corpus and documented as such rather than silently guessed.

### 5.5 Design direction

The visual language should read as instrument, not enterprise diagram tool. Dark canvas, signal-colored edges by type, monospace numerics, meters that move. Latency of the inspector matters more than its polish — a 60fps distribution plot that updates as you drag a temperature knob is the product's entire argument, and a 300ms lag kills it.

## 6. Runtime requirements

### 6.1 Endpoints

```
POST /v1/completions
  { workflow, arguments, prompt, model, seed, max_tokens, stream, probes }

POST /v1/chat/completions
  Same, with messages[]. OpenAI-shaped response.

POST /v1/workflows            Upload; returns { id, hash, conforms_as_root }
GET  /v1/workflows            List
GET  /v1/workflows/{id}       Fetch source + resolved interface
POST /v1/workflows/validate   Lint without persisting; diagnostics + cost estimate
GET  /v1/nodes                Node type registry with port/param/cost schemas
GET  /v1/models               Loaded models + capability flags (see §6.3)
GET  /canvas                  Static Canvas bundle
```

`workflow` accepts an id, a content hash, or an inline workflow object. Inline is essential for the Canvas and for CI; ids are for production. Non-conforming workflows may be uploaded and referenced as subgraphs, but requesting a completion against one is a 400 naming the failed conformance clause.

The Canvas is served from the same process and uses only the endpoints above. `/v1/nodes` exists so the palette is generated from the runtime's real registry rather than a hand-maintained duplicate — a node that exists is a node you can place.

Default bind is loopback. Serving a UI and an inference API from one port means a non-loopback bind without auth exposes both; the runtime refuses to bind externally unless `--api-key` is set.

### 6.2 Arguments over the wire

```json
{
  "workflow": "sha256:9f2a…",
  "arguments": { "temperature": 0.7, "guidance": 2.0 },
  "prompt": "…",
  "seed": 42
}
```

The response echoes the resolved argument map, the workflow hash, any `limits` overrides applied, and observed cost. Non-negotiable for reproducibility: a logged completion must be re-derivable from its own metadata, and a workflow hash alone is not sufficient once limits can be overridden per request.

### 6.3 Capability negotiation

The runtime advertises per-model flags the workflow validator checks against: `supports_scratch_sequences` (gates `Decode`), `vocab_fingerprint`, `n_vocab`, `max_parallel_sequences`. A workflow requiring a capability the model lacks, or a lookahead depth exceeding available scratch slots, fails at load with a specific message — not at token 200 with a garbled generation.

Runtime-level speculative decoding, if configured, is refused at load against any workflow containing a stateful node. See §3.4.

### 6.4 Telemetry channel

Optional `probes: ["entropy", "loop_a/controller_out"]` in the request; probe names are instance paths, so probes inside subgraphs are addressable. When streaming, probe values are emitted alongside each token on a separate SSE event type. This is what lets the Canvas drive the real runtime instead of a simulator, and it's independently useful for production monitoring.

### 6.5 Execution semantics

- One graph evaluation per commit, possibly spanning several forward passes and committing several tokens. Speculative evaluation may run the graph additional times against hypothesized prefixes, bracketed by `checkpoint`/`restore`.
- Topological order computed at load, with subgraphs inlined and `decode` nodes scheduled to batch where independent — two lookahead branches at the same depth should cost one batched pass, not two sequential ones.
- Node state is held in a request-scoped context struct keyed by instance path, not in node instances. `reset` on request start; `accept` fires only on commit, as a sequential fold over the committed chunk.
- Scratch sequences fork on `Decode`, are released at end of step, and never outlive it.
- Seeding: one RNG stream per stochastic node instance, derived from `(request_seed, instance_path)`. Adding a node elsewhere must not perturb an existing node's stream, and a discarded speculation must not shift the committed trajectory. RNG position is part of checkpointed state.
- Sorts are inserted by the executor where `requires_sorted` demands them, and elided where a preceding node has established the invariant. Use partial sort sized to the largest downstream `min_keep`.
- **Grammar runs inside the graph** via `GrammarMask`, not in the backend chain after it. Keeping it outside meant graph-applied bias could be silently overridden by a later constraint, with no way to inspect the interaction — exactly the ordering problem this product exists to make visible. The backend's optimization of validating only the sampled token and resampling on rejection is a real performance advantage that a full-vocabulary mask gives up; the mitigation is a mask cache keyed on parser state. See §11, D7 for the experiment that qualifies this before M4.

## 7. Backend integration

The graph compiles to a **single** custom `llama_sampler_i` node registered in the backend chain, with the executor owning topology, buffers, and node state. Rationale: the backend chain mutates one candidate array in place and offers no fan-out, so the graph cannot be expressed as N chained samplers — but it maps cleanly onto one.

Three things sit **above** the sampler layer and belong to the runtime, not the chain:

- **Multi-context sources.** CFG requires decoding conditional and unconditional contexts and assembling both candidate arrays before invoking the graph. `Logits` nodes bind to contexts at load; contexts bind to a model at request time.
- **Scratch sequence management.** Forking via `seq_cp`, batched decode, and release.
- **Variable-length commit.** Advancing the sequence by a chunk, and trimming with `seq_rm` when a stop condition lands mid-chunk.

Version pinning is a hard requirement. The backend has renamed public functions in the recent past (`llama_kv_cache_seq_rm` → `llama_memory_seq_rm`) and broken downstream consumers. Pin a commit, vendor the header, run a compatibility test in CI, and treat backend upgrades as deliberate work items. Sequence-management calls are the most churn-prone surface we depend on.

**Prototype path:** implement the executor first in Python against `logits_processor`, where numpy makes fan-out and field arithmetic trivial, and validate the format and Canvas against it. Lookahead and multi-token commit are *not* expressible through `logits_processor` alone — both need the decode loop — so M0 covers the distribution-shaping subset. Set the backend's own chain to bare `dist` at temperature 1.0 during this phase so nothing is applied twice, and disable the backend's grammar sampler wherever `GrammarMask` is in use.

## 8. Success criteria

- A user can reproduce a published sampler configuration exactly from a workflow file, hash-verified.
- CFG is expressible in the Canvas in under five minutes by someone who has read the docs once.
- A one-step lookahead graph — sample a candidate, decode it, commit only if the follow-on entropy stays below threshold — is buildable from the palette without custom code, and its cost is visible before it is run.
- Mirostat, rebuilt from primitive nodes, matches the built-in sampler's behavior within noise on a fixed seed. This is the correctness proof that the decomposition is faithful.
- **Refactor safety:** extracting a region of a working graph into a subgraph and embedding it produces byte-identical output on a fixed seed. Composition that silently changes results is worse than no composition. Enforced in CI via checked-in harness workflows — ordinary root-conforming wrappers around each shipped subgraph, run on a fixed seed against a golden output.
- `GrammarMask` produces byte-identical output to the backend's grammar sampler across the GBNF test corpus, at no worse than 90% of its throughput.
- Runtime overhead of a typical non-speculative graph (6–8 nodes, one Split) is under 10% of tokens/sec versus the backend's stock chain at equivalent settings.
- Inspector updates at ≥30fps while dragging a parameter on a 128k-vocab model.

## 9. Risks

| Risk | Severity | Mitigation |
|---|---|---|
| Users build accidentally expensive graphs and blame the tool | High | Cost class per node; live passes-per-token meter; load-time budget check; cost estimate in the validate endpoint |
| Sort and copy cost dominates on large vocabularies with multiple branches | High | Partial sort; gate before Split; explicit Split node; bitset masks; per-node timings in the Canvas |
| Backend API churn breaks the executor, especially sequence management | High | Pin, vendor, CI compatibility test |
| Graph authoring is too complex for the audience that wants it | High | Ship presets; the flat parameter case must be a three-node graph, not a ceremony |
| `accept`-on-commit vs. speculative sampling produces subtle state corruption | High | Dedicated test suite; property test that checkpoint→speculate→restore is a no-op on every stateful node |
| Subgraph extraction changes behavior via seed or state namespacing | High | Instance-path keying; refactor-safety criterion in §8 as a CI test |
| A graph constructs zero-length commits and fails to advance | Medium | Stall guard with a bounded consecutive-empty count; empty commits marked on the Canvas timeline; a stall test in the M0 suite |
| Variable-length commit is exposed but unexercised in v1 and rots | Medium | Synthetic multi-token source node, test-only, in M0; commit-path tests independent of `NGramDraft` |
| Native `GrammarMask` is materially slower than resample-on-rejection | Medium | Parser-state mask cache; `lazy` predicate mode as fallback; throughput criterion gates the swap |
| Scratch sequences leak or exhaust the slot pool | Medium | Preallocate to declared depth; release at step boundary; hard cap from `max_parallel_sequences` |
| Speculation on recurrent architectures fails despite the whole-sequence-removal argument | Medium | Capability flag stays until verified; test on Mamba and RWKV before claiming support |
| Nested hashes drift, breaking reproducibility silently | Medium | Parent hash includes child hashes; subgraph references pin a hash; mismatch is a load error |
| Probe recording for scrubbing blows memory on long generations | Medium | Top-N only; ring buffer with configurable depth |
| Users double-apply sampling (graph + backend chain) | Medium | Runtime asserts stock chain is neutral; warn loudly |
| Serving UI and inference on one port widens exposure | Medium | Loopback by default; refuse external bind without `--api-key` |
| v2 multi-model work forces a format break | Medium | Vocabulary fingerprint reserved in the type system now; role indirection sketched before v1 ships |

## 10. Milestones

**M0 — Format & Python executor.** Schema with `inputs`/`arguments`/`outputs`, root conformance checking, expression grammar, six signal types, externalized node state with checkpoint/restore, instance-path namespacing, subgraph inlining, ~12 nodes, `logits_processor` execution, CLI runner. No speculation, no UI. Proves the model.

**M0.5 — Grammar cache experiment.** Instrument the backend grammar sampler over the GBNF corpus. Measure parser-state hash cost first, then distinct-state ratio, LRU hit rate, and mask density. Gates M4's design. Cheap, and blocking only in the sense that M4 should not be designed without it.

**M1 — Canvas, read-mostly.** Render a workflow, run it, live inspector, cost meter, scalar timeline, argument panel. The inspector is the deliverable.

**M2 — Canvas, authoring.** Full editing, validation surface, step/scrub, presets, export, bench harness.

**M3 — Runtime, distribution shaping.** HTTP API, workflow registry, streaming, probe channel, capability negotiation, multi-context CFG, Canvas at `/canvas`.

**M4 — Grammar.** `GrammarMask`, mask cache per M0.5's findings, equivalence and throughput validation, backend grammar sampler disabled.

**M5 — Speculation and chunked commit.** `Sample`/`Decode`/`Mux`, scratch sequence pool, batched decode scheduling, variable-length commit with mid-chunk stop handling, cost accounting end to end. Recurrent-architecture verification.

**M6 — C++ executor.** Native custom sampler, perf targets met, subgraph authoring UI.

**M7 — GSP smoothing.** Offline operator builder, sidecar artifact format, fingerprint validation.

**v1.1 candidates.** n-gram drafting; `lazy` grammar mode if M0.5 demands it.

**v2 — Multi-model.** Vocabulary type enforcement, role binding, sidechain signal design, N-ary Mix, contrastive decoding, pseudo-MoE routing, speculative decoding with a draft model.

## 11. Decision log

**D1 — Request batching: deferred.** v1 is single-slot and sequential. The format-visible half resolved itself: checkpoint/restore for speculation already forces node state out of node instances and into a request-scoped context struct, which is exactly the shape batching needs. Deferring the feature therefore costs no format break. The contention to watch is that scratch sequences and concurrent requests draw from the same backend slot pool.

**D2 — Expression language: minimal.** Arithmetic, parentheses, two-ary `min`/`max`, no conditionals, no user-defined functions. Conditional behavior belongs in the graph where it is visible.

**D3 — Grammar as a native `mask` node: committed, M4.** Resolves the ordering foot-gun. Carries a performance risk against resample-on-rejection, gated by M0.5 and by an explicit throughput criterion in §8.

**D4 — Speculative decoding: out of v1, for soundness.** Stateful nodes break the exactness guarantee that justifies the technique. `Decode` still generalizes to sequences; runtime-level speculative decoding is a hard incompatibility with stateful graphs.

**D5 — Canvas served by the runtime at `/canvas`.** One install, one process, and the Canvas is forced through the public API. Cost is the bind-exposure risk in §9.

**D6 — Variable-length commit exposed in v1.** The interface ships before its consumer (`NGramDraft`, v1.1) so commit semantics don't churn later. Requires a test-only multi-token source, an `accept`-as-fold definition, a moving denominator on the cost meter, and mid-chunk stop handling with a trailing `seq_rm`.

**D7 — Grammar cache: measure before designing.** Order matters: establish that hashing llama.cpp's grammar state (a set of stacks) is cheaper than rebuilding the mask *before* measuring hit rate, since a costly key makes hit rate irrelevant. Expect the answer to be grammar-dependent — JSON-shaped grammars revisit states constantly, deeply recursive ones may not — which argues for `lazy` as a per-workflow setting rather than a global build flag.

**D8 — One format, root conformance instead of a distinct `Emit`.** Every workflow declares `inputs`, `arguments`, and `outputs`; the root profile is `inputs: []` plus exactly one `token_seq` output plus at least one `Logits` source. Subgraph inputs are signal ports and are *not* the same thing as arguments — a control-loop subgraph needs a `dist` in and out, which no request-time parameter can express — so the interface has three blocks, not two. Commit becomes an executor responsibility, making the "never on speculative sample" rule structural. Standalone testing of non-conforming workflows moves to a generated bench harness.

**D9 — Bench harness is ephemeral; CI harnesses are plain workflows.** No second file type. A durable subgraph test is a root-conforming wrapper checked into the repo, which is just a workflow, so it versions and hashes like everything else. The Canvas harness stays throwaway scaffolding that cannot be committed by accident.

**D10 — Constraints are inherited, with optional narrowing.** Resolution at root load; a child may restate constraints but only compatibly and never more broadly. Redundancy-free by default, independently validatable when wanted.

**D11 — No optional or null signals; emptiness is a value.** Every edge carries a value on every evaluation. Zero-length `token_seq` covers the "nothing here" case, tested with `IsEmpty`. Admitting absence would add an optionality branch to every downstream node contract, and the error surface exceeds the expressiveness gained. The cost is the stall guard in §4.6, which is a bounded counter rather than a change to any node's semantics.

**D12 — `limits` are workflow-declared and runtime-overridable; `constraints` are neither.** Two blocks, sharply separated by whether load-time validation depends on them. The workflow holds default authority so the artifact stays self-describing; the per-request override exists for debugging, which is the case that motivated the split. Overrides are echoed in the response because a hash alone no longer determines a run.

**D13 — Collapse is verified automatically.** The refactor-safety diff runs in the Canvas at collapse time, not only in CI, because that is when the bug is introduced and when it is comprehensible. Divergence is reported as our defect, not the user's.

**D14 — `Length` deferred to v1.1.** No v1 node produces a proposal longer than one token, so `IsEmpty` covers every reachable branch. Shipping `Length` early would add documentation and test surface with no use behind it.

**D15 — `limits` are included in the content hash.** Two workflows differing only in stall tolerance are distinct artifacts. This makes the hash a complete description of the workflow, and the per-request override the sole pressure valve for debugging — which keeps override use rare and visible rather than turning it into a normal configuration path. Consequence: the reproducibility unit is the six-term tuple in §4.1, and editing a limit dirties the hash in the Canvas like any other edit.

**D16 — Verified collapse warns and keeps the collapse.** Divergence indicates a defect in our namespacing, so blocking would strand the author mid-refactor over a bug they did not cause. The diff attaches to the node and a one-click action assembles a report bundle, subject to §5.4’s copy-first, prompt-opt-in rules.

**D17 — Collapse diff window: 64 committed tokens, tunable.** A Canvas setting rather than a workflow `limit`, so it cannot dirty the artifact hash. 64 catches namespacing bugs, which manifest immediately; whether slow divergence from a stateful node occurs past that window is an empirical question, answered from collapse-outcome metrics (§5.4) or from our own corpus if opt-in participation is thin.

## 12. Remaining unknowns

No open design questions. What is left is measurement, scheduled rather than pending:

1. **Default `max_consecutive_empty_commits`.** Needs a real stalling graph to calibrate against. Choose from the M0 test corpus; document the basis.
2. **Grammar mask cache viability.** M0.5, in the order specified by D7: parser-state hash cost first, then hit rate, density, and LRU sizing.
3. **Whether collapse divergence ever appears past 64 tokens.** Instrumented from M2 onward per D17.
4. **Recurrent-architecture speculation.** Whether scratch-sequence discard is genuinely whole-sequence removal on Mamba and RWKV, per §4.4. The capability flag stays until tested.
