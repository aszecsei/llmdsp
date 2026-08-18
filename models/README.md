# Test models (git-ignored)

Drop GGUF files here. Nothing in this directory is committed.

Only two things in M0 need a real model:

- the Step 0 toolchain spike
- Step 10.7, Mirostat-from-primitives equivalence (§8)

Everything else in the M0 suite runs against `FakeBackend` (32-token vocab,
scripted logits), so a small model is entirely sufficient — something in the
0.5B-1.5B range at Q4_K_M or Q8_0. Larger buys nothing here and slows the
equivalence run.

Usage:

    cargo run -p sgraph-llama --example spike -- models/<file>.gguf
