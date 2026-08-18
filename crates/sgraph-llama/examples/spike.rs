//! Step 0 toolchain spike: prove the vendored+pinned llama.cpp builds, links,
//! and runs a forward pass whose logits we can read. Nothing here is part of
//! the executor; it exists so that a build/link failure surfaces now rather
//! than in the middle of M0.
//!
//!   cargo run -p sgraph-llama --example spike -- <model.gguf> ["prompt"]

use std::path::PathBuf;

use sgraph_llama::{Context, ContextParams, Model, OutputPositions, Result};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let Some(model_path) = args.next().map(PathBuf::from) else {
        eprintln!("usage: spike <model.gguf> [prompt]");
        std::process::exit(2);
    };
    let prompt = args
        .next()
        .unwrap_or_else(|| "The capital of France is".to_string());

    let n_gpu_layers = std::env::var("SGRAPH_GPU_LAYERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(-1); // negative = offload all layers

    let model = Model::load(&model_path, n_gpu_layers)?;
    let vocab = model.vocab();
    println!("model     {}", model.describe());
    println!("n_vocab   {}", vocab.n_tokens());

    let mut ctx = Context::new(
        &model,
        ContextParams {
            n_ctx: 2048,
            ..ContextParams::default()
        },
    )?;
    println!("n_ctx     {}", ctx.n_ctx());

    let tokens = vocab.tokenize(&prompt, true)?;
    println!("prompt    {prompt:?} -> {} tokens", tokens.len());

    ctx.decode(0, &tokens, 0, OutputPositions::Last)?;
    let logits = ctx.logits_ith(-1)?; // -1 = last output

    let mut ranked: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    println!("\ntop 5:");
    for (id, logit) in ranked.iter().take(5) {
        println!(
            "  {:>8}  {:>9.4}  {:?}",
            id,
            logit,
            vocab.token_to_piece(*id as i32)
        );
    }
    Ok(())
}
