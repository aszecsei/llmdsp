use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum LlamaError {
    #[error("model file not found: {0}")]
    ModelNotFound(PathBuf),

    #[error("llama.cpp failed to load model: {0}")]
    ModelLoad(PathBuf),

    #[error("llama.cpp failed to create context (n_ctx={n_ctx}, n_seq_max={n_seq_max})")]
    ContextInit { n_ctx: u32, n_seq_max: u32 },

    /// llama_decode's nonzero returns are distinct failures, not one condition:
    /// 1 means the KV cache could not fit the batch (recoverable by trimming),
    /// negative means a real error. Callers need to tell them apart.
    #[error("llama_decode failed with code {code} on a batch of {n_tokens} token(s)")]
    Decode { code: i32, n_tokens: usize },

    #[error("prompt tokenized to {got} tokens, exceeding the {limit}-token buffer")]
    TokenizeOverflow { got: i32, limit: usize },

    #[error("no logits at output index {index}; the batch requested {n_outputs} output(s)")]
    NoLogits { index: i32, n_outputs: usize },

    #[error("path contains an interior NUL and cannot cross the C boundary: {0}")]
    PathNul(PathBuf),
}

pub type Result<T> = std::result::Result<T, LlamaError>;
