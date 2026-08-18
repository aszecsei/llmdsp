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

    #[error("a forward pass needs at least one token")]
    EmptyBatch,

    #[error(
        "this model carries no chat template, so there is no turn structure to render; it was \
         published as a base model rather than a chat model"
    )]
    NoChatTemplate,

    #[error("could not render the conversation: {reason}")]
    ChatTemplate { reason: String },

    /// Only ever raised for a request wanting *every* position's logits. A run
    /// wanting only the last is split across passes instead, which is
    /// transparent; splitting one that wants all of them would leave a later
    /// chunk having overwritten the rows an earlier one produced.
    #[error(
        "{got} tokens exceed the context's logical batch size of {limit}, and every position's \
         logits were requested; raise n_batch or shorten the run"
    )]
    BatchTooLarge { got: usize, limit: usize },

    #[error("sequence {seq} does not exist, or has already been released")]
    UnknownSequence { seq: u32 },

    #[error(
        "no scratch sequence is free: this context was created with {max} parallel sequences, \
         and one of them is the live sequence"
    )]
    NoScratchSequence { max: u32 },

    #[error(
        "this memory cannot remove a partial sequence, so sequence {seq} cannot be cut back to \
         position {position}; that is the recurrent-architecture case, where a whole sequence \
         can be dropped but its tail cannot"
    )]
    PartialRemovalUnsupported { seq: u32, position: usize },
}

pub type Result<T> = std::result::Result<T, LlamaError>;
