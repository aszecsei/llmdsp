//! Safe wrapper over the vendored, commit-pinned llama.cpp.
//!
//! Scope note: this crate owns the decode loop. It does **not** build a
//! `llama_sampler_chain`. The graph executor is the only thing that turns
//! logits into tokens, which is why §9's "users double-apply sampling" risk
//! does not arise here — there is no second sampler to double-apply.

pub mod backend;
pub mod error;

#[allow(
    non_upper_case_globals,
    non_camel_case_types,
    non_snake_case,
    dead_code
)]
pub mod ffi {
    include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
}

use std::sync::atomic::{AtomicI32, Ordering};
use std::{ffi::CString, path::Path, ptr::NonNull, sync::Once};

pub use backend::LlamaBackend;
pub use error::{LlamaError, Result};

/// llama.cpp's global init is process-wide and not idempotent.
fn ensure_backend() {
    static INIT: Once = Once::new();
    INIT.call_once(|| unsafe { ffi::llama_backend_init() });
}

// ----------------------------------------------------------------- logging

/// How much llama.cpp says about itself.
///
/// It logs several hundred lines of tensor inventory and backend probing to
/// stderr on every load. That is what you want when a build is misbehaving and
/// noise the rest of the time, and a caller that streams a generation to stdout
/// cannot be the one to filter it after the fact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LogLevel {
    Silent,
    /// Warnings and errors, which is the useful default: a model that loads
    /// with a warning is worth knowing about.
    Warnings,
    Everything,
}

/// The threshold the callback below compares against. A static rather than the
/// callback's `user_data` because the callback outlives any Rust value we could
/// hand it -- llama.cpp keeps the pointer for the life of the process.
static LOG_THRESHOLD: AtomicI32 = AtomicI32::new(ffi::GGML_LOG_LEVEL_WARN);

/// Routes llama.cpp's diagnostics through a threshold.
///
/// Process-wide, because llama.cpp's logging is. Call it before loading a
/// model; the load is where most of the output comes from.
pub fn set_log_level(level: LogLevel) {
    LOG_THRESHOLD.store(
        match level {
            // Nothing is logged at a level above ERROR, so this admits none of
            // it without needing a sentinel.
            LogLevel::Silent => ffi::GGML_LOG_LEVEL_ERROR + 1,
            LogLevel::Warnings => ffi::GGML_LOG_LEVEL_WARN,
            LogLevel::Everything => ffi::GGML_LOG_LEVEL_DEBUG,
        },
        Ordering::Relaxed,
    );
    unsafe { ffi::llama_log_set(Some(forward), std::ptr::null_mut()) };
    // After the callback is installed, not before: backend registration is the
    // first thing that logs, and it happens during init.
    ensure_backend();
}

/// # Safety
///
/// Called by llama.cpp with a NUL-terminated string. Nothing here can unwind
/// across the C boundary: the only operations are an atomic load, a
/// `CStr::to_string_lossy`, and a write to stderr.
unsafe extern "C" fn forward(
    level: ffi::ggml_log_level,
    text: *const std::os::raw::c_char,
    _user_data: *mut std::ffi::c_void,
) {
    // CONT continues the previous line and carries no level of its own, so it
    // inherits the decision already made about that line -- which, since a
    // suppressed line printed nothing, means dropping it.
    if level == ffi::GGML_LOG_LEVEL_CONT
        || level < LOG_THRESHOLD.load(Ordering::Relaxed)
        || text.is_null()
    {
        return;
    }
    let message = unsafe { std::ffi::CStr::from_ptr(text) };
    eprint!("{}", message.to_string_lossy());
}

pub struct Model {
    raw: NonNull<ffi::llama_model>,
}

impl Model {
    pub fn load(path: &Path, n_gpu_layers: i32) -> Result<Self> {
        ensure_backend();

        if !path.exists() {
            return Err(LlamaError::ModelNotFound(path.to_owned()));
        }
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| LlamaError::PathNul(path.to_owned()))?;

        let mut params = unsafe { ffi::llama_model_default_params() };
        params.n_gpu_layers = n_gpu_layers;

        let raw = unsafe { ffi::llama_model_load_from_file(c_path.as_ptr(), params) };
        NonNull::new(raw)
            .map(|raw| Self { raw })
            .ok_or_else(|| LlamaError::ModelLoad(path.to_owned()))
    }

    pub fn vocab(&self) -> Vocab<'_> {
        let raw = unsafe { ffi::llama_model_get_vocab(self.raw.as_ptr()) };
        Vocab {
            raw,
            _model: std::marker::PhantomData,
        }
    }

    /// The chat template the model was published with, if it has one.
    ///
    /// A base model has none, which is not a defect -- it is a model that was
    /// never trained on a conversation and has no turn structure to render.
    pub fn chat_template(&self) -> Option<&str> {
        let raw = unsafe { ffi::llama_model_chat_template(self.raw.as_ptr(), std::ptr::null()) };
        if raw.is_null() {
            return None;
        }
        // Borrowed from the model's own metadata, which lives as long as it
        // does, so the lifetime on the return is honest rather than convenient.
        unsafe { std::ffi::CStr::from_ptr(raw) }.to_str().ok()
    }

    /// Renders a conversation into the single string the model expects.
    ///
    /// `open_reply` appends whatever marks the start of an assistant turn,
    /// which is what makes the model continue as the assistant rather than
    /// carrying on as the user.
    ///
    /// llama.cpp's renderer is not a Jinja engine -- it recognizes a fixed set
    /// of known templates -- so a model carrying an unusual one is refused here
    /// rather than rendered wrongly.
    pub fn render_chat(&self, messages: &[ChatMessage], open_reply: bool) -> Result<String> {
        let Some(template) = self.chat_template() else {
            return Err(LlamaError::NoChatTemplate);
        };
        let template = CString::new(template).map_err(|_| LlamaError::ChatTemplate {
            reason: "the model's chat template contains an interior NUL".to_string(),
        })?;

        // Owned copies, because the C structs hold borrowed pointers and both
        // halves have to outlive the call.
        let owned: Vec<(CString, CString)> = messages
            .iter()
            .map(|message| {
                let role =
                    CString::new(message.role.as_str()).map_err(|_| LlamaError::ChatTemplate {
                        reason: "a message role contains an interior NUL".to_string(),
                    })?;
                let content = CString::new(message.content.as_str()).map_err(|_| {
                    LlamaError::ChatTemplate {
                        reason: "a message contains an interior NUL".to_string(),
                    }
                })?;
                Ok((role, content))
            })
            .collect::<Result<_>>()?;
        let chat: Vec<ffi::llama_chat_message> = owned
            .iter()
            .map(|(role, content)| ffi::llama_chat_message {
                role: role.as_ptr(),
                content: content.as_ptr(),
            })
            .collect();

        // The header recommends twice the total message length; the call
        // returns the size it wanted when that is not enough, so a short guess
        // costs one retry rather than a wrong answer.
        let estimate: usize = messages
            .iter()
            .map(|message| message.role.len() + message.content.len())
            .sum::<usize>()
            * 2
            + 256;
        let mut buffer = vec![0u8; estimate];

        let mut needed = self.apply_template(&template, &chat, open_reply, &mut buffer);
        if needed > buffer.len() as i32 {
            buffer.resize(needed as usize, 0);
            needed = self.apply_template(&template, &chat, open_reply, &mut buffer);
        }
        if needed < 0 {
            return Err(LlamaError::ChatTemplate {
                reason: format!(
                    "llama.cpp does not recognize this model's chat template (code {needed}); it \
                     matches templates by shape rather than interpreting them"
                ),
            });
        }

        buffer.truncate(needed as usize);
        String::from_utf8(buffer).map_err(|error| LlamaError::ChatTemplate {
            reason: format!("the rendered conversation is not valid UTF-8: {error}"),
        })
    }

    /// Renders a conversation and tokenizes it, ready to decode.
    ///
    /// Not simply `tokenize(render_chat(..))`, and the difference is not
    /// cosmetic. llama.cpp matches a chat template to a built-in family rather
    /// than interpreting the model's own Jinja, so the rendering reproduces the
    /// turn structure but not the preamble around it. A model whose template
    /// opens with `bos_token` -- and whose tokenizer therefore declares
    /// `add_bos = false`, because the template was meant to handle it -- comes
    /// out of that with no BOS at all.
    ///
    /// The effect is not subtle. Observed on MiniCPM5: without the BOS the
    /// first token the model samples is the end of its own turn, and the reply
    /// is empty. With it, the same prompt answers the question.
    ///
    /// So the rule here is that a chat prompt begins with the model's BOS if it
    /// has one and the rendering did not already produce it. `add_special` is
    /// left off, so exactly one thing decides.
    pub fn tokenize_chat(
        &self,
        messages: &[ChatMessage],
        open_reply: bool,
    ) -> Result<Vec<ffi::llama_token>> {
        let vocab = self.vocab();
        let rendered = self.render_chat(messages, open_reply)?;
        let mut tokens = vocab.tokenize(&rendered, false)?;

        let bos = vocab.bos();
        if bos != ffi::LLAMA_TOKEN_NULL && tokens.first() != Some(&bos) {
            tokens.insert(0, bos);
        }
        Ok(tokens)
    }

    fn apply_template(
        &self,
        template: &CString,
        chat: &[ffi::llama_chat_message],
        open_reply: bool,
        buffer: &mut [u8],
    ) -> i32 {
        unsafe {
            ffi::llama_chat_apply_template(
                template.as_ptr(),
                chat.as_ptr(),
                chat.len(),
                open_reply,
                buffer.as_mut_ptr().cast(),
                buffer.len() as i32,
            )
        }
    }

    pub fn describe(&self) -> String {
        let mut buf = vec![0u8; 256];
        let n =
            unsafe { ffi::llama_model_desc(self.raw.as_ptr(), buf.as_mut_ptr().cast(), buf.len()) };
        buf.truncate(n.max(0) as usize);
        String::from_utf8_lossy(&buf).into_owned()
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { ffi::llama_model_free(self.raw.as_ptr()) }
    }
}

// llama_model is immutable once loaded and is shared across contexts by design
// (§7: multiple contexts of one model, for CFG).
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

/// One turn of a conversation, as a chat template consumes it.
///
/// `role` is the template's vocabulary rather than ours -- "system", "user",
/// "assistant" for every template llama.cpp recognizes -- so it stays a string
/// instead of becoming an enum this crate would have to keep in step with
/// whatever the next template family calls things.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }
}

#[derive(Clone, Copy)]
pub struct Vocab<'m> {
    raw: *const ffi::llama_vocab,
    _model: std::marker::PhantomData<&'m Model>,
}

impl<'m> Vocab<'m> {
    pub fn n_tokens(&self) -> i32 {
        unsafe { ffi::llama_vocab_n_tokens(self.raw) }
    }

    pub fn bos(&self) -> ffi::llama_token {
        unsafe { ffi::llama_vocab_bos(self.raw) }
    }

    pub fn eos(&self) -> ffi::llama_token {
        unsafe { ffi::llama_vocab_eos(self.raw) }
    }

    /// Every token the model treats as ending a generation.
    ///
    /// A scan, because llama.cpp exposes the predicate and not the set. Worth
    /// the pass over the vocabulary: a chat-tuned model typically ends a turn
    /// on something that is neither EOS nor EOT -- `<|im_end|>` and friends --
    /// and a caller that stops only at EOS generates straight through the end
    /// of the reply and keeps going as the user.
    pub fn end_of_generation_tokens(&self) -> Vec<ffi::llama_token> {
        (0..self.n_tokens())
            .filter(|token| unsafe { ffi::llama_vocab_is_eog(self.raw, *token) })
            .collect()
    }

    pub fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<ffi::llama_token>> {
        // Worst case is one token per byte plus room for added specials.
        let limit = text.len() + 8;
        let mut out = vec![0; limit];

        let n = unsafe {
            ffi::llama_tokenize(
                self.raw,
                text.as_ptr().cast(),
                text.len() as i32,
                out.as_mut_ptr(),
                limit as i32,
                add_special,
                /* parse_special */ true,
            )
        };
        if n < 0 {
            return Err(LlamaError::TokenizeOverflow { got: -n, limit });
        }
        out.truncate(n as usize);
        Ok(out)
    }

    /// A token's raw bytes.
    ///
    /// Bytes rather than a `String` because a single token need not be a whole
    /// character: any vocabulary with byte fallback can split a multi-byte
    /// character across two of them, and decoding each in isolation turns the
    /// pieces into replacement characters. [`Detokenizer`] is what puts them
    /// back together.
    pub fn token_to_bytes(&self, token: ffi::llama_token) -> Vec<u8> {
        let mut buf = vec![0u8; 64];
        let mut n = unsafe {
            ffi::llama_token_to_piece(
                self.raw,
                token,
                buf.as_mut_ptr().cast(),
                buf.len() as i32,
                0,
                true,
            )
        };
        if n < 0 {
            // Negative return is the required length; retry once at that size.
            buf.resize((-n) as usize, 0);
            n = unsafe {
                ffi::llama_token_to_piece(
                    self.raw,
                    token,
                    buf.as_mut_ptr().cast(),
                    buf.len() as i32,
                    0,
                    true,
                )
            };
        }
        buf.truncate(n.max(0) as usize);
        buf
    }

    /// A token rendered on its own, with anything undecodable replaced.
    ///
    /// Correct only for a token that is a whole number of characters, which is
    /// why it is a diagnostic convenience rather than the way to render a
    /// generation. Use [`Detokenizer`] for that.
    pub fn token_to_piece(&self, token: ffi::llama_token) -> String {
        String::from_utf8_lossy(&self.token_to_bytes(token)).into_owned()
    }
}

/// Turns a stream of tokens into a stream of text.
///
/// A token is a run of bytes, not a run of characters. Rendering each one
/// separately is wrong for any vocabulary with byte fallback -- a two-token
/// emoji becomes two replacement characters -- so this holds back the bytes of
/// a character that has not arrived in full and emits them once it has.
pub struct Detokenizer<'m> {
    vocab: Vocab<'m>,
    /// Bytes of a character whose remaining bytes are in a token not yet seen.
    pending: Vec<u8>,
}

impl<'m> Detokenizer<'m> {
    pub fn new(vocab: Vocab<'m>) -> Self {
        Self {
            vocab,
            pending: Vec::new(),
        }
    }

    /// Appends a token and returns whatever text is now complete, which may be
    /// empty when the token was the first half of a character.
    pub fn push(&mut self, token: ffi::llama_token) -> String {
        self.pending
            .extend_from_slice(&self.vocab.token_to_bytes(token));

        let mut text = String::new();
        loop {
            let error = match std::str::from_utf8(&self.pending) {
                Ok(all) => {
                    text.push_str(all);
                    self.pending.clear();
                    return text;
                }
                Err(error) => error,
            };

            let valid = error.valid_up_to();
            text.push_str(
                std::str::from_utf8(&self.pending[..valid]).expect("valid_up_to says it is"),
            );

            // `error_len` is how `from_utf8` distinguishes a character that is
            // merely unfinished -- the next token completes it -- from one that
            // is genuinely malformed.
            let Some(malformed) = error.error_len() else {
                self.pending.drain(..valid);
                return text;
            };
            text.push(char::REPLACEMENT_CHARACTER);
            self.pending.drain(..valid + malformed);
        }
    }

    /// Whatever is still held back, rendered lossily.
    ///
    /// Non-empty only when a generation stopped part-way through a character,
    /// which a stop token landing mid-character can do.
    pub fn flush(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        text
    }
}

/// Which positions in a batch should produce logits.
///
/// A row costs a full output projection over the vocabulary, so asking for all
/// of them is meaningfully more expensive than asking for the last -- which is
/// why the ordinary generation step asks for one and only a lookahead branch
/// (section 4.4) asks for many.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputPositions {
    Last,
    All,
}

/// A reusable `llama_batch`, sized once to the context's logical batch limit.
///
/// Owned rather than allocated per decode: the alternative is a handful of
/// mallocs on every token. The C allocation keeps a NULL sentinel one past the
/// end of `seq_id`, which `llama_batch_free` walks, so the pointer array is
/// never touched after construction -- only the payload arrays are refilled.
struct Batch {
    raw: ffi::llama_batch,
    capacity: usize,
}

impl Batch {
    fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "a batch needs room for at least one token");
        Self {
            // One sequence per token: this crate never fans a token out across
            // sequences, it copies whole sequences with `seq_cp` instead.
            raw: unsafe { ffi::llama_batch_init(capacity as i32, 0, 1) },
            capacity,
        }
    }

    /// Loads one contiguous run of tokens belonging to a single sequence.
    ///
    /// `wanted` is asked per position rather than passed as a flag so that a
    /// split prompt can output nothing at all for its leading chunks.
    fn load(
        &mut self,
        seq: ffi::llama_seq_id,
        tokens: &[ffi::llama_token],
        first_position: ffi::llama_pos,
        wanted: impl Fn(usize) -> bool,
    ) {
        assert!(
            tokens.len() <= self.capacity,
            "batch holds {} tokens but was given {}",
            self.capacity,
            tokens.len()
        );

        for (offset, &token) in tokens.iter().enumerate() {
            unsafe {
                *self.raw.token.add(offset) = token;
                *self.raw.pos.add(offset) = first_position + offset as ffi::llama_pos;
                *self.raw.n_seq_id.add(offset) = 1;
                *(*self.raw.seq_id.add(offset)) = seq;
                *self.raw.logits.add(offset) = i8::from(wanted(offset));
            }
        }
        self.raw.n_tokens = tokens.len() as i32;
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        unsafe { ffi::llama_batch_free(self.raw) }
    }
}

pub struct Context<'m> {
    raw: NonNull<ffi::llama_context>,
    n_vocab: usize,
    n_outputs: usize,
    batch: Batch,
    _model: std::marker::PhantomData<&'m Model>,
}

/// How a context is created. Mirrors the subset of `llama_context_params` this
/// crate has a reason to set, so callers are not handed the C struct.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextParams {
    pub n_ctx: u32,

    /// Sequence slots, fixed at creation. Section 6.3 advertises this as
    /// `max_parallel_sequences`, and it bounds the scratch pool -- which is the
    /// mechanism behind section 4.4's "lookahead depth is static".
    pub n_seq_max: u32,

    /// Largest batch a single `llama_decode` will accept. A longer prompt is
    /// split across passes, so this trades peak memory against pass count
    /// rather than capping what can be decoded.
    pub n_batch: u32,
}

impl Default for ContextParams {
    fn default() -> Self {
        Self {
            n_ctx: 4096,
            n_seq_max: 1,
            n_batch: 2048,
        }
    }
}

impl<'m> Context<'m> {
    pub fn new(model: &'m Model, params: ContextParams) -> Result<Self> {
        let ContextParams {
            n_ctx,
            n_seq_max,
            n_batch,
        } = params;

        let mut raw_params = unsafe { ffi::llama_context_default_params() };
        raw_params.n_ctx = n_ctx;
        raw_params.n_seq_max = n_seq_max;
        raw_params.n_batch = n_batch;
        raw_params.no_perf = false;

        let raw = unsafe { ffi::llama_init_from_model(model.raw.as_ptr(), raw_params) };
        let raw = NonNull::new(raw).ok_or(LlamaError::ContextInit { n_ctx, n_seq_max })?;

        let n_batch = unsafe { ffi::llama_n_batch(raw.as_ptr()) };
        Ok(Self {
            raw,
            n_vocab: model.vocab().n_tokens() as usize,
            n_outputs: 0,
            batch: Batch::new(n_batch as usize),
            _model: std::marker::PhantomData,
        })
    }

    pub fn n_ctx(&self) -> u32 {
        unsafe { ffi::llama_n_ctx(self.raw.as_ptr()) }
    }

    pub fn n_vocab(&self) -> usize {
        self.n_vocab
    }

    pub fn n_batch(&self) -> u32 {
        unsafe { ffi::llama_n_batch(self.raw.as_ptr()) }
    }

    /// Sequence slots this context was created with. Fixed at creation, which
    /// is what forces section 4.4's lookahead depth to be static.
    pub fn n_seq_max(&self) -> u32 {
        unsafe { ffi::llama_n_seq_max(self.raw.as_ptr()) }
    }

    /// Appends `tokens` to `seq` starting at `first_position` and runs the
    /// forward pass over them, returning how many rows of logits it produced.
    ///
    /// Positions and sequence ids are supplied explicitly rather than left to
    /// llama.cpp to track, because this crate manages several sequences at once
    /// and the automatic tracking assumes one.
    ///
    /// A run longer than the context's logical batch limit is split. For
    /// [`OutputPositions::Last`] that is transparent -- only the final chunk
    /// asks for a row. For [`OutputPositions::All`] it is refused instead: a
    /// later chunk would invalidate the rows an earlier one produced, and
    /// silently returning some of them is worse than not running.
    pub fn decode(
        &mut self,
        seq: ffi::llama_seq_id,
        tokens: &[ffi::llama_token],
        first_position: ffi::llama_pos,
        outputs: OutputPositions,
    ) -> Result<usize> {
        if tokens.is_empty() {
            return Err(LlamaError::EmptyBatch);
        }
        let limit = self.batch.capacity;
        if outputs == OutputPositions::All && tokens.len() > limit {
            return Err(LlamaError::BatchTooLarge {
                got: tokens.len(),
                limit,
            });
        }

        let last = tokens.len() - 1;
        for (start, chunk) in tokens
            .chunks(limit)
            .enumerate()
            .map(|(n, c)| (n * limit, c))
        {
            self.batch.load(
                seq,
                chunk,
                first_position + start as ffi::llama_pos,
                |offset| match outputs {
                    OutputPositions::All => true,
                    OutputPositions::Last => start + offset == last,
                },
            );

            let code = unsafe { ffi::llama_decode(self.raw.as_ptr(), self.batch.raw) };
            if code != 0 {
                // Rows from any earlier chunk are gone either way, so there is
                // nothing partial for the caller to salvage.
                self.n_outputs = 0;
                return Err(LlamaError::Decode {
                    code,
                    n_tokens: chunk.len(),
                });
            }
        }

        self.n_outputs = match outputs {
            OutputPositions::Last => 1,
            OutputPositions::All => tokens.len(),
        };
        Ok(self.n_outputs)
    }

    /// How many rows the last [`decode`](Self::decode) produced.
    pub fn n_outputs(&self) -> usize {
        self.n_outputs
    }

    /// Logits for the `i`th output of the last decode. Uses `_ith` rather than
    /// `llama_get_logits`, which upstream has marked for deprecation.
    pub fn logits_ith(&self, i: i32) -> Result<&[f32]> {
        let ptr = unsafe { ffi::llama_get_logits_ith(self.raw.as_ptr(), i) };
        if ptr.is_null() {
            return Err(LlamaError::NoLogits {
                index: i,
                n_outputs: self.n_outputs,
            });
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr, self.n_vocab) })
    }

    // ------------------------------------------------------------- sequences

    /// The KV memory behind this context. Fetched per call rather than cached:
    /// it is a handle into the context, and keeping one alive alongside a
    /// `&mut` to the context is the kind of aliasing that is fine until it is
    /// not.
    fn memory(&self) -> ffi::llama_memory_t {
        unsafe { ffi::llama_get_memory(self.raw.as_ptr()) }
    }

    /// How many tokens `seq` holds.
    ///
    /// Read from the memory rather than from a counter of our own, so there is
    /// nothing to drift: the executor asserts this against what it committed on
    /// every iteration, and a mirrored count would only ever agree with itself.
    pub fn sequence_length(&self, seq: ffi::llama_seq_id) -> usize {
        // -1 means empty, and every position in [pos_min, pos_max] is present.
        let max = unsafe { ffi::llama_memory_seq_pos_max(self.memory(), seq) };
        (max + 1).max(0) as usize
    }

    /// Copies every token of `from` into `to`.
    pub fn copy_sequence(&mut self, from: ffi::llama_seq_id, to: ffi::llama_seq_id) {
        unsafe { ffi::llama_memory_seq_cp(self.memory(), from, to, -1, -1) }
    }

    /// Drops everything in `seq` from `position` onward.
    ///
    /// Returns false where the memory cannot remove a *partial* sequence, which
    /// is the recurrent-architecture case section 4.4 flags: removing a whole
    /// sequence always works, removing its tail does not.
    pub fn truncate_sequence(&mut self, seq: ffi::llama_seq_id, position: usize) -> bool {
        unsafe { ffi::llama_memory_seq_rm(self.memory(), seq, position as ffi::llama_pos, -1) }
    }

    /// Empties `seq` entirely, which no memory refuses.
    pub fn clear_sequence(&mut self, seq: ffi::llama_seq_id) {
        unsafe { ffi::llama_memory_seq_rm(self.memory(), seq, -1, -1) };
    }
}

impl Drop for Context<'_> {
    fn drop(&mut self) {
        unsafe { ffi::llama_free(self.raw.as_ptr()) }
    }
}
