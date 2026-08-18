//! Safe wrapper over the vendored, commit-pinned llama.cpp.
//!
//! Scope note: this crate owns the decode loop. It does **not** build a
//! `llama_sampler_chain`. The graph executor is the only thing that turns
//! logits into tokens, which is why §9's "users double-apply sampling" risk
//! does not arise here — there is no second sampler to double-apply.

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

use std::{ffi::CString, path::Path, ptr::NonNull, sync::Once};

pub use error::{LlamaError, Result};

/// llama.cpp's global init is process-wide and not idempotent.
fn ensure_backend() {
    static INIT: Once = Once::new();
    INIT.call_once(|| unsafe { ffi::llama_backend_init() });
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

    pub fn token_to_piece(&self, token: ffi::llama_token) -> String {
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
        String::from_utf8_lossy(&buf).into_owned()
    }
}

pub struct Context<'m> {
    raw: NonNull<ffi::llama_context>,
    n_vocab: usize,
    n_outputs: usize,
    _model: std::marker::PhantomData<&'m Model>,
}

impl<'m> Context<'m> {
    /// `n_seq_max` is fixed at creation and is what §6.3 advertises as
    /// `max_parallel_sequences`. It bounds the scratch-sequence pool, which is
    /// the mechanism behind §4.4's "depth is static".
    pub fn new(model: &'m Model, n_ctx: u32, n_seq_max: u32) -> Result<Self> {
        let mut params = unsafe { ffi::llama_context_default_params() };
        params.n_ctx = n_ctx;
        params.n_seq_max = n_seq_max;
        params.no_perf = false;

        let raw = unsafe { ffi::llama_init_from_model(model.raw.as_ptr(), params) };
        let raw = NonNull::new(raw).ok_or(LlamaError::ContextInit { n_ctx, n_seq_max })?;

        Ok(Self {
            raw,
            n_vocab: model.vocab().n_tokens() as usize,
            n_outputs: 0,
            _model: std::marker::PhantomData,
        })
    }

    pub fn n_ctx(&self) -> u32 {
        unsafe { ffi::llama_n_ctx(self.raw.as_ptr()) }
    }

    pub fn n_vocab(&self) -> usize {
        self.n_vocab
    }

    /// Decodes a contiguous run of tokens, producing logits for the final
    /// position only. Step 8 replaces this with an explicit `llama_batch` that
    /// sets per-position output flags, which is what `Decode` (§4.3) needs to
    /// return one distribution per position from a single pass.
    pub fn decode(&mut self, tokens: &mut [ffi::llama_token]) -> Result<()> {
        let batch = unsafe { ffi::llama_batch_get_one(tokens.as_mut_ptr(), tokens.len() as i32) };
        let code = unsafe { ffi::llama_decode(self.raw.as_ptr(), batch) };
        if code != 0 {
            return Err(LlamaError::Decode {
                code,
                n_tokens: tokens.len(),
            });
        }
        self.n_outputs = 1;
        Ok(())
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
}

impl Drop for Context<'_> {
    fn drop(&mut self) {
        unsafe { ffi::llama_free(self.raw.as_ptr()) }
    }
}
