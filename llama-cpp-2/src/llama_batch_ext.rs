//! Safe wrapper around `llama_batch_ext`, the batch [`LlamaContext::process`] takes.
//!
//! llama.cpp v1.1.0 deprecates `llama_batch`, `llama_decode` and `llama_encode` for this batch and
//! `llama_process`. Its own `llama_decode` copies a `llama_batch` into a fresh `llama_batch_ext` and
//! runs the same `llama_context::decode`, so a batch built here with the same tokens, positions,
//! sequence and outputs is processed exactly as the old call processed it.
//!
//! What llama.cpp would refuse late, or assert on, is refused here first:
//! - as a [`BatchExtError`]: a position below zero or at or past the context's `n_ctx`, a token
//!   outside the vocabulary, a sequence the context doesn't have, an index the batch doesn't hold
//!   and a token past the batch's capacity (the context's `n_batch`, which llama.cpp asserts on);
//! - as a [`crate::ProcessError`], by [`LlamaContext::process`]: an empty batch and a non-causal
//!   decode over `n_ubatch` (both asserted on), and a batch made for another context.
//!
//! A batch is processed only by the context it was made for, matched by the context's never-reused
//! id ([`LlamaContext::id`]), never by its address: the batch keeps that context's memory pointer,
//! which llama.cpp reads on every process, so a batch whose context was dropped can never be
//! processed, even by a new context allocated at the same address.

use std::marker::PhantomData;
use std::ptr::NonNull;

use llama_cpp_sys_2::{llama_pos, llama_seq_id};

use crate::context::LlamaContext;
use crate::model::LlamaModel;
use crate::token::LlamaToken;

/// Why a token, a position or an output flag was refused. Carries numbers only.
#[derive(thiserror::Error, Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchExtError {
    /// The batch already holds its capacity, the context's `n_batch`.
    #[error("the batch is full at {0} tokens")]
    Full(usize),
    /// The position is below zero, or at or past the context's `n_ctx`.
    #[error("position {0} is outside the context")]
    Position(llama_pos),
    /// The token id is outside the vocabulary.
    #[error("token {0} is outside the vocabulary")]
    Token(i32),
    /// The sequence id is below zero, or at or past the context's `n_seq_max`.
    #[error("sequence {0} is outside the context")]
    Sequence(llama_seq_id),
    /// The batch holds no entry at this index.
    #[error("the batch holds no entry {0}")]
    Index(usize),
    /// llama.cpp refused the batch (a null batch at init, or a code this wrapper doesn't know).
    #[error("llama.cpp refused the batch ({0})")]
    Refused(i32),
}

/// A safe `llama_batch_ext`: made for one context, sized to its `n_batch`, freed on drop.
///
/// Every entry is added with its position ([`Self::add_token`]); its output is off until
/// [`Self::set_output_logits`] or [`Self::set_output_embd`] turns it on.
#[derive(Debug)]
pub struct LlamaBatchExt<'a> {
    batch: NonNull<llama_cpp_sys_2::llama_batch_ext>,
    /// The id of the context it was made for ([`LlamaContext::id`]): [`LlamaContext::process`]
    /// refuses any other.
    context: u64,
    n_ctx: u32,
    n_vocab: i32,
    n_seq_max: u32,
    capacity: usize,
    /// Whether each held entry's output is on.
    outputs: Vec<bool>,
    model: PhantomData<&'a LlamaModel>,
}

// SAFETY: the batch is host memory owned by this value, touched only through `&mut self` (and
// `process`, which takes it by `&mut`). It holds its context's memory pointer, which llama.cpp
// reads only inside `process`, and `process` runs it only on the context whose id it holds, which
// is then live: a dropped context's id matches no other.
unsafe impl Send for LlamaBatchExt<'_> {}

impl<'a> LlamaBatchExt<'a> {
    /// A new, empty batch for `context`, sized to its `n_batch`. `None` if llama.cpp returns none.
    #[must_use]
    pub fn new(context: &LlamaContext<'a>) -> Option<Self> {
        // SAFETY: the context is live; `llama_batch_ext_init` reads its parameters and model and
        // keeps its memory pointer, which `process` only ever uses with this same context.
        let raw = unsafe { llama_cpp_sys_2::llama_batch_ext_init(context.synchronizable_ptr()) };
        let batch = NonNull::new(raw)?;
        let model = context.model_ptr();
        // SAFETY: the context and its model are live.
        let n_vocab = unsafe {
            llama_cpp_sys_2::llama_vocab_n_tokens(llama_cpp_sys_2::llama_model_get_vocab(model))
        };
        let capacity = usize::try_from(context.n_batch()).unwrap_or(0);
        Some(LlamaBatchExt {
            batch,
            context: context.id(),
            n_ctx: context.n_ctx(),
            n_vocab,
            // SAFETY: the context is live.
            n_seq_max: unsafe { llama_cpp_sys_2::llama_n_seq_max(context.context.as_ptr()) },
            capacity,
            outputs: Vec::with_capacity(capacity),
            model: PhantomData,
        })
    }

    /// The most tokens the batch takes: the context's `n_batch`.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The tokens the batch holds.
    #[must_use]
    pub fn n_tokens(&self) -> usize {
        self.outputs.len()
    }

    /// The held tokens whose output is on.
    #[must_use]
    pub fn n_outputs(&self) -> usize {
        self.outputs.iter().filter(|on| **on).count()
    }

    /// Empties the batch (`llama_batch_ext_clear`). Its memory is kept for the next use.
    pub fn clear(&mut self) {
        // SAFETY: the batch is live and ours.
        unsafe { llama_cpp_sys_2::llama_batch_ext_clear(self.batch.as_ptr()) };
        self.outputs.clear();
    }

    /// Adds `token` at `pos` in sequence `seq_id`, its output off (`llama_batch_ext_add_token`,
    /// then `llama_batch_ext_set_pos`), and returns its index.
    ///
    /// # Errors
    ///
    /// Refused before llama.cpp sees it: a position below zero or at or past `n_ctx`, a token
    /// outside the vocabulary, a sequence outside `n_seq_max`, or a full batch. A refused token is
    /// not held. Should llama.cpp still refuse it ([`BatchExtError::Refused`]), after it may have
    /// taken the entry, the batch is emptied on both sides, so it never holds a refused token.
    pub fn add_token(
        &mut self,
        token: LlamaToken,
        pos: llama_pos,
        seq_id: llama_seq_id,
    ) -> Result<usize, BatchExtError> {
        if pos < 0 || u32::try_from(pos).map_or(true, |p| p >= self.n_ctx) {
            return Err(BatchExtError::Position(pos));
        }
        if token.0 < 0 || token.0 >= self.n_vocab {
            return Err(BatchExtError::Token(token.0));
        }
        if seq_id < 0 || u32::try_from(seq_id).map_or(true, |s| s >= self.n_seq_max) {
            return Err(BatchExtError::Sequence(seq_id));
        }
        if self.outputs.len() >= self.capacity {
            return Err(BatchExtError::Full(self.capacity));
        }
        // SAFETY: the batch is live and ours; every argument was checked above.
        let idx = unsafe {
            llama_cpp_sys_2::llama_batch_ext_add_token(self.batch.as_ptr(), seq_id, token.0)
        };
        let Ok(index) = usize::try_from(idx) else {
            return Err(self.refused(idx));
        };
        if index != self.outputs.len() {
            return Err(self.refused(idx));
        }
        self.outputs.push(false);
        let at = [pos];
        // SAFETY: `idx` is the entry just added, and `at` holds the one position a token entry
        // reads.
        if !unsafe {
            llama_cpp_sys_2::llama_batch_ext_set_pos(self.batch.as_ptr(), idx, at.as_ptr())
        } {
            return Err(self.refused(idx));
        }
        Ok(index)
    }

    /// Turns the logits of entry `idx` on or off (`llama_batch_ext_set_output_logits`).
    ///
    /// # Errors
    ///
    /// [`BatchExtError::Index`] if the batch holds no entry `idx`.
    pub fn set_output_logits(&mut self, idx: usize, on: bool) -> Result<(), BatchExtError> {
        // SAFETY: the batch is live and ours, and `idx` is held (checked by `set_output`).
        self.set_output(idx, on, |batch, i, on| unsafe {
            llama_cpp_sys_2::llama_batch_ext_set_output_logits(batch, i, on)
        })
    }

    /// Turns the embedding output of entry `idx` on or off (`llama_batch_ext_set_output_embd`).
    ///
    /// # Errors
    ///
    /// [`BatchExtError::Index`] if the batch holds no entry `idx`.
    pub fn set_output_embd(&mut self, idx: usize, on: bool) -> Result<(), BatchExtError> {
        // SAFETY: as `set_output_logits`.
        self.set_output(idx, on, |batch, i, on| unsafe {
            llama_cpp_sys_2::llama_batch_ext_set_output_embd(batch, i, on)
        })
    }

    fn set_output(
        &mut self,
        idx: usize,
        on: bool,
        set: impl Fn(*mut llama_cpp_sys_2::llama_batch_ext, i32, bool) -> bool,
    ) -> Result<(), BatchExtError> {
        let Some(slot) = self.outputs.get_mut(idx) else {
            return Err(BatchExtError::Index(idx));
        };
        let i = i32::try_from(idx).map_err(|_| BatchExtError::Index(idx))?;
        if !set(self.batch.as_ptr(), i, on) {
            return Err(BatchExtError::Refused(i));
        }
        *slot = on;
        Ok(())
    }

    /// llama.cpp refused an entry it may already have taken (`llama_batch_ext_add_token` pushes
    /// before it checks the id): empties the batch on both sides and returns the refusal.
    pub(crate) fn refused(&mut self, code: i32) -> BatchExtError {
        self.clear();
        BatchExtError::Refused(code)
    }

    /// Whether this batch was made for the context with id `context`.
    pub(crate) fn is_for(&self, context: u64) -> bool {
        self.context == context
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut llama_cpp_sys_2::llama_batch_ext {
        self.batch.as_ptr()
    }
}

impl Drop for LlamaBatchExt<'_> {
    fn drop(&mut self) {
        // SAFETY: the batch is ours, made by `llama_batch_ext_init`, and freed once.
        unsafe { llama_cpp_sys_2::llama_batch_ext_free(self.batch.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    //! The model tests need a causal GGUF at `LLAMA_CPP_TEST_MODEL` and are ignored without one:
    //! `LLAMA_CPP_TEST_MODEL=… cargo test -p llama-cpp-2 --no-default-features --features metal -- --ignored`.

    use super::*;
    use crate::context::params::LlamaContextParams;
    use crate::context::ProcessType;
    use crate::model::params::LlamaModelParams;
    use crate::model::LlamaModel;
    use crate::ProcessError;
    use std::num::NonZeroU32;

    const N_CTX: u32 = 64;

    fn model() -> LlamaModel {
        let path = std::env::var_os("LLAMA_CPP_TEST_MODEL")
            .expect("LLAMA_CPP_TEST_MODEL names a causal GGUF");
        let params = LlamaModelParams::default().with_n_gpu_layers(1000);
        LlamaModel::load_from_file(crate::llama_backend::shared(), path, &params)
            .expect("the test model loads")
    }

    fn params() -> LlamaContextParams {
        LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(N_CTX))
            .with_n_batch(N_CTX)
            .with_n_ubatch(N_CTX)
            .with_n_seq_max(1)
    }

    /// The first `n` token ids of the vocabulary that are not control tokens.
    fn tokens(model: &LlamaModel, n: usize) -> Vec<LlamaToken> {
        let vocab = model.vocab();
        (0..vocab.n_tokens())
            .map(LlamaToken)
            .filter(|t| !vocab.is_control(*t))
            .skip(100)
            .take(n)
            .collect()
    }

    /// A batch of N tokens processes, with logits on its last row alone, and they are bit for bit
    /// the logits the deprecated `llama_batch` path gives for the same tokens.
    #[test]
    #[ignore = "needs LLAMA_CPP_TEST_MODEL"]
    fn a_batch_of_n_tokens_processes_with_logits_on_the_last_row_alone() {
        let model = model();
        let tokens = tokens(&model, 8);
        let mut ctx = model
            .new_context(crate::llama_backend::shared(), params())
            .expect("a context");
        let mut batch = LlamaBatchExt::new(&ctx).expect("a batch");
        assert_eq!(batch.capacity(), N_CTX as usize);
        let last = tokens.len() - 1;
        for (i, token) in tokens.iter().enumerate() {
            let idx = batch.add_token(*token, i as i32, 0).expect("added");
            assert_eq!(idx, i);
            batch.set_output_logits(idx, i == last).expect("its output");
        }
        assert_eq!(batch.n_tokens(), tokens.len());
        assert_eq!(batch.n_outputs(), 1);
        ctx.process(ProcessType::Decode, &mut batch)
            .expect("processed");
        let ext: Vec<u32> = ctx
            .get_logits_ith(last as i32)
            .iter()
            .map(|x| x.to_bits())
            .collect();
        let tail: Vec<u32> = ctx.get_logits_ith(-1).iter().map(|x| x.to_bits()).collect();
        assert_eq!(ext, tail, "the last row is the one output row");
        for row in 0..last {
            // The raw call: the wrapper's `get_logits_ith` panics on the null a row without
            // output gives (llama.cpp is built `RelWithDebInfo`/`Release`, so it returns null
            // rather than aborting).
            // SAFETY: the context is live and processed a batch of `tokens.len()` rows.
            let logits = unsafe {
                llama_cpp_sys_2::llama_get_logits_ith(ctx.context.as_ptr().cast_mut(), row as i32)
            };
            assert!(logits.is_null(), "row {row} has no logits");
        }

        ctx.clear_kv_cache();
        #[allow(deprecated)]
        let mut old = crate::llama_batch::LlamaBatch::new(N_CTX as usize, 1);
        for (i, token) in tokens.iter().enumerate() {
            old.add(*token, i as i32, &[0], i == last).expect("added");
        }
        #[allow(deprecated)]
        ctx.decode(&mut old).expect("decoded");
        let legacy: Vec<u32> = ctx
            .get_logits_ith(last as i32)
            .iter()
            .map(|x| x.to_bits())
            .collect();
        assert_eq!(
            ext, legacy,
            "llama_process gives llama_decode's logits, bit for bit"
        );
    }

    /// `clear` empties the batch, and an empty batch is refused before llama.cpp sees it.
    #[test]
    #[ignore = "needs LLAMA_CPP_TEST_MODEL"]
    fn clear_empties_the_batch() {
        let model = model();
        let tokens = tokens(&model, 3);
        let mut ctx = model
            .new_context(crate::llama_backend::shared(), params())
            .expect("a context");
        let mut batch = LlamaBatchExt::new(&ctx).expect("a batch");
        for (i, token) in tokens.iter().enumerate() {
            let idx = batch.add_token(*token, i as i32, 0).expect("added");
            batch.set_output_embd(idx, true).expect("its output");
        }
        assert_eq!((batch.n_tokens(), batch.n_outputs()), (3, 3));
        batch.clear();
        assert_eq!((batch.n_tokens(), batch.n_outputs()), (0, 0));
        assert_eq!(
            ctx.process(ProcessType::Decode, &mut batch),
            Err(ProcessError::Empty)
        );
        assert_eq!(
            batch.add_token(tokens[0], 0, 0),
            Ok(0),
            "the first index again"
        );
    }

    /// A position at or past `n_ctx`, or below zero, is refused, never passed on to an assert;
    /// so is a token past the batch's capacity, an index it doesn't hold, a token outside the
    /// vocabulary and a sequence the context doesn't have.
    #[test]
    #[ignore = "needs LLAMA_CPP_TEST_MODEL"]
    fn a_position_at_or_past_n_ctx_is_refused_not_asserted() {
        let model = model();
        let token = tokens(&model, 1)[0];
        let ctx = model
            .new_context(crate::llama_backend::shared(), params())
            .expect("a context");
        let mut batch = LlamaBatchExt::new(&ctx).expect("a batch");
        // llama.cpp pads `n_ctx` up, so the bound is the context's own.
        let n_ctx = i32::try_from(ctx.n_ctx()).expect("n_ctx");
        assert!(n_ctx >= N_CTX as i32);
        assert_eq!(
            batch.add_token(token, n_ctx, 0),
            Err(BatchExtError::Position(n_ctx))
        );
        assert_eq!(
            batch.add_token(token, n_ctx + 1, 0),
            Err(BatchExtError::Position(n_ctx + 1))
        );
        assert_eq!(
            batch.add_token(token, -1, 0),
            Err(BatchExtError::Position(-1))
        );
        assert_eq!(batch.n_tokens(), 0, "a refused token is not held");
        assert_eq!(batch.add_token(token, n_ctx - 1, 0), Ok(0));
        assert_eq!(
            batch.set_output_logits(1, true),
            Err(BatchExtError::Index(1))
        );
        assert_eq!(
            batch.add_token(LlamaToken(-1), 0, 0),
            Err(BatchExtError::Token(-1))
        );
        assert_eq!(
            batch.add_token(LlamaToken(model.vocab().n_tokens()), 0, 0),
            Err(BatchExtError::Token(model.vocab().n_tokens()))
        );
        assert_eq!(
            batch.add_token(token, 0, 1),
            Err(BatchExtError::Sequence(1))
        );
        assert_eq!(batch.n_tokens(), 1);
        for pos in 1..N_CTX as i32 {
            batch.add_token(token, pos, 0).expect("within capacity");
        }
        assert_eq!(
            batch.add_token(token, 0, 0),
            Err(BatchExtError::Full(N_CTX as usize))
        );
    }

    /// A batch is processed only by the context it was made for.
    #[test]
    #[ignore = "needs LLAMA_CPP_TEST_MODEL"]
    fn a_batch_is_processed_only_by_its_own_context() {
        let model = model();
        let token = tokens(&model, 1)[0];
        let ours = model
            .new_context(crate::llama_backend::shared(), params())
            .expect("a context");
        let mut other = model
            .new_context(crate::llama_backend::shared(), params())
            .expect("another");
        let mut batch = LlamaBatchExt::new(&ours).expect("a batch");
        batch.add_token(token, 0, 0).expect("added");
        assert_eq!(
            other.process(ProcessType::Decode, &mut batch),
            Err(ProcessError::OtherContext)
        );
    }

    /// A context's id is never reused, though its address may be.
    #[test]
    #[ignore = "needs LLAMA_CPP_TEST_MODEL"]
    fn a_new_context_never_takes_a_dropped_ones_id() {
        let model = model();
        let first = model
            .new_context(crate::llama_backend::shared(), params())
            .expect("a context");
        let id = first.id();
        drop(first);
        let second = model
            .new_context(crate::llama_backend::shared(), params())
            .expect("another");
        assert_ne!(second.id(), id);
    }

    /// A batch made for a context that was dropped is refused by a new one, wherever the new one
    /// lands: the batch holds the old context's memory pointer, so processing it would read freed
    /// memory.
    #[test]
    #[ignore = "needs LLAMA_CPP_TEST_MODEL"]
    fn a_batch_for_a_dropped_context_is_refused_by_a_new_one() {
        let model = model();
        let token = tokens(&model, 1)[0];
        let first = model
            .new_context(crate::llama_backend::shared(), params())
            .expect("a context");
        let mut batch = LlamaBatchExt::new(&first).expect("a batch");
        drop(first);
        let mut second = model
            .new_context(crate::llama_backend::shared(), params())
            .expect("another");
        batch.add_token(token, 0, 0).expect("added");
        assert_eq!(
            second.process(ProcessType::Decode, &mut batch),
            Err(ProcessError::OtherContext)
        );
    }

    /// llama.cpp asserts that a non-causal decode fits one micro-batch
    /// (`llama-context.cpp:2236`): such a batch is refused before llama.cpp sees it, and the same
    /// batch on causal attention is processed.
    #[test]
    #[ignore = "needs LLAMA_CPP_TEST_MODEL"]
    fn a_non_causal_batch_over_n_ubatch_is_refused_not_asserted() {
        let model = model();
        let params = params().with_n_ubatch(N_CTX / 2);
        let mut ctx = model
            .new_context(crate::llama_backend::shared(), params)
            .expect("a context");
        let n_ubatch = ctx.n_ubatch() as usize;
        assert!(
            n_ubatch < ctx.n_batch() as usize,
            "a micro-batch under the batch"
        );
        let tokens = tokens(&model, n_ubatch + 1);
        let mut batch = LlamaBatchExt::new(&ctx).expect("a batch");
        for (i, token) in tokens.iter().enumerate() {
            let idx = batch.add_token(*token, i as i32, 0).expect("added");
            batch
                .set_output_logits(idx, i + 1 == tokens.len())
                .expect("its output");
        }
        // SAFETY: the context is live.
        unsafe { llama_cpp_sys_2::llama_set_causal_attn(ctx.context.as_mut_ptr(), false) };
        assert_eq!(
            ctx.process(ProcessType::Decode, &mut batch),
            Err(ProcessError::OverMicroBatch {
                n_tokens: n_ubatch + 1,
                n_ubatch
            })
        );
        // SAFETY: as above.
        unsafe { llama_cpp_sys_2::llama_set_causal_attn(ctx.context.as_mut_ptr(), true) };
        assert_eq!(ctx.process(ProcessType::Decode, &mut batch), Ok(()));
    }

    /// A refusal from llama.cpp's side releases the batch's entries on both sides, so the batch is
    /// empty and consistent again, never left holding an entry its caller was told was refused.
    #[test]
    #[ignore = "needs LLAMA_CPP_TEST_MODEL"]
    fn a_refusal_from_llama_cpp_releases_the_batch() {
        let model = model();
        let tokens = tokens(&model, 2);
        let ctx = model
            .new_context(crate::llama_backend::shared(), params())
            .expect("a context");
        let mut batch = LlamaBatchExt::new(&ctx).expect("a batch");
        batch.add_token(tokens[0], 0, 0).expect("added");
        batch.add_token(tokens[1], 1, 0).expect("added");
        assert_eq!(batch.refused(-2), BatchExtError::Refused(-2));
        assert_eq!(batch.n_tokens(), 0);
        assert_eq!(
            batch.add_token(tokens[0], 0, 0),
            Ok(0),
            "llama.cpp's side is empty too"
        );
    }
}
