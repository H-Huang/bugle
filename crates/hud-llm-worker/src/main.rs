//! Isolated `llama.cpp` inference worker (`bugle-llm`) for Bugle.
//!
//! Runs as a short-lived / idle-evicted child process communicating over newline-delimited
//! JSON on stdin/stdout so:
//! 1. `llama.cpp` (`ggml` + Metal) never conflicts with `whisper-rs`'s bundled `ggml` in the
//!    desktop binary.
//! 2. Exiting the worker on idle guarantees **0 MB** resident GPU/RAM overhead.
//! 3. Desktop crate rebuilds never recompile C++ `llama.cpp`.

use std::io::{self, BufRead, BufWriter, Write};
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Context, Result};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::session::{LlamaStateSeqFlags, SeqState};
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token::LlamaToken;
use serde::{Deserialize, Serialize};

const DEFAULT_N_CTX: u32 = 8192;
const MIN_N_CTX: u32 = 1024;
const MAX_N_CTX: u32 = 16384;
const DEFAULT_N_BATCH: u32 = 512;
const DEFAULT_N_UBATCH: u32 = 256;
const SPECULATIVE_PREFILL_CHUNK_TOKENS: usize = 256;
const FAST_SAMPLER_PREFILTER_K: usize = 64;
const PENALTY_LAST_N: usize = 64;
const PENALTY_REPEAT: f32 = 1.05;
const PENALTY_PRESENCE: f32 = 0.35;
const TOP_K_LIMIT: usize = 20;
const TOP_P_LIMIT: f32 = 0.85;
const MIN_P_LIMIT: f32 = 0.05;
const MIN_CACHEABLE_PREFIX_TOKENS: usize = 32;
const MIN_CONTEXT_CHECKPOINT_DELTA_TOKENS: usize = 128;
const MAX_PREFIX_CACHE_ENTRIES: usize = 4;
const MAX_PREFIX_CACHE_BYTES: usize = 256 * 1024 * 1024;
const USER_REQUEST_MARKER: &str = "\n\n[User Request]\n";

#[derive(Debug, Deserialize)]
#[serde(tag = "cmd", rename_all = "camelCase")]
enum WorkerCommand {
    Load {
        #[serde(rename = "modelPath")]
        model_path: String,
        #[serde(rename = "nCtx")]
        n_ctx: Option<u32>,
    },
    Prefill {
        id: u64,
        #[serde(rename = "modelPath")]
        model_path: String,
        prefix: String,
        #[serde(rename = "nCtx")]
        n_ctx: Option<u32>,
    },
    Generate {
        id: u64,
        #[serde(rename = "modelPath")]
        model_path: String,
        prompt: String,
        #[serde(default = "default_temperature")]
        temperature: f32,
        #[serde(rename = "maxTokens", default = "default_max_tokens")]
        max_tokens: u32,
        #[serde(rename = "nCtx")]
        n_ctx: Option<u32>,
    },
    Cancel {
        id: u64,
    },
    Unload,
    Quit,
}

fn default_temperature() -> f32 {
    0.2
}

fn default_max_tokens() -> u32 {
    384
}

#[derive(Debug, Serialize)]
#[serde(tag = "event", rename_all = "camelCase")]
enum WorkerEvent<'a> {
    Ready {
        #[serde(rename = "gpuOffload")]
        gpu_offload: bool,
    },
    Loaded {
        #[serde(rename = "modelPath")]
        model_path: &'a str,
        #[serde(rename = "nCtx")]
        n_ctx: u32,
        #[serde(rename = "loadMs")]
        load_ms: u64,
    },
    Prefilled {
        id: u64,
        tokens: u32,
        #[serde(rename = "cachedTokens")]
        cached_tokens: u32,
        #[serde(rename = "elapsedMs")]
        elapsed_ms: u64,
        cancelled: bool,
    },
    Delta {
        id: u64,
        text: &'a str,
    },
    Done {
        id: u64,
        text: &'a str,
        tokens: u32,
        #[serde(rename = "promptTokens")]
        prompt_tokens: u32,
        #[serde(rename = "ttftMs")]
        ttft_ms: u64,
        #[serde(rename = "elapsedMs")]
        elapsed_ms: u64,
        cancelled: bool,
    },
    Unloaded,
    Error {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<u64>,
        message: &'a str,
    },
}

struct ControlState {
    cancelled_id: AtomicU64,
    latest_command_seq: AtomicU64,
    shutdown: AtomicBool,
}

impl ControlState {
    fn new() -> Self {
        Self {
            cancelled_id: AtomicU64::new(0),
            latest_command_seq: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
        }
    }

    fn is_cancelled(&self, id: u64) -> bool {
        self.shutdown.load(Ordering::Relaxed)
            || (id != 0 && self.cancelled_id.load(Ordering::Relaxed) == id)
    }

    fn is_prefill_cancelled(&self, id: u64, seq: u64) -> bool {
        self.is_cancelled(id) || self.latest_command_seq.load(Ordering::Acquire) > seq
    }

    /// Clears a stale `cancelled_id` left over from a *different* earlier request without
    /// erasing a valid `Cancel` that raced ahead of the incoming `incoming_id`.
    fn clear_stale_cancel(&self, incoming_id: u64) {
        let prev = self.cancelled_id.load(Ordering::Acquire);
        if prev != 0 && prev != incoming_id {
            let _ = self.cancelled_id.compare_exchange(
                prev,
                0,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
        }
    }
}

struct QueuedCommand {
    seq: u64,
    cmd: WorkerCommand,
}

struct EventWriter {
    out: BufWriter<io::Stdout>,
}

impl EventWriter {
    fn new() -> Self {
        Self {
            out: BufWriter::new(io::stdout()),
        }
    }

    fn send(&mut self, event: &WorkerEvent<'_>) -> Result<()> {
        serde_json::to_writer(&mut self.out, event)?;
        self.out.write_all(b"\n")?;
        self.out.flush()?;
        Ok(())
    }
}

enum ModelLoopExit {
    Reload(QueuedCommand),
    Unloaded,
    Quit,
}

fn clamp_n_ctx(requested: Option<u32>) -> u32 {
    requested
        .unwrap_or(DEFAULT_N_CTX)
        .clamp(MIN_N_CTX, MAX_N_CTX)
}

fn effective_target_ctx(requested: Option<u32>, model_n_ctx_train: u32) -> u32 {
    clamp_n_ctx(requested).min(model_n_ctx_train.max(MIN_N_CTX))
}

fn needs_ctx_reload(requested: Option<u32>, effective_n_ctx: u32, model_n_ctx_train: u32) -> bool {
    effective_target_ctx(requested, model_n_ctx_train) > effective_n_ctx
}

fn preferred_decode_threads(gpu_offload: bool) -> i32 {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    if gpu_offload {
        // When all transformer layers run on Metal/GPU, CPU decode only executes a single-token
        // embedding lookup (`GET_ROWS` on ~10 KB). Keeping `n_threads = 1` on macOS eliminates
        // multi-thread wakeup jitter per token while Metal executes the full layer graph.
        #[cfg(target_os = "macos")]
        return 1;
        #[cfg(not(target_os = "macos"))]
        return cpus.clamp(2, 4) as i32;
    }
    (cpus / 2).clamp(2, 8) as i32
}

fn preferred_batch_threads() -> i32 {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    #[cfg(target_os = "macos")]
    let target = cpus.clamp(4, 8);
    #[cfg(not(target_os = "macos"))]
    let target = (cpus / 2).clamp(2, 8);
    target as i32
}

fn extract_valid_utf8_prefix(buf: &mut Vec<u8>) -> String {
    let mut out = String::new();
    loop {
        if buf.is_empty() {
            break;
        }
        match std::str::from_utf8(buf) {
            Ok(valid) => {
                out.push_str(valid);
                buf.clear();
                break;
            }
            Err(err) => {
                let valid_up_to = err.valid_up_to();
                if valid_up_to > 0 {
                    // SAFETY: `from_utf8` guarantees `buf[..valid_up_to]` is valid UTF-8.
                    let prefix = std::str::from_utf8(&buf[..valid_up_to]).unwrap_or("");
                    out.push_str(prefix);
                }
                match err.error_len() {
                    Some(invalid_len) => {
                        out.push('\u{FFFD}');
                        buf.drain(..valid_up_to + invalid_len);
                    }
                    None => {
                        // Incomplete multi-byte UTF-8 sequence at the tail; keep for next token.
                        if valid_up_to > 0 {
                            buf.drain(..valid_up_to);
                        }
                        break;
                    }
                }
            }
        }
    }
    out
}

/// Zero-allocation, SIMD-friendly logit sampler matching `llama.cpp`'s
/// `top_k(64) -> penalties(64, 1.05, 0.0, 0.35) -> top_k(20) -> top_p(0.85) -> min_p(0.05) -> temp -> dist`
/// (or `-> greedy` when `temperature <= 0.05`) directly on the raw `ctx.get_logits_ith` slice.
///
/// Avoids copying 248K `llama_token_data` structs (~3 MB) and 248K `std::unordered_map` lookups
/// per token, cutting CPU sampling overhead from ~5-8 ms/tok to <0.15 ms/tok without adding any
/// GPU graph ops or changing the sampling distribution.
struct FastLogitSampler {
    temperature: f32,
    rng_state: u64,
    recent: [i32; PENALTY_LAST_N],
    recent_len: usize,
    recent_head: usize,
    candidates: Vec<(i32, f32)>,
}

impl FastLogitSampler {
    fn new(temperature: f32, seed: u64) -> Self {
        Self {
            temperature,
            rng_state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
            recent: [0; PENALTY_LAST_N],
            recent_len: 0,
            recent_head: 0,
            candidates: Vec::with_capacity(FAST_SAMPLER_PREFILTER_K),
        }
    }

    fn next_unit_f32(&mut self) -> f32 {
        // SplitMix64 PRNG -> uniform [0, 1)
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
    }

    fn accept(&mut self, token: LlamaToken) {
        self.recent[self.recent_head] = token.0;
        self.recent_head = (self.recent_head + 1) % PENALTY_LAST_N;
        if self.recent_len < PENALTY_LAST_N {
            self.recent_len += 1;
        }
    }

    fn sample_logits(&mut self, logits: &[f32]) -> LlamaToken {
        let n = logits.len();
        if n == 0 {
            return LlamaToken(0);
        }

        let k = FAST_SAMPLER_PREFILTER_K.min(n);
        self.candidates.clear();
        let mut min_idx = 0usize;
        let mut min_val = f32::INFINITY;
        for (i, &v) in logits[..k].iter().enumerate() {
            let val = if v.is_nan() { f32::NEG_INFINITY } else { v };
            self.candidates.push((i as i32, val));
            if val < min_val {
                min_val = val;
                min_idx = i;
            }
        }

        // Scan remaining logits in 16-float SIMD-vectorizable blocks; 99.9%+ of blocks fall below
        // `min_val` and skip candidate maintenance completely.
        let rest = &logits[k..];
        let mut base = k;
        let (chunks, remainder) = rest.as_chunks::<16>();
        for chunk in chunks {
            let mut block_max = chunk[0];
            for &x in &chunk[1..] {
                if x > block_max {
                    block_max = x;
                }
            }
            if block_max > min_val {
                for (offset, &v) in chunk.iter().enumerate() {
                    if v > min_val {
                        self.candidates[min_idx] = ((base + offset) as i32, v);
                        let mut new_min_idx = 0;
                        let mut new_min_val = self.candidates[0].1;
                        for (ci, &(_, cv)) in self.candidates.iter().enumerate().skip(1) {
                            if cv < new_min_val {
                                new_min_val = cv;
                                new_min_idx = ci;
                            }
                        }
                        min_idx = new_min_idx;
                        min_val = new_min_val;
                    }
                }
            }
            base += 16;
        }
        for (offset, &v) in remainder.iter().enumerate() {
            if v > min_val {
                self.candidates[min_idx] = ((base + offset) as i32, v);
                let mut new_min_idx = 0;
                let mut new_min_val = self.candidates[0].1;
                for (ci, &(_, cv)) in self.candidates.iter().enumerate().skip(1) {
                    if cv < new_min_val {
                        new_min_val = cv;
                        new_min_idx = ci;
                    }
                }
                min_idx = new_min_idx;
                min_val = new_min_val;
            }
        }

        // Apply light repeat + presence penalties (identical to `llama_sampler_penalties_apply`)
        // to the top-64 candidates.
        if self.recent_len > 0 {
            let recent = &self.recent[..self.recent_len];
            for (tok_id, logit) in &mut self.candidates {
                if recent.contains(tok_id) {
                    if *logit <= 0.0 {
                        *logit *= PENALTY_REPEAT;
                    } else {
                        *logit /= PENALTY_REPEAT;
                    }
                    *logit -= PENALTY_PRESENCE;
                }
            }
        }

        self.candidates
            .sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        if self.temperature <= 0.05 || self.candidates.len() == 1 {
            return LlamaToken(self.candidates[0].0);
        }

        // `top_k(20)`
        self.candidates.truncate(TOP_K_LIMIT.min(self.candidates.len()));

        // Softmax at T=1.0 for `top_p(0.85, min_keep=1)` and `min_p(0.05, min_keep=1)`.
        let max_logit = self.candidates[0].1;
        let mut probs = [0.0f32; TOP_K_LIMIT];
        let mut sum_p = 0.0f32;
        for (i, &(_, logit)) in self.candidates.iter().enumerate() {
            let p = (logit - max_logit).exp();
            probs[i] = p;
            sum_p += p;
        }
        if sum_p > 0.0 && sum_p.is_finite() {
            let inv_sum = 1.0 / sum_p;
            for p in &mut probs[..self.candidates.len()] {
                *p *= inv_sum;
            }

            // `top_p(0.85, min_keep=1)`
            let mut cum_sum = 0.0f32;
            let mut keep = self.candidates.len();
            for (i, &p) in probs[..self.candidates.len()].iter().enumerate() {
                cum_sum += p;
                if cum_sum >= TOP_P_LIMIT {
                    keep = (i + 1).max(1);
                    break;
                }
            }
            self.candidates.truncate(keep);

            // `min_p(0.05, min_keep=1)` (candidates are sorted descending by logit/prob)
            let p_thresh = MIN_P_LIMIT * probs[0];
            let mut min_p_keep = 1usize;
            for &p in &probs[1..self.candidates.len()] {
                if p >= p_thresh {
                    min_p_keep += 1;
                } else {
                    break;
                }
            }
            self.candidates.truncate(min_p_keep);
        }

        if self.candidates.len() == 1 {
            return LlamaToken(self.candidates[0].0);
        }

        // Apply `temperature` and draw categorical sample (`dist`).
        let inv_temp = 1.0 / self.temperature.max(1e-5);
        let top_logit = self.candidates[0].1;
        let mut weights = [0.0f32; TOP_K_LIMIT];
        let mut total_w = 0.0f32;
        for (i, &(_, logit)) in self.candidates.iter().enumerate() {
            let w = ((logit - top_logit) * inv_temp).exp();
            weights[i] = w;
            total_w += w;
        }
        if total_w <= 0.0 || !total_w.is_finite() {
            return LlamaToken(self.candidates[0].0);
        }
        let target = self.next_unit_f32() * total_w;
        let mut acc = 0.0f32;
        for (i, &w) in weights[..self.candidates.len()].iter().enumerate() {
            acc += w;
            if acc >= target {
                return LlamaToken(self.candidates[i].0);
            }
        }
        LlamaToken(self.candidates[self.candidates.len() - 1].0)
    }
}

struct CachedPrefix {
    tokens: Vec<LlamaToken>,
    state: SeqState,
    last_used: u64,
}

struct PrefixStateCache {
    entries: Vec<CachedPrefix>,
    tick: u64,
}

impl PrefixStateCache {
    fn new() -> Self {
        Self {
            entries: Vec::with_capacity(MAX_PREFIX_CACHE_ENTRIES),
            tick: 0,
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    /// Finds the longest cached prefix matching `prompt_tokens`.
    /// When `allow_exact` is `false` (used by `Generate`), requires `len < prompt_tokens.len()` so
    /// at least 1 token is decoded fresh to produce final-position logits.
    fn find_best_match(
        &mut self,
        prompt_tokens: &[LlamaToken],
        allow_exact: bool,
    ) -> Option<(usize, usize)> {
        let mut best_idx: Option<usize> = None;
        let mut best_len: usize = 0;
        for (idx, entry) in self.entries.iter().enumerate() {
            let len = entry.tokens.len();
            let fits = if allow_exact {
                len <= prompt_tokens.len()
            } else {
                len < prompt_tokens.len()
            };
            if len > best_len && fits && prompt_tokens[..len] == entry.tokens[..] {
                best_len = len;
                best_idx = Some(idx);
            }
        }
        if let Some(idx) = best_idx {
            self.tick += 1;
            self.entries[idx].last_used = self.tick;
            Some((idx, best_len))
        } else {
            None
        }
    }

    fn has_exact(&self, prefix: &[LlamaToken]) -> bool {
        self.entries.iter().any(|e| e.tokens.as_slice() == prefix)
    }

    fn total_bytes(&self) -> usize {
        self.entries.iter().map(|e| e.state.byte_len()).sum()
    }

    fn insert(&mut self, tokens: Vec<LlamaToken>, state: SeqState) {
        let new_bytes = state.byte_len();
        if new_bytes > MAX_PREFIX_CACHE_BYTES {
            return;
        }
        self.tick += 1;
        if let Some(existing) = self.entries.iter_mut().find(|e| e.tokens == tokens) {
            existing.state = state;
            existing.last_used = self.tick;
            return;
        }
        while self.entries.len() >= MAX_PREFIX_CACHE_ENTRIES
            || (self.total_bytes() + new_bytes > MAX_PREFIX_CACHE_BYTES && !self.entries.is_empty())
        {
            if let Some((evict_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            {
                self.entries.swap_remove(evict_idx);
            } else {
                break;
            }
        }
        self.entries.push(CachedPrefix {
            tokens,
            state,
            last_used: self.tick,
        });
    }
}

/// Locates safe ChatML system-prompt checkpoint boundary (immediately before the second
/// `<|im_start|>` token, right after `<|im_start|>system\n...<|im_end|>\n`) without ever
/// splitting across BPE tokens.
fn find_chatml_system_prefix_len(
    prompt_tokens: &[LlamaToken],
    im_start_tok: Option<LlamaToken>,
) -> Option<usize> {
    let im_start = im_start_tok?;
    if prompt_tokens.first().copied() != Some(im_start) {
        return None;
    }
    // Find the second `<|im_start|>` (start of user turn). Every token strictly before it
    // belongs to `<|im_start|>system\n...<|im_end|>\n` and is invariant across turns using
    // the same system prompt.
    let second_pos = prompt_tokens
        .iter()
        .enumerate()
        .skip(1)
        .find_map(|(i, &tok)| (tok == im_start).then_some(i))?;
    if second_pos >= MIN_CACHEABLE_PREFIX_TOKENS && second_pos < prompt_tokens.len() {
        Some(second_pos)
    } else {
        None
    }
}

/// Locates a secondary safe checkpoint boundary for multi-turn ChatML conversations
/// (immediately before the second-to-last `<|im_start|>`, i.e. the start of the latest user turn).
fn find_multi_turn_prefix_len(
    prompt_tokens: &[LlamaToken],
    im_start_tok: Option<LlamaToken>,
    after_pos: usize,
) -> Option<usize> {
    let im_start = im_start_tok?;
    let im_starts: Vec<usize> = prompt_tokens
        .iter()
        .enumerate()
        .filter_map(|(i, &tok)| (tok == im_start).then_some(i))
        .collect();
    // Single-turn ChatML has 3 `<|im_start|>` markers: system, user, assistant.
    // Multi-turn has >= 5 markers; the second-to-last marks the start of the newest user turn.
    if im_starts.len() < 4 {
        return None;
    }
    let latest_user_start = im_starts[im_starts.len() - 2];
    if latest_user_start >= after_pos + MIN_CONTEXT_CHECKPOINT_DELTA_TOKENS
        && latest_user_start < prompt_tokens.len()
    {
        Some(latest_user_start)
    } else {
        None
    }
}

/// Locates an exact token-aligned checkpoint immediately before `\n\n[User Request]\n` when
/// context-first local prompts attach large stable screen/memory context ahead of the user's
/// question. Verifies exact token-prefix alignment against `prompt_tokens` so BPE boundary merges
/// can never cause a token mismatch.
fn find_context_marker_prefix_len(
    prompt: &str,
    prompt_tokens: &[LlamaToken],
    vocab: &llama_cpp_2::vocab::LlamaVocab<'_>,
    after_pos: usize,
) -> Option<usize> {
    let marker_byte = prompt.rfind(USER_REQUEST_MARKER)?;
    if marker_byte == 0 {
        return None;
    }
    let prefix_toks = vocab.tokenize(&prompt.as_bytes()[..marker_byte], false, true);
    let candidate_len = if prefix_toks.len() < prompt_tokens.len()
        && prompt_tokens.starts_with(&prefix_toks)
    {
        prefix_toks.len()
    } else if prefix_toks.len() > 1
        && prefix_toks.len() - 1 < prompt_tokens.len()
        && prompt_tokens.starts_with(&prefix_toks[..prefix_toks.len() - 1])
    {
        prefix_toks.len() - 1
    } else {
        return None;
    };

    if candidate_len >= after_pos + MIN_CONTEXT_CHECKPOINT_DELTA_TOKENS
        && candidate_len < prompt_tokens.len()
    {
        Some(candidate_len)
    } else {
        None
    }
}

fn truncate_prompt_tokens(
    mut tokens: Vec<LlamaToken>,
    max_prompt_tokens: usize,
) -> Vec<LlamaToken> {
    if tokens.len() <= max_prompt_tokens || max_prompt_tokens == 0 {
        return tokens;
    }
    // Preserve the system prompt header and the trailing user query + assistant prefill.
    let head_keep = 256.min(max_prompt_tokens / 3);
    let tail_keep = max_prompt_tokens.saturating_sub(head_keep);
    let mut trimmed = Vec::with_capacity(max_prompt_tokens);
    trimmed.extend_from_slice(&tokens[..head_keep]);
    if tail_keep > 0 {
        let tail_start = tokens.len().saturating_sub(tail_keep);
        trimmed.extend_from_slice(&tokens[tail_start..]);
    }
    tokens = trimmed;
    tokens
}

struct GenerateRequest<'a> {
    id: u64,
    prompt: &'a str,
    temperature: f32,
    max_tokens: u32,
}

/// Evaluates `tokens` into `ctx` starting at `start_pos` in chunks of `chunk_size`, keeping
/// `live_ctx_tokens` in lockstep after every completed chunk so an interrupted speculative
/// `Prefill` can hand off partial GPU progress directly to a subsequent `Generate`.
#[allow(clippy::too_many_arguments)]
fn prefill_token_slice<F>(
    ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
    batch: &mut LlamaBatch<'_>,
    live_ctx_tokens: &mut Vec<LlamaToken>,
    tokens: &[LlamaToken],
    start_pos: i32,
    request_last_logits_at: Option<usize>,
    chunk_size: usize,
    is_cancelled: F,
) -> Result<Option<i32>>
where
    F: Fn() -> bool,
{
    let mut pos = start_pos;
    for chunk in tokens.chunks(chunk_size.max(1)) {
        if is_cancelled() {
            return Ok(None);
        }
        batch.clear();
        for &tok in chunk {
            let want_logits = request_last_logits_at
                .map(|total| (pos as usize) + 1 == total)
                .unwrap_or(false);
            batch
                .add(tok, pos, &[0], want_logits)
                .map_err(|e| anyhow!("llama batch add failed during prefill: {e}"))?;
            pos += 1;
        }
        if let Err(e) = ctx.decode(batch) {
            ctx.clear_kv_cache();
            live_ctx_tokens.clear();
            return Err(anyhow!("llama decode failed during prompt prefill: {e}"));
        }
        live_ctx_tokens.extend_from_slice(chunk);
    }
    Ok(Some(pos))
}

/// Checks whether the live GPU context (`live_ctx_tokens`) can be reused directly without
/// clearing or copying state from host RAM.
fn live_ctx_prefix_match_len(
    live_ctx_tokens: &[LlamaToken],
    target_tokens: &[LlamaToken],
    allow_exact: bool,
) -> usize {
    if live_ctx_tokens.is_empty() {
        return 0;
    }
    let fits = if allow_exact {
        live_ctx_tokens.len() <= target_tokens.len()
    } else {
        live_ctx_tokens.len() < target_tokens.len()
    };
    if fits && target_tokens[..live_ctx_tokens.len()] == *live_ctx_tokens {
        live_ctx_tokens.len()
    } else {
        0
    }
}

/// Prepares `ctx` + `live_ctx_tokens` for evaluating `target_tokens`, choosing the longest
/// available prefix between the live GPU context (0 ms restore) and host `PrefixStateCache`.
/// Returns `(start_pos, live_hit_tokens, cache_hit_tokens, restore_us)`.
fn prepare_context_prefix(
    ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
    prefix_cache: &mut PrefixStateCache,
    live_ctx_tokens: &mut Vec<LlamaToken>,
    target_tokens: &[LlamaToken],
    allow_exact: bool,
) -> (usize, usize, usize, u128) {
    let live_len = live_ctx_prefix_match_len(live_ctx_tokens, target_tokens, allow_exact);
    let cache_match = prefix_cache.find_best_match(target_tokens, allow_exact);
    let cache_len = cache_match.map(|(_, len)| len).unwrap_or(0);

    // Prefer live GPU state on ties (zero copy, zero clear).
    if live_len > 0 && live_len >= cache_len {
        return (live_len, live_len, 0, 0);
    }

    ctx.clear_kv_cache();
    live_ctx_tokens.clear();

    if let Some((entry_idx, matched_len)) = cache_match {
        let t_restore = Instant::now();
        if ctx
            .state_seq_set(&prefix_cache.entries[entry_idx].state, 0)
            .is_ok()
        {
            *live_ctx_tokens = prefix_cache.entries[entry_idx].tokens.clone();
            return (
                matched_len,
                0,
                matched_len,
                t_restore.elapsed().as_micros(),
            );
        }
        // Shape/backend mismatch or unexpected failure: reset cleanly and fall back.
        ctx.clear_kv_cache();
        live_ctx_tokens.clear();
        prefix_cache.clear();
    }

    (0, 0, 0, 0)
}

#[allow(clippy::too_many_arguments)]
fn run_prefill(
    model: &LlamaModel,
    ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
    prefix_cache: &mut PrefixStateCache,
    live_ctx_tokens: &mut Vec<LlamaToken>,
    im_start_tok: Option<LlamaToken>,
    id: u64,
    seq: u64,
    prefix: &str,
    control: &ControlState,
    writer: &mut EventWriter,
) -> Result<()> {
    let started = Instant::now();
    if control.is_prefill_cancelled(id, seq) {
        writer.send(&WorkerEvent::Prefilled {
            id,
            tokens: 0,
            cached_tokens: 0,
            elapsed_ms: 0,
            cancelled: true,
        })?;
        return Ok(());
    }

    let profile_enabled = std::env::var_os("BUGLE_LLM_DEBUG").is_some()
        || std::env::var_os("COMPUTER_HUD_LLM_DEBUG").is_some();
    let vocab = model.vocab();
    let mut prefix_tokens = vocab.tokenize(prefix.as_bytes(), false, true);
    let ctx_cap = ctx.n_ctx() as usize;
    let max_prefix_tokens = ctx_cap.saturating_sub(256).max(64);
    if prefix_tokens.len() > max_prefix_tokens {
        prefix_tokens.truncate(max_prefix_tokens);
    }
    // Trim 1 trailing boundary token when the prefix ends with a newline so subsequent prompts
    // that follow with `\n\n[Relevant Dashcam Memory]` or `\n\n[User Request]\n` never diverge on
    // a trailing whitespace BPE merge.
    if prefix.ends_with('\n') && prefix_tokens.len() > MIN_CACHEABLE_PREFIX_TOKENS + 1 {
        prefix_tokens.pop();
    }
    if prefix_tokens.len() < MIN_CACHEABLE_PREFIX_TOKENS {
        writer.send(&WorkerEvent::Prefilled {
            id,
            tokens: 0,
            cached_tokens: 0,
            elapsed_ms: started.elapsed().as_millis() as u64,
            cancelled: false,
        })?;
        return Ok(());
    }

    let (mut start_pos, live_hit_tokens, cache_hit_tokens, restore_us) = prepare_context_prefix(
        ctx,
        prefix_cache,
        live_ctx_tokens,
        &prefix_tokens,
        true,
    );
    let reused_tokens = live_hit_tokens.max(cache_hit_tokens);

    let batch_cap = (ctx.n_batch() as usize).clamp(64, DEFAULT_N_BATCH as usize);
    let chunk_size = SPECULATIVE_PREFILL_CHUNK_TOKENS.min(batch_cap);
    let mut batch = LlamaBatch::new(batch_cap, 1);
    let mut pos: i32 = start_pos as i32;

    // If starting from 0, also snapshot the ChatML system-prompt boundary along the way.
    if start_pos == 0 {
        if let Some(sys_end) = find_chatml_system_prefix_len(&prefix_tokens, im_start_tok) {
            if !prefix_cache.has_exact(&prefix_tokens[..sys_end]) {
                match prefill_token_slice(
                    ctx,
                    &mut batch,
                    live_ctx_tokens,
                    &prefix_tokens[..sys_end],
                    pos,
                    None,
                    chunk_size,
                    || control.is_prefill_cancelled(id, seq),
                )? {
                    Some(next_pos) => {
                        pos = next_pos;
                        start_pos = sys_end;
                        if !control.is_prefill_cancelled(id, seq) {
                            if let Ok(snapshot) = ctx.state_seq_get(0, LlamaStateSeqFlags::empty())
                            {
                                prefix_cache
                                    .insert(prefix_tokens[..sys_end].to_vec(), snapshot);
                            }
                        }
                    }
                    None => {
                        // Keep partial `live_ctx_tokens` intact on GPU for immediate Generate handoff.
                        writer.send(&WorkerEvent::Prefilled {
                            id,
                            tokens: live_ctx_tokens.len() as u32,
                            cached_tokens: reused_tokens as u32,
                            elapsed_ms: started.elapsed().as_millis() as u64,
                            cancelled: true,
                        })?;
                        return Ok(());
                    }
                }
            }
        }
    }

    let cancelled = if start_pos < prefix_tokens.len() {
        prefill_token_slice(
            ctx,
            &mut batch,
            live_ctx_tokens,
            &prefix_tokens[start_pos..],
            pos,
            None,
            chunk_size,
            || control.is_prefill_cancelled(id, seq),
        )?
        .is_none()
    } else {
        false
    };

    // Snapshot into `PrefixStateCache` only when unpreempted so a fast incoming `Generate`
    // immediately inherits `live_ctx_tokens` in 0 ms without waiting on host RAM copies.
    let mut save_us: u128 = 0;
    if !cancelled && !control.is_prefill_cancelled(id, seq) && !prefix_cache.has_exact(&prefix_tokens)
    {
        let t_save = Instant::now();
        if let Ok(snapshot) = ctx.state_seq_get(0, LlamaStateSeqFlags::empty()) {
            prefix_cache.insert(prefix_tokens.clone(), snapshot);
            save_us = t_save.elapsed().as_micros();
        }
    }

    if profile_enabled {
        eprintln!(
            "[hud-llm-prefill] id={id} target_tok={} live_tok={} reused={} restore={:.2}ms \
             save={:.2}ms elapsed={}ms cancelled={cancelled}",
            prefix_tokens.len(),
            live_ctx_tokens.len(),
            reused_tokens,
            restore_us as f64 / 1000.0,
            save_us as f64 / 1000.0,
            started.elapsed().as_millis(),
        );
    }

    writer.send(&WorkerEvent::Prefilled {
        id,
        tokens: live_ctx_tokens.len() as u32,
        cached_tokens: reused_tokens as u32,
        elapsed_ms: started.elapsed().as_millis() as u64,
        cancelled,
    })?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_generate(
    model: &LlamaModel,
    ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
    prefix_cache: &mut PrefixStateCache,
    live_ctx_tokens: &mut Vec<LlamaToken>,
    im_start_tok: Option<LlamaToken>,
    req: GenerateRequest<'_>,
    control: &ControlState,
    writer: &mut EventWriter,
) -> Result<()> {
    let GenerateRequest {
        id,
        prompt,
        temperature,
        max_tokens,
    } = req;
    let started = Instant::now();
    let profile_enabled = std::env::var_os("BUGLE_LLM_DEBUG").is_some()
        || std::env::var_os("COMPUTER_HUD_LLM_DEBUG").is_some();

    let t_tok = Instant::now();
    let vocab = model.vocab();
    // Prompt already contains ChatML control tags (<|im_start|>, <|im_end|>, <think>, etc.).
    let raw_tokens = vocab.tokenize(prompt.as_bytes(), false, true);
    let tokenize_us = t_tok.elapsed().as_micros();
    if raw_tokens.is_empty() {
        writer.send(&WorkerEvent::Done {
            id,
            text: "",
            tokens: 0,
            prompt_tokens: 0,
            ttft_ms: 0,
            elapsed_ms: 0,
            cancelled: false,
        })?;
        return Ok(());
    }

    let ctx_cap = ctx.n_ctx() as usize;
    let clamped_max_tokens = (max_tokens as usize).clamp(1, (ctx_cap / 2).max(64));
    let max_prompt_tokens = ctx_cap.saturating_sub(clamped_max_tokens + 16).max(64);
    let was_truncated = raw_tokens.len() > max_prompt_tokens;
    let prompt_tokens = truncate_prompt_tokens(raw_tokens, max_prompt_tokens);
    let prompt_token_count = prompt_tokens.len();

    let batch_cap = (ctx.n_batch() as usize).clamp(64, DEFAULT_N_BATCH as usize);
    let mut batch = LlamaBatch::new(batch_cap, 1);

    let t_clear = Instant::now();
    let (mut start_pos, live_hit_tokens, cache_hit_tokens, cache_restore_us) =
        prepare_context_prefix(ctx, prefix_cache, live_ctx_tokens, &prompt_tokens, false);
    let reused_tokens = live_hit_tokens.max(cache_hit_tokens);
    let mut cache_save_us: u128 = 0;
    let mut cache_saved_mb: f64 = 0.0;
    let clear_kv_us = t_clear.elapsed().as_micros();

    // Prefill prompt in chunks so large prompts never exceed `n_batch` and cancellation stays responsive.
    // Capture up to 2 exact prefix checkpoints along the way:
    //   1. End of `<|im_start|>system\n...<|im_end|>\n` (reused on every request with the same preset)
    //   2. End of shared screen/memory context (`\n\n[User Request]\n`) or prior ChatML turns
    //      (reused on back-to-back follow-up questions on the same screen or multi-turn chats)
    let t_prefill = Instant::now();
    let mut pos: i32 = start_pos as i32;

    let mut checkpoints: Vec<usize> = Vec::with_capacity(2);
    if start_pos == 0 {
        if let Some(sys_end) = find_chatml_system_prefix_len(&prompt_tokens, im_start_tok) {
            if !prefix_cache.has_exact(&prompt_tokens[..sys_end]) {
                checkpoints.push(sys_end);
            }
        }
    }
    let after_first = checkpoints.last().copied().unwrap_or(start_pos);
    let secondary = if !was_truncated {
        find_context_marker_prefix_len(prompt, &prompt_tokens, &vocab, after_first)
            .or_else(|| find_multi_turn_prefix_len(&prompt_tokens, im_start_tok, after_first))
    } else {
        find_multi_turn_prefix_len(&prompt_tokens, im_start_tok, after_first)
    };
    if let Some(ctx_end) = secondary {
        if ctx_end > start_pos && !prefix_cache.has_exact(&prompt_tokens[..ctx_end]) {
            checkpoints.push(ctx_end);
        }
    }

    for split_at in checkpoints {
        match prefill_token_slice(
            ctx,
            &mut batch,
            live_ctx_tokens,
            &prompt_tokens[start_pos..split_at],
            pos,
            Some(prompt_token_count),
            batch_cap,
            || control.is_cancelled(id),
        )? {
            Some(next_pos) => pos = next_pos,
            None => {
                writer.send(&WorkerEvent::Done {
                    id,
                    text: "",
                    tokens: 0,
                    prompt_tokens: prompt_token_count as u32,
                    ttft_ms: 0,
                    elapsed_ms: started.elapsed().as_millis() as u64,
                    cancelled: true,
                })?;
                return Ok(());
            }
        }
        let t_save = Instant::now();
        if let Ok(snapshot) = ctx.state_seq_get(0, LlamaStateSeqFlags::empty()) {
            cache_saved_mb += snapshot.byte_len() as f64 / (1024.0 * 1024.0);
            prefix_cache.insert(prompt_tokens[..split_at].to_vec(), snapshot);
            cache_save_us += t_save.elapsed().as_micros();
        }
        start_pos = split_at;
    }

    match prefill_token_slice(
        ctx,
        &mut batch,
        live_ctx_tokens,
        &prompt_tokens[start_pos..],
        pos,
        Some(prompt_token_count),
        batch_cap,
        || control.is_cancelled(id),
    )? {
        Some(next_pos) => pos = next_pos,
        None => {
            writer.send(&WorkerEvent::Done {
                id,
                text: "",
                tokens: 0,
                prompt_tokens: prompt_token_count as u32,
                ttft_ms: 0,
                elapsed_ms: started.elapsed().as_millis() as u64,
                cancelled: true,
            })?;
            return Ok(());
        }
    }
    if profile_enabled {
        ctx.synchronize();
    }
    let prefill_us = t_prefill.elapsed().as_micros();

    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42);
    let mut sampler = FastLogitSampler::new(temperature, seed);
    let mut pending_utf8: Vec<u8> = Vec::with_capacity(64);
    let mut full_text = String::new();
    let mut generated_tokens: u32 = 0;
    let mut ttft_ms: Option<u64> = None;
    let mut cancelled = false;
    let mut last_logits_idx = batch.n_tokens() - 1;
    let mut sample_us: u128 = 0;
    let mut gen_decode_us: u128 = 0;
    let mut detok_io_us: u128 = 0;

    for _ in 0..clamped_max_tokens {
        if control.is_cancelled(id) {
            cancelled = true;
            break;
        }

        let t_samp = Instant::now();
        let next_token = sampler.sample_logits(ctx.get_logits_ith(last_logits_idx));
        sampler.accept(next_token);
        sample_us += t_samp.elapsed().as_micros();

        if vocab.is_eog(next_token) {
            break;
        }

        let t_io = Instant::now();
        // Convert non-special piece bytes and flush complete UTF-8 characters.
        vocab.token_to_piece_into(next_token, &mut pending_utf8, false, None);
        let piece = extract_valid_utf8_prefix(&mut pending_utf8);
        if !piece.is_empty() {
            if ttft_ms.is_none() {
                ttft_ms = Some(started.elapsed().as_millis() as u64);
            }
            full_text.push_str(&piece);
            if full_text.ends_with("<|im_end|>") || full_text.ends_with("<|endoftext|>") {
                let trim_len = if full_text.ends_with("<|im_end|>") {
                    "<|im_end|>".len()
                } else {
                    "<|endoftext|>".len()
                };
                full_text.truncate(full_text.len().saturating_sub(trim_len));
                detok_io_us += t_io.elapsed().as_micros();
                break;
            }
            writer.send(&WorkerEvent::Delta { id, text: &piece })?;
        }
        detok_io_us += t_io.elapsed().as_micros();

        generated_tokens += 1;

        if (pos as usize) + 1 >= ctx_cap {
            break;
        }

        let t_dec = Instant::now();
        // Once assistant output tokens are decoded into `ctx`, it no longer matches a prompt prefix.
        live_ctx_tokens.clear();
        batch.clear();
        batch
            .add(next_token, pos, &[0], true)
            .map_err(|e| anyhow!("llama batch add failed during decode: {e}"))?;
        pos += 1;
        ctx.decode(&mut batch)
            .map_err(|e| anyhow!("llama decode failed during generation: {e}"))?;
        if profile_enabled {
            ctx.synchronize();
        }
        gen_decode_us += t_dec.elapsed().as_micros();
        last_logits_idx = 0;
    }

    if profile_enabled {
        let n = generated_tokens.max(1) as f64;
        let fresh_prefill_toks = prompt_token_count.saturating_sub(reused_tokens);
        eprintln!(
            "[hud-llm-profile] id={id} prompt_tok={prompt_token_count} live={live_hit_tokens} \
             cached={cache_hit_tokens} fresh={fresh_prefill_toks} out_tok={generated_tokens} \
             clear_kv={:.2}ms restore={:.2}ms save={:.2}ms({:.1}MB) tok={:.2}ms \
             prefill={:.1}ms ({:.0} t/s) gen_decode={:.1}ms ({:.2}ms/tok) \
             sample={:.1}ms ({:.2}ms/tok) io={:.1}ms ({:.2}ms/tok)",
            clear_kv_us as f64 / 1000.0,
            cache_restore_us as f64 / 1000.0,
            cache_save_us as f64 / 1000.0,
            cache_saved_mb,
            tokenize_us as f64 / 1000.0,
            prefill_us as f64 / 1000.0,
            fresh_prefill_toks as f64 / (prefill_us as f64 / 1_000_000.0).max(1e-6),
            gen_decode_us as f64 / 1000.0,
            (gen_decode_us as f64 / 1000.0) / n,
            sample_us as f64 / 1000.0,
            (sample_us as f64 / 1000.0) / n,
            detok_io_us as f64 / 1000.0,
            (detok_io_us as f64 / 1000.0) / n,
        );
    }

    if !pending_utf8.is_empty() {
        let tail = String::from_utf8_lossy(&pending_utf8).into_owned();
        if !tail.is_empty() {
            full_text.push_str(&tail);
            writer.send(&WorkerEvent::Delta { id, text: &tail })?;
        }
    }

    writer.send(&WorkerEvent::Done {
        id,
        text: &full_text,
        tokens: generated_tokens,
        prompt_tokens: prompt_token_count as u32,
        ttft_ms: ttft_ms.unwrap_or_else(|| started.elapsed().as_millis() as u64),
        elapsed_ms: started.elapsed().as_millis() as u64,
        cancelled,
    })?;
    Ok(())
}

fn run_loaded_model_loop(
    backend: &LlamaBackend,
    model_path: &str,
    n_ctx: u32,
    initial_cmd: Option<QueuedCommand>,
    rx: &mpsc::Receiver<QueuedCommand>,
    control: &ControlState,
    writer: &mut EventWriter,
) -> Result<ModelLoopExit> {
    if !Path::new(model_path).is_file() {
        return Err(anyhow!("GGUF model file not found: {model_path}"));
    }

    let load_started = Instant::now();
    let gpu_offload = cfg!(target_os = "macos") || backend.supports_gpu_offload();
    let gpu_layers = if gpu_offload { 999 } else { 0 };
    let model_params = LlamaModelParams::default()
        .with_n_gpu_layers(gpu_layers)
        .with_use_mmap(true);
    let model = LlamaModel::load_from_file(backend, model_path, &model_params)
        .with_context(|| format!("failed to load GGUF model {model_path}"))?;

    let model_n_ctx_train = model.n_ctx_train();
    let effective_n_ctx = n_ctx.min(model_n_ctx_train.max(MIN_N_CTX));
    let n_batch = DEFAULT_N_BATCH.min(effective_n_ctx);
    let n_ubatch = DEFAULT_N_UBATCH.min(n_batch);
    let decode_threads = preferred_decode_threads(gpu_offload);
    let batch_threads = preferred_batch_threads();
    let ctx_params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(effective_n_ctx))
        .with_n_batch(n_batch)
        .with_n_ubatch(n_ubatch)
        .with_n_threads(decode_threads)
        .with_n_threads_batch(batch_threads)
        .with_no_perf(true);
    let mut ctx = model
        .new_context(backend, ctx_params)
        .context("failed to create llama.cpp context")?;

    // Resolve the exact `<|im_start|>` special token ID once per loaded model for safe ChatML
    // prefix cache boundary detection.
    let im_start_tok = {
        let toks = model.vocab().tokenize(b"<|im_start|>", false, true);
        (toks.len() == 1).then(|| toks[0])
    };
    let mut prefix_cache = PrefixStateCache::new();
    let mut live_ctx_tokens: Vec<LlamaToken> = Vec::new();

    let load_ms = load_started.elapsed().as_millis() as u64;
    writer.send(&WorkerEvent::Loaded {
        model_path,
        n_ctx: effective_n_ctx,
        load_ms,
    })?;

    let mut pending_cmd = initial_cmd;

    loop {
        let queued = match pending_cmd.take() {
            Some(c) => c,
            None => match rx.recv() {
                Ok(c) => c,
                Err(_) => return Ok(ModelLoopExit::Quit),
            },
        };
        let seq = queued.seq;

        match queued.cmd {
            WorkerCommand::Load {
                model_path: req_path,
                n_ctx: req_ctx,
            } => {
                if req_path == model_path
                    && !needs_ctx_reload(req_ctx, effective_n_ctx, model_n_ctx_train)
                {
                    writer.send(&WorkerEvent::Loaded {
                        model_path,
                        n_ctx: effective_n_ctx,
                        load_ms: 0,
                    })?;
                } else {
                    return Ok(ModelLoopExit::Reload(QueuedCommand {
                        seq,
                        cmd: WorkerCommand::Load {
                            model_path: req_path,
                            n_ctx: req_ctx,
                        },
                    }));
                }
            }
            WorkerCommand::Prefill {
                id,
                model_path: req_path,
                prefix,
                n_ctx: req_ctx,
            } => {
                if req_path != model_path
                    || needs_ctx_reload(req_ctx, effective_n_ctx, model_n_ctx_train)
                {
                    return Ok(ModelLoopExit::Reload(QueuedCommand {
                        seq,
                        cmd: WorkerCommand::Prefill {
                            id,
                            model_path: req_path,
                            prefix,
                            n_ctx: req_ctx,
                        },
                    }));
                }
                if let Err(err) = run_prefill(
                    &model,
                    &mut ctx,
                    &mut prefix_cache,
                    &mut live_ctx_tokens,
                    im_start_tok,
                    id,
                    seq,
                    &prefix,
                    control,
                    writer,
                ) {
                    let msg = err.to_string();
                    let _ = writer.send(&WorkerEvent::Error {
                        id: Some(id),
                        message: &msg,
                    });
                }
            }
            WorkerCommand::Generate {
                id,
                model_path: req_path,
                prompt,
                temperature,
                max_tokens,
                n_ctx: req_ctx,
            } => {
                if req_path != model_path
                    || needs_ctx_reload(req_ctx, effective_n_ctx, model_n_ctx_train)
                {
                    return Ok(ModelLoopExit::Reload(QueuedCommand {
                        seq,
                        cmd: WorkerCommand::Generate {
                            id,
                            model_path: req_path,
                            prompt,
                            temperature,
                            max_tokens,
                            n_ctx: req_ctx,
                        },
                    }));
                }
                if let Err(err) = run_generate(
                    &model,
                    &mut ctx,
                    &mut prefix_cache,
                    &mut live_ctx_tokens,
                    im_start_tok,
                    GenerateRequest {
                        id,
                        prompt: &prompt,
                        temperature,
                        max_tokens,
                    },
                    control,
                    writer,
                ) {
                    let msg = err.to_string();
                    let _ = writer.send(&WorkerEvent::Error {
                        id: Some(id),
                        message: &msg,
                    });
                }
            }
            WorkerCommand::Cancel { .. } => {
                // Already handled atomically in the stdin reader thread.
            }
            WorkerCommand::Unload => {
                writer.send(&WorkerEvent::Unloaded)?;
                return Ok(ModelLoopExit::Unloaded);
            }
            WorkerCommand::Quit => return Ok(ModelLoopExit::Quit),
        }
    }
}

fn main() -> Result<()> {
    let mut backend = LlamaBackend::init().context("failed to initialize llama.cpp backend")?;
    if std::env::var_os("BUGLE_LLM_DEBUG").is_none()
        && std::env::var_os("COMPUTER_HUD_LLM_DEBUG").is_none()
    {
        backend.void_logs();
    }

    let control = Arc::new(ControlState::new());
    let (tx, rx) = mpsc::channel::<QueuedCommand>();

    // Dedicated stdin reader so Cancel, Quit/EOF, and Prefill preemption are observed immediately.
    let reader_control = Arc::clone(&control);
    std::thread::Builder::new()
        .name("hud-llm-stdin".into())
        .spawn(move || {
            let stdin = io::stdin();
            for line in stdin.lock().lines() {
                let Ok(raw) = line else {
                    break;
                };
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    continue;
                }
                match serde_json::from_str::<WorkerCommand>(trimmed) {
                    Ok(WorkerCommand::Cancel { id }) => {
                        reader_control.cancelled_id.store(id, Ordering::Relaxed);
                    }
                    Ok(WorkerCommand::Quit) => {
                        let seq = reader_control
                            .latest_command_seq
                            .fetch_add(1, Ordering::AcqRel)
                            + 1;
                        reader_control.shutdown.store(true, Ordering::Relaxed);
                        let _ = tx.send(QueuedCommand {
                            seq,
                            cmd: WorkerCommand::Quit,
                        });
                        break;
                    }
                    Ok(cmd) => {
                        let seq = reader_control
                            .latest_command_seq
                            .fetch_add(1, Ordering::AcqRel)
                            + 1;
                        if let WorkerCommand::Generate { id, .. }
                        | WorkerCommand::Prefill { id, .. } = &cmd
                        {
                            // Clear any stale cancel state for a different id while preserving
                            // a Cancel that arrived for this exact incoming id.
                            reader_control.clear_stale_cancel(*id);
                        }
                        if tx.send(QueuedCommand { seq, cmd }).is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        eprintln!("bugle-llm: invalid command JSON: {err}");
                    }
                }
            }
            reader_control.shutdown.store(true, Ordering::Relaxed);
        })
        .context("failed to spawn stdin reader thread")?;

    let mut writer = EventWriter::new();
    writer.send(&WorkerEvent::Ready {
        gpu_offload: backend.supports_gpu_offload(),
    })?;

    let mut pending: Option<QueuedCommand> = None;

    loop {
        let queued = match pending.take() {
            Some(c) => c,
            None => match rx.recv() {
                Ok(c) => c,
                Err(_) => break,
            },
        };
        let seq = queued.seq;

        match queued.cmd {
            WorkerCommand::Load { model_path, n_ctx } => {
                let target_ctx = clamp_n_ctx(n_ctx);
                match run_loaded_model_loop(
                    &backend,
                    &model_path,
                    target_ctx,
                    None,
                    &rx,
                    &control,
                    &mut writer,
                ) {
                    Ok(ModelLoopExit::Reload(next)) => pending = Some(next),
                    Ok(ModelLoopExit::Unloaded) => {}
                    Ok(ModelLoopExit::Quit) => break,
                    Err(err) => {
                        let msg = err.to_string();
                        let _ = writer.send(&WorkerEvent::Error {
                            id: None,
                            message: &msg,
                        });
                    }
                }
            }
            WorkerCommand::Prefill {
                id,
                model_path,
                prefix,
                n_ctx,
            } => {
                if control.is_prefill_cancelled(id, seq) {
                    let _ = writer.send(&WorkerEvent::Prefilled {
                        id,
                        tokens: 0,
                        cached_tokens: 0,
                        elapsed_ms: 0,
                        cancelled: true,
                    });
                    continue;
                }
                let target_ctx = clamp_n_ctx(n_ctx);
                let prefill_cmd = QueuedCommand {
                    seq,
                    cmd: WorkerCommand::Prefill {
                        id,
                        model_path: model_path.clone(),
                        prefix,
                        n_ctx,
                    },
                };
                match run_loaded_model_loop(
                    &backend,
                    &model_path,
                    target_ctx,
                    Some(prefill_cmd),
                    &rx,
                    &control,
                    &mut writer,
                ) {
                    Ok(ModelLoopExit::Reload(next)) => pending = Some(next),
                    Ok(ModelLoopExit::Unloaded) => {}
                    Ok(ModelLoopExit::Quit) => break,
                    Err(err) => {
                        let msg = err.to_string();
                        let _ = writer.send(&WorkerEvent::Error {
                            id: Some(id),
                            message: &msg,
                        });
                    }
                }
            }
            WorkerCommand::Generate {
                id,
                model_path,
                prompt,
                temperature,
                max_tokens,
                n_ctx,
            } => {
                let target_ctx = clamp_n_ctx(n_ctx);
                let gen_cmd = QueuedCommand {
                    seq,
                    cmd: WorkerCommand::Generate {
                        id,
                        model_path: model_path.clone(),
                        prompt,
                        temperature,
                        max_tokens,
                        n_ctx,
                    },
                };
                match run_loaded_model_loop(
                    &backend,
                    &model_path,
                    target_ctx,
                    Some(gen_cmd),
                    &rx,
                    &control,
                    &mut writer,
                ) {
                    Ok(ModelLoopExit::Reload(next)) => pending = Some(next),
                    Ok(ModelLoopExit::Unloaded) => {}
                    Ok(ModelLoopExit::Quit) => break,
                    Err(err) => {
                        let msg = err.to_string();
                        let _ = writer.send(&WorkerEvent::Error {
                            id: Some(id),
                            message: &msg,
                        });
                    }
                }
            }
            WorkerCommand::Cancel { .. } => {}
            WorkerCommand::Unload => {
                let _ = writer.send(&WorkerEvent::Unloaded);
            }
            WorkerCommand::Quit => break,
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_sampler_greedy_matches_argmax_across_large_vocab_and_handles_nans() {
        let mut logits = vec![-3.5f32; 248_320];
        logits[17] = f32::NAN;
        logits[42_001] = 8.25;
        logits[200_003] = 11.75; // true argmax in middle of a 16-float chunk
        logits[248_319] = 9.5; // remainder tail

        let mut sampler = FastLogitSampler::new(0.0, 12345);
        assert_eq!(sampler.sample_logits(&logits), LlamaToken(200_003));
    }

    #[test]
    fn fast_sampler_repeat_and_presence_penalty_matches_llama_formula() {
        let mut logits = vec![-10.0f32; 128];
        // Token 5 has 10.0; after repeat=1.05 & presence=0.35 -> 10.0 / 1.05 - 0.35 = 9.1738
        // Token 9 has 9.3; unpenalized -> should overtake token 5 once token 5 is accepted.
        logits[5] = 10.0;
        logits[9] = 9.3;

        let mut sampler = FastLogitSampler::new(0.0, 1);
        assert_eq!(sampler.sample_logits(&logits), LlamaToken(5));
        sampler.accept(LlamaToken(5));
        assert_eq!(sampler.sample_logits(&logits), LlamaToken(9));
    }

    #[test]
    fn fast_sampler_stochastic_stays_within_top_k_and_min_p_support() {
        let mut logits = vec![-20.0f32; 1024];
        logits[100] = 5.0;
        logits[200] = 4.9;
        logits[300] = -5.0; // far below min_p(0.05) threshold

        let mut sampler = FastLogitSampler::new(0.3, 999);
        for _ in 0..50 {
            let tok = sampler.sample_logits(&logits);
            assert!(
                tok == LlamaToken(100) || tok == LlamaToken(200),
                "unexpected sampled token {tok:?}"
            );
        }
    }

    #[test]
    fn chatml_system_and_multi_turn_prefix_boundaries() {
        let im_start = LlamaToken(151_644);
        let mut tokens = vec![LlamaToken(1); 300];
        tokens[0] = im_start; // system
        tokens[48] = im_start; // user turn 1
        tokens[120] = im_start; // assistant turn 1
        tokens[220] = im_start; // user turn 2
        tokens[280] = im_start; // assistant turn 2

        let sys_end = find_chatml_system_prefix_len(&tokens, Some(im_start));
        assert_eq!(sys_end, Some(48));

        let multi_end = find_multi_turn_prefix_len(&tokens, Some(im_start), 48);
        assert_eq!(multi_end, Some(220));
    }

    #[test]
    fn extract_valid_utf8_prefix_streams_multibyte_emojis_cleanly() {
        let mut buf = Vec::new();
        let emoji = "hi 🚀!".as_bytes();
        // Split mid-codepoint inside 🚀 (4 bytes: F0 9F 9A 80)
        buf.extend_from_slice(&emoji[..5]); // "hi " + first 2 bytes of 🚀
        assert_eq!(extract_valid_utf8_prefix(&mut buf), "hi ");
        assert_eq!(buf.len(), 2);

        buf.extend_from_slice(&emoji[5..]); // remaining 2 bytes of 🚀 + "!"
        assert_eq!(extract_valid_utf8_prefix(&mut buf), "🚀!");
        assert!(buf.is_empty());
    }

    #[test]
    fn live_ctx_prefix_match_enforces_strict_for_generate_and_exact_for_prefill() {
        let live = vec![LlamaToken(1), LlamaToken(2), LlamaToken(3)];
        let longer = vec![LlamaToken(1), LlamaToken(2), LlamaToken(3), LlamaToken(4)];
        let diverged = vec![LlamaToken(1), LlamaToken(9), LlamaToken(3), LlamaToken(4)];

        assert_eq!(live_ctx_prefix_match_len(&live, &longer, false), 3);
        assert_eq!(live_ctx_prefix_match_len(&live, &live, false), 0);
        assert_eq!(live_ctx_prefix_match_len(&live, &live, true), 3);
        assert_eq!(live_ctx_prefix_match_len(&live, &diverged, true), 0);
        assert_eq!(live_ctx_prefix_match_len(&[], &longer, true), 0);
    }

    #[test]
    fn prefill_is_preempted_when_newer_command_seq_or_cancel_arrives() {
        let ctrl = ControlState::new();
        ctrl.latest_command_seq.store(5, Ordering::Release);
        assert!(!ctrl.is_prefill_cancelled(10, 5));
        // Newer command arrives on stdin -> seq advances to 6 -> prefill preempted immediately.
        ctrl.latest_command_seq.store(6, Ordering::Release);
        assert!(ctrl.is_prefill_cancelled(10, 5));
        assert!(!ctrl.is_prefill_cancelled(11, 6));
        // Explicit Cancel for id=11 also cancels it.
        ctrl.cancelled_id.store(11, Ordering::Relaxed);
        assert!(ctrl.is_prefill_cancelled(11, 6));
    }

    #[test]
    fn clear_stale_cancel_preserves_matching_id_and_clears_earlier_id() {
        let ctrl = ControlState::new();
        // Cancel arrives for request 42 right before Generate(42) is read -> must stay cancelled!
        ctrl.cancelled_id.store(42, Ordering::Release);
        ctrl.clear_stale_cancel(42);
        assert!(ctrl.is_cancelled(42));

        // Next request 43 arrives -> stale cancel for 42 is cleared.
        ctrl.clear_stale_cancel(43);
        assert_eq!(ctrl.cancelled_id.load(Ordering::Acquire), 0);
        assert!(!ctrl.is_cancelled(43));
    }

    #[test]
    fn needs_ctx_reload_does_not_loop_when_requested_exceeds_model_train_ctx() {
        // Model supports at most 2048 tokens; caller requests 8192 -> effective_n_ctx is 2048.
        let eff = effective_target_ctx(Some(8192), 2048);
        assert_eq!(eff, 2048);
        assert!(
            !needs_ctx_reload(Some(8192), eff, 2048),
            "must not reload infinitely when already loaded at model_n_ctx_train"
        );
        // When loaded at 2048 on a 16384-ctx model and caller asks for 8192, reload IS needed.
        assert!(needs_ctx_reload(Some(8192), 2048, 16384));
        assert!(!needs_ctx_reload(Some(4096), 8192, 16384));
    }
}
