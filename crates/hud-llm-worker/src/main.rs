//! Isolated `llama.cpp` inference worker (`computer-hud-llm`) for Computer HUD.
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
use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams};
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use serde::{Deserialize, Serialize};

const DEFAULT_N_CTX: u32 = 8192;
const MIN_N_CTX: u32 = 1024;
const MAX_N_CTX: u32 = 16384;
const PROMPT_BATCH_SIZE: usize = 512;

#[derive(Debug, Deserialize)]
#[serde(tag = "cmd", rename_all = "camelCase")]
enum WorkerCommand {
    Load {
        #[serde(rename = "modelPath")]
        model_path: String,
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
    shutdown: AtomicBool,
}

impl ControlState {
    fn new() -> Self {
        Self {
            cancelled_id: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
        }
    }

    fn is_cancelled(&self, id: u64) -> bool {
        self.shutdown.load(Ordering::Relaxed)
            || (id != 0 && self.cancelled_id.load(Ordering::Relaxed) == id)
    }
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
    Reload(WorkerCommand),
    Unloaded,
    Quit,
}

fn clamp_n_ctx(requested: Option<u32>) -> u32 {
    requested
        .unwrap_or(DEFAULT_N_CTX)
        .clamp(MIN_N_CTX, MAX_N_CTX)
}

fn preferred_threads() -> i32 {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    #[cfg(target_os = "macos")]
    let target = cpus.clamp(2, 6);
    #[cfg(not(target_os = "macos"))]
    let target = (cpus / 2).max(2).min(8);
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

fn build_sampler(n_vocab: i32, temperature: f32) -> LlamaSampler {
    let mut chain = Vec::with_capacity(6);
    // Light repeat + presence penalties curb repetitive loops on Qwen3.5 direct-answer mode.
    chain.push(LlamaSampler::penalties(n_vocab, 64, 1.05, 0.0, 0.35));
    if temperature <= 0.05 {
        chain.push(LlamaSampler::greedy());
    } else {
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| (d.as_nanos() & 0xFFFF_FFFF) as u32)
            .unwrap_or(42);
        chain.push(LlamaSampler::top_k(20));
        chain.push(LlamaSampler::top_p(0.85, 1));
        chain.push(LlamaSampler::min_p(0.05, 1));
        chain.push(LlamaSampler::temp(temperature));
        chain.push(LlamaSampler::dist(seed));
    }
    LlamaSampler::chain_simple(chain)
}

fn truncate_prompt_tokens(
    mut tokens: Vec<llama_cpp_2::token::LlamaToken>,
    max_prompt_tokens: usize,
) -> Vec<llama_cpp_2::token::LlamaToken> {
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

fn run_generate(
    model: &LlamaModel,
    ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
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
    ctx.clear_kv_cache();

    let vocab = model.vocab();
    // Prompt already contains ChatML control tags (<|im_start|>, <|im_end|>, <think>, etc.).
    let raw_tokens = vocab.tokenize(prompt.as_bytes(), false, true);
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
    let prompt_tokens = truncate_prompt_tokens(raw_tokens, max_prompt_tokens);
    let prompt_token_count = prompt_tokens.len();

    let batch_cap = (ctx.n_batch() as usize).clamp(64, PROMPT_BATCH_SIZE);
    let mut batch = LlamaBatch::new(batch_cap, 1);

    // Prefill prompt in chunks so large prompts never exceed `n_batch` and cancellation stays responsive.
    let mut pos: i32 = 0;
    for chunk in prompt_tokens.chunks(batch_cap) {
        if control.is_cancelled(id) {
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
        batch.clear();
        for &tok in chunk {
            let is_last_prompt_token = (pos as usize) + 1 == prompt_token_count;
            batch
                .add(tok, pos, &[0], is_last_prompt_token)
                .map_err(|e| anyhow!("llama batch add failed during prefill: {e}"))?;
            pos += 1;
        }
        ctx.decode(&mut batch)
            .map_err(|e| anyhow!("llama decode failed during prompt prefill: {e}"))?;
    }

    let mut sampler = build_sampler(model.n_vocab(), temperature);
    let mut pending_utf8: Vec<u8> = Vec::with_capacity(64);
    let mut full_text = String::new();
    let mut generated_tokens: u32 = 0;
    let mut ttft_ms: Option<u64> = None;
    let mut cancelled = false;
    let mut last_logits_idx = batch.n_tokens() - 1;

    for _ in 0..clamped_max_tokens {
        if control.is_cancelled(id) {
            cancelled = true;
            break;
        }

        let next_token = sampler.sample(ctx, last_logits_idx);
        sampler.accept(next_token);

        if vocab.is_eog(next_token) {
            break;
        }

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
                break;
            }
            writer.send(&WorkerEvent::Delta { id, text: &piece })?;
        }

        generated_tokens += 1;

        if (pos as usize) + 1 >= ctx_cap {
            break;
        }

        batch.clear();
        batch
            .add(next_token, pos, &[0], true)
            .map_err(|e| anyhow!("llama batch add failed during decode: {e}"))?;
        pos += 1;
        ctx.decode(&mut batch)
            .map_err(|e| anyhow!("llama decode failed during generation: {e}"))?;
        last_logits_idx = 0;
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
    initial_generate: Option<WorkerCommand>,
    rx: &mpsc::Receiver<WorkerCommand>,
    control: &ControlState,
    writer: &mut EventWriter,
) -> Result<ModelLoopExit> {
    if !Path::new(model_path).is_file() {
        return Err(anyhow!("GGUF model file not found: {model_path}"));
    }

    let load_started = Instant::now();
    let gpu_layers = if cfg!(target_os = "macos") || backend.supports_gpu_offload() {
        999
    } else {
        0
    };
    let model_params = LlamaModelParams::default()
        .with_n_gpu_layers(gpu_layers)
        .with_use_mmap(true);
    let model = LlamaModel::load_from_file(backend, model_path, &model_params)
        .with_context(|| format!("failed to load GGUF model {model_path}"))?;

    let effective_n_ctx = n_ctx.min(model.n_ctx_train().max(MIN_N_CTX));
    let threads = preferred_threads();
    let ctx_params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(effective_n_ctx))
        .with_n_batch(PROMPT_BATCH_SIZE as u32)
        .with_n_ubatch(PROMPT_BATCH_SIZE as u32)
        .with_type_k(KvCacheType::Q8_0)
        .with_type_v(KvCacheType::Q8_0)
        .with_n_threads(threads)
        .with_n_threads_batch(threads);
    let mut ctx = model
        .new_context(backend, ctx_params)
        .context("failed to create llama.cpp context")?;

    let load_ms = load_started.elapsed().as_millis() as u64;
    writer.send(&WorkerEvent::Loaded {
        model_path,
        n_ctx: effective_n_ctx,
        load_ms,
    })?;

    let mut pending_cmd = initial_generate;

    loop {
        let cmd = match pending_cmd.take() {
            Some(c) => c,
            None => match rx.recv() {
                Ok(c) => c,
                Err(_) => return Ok(ModelLoopExit::Quit),
            },
        };

        match cmd {
            WorkerCommand::Load {
                model_path: req_path,
                n_ctx: req_ctx,
            } => {
                let target_ctx = clamp_n_ctx(req_ctx);
                if req_path == model_path && target_ctx <= effective_n_ctx {
                    writer.send(&WorkerEvent::Loaded {
                        model_path,
                        n_ctx: effective_n_ctx,
                        load_ms: 0,
                    })?;
                } else {
                    return Ok(ModelLoopExit::Reload(WorkerCommand::Load {
                        model_path: req_path,
                        n_ctx: req_ctx,
                    }));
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
                let target_ctx = clamp_n_ctx(req_ctx);
                if req_path != model_path || target_ctx > effective_n_ctx {
                    return Ok(ModelLoopExit::Reload(WorkerCommand::Generate {
                        id,
                        model_path: req_path,
                        prompt,
                        temperature,
                        max_tokens,
                        n_ctx: req_ctx,
                    }));
                }
                if let Err(err) = run_generate(
                    &model,
                    &mut ctx,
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
    if std::env::var_os("COMPUTER_HUD_LLM_DEBUG").is_none() {
        backend.void_logs();
    }

    let control = Arc::new(ControlState::new());
    let (tx, rx) = mpsc::channel::<WorkerCommand>();

    // Dedicated stdin reader so Cancel and Quit/EOF are observed immediately during generation.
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
                        reader_control.shutdown.store(true, Ordering::Relaxed);
                        let _ = tx.send(WorkerCommand::Quit);
                        break;
                    }
                    Ok(cmd) => {
                        if let WorkerCommand::Generate { id, .. } = &cmd {
                            // Clear any stale cancel state for a different id.
                            let _ = reader_control.cancelled_id.compare_exchange(
                                *id,
                                0,
                                Ordering::Relaxed,
                                Ordering::Relaxed,
                            );
                        }
                        if tx.send(cmd).is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        eprintln!("computer-hud-llm: invalid command JSON: {err}");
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

    let mut pending: Option<WorkerCommand> = None;

    loop {
        let cmd = match pending.take() {
            Some(c) => c,
            None => match rx.recv() {
                Ok(c) => c,
                Err(_) => break,
            },
        };

        match cmd {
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
            WorkerCommand::Generate {
                id,
                model_path,
                prompt,
                temperature,
                max_tokens,
                n_ctx,
            } => {
                let target_ctx = clamp_n_ctx(n_ctx);
                let gen_cmd = WorkerCommand::Generate {
                    id,
                    model_path: model_path.clone(),
                    prompt,
                    temperature,
                    max_tokens,
                    n_ctx,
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
