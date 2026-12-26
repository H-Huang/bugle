// The TTS `say` + live cassette helpers are macOS-only, while the core dictation tests run on all OSes.
#![cfg_attr(not(target_os = "macos"), allow(dead_code, unused_imports))]

use hud_devtools::live_dictation::{
    apply_tail_edit, find_speech_onset_sample, is_ptt_noise, FinalAudioPlan, LiveDictationEngine,
    MIN_LIVE_WINDOW_SAMPLES,
};
use perception::audio::process_mic_pcm;
use perception::transcribe_embedded_whisper_pcm_with_options;
use serde::{Deserialize, Serialize};
use shared_types::{SttConfig, SttProviderKind};
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Compiled source hashes of `whisper.rs` and `silero_vad.rs` so ANY edit to Whisper decoding,
/// prompt handling, Silero VAD gating, or hallucination filtering automatically invalidates
/// cached Whisper outputs.
const WHISPER_RS_SOURCE: &str = include_str!("../../perception/src/whisper.rs");
const SILERO_VAD_RS_SOURCE: &str = include_str!("../../perception/src/silero_vad.rs");

fn fnv1a_64_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn fnv1a_128_pcm(pcm: &[f32]) -> u128 {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &s in pcm {
        let bits = s.to_bits() as u64;
        h1 ^= bits & 0xFFFF_FFFF;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 ^= bits.rotate_left(17);
        h2 = h2.wrapping_mul(0x0000_0100_0000_01b3);
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

fn e2e_cache_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("computer-hud")
        .join("test-fixtures")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedWhisperPass {
    text: String,
    infer_ms: f64,
    model_used: String,
}

struct WhisperCassette {
    path: PathBuf,
    live_only: bool,
    whisper_code_hash: u64,
    entries: Mutex<HashMap<String, CachedWhisperPass>>,
    dirty: Mutex<bool>,
    hits: std::sync::atomic::AtomicUsize,
    misses: std::sync::atomic::AtomicUsize,
}

impl WhisperCassette {
    fn load() -> Arc<Self> {
        let live_only = matches!(
            std::env::var("HUD_E2E_LIVE").as_deref(),
            Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes")
        );
        let path = e2e_cache_dir().join("whisper-cassette-v1.json");
        let entries: HashMap<String, CachedWhisperPass> = if !live_only && path.exists() {
            std::fs::read(&path)
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok())
                .unwrap_or_default()
        } else {
            HashMap::new()
        };
        Arc::new(Self {
            path,
            live_only,
            whisper_code_hash: fnv1a_64_bytes(WHISPER_RS_SOURCE.as_bytes())
                ^ fnv1a_64_bytes(SILERO_VAD_RS_SOURCE.as_bytes()).rotate_left(13),
            entries: Mutex::new(entries),
            dirty: Mutex::new(false),
            hits: std::sync::atomic::AtomicUsize::new(0),
            misses: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    fn key(&self, stt_cfg: &SttConfig, use_streaming_model: bool, streaming_mode: bool, pcm: &[f32]) -> String {
        let model = if use_streaming_model {
            stt_cfg.streaming_model.as_deref().unwrap_or(&stt_cfg.model)
        } else {
            &stt_cfg.model
        };
        let pcm_hash = fnv1a_128_pcm(pcm);
        format!(
            "{:016x}:{}:{}:{}:{}:{:032x}",
            self.whisper_code_hash,
            model,
            stt_cfg.language,
            streaming_mode as u8,
            pcm.len(),
            pcm_hash
        )
    }

    async fn transcribe(
        &self,
        stt_cfg: &SttConfig,
        pcm: Vec<f32>,
        use_streaming_model: bool,
        streaming_mode: bool,
    ) -> (String, f64, String) {
        let k = self.key(stt_cfg, use_streaming_model, streaming_mode, &pcm);
        if !self.live_only {
            if let Some(hit) = self.entries.lock().unwrap().get(&k).cloned() {
                self.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return (hit.text, hit.infer_ms, hit.model_used);
            }
        }
        self.misses.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (text, infer_ms, model_used) = transcribe_embedded_whisper_pcm_with_options(
            stt_cfg,
            pcm,
            None,
            use_streaming_model,
            streaming_mode,
            None,
            |_| {},
        )
        .await
        .expect("Whisper pass failed");

        let mut guard = self.entries.lock().unwrap();
        guard.insert(
            k,
            CachedWhisperPass {
                text: text.clone(),
                infer_ms,
                model_used: model_used.clone(),
            },
        );
        *self.dirty.lock().unwrap() = true;
        (text, infer_ms, model_used)
    }

    fn save_if_dirty(&self) {
        if !*self.dirty.lock().unwrap() {
            return;
        }
        if let Some(parent) = self.path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        // Merge with any existing entries on disk (safe across parallel shard runs).
        let mut merged: HashMap<String, CachedWhisperPass> = if self.path.exists() {
            std::fs::read(&self.path)
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok())
                .unwrap_or_default()
        } else {
            HashMap::new()
        };
        for (k, v) in self.entries.lock().unwrap().iter() {
            merged.insert(k.clone(), v.clone());
        }
        let tmp = self
            .path
            .with_extension(format!("json.tmp.{}", std::process::id()));
        if let Ok(bytes) = serde_json::to_vec(&merged) {
            if std::fs::write(&tmp, bytes).is_ok() {
                let _ = std::fs::rename(&tmp, &self.path);
            }
        }
    }
}

#[derive(Debug)]
struct SimulationReport {
    scenario: String,
    expected: String,
    live_app_text: String,
    final_app_text: String,
    final_hud_text: String,
    passes: usize,
    skipped_idle_passes: usize,
    rollover_count: usize,
    locked_anchor_fallbacks: usize,
    first_word_latency_ms: Option<f64>,
    total_backspaces: usize,
    avg_infer_ms: f64,
    p95_infer_ms: f64,
    live_wer: f64,
    wer: f64,
    pass_logs: Vec<String>,
    sync_violations: Vec<String>,
}

fn normalize_words(s: &str) -> Vec<String> {
    s.split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric() || *c == '\'')
                .collect::<String>()
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

/// Computes Word Error Rate (Levenshtein edit distance over normalized words / reference length).
fn word_error_rate(reference: &str, hypothesis: &str) -> f64 {
    let r = normalize_words(reference);
    let h = normalize_words(hypothesis);
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { 1.0 };
    }
    let mut dp = vec![vec![0usize; h.len() + 1]; r.len() + 1];
    for (i, row) in dp.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=r.len() {
        for j in 1..=h.len() {
            let cost = if r[i - 1] == h[j - 1] { 0 } else { 1 };
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
        }
    }
    dp[r.len()][h.len()] as f64 / r.len() as f64
}

/// Decodes a standard 16-bit PCM mono WAV file into f32 samples in [-1.0, 1.0].
fn decode_wav_i16_mono(path: &PathBuf) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read synthesized wav");
    assert!(bytes.len() > 44 && &bytes[0..4] == b"RIFF", "invalid WAV header");
    // Locate the "data" subchunk (macOS afconvert may include FLLR/JUNK chunks before data).
    let mut offset = 12usize;
    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        offset += 8;
        if chunk_id == b"data" {
            let end = (offset + chunk_size).min(bytes.len());
            let mut pcm = Vec::with_capacity((end - offset) / 2);
            for frame in bytes[offset..end].as_chunks::<2>().0 {
                let sample = i16::from_le_bytes(*frame);
                pcm.push(sample as f32 / 32768.0);
            }
            return pcm;
        }
        offset = offset.saturating_add(chunk_size + (chunk_size % 2));
    }
    panic!("no data chunk found in WAV {}", path.display());
}

/// Synthesizes real spoken 16kHz mono PCM audio using macOS `say` + `afconvert`,
/// caching the resulting WAV by `(voice, rate_wpm, phrase)` in `~/Library/Caches/computer-hud/test-fixtures/synth/`
/// so repeated E2E runs skip ~10s of serial TTS subprocess overhead.
#[cfg(target_os = "macos")]
fn synthesize_speech_pcm_16k(phrase: &str, rate_wpm: u32) -> Vec<f32> {
    let synth_dir = e2e_cache_dir().join("synth");
    let _ = std::fs::create_dir_all(&synth_dir);
    let key = format!("Samantha:{rate_wpm}:{phrase}");
    let hash = fnv1a_64_bytes(key.as_bytes());
    let cached_wav = synth_dir.join(format!("{hash:016x}.wav"));
    if cached_wav.exists() {
        return decode_wav_i16_mono(&cached_wav);
    }

    let uid = uuid::Uuid::new_v4();
    let aiff = synth_dir.join(format!("{uid}.aiff"));
    let tmp_wav = synth_dir.join(format!("{uid}.wav"));

    let status = Command::new("say")
        .args(["-v", "Samantha", "-r", &rate_wpm.to_string(), "-o"])
        .arg(&aiff)
        .arg(phrase)
        .status()
        .expect("run macOS say");
    assert!(status.success(), "macOS say failed for phrase: {phrase}");

    let status = Command::new("afconvert")
        .args(["-f", "WAVE", "-d", "LEI16@16000", "-c", "1"])
        .arg(&aiff)
        .arg(&tmp_wav)
        .status()
        .expect("run afconvert");
    assert!(status.success(), "afconvert failed");

    let pcm = decode_wav_i16_mono(&tmp_wav);
    let _ = std::fs::remove_file(&aiff);
    let _ = std::fs::rename(&tmp_wav, &cached_wav);
    pcm
}

/// Generates deterministic low-level ambient room noise (RMS ~0.003, matching a quiet MacBook mic).
fn ambient_noise(duration_secs: f32, amplitude: f32) -> Vec<f32> {
    let n = (duration_secs * 16_000.0) as usize;
    let mut out = Vec::with_capacity(n);
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for _ in 0..n {
        // Simple deterministic xorshift64* PRNG
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let v = ((state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as f32 / u32::MAX as f32) * 2.0
            - 1.0;
        out.push(v * amplitude);
    }
    out
}

fn mix_ambient_floor(pcm: &[f32], amplitude: f32) -> Vec<f32> {
    let noise = ambient_noise(pcm.len() as f32 / 16_000.0, amplitude);
    pcm.iter()
        .enumerate()
        .map(|(i, s)| (s + noise.get(i).copied().unwrap_or(0.0)).clamp(-1.0, 1.0))
        .collect()
}

/// Generates realistic sustained rapid mechanical keyboard typing (~11 keys/sec, `peak ~ amp`,
/// multi-frame percussive bottom-out + keycap bounce) that deliberately trips energy-only RMS/peak
/// gates (`>= 4` consecutive 20ms frames) so tests prove Silero VAD rejects real typing clatter.
fn synthesize_mechanical_typing_pcm(duration_secs: f32, amp: f32) -> Vec<f32> {
    let total = (duration_secs * 16_000.0) as usize;
    let mut out = ambient_noise(duration_secs, 0.0025);
    let mut state: u64 = 0xD1B5_4A32_D192_ED03;
    let mut next_prng = || -> f32 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        ((state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let mut cursor = 400usize;
    let key_spacings = [1_280usize, 1_440, 1_120, 1_600, 1_200, 1_520];
    let mut key_idx = 0usize;
    while cursor < total {
        // Each mechanical keystroke has an initial switch click + ~75ms keycap/chassis thock tail.
        let strike_len = 1_200usize.min(total - cursor); // 75ms
        for i in 0..strike_len {
            let t = i as f32 / 16_000.0;
            let click_env = (-t * 140.0).exp();
            let thock_env = (-t * 32.0).exp();
            let noise_burst = next_prng();
            let click = noise_burst * click_env * 0.70;
            let chassis = ((2.0 * std::f32::consts::PI * 1_950.0 * t).sin() * 0.35
                + (2.0 * std::f32::consts::PI * 3_800.0 * t).sin() * 0.25)
                * thock_env;
            let sample = amp * (click + chassis);
            out[cursor + i] = (out[cursor + i] + sample).clamp(-1.0, 1.0);
        }
        cursor = cursor.saturating_add(key_spacings[key_idx % key_spacings.len()]);
        key_idx += 1;
    }
    out
}

fn load_active_stt_config() -> SttConfig {
    let model = std::env::var("HUD_E2E_MODEL").unwrap_or_else(|_| "large-v3-turbo".to_string());
    let streaming_model =
        std::env::var("HUD_E2E_STREAMING_MODEL").unwrap_or_else(|_| "small.en-q5_1".to_string());
    SttConfig {
        provider: SttProviderKind::LocalWhisper,
        model,
        streaming_model: Some(streaming_model),
        base_url: None,
        whisper_bin_path: None,
        whisper_model_path: None,
        language: "en-US".to_string(),
        input_device: None,
        enable_vad: false,
        vad_threshold: 0.025,
        ..SttConfig::default()
    }
}

/// Runs the EXACT production `LiveDictationEngine` + real embedded Whisper model against a PCM stream,
/// advancing audio in fixed deterministic live increments (`HUD_E2E_STEP_MS`, default 200ms matching
/// M4 Max live streaming cadence), applying every `(backspaces, insert)` delta to a simulated
/// focused-app text buffer, and verifying HUD preview ↔ target app synchronization on every pass and stop.
async fn run_live_dictation_simulation(
    scenario: &str,
    expected: &str,
    full_pcm_16k: &[f32],
    stt_cfg: &SttConfig,
    cassette: &WhisperCassette,
    step_ms: f64,
) -> SimulationReport {
    hud_devtools::live_dictation::register_perception_vad();
    let dual_model = perception::is_dual_model_active(stt_cfg);
    let mut engine = LiveDictationEngine::new(dual_model)
        .with_noise_gate(stt_cfg.vad_threshold)
        .with_silero_vad(true);
    // Run the exact production mic DSP (100 Hz HPF + soft noise gate + speech-only bounded gain)
    // on every simulated snapshot & final stop buffer so the E2E suite verifies real mic behavior.
    let mut processed_full = full_pcm_16k.to_vec();
    process_mic_pcm(&mut processed_full, stt_cfg.vad_threshold);
    let full_pcm_16k = processed_full.as_slice();
    let mut target_app_buffer = String::new();
    let mut latest_hud_text = String::new();
    let mut total_backspaces = 0usize;
    let mut infer_times_ms = Vec::new();
    let mut pass_logs = Vec::new();
    let mut sync_violations = Vec::new();

    let speech_onset_sample = find_speech_onset_sample(full_pcm_16k);
    let mut first_word_latency_ms: Option<f64> = None;

    // Mirror production polling (`lib.rs` 40ms granularity, starting at 250ms buffer).
    let mut cursor_samples: usize = MIN_LIVE_WINDOW_SAMPLES.min(full_pcm_16k.len());
    let mut pass_idx = 0usize;

    loop {
        let current_slice = &full_pcm_16k[..cursor_samples];
        if let Some(window) = engine.slice_window(current_slice) {
            let pcm_window = window.to_vec();
            let (raw_transcript, infer_ms, model_used) = cassette
                .transcribe(stt_cfg, pcm_window, true, true)
                .await;

            pass_idx += 1;
            infer_times_ms.push(infer_ms);

            if let Some(plan) = engine.plan_pass(cursor_samples, &raw_transcript) {
                if let Some((bs, ref ins)) = plan.delta {
                    total_backspaces += bs;
                    target_app_buffer = apply_tail_edit(&target_app_buffer, bs, ins);
                    if first_word_latency_ms.is_none() && !target_app_buffer.trim().is_empty() {
                        if let Some(onset) = speech_onset_sample {
                            let audio_elapsed_ms =
                                cursor_samples.saturating_sub(onset) as f64 / 16.0;
                            first_word_latency_ms = Some(audio_elapsed_ms + infer_ms);
                        }
                    }
                }
                let hud_preview = engine.commit_pass(&plan, plan.delta.is_some());
                latest_hud_text = hud_preview.clone();

                // INVARIANT 1: Engine's shadow buffer must match the simulated focused app buffer identically.
                if engine.typed_text != target_app_buffer {
                    sync_violations.push(format!(
                        "pass #{pass_idx}: engine.typed_text {:?} != target_app_buffer {:?}",
                        engine.typed_text, target_app_buffer
                    ));
                }

                // INVARIANT 2: HUD preview must match the focused app buffer 1:1 on EVERY pass
                // (zero speculative word lead/lag or unconfirmed opening hallucinations).
                if hud_preview != target_app_buffer {
                    sync_violations.push(format!(
                        "pass #{pass_idx}: HUD preview {:?} != target app {:?}",
                        hud_preview, target_app_buffer
                    ));
                }

                pass_logs.push(format!(
                    "  [pass #{pass_idx:02} @ {:5.2}s | {infer_ms:4.0}ms | {model_used}] raw={:?} | delta={:?} | app={:?} | hud={:?}",
                    cursor_samples as f64 / 16_000.0,
                    raw_transcript.trim(),
                    plan.delta,
                    target_app_buffer,
                    hud_preview
                ));
            } else {
                pass_logs.push(format!(
                    "  [pass #{pass_idx:02} @ {:5.2}s | {infer_ms:4.0}ms | {model_used}] raw={:?} (ignored noise/empty)",
                    cursor_samples as f64 / 16_000.0,
                    raw_transcript.trim(),
                ));
            }

            if cursor_samples >= full_pcm_16k.len() {
                break;
            }
            // Advance audio timeline by a fixed deterministic step (default 200ms, mirroring real-time
            // M4 Max GPU cadence without wall-clock jitter flaking pass boundaries or cache keys).
            let step_samples = ((step_ms / 1000.0) * 16_000.0) as usize;
            cursor_samples = (cursor_samples + step_samples).min(full_pcm_16k.len());
        } else {
            if cursor_samples >= full_pcm_16k.len() {
                break;
            }
            // Mirror production 40ms (640 samples) fast poll when waiting for speech onset or during idle pause.
            cursor_samples = (cursor_samples + 640).min(full_pcm_16k.len());
        }
    }

    // Snapshot always-on live text BEFORE final stop reconciliation so live drops are visible.
    let live_app_text = target_app_buffer.clone();
    let live_wer = word_error_rate(expected, &live_app_text);

    // Final stop reconciliation (exact mirror of `spawn_stop_voice_and_route`).
    let final_raw = match engine.plan_final_audio(full_pcm_16k) {
        FinalAudioPlan::ReuseText(text) => {
            pass_logs.push(format!("  [STOP reused 0ms] text={text:?}"));
            text
        }
        FinalAudioPlan::RunWhisper { prefix, pcm_slice } => {
            let (text, ms, model_used) = cassette
                .transcribe(stt_cfg, pcm_slice.to_vec(), false, false)
                .await;
            let merged = match prefix {
                Some(ref p) if !is_ptt_noise(&text) => {
                    engine.merge_prefix_with_window(p, text.trim())
                }
                Some(ref p) => p.clone(),
                None => text.clone(),
            };
            pass_logs.push(format!(
                "  [STOP final pass | {ms:4.0}ms | {model_used} | slice={:.2}s] raw={:?} -> merged={:?}",
                pcm_slice.len() as f64 / 16_000.0,
                text.trim(),
                merged.trim()
            ));
            merged
        }
    };

    if let Some(final_plan) = engine.plan_final_diff(&final_raw) {
        if let Some((bs, ref ins)) = final_plan.delta {
            total_backspaces += bs;
            target_app_buffer = apply_tail_edit(&target_app_buffer, bs, ins);
            latest_hud_text = apply_tail_edit(&engine.typed_text, bs, ins);
            pass_logs.push(format!(
                "  [STOP delta] delta=({bs}, {ins:?}) -> app={target_app_buffer:?} | hud={latest_hud_text:?}"
            ));
        } else if !engine.typed_text.is_empty() {
            latest_hud_text = engine.typed_text.clone();
        } else {
            latest_hud_text = final_plan.final_text;
        }
    } else if !engine.typed_text.is_empty() {
        latest_hud_text = engine.typed_text.clone();
    }

    // INVARIANT 3: Final HUD text MUST match target app text character-for-character!
    if latest_hud_text != target_app_buffer {
        sync_violations.push(format!(
            "FINAL MISMATCH: hud={latest_hud_text:?} != app={target_app_buffer:?}"
        ));
    }

    let avg_infer_ms = if infer_times_ms.is_empty() {
        0.0
    } else {
        infer_times_ms.iter().sum::<f64>() / infer_times_ms.len() as f64
    };
    let p95_infer_ms = if infer_times_ms.is_empty() {
        0.0
    } else {
        let mut sorted = infer_times_ms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((sorted.len() as f64 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(sorted.len() - 1);
        sorted[idx]
    };
    let wer = word_error_rate(expected, &target_app_buffer);

    SimulationReport {
        scenario: scenario.to_string(),
        expected: expected.to_string(),
        live_app_text,
        final_app_text: target_app_buffer,
        final_hud_text: latest_hud_text,
        passes: pass_idx,
        skipped_idle_passes: engine.skipped_idle_passes,
        rollover_count: engine.rollover_events.len(),
        locked_anchor_fallbacks: engine.locked_anchor_fallbacks,
        first_word_latency_ms,
        total_backspaces,
        avg_infer_ms,
        p95_infer_ms,
        live_wer,
        wer,
        pass_logs,
        sync_violations,
    }
}

fn print_report(r: &SimulationReport) {
    println!("\n=== E2E Scenario: {} ===", r.scenario);
    println!("  Expected : {:?}", r.expected);
    if r.live_app_text != r.final_app_text {
        println!("  Live Text: {:?}", r.live_app_text);
    }
    println!("  App Text : {:?}", r.final_app_text);
    println!("  HUD Text : {:?}", r.final_hud_text);
    let fw = r
        .first_word_latency_ms
        .map(|ms| format!("{ms:.0}ms"))
        .unwrap_or_else(|| "n/a".to_string());
    println!(
        "  Metrics  : passes={} (skipped_idle={}, rollovers={}, anchor_fb={}) | first_word={} | avg_infer={:.0}ms | p95={:.0}ms | total_bs={} | live_WER={:.1}% | WER={:.1}%",
        r.passes,
        r.skipped_idle_passes,
        r.rollover_count,
        r.locked_anchor_fallbacks,
        fw,
        r.avg_infer_ms,
        r.p95_infer_ms,
        r.total_backspaces,
        r.live_wer * 100.0,
        r.wer * 100.0
    );
    for line in &r.pass_logs {
        println!("{line}");
    }
    if !r.sync_violations.is_empty() {
        println!("  SYNC VIOLATIONS:");
        for v in &r.sync_violations {
            println!("    - {v}");
        }
    }
}

/// Fast deterministic test (runs on every `cargo test`) validating `LiveDictationEngine` invariants
/// across revisions, punctuation flips, repeated words, and HUD/target synchronization.
#[test]
fn live_dictation_engine_maintains_hud_and_target_sync_across_revisions() {
    let mut engine = LiveDictationEngine::new(false);
    let mut app_buf = String::new();

    // Simulate realistic streaming passes including punctuation wobble and a momentary shorter pass.
    let passes = [
        (8_000, "Test."),
        (16_000, "Test. Test."),
        (24_000, "Test test test."),
        (32_000, "Test"), // momentary glitchy shorter pass must NOT erase already-typed text or shrink HUD
        (40_000, "Test test test test."),
        (48_000, "Test test test test."),
    ];

    for (samples, raw) in passes {
        if let Some(plan) = engine.plan_pass(samples, raw) {
            if let Some((bs, ref ins)) = plan.delta {
                app_buf = apply_tail_edit(&app_buf, bs, ins);
            }
            let hud = engine.commit_pass(&plan, plan.delta.is_some());
            assert_eq!(engine.typed_text, app_buf);
            assert_eq!(
                hud, app_buf,
                "HUD {hud:?} drifted from app_buf {app_buf:?} on raw={raw:?}"
            );
        }
    }

    let final_plan = engine
        .plan_final_diff("Test test test test.")
        .expect("final plan");
    if let Some((bs, ref ins)) = final_plan.delta {
        app_buf = apply_tail_edit(&app_buf, bs, ins);
    }
    let final_hud = if let Some((bs, ref ins)) = final_plan.delta {
        apply_tail_edit(&engine.typed_text, bs, ins)
    } else {
        engine.typed_text.clone()
    };
    assert_eq!(app_buf, final_hud);
    assert_eq!(normalize_words(&app_buf), vec!["test", "test", "test", "test"]);
}

#[test]
fn live_dictation_engine_skips_opening_and_idle_pause_silence_passes() {
    let mut engine = LiveDictationEngine::new(true);

    // 1. 1.0s of pure ambient noise -> speech onset NOT detected -> 0 GPU passes.
    let mut pcm = ambient_noise(1.0, 0.003);
    assert!(engine.slice_window(&pcm).is_none());
    assert!(!engine.speech_onset_detected);

    // 2. Add only 100ms of speech after onset -> still waits until 350ms so Pass #1 isn't wasted.
    pcm.extend(vec![0.12f32; 1_600]);
    assert!(engine.slice_window(&pcm).is_none());
    assert!(!engine.speech_onset_detected);

    // 3. Add another 300ms of speech (400ms total after onset) -> triggers Pass #1 and trims dead lead-in!
    pcm.extend(vec![0.12f32; 4_800]);
    let w = engine.slice_window(&pcm).expect("window ready after 350ms speech");
    assert!(engine.speech_onset_detected);
    assert!(
        engine.window_start_sample >= 12_000,
        "expected dead 1.0s lead-in to be trimmed with 200ms pre-roll, got {}",
        engine.window_start_sample
    );
    assert!(w.len() < pcm.len());

    // 4. Stabilize transcript across 2 identical passes so trailing word is pause-committed.
    let p1 = engine.plan_pass(pcm.len(), "Hello world").unwrap();
    engine.commit_pass(&p1, false);
    pcm.extend(ambient_noise(0.25, 0.002));
    assert!(engine.slice_window(&pcm).is_some(), "must allow 2nd confirmation pass before idling");
    let p2 = engine.plan_pass(pcm.len(), "Hello world").unwrap();
    engine.commit_pass(&p2, p2.delta.is_some());
    assert_eq!(engine.stable_same_passes, 1);

    // 5. During a silent pause after stabilization, GPU passes MUST be skipped!
    pcm.extend(ambient_noise(0.5, 0.002));
    assert!(engine.slice_window(&pcm).is_none());
    assert_eq!(engine.skipped_idle_passes, 1);

    // 6. Isolated 20–40ms keyboard/mouse clicks must NOT wake up Whisper during always-on idle!
    pcm.extend(vec![0.14f32; 320]); // 20ms keypress impulse
    pcm.extend(ambient_noise(0.25, 0.002));
    assert!(
        engine.slice_window(&pcm).is_none(),
        "isolated 20ms keypress must not wake Whisper during idle pause"
    );

    // 7. The instant >= 60ms of sustained speech arrives, slice_window wakes up immediately!
    pcm.extend(vec![0.10f32; 960]); // 60ms sustained speech
    assert!(engine.slice_window(&pcm).is_some());
}

#[test]
fn live_dictation_always_on_ignores_keyboard_clicks_and_breaths() {
    let mut engine = LiveDictationEngine::new(true);

    // 1. Opening always-on idle with keyboard clicks (20–35ms), mouse clicks, and light breaths
    //    must NEVER latch speech onset or wake Whisper.
    let mut pcm = ambient_noise(0.5, 0.003);
    for _ in 0..6 {
        pcm.extend(vec![0.16f32; 280]); // 17.5ms sharp keypress
        pcm.extend(ambient_noise(0.35, 0.0035));
        assert!(engine.slice_window(&pcm).is_none());
    }
    // Light breath puff (peak 0.021, rms ~0.006, 120ms) -> still below sustained speech floor.
    pcm.extend(ambient_noise(0.12, 0.006));
    pcm.extend(ambient_noise(0.40, 0.003));
    assert!(engine.slice_window(&pcm).is_none());
    assert!(!engine.speech_onset_detected);

    // 2. Real spoken utterance wakes up cleanly and commits.
    pcm.extend(vec![0.14f32; 16_000]); // 1.0s real speech
    assert!(engine.slice_window(&pcm).is_some());
    let p1 = engine.plan_pass(pcm.len(), "Deploy the fix").unwrap();
    engine.commit_pass(&p1, p1.delta.is_some());
    pcm.extend(ambient_noise(0.25, 0.003));
    let p2 = engine.plan_pass(pcm.len(), "Deploy the fix").unwrap();
    engine.commit_pass(&p2, p2.delta.is_some());
    assert_eq!(engine.typed_text, "Deploy the fix");

    // 3. Long always-on pause (3s) peppered with keyboard clicks & a brief 60ms desk thump
    //    must NOT roll a fresh window or wake Whisper!
    let orig_window_start = engine.window_start_sample;
    for i in 0..10 {
        if i % 2 == 0 {
            pcm.extend(vec![0.18f32; 300]); // 19ms mechanical keyclick
        } else if i == 5 {
            pcm.extend(vec![0.09f32; 960]); // brief 60ms desk bump followed by silence
        }
        pcm.extend(ambient_noise(0.30, 0.0035));
        assert!(
            engine.slice_window(&pcm).is_none(),
            "idle pause click/thump #{i} must not wake Whisper"
        );
    }
    assert_eq!(
        engine.window_start_sample, orig_window_start,
        "clicks/thumps must never roll a fresh Whisper window"
    );
}

#[test]
fn live_dictation_engine_rolls_clean_window_after_pause_and_resumes_typing() {
    let mut engine = LiveDictationEngine::new(true);
    let mut app_buf = String::new();

    // 1. User says "Test, test, test, test" (~1.5s of speech)
    let mut pcm = ambient_noise(0.3, 0.002);
    pcm.extend(vec![0.15f32; 16_000]); // 1.0s speech
    assert!(engine.slice_window(&pcm).is_some());
    let p1 = engine.plan_pass(pcm.len(), "Test, test, test, test").unwrap();
    if let Some((bs, ref ins)) = p1.delta {
        app_buf = apply_tail_edit(&app_buf, bs, ins);
    }
    engine.commit_pass(&p1, p1.delta.is_some());

    // Confirm on pause
    pcm.extend(ambient_noise(0.3, 0.002));
    assert!(engine.slice_window(&pcm).is_some());
    let p2 = engine.plan_pass(pcm.len(), "Test, test, test, test").unwrap();
    if let Some((bs, ref ins)) = p2.delta {
        app_buf = apply_tail_edit(&app_buf, bs, ins);
    }
    engine.commit_pass(&p2, p2.delta.is_some());
    assert_eq!(app_buf, "Test, test, test, test");

    // 2. User pauses for 3.0s of quiet room noise -> GPU stays completely idle!
    for _ in 0..12 {
        pcm.extend(ambient_noise(0.25, 0.002));
        assert!(
            engine.slice_window(&pcm).is_none(),
            "GPU should stay idle during 3s pause"
        );
    }

    // 3. User resumes speaking "Okay let's go" -> waits 250ms then rolls a fresh window!
    let resume_start = pcm.len();
    pcm.extend(vec![0.14f32; 1_600]); // 100ms (still accumulating)
    assert!(engine.slice_window(&pcm).is_none());
    pcm.extend(vec![0.14f32; 4_000]); // 350ms total resumed speech
    let rolled = engine
        .slice_window(&pcm)
        .expect("fresh window must fire after >=250ms of resumed speech");
    assert_eq!(engine.committed_window_prefix, "Test, test, test, test");
    assert!(
        engine.window_start_sample >= resume_start.saturating_sub(3_200),
        "rolled window must start near resumed speech (not include old 3s silence)"
    );
    assert!(rolled.len() < 12_000);

    // 4. Resumed speech streams and appends cleanly without wedging!
    let p3 = engine.plan_pass(pcm.len(), "Okay let's go").unwrap();
    if let Some((bs, ref ins)) = p3.delta {
        app_buf = apply_tail_edit(&app_buf, bs, ins);
    }
    engine.commit_pass(&p3, p3.delta.is_some());

    pcm.extend(ambient_noise(0.3, 0.002));
    let p4 = engine.plan_pass(pcm.len(), "Okay let's go").unwrap();
    if let Some((bs, ref ins)) = p4.delta {
        app_buf = apply_tail_edit(&app_buf, bs, ins);
    }
    engine.commit_pass(&p4, p4.delta.is_some());
    assert_eq!(app_buf, "Test, test, test, test Okay let's go");

    // 5. Final audio plan polishes ONLY the fresh resumed utterance and merges with prefix!
    match engine.plan_final_audio(&pcm) {
        FinalAudioPlan::RunWhisper { prefix, pcm_slice } => {
            assert_eq!(prefix.as_deref(), Some("Test, test, test, test"));
            assert!(pcm_slice.len() < 16_000);
        }
        other => panic!("expected RunWhisper on fresh resumed utterance, got {other:?}"),
    }
}

#[test]
fn live_dictation_trims_trailing_silence_and_extends_locked_stem_words() {
    use hud_devtools::live_dictation::{
        compute_safe_tail_diff, trim_outer_silence_slice, MAX_LIVE_BACKSPACES,
    };

    // 1. Trailing silence >= 600ms is trimmed to 350ms post-roll on stop so large-v3-turbo never
    //    hallucinates "Thank you." on 3+ seconds of dead post-speech room noise.
    let mut pcm = ambient_noise(1.0, 0.002); // 1.0s leading silence
    pcm.extend(vec![0.14f32; 16_000]); // 1.0s speech
    pcm.extend(ambient_noise(3.5, 0.004)); // 3.5s trailing room noise
    let trimmed = trim_outer_silence_slice(&pcm);
    assert!(
        trimmed.len() < 16_000 * 2,
        "expected outer silence trimmed to ~1.55s, got {:.2}s",
        trimmed.len() as f64 / 16_000.0
    );
    assert!(trimmed.len() >= 16_000);

    // 2. When an earlier locked word mutates ("lock" -> "locked") AND the final typed word extends
    //    ("complete" -> "completed"), compute_safe_tail_diff extends in-place with 0 backspaces
    //    instead of freezing for the rest of the sentence.
    let already = "Next we compute a prefix lock tail div so complete";
    let desired = "Next we compute a prefix locked tail diff so completed sentences are never erased";
    let delta = compute_safe_tail_diff(already, desired, MAX_LIVE_BACKSPACES)
        .expect("must extend 'complete' -> 'completed ...' without freezing");
    assert_eq!(delta, (0, "d sentences are never erased".to_string()));

    // 3. Pure space wobbles ("16 kHz" <-> "16kHz") are stabilized with 0 backspaces.
    let already_khz = "First we capture audio at 16 kHz and run";
    let desired_khz = "First we capture audio at 16kHz and run Whisper directly";
    let delta_khz = compute_safe_tail_diff(already_khz, desired_khz, MAX_LIVE_BACKSPACES)
        .expect("must append without backspacing across '16 kHz'");
    assert_eq!(delta_khz, (0, " Whisper directly".to_string()));

    // 4. When an earlier locked word mutated AND the very last typed word was misheard
    //    ("...but little of it" -> "...but little of rocky Ithaca"), anchor on the preceding
    //    2–3 words and replace ONLY that single trailing word.
    let already_tail = "He has grieved oaths whether Sir Frederick Layton's work is really Greek after all and can discover in it but little of it";
    let desired_tail = "He has grave doubts whether Sir Frederick Layton's work is really Greek after all, and can discover in it but little of rocky Ithaca.";
    let delta_tail = compute_safe_tail_diff(already_tail, desired_tail, MAX_LIVE_BACKSPACES)
        .expect("must replace misheard trailing 'it' without touching locked prefix");
    assert_eq!(delta_tail, (2, "rocky Ithaca.".to_string()));
}

/// Fast neural Silero VAD integration test (runs on every `cargo test` when the 885 KB Silero VAD
/// model is cached locally): proves that sustained loud mechanical keyboard typing never latches
/// opening onset or triggers fake `PauseBoundary` rollovers, while very quiet close-mic speech
/// (`0.10x` vol) still wakes `LiveDictationEngine` cleanly.
#[cfg(target_os = "macos")]
#[test]
fn silero_vad_blocks_sustained_keyboard_typing_and_passes_quiet_speech() {
    hud_devtools::live_dictation::register_perception_vad();
    if !perception::is_silero_vad_available() {
        eprintln!("skipping Silero VAD integration test: ggml-silero model not cached locally");
        return;
    }

    // Build a realistic always-on timeline:
    //   [0.0..1.5s] sustained loud mechanical keyboard typing (peak ~0.20, trips energy-only gate!)
    //   [1.5..3.0s] real spoken phrase ("Deploy the fix now")
    //   [3.0..3.6s] quiet pause so phrase stabilizes
    //   [3.6..7.2s] 3.6s pause containing 2.2s of sustained loud mechanical typing
    //   [7.2..8.8s] resumed spoken phrase ("and verify the logs")
    let mut typing_opening = synthesize_mechanical_typing_pcm(1.5, 0.20);
    process_mic_pcm(&mut typing_opening, 0.025);

    // Sanity check: confirm our synthetic typing actually triggers an energy-only engine so this
    // test genuinely proves Silero VAD is doing the heavy lifting!
    let mut energy_only = LiveDictationEngine::new(true).with_noise_gate(0.025);
    assert!(
        energy_only.slice_window(&typing_opening).is_some(),
        "test fixture sanity: sustained loud mechanical typing should trip energy-only onset"
    );

    // 1. With Silero VAD enabled, 1.5s of sustained loud typing must NEVER latch opening onset.
    let mut engine = LiveDictationEngine::new(true)
        .with_noise_gate(0.025)
        .with_silero_vad(true);
    let mut pcm = Vec::new();
    for chunk in typing_opening.chunks(3200) {
        pcm.extend_from_slice(chunk);
        assert!(
            engine.slice_window(&pcm).is_none(),
            "Silero VAD must prevent opening onset latch during sustained mechanical typing"
        );
    }
    assert!(
        !engine.speech_onset_detected,
        "speech_onset_detected must remain false after pure keyboard typing"
    );

    // 2. Real spoken phrase wakes the engine cleanly and stabilizes.
    let mut speech1 = synthesize_speech_pcm_16k("Deploy the fix now", 175);
    speech1.extend(ambient_noise(0.5, 0.002));
    process_mic_pcm(&mut speech1, 0.025);
    let mut woke = false;
    for chunk in speech1.chunks(3200) {
        pcm.extend_from_slice(chunk);
        if engine.slice_window(&pcm).is_some() {
            woke = true;
            break;
        }
    }
    assert!(woke, "real speech after typing must wake LiveDictationEngine");
    // Append remainder of speech1 and stabilize across two passes.
    let speech1_end = typing_opening.len() + speech1.len();
    if pcm.len() < speech1_end {
        pcm.extend_from_slice(&speech1[speech1.len() - (speech1_end - pcm.len())..]);
    }
    let p1 = engine.plan_pass(pcm.len(), "Deploy the fix now").unwrap();
    engine.commit_pass(&p1, p1.delta.is_some());
    pcm.extend(ambient_noise(0.4, 0.002));
    let _ = engine.slice_window(&pcm);
    let p2 = engine.plan_pass(pcm.len(), "Deploy the fix now").unwrap();
    engine.commit_pass(&p2, p2.delta.is_some());
    assert!(engine.stable_same_passes >= 1);
    assert_eq!(engine.typed_text, "Deploy the fix now");

    // 3. During a 3.6s mid-dictation pause peppered with 2.2s of sustained loud mechanical typing,
    //    the engine MUST stay asleep and NEVER fire a fake PauseBoundary rollover!
    let orig_window_start = engine.window_start_sample;
    let mut pause_with_typing = ambient_noise(0.8, 0.002);
    pause_with_typing.extend(synthesize_mechanical_typing_pcm(2.2, 0.20));
    pause_with_typing.extend(ambient_noise(0.6, 0.002));
    process_mic_pcm(&mut pause_with_typing, 0.025);
    for chunk in pause_with_typing.chunks(3200) {
        pcm.extend_from_slice(chunk);
        assert!(
            engine.slice_window(&pcm).is_none(),
            "Silero VAD must keep Whisper asleep during sustained mechanical typing in a pause"
        );
    }
    assert!(
        engine.rollover_events.is_empty(),
        "mechanical typing during a pause must NEVER trigger a fake PauseBoundary rollover, got {:?}",
        engine.rollover_events
    );
    assert_eq!(engine.window_start_sample, orig_window_start);
    assert!(engine.stable_same_passes >= 1);

    // 4. Resuming real human speech after the typing pause rolls ONE clean PauseBoundary window.
    let mut speech2 = synthesize_speech_pcm_16k("and verify the logs", 175);
    speech2.extend(ambient_noise(0.4, 0.002));
    process_mic_pcm(&mut speech2, 0.025);
    let mut resumed = false;
    for chunk in speech2.chunks(3200) {
        pcm.extend_from_slice(chunk);
        if engine.slice_window(&pcm).is_some() {
            resumed = true;
            break;
        }
    }
    assert!(resumed, "resumed human speech after typing pause must wake cleanly");
    assert_eq!(
        engine.rollover_events.len(),
        1,
        "expected exactly 1 real PauseBoundary rollover upon resumed speech"
    );

    // 5. Very quiet close-mic speech (0.10x vol, ~-20 dB in a quiet room) must wake cleanly.
    let mut quiet_pcm = ambient_noise(0.3, 0.0005);
    quiet_pcm.extend(
        synthesize_speech_pcm_16k("check the memory usage now", 175)
            .into_iter()
            .map(|s| s * 0.10),
    );
    quiet_pcm.extend(ambient_noise(0.4, 0.0005));
    process_mic_pcm(&mut quiet_pcm, 0.025);
    let mut quiet_engine = LiveDictationEngine::new(true)
        .with_noise_gate(0.025)
        .with_silero_vad(true);
    let mut quiet_woke = false;
    let mut cursor = MIN_LIVE_WINDOW_SAMPLES.min(quiet_pcm.len());
    while cursor <= quiet_pcm.len() {
        if quiet_engine.slice_window(&quiet_pcm[..cursor]).is_some() {
            quiet_woke = true;
            break;
        }
        if cursor == quiet_pcm.len() {
            break;
        }
        cursor = (cursor + 3200).min(quiet_pcm.len());
    }
    assert!(
        quiet_woke,
        "0.10x quiet close-mic speech in a quiet room must wake Silero-enabled LiveDictationEngine"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn record_mode_chunker_silero_gate_and_echo_dedup_torture_test() {
    use perception::{
        CallSessionTracker, EchoDeduplicator, RecordAudioChunker, SegmentDisposition,
        DEFAULT_SILERO_SPEECH_THRESHOLD,
    };

    if !perception::is_silero_vad_available() {
        eprintln!("skipping Record Mode Silero VAD test: ggml-silero model not cached locally");
        return;
    }

    // 1. Feed loud mechanical typing into RecordAudioChunker -> energy chunker emits a chunk,
    //    but Silero VAD MUST reject it before Whisper ever runs!
    let mut chunker = RecordAudioChunker::new(0.01, 10);
    let typing = synthesize_mechanical_typing_pcm(1.5, 0.22);
    let silence = vec![0.0f32; 640];
    let mut typing_seg = None;
    for frame in typing.chunks(640) {
        let rms = perception::compute_rms(frame);
        if let Some(s) = chunker.push(frame, rms, 16_000, 1) {
            typing_seg = Some(s);
        }
    }
    for _ in 0..14 {
        if let Some(s) = chunker.push(&silence, 0.0, 16_000, 1) {
            typing_seg = Some(s);
            break;
        }
    }
    let typing_pcm = typing_seg.expect("energy chunker should capture loud typing");
    assert_eq!(
        perception::silero_has_human_speech(&typing_pcm, DEFAULT_SILERO_SPEECH_THRESHOLD, 2),
        Some(false),
        "Silero Record gate must reject mechanical keyboard typing"
    );

    // 2. Feed a synthetic Zoom/Slack notification chime (880Hz + 1320Hz decaying bell) ->
    //    Silero VAD MUST reject it as non-speech!
    let chime: Vec<f32> = (0..16_000)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            let env = (-t * 2.5).exp();
            0.25 * env
                * ((2.0 * std::f32::consts::PI * 880.0 * t).sin()
                    + 0.5 * (2.0 * std::f32::consts::PI * 1320.0 * t).sin())
        })
        .collect();
    assert_eq!(
        perception::silero_has_human_speech(&chime, DEFAULT_SILERO_SPEECH_THRESHOLD, 2),
        Some(false),
        "Silero Record gate must reject synthetic notification chimes"
    );

    // 3. Real human speech passes BOTH RecordAudioChunker AND Silero VAD!
    let speech = synthesize_speech_pcm_16k("Can you walk me through the caching layer?", 175);
    let mut speech_seg = None;
    for frame in speech.chunks(640) {
        let rms = perception::compute_rms(frame);
        if let Some(s) = chunker.push(frame, rms, 16_000, 1) {
            speech_seg = Some(s);
        }
    }
    for _ in 0..14 {
        if let Some(s) = chunker.push(&silence, 0.0, 16_000, 1) {
            speech_seg = Some(s);
            break;
        }
    }
    let speech_pcm = speech_seg.expect("RecordAudioChunker should emit spoken question");
    assert_eq!(
        perception::silero_has_human_speech(&speech_pcm, DEFAULT_SILERO_SPEECH_THRESHOLD, 2),
        Some(true),
        "Silero Record gate must pass genuine human speech"
    );

    // 4. Dual-speaker echo suppression + clean drain-on-stop session lifecycle
    let mut tracker = CallSessionTracker::new();
    let sid = tracker.begin_session();
    let mut echo = EchoDeduplicator::default();
    echo.record_system_utterance("Can you walk me through the caching layer?", 1_000);
    // Speaker bleed picked up by mic 180ms later -> suppressed
    assert!(echo.is_mic_echo("walk me through the caching layer", 1_180, true));
    // Genuine user interruption while remote is active -> preserved
    assert!(!echo.is_mic_echo("Sure, we use Redis in front of Postgres.", 1_600, true));
    // User stops Record Mode mid-sentence -> Draining accepts closing utterance without auto-copilot
    assert_eq!(tracker.begin_drain(), Some(sid));
    assert_eq!(
        tracker.evaluate_segment(sid),
        SegmentDisposition::Accept {
            allow_auto_copilot: false
        }
    );
    tracker.finish_drain(sid);
    assert_eq!(tracker.evaluate_segment(sid), SegmentDisposition::Drop);
}

/// Real end-to-end live audio dictation integration test using real synthesized speech + real Whisper
/// (`large-v3-turbo` by default) + the exact production `LiveDictationEngine`.
///
/// Run with:
/// `cargo test -p hud-devtools --test live_dictation_e2e live_whisper_dictation_end_to_end_suite -- --ignored --nocapture`
#[cfg(target_os = "macos")]
#[tokio::test]
#[ignore = "runs real Whisper GPU inference on synthesized live speech streams"]
async fn live_whisper_dictation_end_to_end_suite() {
    let stt_cfg = load_active_stt_config();
    println!(
        "Running live dictation E2E suite with model={} streaming={:?}",
        stt_cfg.model, stt_cfg.streaming_model
    );

    // 1. Repeated "test" with natural pauses (reproduces the exact user test case).
    let mut pcm_repeated_test = ambient_noise(0.4, 0.002);
    for i in 0..4 {
        pcm_repeated_test.extend(synthesize_speech_pcm_16k("test", 175));
        pcm_repeated_test.extend(ambient_noise(if i < 3 { 0.45 } else { 0.6 }, 0.002));
    }
    let pcm_repeated_test = mix_ambient_floor(&pcm_repeated_test, 0.0015);

    // 2. Natural multi-sentence technical dictation.
    let natural_phrase = "Speech strip is working, but the dictation and input is still wrong. Can we test it live with an integration test?";
    let mut pcm_natural = ambient_noise(0.3, 0.002);
    pcm_natural.extend(synthesize_speech_pcm_16k(natural_phrase, 180));
    pcm_natural.extend(ambient_noise(0.5, 0.002));
    let pcm_natural = mix_ambient_floor(&pcm_natural, 0.0015);

    // 3. Speak -> 4-second pause -> resume speaking.
    let mut pcm_pause_resume = ambient_noise(0.3, 0.002);
    pcm_pause_resume.extend(synthesize_speech_pcm_16k("Hello world", 175));
    pcm_pause_resume.extend(ambient_noise(4.0, 0.002));
    pcm_pause_resume.extend(synthesize_speech_pcm_16k("can you hear me after the pause", 175));
    pcm_pause_resume.extend(ambient_noise(0.5, 0.002));
    let pcm_pause_resume = mix_ambient_floor(&pcm_pause_resume, 0.0015);

    // 4. Short quick utterance + immediate stop (minimal trailing silence).
    let mut pcm_short = ambient_noise(0.2, 0.002);
    pcm_short.extend(synthesize_speech_pcm_16k("fix the login bug", 190));
    pcm_short.extend(ambient_noise(0.15, 0.002));
    let pcm_short = mix_ambient_floor(&pcm_short, 0.0015);

    // 5. Leading + trailing ambient silence around speech (checks no "Thank you" / "I'm sorry" hallucinations).
    let mut pcm_noisy_edges = ambient_noise(1.8, 0.003);
    pcm_noisy_edges.extend(synthesize_speech_pcm_16k("check the server logs now", 175));
    pcm_noisy_edges.extend(ambient_noise(2.2, 0.003));
    let pcm_noisy_edges = mix_ambient_floor(&pcm_noisy_edges, 0.002);

    // 6. Long >27s continuous dictation crossing the 25s rolling window boundary.
    let long_part1 = "First we capture audio from the microphone at sixteen kilohertz and run Whisper directly on Apple Silicon Metal.";
    let long_part2 = "Next we compute a prefix locked tail diff so completed sentences are never erased or scrambled in the editor.";
    let long_part3 = "Finally when dictation exceeds twenty five seconds the rolling window locks the earlier prefix and keeps streaming smoothly without stopping.";
    let long_expected = format!("{long_part1} {long_part2} {long_part3}");
    let mut pcm_long = ambient_noise(0.3, 0.002);
    pcm_long.extend(synthesize_speech_pcm_16k(long_part1, 150));
    pcm_long.extend(ambient_noise(2.0, 0.002));
    pcm_long.extend(synthesize_speech_pcm_16k(long_part2, 150));
    pcm_long.extend(ambient_noise(2.0, 0.002));
    pcm_long.extend(synthesize_speech_pcm_16k(long_part3, 150));
    pcm_long.extend(ambient_noise(0.5, 0.002));
    let pcm_long = mix_ambient_floor(&pcm_long, 0.0015);

    // 7. Pure ambient room noise (2.5s silence — must type NOTHING, zero "Thank you." hallucinations!).
    let pcm_pure_silence = ambient_noise(2.5, 0.0025);

    let mut scenarios: Vec<(String, String, Vec<f32>, f64, usize)> = vec![
        ("1. Repeated 'test' x4 with pauses".into(), "test test test test".into(), pcm_repeated_test, 0.25, 4),
        ("2. Natural multi-sentence dictation".into(), natural_phrase.into(), pcm_natural, 0.15, 8),
        (
            "3. Speak -> 4s pause -> resume".into(),
            "Hello world can you hear me after the pause".into(),
            pcm_pause_resume,
            0.20,
            4,
        ),
        ("4. Short quick utterance + immediate stop".into(), "fix the login bug".into(), pcm_short, 0.25, 4),
        (
            "5. Leading/trailing ambient noise floor".into(),
            "check the server logs now".into(),
            pcm_noisy_edges,
            0.20,
            4,
        ),
        ("6. Long >27s rolling window rollover".into(), long_expected, pcm_long, 0.20, 16),
        ("7. Pure ambient silence (must type nothing)".into(), String::new(), pcm_pure_silence, 0.0, 0),
    ];

    // 8-10. Real sampled human speech & optional local YouTube clips:
    //       prefer checked-in repo fixtures (`tests/fixtures/`), falling back to local cache
    //       (`~/Library/Caches/computer-hud/test-fixtures/`).
    let repo_fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("apps")
        .join("desktop")
        .join("src-tauri")
        .join("tests")
        .join("fixtures");
    let cache_fixtures = dirs::cache_dir().map(|d| d.join("computer-hud").join("test-fixtures"));
    let real_clips = [
        ("8. Real Human Speech (LibriSpeech 6s)", "librispeech_0.wav", "librispeech_0.txt", 0.15, 6),
        ("9. Real Human Speech Proper Nouns (LibriSpeech 10s)", "librispeech_3.wav", "librispeech_3.txt", 0.20, 16),
        ("10. Real YouTube Monologue (Late Show 24s)", "youtube_clip.wav", "youtube_clip.txt", 0.20, 20),
    ];
    for (label, wav_name, txt_name, max_wer, max_bs) in real_clips {
        let mut candidates = vec![repo_fixtures.clone()];
        if let Some(ref cf) = cache_fixtures {
            candidates.push(cf.clone());
        }
        if let Some((wav_path, txt_path)) = candidates
            .into_iter()
            .map(|dir| (dir.join(wav_name), dir.join(txt_name)))
            .find(|(w, t)| w.exists() && t.exists())
        {
            let pcm = decode_wav_i16_mono(&wav_path);
            let expected = std::fs::read_to_string(&txt_path)
                .expect("read fixture transcript")
                .trim()
                .to_string();
            scenarios.push((label.to_string(), expected, pcm, max_wer, max_bs));
        }
    }

    // 11. Repeated 'test' x5 -> 6s silent pause -> resume new sentence (reproduces user pause-stop regression).
    let mut pcm_test_long_pause = ambient_noise(0.3, 0.002);
    for i in 0..5 {
        pcm_test_long_pause.extend(synthesize_speech_pcm_16k("test", 185));
        pcm_test_long_pause.extend(ambient_noise(if i < 4 { 0.25 } else { 6.0 }, 0.0025));
    }
    pcm_test_long_pause.extend(synthesize_speech_pcm_16k(
        "Okay, I am going to go ahead and do that",
        180,
    ));
    pcm_test_long_pause.extend(ambient_noise(1.0, 0.002));
    let pcm_test_long_pause = mix_ambient_floor(&pcm_test_long_pause, 0.0018);
    scenarios.push((
        "11. Repeated 'test' x5 -> 6s pause -> resume".into(),
        "test test test test test Okay I am going to go ahead and do that".into(),
        pcm_test_long_pause,
        0.20,
        6,
    ));

    // 12. Multi-pause dictation (speak -> 3s pause -> speak -> 8s pause -> speak -> 3s trailing silence -> stop).
    let mut pcm_multi_pause = ambient_noise(0.3, 0.002);
    pcm_multi_pause.extend(synthesize_speech_pcm_16k("First thought", 175));
    pcm_multi_pause.extend(ambient_noise(3.0, 0.0025));
    pcm_multi_pause.extend(synthesize_speech_pcm_16k(
        "second thought after pausing",
        175,
    ));
    pcm_multi_pause.extend(ambient_noise(8.0, 0.0025));
    pcm_multi_pause.extend(synthesize_speech_pcm_16k(
        "and final thought after a long break",
        175,
    ));
    pcm_multi_pause.extend(ambient_noise(3.0, 0.0025));
    let pcm_multi_pause = mix_ambient_floor(&pcm_multi_pause, 0.0018);
    scenarios.push((
        "12. Multi-pause (3s + 8s pauses + 3s stop silence)".into(),
        "First thought second thought after pausing and final thought after a long break".into(),
        pcm_multi_pause,
        0.15,
        6,
    ));

    // 13. Question followed by 3.5s realistic MacBook room noise before stop — reproduces the exact
    //     trailing "Thank you." hallucination the user hit on live stop.
    let mut pcm_trailing_question = ambient_noise(0.3, 0.003);
    pcm_trailing_question.extend(synthesize_speech_pcm_16k(
        "The proof trace, when I click trace, is very slow. How can we optimize this?",
        175,
    ));
    pcm_trailing_question.extend(ambient_noise(3.5, 0.0045));
    let pcm_trailing_question = mix_ambient_floor(&pcm_trailing_question, 0.0025);
    scenarios.push((
        "13. Question + 3.5s noisy stop silence (no 'Thank you')".into(),
        "The proof trace when I click trace is very slow How can we optimize this".into(),
        pcm_trailing_question,
        0.15,
        6,
    ));

    // 14. Always-on dictation left idle with realistic keyboard clicks, mouse clicks, breaths,
    //     and desk bumps before/between/after real speech — must NEVER type phantom random text.
    let make_click_burst = |samples: usize, amp: f32| -> Vec<f32> {
        (0..samples)
            .map(|i| {
                let env = 1.0 - (i as f32 / samples.max(1) as f32);
                let wave = ((i as f32) * 1.37).sin();
                amp * env * wave
            })
            .collect()
    };
    let mut pcm_always_on_clicks = ambient_noise(0.4, 0.0035);
    for _ in 0..5 {
        pcm_always_on_clicks.extend(make_click_burst(280, 0.16)); // ~17ms keyclick
        pcm_always_on_clicks.extend(ambient_noise(0.32, 0.0035));
    }
    pcm_always_on_clicks.extend(synthesize_speech_pcm_16k("Deploy the fix now", 175));
    pcm_always_on_clicks.extend(ambient_noise(0.8, 0.0035));
    for _ in 0..6 {
        pcm_always_on_clicks.extend(make_click_burst(320, 0.18)); // 20ms keyclick / mouse click
        pcm_always_on_clicks.extend(ambient_noise(0.45, 0.0038));
    }
    pcm_always_on_clicks.extend(synthesize_speech_pcm_16k("and verify the logs", 175));
    pcm_always_on_clicks.extend(ambient_noise(0.6, 0.0035));
    for _ in 0..4 {
        pcm_always_on_clicks.extend(make_click_burst(260, 0.15));
        pcm_always_on_clicks.extend(ambient_noise(0.45, 0.0035));
    }
    let pcm_always_on_clicks = mix_ambient_floor(&pcm_always_on_clicks, 0.0022);
    scenarios.push((
        "14. Always-on idle clicks/breaths + speech + clicks".into(),
        "Deploy the fix now and verify the logs".into(),
        pcm_always_on_clicks,
        0.15,
        6,
    ));

    // 15. Soft / quiet close-mic speaker (0.18x normal amplitude, ~-15 dB + room noise) — verifies
    //     the mic noise gate is NOT too restrictive for soft-spoken users.
    let mut pcm_quiet_speaker = ambient_noise(0.4, 0.003);
    pcm_quiet_speaker.extend(
        synthesize_speech_pcm_16k("Please check the memory usage before merging", 175)
            .into_iter()
            .map(|s| s * 0.18),
    );
    pcm_quiet_speaker.extend(ambient_noise(0.6, 0.003));
    let pcm_quiet_speaker = mix_ambient_floor(&pcm_quiet_speaker, 0.002);
    scenarios.push((
        "15. Quiet/soft close-mic speaker (0.18x vol + room noise)".into(),
        "Please check the memory usage before merging".into(),
        pcm_quiet_speaker,
        0.20,
        6,
    ));

    // 16. Distant background chatter (0.025x vol, RMS ~0.006 — previously boosted 4x by old gain!)
    //     + 40 Hz AC/fan hum — must type NOTHING.
    let distant_raw = synthesize_speech_pcm_16k(
        "Hey did you grab lunch from the cafe downstairs today",
        175,
    );
    let pcm_distant_bg: Vec<f32> = distant_raw
        .into_iter()
        .enumerate()
        .map(|(i, s)| {
            let hum = (2.0 * std::f32::consts::PI * 40.0 * i as f32 / 16_000.0).sin() * 0.025;
            (s * 0.025 + hum).clamp(-1.0, 1.0)
        })
        .collect();
    let pcm_distant_bg = mix_ambient_floor(&pcm_distant_bg, 0.0025);
    scenarios.push((
        "16. Distant background chatter + 40Hz fan hum (must type nothing)".into(),
        String::new(),
        pcm_distant_bg,
        0.0,
        0,
    ));

    // 17. Fast speech (~255 wpm) reproducing the user's exact dropped-"capture" sentence
    //     with no long pauses (tests rapid clause cadence + mid-clause self-correction).
    let fast_capture_phrase = "There still seems to be some issue with how things are saved because sometimes I say things and it does not capture especially if I talk very quickly. See like this is one example I just tried to say capture and it did not capture the sentence so can we look into this example.";
    let mut pcm_fast_capture = ambient_noise(0.3, 0.0025);
    pcm_fast_capture.extend(synthesize_speech_pcm_16k(fast_capture_phrase, 255));
    pcm_fast_capture.extend(ambient_noise(0.8, 0.0025));
    let pcm_fast_capture = mix_ambient_floor(&pcm_fast_capture, 0.002);
    scenarios.push((
        "17. Fast speech (~255 wpm) user 'capture' repro".into(),
        fast_capture_phrase.into(),
        pcm_fast_capture,
        0.15,
        24,
    ));

    // 18. Continuous >27s fast speech with ZERO >=1.5s pauses — forces true continuous window
    //     rollover mid-sentence while talking quickly (must NOT drop uncommitted words across rollover).
    let fast_rollover_sentences = [
        "When I talk very quickly during always on dictation the engine needs to capture every single word without dropping anything in the middle of a sentence.",
        "Sometimes I say things like capture or save or verify and if the streaming model hesitates for even one pass the rolling window must keep enough overlap.",
        "Otherwise the cursor moves forward past the held back word and the rest of the paragraph loses context and starts capitalizing words randomly right in the middle.",
        "Adding a generous five second overlap and preserving held back words guarantees continuous fast speech stays complete from start to finish.",
    ];
    let mut pcm_fast_rollover = ambient_noise(0.3, 0.0025);
    for (idx, sent) in fast_rollover_sentences.iter().enumerate() {
        pcm_fast_rollover.extend(synthesize_speech_pcm_16k(sent, 240));
        if idx + 1 < fast_rollover_sentences.len() {
            // Short 0.35s breath — well below 1.5s pause rollover so the 23s/25s continuous rollover MUST fire!
            pcm_fast_rollover.extend(ambient_noise(0.35, 0.0025));
        }
    }
    pcm_fast_rollover.extend(ambient_noise(0.9, 0.0025));
    let pcm_fast_rollover = mix_ambient_floor(&pcm_fast_rollover, 0.002);
    let fast_rollover_expected = fast_rollover_sentences.join(" ");
    scenarios.push((
        "18. Continuous >27s fast speech rollover (no pauses)".into(),
        fast_rollover_expected,
        pcm_fast_rollover,
        0.20,
        32,
    ));

    // 19. Sustained loud mechanical keyboard typing (~11 keys/sec, peak 0.20) before speech,
    //     during a 4s mid-dictation pause, and after speech — proves Silero VAD prevents fake
    //     opening onset latches, fake PauseBoundary rollovers, and phantom typing words.
    let mut pcm_mech_typing = synthesize_mechanical_typing_pcm(1.5, 0.20);
    pcm_mech_typing.extend(ambient_noise(0.3, 0.002));
    pcm_mech_typing.extend(synthesize_speech_pcm_16k("Deploy the fix now", 175));
    pcm_mech_typing.extend(ambient_noise(0.9, 0.002));
    pcm_mech_typing.extend(synthesize_mechanical_typing_pcm(2.2, 0.20));
    pcm_mech_typing.extend(ambient_noise(0.9, 0.002));
    pcm_mech_typing.extend(synthesize_speech_pcm_16k("and verify the logs", 175));
    pcm_mech_typing.extend(ambient_noise(0.6, 0.002));
    pcm_mech_typing.extend(synthesize_mechanical_typing_pcm(1.2, 0.20));
    let pcm_mech_typing = mix_ambient_floor(&pcm_mech_typing, 0.0015);
    scenarios.push((
        "19. Sustained loud mechanical typing + speech + typing".into(),
        "Deploy the fix now and verify the logs".into(),
        pcm_mech_typing,
        0.15,
        6,
    ));

    // 20. Very quiet close-mic speaker (0.10x vol, ~-20 dB in a quiet room) — proves Silero VAD's
    //     relaxed pre-trigger wakes cleanly for soft speakers without manual slider tuning.
    let mut pcm_very_quiet = ambient_noise(0.35, 0.0005);
    pcm_very_quiet.extend(
        synthesize_speech_pcm_16k("Please check the memory usage before merging", 175)
            .into_iter()
            .map(|s| s * 0.10),
    );
    pcm_very_quiet.extend(ambient_noise(0.5, 0.0005));
    let pcm_very_quiet = mix_ambient_floor(&pcm_very_quiet, 0.0004);
    scenarios.push((
        "20. Very quiet close-mic speaker (0.10x vol quiet room)".into(),
        "Please check the memory usage before merging".into(),
        pcm_very_quiet,
        0.20,
        6,
    ));

    let suite_t0 = Instant::now();
    let cassette = WhisperCassette::load();
    let step_ms: f64 = std::env::var("HUD_E2E_STEP_MS")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|&v| (100.0..=2000.0).contains(&v))
        .unwrap_or(200.0);

    // Optional sharding (`HUD_E2E_SHARD=1/4` .. `4/4`) so multi-process live GPU runs can
    // execute across M4 Max Metal cores in parallel.
    let shard: Option<(usize, usize)> = std::env::var("HUD_E2E_SHARD").ok().and_then(|raw| {
        let (idx_s, total_s) = raw.split_once('/')?;
        let idx = idx_s.parse::<usize>().ok()?;
        let total = total_s.parse::<usize>().ok()?;
        if idx >= 1 && idx <= total {
            Some((idx - 1, total))
        } else {
            None
        }
    });

    let filter_substr = std::env::var("HUD_E2E_FILTER").ok().map(|s| s.to_lowercase());
    let selected: Vec<_> = scenarios
        .into_iter()
        .enumerate()
        .filter(|(i, _)| shard.map(|(s, n)| i % n == s).unwrap_or(true))
        .map(|(_, sc)| sc)
        .filter(|(name, _, _, _, _)| {
            filter_substr
                .as_deref()
                .map(|f| name.to_lowercase().contains(f))
                .unwrap_or(true)
        })
        .collect();

    // Run scenarios serially: empirical M4 Max benchmarking showed concurrent Whisper Metal
    // passes contend ~8x on the Metal command queue, whereas serial execution keeps each
    // `small.en-q5_1` pass at ~160-190ms (and warm cassette replay finishes all 16 in ~0.1-0.2s).
    let mut failures = Vec::new();
    let mut all_reports = Vec::new();
    for (name, expected, pcm, max_wer, max_bs) in selected {
        let report = run_live_dictation_simulation(
            &name,
            &expected,
            &pcm,
            &stt_cfg,
            &cassette,
            step_ms,
        )
        .await;
        let prev_failures = failures.len();
        let lower_final = report.final_app_text.to_lowercase();
        let lower_expected = report.expected.to_lowercase();
        if lower_final.contains("thanks for watching") {
            failures.push(format!(
                "{name}: hallucinated 'thanks for watching' into {:?}",
                report.final_app_text
            ));
        }
        if !lower_expected.contains("thank you") && lower_final.contains("thank you") {
            failures.push(format!(
                "{name}: hallucinated 'thank you' into {:?}",
                report.final_app_text
            ));
        }
        if !report.sync_violations.is_empty() {
            failures.push(format!("{name}: sync violations: {:?}", report.sync_violations));
        }
        if report.wer > max_wer {
            failures.push(format!(
                "{name}: WER {:.1}% > {:.1}% (expected {:?}, got {:?})",
                report.wer * 100.0,
                max_wer * 100.0,
                report.expected,
                report.final_app_text
            ));
        }
        if report.total_backspaces > max_bs {
            failures.push(format!(
                "{name}: total_backspaces {} > max {}",
                report.total_backspaces, max_bs
            ));
        }
        if name.contains("'capture' repro") {
            let live_captures = normalize_words(&report.live_app_text)
                .iter()
                .filter(|w| w.as_str() == "capture")
                .count();
            let final_captures = normalize_words(&report.final_app_text)
                .iter()
                .filter(|w| w.as_str() == "capture")
                .count();
            if live_captures < 2 || final_captures < 2 {
                failures.push(format!(
                    "{name}: expected 'capture' >= 2 times in live ({live_captures}) and final ({final_captures}) text (live={:?}, final={:?})",
                    report.live_app_text, report.final_app_text
                ));
            }
        }
        if name.contains("Sustained loud mechanical typing")
            && perception::is_silero_vad_available()
            && report.rollover_count != 1
        {
            failures.push(format!(
                "{name}: expected exactly 1 real pause rollover (zero fake typing rollovers), got {}",
                report.rollover_count
            ));
        }
        if name.contains("Continuous >27s fast speech rollover") {
            if report.rollover_count == 0 {
                failures.push(format!(
                    "{name}: expected continuous window rollover to fire at least once"
                ));
            }
            let overlap_dups = report
                .final_app_text
                .to_lowercase()
                .matches("adding a generous")
                .count();
            if overlap_dups != 1 {
                failures.push(format!(
                    "{name}: expected 'adding a generous' exactly once across rollover, got {overlap_dups} in {:?}",
                    report.final_app_text
                ));
            }
            let lower_app = report.final_app_text.to_lowercase();
            if !lower_app.contains("guarantees continuous fast speech stays complete from start to finish") {
                failures.push(format!(
                    "{name}: post-rollover tail was truncated or dropped in {:?}",
                    report.final_app_text
                ));
            }
        }
        if failures.len() > prev_failures || std::env::var("HUD_E2E_VERBOSE").is_ok() {
            print_report(&report);
        }
        all_reports.push(report);
    }

    cassette.save_if_dirty();
    let wall_s = suite_t0.elapsed().as_secs_f64();
    let cache_hits = cassette.hits.load(std::sync::atomic::Ordering::Relaxed);
    let cache_misses = cassette.misses.load(std::sync::atomic::Ordering::Relaxed);

    println!(
        "\n=== LIVE DICTATION BENCHMARK SUMMARY ({} / {:?} | step={:.0}ms | wall={:.2}s | cache={}/{} hits) ===",
        stt_cfg.model,
        stt_cfg.streaming_model,
        step_ms,
        wall_s,
        cache_hits,
        cache_hits + cache_misses
    );
    for r in &all_reports {
        let fw = r
            .first_word_latency_ms
            .map(|ms| format!("{ms:4.0}ms"))
            .unwrap_or_else(|| "   n/a".to_string());
        println!(
            "  {:<52} | fw={} avg={:4.0}ms p95={:4.0}ms | skip={:2} | bs={:2} | WER={:5.1}% | sync={}",
            r.scenario,
            fw,
            r.avg_infer_ms,
            r.p95_infer_ms,
            r.skipped_idle_passes,
            r.total_backspaces,
            r.wer * 100.0,
            if r.sync_violations.is_empty() { "OK" } else { "FAIL" }
        );
    }

    // Release cached Metal Whisper contexts before test binary exit so ggml_metal_device_free
    // sees zero live residency sets.
    perception::clear_whisper_cache();

    assert!(
        failures.is_empty(),
        "Live dictation E2E failures:\n{}",
        failures.join("\n")
    );
}
