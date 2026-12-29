//! Standalone apples-to-apples memory (`phys_footprint` / RSS) and latency benchmark
//! for Bugle's local STT & turn-detection engines:
//! - Whisper `small.en-q5_1` (streaming)
//! - Whisper `large-v3-turbo-q8_0` (final)
//! - Whisper Dual-Model (`small.en-q5_1` + `large-v3-turbo-q8_0`) + Smart Turn
//! - Parakeet TDT 0.6B v2 (INT8 ONNX) + Smart Turn
//! - Smart Turn v3.2 (INT8 ONNX) standalone
//!
//! Run each `--mode` in a fresh process for uncontaminated macOS `task_vm_info` numbers.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use perception::parakeet::{
    evict_idle_parakeet_engine, is_parakeet_cached, prewarm_parakeet_model, transcribe_parakeet_pcm,
};
use perception::smart_turn::{
    clear_smart_turn_cache, is_smart_turn_available, predict_smart_turn_eou,
};
use perception::whisper::{
    evict_idle_whisper_engines, prewarm_primary_whisper_model, prewarm_streaming_whisper_model,
    transcribe_embedded_whisper_pcm_configured, WhisperTranscribeOptions,
};
use shared_types::{SttConfig, SttProviderKind};

#[derive(Debug, Clone, Copy, Default)]
struct MemSnapshot {
    phys_footprint_mb: f64,
    resident_mb: f64,
    resident_peak_mb: f64,
    internal_mb: f64,
    compressed_mb: f64,
}

#[cfg(target_os = "macos")]
fn sample_mem() -> MemSnapshot {
    const TASK_VM_INFO: i32 = 22;
    const TASK_VM_INFO_COUNT: u32 = 93;

    extern "C" {
        static mach_task_self_: u32;
        fn task_info(
            target_task: u32,
            flavor: i32,
            task_info_out: *mut u32,
            task_info_out_cnt: *mut u32,
        ) -> i32;
    }

    let mut raw = [0u32; TASK_VM_INFO_COUNT as usize];
    let mut count = TASK_VM_INFO_COUNT;
    let kr = unsafe { task_info(mach_task_self_, TASK_VM_INFO, raw.as_mut_ptr(), &mut count) };
    if kr != 0 {
        return MemSnapshot::default();
    }
    let read_u64 = |byte_offset: usize| -> u64 {
        let idx = byte_offset / 4;
        (raw[idx] as u64) | ((raw[idx + 1] as u64) << 32)
    };
    const MB: f64 = 1024.0 * 1024.0;
    MemSnapshot {
        resident_mb: read_u64(16) as f64 / MB,
        resident_peak_mb: read_u64(24) as f64 / MB,
        internal_mb: read_u64(48) as f64 / MB,
        compressed_mb: read_u64(120) as f64 / MB,
        phys_footprint_mb: read_u64(144) as f64 / MB,
    }
}

#[cfg(not(target_os = "macos"))]
fn sample_mem() -> MemSnapshot {
    MemSnapshot::default()
}

fn mem_json(m: MemSnapshot) -> serde_json::Value {
    serde_json::json!({
        "phys_footprint_mb": (m.phys_footprint_mb * 10.0).round() / 10.0,
        "resident_mb": (m.resident_mb * 10.0).round() / 10.0,
        "resident_peak_mb": (m.resident_peak_mb * 10.0).round() / 10.0,
        "internal_mb": (m.internal_mb * 10.0).round() / 10.0,
        "compressed_mb": (m.compressed_mb * 10.0).round() / 10.0,
    })
}

fn load_wav_16k(path: &PathBuf) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()));
    let spec = reader.spec();
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => {
            let max_val = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .filter_map(|s| s.ok())
                .map(|s| s as f32 / max_val)
                .collect()
        }
        hound::SampleFormat::Float => reader.samples::<f32>().filter_map(|s| s.ok()).collect(),
    };
    let channels = spec.channels.max(1) as usize;
    let mono: Vec<f32> = if channels == 1 {
        raw
    } else {
        raw.chunks_exact(channels)
            .map(|c| c.iter().sum::<f32>() / channels as f32)
            .collect()
    };
    if spec.sample_rate == 16_000 {
        mono
    } else {
        let ratio = spec.sample_rate as f64 / 16_000.0;
        let out_len = ((mono.len() as f64) / ratio).floor() as usize;
        (0..out_len)
            .map(|i| {
                let src = i as f64 * ratio;
                let lo = (src.floor() as usize).min(mono.len().saturating_sub(1));
                let hi = (lo + 1).min(mono.len().saturating_sub(1));
                let frac = (src - lo as f64) as f32;
                mono[lo] * (1.0 - frac) + mono[hi] * frac
            })
            .collect()
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn latency_stats(values: &[f64]) -> serde_json::Value {
    let mut s = values.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = if s.is_empty() {
        0.0
    } else {
        s.iter().sum::<f64>() / s.len() as f64
    };
    let r = |v: f64| (v * 10.0).round() / 10.0;
    serde_json::json!({
        "n": s.len(),
        "min_ms": r(s.first().copied().unwrap_or(0.0)),
        "p50_ms": r(percentile(&s, 0.50)),
        "p95_ms": r(percentile(&s, 0.95)),
        "p99_ms": r(percentile(&s, 0.99)),
        "max_ms": r(s.last().copied().unwrap_or(0.0)),
        "mean_ms": r(mean),
    })
}

fn make_stt_config(model: &str, streaming: Option<&str>) -> SttConfig {
    SttConfig {
        provider: SttProviderKind::LocalWhisper,
        model: model.to_string(),
        streaming_model: streaming.map(|s| s.to_string()),
        language: "en".to_string(),
        ..SttConfig::default()
    }
}

fn default_repro_wavs() -> Vec<PathBuf> {
    let home = std::env::var("HOME").unwrap_or_default();
    let dir = PathBuf::from(home).join("Library/Application Support/bugle/dictation-repros");
    let mut entries: Vec<(f64, PathBuf)> = std::fs::read_dir(&dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wav"))
        .filter_map(|p| {
            let reader = hound::WavReader::open(&p).ok()?;
            let spec = reader.spec();
            let dur = reader.len() as f64 / (spec.sample_rate.max(1) as f64 * spec.channels.max(1) as f64);
            Some((dur, p))
        })
        .collect();
    entries.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    entries.into_iter().map(|(_, p)| p).collect()
}

fn trim_silence(pcm: &[f32]) -> &[f32] {
    let win = 800usize; // 50ms
    let is_active = |chunk: &[f32]| -> bool {
        let rms = (chunk.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>()
            / chunk.len().max(1) as f64)
            .sqrt();
        rms > 0.015
    };
    let start = (0..pcm.len())
        .step_by(win)
        .find(|&i| is_active(&pcm[i..(i + win).min(pcm.len())]))
        .unwrap_or(0);
    let end = (start..pcm.len())
        .step_by(win)
        .rev()
        .find(|&i| is_active(&pcm[i..(i + win).min(pcm.len())]))
        .map(|i| (i + win).min(pcm.len()))
        .unwrap_or(pcm.len());
    &pcm[start..end]
}

fn build_synthetic_30s(wavs: &[PathBuf]) -> Vec<f32> {
    // Concatenate trimmed real speech clips up to 30.5s so EVERY window (0.5s..30s) has real speech.
    let mut out = Vec::with_capacity(16_000 * 32);
    for p in wavs.iter().rev() {
        let pcm = load_wav_16k(p);
        let trimmed = trim_silence(&pcm);
        if trimmed.len() >= 16_000 {
            out.extend_from_slice(trimmed);
            out.extend(std::iter::repeat_n(0.0f32, 3_200)); // 200ms natural pause between clips
        }
        if out.len() >= 16_000 * 31 {
            break;
        }
    }
    if out.len() < 16_000 * 30 {
        let len = out.len();
        if len > 0 {
            while out.len() < 16_000 * 30 {
                let copy_n = len.min(16_000 * 30 - out.len());
                let slice = out[..copy_n].to_vec();
                out.extend_from_slice(&slice);
            }
        } else {
            out.resize(16_000 * 30, 0.01);
        }
    }
    out.truncate(16_000 * 30);
    out
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut mode = "parakeet".to_string();
    let mut soak_iters = 60usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" if i + 1 < args.len() => {
                mode = args[i + 1].clone();
                i += 2;
            }
            "--soak" if i + 1 < args.len() => {
                soak_iters = args[i + 1].parse().unwrap_or(60);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let wavs = default_repro_wavs();
    let speech_30s = build_synthetic_30s(&wavs);
    let mem_start = sample_mem();

    let result = match mode.as_str() {
        "baseline" => {
            serde_json::json!({
                "mode": "baseline",
                "mem_idle": mem_json(mem_start),
            })
        }
        "smart-turn" => {
            assert!(is_smart_turn_available(), "smart-turn model not cached");
            let t0 = Instant::now();
            let first = predict_smart_turn_eou(&speech_30s[..16_000 * 4]);
            let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mem_loaded = sample_mem();

            let mut lats = Vec::new();
            let mut checkpoints = Vec::new();
            let slice_secs = [1usize, 2, 4, 6, 8];
            for iter in 1..=soak_iters {
                let secs = slice_secs[iter % slice_secs.len()];
                let t = Instant::now();
                let _ = predict_smart_turn_eou(&speech_30s[..16_000 * secs]);
                lats.push(t.elapsed().as_secs_f64() * 1000.0);
                if iter == 1 || iter % 15 == 0 || iter == soak_iters {
                    checkpoints.push(serde_json::json!({
                        "iter": iter,
                        "mem": mem_json(sample_mem()),
                    }));
                }
            }
            let mem_after_soak = sample_mem();
            clear_smart_turn_cache();
            std::thread::sleep(Duration::from_millis(120));
            let mem_after_evict = sample_mem();

            serde_json::json!({
                "mode": "smart-turn",
                "first_prob": first,
                "cold_load_ms": (cold_ms * 10.0).round() / 10.0,
                "warm_latency": latency_stats(&lats),
                "mem_start": mem_json(mem_start),
                "mem_loaded": mem_json(mem_loaded),
                "mem_after_soak": mem_json(mem_after_soak),
                "mem_after_evict": mem_json(mem_after_evict),
                "checkpoints": checkpoints,
            })
        }
        "whisper-small" | "whisper-turbo" => {
            let is_small = mode == "whisper-small";
            let model_id = if is_small {
                "small.en-q5_1"
            } else {
                "large-v3-turbo-q8_0"
            };
            let cfg = make_stt_config(model_id, Some("same"));
            let opts = WhisperTranscribeOptions {
                use_streaming_model: is_small,
                streaming_mode: is_small,
                beam_size_override: if is_small { Some(1) } else { Some(3) },
                skip_eager_vad: true,
            };

            let t0 = Instant::now();
            if is_small {
                prewarm_streaming_whisper_model(&cfg).expect("prewarm small");
            } else {
                prewarm_primary_whisper_model(&cfg).expect("prewarm turbo");
            }
            let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mem_loaded = sample_mem();

            let mut window_curve = Vec::new();
            for &secs in &[1.0f64, 2.0, 4.0, 8.0, 12.0, 16.0, 20.0, 30.0] {
                let n = (secs * 16_000.0) as usize;
                let mut run_ms = Vec::new();
                for _ in 0..3 {
                    let res = transcribe_embedded_whisper_pcm_configured(
                        &cfg,
                        speech_30s[..n].to_vec(),
                        None,
                        opts,
                        None,
                        |_| {},
                    )
                    .await
                    .expect("whisper transcribe");
                    run_ms.push(res.timings.total_ms);
                }
                window_curve.push(serde_json::json!({
                    "secs": secs,
                    "latency": latency_stats(&run_ms),
                    "mem": mem_json(sample_mem()),
                }));
            }
            let mem_after_curve = sample_mem();
            let evicted = evict_idle_whisper_engines(Duration::ZERO, false);
            std::thread::sleep(Duration::from_millis(120));
            let mem_after_evict = sample_mem();

            serde_json::json!({
                "mode": mode,
                "model_id": model_id,
                "cold_load_ms": (cold_ms * 10.0).round() / 10.0,
                "mem_start": mem_json(mem_start),
                "mem_loaded": mem_json(mem_loaded),
                "mem_after_curve": mem_json(mem_after_curve),
                "evicted": evicted,
                "mem_after_evict": mem_json(mem_after_evict),
                "window_curve": window_curve,
            })
        }
        "whisper-dual" => {
            let cfg = make_stt_config("large-v3-turbo-q8_0", Some("small.en-q5_1"));
            let t0 = Instant::now();
            prewarm_streaming_whisper_model(&cfg).expect("prewarm small");
            let t1 = t0.elapsed().as_secs_f64() * 1000.0;
            let mem_after_small = sample_mem();
            prewarm_primary_whisper_model(&cfg).expect("prewarm turbo");
            let t2 = t0.elapsed().as_secs_f64() * 1000.0;
            let mem_after_both = sample_mem();
            let _ = predict_smart_turn_eou(&speech_30s[..16_000 * 4]);
            let mem_with_st = sample_mem();

            let stream_opts = WhisperTranscribeOptions {
                use_streaming_model: true,
                streaming_mode: true,
                beam_size_override: Some(1),
                skip_eager_vad: true,
            };
            let final_opts = WhisperTranscribeOptions {
                use_streaming_model: false,
                streaming_mode: false,
                beam_size_override: Some(3),
                skip_eager_vad: true,
            };
            let mut stream_ms = Vec::new();
            let mut final_ms = Vec::new();
            for &secs in &[4usize, 8, 12, 16, 20] {
                let pcm = speech_30s[..secs * 16_000].to_vec();
                let r1 = transcribe_embedded_whisper_pcm_configured(
                    &cfg,
                    pcm.clone(),
                    None,
                    stream_opts,
                    None,
                    |_| {},
                )
                .await
                .expect("stream");
                stream_ms.push(r1.timings.total_ms);
                let _ = predict_smart_turn_eou(&pcm[pcm.len().saturating_sub(16_000 * 8)..]);
                let r2 = transcribe_embedded_whisper_pcm_configured(
                    &cfg,
                    pcm,
                    None,
                    final_opts,
                    None,
                    |_| {},
                )
                .await
                .expect("final");
                final_ms.push(r2.timings.total_ms);
            }
            let mem_peak_work = sample_mem();
            let evicted = evict_idle_whisper_engines(Duration::ZERO, false);
            clear_smart_turn_cache();
            std::thread::sleep(Duration::from_millis(120));
            let mem_after_evict = sample_mem();

            serde_json::json!({
                "mode": "whisper-dual",
                "cold_small_ms": (t1 * 10.0).round() / 10.0,
                "cold_both_ms": (t2 * 10.0).round() / 10.0,
                "stream_4_20s": latency_stats(&stream_ms),
                "final_4_20s": latency_stats(&final_ms),
                "mem_start": mem_json(mem_start),
                "mem_after_small": mem_json(mem_after_small),
                "mem_after_both": mem_json(mem_after_both),
                "mem_with_smart_turn": mem_json(mem_with_st),
                "mem_after_work": mem_json(mem_peak_work),
                "evicted": evicted,
                "mem_after_evict": mem_json(mem_after_evict),
            })
        }
        "parakeet" => {
            // Load Smart Turn first (exact live desktop startup order) to exercise shared ORT env.
            let st_t0 = Instant::now();
            let st_first = predict_smart_turn_eou(&speech_30s[..16_000 * 4]);
            let st_cold_ms = st_t0.elapsed().as_secs_f64() * 1000.0;
            let mem_after_st = sample_mem();

            let pk_t0 = Instant::now();
            prewarm_parakeet_model().expect("prewarm parakeet");
            let pk_cold_ms = pk_t0.elapsed().as_secs_f64() * 1000.0;
            let mem_after_pk = sample_mem();

            // 1. Window scaling curve (0.5s .. 30s)
            let mut window_curve = Vec::new();
            for &secs in &[0.5f64, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 25.0, 30.0]
            {
                let n = (secs * 16_000.0) as usize;
                let mut run_ms = Vec::new();
                let mut dec_ms = Vec::new();
                let mut words = 0usize;
                for _ in 0..3 {
                    let res = transcribe_parakeet_pcm(speech_30s[..n].to_vec(), None, |_| {})
                        .await
                        .expect("parakeet window");
                    run_ms.push(res.timings.total_ms);
                    dec_ms.push(res.timings.decode_ms);
                    words = res.text.split_whitespace().count();
                }
                window_curve.push(serde_json::json!({
                    "secs": secs,
                    "words": words,
                    "total": latency_stats(&run_ms),
                    "decode": latency_stats(&dec_ms),
                    "mem": mem_json(sample_mem()),
                }));
            }
            let mem_after_curve = sample_mem();

            // 2. Edge cases: silence, low-RMS noise, abort-flag mid-decode
            let silence_res = transcribe_parakeet_pcm(vec![0.0f32; 32_000], None, |_| {})
                .await
                .expect("silence");
            let noise: Vec<f32> = (0..32_000u32)
                .map(|k| ((k.wrapping_mul(1103515245).wrapping_add(12345) & 0xffff) as f32 / 65536.0 - 0.5) * 0.002)
                .collect();
            let noise_res = transcribe_parakeet_pcm(noise, None, |_| {})
                .await
                .expect("noise");
            let abort_flag = Arc::new(AtomicBool::new(true));
            let abort_res =
                transcribe_parakeet_pcm(speech_30s[..16_000 * 10].to_vec(), Some(abort_flag), |_| {})
                    .await
                    .expect("abort");

            // 3. Over-time soak: N utterances of varying realistic lengths + interleaved Smart Turn
            let soak_lens_secs = [1.5f64, 3.0, 5.5, 8.0, 12.0, 16.0, 4.0, 2.0, 10.0, 20.0];
            let mut soak_pk_ms = Vec::with_capacity(soak_iters);
            let mut soak_st_ms = Vec::with_capacity(soak_iters);
            let mut soak_checkpoints = Vec::new();
            for iter in 1..=soak_iters {
                let secs = soak_lens_secs[(iter - 1) % soak_lens_secs.len()];
                let n = (secs * 16_000.0) as usize;
                let res = transcribe_parakeet_pcm(speech_30s[..n].to_vec(), None, |_| {})
                    .await
                    .expect("soak parakeet");
                soak_pk_ms.push(res.timings.total_ms);

                let st_start = Instant::now();
                let st_tail = n.min(16_000 * 8);
                let _ = predict_smart_turn_eou(&speech_30s[n - st_tail..n]);
                soak_st_ms.push(st_start.elapsed().as_secs_f64() * 1000.0);

                if iter == 1 || iter % 10 == 0 || iter == soak_iters {
                    soak_checkpoints.push(serde_json::json!({
                        "iter": iter,
                        "secs": secs,
                        "pk_ms": (res.timings.total_ms * 10.0).round() / 10.0,
                        "mem": mem_json(sample_mem()),
                    }));
                }
            }
            let mem_after_soak = sample_mem();

            // Compare first-half vs second-half soak latency to detect drift
            let half = soak_pk_ms.len() / 2;
            let first_half = latency_stats(&soak_pk_ms[..half]);
            let second_half = latency_stats(&soak_pk_ms[half..]);

            // 4. Eviction + Reload cycle
            let evicted = evict_idle_parakeet_engine(Duration::ZERO, false);
            std::thread::sleep(Duration::from_millis(150));
            let mem_after_evict = sample_mem();
            let cached_after_evict = is_parakeet_cached();

            let reload_t0 = Instant::now();
            let reload_res = transcribe_parakeet_pcm(speech_30s[..16_000 * 4].to_vec(), None, |_| {})
                .await
                .expect("reload parakeet");
            let reload_ms = reload_t0.elapsed().as_secs_f64() * 1000.0;
            let mem_after_reload = sample_mem();

            serde_json::json!({
                "mode": "parakeet",
                "smart_turn_first_prob": st_first,
                "smart_turn_cold_ms": (st_cold_ms * 10.0).round() / 10.0,
                "parakeet_cold_ms": (pk_cold_ms * 10.0).round() / 10.0,
                "mem_start": mem_json(mem_start),
                "mem_after_smart_turn": mem_json(mem_after_st),
                "mem_after_parakeet_load": mem_json(mem_after_pk),
                "mem_after_curve": mem_json(mem_after_curve),
                "mem_after_soak": mem_json(mem_after_soak),
                "evicted": evicted,
                "cached_after_evict": cached_after_evict,
                "mem_after_evict": mem_json(mem_after_evict),
                "reload_total_ms": (reload_ms * 10.0).round() / 10.0,
                "reload_text_len": reload_res.text.len(),
                "mem_after_reload": mem_json(mem_after_reload),
                "edge_cases": {
                    "silence_text": silence_res.text,
                    "noise_text": noise_res.text,
                    "aborted_text": abort_res.text,
                },
                "window_curve": window_curve,
                "soak": {
                    "iters": soak_iters,
                    "parakeet_all": latency_stats(&soak_pk_ms),
                    "parakeet_first_half": first_half,
                    "parakeet_second_half": second_half,
                    "smart_turn_all": latency_stats(&soak_st_ms),
                    "checkpoints": soak_checkpoints,
                }
            })
        }
        "suite" => {
            use dictation_core::LiveDictationEngine;

            let _ = predict_smart_turn_eou(&speech_30s[..16_000 * 4]);
            prewarm_parakeet_model().expect("prewarm parakeet");
            let mem_warm = sample_mem();

            // 1. Diverse real WAV corpus across short / medium / long duration buckets.
            let mut bucket_cases = Vec::new();
            let mut short_clips = Vec::new();
            let mut med_clips = Vec::new();
            let mut long_clips = Vec::new();
            for p in &wavs {
                let pcm = load_wav_16k(p);
                let dur = pcm.len() as f64 / 16_000.0;
                if (1.5..=3.5).contains(&dur) && short_clips.len() < 4 {
                    short_clips.push(("short", p.clone(), pcm, dur));
                } else if (4.5..=10.5).contains(&dur) && med_clips.len() < 4 {
                    med_clips.push(("medium", p.clone(), pcm, dur));
                } else if dur >= 12.0 && long_clips.len() < 4 {
                    long_clips.push(("long", p.clone(), pcm, dur));
                }
            }
            for (bucket, path, pcm, dur) in short_clips
                .into_iter()
                .chain(med_clips)
                .chain(long_clips)
            {
                let res = transcribe_parakeet_pcm(pcm.clone(), None, |_| {})
                    .await
                    .expect("corpus parakeet");
                let st_t0 = Instant::now();
                let st_tail = pcm.len().min(16_000 * 8);
                let st_prob = predict_smart_turn_eou(&pcm[pcm.len() - st_tail..]);
                let st_ms = st_t0.elapsed().as_secs_f64() * 1000.0;
                let rtf = if dur > 0.0 {
                    (res.timings.total_ms / 1000.0) / dur
                } else {
                    0.0
                };
                bucket_cases.push(serde_json::json!({
                    "bucket": bucket,
                    "file": path.file_name().and_then(|s| s.to_str()).unwrap_or(""),
                    "dur_secs": (dur * 100.0).round() / 100.0,
                    "pk_total_ms": res.timings.total_ms,
                    "pk_decode_ms": res.timings.decode_ms,
                    "rtf": (rtf * 10000.0).round() / 10000.0,
                    "speedup_x": if rtf > 0.0 { ((1.0 / rtf) * 10.0).round() / 10.0 } else { 0.0 },
                    "words": res.text.split_whitespace().count(),
                    "avg_token_prob": res.avg_token_prob.map(|p| (p as f64 * 1000.0).round() / 1000.0),
                    "st_ms": (st_ms * 10.0).round() / 10.0,
                    "st_prob": st_prob.map(|p| (p as f64 * 1000.0).round() / 1000.0),
                }));
            }
            let mem_after_corpus = sample_mem();

            // 2. Continuous 60-second rolling-window dictation simulation (every 0.5s tick).
            let mut speech_60s = Vec::with_capacity(16_000 * 60);
            speech_60s.extend_from_slice(&speech_30s);
            speech_60s.extend_from_slice(&speech_30s);
            let mut engine = LiveDictationEngine::new(false);
            let mut tick_ms = Vec::new();
            let mut tick_win_secs = Vec::new();
            let mut total_backspaces = 0usize;
            let mut total_inserts = 0usize;
            let mut pass_count = 0usize;

            for tick in 1..=120usize {
                let end_sample = (tick * 8_000).min(speech_60s.len());
                let full_pcm = &speech_60s[..end_sample];
                let Some(slice) = engine.slice_window(full_pcm) else {
                    continue;
                };
                let win_secs = slice.len() as f64 / 16_000.0;
                let res = transcribe_parakeet_pcm(slice.to_vec(), None, |_| {})
                    .await
                    .expect("rolling parakeet");
                tick_ms.push(res.timings.total_ms);
                tick_win_secs.push(win_secs);
                if let Some(plan) = engine.plan_pass(end_sample, &res.text) {
                    if let Some((bs, ref ins)) = plan.delta {
                        total_backspaces += bs;
                        total_inserts += ins.chars().count();
                    }
                    engine.commit_pass(&plan, true);
                    pass_count += 1;
                }
            }
            // Check for unexpected immediate 5-gram duplicate repeats in typed_text.
            let typed_words: Vec<String> = engine
                .typed_text
                .split_whitespace()
                .map(|w| {
                    w.chars()
                        .filter(|c| c.is_alphanumeric())
                        .collect::<String>()
                        .to_ascii_lowercase()
                })
                .filter(|w| !w.is_empty())
                .collect();
            let mut dup_5grams = 0usize;
            if typed_words.len() >= 10 {
                for i in 0..typed_words.len().saturating_sub(10) {
                    let g = &typed_words[i..i + 5];
                    // Look within next 25 words for accidental clause re-type (skip the 30s loop wrap).
                    let search_end = (i + 25).min(typed_words.len().saturating_sub(5));
                    if (i + 5..=search_end).any(|j| &typed_words[j..j + 5] == g) {
                        dup_5grams += 1;
                    }
                }
            }
            let max_win_secs = tick_win_secs
                .iter()
                .copied()
                .fold(0.0f64, f64::max);
            let mem_after_60s = sample_mem();

            // 3. Concurrent Parakeet + Smart Turn stress test (20 overlapping rounds).
            let mut conc_pk_ms = Vec::new();
            let mut conc_st_ms = Vec::new();
            for round in 0..20usize {
                let secs = [2usize, 4, 8, 12, 6][round % 5];
                let pk_pcm = speech_30s[..secs * 16_000].to_vec();
                let st_pcm = speech_30s[..8 * 16_000].to_vec();
                let pk_fut = transcribe_parakeet_pcm(pk_pcm, None, |_| {});
                let st_fut = tokio::task::spawn_blocking(move || {
                    let t0 = Instant::now();
                    let p = predict_smart_turn_eou(&st_pcm);
                    (p, t0.elapsed().as_secs_f64() * 1000.0)
                });
                let (pk_res, st_res) = tokio::join!(pk_fut, st_fut);
                let pk_res = pk_res.expect("concurrent pk");
                let (st_p, st_ms) = st_res.expect("concurrent st");
                assert!(st_p.is_some(), "concurrent smart turn returned None");
                conc_pk_ms.push(pk_res.timings.total_ms);
                conc_st_ms.push(st_ms);
            }
            let mem_after_concurrent = sample_mem();

            // 4. Tiny / empty / silence / abort edge cases.
            let empty_res = transcribe_parakeet_pcm(Vec::new(), None, |_| {})
                .await
                .expect("empty");
            let tiny_res = transcribe_parakeet_pcm(vec![0.1f32; 800], None, |_| {})
                .await
                .expect("tiny 50ms");

            serde_json::json!({
                "mode": "suite",
                "mem_warm": mem_json(mem_warm),
                "mem_after_corpus": mem_json(mem_after_corpus),
                "mem_after_60s_rolling": mem_json(mem_after_60s),
                "mem_after_concurrent": mem_json(mem_after_concurrent),
                "corpus": bucket_cases,
                "rolling_60s": {
                    "ticks": tick_ms.len(),
                    "committed_passes": pass_count,
                    "rollovers": engine.rollover_events.len(),
                    "max_window_secs": (max_win_secs * 100.0).round() / 100.0,
                    "typed_words": typed_words.len(),
                    "total_backspaces": total_backspaces,
                    "total_inserts": total_inserts,
                    "backspace_ratio": if total_inserts > 0 { ((total_backspaces as f64 / total_inserts as f64) * 10000.0).round() / 10000.0 } else { 0.0 },
                    "accidental_dup_5grams": dup_5grams,
                    "latency": latency_stats(&tick_ms),
                },
                "concurrent_20_rounds": {
                    "parakeet": latency_stats(&conc_pk_ms),
                    "smart_turn": latency_stats(&conc_st_ms),
                },
                "edge_cases": {
                    "empty_text": empty_res.text,
                    "tiny_50ms_text": tiny_res.text,
                },
            })
        }
        "dense-suite" => {
            use dictation_core::LiveDictationEngine;

            let _ = predict_smart_turn_eou(&speech_30s[..16_000 * 4]);
            prewarm_parakeet_model().expect("prewarm parakeet");
            let mem_warm = sample_mem();

            // Gather distinct dense real-speech WAVs from dev-recorder/clips & flags (never committed).
            let home = std::env::var("HOME").unwrap_or_default();
            let mut dense_clips: Vec<(String, Vec<f32>)> = Vec::new();
            for sub in ["Library/Application Support/bugle/dev-recorder/clips", "Library/Application Support/bugle/dev-recorder/flags"] {
                let dir = PathBuf::from(&home).join(sub);
                let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
                    .ok()
                    .into_iter()
                    .flatten()
                    .filter_map(|e| e.ok())
                    .map(|e| e.path())
                    .collect();
                entries.sort();
                entries.reverse();
                for entry in entries {
                    let wav = entry.join("processed.wav");
                    if !wav.is_file() {
                        continue;
                    }
                    let name = entry.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
                    // Avoid loading the same recording twice (clips vs flags).
                    if name.starts_with("flag-20261229-075452") {
                        continue;
                    }
                    let pcm = load_wav_16k(&wav);
                    let trimmed = trim_silence(&pcm).to_vec();
                    if trimmed.len() >= 16_000 * 2 {
                        dense_clips.push((name, trimmed));
                    }
                    if dense_clips.len() >= 8 {
                        break;
                    }
                }
            }

            // 1. Dense-speech scaling curve (1s..28s on the user's 28.5s dense 88-word clip).
            let mut dense_curve = Vec::new();
            let mut goal_replay = serde_json::json!(null);
            if let Some((clip_name, clip_pcm)) = dense_clips.first() {
                for &secs in &[1.0f64, 2.0, 4.0, 8.0, 12.0, 16.0, 20.0, 25.0] {
                    let n = ((secs * 16_000.0) as usize).min(clip_pcm.len());
                    if n < (secs * 15_000.0) as usize {
                        continue;
                    }
                    let mut run_ms = Vec::new();
                    let mut dec_ms = Vec::new();
                    let mut words = 0usize;
                    for _ in 0..3 {
                        let res = transcribe_parakeet_pcm(clip_pcm[..n].to_vec(), None, |_| {})
                            .await
                            .expect("dense curve");
                        run_ms.push(res.timings.total_ms);
                        dec_ms.push(res.timings.decode_ms);
                        words = res.text.split_whitespace().count();
                    }
                    dense_curve.push(serde_json::json!({
                        "secs": secs,
                        "words": words,
                        "total": latency_stats(&run_ms),
                        "decode": latency_stats(&dec_ms),
                        "mem": mem_json(sample_mem()),
                    }));
                }

                // 2. Full streaming LiveDictationEngine replay of the exact 28.5s clip at 0.5s ticks.
                let mut eng = LiveDictationEngine::new(false);
                let mut pass_ms = Vec::new();
                let mut total_bs = 0usize;
                let mut total_ins = 0usize;
                for end in (8_000..=clip_pcm.len()).step_by(8_000) {
                    let Some(slice) = eng.slice_window(&clip_pcm[..end]) else {
                        continue;
                    };
                    let res = transcribe_parakeet_pcm(slice.to_vec(), None, |_| {})
                        .await
                        .expect("replay tick");
                    pass_ms.push(res.timings.total_ms);
                    if let Some(plan) = eng.plan_pass(end, &res.text) {
                        if let Some((bs, ref ins)) = plan.delta {
                            total_bs += bs;
                            total_ins += ins.chars().count();
                        }
                        eng.commit_pass(&plan, true);
                    }
                }
                let final_res = transcribe_parakeet_pcm(
                    eng.slice_window(clip_pcm).unwrap_or(clip_pcm).to_vec(),
                    None,
                    |_| {},
                )
                .await
                .expect("replay final");
                if let Some(plan) = eng.plan_pass(clip_pcm.len(), &final_res.text) {
                    if let Some((bs, ref ins)) = plan.delta {
                        total_bs += bs;
                        total_ins += ins.chars().count();
                    }
                    eng.commit_pass(&plan, true);
                }
                let lower = eng.typed_text.to_ascii_lowercase();
                goal_replay = serde_json::json!({
                    "clip": clip_name,
                    "dur_secs": (clip_pcm.len() as f64 / 16_000.0 * 100.0).round() / 100.0,
                    "ticks": pass_ms.len(),
                    "rollovers": eng.rollover_events.len(),
                    "typed_words": eng.typed_text.split_whitespace().count(),
                    "total_backspaces": total_bs,
                    "total_inserts": total_ins,
                    "test_cases_occurrences": lower.matches("different test cases").count(),
                    "latency": latency_stats(&pass_ms),
                    "typed_text": eng.typed_text,
                });
            }

            // 3. Continuous ~60s+ non-repeating dense multi-clip rolling dictation simulation.
            let mut long_stream = Vec::new();
            for (_, pcm) in &dense_clips {
                long_stream.extend_from_slice(pcm);
                long_stream.extend(std::iter::repeat_n(0.0f32, 4_800)); // 300ms pause
                if long_stream.len() >= 16_000 * 65 {
                    break;
                }
            }
            let mut eng60 = LiveDictationEngine::new(false);
            let mut lats60 = Vec::new();
            let mut max_win60 = 0.0f64;
            let mut bs60 = 0usize;
            let mut ins60 = 0usize;
            for end in (8_000..=long_stream.len()).step_by(8_000) {
                let Some(slice) = eng60.slice_window(&long_stream[..end]) else {
                    continue;
                };
                max_win60 = max_win60.max(slice.len() as f64 / 16_000.0);
                let res = transcribe_parakeet_pcm(slice.to_vec(), None, |_| {})
                    .await
                    .expect("60s tick");
                lats60.push(res.timings.total_ms);
                if let Some(plan) = eng60.plan_pass(end, &res.text) {
                    if let Some((bs, ref ins)) = plan.delta {
                        bs60 += bs;
                        ins60 += ins.chars().count();
                    }
                    eng60.commit_pass(&plan, true);
                }
            }
            let words60: Vec<String> = eng60
                .typed_text
                .split_whitespace()
                .map(|w| w.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_ascii_lowercase())
                .filter(|w| !w.is_empty())
                .collect();
            let mut dup5_60 = 0usize;
            if words60.len() >= 10 {
                for i in 0..words60.len().saturating_sub(10) {
                    let g = &words60[i..i + 5];
                    let search_end = (i + 25).min(words60.len().saturating_sub(5));
                    if (i + 5..=search_end).any(|j| &words60[j..j + 5] == g) {
                        dup5_60 += 1;
                    }
                }
            }
            let mem_end = sample_mem();

            serde_json::json!({
                "mode": "dense-suite",
                "clips_used": dense_clips.len(),
                "mem_warm": mem_json(mem_warm),
                "mem_end": mem_json(mem_end),
                "dense_curve": dense_curve,
                "goal_clip_replay": goal_replay,
                "dense_60s_rolling": {
                    "dur_secs": (long_stream.len() as f64 / 16_000.0 * 100.0).round() / 100.0,
                    "ticks": lats60.len(),
                    "rollovers": eng60.rollover_events.len(),
                    "max_window_secs": (max_win60 * 100.0).round() / 100.0,
                    "typed_words": words60.len(),
                    "total_backspaces": bs60,
                    "total_inserts": ins60,
                    "backspace_ratio": if ins60 > 0 { ((bs60 as f64 / ins60 as f64) * 10000.0).round() / 10000.0 } else { 0.0 },
                    "accidental_dup_5grams": dup5_60,
                    "latency": latency_stats(&lats60),
                },
            })
        }
        other => {
            eprintln!("Unknown --mode {other}");
            std::process::exit(2);
        }
    };

    println!("{}", serde_json::to_string_pretty(&result).unwrap());
}
