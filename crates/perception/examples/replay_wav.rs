use std::env;
use std::path::Path;
use std::time::{Duration, Instant};

use perception::{
    analyze_silero_vad_speech, ensure_silero_vad_model, evict_idle_whisper_engines,
    transcribe_embedded_whisper_pcm_detailed, DEFAULT_SILERO_SPEECH_THRESHOLD,
};
use shared_types::SttConfig;

fn load_wav_16k(path: &str) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    let spec = reader.spec();
    let max_val = (1i64 << (spec.bits_per_sample - 1)) as f32;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => reader
            .samples::<i32>()
            .map(|s| s.unwrap() as f32 / max_val)
            .collect(),
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.unwrap()).collect(),
    };
    let ch = spec.channels.max(1) as usize;
    let mono: Vec<f32> = if ch == 1 {
        raw
    } else {
        raw.chunks(ch)
            .map(|f| f.iter().sum::<f32>() / f.len() as f32)
            .collect()
    };
    if spec.sample_rate == 16_000 {
        return mono;
    }
    let ratio = spec.sample_rate as f64 / 16_000.0;
    let out_len = ((mono.len() as f64) / ratio).max(1.0) as usize;
    (0..out_len)
        .map(|i| {
            let pos = i as f64 * ratio;
            let idx = pos.floor() as usize;
            let frac = (pos - idx as f64) as f32;
            let s0 = mono.get(idx).copied().unwrap_or(0.0);
            let s1 = mono.get(idx + 1).copied().unwrap_or(s0);
            s0 + (s1 - s0) * frac
        })
        .collect()
}

fn normalize_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric() || *c == '\'')
                .flat_map(|c| c.to_lowercase())
                .collect::<String>()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

fn word_edit_distance(a: &[String], b: &[String]) -> usize {
    let m = a.len();
    let n = b.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

struct ParityRun {
    text: String,
    inference_ms: f64,
    avg_prob: Option<f32>,
}

async fn run_model_over_wavs(
    model_id: &str,
    beam: u8,
    clips: &[(String, Vec<f32>, f64)],
) -> (f64, Vec<ParityRun>) {
    let cfg = SttConfig {
        model: model_id.to_string(),
        final_pass_beam_size: beam,
        language: "en-US".to_string(),
        ..SttConfig::default()
    };
    let warmup_pcm = clips
        .first()
        .map(|(_, pcm, _)| pcm[..pcm.len().min(32_000)].to_vec())
        .unwrap_or_else(|| vec![0.0; 16_000]);
    let t0 = Instant::now();
    let _ = transcribe_embedded_whisper_pcm_detailed(
        &cfg,
        warmup_pcm,
        None,
        false,
        beam == 1,
        None,
        |_| {},
    )
    .await
    .expect("warmup");
    let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut runs = Vec::with_capacity(clips.len());
    for (_, pcm, _) in clips {
        let res = transcribe_embedded_whisper_pcm_detailed(
            &cfg,
            pcm.clone(),
            None,
            false,
            beam == 1,
            None,
            |_| {},
        )
        .await
        .expect("parity transcribe");
        runs.push(ParityRun {
            text: res.text,
            inference_ms: res.inference_ms,
            avg_prob: res.avg_token_prob,
        });
    }
    (cold_ms, runs)
}

async fn run_parity_pair(
    label: &str,
    ref_model: &str,
    quant_model: &str,
    beam: u8,
    clips: &[(String, Vec<f32>, f64)],
) {
    println!(
        "\n================================================================================\n\
         PARITY: {label} ({ref_model} vs {quant_model}, beam={beam}, {} clips)\n\
         ================================================================================",
        clips.len()
    );
    let evicted_before = evict_idle_whisper_engines(Duration::ZERO, false);
    if evicted_before > 0 {
        println!("  (evicted {evicted_before} cached engine(s) before reference run)");
    }
    let (ref_cold_ms, ref_runs) = run_model_over_wavs(ref_model, beam, clips).await;
    let evicted_mid = evict_idle_whisper_engines(Duration::ZERO, false);
    println!(
        "  {ref_model}: cold load+warmup = {:.0}ms | evicted {evicted_mid} Metal engine(s) via idle evictor",
        ref_cold_ms
    );

    let (q_cold_ms, q_runs) = run_model_over_wavs(quant_model, beam, clips).await;
    println!("  {quant_model}: cold load+warmup = {:.0}ms", q_cold_ms);

    println!(
        "\n  {:42} {:>6} {:>8} {:>8} {:>7} {:>6} {:>6} {:>8}",
        "Clip", "Dur(s)", "FP16ms", "Q5ms", "Ratio", "Exact", "Norm", "WordDiff"
    );
    let mut exact_matches = 0usize;
    let mut norm_matches = 0usize;
    let mut total_ref_words = 0usize;
    let mut total_word_edits = 0usize;
    let mut ref_times = Vec::with_capacity(clips.len());
    let mut q_times = Vec::with_capacity(clips.len());
    let mut diffs: Vec<(String, String, String, usize, usize)> = Vec::new();

    for ((name, _, dur), (r, q)) in clips.iter().zip(ref_runs.iter().zip(q_runs.iter())) {
        let exact = r.text.trim() == q.text.trim();
        let rw = normalize_words(&r.text);
        let qw = normalize_words(&q.text);
        let norm = rw == qw;
        let edits = word_edit_distance(&rw, &qw);
        if exact {
            exact_matches += 1;
        }
        if norm {
            norm_matches += 1;
        }
        total_ref_words += rw.len();
        total_word_edits += edits;
        ref_times.push(r.inference_ms);
        q_times.push(q.inference_ms);

        let ratio = if q.inference_ms > 0.0 {
            r.inference_ms / q.inference_ms
        } else {
            1.0
        };
        println!(
            "  {:42} {:>6.2} {:>7.0}ms {:>7.0}ms {:>6.2}x {:>6} {:>6} {:>3}/{:<4}",
            name,
            dur,
            r.inference_ms,
            q.inference_ms,
            ratio,
            if exact { "YES" } else { "no" },
            if norm { "YES" } else { "no" },
            edits,
            rw.len()
        );
        if !exact {
            diffs.push((name.clone(), r.text.clone(), q.text.clone(), edits, rw.len()));
        }
    }

    let mut ref_sorted = ref_times.clone();
    let mut q_sorted = q_times.clone();
    ref_sorted.sort_by(|a, b| a.total_cmp(b));
    q_sorted.sort_by(|a, b| a.total_cmp(b));

    let ref_mean = ref_times.iter().sum::<f64>() / ref_times.len().max(1) as f64;
    let q_mean = q_times.iter().sum::<f64>() / q_times.len().max(1) as f64;
    let ref_med = percentile(&ref_sorted, 0.50);
    let q_med = percentile(&q_sorted, 0.50);
    let ref_p95 = percentile(&ref_sorted, 0.95);
    let q_p95 = percentile(&q_sorted, 0.95);
    let wer_pct = if total_ref_words > 0 {
        (total_word_edits as f64 / total_ref_words as f64) * 100.0
    } else {
        0.0
    };
    let ref_prob_avg: f32 = {
        let vals: Vec<f32> = ref_runs.iter().filter_map(|r| r.avg_prob).collect();
        if vals.is_empty() { 0.0 } else { vals.iter().sum::<f32>() / vals.len() as f32 }
    };
    let q_prob_avg: f32 = {
        let vals: Vec<f32> = q_runs.iter().filter_map(|r| r.avg_prob).collect();
        if vals.is_empty() { 0.0 } else { vals.iter().sum::<f32>() / vals.len() as f32 }
    };

    println!("\n  Summary ({label}, beam={beam}):");
    println!(
        "    Cold load:    FP16={:.0}ms  |  Q5={:.0}ms  ({:.2}x)",
        ref_cold_ms,
        q_cold_ms,
        ref_cold_ms / q_cold_ms.max(1.0)
    );
    println!(
        "    Warm latency: FP16 mean={:.0}ms med={:.0}ms p95={:.0}ms  |  Q5 mean={:.0}ms med={:.0}ms p95={:.0}ms  ({:.2}x mean)",
        ref_mean,
        ref_med,
        ref_p95,
        q_mean,
        q_med,
        q_p95,
        ref_mean / q_mean.max(1.0)
    );
    println!(
        "    Confidence:   FP16 avg_prob={:.4}  |  Q5 avg_prob={:.4}",
        ref_prob_avg, q_prob_avg
    );
    println!(
        "    Parity:       exact={}/{} ({:.1}%)  |  normalized(words)={}/{} ({:.1}%)  |  WER={:.2}% ({}/{} words)",
        exact_matches,
        clips.len(),
        exact_matches as f64 * 100.0 / clips.len().max(1) as f64,
        norm_matches,
        clips.len(),
        norm_matches as f64 * 100.0 / clips.len().max(1) as f64,
        wer_pct,
        total_word_edits,
        total_ref_words
    );

    if !diffs.is_empty() {
        println!("\n  Transcript differences ({}):", diffs.len());
        for (name, r_txt, q_txt, edits, r_words) in diffs {
            println!("    [{name}] (word edits: {edits}/{r_words})");
            println!("      FP16: {r_txt}");
            println!("      Q5  : {q_txt}");
        }
    }
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage:\n  replay_wav <wav_path> [prompt | --bench]\n  replay_wav --parity <wav1> [wav2 ...]");
        std::process::exit(1);
    }

    if args[1] == "--stream" {
        if args.len() < 4 {
            eprintln!("Usage: replay_wav --stream <model_id> <wav_path> [step_ms]");
            std::process::exit(1);
        }
        let model_id = &args[2];
        let wav_path = &args[3];
        let step_ms: usize = args
            .get(4)
            .and_then(|s| s.parse().ok())
            .unwrap_or(200);
        let pcm = load_wav_16k(wav_path);
        let _ = ensure_silero_vad_model().await;
        let vad = dictation_core::engine::VadBackend {
            is_available: perception::is_silero_vad_available,
            speech_sample_bounds_from: |slice, min_rel, min_frames| {
                let analysis = perception::analyze_silero_vad_speech(slice)?;
                Some(analysis.speech_sample_bounds_from(
                    min_rel,
                    DEFAULT_SILERO_SPEECH_THRESHOLD,
                    min_frames,
                ))
            },
            has_human_speech: |slice, min_frames| {
                perception::silero_has_human_speech(
                    slice,
                    DEFAULT_SILERO_SPEECH_THRESHOLD,
                    min_frames,
                )
            },
        };
        let use_silero = !args.iter().any(|a| a == "--no-silero");
        let mut engine = dictation_core::engine::LiveDictationEngine::new(false)
            .with_silero_vad(use_silero)
            .with_vad_backend(vad);
        let use_pipeline = !args.iter().any(|a| a == "--no-pipeline");
        let text_pipeline = dictation_core::DictationTextPipeline::new(use_pipeline, &[]);
        let cfg = SttConfig {
            model: model_id.to_string(),
            final_pass_beam_size: 3,
            language: "en-US".to_string(),
            ..SttConfig::default()
        };
        let step_samples = (step_ms * 16).max(320);
        let mut pass_num = 0usize;
        let mut prev_rollovers = 0usize;
        let mut cursor = step_samples;
        while cursor <= pcm.len() {
            let slice = &pcm[..cursor];
            if let Some(win) = engine.slice_window_from(0, slice) {
                while prev_rollovers < engine.rollover_events.len() {
                    let ev = &engine.rollover_events[prev_rollovers];
                    println!(
                        "  [ROLLOVER {:?}] at {:.2}s: win {:.2}s -> {:.2}s (prefix={:?})",
                        ev.kind,
                        ev.sample_count as f64 / 16_000.0,
                        ev.prev_window_start as f64 / 16_000.0,
                        ev.new_window_start as f64 / 16_000.0,
                        engine.committed_window_prefix,
                    );
                    prev_rollovers += 1;
                }
                let res = transcribe_embedded_whisper_pcm_detailed(
                    &cfg,
                    win.to_vec(),
                    None,
                    false,
                    true,
                    None,
                    |_| {},
                )
                .await
                .expect("stream transcribe");
                let cleaned = if use_pipeline {
                    text_pipeline.apply(&res.text)
                } else {
                    res.text.clone()
                };
                pass_num += 1;
                if let Some(plan) = engine.plan_pass(cursor, &cleaned) {
                    let typed_ok = plan.delta.is_some();
                    let _ = engine.commit_pass(&plan, typed_ok);
                    println!(
                        "P{:02} @{:5.2}s [win={:.2}s..{:.2}s] raw={:?} clean={:?}\n    delta={:?} strat={:?} typed={:?}",
                        pass_num,
                        cursor as f64 / 16_000.0,
                        engine.window_start_sample as f64 / 16_000.0,
                        (engine.window_start_sample + win.len()) as f64 / 16_000.0,
                        res.text,
                        cleaned,
                        plan.delta,
                        plan.strategy,
                        engine.typed_text,
                    );
                } else {
                    println!(
                        "P{:02} @{:5.2}s [win={:.2}s] raw={:?} clean={:?} -> NONE",
                        pass_num,
                        cursor as f64 / 16_000.0,
                        engine.window_start_sample as f64 / 16_000.0,
                        res.text,
                        cleaned,
                    );
                }
            }
            if cursor == pcm.len() {
                break;
            }
            cursor = (cursor + step_samples).min(pcm.len());
        }
        println!("\nFINAL TYPED: {:?}", engine.typed_text);
        perception::clear_whisper_cache();
        return;
    }

    if args[1] == "--parity" {
        // Optional repeatable `--pair <ref_model>:<quant_model>:<beam>` before WAV paths.
        let mut pairs: Vec<(String, String, u8)> = Vec::new();
        let mut wav_paths: Vec<&String> = Vec::new();
        let mut i = 2;
        while i < args.len() {
            if args[i] == "--pair" {
                if i + 1 >= args.len() {
                    eprintln!("--pair requires <ref_model>:<quant_model>:<beam>");
                    std::process::exit(1);
                }
                let spec = &args[i + 1];
                let parts: Vec<&str> = spec.split(':').collect();
                if parts.len() != 3 {
                    eprintln!("Invalid --pair '{spec}', expected <ref>:<quant>:<beam>");
                    std::process::exit(1);
                }
                let beam: u8 = parts[2].parse().expect("valid beam size u8");
                pairs.push((parts[0].to_string(), parts[1].to_string(), beam));
                i += 2;
            } else {
                wav_paths.push(&args[i]);
                i += 1;
            }
        }
        if wav_paths.is_empty() {
            eprintln!("Usage: replay_wav --parity [--pair <ref>:<quant>:<beam>]... <wav1> [wav2 ...]");
            std::process::exit(1);
        }
        if pairs.is_empty() {
            pairs.push((
                "large-v3-turbo".to_string(),
                "large-v3-turbo-q5_0".to_string(),
                3,
            ));
            pairs.push((
                "large-v3-turbo".to_string(),
                "large-v3-turbo-q5_0".to_string(),
                1,
            ));
        }
        let mut clips = Vec::with_capacity(wav_paths.len());
        for path in wav_paths {
            let pcm = load_wav_16k(path);
            let dur = pcm.len() as f64 / 16_000.0;
            let name = Path::new(path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(path)
                .to_string();
            clips.push((name, pcm, dur));
        }
        for (ref_model, quant_model, beam) in &pairs {
            let mode = if *beam == 1 { "STREAMING" } else { "FINAL" };
            let label = format!("{ref_model} vs {quant_model} {mode}");
            run_parity_pair(&label, ref_model, quant_model, *beam, &clips).await;
        }
        perception::clear_whisper_cache();
        return;
    }

    let wav_path = &args[1];
    let prompt = args.get(2).map(|s| s.as_str());
    let pcm = load_wav_16k(wav_path);
    println!(
        "Loaded {} ({:.2}s, {} samples)",
        wav_path,
        pcm.len() as f64 / 16_000.0,
        pcm.len()
    );

    // Ensure ~885 KB Silero VAD model is cached and inspect its per-second speech probabilities.
    let vad_ready = ensure_silero_vad_model().await.is_ok();
    let vad_analysis = if vad_ready {
        analyze_silero_vad_speech(&pcm)
    } else {
        None
    };
    if let Some(ref vad) = vad_analysis {
        let (frames, max_run) = vad.frame_stats(DEFAULT_SILERO_SPEECH_THRESHOLD);
        println!(
            "Silero VAD: {:.2}ms CPU | max_prob={:.3} | speech_frames={} | max_run={} | has_speech={}",
            vad.inference_ms,
            vad.max_prob,
            frames,
            max_run,
            vad.has_speech(DEFAULT_SILERO_SPEECH_THRESHOLD, 2)
        );
    }

    // Inspect 1-second energy + Silero VAD buckets so speech vs keyboard clicks are immediately visible.
    println!("\n--- 1s Energy + Silero VAD Profile (peak / rms / max_vad) ---");
    for (sec, chunk) in pcm.chunks(16_000).enumerate() {
        let peak = chunk.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        let rms = (chunk.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>()
            / chunk.len() as f64)
            .sqrt() as f32;
        let vad_p = vad_analysis
            .as_ref()
            .map(|v| {
                v.segment_stats(
                    sec * 16_000,
                    (sec + 1) * 16_000,
                    DEFAULT_SILERO_SPEECH_THRESHOLD,
                )
                .0
            })
            .unwrap_or(-1.0);
        let bar = "#".repeat(((rms * 250.0) as usize).min(24));
        println!(
            "  {:02}s..{:02}s  peak={:.3}  rms={:.4}  vad={:.3}  {}",
            sec,
            sec + 1,
            peak,
            rms,
            vad_p,
            bar
        );
    }

    if prompt == Some("--parakeet") {
        let hotwords_arg = args.get(3).map(|s| s.as_str());
        let cfg = SttConfig {
            model: perception::parakeet::PARAKEET_TDT_V2_MODEL_ID.to_string(),
            language: "en-US".to_string(),
            ..SttConfig::default()
        };
        // Warmup pass
        let _ = transcribe_embedded_whisper_pcm_detailed(
            &cfg,
            pcm[..pcm.len().min(32_000)].to_vec(),
            None,
            false,
            true,
            None,
            |_| {},
        )
        .await
        .expect("parakeet warmup");

        let base = transcribe_embedded_whisper_pcm_detailed(
            &cfg,
            pcm.clone(),
            None,
            false,
            true,
            None,
            |_| {},
        )
        .await
        .expect("parakeet baseline");
        println!(
            "\n[Parakeet TDT baseline (NO hotwords)]\n  ms={:.1}  avg_prob={:?}  min_prob={:?}\n  text: {}",
            base.inference_ms, base.avg_token_prob, base.min_token_prob, base.text
        );

        if let Some(hw) = hotwords_arg {
            let biased = transcribe_embedded_whisper_pcm_detailed(
                &cfg,
                pcm.clone(),
                Some(hw),
                false,
                true,
                None,
                |_| {},
            )
            .await
            .expect("parakeet biased");
            println!(
                "\n[Parakeet TDT WITH shallow-fusion hotwords]\n  prompt: {hw}\n  ms={:.1}  avg_prob={:?}  min_prob={:?}\n  text: {}",
                biased.inference_ms, biased.avg_token_prob, biased.min_token_prob, biased.text
            );
        }
        perception::parakeet::clear_parakeet_cache();
        return;
    }

    if prompt == Some("--bench") {
        // Slice active 4s speech window (08s..12s) to match typical live streaming pass size.
        let slice_4s = if pcm.len() >= 12 * 16_000 {
            pcm[8 * 16_000..12 * 16_000].to_vec()
        } else {
            pcm.clone()
        };
        println!("\n--- Warm Live-Streaming Benchmark (greedy, beam=1, 4.0s active window) ---");
        for model_id in ["base.en", "small.en-q5_1", "small.en", "large-v3-turbo-q5_0", "large-v3-turbo"] {
            let cfg = SttConfig {
                model: model_id.to_string(),
                final_pass_beam_size: 1,
                language: "en-US".to_string(),
                ..SttConfig::default()
            };
            // Warmup pass (loads model + Metal shaders)
            let _ = transcribe_embedded_whisper_pcm_detailed(
                &cfg,
                slice_4s.clone(),
                None,
                false,
                true,
                None,
                |_| {},
            )
            .await;
            // Measure 3 warm streaming passes
            let mut times = Vec::new();
            let mut last_text = String::new();
            for _ in 0..3 {
                let res = transcribe_embedded_whisper_pcm_detailed(
                    &cfg,
                    slice_4s.clone(),
                    None,
                    false,
                    true,
                    None,
                    |_| {},
                )
                .await
                .expect("bench");
                times.push(res.inference_ms);
                last_text = res.text;
            }
            let avg_ms = times.iter().sum::<f64>() / times.len() as f64;
            println!(
                "  {:22}  avg={:5.0}ms  runs={:?}  text: {}",
                model_id,
                avg_ms,
                times.iter().map(|t| t.round() as u64).collect::<Vec<_>>(),
                last_text
            );
        }
        perception::clear_whisper_cache();
        return;
    }

    let cases: &[(&str, &str, u8, Option<&str>)] = &[
        ("small.en-q5_1 (streaming, greedy, NO prompt)", "small.en-q5_1", 1, None),
        ("large-v3-turbo (final, beam=3, NO prompt)", "large-v3-turbo", 3, None),
    ];

    for &(label, model_id, beam, p) in cases {
        let cfg = SttConfig {
            model: model_id.to_string(),
            final_pass_beam_size: beam,
            language: "en-US".to_string(),
            ..SttConfig::default()
        };
        let res = transcribe_embedded_whisper_pcm_detailed(
            &cfg,
            pcm.clone(),
            p,
            false,
            beam == 1,
            None,
            |_| {},
        )
        .await
        .expect("transcribe");
        println!(
            "\n[{label}]\n  ms={:.0}  avg_prob={:?}  min_prob={:?}\n  text: {}",
            res.inference_ms, res.avg_token_prob, res.min_token_prob, res.text
        );
    }

    if let Some(p) = prompt {
        for &(label, model_id, beam) in &[
            ("small.en-q5_1 (streaming, greedy, WITH prompt)", "small.en-q5_1", 1u8),
            ("large-v3-turbo (final, beam=3, WITH prompt)", "large-v3-turbo", 3u8),
        ] {
            let cfg = SttConfig {
                model: model_id.to_string(),
                final_pass_beam_size: beam,
                language: "en-US".to_string(),
                ..SttConfig::default()
            };
            let res = transcribe_embedded_whisper_pcm_detailed(
                &cfg,
                pcm.clone(),
                Some(p),
                false,
                beam == 1,
                None,
                |_| {},
            )
            .await
            .expect("transcribe");
            println!(
                "\n[{label}]\n  prompt: {p}\n  ms={:.0}  avg_prob={:?}  min_prob={:?}\n  text: {}",
                res.inference_ms, res.avg_token_prob, res.min_token_prob, res.text
            );
        }
    }

    perception::clear_whisper_cache();
}
