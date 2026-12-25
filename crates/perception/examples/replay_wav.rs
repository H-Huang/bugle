use std::env;

use perception::{
    analyze_silero_vad_speech, ensure_silero_vad_model, transcribe_embedded_whisper_pcm_detailed,
    DEFAULT_SILERO_SPEECH_THRESHOLD,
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

#[tokio::main]
async fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: cargo run --release -p perception --example replay_wav -- <wav_path> [prompt]");
        std::process::exit(1);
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
