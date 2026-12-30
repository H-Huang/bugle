//! Deterministic end-to-end speaker diarization suite exercising the exact Record Mode pipeline:
//! `RecordAudioChunker` -> `transcribe_embedded_whisper_pcm_detailed` (with content-addressed
//! cassette cache, bypassable via `HUD_E2E_LIVE=1`) -> `diarize_timed_turns`
//! -> `HybridSpeakerEmbedder` (`CamPlusPlus.mlmodelc` CoreML, ALWAYS live) -> `SpeakerClusterer`.
//!
//! Fast cached-Whisper + 100% live CoreML CAM++ run (~1.5s):
//! `cargo test -p perception --features e2e-diarization --test speaker_diarization_e2e -- --ignored --nocapture`
//!
//! Full live Whisper GPU + live CoreML CAM++ run (~5-6s):
//! `HUD_E2E_LIVE=1 cargo test -p perception --features e2e-diarization --test speaker_diarization_e2e -- --ignored --nocapture`

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
#[cfg(target_os = "macos")]
use std::process::Command;

use call_core::{
    cosine_similarity, diarize_timed_turns, DiarizedTurn, SpeakerClusterer, SpeakerEmbedder,
};
#[cfg(target_os = "macos")]
use perception::ensure_coreml_speaker_model;
use perception::{
    clear_whisper_cache, compute_rms, transcribe_embedded_whisper_pcm_detailed,
    HybridSpeakerEmbedder, RecordAudioChunker, WhisperTimedSegment,
};
use serde::{Deserialize, Serialize};
use shared_types::{SttConfig, SttProviderKind};

const SAMPLE_RATE: usize = 16_000;

fn fixtures_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("apps")
        .join("desktop")
        .join("src-tauri")
        .join("tests")
        .join("fixtures")];
    if let Some(cache) = dirs::cache_dir() {
        dirs.push(cache.join("bugle").join("test-fixtures"));
        dirs.push(cache.join("computer-hud").join("test-fixtures"));
    }
    dirs
}

fn cache_fixtures_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("bugle")
        .join("test-fixtures")
}

fn find_fixture(filename: &str) -> Option<PathBuf> {
    for dir in fixtures_dirs() {
        let p = dir.join(filename);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn load_wav_16k(path: &Path) -> Vec<f32> {
    let bytes =
        std::fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert!(
        bytes.len() > 44 && &bytes[0..4] == b"RIFF",
        "invalid WAV header in {}",
        path.display()
    );
    let mut offset = 12usize;
    let mut channels = 1usize;
    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_len = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        offset += 8;
        if chunk_id == b"fmt " && offset + 4 <= bytes.len() {
            channels = u16::from_le_bytes([bytes[offset + 2], bytes[offset + 3]]).max(1) as usize;
        } else if chunk_id == b"data" {
            let end = (offset + chunk_len).min(bytes.len());
            let mut raw = Vec::with_capacity((end - offset) / 2);
            for &frame in bytes[offset..end].as_chunks::<2>().0 {
                raw.push(i16::from_le_bytes(frame) as f32 / 32768.0);
            }
            if channels == 1 {
                return raw;
            }
            return raw
                .chunks(channels)
                .map(|c| c.iter().sum::<f32>() / c.len() as f32)
                .collect();
        }
        offset += chunk_len + (chunk_len % 2);
    }
    panic!("WAV {} missing data chunk", path.display());
}

/// Synthesizes a 16 kHz mono WAV via macOS `say` and caches it on disk by content hash so repeat
/// runs skip subprocess spawning (~1.5s saved).
#[cfg(target_os = "macos")]
fn synth_macos_voice_16k_cached(voice: &str, text: &str) -> Vec<f32> {
    let synth_dir = cache_fixtures_dir().join("synth");
    let _ = std::fs::create_dir_all(&synth_dir);
    let key = format!("{voice}|{text}");
    let wav_path = synth_dir.join(format!("diar-e2e-{:016x}.wav", fnv1a_64(key.as_bytes())));
    if !wav_path.exists() {
        let tmp_wav = synth_dir.join(format!(
            "diar-e2e-{:016x}.{}.tmp.wav",
            fnv1a_64(key.as_bytes()),
            uuid::Uuid::new_v4()
        ));
        let status = Command::new("say")
            .args([
                "-v",
                voice,
                "-o",
                tmp_wav.to_str().unwrap(),
                "--data-format=LEI16@16000",
                text,
            ])
            .status()
            .expect("failed to execute macOS say");
        assert!(status.success(), "macOS say failed for voice {voice}");
        let _ = std::fs::rename(&tmp_wav, &wav_path);
    }
    load_wav_16k(&wav_path)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedWhisperEntry {
    text: String,
    segments: Vec<(u32, u32, String)>,
}

/// Content-addressed real-Whisper replay cache (identical pattern to `live_dictation_e2e.rs`).
/// Speaker embeddings ALWAYS run live on CoreML CAM++; Whisper results can be replayed from
/// disk unless `HUD_E2E_LIVE=1` is set.
struct WhisperCassette {
    path: PathBuf,
    live_only: bool,
    dirty: bool,
    entries: BTreeMap<String, CachedWhisperEntry>,
}

impl WhisperCassette {
    fn load() -> Self {
        let live_only = std::env::var("HUD_E2E_LIVE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let dir = cache_fixtures_dir();
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("whisper-diarization-cassette-v1.json");
        let entries = if !live_only {
            std::fs::read_to_string(&path)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default()
        } else {
            BTreeMap::new()
        };
        Self {
            path,
            live_only,
            dirty: false,
            entries,
        }
    }

    fn key(model: &str, prompt: Option<&str>, pcm: &[f32]) -> String {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let feed = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        feed(&mut h, model.as_bytes());
        feed(&mut h, b"|");
        feed(&mut h, prompt.unwrap_or("").as_bytes());
        feed(&mut h, b"|");
        feed(&mut h, &(pcm.len() as u64).to_le_bytes());
        // Quantize f32 PCM to i16 for stable content addressing across runs.
        for &s in pcm {
            let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            feed(&mut h, &q.to_le_bytes());
        }
        format!("{h:016x}")
    }

    async fn transcribe(
        &mut self,
        stt: &SttConfig,
        chunk: &[f32],
        prompt: Option<&str>,
    ) -> (String, Vec<WhisperTimedSegment>) {
        let k = Self::key(&stt.model, prompt, chunk);
        if !self.live_only {
            if let Some(hit) = self.entries.get(&k) {
                let segs = hit
                    .segments
                    .iter()
                    .map(|(s, e, t)| WhisperTimedSegment {
                        start_ms: *s,
                        end_ms: *e,
                        text: t.clone(),
                    })
                    .collect();
                return (hit.text.clone(), segs);
            }
        }
        let res = transcribe_embedded_whisper_pcm_detailed(
            stt,
            chunk.to_vec(),
            prompt,
            false,
            false,
            None,
            |_| {},
        )
        .await
        .expect("Whisper transcription failed");
        let cached = CachedWhisperEntry {
            text: res.text.clone(),
            segments: res
                .segments
                .iter()
                .map(|s| (s.start_ms, s.end_ms, s.text.clone()))
                .collect(),
        };
        if !self.live_only {
            self.entries.insert(k, cached);
            self.dirty = true;
        }
        (res.text, res.segments)
    }

    fn save_if_dirty(&mut self) {
        if !self.dirty || self.live_only {
            return;
        }
        if let Ok(json) = serde_json::to_string_pretty(&self.entries) {
            let tmp = self.path.with_extension("json.tmp");
            if std::fs::write(&tmp, json).is_ok() {
                let _ = std::fs::rename(&tmp, &self.path);
                self.dirty = false;
            }
        }
    }
}

/// Runs a 16 kHz mono audio stream through the EXACT Record Mode production pipeline:
/// `RecordAudioChunker` (35 ms ticks) -> Whisper (cached or live) ->
/// `diarize_timed_turns` -> live CoreML CAM++ -> `SpeakerClusterer`.
async fn run_record_diarization_pipeline(
    stream: &[f32],
    stt: &SttConfig,
    embedder: &HybridSpeakerEmbedder,
    cassette: &mut WhisperCassette,
) -> (SpeakerClusterer, Vec<DiarizedTurn>) {
    let mut chunker = RecordAudioChunker::new(0.0035, 10);
    let tick_samples = (SAMPLE_RATE * 35) / 1000;
    let mut chunks: Vec<Vec<f32>> = Vec::new();
    for slice in stream.chunks(tick_samples) {
        let rms = compute_rms(slice);
        if let Some(seg) = chunker.push(slice, rms, SAMPLE_RATE as u32, 1) {
            chunks.push(seg);
        }
    }
    if let Some(tail) = chunker.drain_remaining(SAMPLE_RATE as u32, 1) {
        chunks.push(tail);
    }

    let mut diarizer =
        SpeakerClusterer::new(embedder.backend_id(), embedder.default_threshold(), 8);
    let mut all_turns: Vec<DiarizedTurn> = Vec::new();
    let mut prev_line = String::new();
    let mut last_speaker: Option<(String, String, Option<u8>)> = None;

    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        let full_emb = embedder.embed(chunk);
        let (text, segments) = cassette
            .transcribe(
                stt,
                chunk,
                if prev_line.is_empty() {
                    None
                } else {
                    Some(prev_line.as_str())
                },
            )
            .await;

        eprintln!(
            "  [chunk {chunk_idx}] {:.2}s, {} whisper segs",
            chunk.len() as f32 / SAMPLE_RATE as f32,
            segments.len(),
        );

        let turns = diarize_timed_turns(
            embedder,
            &mut diarizer,
            chunk,
            &segments,
            &text,
            &prev_line,
            full_emb.as_deref(),
            last_speaker.clone(),
        );
        for turn in turns {
            eprintln!(
                "    -> {} ({:?}, sim={:.3}, new={}, dur={:.2}s): \"{}\"",
                turn.speaker_label.as_deref().unwrap_or("None"),
                turn.speaker_id.as_deref().unwrap_or("none"),
                turn.similarity,
                turn.is_new,
                turn.dur_secs,
                turn.text
            );
            if let (Some(id), Some(label)) = (turn.speaker_id.clone(), turn.speaker_label.clone()) {
                last_speaker = Some((id, label, turn.speaker_color));
            }
            prev_line = turn.text.clone();
            all_turns.push(turn);
        }
    }

    (diarizer, all_turns)
}

#[tokio::test]
#[ignore = "Runs real CoreML CAM++ + Whisper (cassette-cached unless HUD_E2E_LIVE=1) end-to-end"]
async fn deterministic_multi_speaker_and_single_speaker_youtube_suite() {
    struct WhisperCleanupGuard;
    impl Drop for WhisperCleanupGuard {
        fn drop(&mut self) {
            clear_whisper_cache();
        }
    }
    let _cleanup = WhisperCleanupGuard;

    #[cfg(target_os = "macos")]
    {
        ensure_coreml_speaker_model()
            .await
            .expect("ensure_coreml_speaker_model should download/locate CamPlusPlus.mlmodelc");
    }
    let embedder = HybridSpeakerEmbedder::init();
    embedder.warmup();
    let mut cassette = WhisperCassette::load();
    eprintln!(
        "\n=== Speaker Diarization E2E Suite | backend={} threshold={:.2} dim={} whisper={} ===",
        embedder.backend_id(),
        embedder.default_threshold(),
        embedder.dimension(),
        if cassette.live_only { "LIVE" } else { "cassette" }
    );
    #[cfg(target_os = "macos")]
    assert!(
        embedder.is_neural_active(),
        "CoreML CAM++ model must be active on macOS"
    );

    let stt = SttConfig {
        provider: SttProviderKind::LocalWhisper,
        model: "base.en".to_string(),
        ..SttConfig::default()
    };

    let ls0 = load_wav_16k(&find_fixture("librispeech_0.wav").expect("librispeech_0.wav missing"));
    let ls3 = load_wav_16k(&find_fixture("librispeech_3.wav").expect("librispeech_3.wav missing"));
    let yt_opt = find_fixture("youtube_clip.wav").map(|p| load_wav_16k(&p));

    let e_ls0 = embedder.embed(&ls0).expect("embed ls0");
    let e_ls3 = embedder.embed(&ls3).expect("embed ls3");
    eprintln!(
        "  [pairwise] same LibriSpeech(0 vs 3) = {:.3}",
        cosine_similarity(&e_ls0, &e_ls3)
    );
    if let Some(ref yt) = yt_opt {
        let e_yt = embedder.embed(yt).expect("embed yt");
        eprintln!(
            "  [pairwise] diff LibriSpeech0 vs YouTube = {:.3} | LibriSpeech3 vs YouTube = {:.3}",
            cosine_similarity(&e_ls0, &e_yt),
            cosine_similarity(&e_ls3, &e_yt)
        );
    }

    // Scenario 1: Single-Speaker LibriSpeech (2 sentences, 1 speaker)
    eprintln!("\n--- Scenario 1: Single-Speaker LibriSpeech ---");
    let mut single_ls = Vec::new();
    single_ls.extend_from_slice(&ls0);
    single_ls.extend(vec![0.0f32; SAMPLE_RATE]);
    single_ls.extend_from_slice(&ls3);
    single_ls.extend(vec![0.0f32; SAMPLE_RATE]);
    let (d1, t1) = run_record_diarization_pipeline(&single_ls, &stt, &embedder, &mut cassette).await;
    assert!(!t1.is_empty(), "Scenario 1 must emit transcript turns");
    assert_eq!(d1.clusters().len(), 1, "Single-speaker LibriSpeech must stay 1 speaker");

    if let Some(ref yt) = yt_opt {
        // Scenario 2: Single-Speaker Real YouTube Monologue (24s Colbert)
        eprintln!("\n--- Scenario 2: Single-Speaker Real YouTube (24s) ---");
        let mut yt_stream = yt.clone();
        yt_stream.extend(vec![0.0f32; SAMPLE_RATE]);
        let (d2, t2) =
            run_record_diarization_pipeline(&yt_stream, &stt, &embedder, &mut cassette).await;
        assert!(!t2.is_empty(), "Scenario 2 must emit transcript turns");
        assert_eq!(d2.clusters().len(), 1, "Single-speaker YouTube must stay 1 speaker");

        // Scenario 3: 2-Speaker Real Human Dialogue with 150ms Jump-Cuts
        eprintln!("\n--- Scenario 3: 2-Speaker Real Human Dialogue (150ms jump cuts) ---");
        let yt_part1 = &yt[..yt.len().min(SAMPLE_RATE * 5)];
        let yt_part2_start = (SAMPLE_RATE * 10).min(yt.len());
        let yt_part2_end = (SAMPLE_RATE * 16).min(yt.len());
        let yt_part2 = &yt[yt_part2_start..yt_part2_end];
        let jump_cut = vec![0.0f32; (SAMPLE_RATE * 15) / 100];
        let mut two_spk = Vec::new();
        two_spk.extend_from_slice(&ls0);
        two_spk.extend_from_slice(&jump_cut);
        two_spk.extend_from_slice(yt_part1);
        two_spk.extend(vec![0.0f32; SAMPLE_RATE]);
        two_spk.extend_from_slice(&ls3[..ls3.len().min(SAMPLE_RATE * 5)]);
        two_spk.extend_from_slice(&jump_cut);
        two_spk.extend_from_slice(yt_part2);
        two_spk.extend(vec![0.0f32; SAMPLE_RATE]);

        let (d3, t3) =
            run_record_diarization_pipeline(&two_spk, &stt, &embedder, &mut cassette).await;
        let unique_ids_3: HashSet<_> = t3.iter().filter_map(|t| t.speaker_id.as_deref()).collect();
        assert_eq!(d3.clusters().len(), 2, "2-speaker dialogue must detect exact 2 speakers");
        assert_eq!(unique_ids_3.len(), 2);

        let spk_a_ids: HashSet<_> = t3
            .iter()
            .filter(|t| {
                let l = t.text.to_ascii_lowercase();
                l.contains("quilter")
                    || l.contains("gospel")
                    || l.contains("leighton")
                    || l.contains("doubts")
            })
            .filter_map(|t| t.speaker_id.as_deref())
            .collect();
        let spk_b_ids: HashSet<_> = t3
            .iter()
            .filter(|t| {
                let l = t.text.to_ascii_lowercase();
                l.contains("folks")
                    || l.contains("monologue")
                    || l.contains("commercial")
                    || l.contains("segment")
            })
            .filter_map(|t| t.speaker_id.as_deref())
            .collect();
        assert_eq!(spk_a_ids.len(), 1, "Speaker A turns must share one id: {spk_a_ids:?}");
        assert_eq!(spk_b_ids.len(), 1, "Speaker B turns must share one id: {spk_b_ids:?}");
        assert_ne!(spk_a_ids, spk_b_ids);

        // Scenario 4: 3-Speaker Call (LibriSpeech A + YouTube B + Samantha C)
        #[cfg(target_os = "macos")]
        {
            eprintln!("\n--- Scenario 4: 3-Speaker Call (A -> B -> C -> A -> C -> B) ---");
            let sam_1 = synth_macos_voice_16k_cached(
                "Samantha",
                "Wait a second, I think we should benchmark latency across all three participants right now.",
            );
            let sam_2 = synth_macos_voice_16k_cached(
                "Samantha",
                "Absolutely, keeping every speaker accurately labeled makes the summary way more useful.",
            );
            let pause_1s = vec![0.0f32; SAMPLE_RATE];
            let mut three_spk = Vec::new();
            three_spk.extend_from_slice(&ls0);
            three_spk.extend_from_slice(&pause_1s);
            three_spk.extend_from_slice(yt_part1);
            three_spk.extend_from_slice(&pause_1s);
            three_spk.extend_from_slice(&sam_1);
            three_spk.extend_from_slice(&pause_1s);
            three_spk.extend_from_slice(&ls3[..ls3.len().min(SAMPLE_RATE * 5)]);
            three_spk.extend_from_slice(&pause_1s);
            three_spk.extend_from_slice(&sam_2);
            three_spk.extend_from_slice(&pause_1s);
            three_spk.extend_from_slice(yt_part2);
            three_spk.extend_from_slice(&pause_1s);

            let (d4, t4) =
                run_record_diarization_pipeline(&three_spk, &stt, &embedder, &mut cassette).await;
            assert_eq!(d4.clusters().len(), 3, "3-speaker call must detect exact 3 speakers");

            let id_for = |keywords: &[&str]| -> HashSet<&str> {
                t4.iter()
                    .filter(|t| {
                        let l = t.text.to_ascii_lowercase();
                        keywords.iter().any(|k| l.contains(k))
                    })
                    .filter_map(|t| t.speaker_id.as_deref())
                    .collect()
            };
            let ids_a = id_for(&["quilter", "gospel", "leighton", "doubts"]);
            let ids_b = id_for(&["folks", "monologue", "commercial", "segment"]);
            let ids_c = id_for(&["benchmark", "participants", "labeled", "summary"]);
            assert_eq!(ids_a.len(), 1);
            assert_eq!(ids_b.len(), 1);
            assert_eq!(ids_c.len(), 1);
            let combined: HashSet<_> = ids_a.union(&ids_b).copied().chain(ids_c.iter().copied()).collect();
            assert_eq!(combined.len(), 3);
        }
    }

    cassette.save_if_dirty();
}
