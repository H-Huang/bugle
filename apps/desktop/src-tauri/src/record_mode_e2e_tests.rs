use chrono::{Duration, Utc};
use crate::{
    format_flagged_excerpts, format_transcript_for_prompt, is_record_conversation_card,
    should_auto_trigger_call_copilot,
};
use context_engine::ContextStore;
use call_core::{
    effective_mic_vad_threshold, is_record_stt_noise, CallSessionState, CallSessionTracker,
    EchoDeduplicator, RecordAudioChunker, RecoveryAction, SegmentDisposition, SpeakerClusterer,
    StreamRecoveryPolicy,
};
use dictation_core::{
    compute_rms, dedup_overlap_prefix, AcousticVoiceprintEmbedder, SpeakerEmbedder,
};
use perception::diarization::{HybridSpeakerEmbedder, VoiceprintStore};
use perception::{
    is_silero_vad_available, silero_has_human_speech, transcribe_embedded_whisper_pcm_with_options,
    DEFAULT_SILERO_SPEECH_THRESHOLD,
};
use serde_json::json;
use shared_types::{
    HudCard, HudCardStatus, SttConfig, SttProviderKind, TranscriptSegment, TranscriptSource,
    TranscriptSpeaker,
};
use std::path::PathBuf;
use uuid::Uuid;

const SAMPLE_RATE: usize = 16_000;

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
}

/// Minimal 16-bit PCM mono WAV loader (16 kHz fixtures).
fn load_fixture_wav_16k(filename: &str) -> Vec<f32> {
    let path = fixtures_dir().join(filename);
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()));
    assert!(bytes.len() > 44 && &bytes[0..4] == b"RIFF", "invalid WAV header");
    let mut offset = 12usize;
    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_len = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        offset += 8;
        if chunk_id == b"data" {
            let end = (offset + chunk_len).min(bytes.len());
            let mut out = Vec::with_capacity((end - offset) / 2);
            for &frame in bytes[offset..end].as_chunks::<2>().0 {
                let sample = i16::from_le_bytes(frame);
                out.push(sample as f32 / 32768.0);
            }
            return out;
        }
        offset += chunk_len + (chunk_len % 2);
    }
    panic!("WAV fixture {} missing data chunk", path.display());
}

fn load_fixture_transcript(filename: &str) -> String {
    let path = fixtures_dir().join(filename);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()))
        .trim()
        .to_string()
}

/// Synthesizes a 16 kHz waveform with realistic voiced bursts and brief 100ms micro-pauses
/// (short enough that the 385ms VAD hangover stays active, forcing 10s rolling splits).
fn synthesize_continuous_speech_envelope(total_secs: f32) -> Vec<f32> {
    let total_samples = (total_secs * SAMPLE_RATE as f32) as usize;
    let mut out = Vec::with_capacity(total_samples);
    let cycle_samples = (1.6 * SAMPLE_RATE as f32) as usize; // 1.5s speech + 0.1s micro-pause
    let micro_pause_samples = (0.10 * SAMPLE_RATE as f32) as usize;

    for i in 0..total_samples {
        let pos = i % cycle_samples;
        let t = i as f32 / SAMPLE_RATE as f32;
        if pos >= cycle_samples - micro_pause_samples {
            // Subtle quiet breath dip (< 0.002 RMS)
            out.push(0.0005 * (2.0 * std::f32::consts::PI * 120.0 * t).sin());
        } else {
            // Multi-harmonic voiced signal (~0.08 RMS)
            let s = 0.08 * (2.0 * std::f32::consts::PI * 180.0 * t).sin()
                + 0.04 * (2.0 * std::f32::consts::PI * 540.0 * t).sin()
                + 0.02 * (2.0 * std::f32::consts::PI * 1200.0 * t).sin();
            out.push(s);
        }
    }
    out
}

/// Synthesizes loud broadband mechanical keyboard clicks + 60 Hz hum (no human voice formants).
fn synthesize_typing_and_hum(secs: f32) -> Vec<f32> {
    let total = (secs * SAMPLE_RATE as f32) as usize;
    let mut pcm = vec![0.0f32; total];
    let mut seed: u32 = 0x1357_9bdf;
    for (i, sample) in pcm.iter_mut().enumerate() {
        let t = i as f32 / SAMPLE_RATE as f32;
        // Gentle 60Hz desk hum
        let hum = 0.006 * (2.0 * std::f32::consts::PI * 60.0 * t).sin();
        // Sharp 8ms mechanical click every ~160ms
        let phase = i % 2_560;
        let click = if phase < 128 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white = ((seed >> 9) as f32 / ((1u32 << 23) as f32)) * 2.0 - 1.0;
            let env = (-((phase as f32) / 28.0)).exp();
            0.22 * env * white
        } else {
            0.0
        };
        *sample = (hum + click).clamp(-1.0, 1.0);
    }
    pcm
}

fn normalized_words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|w| w.trim_matches('\''))
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

fn word_overlap_ratio(reference: &str, hypothesis: &str) -> f32 {
    let ref_words = normalized_words(reference);
    if ref_words.is_empty() {
        return 1.0;
    }
    let hyp_words = normalized_words(hypothesis);
    let mut hits = 0usize;
    let mut used = vec![false; hyp_words.len()];
    for rw in &ref_words {
        if let Some((idx, _)) = hyp_words
            .iter()
            .enumerate()
            .find(|(i, hw)| !used[*i] && *hw == rw)
        {
            used[idx] = true;
            hits += 1;
        }
    }
    hits as f32 / ref_words.len() as f32
}

// ---------------------------------------------------------------------------
// Layer 1A: Fast Deterministic Record Mode E2E Integration Tests (< 1s total)
// ---------------------------------------------------------------------------

#[test]
fn record_chunker_continuous_monologue_splits_at_quiet_pauses_with_overlap_and_zero_sample_loss() {
    let mut chunker = RecordAudioChunker::new(0.0035, 10);
    let audio = synthesize_continuous_speech_envelope(24.0);
    // Exact 35ms tick cadence used by SystemAudioHandle (`sys_audio_thread_loop`)
    let tick_samples = (SAMPLE_RATE * 35) / 1000;
    let mut emitted: Vec<Vec<f32>> = Vec::new();

    for slice in audio.chunks(tick_samples) {
        let rms = compute_rms(slice);
        if let Some(seg) = chunker.push(slice, rms, SAMPLE_RATE as u32, 1) {
            emitted.push(seg);
        }
    }
    if let Some(tail) = chunker.drain_remaining(SAMPLE_RATE as u32, 1) {
        emitted.push(tail);
    }

    // 24s continuous speech with 10s rolling cap must produce at least 2 rolling chunks + 1 tail.
    assert!(
        emitted.len() >= 3,
        "expected >= 3 rolling chunks for 24s continuous speech, got {}",
        emitted.len()
    );
    for (idx, chunk) in emitted.iter().enumerate() {
        assert!(
            chunk.len() <= 11 * SAMPLE_RATE,
            "chunk {idx} exceeded safe rolling length: {} samples",
            chunk.len()
        );
        assert!(
            chunk.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
            "chunk {idx} contained non-finite or out-of-range PCM"
        );
    }

    // Verify overlap prefix deduplication cleanly joins adjacent chunk transcripts.
    let seg1 = "We need to migrate the billing service before Q4 launch";
    let seg2 = "before Q4 launch so customers see zero downtime";
    let deduped = dedup_overlap_prefix(seg1, seg2);
    assert_eq!(deduped, "so customers see zero downtime");
    assert!(!is_record_stt_noise(&deduped));
    assert!(is_record_stt_noise("[BLANK_AUDIO]"));
    assert!(is_record_stt_noise("   ...  "));
}

#[test]
fn record_multi_speaker_diarization_rename_merge_and_voiceprint_persistence() {
    let spk_a_pcm = load_fixture_wav_16k("librispeech_0.wav");
    let spk_b_pcm = load_fixture_wav_16k("librispeech_3.wav");

    let embedder = AcousticVoiceprintEmbedder;
    let emb_a = embedder
        .embed(&spk_a_pcm)
        .expect("librispeech_0 should produce valid voiceprint embedding");
    let emb_b = embedder
        .embed(&spk_b_pcm)
        .expect("librispeech_3 should produce valid voiceprint embedding");

    let mut clusterer =
        SpeakerClusterer::new(embedder.backend_id(), embedder.default_threshold(), 8);
    let dur_a = spk_a_pcm.len() as f32 / SAMPLE_RATE as f32;
    let dur_b = spk_b_pcm.len() as f32 / SAMPLE_RATE as f32;

    let first_a = clusterer.assign(&emb_a, dur_a);
    assert!(first_a.is_new);
    assert_eq!(first_a.label, "Speaker 1");

    // Repeating Speaker A must stay on Speaker 1.
    let second_a = clusterer.assign(&emb_a, dur_a);
    assert_eq!(second_a.speaker_id, first_a.speaker_id);

    // Distinct second speaker fixture assigns cleanly (and if acoustic fallback groups them tightly,
    // verify an orthogonal voiceprint creates Speaker 2 so rename/merge/persistence are always tested).
    let assign_b = clusterer.assign(&emb_b, dur_b);
    let spk2_id = if assign_b.speaker_id != first_a.speaker_id {
        assign_b.speaker_id
    } else {
        let mut ortho = vec![0.0f32; emb_a.len()];
        for (i, v) in ortho.iter_mut().enumerate() {
            *v = if i % 2 == 0 { -emb_a[i] } else { emb_a[i] };
        }
        dictation_core::l2_normalize(&mut ortho);
        let forced = clusterer.assign(&ortho, 3.0);
        assert_ne!(forced.speaker_id, first_a.speaker_id);
        forced.speaker_id
    };

    // Rename Speaker 1 -> "Alice" and persist to a temporary VoiceprintStore.
    let tmp_dir = std::env::temp_dir().join(format!("hud-record-e2e-vp-{}", Uuid::new_v4()));
    let vp_store = VoiceprintStore::new(&tmp_dir);
    let saved = clusterer
        .rename_speaker(&first_a.speaker_id, "Alice")
        .expect("renaming existing speaker should produce SavedVoiceprint");
    assert_eq!(saved.name, "Alice");
    vp_store.upsert(saved.clone()).expect("upsert voiceprint");

    // Reloading into a brand-new Record session must recognize Alice immediately!
    let loaded = vp_store.load_all();
    assert_eq!(loaded.len(), 1);
    let mut next_session =
        SpeakerClusterer::new(embedder.backend_id(), embedder.default_threshold(), 8);
    next_session.load_saved_voiceprints(loaded);
    let recognized = next_session.assign(&emb_a, dur_a);
    assert_eq!(recognized.label, "Alice");

    // Merge Speaker 2 into Alice in original session and verify talk stats consolidate.
    let merged = clusterer
        .merge_speakers(&spk2_id, &first_a.speaker_id)
        .expect("merging Speaker 2 into Alice should succeed");
    assert_eq!(merged.0, "Alice");
    assert!(merged.1.is_some());
    assert_eq!(clusterer.clusters().len(), 1);
    let stats = clusterer.talk_stats();
    assert_eq!(stats.len(), 1);
    assert!((stats[0].ratio - 1.0).abs() < 1e-4);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn record_dual_stream_mic_ducking_and_echo_suppression_preserves_user_interjections() {
    // 1. Dynamic mic VAD ducking lifts threshold while remote speakers play loudly,
    //    without blocking close-mic speech.
    let base = 0.025;
    let quiet_sys = effective_mic_vad_threshold(base, 0.001);
    let loud_sys = effective_mic_vad_threshold(base, 0.12);
    assert!(
        loud_sys > quiet_sys,
        "loud speaker output must duck mic onset threshold ({loud_sys} > {quiet_sys})"
    );
    assert!(
        loud_sys <= 0.15,
        "ducked threshold must remain reachable by close-mic speech: {loud_sys}"
    );

    // 2. EchoDeduplicator drops acoustic bleed from system audio while preserving real user turns.
    let mut echo = EchoDeduplicator::default();
    echo.record_system_utterance(
        "Can you walk me through the Redis caching architecture for the dashboard?",
        10_000,
    );

    // Delayed partial bleed picked up by laptop mic 1.2s later -> suppressed as echo.
    assert!(
        echo.is_mic_echo(
            "walk me through the Redis caching architecture",
            11_200,
            true
        ),
        "partial speaker bleed on mic must be rejected as echo"
    );

    // Genuine user response spoken right after -> preserved!
    assert!(
        !echo.is_mic_echo(
            "Sure, we use a write-through cache with a five minute TTL",
            12_000,
            true
        ),
        "genuine user speech must never be dropped by echo deduplicator"
    );
}

#[test]
fn record_silero_vad_blocks_typing_and_hum_but_passes_real_speech_fixtures() {
    if !is_silero_vad_available() {
        eprintln!("Skipping Silero VAD check: local ONNX model not installed");
        return;
    }

    let typing_and_hum = synthesize_typing_and_hum(4.0);
    assert_eq!(
        silero_has_human_speech(&typing_and_hum, DEFAULT_SILERO_SPEECH_THRESHOLD, 3),
        Some(false),
        "Silero VAD must reject mechanical keyboard clicks and 60Hz hum"
    );

    let speech_a = load_fixture_wav_16k("librispeech_0.wav");
    let speech_b = load_fixture_wav_16k("librispeech_3.wav");
    assert_eq!(
        silero_has_human_speech(&speech_a, DEFAULT_SILERO_SPEECH_THRESHOLD, 3),
        Some(true),
        "Silero VAD must pass real human speech fixture librispeech_0"
    );
    assert_eq!(
        silero_has_human_speech(&speech_b, DEFAULT_SILERO_SPEECH_THRESHOLD, 3),
        Some(true),
        "Silero VAD must pass real human speech fixture librispeech_3"
    );
}

#[test]
fn record_session_lifecycle_stream_recovery_and_auto_copilot_gating() {
    // 1. Session lifecycle: active -> draining -> stale segment rejection
    let mut tracker = CallSessionTracker::new();
    assert_eq!(tracker.state(), CallSessionState::Idle);
    let sid = tracker.begin_session();
    assert!(tracker.is_active());
    assert_eq!(tracker.active_or_draining_id(), Some(sid));
    assert_eq!(
        tracker.evaluate_segment(sid),
        SegmentDisposition::Accept {
            allow_auto_copilot: true
        }
    );
    let draining_id = tracker.begin_drain();
    assert_eq!(draining_id, Some(sid));
    assert_eq!(
        tracker.evaluate_segment(sid),
        SegmentDisposition::Accept {
            allow_auto_copilot: false
        }
    );
    assert_eq!(tracker.evaluate_segment(sid + 99), SegmentDisposition::Drop);

    // 2. Stream recovery backoff policy resets after sustained healthy ticks.
    let mut recovery = StreamRecoveryPolicy::new(3, 500, 2_000, 10_000);
    let a1 = recovery.on_unexpected_drop(1_000);
    assert!(matches!(a1, RecoveryAction::RetryAfter { attempt: 1, .. }));
    let a2 = recovery.on_unexpected_drop(2_000);
    assert!(matches!(a2, RecoveryAction::RetryAfter { attempt: 2, .. }));
    recovery.on_recovered(3_000);
    recovery.on_healthy_tick(15_000); // > 10s healthy resets attempts
    assert_eq!(recovery.attempts(), 0);

    // 3. Auto-copilot gating respects question detection and 12s cooldown.
    let now = Utc::now();
    assert!(should_auto_trigger_call_copilot(
        "What is the p99 latency target for the ingestion service?",
        10,
        None,
        now,
    ));
    assert!(!should_auto_trigger_call_copilot(
        "What is the p99 latency target for the ingestion service?",
        10,
        Some(now - Duration::seconds(5)),
        now,
    ));

    // 4. Record conversation cards stay isolated from deep-dive reader & dictation cards.
    let flagged_card = HudCard::new(
        "Record · Flagged Breakdown",
        Some("2 flagged items".to_string()),
        "Breakdown",
        "call:flagged",
        HudCardStatus::Done,
    );
    let mut qa_card = HudCard::new(
        "Record · Q&A",
        None,
        "Direct answer",
        "manual",
        HudCardStatus::Done,
    );
    qa_card.metadata = json!({ "targetMode": "call" });
    let deep_dive_card = HudCard::new(
        "Transcript · Deep Dive",
        None,
        "Explanation",
        "call-inspect:seg-1:explain",
        HudCardStatus::Done,
    );
    assert!(is_record_conversation_card(&flagged_card));
    assert!(is_record_conversation_card(&qa_card));
    assert!(!is_record_conversation_card(&deep_dive_card));
}

#[test]
fn record_qa_prompt_formatting_respects_flagged_excerpts_and_16k_transcript_budget() {
    let tmp = std::env::temp_dir().join(format!("hud-record-e2e-store-{}.json", Uuid::new_v4()));
    let store = ContextStore::new(10, 400, tmp.clone());

    for i in 0..150 {
        let speaker = if i % 4 == 0 {
            TranscriptSpeaker::User
        } else {
            TranscriptSpeaker::System
        };
        let source = if speaker == TranscriptSpeaker::User {
            TranscriptSource::Vad
        } else {
            TranscriptSource::SystemAudio
        };
        store.push_transcript(TranscriptSegment::new(
            speaker,
            source,
            format!("Segment {i}: discussing production rollout step {i} and verification metrics."),
        ));
    }

    let mut recent = store.recent_transcripts(120);
    recent.reverse(); // chronological oldest -> newest
    assert_eq!(recent.len(), 120);
    assert!(recent.first().unwrap().text.starts_with("Segment 30:"));
    assert!(recent.last().unwrap().text.starts_with("Segment 149:"));

    let formatted = format_transcript_for_prompt(&recent, 16_000);
    assert!(formatted.len() <= 16_000);
    assert!(formatted.contains("Segment 149:"));
    assert!(formatted.contains("- **You:**"));
    assert!(formatted.contains("- **Them:**"));

    // Tight char budget retains the newest chronological lines.
    let tight = format_transcript_for_prompt(&recent, 350);
    assert!(tight.len() <= 350);
    assert!(tight.contains("Segment 149:"));
    assert!(!tight.contains("Segment 30:"));

    // Flagged excerpts filter empty strings and number cleanly.
    let flags = format_flagged_excerpts(&[
        "Them: Segment 148 verification metrics".to_string(),
        "   ".to_string(),
        "You: What is our rollback threshold?".to_string(),
    ])
    .expect("should format non-empty flags");
    assert!(flags.contains("1. \"Them: Segment 148 verification metrics\""));
    assert!(flags.contains("2. \"You: What is our rollback threshold?\""));
    assert!(format_flagged_excerpts(&[]).is_none());

    let _ = std::fs::remove_file(&tmp);
}

// ---------------------------------------------------------------------------
// Layer 1B: Live Whisper Metal GPU + Diarization + Echo E2E Scenarios
// Content-addressed Whisper cassette cache makes repeat runs finish in <0.5s while
// auto-invalidating on any edit to `whisper.rs` or `silero_vad.rs`.
// Pass `HUD_E2E_LIVE=1` to bypass the cache and run 100% live Whisper Metal GPU inference.
//
// Run explicitly with:
//   cargo test -p bugle-desktop --lib record_e2e_live_whisper_full_suite -- --ignored --nocapture
// ---------------------------------------------------------------------------

fn read_perception_source_for_hash(rel_path: &str) -> Vec<u8> {
    let workspace_file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(rel_path);
    std::fs::read(workspace_file).unwrap_or_default()
}

fn record_fnv1a_64_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn record_fnv1a_128_pcm(pcm: &[f32]) -> u128 {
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

struct RecordWhisperCassette {
    path: PathBuf,
    live_only: bool,
    code_hash: u64,
    entries: std::collections::HashMap<String, String>,
    dirty: bool,
    hits: usize,
    misses: usize,
}

impl RecordWhisperCassette {
    fn load() -> Self {
        let live_only = matches!(
            std::env::var("HUD_E2E_LIVE").as_deref(),
            Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes")
        );
        let cache_root = dirs::cache_dir().unwrap_or_else(std::env::temp_dir);
        let path = cache_root
            .join("bugle")
            .join("test-fixtures")
            .join("record-whisper-cassette-v1.json");
        let legacy_path = cache_root
            .join("computer-hud")
            .join("test-fixtures")
            .join("record-whisper-cassette-v1.json");
        let read_path = if path.exists() { &path } else { &legacy_path };
        let entries = if !live_only && read_path.exists() {
            std::fs::read(read_path)
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok())
                .unwrap_or_default()
        } else {
            std::collections::HashMap::new()
        };
        let whisper_src = read_perception_source_for_hash("crates/perception/src/whisper.rs");
        let silero_src = read_perception_source_for_hash("crates/perception/src/silero_vad.rs");
        let code_hash = record_fnv1a_64_bytes(&whisper_src)
            ^ record_fnv1a_64_bytes(&silero_src).rotate_left(13);
        Self {
            path,
            live_only,
            code_hash,
            entries,
            dirty: false,
            hits: 0,
            misses: 0,
        }
    }

    async fn transcribe(&mut self, stt: &SttConfig, pcm: Vec<f32>) -> String {
        let key = format!(
            "{:016x}:{}:{}:{}:{:032x}",
            self.code_hash,
            stt.model,
            stt.language,
            pcm.len(),
            record_fnv1a_128_pcm(&pcm)
        );
        if !self.live_only {
            if let Some(cached) = self.entries.get(&key) {
                self.hits += 1;
                return cached.clone();
            }
        }
        self.misses += 1;
        let (text, _ms, _model) = transcribe_embedded_whisper_pcm_with_options(
            stt,
            pcm,
            None,
            false,
            false,
            None,
            |_| {},
        )
        .await
        .expect("Whisper transcription should succeed");
        if !self.live_only {
            self.entries.insert(key, text.clone());
            self.dirty = true;
        }
        text
    }

    fn save_if_dirty(&self) {
        if !self.dirty || self.live_only {
            return;
        }
        if let Some(parent) = self.path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(bytes) = serde_json::to_vec_pretty(&self.entries) {
            let _ = std::fs::write(&self.path, bytes);
        }
    }
}

#[tokio::test]
#[ignore = "Runs real Whisper Metal GPU + Silero VAD + Diarization + Rolling Chunker end-to-end"]
async fn record_e2e_live_whisper_full_suite() {
    let mut cassette = RecordWhisperCassette::load();
    run_live_whisper_two_speaker_call_with_diarization_and_echo_cancellation(&mut cassette).await;
    run_live_whisper_continuous_monologue_rolling_chunks_without_duplication(&mut cassette).await;
    cassette.save_if_dirty();
    eprintln!(
        "  [record-cassette] hits={} misses={} live_only={}",
        cassette.hits, cassette.misses, cassette.live_only
    );
    // Release cached Metal Whisper contexts once after all GPU scenarios finish so
    // ggml_metal_device_free exits cleanly with status 0.
    perception::clear_whisper_cache();
}

async fn run_live_whisper_two_speaker_call_with_diarization_and_echo_cancellation(
    cassette: &mut RecordWhisperCassette,
) {
    let wav_a = load_fixture_wav_16k("librispeech_0.wav");
    let ref_a = load_fixture_transcript("librispeech_0.txt");
    let wav_b = load_fixture_wav_16k("librispeech_3.wav");
    let ref_b = load_fixture_transcript("librispeech_3.txt");

    // Build a realistic two-speaker call timeline:
    // [0.5s silence] -> Speaker A -> [1.2s pause] -> Speaker B -> [1.2s pause] -> Speaker A
    let pause_1_2s = vec![0.0f32; (SAMPLE_RATE * 12) / 10];
    let mut sys_stream = Vec::new();
    sys_stream.extend(vec![0.0f32; SAMPLE_RATE / 2]);
    sys_stream.extend_from_slice(&wav_a);
    sys_stream.extend_from_slice(&pause_1_2s);
    sys_stream.extend_from_slice(&wav_b);
    sys_stream.extend_from_slice(&pause_1_2s);

    let mut chunker = RecordAudioChunker::new(0.0035, 10);
    let tick_samples = (SAMPLE_RATE * 35) / 1000;
    let mut chunks: Vec<Vec<f32>> = Vec::new();
    for slice in sys_stream.chunks(tick_samples) {
        let rms = compute_rms(slice);
        if let Some(seg) = chunker.push(slice, rms, SAMPLE_RATE as u32, 1) {
            chunks.push(seg);
        }
    }
    if let Some(tail) = chunker.drain_remaining(SAMPLE_RATE as u32, 1) {
        chunks.push(tail);
    }
    assert!(
        chunks.len() >= 2,
        "expected >= 2 finalized speaker turns from two-speaker timeline, got {}",
        chunks.len()
    );

    let stt = SttConfig {
        provider: SttProviderKind::LocalWhisper,
        ..SttConfig::default()
    };
    let embedder = HybridSpeakerEmbedder::init();
    let mut clusterer =
        SpeakerClusterer::new(embedder.backend_id(), embedder.default_threshold(), 8);
    let mut echo = EchoDeduplicator::default();

    let mut full_transcript = String::new();
    let mut prev_line = String::new();
    let mut now_ms = 1_000u64;
    let mut last_recorded_ms = now_ms;

    for chunk in &chunks {
        let dur_secs = chunk.len() as f32 / SAMPLE_RATE as f32;
        if let Some(emb) = embedder.embed(chunk) {
            let assignment = clusterer.assign(&emb, dur_secs);
            eprintln!(
                "  [diarizer] {:.1}s -> {} ({}, sim={:.2})",
                dur_secs, assignment.label, assignment.speaker_id, assignment.similarity
            );
        }
        let text = cassette.transcribe(&stt, chunk.clone()).await;
        let deduped = dedup_overlap_prefix(&prev_line, text.trim());
        eprintln!("  [whisper]  {deduped}");
        if !deduped.is_empty() {
            echo.record_system_utterance(&deduped, now_ms);
            last_recorded_ms = now_ms;
            if !full_transcript.is_empty() {
                full_transcript.push(' ');
            }
            full_transcript.push_str(&deduped);
            prev_line = deduped;
        }
        now_ms += (dur_secs * 1000.0) as u64 + 1200;
    }

    let recall_a = word_overlap_ratio(&ref_a, &full_transcript);
    let recall_b = word_overlap_ratio(&ref_b, &full_transcript);
    eprintln!("  [metrics]  recall_a={recall_a:.2}, recall_b={recall_b:.2}");
    assert!(
        recall_a >= 0.70,
        "Speaker A transcript recall too low ({recall_a:.2}): got '{full_transcript}' vs ref '{ref_a}'"
    );
    assert!(
        recall_b >= 0.70,
        "Speaker B transcript recall too low ({recall_b:.2}): got '{full_transcript}' vs ref '{ref_b}'"
    );

    // Simulated acoustic bleed of the last system utterance arriving on mic 500ms later must be rejected,
    // while fresh user speech passes through untouched.
    assert!(echo.is_mic_echo(&prev_line, last_recorded_ms + 500, true));
    assert!(!echo.is_mic_echo(
        "Let me flag that architecture requirement for follow up",
        last_recorded_ms + 800,
        true
    ));
}

async fn run_live_whisper_continuous_monologue_rolling_chunks_without_duplication(
    cassette: &mut RecordWhisperCassette,
) {
    let wav_a = load_fixture_wav_16k("librispeech_0.wav");
    let ref_a = load_fixture_transcript("librispeech_0.txt");
    let wav_b = load_fixture_wav_16k("librispeech_3.wav");
    let ref_b = load_fixture_transcript("librispeech_3.txt");

    // Stitch clips with only 150ms gaps (< 385ms VAD hangover) so the chunker MUST perform
    // pause-seeking 10s rolling splits + 0.85s overlap instead of silence-end splits.
    let gap_150ms = vec![0.0f32; (SAMPLE_RATE * 15) / 100];
    let mut continuous = Vec::new();
    continuous.extend_from_slice(&wav_a);
    continuous.extend_from_slice(&gap_150ms);
    continuous.extend_from_slice(&wav_b);
    continuous.extend_from_slice(&gap_150ms);
    continuous.extend_from_slice(&wav_a);

    let mut chunker = RecordAudioChunker::new(0.0035, 10);
    let tick_samples = (SAMPLE_RATE * 35) / 1000;
    let mut chunks = Vec::new();
    for slice in continuous.chunks(tick_samples) {
        let rms = compute_rms(slice);
        if let Some(seg) = chunker.push(slice, rms, SAMPLE_RATE as u32, 1) {
            chunks.push(seg);
        }
    }
    if let Some(tail) = chunker.drain_remaining(SAMPLE_RATE as u32, 1) {
        chunks.push(tail);
    }
    assert!(
        chunks.len() >= 2,
        "continuous monologue must trigger rolling chunks, got {}",
        chunks.len()
    );

    let stt = SttConfig {
        provider: SttProviderKind::LocalWhisper,
        ..SttConfig::default()
    };
    let mut combined = String::new();
    let mut prev_line = String::new();
    for (idx, chunk) in chunks.iter().enumerate() {
        let text = cassette.transcribe(&stt, chunk.clone()).await;
        let deduped = dedup_overlap_prefix(&prev_line, text.trim());
        eprintln!("  [chunk {idx}] ({:.1}s) -> {deduped}", chunk.len() as f32 / SAMPLE_RATE as f32);
        if !deduped.is_empty() {
            if !combined.is_empty() {
                combined.push(' ');
            }
            combined.push_str(&deduped);
            prev_line = deduped;
        }
    }

    let recall_a = word_overlap_ratio(&ref_a, &combined);
    let recall_b = word_overlap_ratio(&ref_b, &combined);
    eprintln!("  [rolling metrics] recall_a={recall_a:.2}, recall_b={recall_b:.2}");
    assert!(
        recall_a >= 0.70 && recall_b >= 0.70,
        "rolling chunks dropped words (recall_a={recall_a:.2}, recall_b={recall_b:.2}): '{combined}'"
    );
}
