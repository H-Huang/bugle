//! Multi-Voice Real-Audio End-to-End Voice-to-Submission Test Suite.
//!
//! Runs 10 strictly open-source-licensed voices across diverse accents, genders, pitches,
//! speaking rates, and simulated room acoustics through the full production voice-to-submission
//! pipeline:
//!
//!   Real 16 kHz WAV (8 Kokoro-82M Apache-2.0 voices + 2 LibriSpeech CC BY 4.0 human speakers)
//!     -> Acoustic perturbation (clean, quiet USB mic, noisy 60 Hz room, keyboard click + breath)
//!     -> `process_mic_pcm_with_tracker` (real HPF + soft noise gate + speech-only AGC)
//!     -> Whisper transcription (live `transcribe_embedded_whisper_pcm_with_options` or recorded cassette)
//!     -> `LiveDictationEngine` (streaming passes, tail-diff typing into simulated OS app)
//!     -> `extract_smart_turn_mel_features` + Smart Turn ONNX (`predict_smart_turn_eou` or cassette)
//!     -> `resolve_dictation_submit_policy_with_adapter` + `compute_adaptive_turn_score`
//!     -> `plan_external_keyword_strip` / `detect_voice_flag_phrase` / `plan_switch_submit_dispatch`
//!     -> Verified final submitted text & OS submit keystroke (or verified hold / erasure)
//!
//! Three execution modes:
//! 1. **Fast deterministic CI mode (default, runs in `cargo t` in <0.5s across macOS/Linux/Windows):**
//!    `cargo test -p hud-devtools --test voice_submit_real_audio_e2e`
//!    Replays checked-in real-Whisper + real-Smart-Turn ONNX cassette entries recorded from the
//!    actual local models while running real WAV decode, real DSP, real mel extraction, and the
//!    entire dictation + submission state machine.
//! 2. **Live real-model GPU/ONNX mode (`#[ignore]`, runs live Whisper + live Smart Turn ONNX):**
//!    `cargo test -p hud-devtools --test voice_submit_real_audio_e2e multi_voice_real_audio_submit_live_models -- --ignored --nocapture`
//!    Set `HUD_E2E_UPDATE_CASSETTE=1` to refresh `fixtures/voices/cassette-v1.json`.
//! 3. **Optional local-only macOS extended accent sweep (`#[ignore]`, `#[cfg(target_os = "macos")]`):**
//!    `cargo test -p hud-devtools --test voice_submit_real_audio_e2e macos_local_extended_accent_sweep_live -- --ignored --nocapture`
//!    Synthesizes Indian (`Rishi`), Australian (`Karen`), Irish (`Moira`), South African (`Tessa`),
//!    British (`Daniel`), and US (`Samantha`) voices strictly into the gitignored local cache (`~/Library/Caches/.../synth/`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use adapters::init_adapter_registry;
use dictation_core::{
    apply_tail_edit, compute_adaptive_turn_score, compute_rms, default_auto_submit_apps,
    detect_voice_flag_phrase, external_dictation_countdown_ms, extract_smart_turn_mel_features,
    plan_external_keyword_strip, plan_switch_submit_dispatch, process_mic_pcm_with_tracker,
    resolve_dictation_submit_policy_with_adapter, slice_smart_turn_audio_window,
    syntactic_closure_score, transcript_with_streaming_terminal_punct, AdapterSubmitHint,
    AutoSubmitStateMachine, DictationSubmitPolicy, DictationSubmitResolution,
    ExternalAutoSubmitCountdown, LiveDictationEngine, MicLevelTracker,
    PendingExternalKeywordConfirm, SubmitKeyKind, SwitchSubmitDispatch, TurnContextSignals,
    TurnDecision, KEYWORD_QUIET_TAIL_SAMPLES, SMART_TURN_N_FRAMES, SMART_TURN_N_MELS,
};
use hud_sdk::{AdapterRegistry, AdapterSubmitKey, AdapterSubmitMode, ResolvedAdapter};
use perception::{
    clear_smart_turn_cache, clear_whisper_cache, find_cached_smart_turn_model,
    predict_smart_turn_eou, transcribe_embedded_whisper_pcm_with_options,
};
use serde::{Deserialize, Serialize};
use shared_types::{ActiveWindowInfo, DictationAutoSubmitMode, SttConfig, SttProviderKind};

const SR: usize = 16_000;
const TICK_SAMPLES: usize = 640; // 40ms poll tick
const DEFAULT_VAD_THRESHOLD: f32 = 0.015;
const DEFAULT_SEND_KEYWORDS: &str = "send, submit";
const DEFAULT_VOICE_FLAG_PHRASES: &str = "flag bug, flag issue, flag this issue";

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../apps/desktop/src-tauri/tests/fixtures")
}

fn voices_dir() -> PathBuf {
    fixtures_dir().join("voices")
}

fn cassette_path() -> PathBuf {
    voices_dir().join("cassette-v1.json")
}

fn decode_wav_i16_mono(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path)
        .unwrap_or_else(|e| panic!("failed to read WAV fixture {}: {e}", path.display()));
    assert!(
        bytes.len() > 44 && &bytes[0..4] == b"RIFF",
        "invalid WAV header in {}",
        path.display()
    );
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
            let mut out = Vec::with_capacity((end - offset) / 2);
            for &frame in bytes[offset..end].as_chunks::<2>().0 {
                let s = i16::from_le_bytes(frame);
                out.push(f32::from(s) / 32768.0);
            }
            return out;
        }
        offset = offset.saturating_add(chunk_size + (chunk_size % 2));
    }
    panic!("WAV fixture missing data chunk: {}", path.display());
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
            let cost = usize::from(r[i - 1] != h[j - 1]);
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
        }
    }
    dp[r.len()][h.len()] as f64 / r.len() as f64
}

// ============================================================================
// Deterministic Acoustic Perturbations (0 bytes in git)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AcousticVariant {
    Clean,
    QuietUsbMic,
    NoisyRoomHum,
    KeyboardClickAndBreathTail,
}

impl AcousticVariant {
    fn id(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::QuietUsbMic => "quiet_usb_mic",
            Self::NoisyRoomHum => "noisy_60hz_room",
            Self::KeyboardClickAndBreathTail => "click_and_breath_tail",
        }
    }

    fn apply(self, raw: &[f32]) -> Vec<f32> {
        match self {
            Self::Clean => raw.to_vec(),
            Self::QuietUsbMic => raw.iter().map(|&s| s * 0.14).collect(),
            Self::NoisyRoomHum => {
                let mut state: u64 = 0x517c_c1b7_2722_0a95;
                let mut out = Vec::with_capacity(raw.len());
                for (i, &s) in raw.iter().enumerate() {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((state >> 33) as f32 / (u32::MAX as f32 / 2.0)) - 1.0;
                    let t = i as f32 / SR as f32;
                    let hum = 0.018 * (2.0 * std::f32::consts::PI * 60.0 * t).sin();
                    out.push((s * 0.85 + hum + 0.004 * u).clamp(-1.0, 1.0));
                }
                out
            }
            Self::KeyboardClickAndBreathTail => {
                // Append 350ms quiet tail + a 12ms sharp mechanical click + 100ms silence + 40ms breath puff
                let mut out = raw.to_vec();
                out.extend(std::iter::repeat_n(0.0f32, SR * 350 / 1000));
                let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
                for i in 0..192usize {
                    state = state.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
                    let u = ((state >> 33) as f32 / (u32::MAX as f32 / 2.0)) - 1.0;
                    let decay = (-(i as f32) / 36.0).exp();
                    out.push((u * 0.10 * decay).clamp(-1.0, 1.0));
                }
                out.extend(std::iter::repeat_n(0.0f32, SR * 100 / 1000));
                for i in 0..TICK_SAMPLES {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let u = ((state >> 33) as f32 / (u32::MAX as f32 / 2.0)) - 1.0;
                    let env = (std::f32::consts::PI * i as f32 / TICK_SAMPLES as f32).sin();
                    out.push((u * 0.035 * env).clamp(-1.0, 1.0));
                }
                out
            }
        }
    }
}

// ============================================================================
// Recorded Real-Model Cassette (Whisper + Smart Turn ONNX)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RecordedModelPass {
    whisper_model: String,
    transcript: String,
    smart_turn_eou: Option<f32>,
    infer_ms: f64,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct VoiceSubmitCassette {
    entries: BTreeMap<String, RecordedModelPass>,
}

enum ModelBackend {
    Cassette(VoiceSubmitCassette),
    Live {
        stt_cfg: Box<SttConfig>,
        recorded: Option<VoiceSubmitCassette>,
    },
}

fn live_stt_config() -> SttConfig {
    let model = std::env::var("HUD_E2E_MODEL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "small.en-q5_1".to_string());
    SttConfig {
        provider: SttProviderKind::LocalWhisper,
        model,
        language: "en".to_string(),
        ..SttConfig::default()
    }
}

impl ModelBackend {
    fn from_cassette() -> Self {
        let path = cassette_path();
        let bytes = std::fs::read(&path).unwrap_or_else(|e| {
            panic!(
                "missing checked-in cassette {} ({e}). Generate it with:\n  HUD_E2E_UPDATE_CASSETTE=1 cargo test -p hud-devtools --test voice_submit_real_audio_e2e multi_voice_real_audio_submit_live_models -- --ignored --nocapture",
                path.display()
            )
        });
        let cassette: VoiceSubmitCassette =
            serde_json::from_slice(&bytes).expect("parse voice-submit cassette JSON");
        Self::Cassette(cassette)
    }

    fn live(update_cassette: bool) -> Self {
        assert!(
            find_cached_smart_turn_model().is_some(),
            "Smart Turn ONNX model not found in local cache — run app or download smart-turn-v3.2-cpu.onnx first"
        );
        Self::Live {
            stt_cfg: Box::new(live_stt_config()),
            recorded: update_cassette.then(VoiceSubmitCassette::default),
        }
    }

    async fn infer(
        &mut self,
        key: &str,
        processed_pcm: &[f32],
        smart_turn_window: &[f32],
    ) -> RecordedModelPass {
        // Always execute real 80-mel Smart Turn feature extraction in BOTH CI and live modes.
        let mel = extract_smart_turn_mel_features(smart_turn_window);
        assert_eq!(
            mel.len(),
            SMART_TURN_N_MELS * SMART_TURN_N_FRAMES,
            "Smart Turn mel feature shape mismatch for {key}"
        );
        assert!(
            mel.iter().all(|v| v.is_finite()),
            "Smart Turn mel features contained NaN/Inf for {key}"
        );

        match self {
            Self::Cassette(cassette) => cassette.entries.get(key).cloned().unwrap_or_else(|| {
                panic!(
                    "cassette {} missing key `{key}` — refresh with HUD_E2E_UPDATE_CASSETTE=1",
                    cassette_path().display()
                )
            }),
            Self::Live { stt_cfg, recorded } => {
                let (transcript, infer_ms, model_used) =
                    transcribe_embedded_whisper_pcm_with_options(
                        stt_cfg,
                        processed_pcm.to_vec(),
                        None,
                        false,
                        false,
                        None,
                        |_| {},
                    )
                    .await
                    .unwrap_or_else(|e| panic!("live Whisper failed for {key}: {e}"));

                let smart_turn_eou = predict_smart_turn_eou(smart_turn_window);
                let pass = RecordedModelPass {
                    whisper_model: model_used,
                    transcript: transcript.trim().to_string(),
                    smart_turn_eou,
                    infer_ms: (infer_ms * 10.0).round() / 10.0,
                };
                if let Some(rec) = recorded.as_mut() {
                    rec.entries.insert(key.to_string(), pass.clone());
                }
                pass
            }
        }
    }

    fn flush_cassette_if_recording(&self) {
        if let Self::Live {
            recorded: Some(rec),
            ..
        } = self
        {
            let path = cassette_path();
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).expect("create cassette dir");
            }
            let json = serde_json::to_string_pretty(rec).expect("serialize cassette");
            std::fs::write(&path, format!("{json}\n")).expect("write cassette-v1.json");
            eprintln!(
                "Updated checked-in cassette {} with {} real-model entries",
                path.display(),
                rec.entries.len()
            );
        }
    }
}

// ============================================================================
// Production Pipeline Helpers
// ============================================================================

#[derive(Debug, Clone)]
struct TargetSurface {
    window: ActiveWindowInfo,
    pid: Option<u32>,
}

fn target_surface(app_name: &str, bundle_id: &str, title: &str, url: Option<&str>, pid: u32) -> TargetSurface {
    TargetSurface {
        window: ActiveWindowInfo {
            app_name: app_name.to_string(),
            bundle_id: Some(bundle_id.to_string()),
            window_title: title.to_string(),
            url: url.map(str::to_string),
            pid: Some(pid),
            focused_element_role: Some("AXTextArea".to_string()),
            focused_element_editable: Some(true),
            ..ActiveWindowInfo::default()
        },
        pid: Some(pid),
    }
}

fn build_builtin_registry() -> Arc<AdapterRegistry> {
    let tmp = std::env::temp_dir().join(format!(
        "hud-voice-real-audio-reg-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let reg = init_adapter_registry(tmp.clone(), &[], &[]);
    let _ = std::fs::remove_dir_all(&tmp);
    reg
}

/// Exact production mapping mirrored from `apps/desktop/src-tauri/src/adapters_ext.rs::adapter_submit_hint`.
fn adapter_submit_hint(resolved: &ResolvedAdapter) -> Option<AdapterSubmitHint> {
    if resolved.adapter_id == "generic" {
        return None;
    }
    let policy = match resolved.submit.effective_submit_mode() {
        AdapterSubmitMode::AutoSubmit => DictationSubmitPolicy::AutoSubmit,
        AdapterSubmitMode::KeywordOnly => DictationSubmitPolicy::KeywordOnly,
        AdapterSubmitMode::Disabled => DictationSubmitPolicy::Disabled,
    };
    let submit_key = match resolved.submit.submit_key {
        AdapterSubmitKey::CmdEnter => SubmitKeyKind::CmdReturn,
        AdapterSubmitKey::Enter | AdapterSubmitKey::AdapterCustom => SubmitKeyKind::Return,
    };
    Some(AdapterSubmitHint {
        policy,
        submit_key,
        accelerate_on_switch: resolved.submit.accelerate_on_switch,
        is_surface_specific: matches!(
            resolved.adapter_id.as_str(),
            "code-editor-chat" | "terminal-agent"
        ),
    })
}

#[derive(Debug)]
struct VoiceSubmitOutcome {
    whisper_transcript: String,
    smart_turn_eou: Option<f32>,
    app_text: String,
    submitted: bool,
    submit_key: Option<SubmitKeyKind>,
    keyword_stripped: bool,
    voice_flagged: bool,
    held_incomplete: bool,
}

#[derive(Debug, Clone, Copy)]
struct SubmitRunOptions<'a> {
    target: &'a TargetSurface,
    mode: DictationAutoSubmitMode,
    ask_hud_mode: bool,
    simulate_focus_switch_to: Option<&'a TargetSurface>,
}

/// Runs a real audio waveform end-to-end through DSP -> Whisper -> LiveDictationEngine
/// -> Smart Turn -> Keyword / Voice-Flag / Switch-to-Submit -> verified submitted app buffer.
async fn run_real_audio_through_submit_pipeline(
    backend: &mut ModelBackend,
    registry: &Arc<AdapterRegistry>,
    cassette_key: &str,
    raw_pcm: &[f32],
    variant: AcousticVariant,
    opts: SubmitRunOptions<'_>,
) -> VoiceSubmitOutcome {
    // 1. Apply acoustic environment perturbation + real production DSP (HPF + soft gate + AGC).
    let mut processed = variant.apply(raw_pcm);
    let mut tracker = MicLevelTracker::new();
    process_mic_pcm_with_tracker(&mut processed, DEFAULT_VAD_THRESHOLD, Some(&mut tracker));
    let processed_rms = compute_rms(&processed);
    assert!(
        processed_rms > 0.015,
        "{cassette_key}: DSP unexpectedly attenuated real voice to silence (rms={processed_rms:.4})"
    );

    // Append 800ms post-speech silence to model natural end-of-utterance pause before Smart Turn.
    let speech_end = processed.len();
    let mut with_tail = processed.clone();
    with_tail.extend(std::iter::repeat_n(0.0f32, SR * 800 / 1000));

    // Extract the exact Smart Turn audio window production uses.
    let smart_turn_window = slice_smart_turn_audio_window(&with_tail, 0, speech_end);
    assert!(
        smart_turn_window.len() >= SR / 2,
        "{cassette_key}: Smart Turn window too short ({} samples)",
        smart_turn_window.len()
    );

    // 2. Run Whisper + Smart Turn ONNX (live or verified cassette).
    let model_pass = backend
        .infer(cassette_key, &processed, &smart_turn_window)
        .await;
    let transcript = model_pass.transcript.clone();

    // 3. Stream the transcript through LiveDictationEngine into a simulated OS app buffer.
    let mut engine = LiveDictationEngine::new(false)
        .with_noise_gate(DEFAULT_VAD_THRESHOLD)
        .with_silero_vad(false);
    let mut app_text = String::new();

    // Simulate a partial mid-utterance streaming pass, first full pass, and settled confirmation pass
    // (mirroring production's 200ms cadence where the anti-flicker lookahead flushes the last word
    // once the transcript settles on the next pass).
    let words: Vec<&str> = transcript.split_whitespace().collect();
    if words.len() >= 4 {
        let partial = words[..words.len() / 2].join(" ");
        if let Some(plan) = engine.plan_pass(speech_end / 2, &partial) {
            if let Some((bs, ref ins)) = plan.delta {
                app_text = apply_tail_edit(&app_text, bs, ins);
            }
            engine.commit_pass(&plan, plan.delta.is_some());
        }
    }
    for pass_cursor in [speech_end, speech_end + 3_200] {
        if let Some(plan) = engine.plan_pass(pass_cursor, &transcript) {
            if let Some((bs, ref ins)) = plan.delta {
                app_text = apply_tail_edit(&app_text, bs, ins);
            }
            engine.commit_pass(&plan, plan.delta.is_some());
        }
    }
    assert_eq!(
        app_text, engine.typed_text,
        "{cassette_key}: OS app buffer drifted from LiveDictationEngine"
    );

    // 4. Resolve app submit policy through real AdapterRegistry.
    let resolved = registry.resolve(&opts.target.window);
    let hint = adapter_submit_hint(&resolved);
    let allowlist = default_auto_submit_apps();
    let resolution: DictationSubmitResolution = resolve_dictation_submit_policy_with_adapter(
        &opts.target.window.app_name,
        &opts.target.window.window_title,
        opts.target.window.url.as_deref(),
        &allowlist,
        true,
        true,
        hint,
    );

    let mut sm: AutoSubmitStateMachine<TargetSurface, usize> = AutoSubmitStateMachine::new();
    let mut submitted = false;
    let mut submit_key = None;
    let mut keyword_stripped = false;
    let mut voice_flagged = false;
    let mut held_incomplete = false;

    // 5. Check spoken voice-flag phrase FIRST (matches production priority: flag erases, never submits).
    if let Some(flag_match) = detect_voice_flag_phrase(&app_text, DEFAULT_VOICE_FLAG_PHRASES) {
        app_text = apply_tail_edit(&app_text, flag_match.backspaces, &flag_match.suffix);
        voice_flagged = true;
        return VoiceSubmitOutcome {
            whisper_transcript: transcript,
            smart_turn_eou: model_pass.smart_turn_eou,
            app_text,
            submitted: false,
            submit_key: None,
            keyword_stripped: false,
            voice_flagged,
            held_incomplete: false,
        };
    }

    // 6. Ask HUD Smart Auto-Send path.
    if opts.ask_hud_mode {
        let eval_text = transcript_with_streaming_terminal_punct(&app_text, &transcript);
        let signals = TurnContextSignals {
            has_selected_text: false,
            idle_keyboard_secs: 2.0,
            focused_element_editable: false,
            in_active_call: false,
            speech_duration_secs: speech_end as f32 / SR as f32,
        };
        let eval = compute_adaptive_turn_score(model_pass.smart_turn_eou, &eval_text, &signals);
        let closure = syntactic_closure_score(&eval_text);
        if matches!(eval.decision, TurnDecision::WaitMs(_)) || closure >= 0.65 {
            submitted = true;
            submit_key = Some(SubmitKeyKind::Return);
        } else {
            held_incomplete = true;
        }
        return VoiceSubmitOutcome {
            whisper_transcript: transcript,
            smart_turn_eou: model_pass.smart_turn_eou,
            app_text,
            submitted,
            submit_key,
            keyword_stripped,
            voice_flagged,
            held_incomplete,
        };
    }

    // 7. Blocked app (password manager, code editor, Google Docs) MUST never submit.
    if resolution.policy == DictationSubmitPolicy::Disabled {
        return VoiceSubmitOutcome {
            whisper_transcript: transcript,
            smart_turn_eou: model_pass.smart_turn_eou,
            app_text,
            submitted: false,
            submit_key: None,
            keyword_stripped: false,
            voice_flagged: false,
            held_incomplete: false,
        };
    }

    // 8. Spoken trailing submit keyword (`send`, `submit`) with 250ms quiet-tail confirmation.
    let trailing_quiet_rms =
        compute_rms(&with_tail[with_tail.len() - KEYWORD_QUIET_TAIL_SAMPLES..]);
    if let Some((bs, suffix, cleaned)) =
        plan_external_keyword_strip(&app_text, DEFAULT_SEND_KEYWORDS)
    {
        sm.pending_external_keyword = Some(PendingExternalKeywordConfirm {
            seen_at_samples: speech_end,
            backspaces: bs,
            suffix_insert: suffix.clone(),
            cleaned_text: cleaned,
            submit_key: resolution.submit_key,
        });

        if with_tail.len().saturating_sub(speech_end) >= KEYWORD_QUIET_TAIL_SAMPLES
            && trailing_quiet_rms < DEFAULT_VAD_THRESHOLD
        {
            app_text = apply_tail_edit(&app_text, bs, &suffix);
            app_text = app_text.trim_end().to_string();
            keyword_stripped = true;
            submitted = true;
            submit_key = Some(resolution.submit_key);
            sm.pending_external_keyword = None;
        }
        return VoiceSubmitOutcome {
            whisper_transcript: transcript,
            smart_turn_eou: model_pass.smart_turn_eou,
            app_text,
            submitted,
            submit_key,
            keyword_stripped,
            voice_flagged,
            held_incomplete,
        };
    }

    // 9. Switch-to-Submit acceleration ("Fire & Walk Away").
    if let Some(new_target) = opts.simulate_focus_switch_to {
        let has_adapter_custom = resolved.submit.submit_key == AdapterSubmitKey::AdapterCustom;
        let dispatch = plan_switch_submit_dispatch(
            resolution.can_accelerate_on_switch,
            has_adapter_custom,
            opts.target.pid,
            new_target.pid,
            resolution.submit_key,
        );
        match dispatch {
            SwitchSubmitDispatch::AdapterCustom | SwitchSubmitDispatch::BackgroundPidKey { .. } => {
                submitted = true;
                submit_key = Some(resolution.submit_key);
            }
            SwitchSubmitDispatch::KeepDraft => {
                submitted = false;
            }
        }
        return VoiceSubmitOutcome {
            whisper_transcript: transcript,
            smart_turn_eou: model_pass.smart_turn_eou,
            app_text,
            submitted,
            submit_key,
            keyword_stripped,
            voice_flagged,
            held_incomplete,
        };
    }

    // 10. Timed Smart Turn Auto-Submit (only when policy == AutoSubmit and mode == Timed).
    if resolution.policy == DictationSubmitPolicy::AutoSubmit
        && opts.mode == DictationAutoSubmitMode::Timed
    {
        let eval_text = transcript_with_streaming_terminal_punct(&app_text, &transcript);
        let signals = TurnContextSignals {
            has_selected_text: false,
            idle_keyboard_secs: 2.0,
            focused_element_editable: false,
            in_active_call: false,
            speech_duration_secs: speech_end as f32 / SR as f32,
        };
        let eval = compute_adaptive_turn_score(model_pass.smart_turn_eou, &eval_text, &signals);
        if let Some(countdown_ms) =
            external_dictation_countdown_ms(eval.decision, eval.combined_score)
        {
            sm.external_countdown = Some(ExternalAutoSubmitCountdown {
                started_at: Instant::now(),
                total_ms: countdown_ms,
                armed_only: false,
                typed_text: app_text.clone(),
                score: eval.combined_score,
                used_smart_turn: model_pass.smart_turn_eou.is_some(),
                submit_key: resolution.submit_key,
                can_accelerate_on_switch: resolution.can_accelerate_on_switch,
                target: opts.target.clone(),
            });
            submitted = true;
            submit_key = Some(resolution.submit_key);
            sm.external_countdown = None;
        } else {
            held_incomplete = true;
        }
    }

    VoiceSubmitOutcome {
        whisper_transcript: transcript,
        smart_turn_eou: model_pass.smart_turn_eou,
        app_text,
        submitted,
        submit_key,
        keyword_stripped,
        voice_flagged,
        held_incomplete,
    }
}

// ============================================================================
// Full Multi-Voice Matrix Runner (shared by fast CI cassette & live GPU/ONNX)
// ============================================================================

async fn run_multi_voice_real_audio_matrix(mut backend: ModelBackend) {
    let registry = build_builtin_registry();

    let cursor_win = target_surface("Cursor", "com.todesktop.230313mzl4w4u92", "computer-hud", None, 2001);
    let claude_win = target_surface("Claude", "com.anthropic.claudefordesktop", "Claude", None, 2002);
    let slack_win = target_surface("Slack", "com.tinyspeck.slackmacgap", "#engineering", None, 2003);
    let github_win = target_surface(
        "Google Chrome",
        "com.google.Chrome",
        "Pull Request #42 - GitHub",
        Some("https://github.com/H-Huang/computer-hud/pull/42"),
        2004,
    );
    let orca_win = target_surface("Orca", "com.orca.app", "Orca — main", None, 2005);
    let orca_other_pane = target_surface("Orca", "com.orca.app", "Orca — feature", None, 2005);
    let chrome_chatgpt = target_surface(
        "Google Chrome",
        "com.google.Chrome",
        "ChatGPT",
        Some("https://chatgpt.com/c/123"),
        2004,
    );
    let onepassword_win = target_surface("1Password", "com.1password.1password", "Vault", None, 2006);
    let vscode_code_win = target_surface("Code", "com.microsoft.VSCode", "main.rs — computer-hud", None, 2007);

    // ------------------------------------------------------------------------
    // 1. US Female (`af_heart`) — Complete Turn across Clean, Quiet USB Mic, and Noisy 60Hz Room
    // ------------------------------------------------------------------------
    let af_heart_pcm = decode_wav_i16_mono(&voices_dir().join("af_heart_complete_turn.wav"));
    for variant in [
        AcousticVariant::Clean,
        AcousticVariant::QuietUsbMic,
        AcousticVariant::NoisyRoomHum,
    ] {
        let key = format!("af_heart_complete_turn__{}", variant.id());
        let res = run_real_audio_through_submit_pipeline(
            &mut backend,
            &registry,
            &key,
            &af_heart_pcm,
            variant,
            SubmitRunOptions {
                target: &cursor_win,
                mode: DictationAutoSubmitMode::Timed,
                ask_hud_mode: false,
                simulate_focus_switch_to: None,
            },
        )
        .await;
        let wer = word_error_rate(
            "Please run the unit tests and summarize any failures.",
            &res.app_text,
        );
        eprintln!(
            "[{key}] wer={wer:.2} eou={:?} submitted={} text={:?}",
            res.smart_turn_eou, res.submitted, res.app_text
        );
        assert!(
            wer <= 0.20,
            "{key}: Whisper WER too high ({wer:.2}): {:?}",
            res.app_text
        );
        assert!(
            res.submitted && res.submit_key == Some(SubmitKeyKind::Return),
            "{key}: complete turn should auto-submit with Return (eou={:?}, text={:?})",
            res.smart_turn_eou,
            res.app_text
        );
        assert!(!res.keyword_stripped, "{key}: should not strip any keyword");
    }

    // ------------------------------------------------------------------------
    // 2. US Male Baritone (`am_michael`) — Spoken "Send." keyword strip (Clean + Noisy Room)
    // ------------------------------------------------------------------------
    let am_michael_pcm = decode_wav_i16_mono(&voices_dir().join("am_michael_keyword_send.wav"));
    for variant in [AcousticVariant::Clean, AcousticVariant::NoisyRoomHum] {
        let key = format!("am_michael_keyword_send__{}", variant.id());
        let res = run_real_audio_through_submit_pipeline(
            &mut backend,
            &registry,
            &key,
            &am_michael_pcm,
            variant,
            SubmitRunOptions {
                target: &claude_win,
                mode: DictationAutoSubmitMode::SwitchOnly,
                ask_hud_mode: false,
                simulate_focus_switch_to: None,
            },
        )
        .await;
        let wer = word_error_rate(
            "Fix the authentication bug in the login handler.",
            &res.app_text,
        );
        eprintln!(
            "[{key}] wer={wer:.2} stripped={} submitted={} raw={:?} -> final={:?}",
            res.keyword_stripped, res.submitted, res.whisper_transcript, res.app_text
        );
        assert!(
            res.keyword_stripped && res.submitted && res.submit_key == Some(SubmitKeyKind::Return),
            "{key}: trailing spoken 'send' must strip and submit (raw={:?})",
            res.whisper_transcript
        );
        assert!(
            !res.app_text.to_lowercase().ends_with("send")
                && !res.app_text.to_lowercase().ends_with("send."),
            "{key}: submitted text still contains trailing 'send': {:?}",
            res.app_text
        );
        assert!(
            wer <= 0.20,
            "{key}: stripped prompt WER too high ({wer:.2}): {:?}",
            res.app_text
        );
    }

    // ------------------------------------------------------------------------
    // 3. British Female (`bf_emma`) — Spoken "Submit." across Slack (Return) & GitHub (CmdReturn)
    // ------------------------------------------------------------------------
    let bf_emma_pcm = decode_wav_i16_mono(&voices_dir().join("bf_emma_keyword_submit.wav"));
    for (variant, win, expected_key, label) in [
        (AcousticVariant::Clean, &slack_win, SubmitKeyKind::Return, "slack"),
        (
            AcousticVariant::QuietUsbMic,
            &github_win,
            SubmitKeyKind::CmdReturn,
            "github",
        ),
    ] {
        let key = format!("bf_emma_keyword_submit__{}__{label}", variant.id());
        let res = run_real_audio_through_submit_pipeline(
            &mut backend,
            &registry,
            &key,
            &bf_emma_pcm,
            variant,
            SubmitRunOptions {
                target: win,
                mode: DictationAutoSubmitMode::Timed,
                ask_hud_mode: false,
                simulate_focus_switch_to: None,
            },
        )
        .await;
        let wer = word_error_rate(
            "Refactor the parser to handle empty inputs cleanly.",
            &res.app_text,
        );
        eprintln!(
            "[{key}] wer={wer:.2} stripped={} key={:?} final={:?}",
            res.keyword_stripped, res.submit_key, res.app_text
        );
        assert!(
            res.keyword_stripped && res.submitted && res.submit_key == Some(expected_key),
            "{key}: British female 'submit' must strip and press {expected_key:?} (raw={:?})",
            res.whisper_transcript
        );
        assert!(
            !res.app_text.to_lowercase().contains("submit"),
            "{key}: 'submit' was not stripped cleanly: {:?}",
            res.app_text
        );
        assert!(
            wer <= 0.25,
            "{key}: stripped prompt WER too high ({wer:.2}): {:?}",
            res.app_text
        );
    }

    // ------------------------------------------------------------------------
    // 4. British Male (`bm_george`) — False-positive mid-sentence "send" MUST NOT strip!
    // ------------------------------------------------------------------------
    let bm_george_pcm = decode_wav_i16_mono(&voices_dir().join("bm_george_false_positive_send.wav"));
    let res = run_real_audio_through_submit_pipeline(
        &mut backend,
        &registry,
        "bm_george_false_positive_send__clean",
        &bm_george_pcm,
        AcousticVariant::Clean,
        SubmitRunOptions {
            target: &cursor_win,
            mode: DictationAutoSubmitMode::Timed,
            ask_hud_mode: false,
            simulate_focus_switch_to: None,
        },
    )
    .await;
    eprintln!(
        "[bm_george_false_positive_send] stripped={} submitted={} eou={:?} text={:?}",
        res.keyword_stripped, res.submitted, res.smart_turn_eou, res.app_text
    );
    assert!(
        !res.keyword_stripped,
        "mid-sentence 'send' must NEVER trigger keyword-strip: {:?}",
        res.app_text
    );
    assert!(
        res.app_text.to_lowercase().contains("send"),
        "mid-sentence 'send' must remain intact in submitted text: {:?}",
        res.app_text
    );
    assert!(
        res.submitted,
        "complete question containing 'send' should still submit on Smart Turn (eou={:?})",
        res.smart_turn_eou
    );

    // ------------------------------------------------------------------------
    // 5. US Male Deep Brisk (`am_fenrir`) — Incomplete trailing "and" MUST HOLD (no premature submit)
    // ------------------------------------------------------------------------
    let am_fenrir_pcm =
        decode_wav_i16_mono(&voices_dir().join("am_fenrir_incomplete_hesitation.wav"));
    let res = run_real_audio_through_submit_pipeline(
        &mut backend,
        &registry,
        "am_fenrir_incomplete_hesitation__clean",
        &am_fenrir_pcm,
        AcousticVariant::Clean,
        SubmitRunOptions {
            target: &cursor_win,
            mode: DictationAutoSubmitMode::Timed,
            ask_hud_mode: false,
            simulate_focus_switch_to: None,
        },
    )
    .await;
    eprintln!(
        "[am_fenrir_incomplete_hesitation] held={} submitted={} eou={:?} text={:?}",
        res.held_incomplete, res.submitted, res.smart_turn_eou, res.app_text
    );
    assert!(
        res.held_incomplete && !res.submitted,
        "incomplete turn ending in 'and' must HOLD and never submit prematurely (eou={:?}, text={:?})",
        res.smart_turn_eou,
        res.app_text
    );

    // ------------------------------------------------------------------------
    // 6. US Female Fast 1.25x (`af_bella`) — Switch-to-Submit across PIDs, Orca pane, & Chrome tab
    // ------------------------------------------------------------------------
    let af_bella_pcm = decode_wav_i16_mono(&voices_dir().join("af_bella_fast_switch_submit.wav"));
    let res = run_real_audio_through_submit_pipeline(
        &mut backend,
        &registry,
        "af_bella_fast_switch_submit__cross_pid",
        &af_bella_pcm,
        AcousticVariant::Clean,
        SubmitRunOptions {
            target: &cursor_win,
            mode: DictationAutoSubmitMode::SwitchOnly,
            ask_hud_mode: false,
            simulate_focus_switch_to: Some(&claude_win),
        },
    )
    .await;
    let wer = word_error_rate(
        "Check why the staging deploy timed out yesterday.",
        &res.app_text,
    );
    eprintln!(
        "[af_bella_fast_switch_submit__cross_pid] wer={wer:.2} submitted={} text={:?}",
        res.submitted, res.app_text
    );
    assert!(wer <= 0.25, "fast speaker WER too high ({wer:.2}): {:?}", res.app_text);
    assert!(
        res.submitted && res.submit_key == Some(SubmitKeyKind::Return),
        "cross-PID Switch-to-Submit must fire Return"
    );

    let res_orca = run_real_audio_through_submit_pipeline(
        &mut backend,
        &registry,
        "af_bella_fast_switch_submit__orca_same_pid",
        &af_bella_pcm,
        AcousticVariant::Clean,
        SubmitRunOptions {
            target: &orca_win,
            mode: DictationAutoSubmitMode::SwitchOnly,
            ask_hud_mode: false,
            simulate_focus_switch_to: Some(&orca_other_pane),
        },
    )
    .await;
    assert!(
        res_orca.submitted,
        "Orca same-PID pane switch must submit via AdapterCustom"
    );

    let res_chrome = run_real_audio_through_submit_pipeline(
        &mut backend,
        &registry,
        "af_bella_fast_switch_submit__chrome_same_pid",
        &af_bella_pcm,
        AcousticVariant::Clean,
        SubmitRunOptions {
            target: &chrome_chatgpt,
            mode: DictationAutoSubmitMode::SwitchOnly,
            ask_hud_mode: false,
            simulate_focus_switch_to: Some(&github_win),
        },
    )
    .await;
    assert!(
        !res_chrome.submitted,
        "same-PID Chrome tab switch must KeepDraft and never hit Return in the wrong tab"
    );

    // ------------------------------------------------------------------------
    // 7. British Male Slow 0.85x (`bm_lewis`) — Ask HUD Smart Auto-Send
    // ------------------------------------------------------------------------
    let bm_lewis_pcm = decode_wav_i16_mono(&voices_dir().join("bm_lewis_slow_ask_hud.wav"));
    let res = run_real_audio_through_submit_pipeline(
        &mut backend,
        &registry,
        "bm_lewis_slow_ask_hud__clean",
        &bm_lewis_pcm,
        AcousticVariant::Clean,
        SubmitRunOptions {
            target: &cursor_win,
            mode: DictationAutoSubmitMode::Timed,
            ask_hud_mode: true,
            simulate_focus_switch_to: None,
        },
    )
    .await;
    let wer = word_error_rate("What does this compiler error mean?", &res.app_text);
    eprintln!(
        "[bm_lewis_slow_ask_hud] wer={wer:.2} eou={:?} submitted={} text={:?}",
        res.smart_turn_eou, res.submitted, res.app_text
    );
    assert!(wer <= 0.25, "slow speaker WER too high ({wer:.2}): {:?}", res.app_text);
    assert!(res.submitted, "Ask HUD question should auto-send cleanly");

    // ------------------------------------------------------------------------
    // 8. US Female Soft/Whispery (`af_nicole`) — Voice Flag Phrase Erases & Never Submits
    // ------------------------------------------------------------------------
    let af_nicole_pcm = decode_wav_i16_mono(&voices_dir().join("af_nicole_soft_voice_flag.wav"));
    let res = run_real_audio_through_submit_pipeline(
        &mut backend,
        &registry,
        "af_nicole_soft_voice_flag__clean",
        &af_nicole_pcm,
        AcousticVariant::Clean,
        SubmitRunOptions {
            target: &cursor_win,
            mode: DictationAutoSubmitMode::Timed,
            ask_hud_mode: false,
            simulate_focus_switch_to: None,
        },
    )
    .await;
    eprintln!(
        "[af_nicole_soft_voice_flag] flagged={} submitted={} raw={:?} -> app_text={:?}",
        res.voice_flagged, res.submitted, res.whisper_transcript, res.app_text
    );
    assert!(
        res.voice_flagged && !res.submitted && !res.app_text.to_lowercase().contains("flag"),
        "voice flag phrase must strip flag trigger and NEVER submit (raw={:?}, app_text={:?})",
        res.whisper_transcript,
        res.app_text
    );

    // ------------------------------------------------------------------------
    // 9 & 10. Real Human CC BY 4.0 LibriSpeech Speakers + Click/Breath Perturbation + Safety Blocks
    // ------------------------------------------------------------------------
    let libri0_pcm = decode_wav_i16_mono(&fixtures_dir().join("librispeech_0.wav"));
    let libri0_ref = std::fs::read_to_string(fixtures_dir().join("librispeech_0.txt"))
        .expect("read librispeech_0.txt");
    let res_l0 = run_real_audio_through_submit_pipeline(
        &mut backend,
        &registry,
        "librispeech_0__click_and_breath_tail",
        &libri0_pcm,
        AcousticVariant::KeyboardClickAndBreathTail,
        SubmitRunOptions {
            target: &cursor_win,
            mode: DictationAutoSubmitMode::Timed,
            ask_hud_mode: false,
            simulate_focus_switch_to: None,
        },
    )
    .await;
    let wer_l0 = word_error_rate(&libri0_ref, &res_l0.app_text);
    eprintln!(
        "[librispeech_0__click_and_breath_tail] wer={wer_l0:.2} eou={:?} submitted={} text={:?}",
        res_l0.smart_turn_eou, res_l0.submitted, res_l0.app_text
    );
    assert!(
        wer_l0 <= 0.25,
        "LibriSpeech speaker 0 WER too high under click+breath perturbation ({wer_l0:.2}): {:?}",
        res_l0.app_text
    );
    assert!(
        res_l0.submitted,
        "LibriSpeech speaker 0 complete sentence should submit even with trailing click+breath"
    );

    // LibriSpeech speaker 3 into blocked apps (1Password + VS Code code buffer) MUST NEVER submit!
    let libri3_pcm = decode_wav_i16_mono(&fixtures_dir().join("librispeech_3.wav"));
    let libri3_ref = std::fs::read_to_string(fixtures_dir().join("librispeech_3.txt"))
        .expect("read librispeech_3.txt");
    for (win, label) in [(&onepassword_win, "1password"), (&vscode_code_win, "vscode_code")] {
        let key = format!("librispeech_3__clean__{label}");
        let res_l3 = run_real_audio_through_submit_pipeline(
            &mut backend,
            &registry,
            &key,
            &libri3_pcm,
            AcousticVariant::Clean,
            SubmitRunOptions {
                target: win,
                mode: DictationAutoSubmitMode::Timed,
                ask_hud_mode: false,
                simulate_focus_switch_to: None,
            },
        )
        .await;
        let wer_l3 = word_error_rate(&libri3_ref, &res_l3.app_text);
        eprintln!(
            "[{key}] wer={wer_l3:.2} submitted={} text={:?}",
            res_l3.submitted, res_l3.app_text
        );
        assert!(wer_l3 <= 0.25, "{key}: WER too high ({wer_l3:.2})");
        assert!(
            !res_l3.submitted,
            "{key}: blocked app MUST NEVER auto-submit even on real human speech"
        );
    }

    backend.flush_cassette_if_recording();
}

// ============================================================================
// Entry Points: Fast CI Cassette + Live Real-Model GPU/ONNX + Local Accent Sweep
// ============================================================================

/// Fast cross-platform CI test (<0.5s, zero GPU/model download):
/// Replays verified real-Whisper + real-Smart-Turn ONNX cassette entries over all 10 OSS voices
/// + acoustic perturbations through the full production DSP, mel extractor, engine, and submit pipeline.
#[tokio::test]
async fn multi_voice_real_audio_submit_cassette_e2e() {
    run_multi_voice_real_audio_matrix(ModelBackend::from_cassette()).await;
}

struct ModelCleanupGuard;
impl Drop for ModelCleanupGuard {
    fn drop(&mut self) {
        clear_whisper_cache();
        clear_smart_turn_cache();
    }
}

/// Live Real-Model GPU/ONNX E2E test (`#[ignore]`):
/// Runs actual local Whisper + actual Smart Turn ONNX over all 10 OSS voices + acoustic perturbations.
/// Set `HUD_E2E_UPDATE_CASSETTE=1` to update `apps/desktop/src-tauri/tests/fixtures/voices/cassette-v1.json`.
#[tokio::test]
#[ignore = "Requires local Whisper GGML + Smart Turn ONNX models; run via `pnpm test:voice-submit:live`"]
async fn multi_voice_real_audio_submit_live_models() {
    let _cleanup = ModelCleanupGuard;
    let update = matches!(
        std::env::var("HUD_E2E_UPDATE_CASSETTE").as_deref(),
        Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes")
    );
    run_multi_voice_real_audio_matrix(ModelBackend::live(update)).await;
}

/// Optional local-only macOS extended accent sweep (`#[ignore]`, never commits audio to git):
/// Synthesizes Indian (`Rishi`), Australian (`Karen`), Irish (`Moira`), South African (`Tessa`),
/// British (`Daniel`), and US (`Samantha`) voices into the gitignored cache dir (`~/Library/Caches/computer-hud/test-fixtures/synth/`)
/// and verifies live Whisper + Smart Turn ONNX + keyword-strip submission end-to-end.
#[cfg(target_os = "macos")]
#[tokio::test]
#[ignore = "Local macOS-only extended accent sweep (unversioned cache); requires local Whisper + Smart Turn ONNX"]
async fn macos_local_extended_accent_sweep_live() {
    let _cleanup = ModelCleanupGuard;
    use std::process::Command;

    let synth_dir = dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("computer-hud")
        .join("test-fixtures")
        .join("synth")
        .join("accent-sweep");
    std::fs::create_dir_all(&synth_dir).expect("create local synth dir");

    let registry = build_builtin_registry();
    let cursor_win = target_surface("Cursor", "com.todesktop.230313mzl4w4u92", "computer-hud", None, 3001);
    let mut backend = ModelBackend::live(false);

    let list_out = Command::new("say")
        .args(["-v", "?"])
        .output()
        .expect("list macOS voices");
    let available = String::from_utf8_lossy(&list_out.stdout);

    let accent_voices = [
        ("Rishi", "en_IN", "Open the test logs and explain the failure. Send."),
        ("Karen", "en_AU", "Open the test logs and explain the failure. Send."),
        ("Moira", "en_IE", "Open the test logs and explain the failure. Send."),
        ("Tessa", "en_ZA", "Open the test logs and explain the failure. Send."),
        ("Daniel", "en_GB", "Open the test logs and explain the failure. Send."),
        ("Samantha", "en_US", "Open the test logs and explain the failure. Send."),
    ];

    let mut tested = 0usize;
    for (voice, locale, phrase) in accent_voices {
        if !available.lines().any(|l| l.starts_with(voice)) {
            eprintln!("[accent-sweep] skipping uninstalled local voice {voice} ({locale})");
            continue;
        }
        let aiff = synth_dir.join(format!("{voice}_{locale}.aiff"));
        let wav = synth_dir.join(format!("{voice}_{locale}.wav"));
        let status = Command::new("say")
            .args(["-v", voice, "-r", "160", "-o", aiff.to_str().unwrap(), phrase])
            .status()
            .expect("invoke macOS say");
        assert!(status.success(), "macOS say failed for {voice}");
        let conv = Command::new("afconvert")
            .args([
                "-f",
                "WAVE",
                "-d",
                "LEI16@16000",
                "-c",
                "1",
                aiff.to_str().unwrap(),
                wav.to_str().unwrap(),
            ])
            .status()
            .expect("invoke afconvert");
        assert!(conv.success(), "afconvert failed for {voice}");
        let _ = std::fs::remove_file(&aiff);

        let raw_pcm = decode_wav_i16_mono(&wav);
        // Pad 250ms pre-roll + 300ms post-roll silence so Whisper & Smart Turn see clean onset/offset.
        let mut pcm = Vec::with_capacity(raw_pcm.len() + SR * 550 / 1000);
        pcm.extend(std::iter::repeat_n(0.0f32, SR * 250 / 1000));
        pcm.extend_from_slice(&raw_pcm);
        pcm.extend(std::iter::repeat_n(0.0f32, SR * 300 / 1000));
        let key = format!("macos_local_{voice}_{locale}");
        let res = run_real_audio_through_submit_pipeline(
            &mut backend,
            &registry,
            &key,
            &pcm,
            AcousticVariant::Clean,
            SubmitRunOptions {
                target: &cursor_win,
                mode: DictationAutoSubmitMode::SwitchOnly,
                ask_hud_mode: false,
                simulate_focus_switch_to: None,
            },
        )
        .await;
        let wer = word_error_rate("Open the test logs and explain the failure.", &res.app_text);
        eprintln!(
            "[accent-sweep:{voice} ({locale})] wer={wer:.2} stripped={} submitted={} raw={:?} -> final={:?}",
            res.keyword_stripped, res.submitted, res.whisper_transcript, res.app_text
        );
        assert!(
            res.keyword_stripped && res.submitted,
            "voice {voice} ({locale}) failed keyword-strip submit: raw={:?}",
            res.whisper_transcript
        );
        assert!(wer <= 0.25, "voice {voice} ({locale}) WER too high: {wer:.2}");
        tested += 1;
    }

    assert!(tested >= 2, "expected at least 2 local macOS English voices to be tested");
}
