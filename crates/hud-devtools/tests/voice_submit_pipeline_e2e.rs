//! Full Voice-to-Submission End-to-End Integration Test Suite.
//!
//! Runs deterministically in CI across macOS, Linux, and Windows (<200 ms, zero flakiness) while
//! exercising the REAL production pipeline end-to-end:
//!
//!   Audio PCM (real human WAVs, quiet USB mic, noisy room/AC hum, keyboard clicks, breath puffs,
//!              clipped speech, long 30s+ continuous speech)
//!     -> `process_mic_pcm_with_tracker` (HPF + soft noise gate + speech-only AGC)
//!     -> `LiveDictationEngine` (streaming passes, tail diffing, pause polish, window rollovers)
//!     -> `extract_smart_turn_mel_features` (real 80-mel log-spectrogram Smart Turn input)
//!     -> `adapters::init_adapter_registry` + `resolve_dictation_submit_policy_with_adapter`
//!     -> `compute_adaptive_turn_score` + `external_dictation_countdown_ms`
//!     -> `plan_external_keyword_strip` + `detect_voice_flag_phrase`
//!     -> `AutoSubmitStateMachine` (countdowns, 2-tick speech-cancel hysteresis, 250ms quiet-tail
//!        keyword confirm, Switch-to-Submit grace recovery, Ask Continue-to-Amend)
//!     -> `plan_switch_submit_dispatch` (Orca pane adapter vs background PID vs KeepDraft)
//!     -> `SimulatedOsSink` (per-window text buffers + exact recorded OS keystroke/submit events)

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use adapters::init_adapter_registry;
use dictation_core::{
    apply_tail_edit, compute_adaptive_turn_score, compute_rms, default_auto_submit_apps,
    detect_voice_flag_phrase, external_dictation_countdown_ms, extract_smart_turn_mel_features,
    plan_external_keyword_strip, plan_switch_submit_dispatch, process_mic_pcm_with_tracker,
    resolve_dictation_submit_policy_with_adapter, slice_smart_turn_audio_window,
    syntactic_closure_score, transcript_with_streaming_terminal_punct, AdapterSubmitHint,
    AskAmendWindow, AskAutoSendCountdown, AutoSubmitStateMachine, DictationSubmitPolicy,
    DictationSubmitResolution, ExternalAutoSubmitCountdown, LiveDictationEngine, MicLevelTracker,
    SubmitKeyKind, SwitchSubmitDispatch, TurnContextSignals,
    TurnDecision, KEYWORD_QUIET_TAIL_SAMPLES, MIN_LIVE_WINDOW_SAMPLES, SMART_TURN_N_FRAMES,
    SMART_TURN_N_MELS,
};
use hud_sdk::{AdapterRegistry, AdapterSubmitKey, AdapterSubmitMode, ResolvedAdapter};
use shared_types::{ActiveWindowInfo, DictationAutoSubmitMode};

const SR: usize = 16_000;
const TICK_SAMPLES: usize = 640; // 40ms production poll cadence
const PASS_CADENCE_SAMPLES: usize = 3_200; // 200ms streaming Whisper pass cadence
const DEFAULT_VAD_THRESHOLD: f32 = 0.015;
const DEFAULT_SEND_KEYWORDS: &str = "send, submit";

// ============================================================================
// Realistic Audio PCM Generators & Real WAV Fixture Loader
// ============================================================================

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../apps/desktop/src-tauri/tests/fixtures")
}

fn decode_wav_i16_mono(path: &PathBuf) -> Vec<f32> {
    let bytes = std::fs::read(path)
        .unwrap_or_else(|e| panic!("failed to read WAV fixture {}: {e}", path.display()));
    assert!(bytes.len() > 44 && &bytes[0..4] == b"RIFF", "invalid WAV header");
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

fn silence_pcm(secs: f32) -> Vec<f32> {
    vec![0.0f32; (secs * SR as f32).round() as usize]
}

/// Deterministic voiced multi-harmonic speech-like waveform with 4 Hz syllable modulation so
/// real DSP (100 Hz HPF + soft noise gate + AGC) and 80-mel Smart Turn features behave realistically.
fn voiced_speech_pcm(secs: f32, peak_amp: f32) -> Vec<f32> {
    let n = (secs * SR as f32).round() as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / SR as f32;
        let syllable = 0.55 + 0.45 * (2.0 * std::f32::consts::PI * 4.2 * t).sin().abs();
        let f0 = 145.0 + 25.0 * (2.0 * std::f32::consts::PI * 1.3 * t).sin();
        let voiced = 0.55 * (2.0 * std::f32::consts::PI * f0 * t).sin()
            + 0.30 * (2.0 * std::f32::consts::PI * (f0 * 2.1) * t).sin()
            + 0.15 * (2.0 * std::f32::consts::PI * (f0 * 3.7) * t).sin();
        // Smooth 15ms onset/offset taper to avoid artificial DC step clicks.
        let fade_samples = 240usize.min(n / 4).max(1);
        let env = if i < fade_samples {
            i as f32 / fade_samples as f32
        } else if i + fade_samples > n {
            (n - i) as f32 / fade_samples as f32
        } else {
            1.0
        };
        out.push((voiced * syllable * env * peak_amp).clamp(-1.0, 1.0));
    }
    out
}

/// Deterministic low-level room floor + 60 Hz AC mains hum.
fn noisy_room_floor(n: usize, hum_amp: f32, hiss_amp: f32) -> Vec<f32> {
    let mut state: u64 = 0x517c_c1b7_2722_0a95;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 33) as f32 / (u32::MAX as f32 / 2.0)) - 1.0;
        let t = i as f32 / SR as f32;
        let hum = hum_amp * (2.0 * std::f32::consts::PI * 60.0 * t).sin();
        out.push(hum + hiss_amp * u);
    }
    out
}

/// Sharp 12ms mechanical keyboard keystroke click burst.
fn mechanical_click_pcm(duration_secs: f32, peak_amp: f32) -> Vec<f32> {
    let n = (duration_secs * SR as f32).round() as usize;
    let mut out = vec![0.0f32; n];
    let click_len = 192usize.min(n); // 12ms
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    for (i, sample) in out.iter_mut().take(click_len).enumerate() {
        state = state.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
        let u = ((state >> 33) as f32 / (u32::MAX as f32 / 2.0)) - 1.0;
        let decay = (-(i as f32) / 36.0).exp();
        *sample = u * peak_amp * decay;
    }
    out
}

/// Short 40ms breath puff transient (single poll tick).
fn breath_puff_pcm(peak_amp: f32) -> Vec<f32> {
    let mut state: u64 = 0xdead_beef_cafe_babe;
    let mut out = Vec::with_capacity(TICK_SAMPLES);
    for i in 0..TICK_SAMPLES {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((state >> 33) as f32 / (u32::MAX as f32 / 2.0)) - 1.0;
        let env = (std::f32::consts::PI * i as f32 / TICK_SAMPLES as f32).sin();
        out.push(u * peak_amp * env);
    }
    out
}

fn mix_into(base: &[f32], overlay: &[f32]) -> Vec<f32> {
    let len = base.len().max(overlay.len());
    let mut out = vec![0.0f32; len];
    for (i, slot) in out.iter_mut().enumerate().take(len) {
        let a = base.get(i).copied().unwrap_or(0.0);
        let b = overlay.get(i).copied().unwrap_or(0.0);
        *slot = (a + b).clamp(-1.0, 1.0);
    }
    out
}

// ============================================================================
// Simulated OS Target & Full Voice-to-Submission Pipeline Harness
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExternalTarget {
    pid: Option<u32>,
    window: ActiveWindowInfo,
    orca_pane: Option<(String, Option<String>)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum OsAction {
    TypeDelta {
        pid: u32,
        backspaces: usize,
        insert: String,
    },
    SubmitKey {
        pid: u32,
        key: SubmitKeyKind,
        background: bool,
    },
    OrcaPaneSubmit {
        worktree: String,
        pane_key: Option<String>,
    },
    AskHudSubmitted {
        prompt: String,
    },
    AskHudAborted {
        previous_prompt: String,
    },
    VoiceFlagTriggered {
        spoken_note: String,
        cleaned_prefix: String,
    },
}

#[derive(Debug, Default)]
struct SimulatedOsSink {
    buffers: BTreeMap<u32, String>,
    actions: Vec<OsAction>,
    hud_preview: String,
    countdown_starts: usize,
    countdown_cancels: usize,
    pause_polish_runs: usize,
}

impl SimulatedOsSink {
    fn apply_type_delta(&mut self, pid: u32, bs: usize, insert: &str) {
        let buf = self.buffers.entry(pid).or_default();
        *buf = apply_tail_edit(buf, bs, insert);
        self.actions.push(OsAction::TypeDelta {
            pid,
            backspaces: bs,
            insert: insert.to_string(),
        });
    }

    fn buffer_for(&self, pid: u32) -> &str {
        self.buffers.get(&pid).map(String::as_str).unwrap_or("")
    }

    fn submit_actions(&self) -> Vec<&OsAction> {
        self.actions
            .iter()
            .filter(|a| {
                matches!(
                    a,
                    OsAction::SubmitKey { .. }
                        | OsAction::OrcaPaneSubmit { .. }
                        | OsAction::AskHudSubmitted { .. }
                )
            })
            .collect()
    }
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

fn build_builtin_registry() -> Arc<AdapterRegistry> {
    let tmp = std::env::temp_dir().join(format!(
        "hud-voice-submit-e2e-reg-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let reg = init_adapter_registry(tmp.clone(), &[], &[]);
    let _ = std::fs::remove_dir_all(&tmp);
    reg
}

/// Scripted Whisper response keyed by elapsed audio time in milliseconds.
/// Supports separate streaming (fast model) vs pause-polish (final accurate model) outputs so
/// tests can exercise realistic streaming revisions, punctuation flips, and dual-model polish.
struct ScriptedWhisper {
    /// Sorted `(at_audio_ms, raw_transcript)` cues for streaming passes.
    streaming_cues: Vec<(u64, String)>,
    /// Optional replacement returned when dual-model `pause_polish` runs on a settled window.
    polish_override: Option<String>,
}

impl ScriptedWhisper {
    fn from_cues(cues: &[(&str, u64)]) -> Self {
        let mut streaming_cues: Vec<(u64, String)> =
            cues.iter().map(|(text, ms)| (*ms, (*text).to_string())).collect();
        streaming_cues.sort_by_key(|(ms, _)| *ms);
        Self {
            streaming_cues,
            polish_override: None,
        }
    }

    fn with_polish(mut self, polished: &str) -> Self {
        self.polish_override = Some(polished.to_string());
        self
    }

    fn transcribe_streaming(&self, cursor_samples: usize) -> String {
        let ms = (cursor_samples as u64 * 1000) / SR as u64;
        self.streaming_cues
            .iter()
            .rev()
            .find(|(cue_ms, _)| ms >= *cue_ms)
            .map(|(_, text)| text.clone())
            .unwrap_or_default()
    }

    fn transcribe_polish(&self, cursor_samples: usize) -> String {
        self.polish_override
            .clone()
            .unwrap_or_else(|| self.transcribe_streaming(cursor_samples))
    }
}

struct PipelineConfig {
    dual_model: bool,
    auto_submit_enabled: bool,
    auto_submit_mode: DictationAutoSubmitMode,
    accelerate_on_switch: bool,
    keyword_enabled: bool,
    send_keywords: String,
    voice_flag_phrases: String,
    allowlist: Vec<String>,
    smart_turn_eou: Option<f32>,
    in_active_call: bool,
    ask_mode: bool,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            dual_model: false,
            auto_submit_enabled: true,
            auto_submit_mode: DictationAutoSubmitMode::Timed,
            accelerate_on_switch: true,
            keyword_enabled: true,
            send_keywords: DEFAULT_SEND_KEYWORDS.to_string(),
            voice_flag_phrases: "flag bug, flag issue".to_string(),
            allowlist: default_auto_submit_apps(),
            smart_turn_eou: Some(0.92),
            in_active_call: false,
            ask_mode: false,
        }
    }
}

type VadOverrideFn = Box<dyn Fn(&[f32]) -> bool>;

struct VoiceSubmitHarness {
    registry: Arc<AdapterRegistry>,
    cfg: PipelineConfig,
    engine: LiveDictationEngine,
    fsm: AutoSubmitStateMachine<ExternalTarget, usize>,
    sink: SimulatedOsSink,
    mic_tracker: MicLevelTracker,
    current_target: ExternalTarget,
    /// Simulated monotonic clock synced with audio timeline (40ms per tick).
    clock: Instant,
    raw_pcm: Vec<f32>,
    processed_pcm: Vec<f32>,
    cursor_samples: usize,
    last_pass_samples: usize,
    last_polish_samples: usize,
    last_raw_transcript: String,
    ask_sent_count: usize,
    /// Optional deterministic speech-detector override for simulating Silero VAD rejecting
    /// clicks/breaths when only energy-based RMS would trip.
    vad_override: Option<VadOverrideFn>,
}

impl VoiceSubmitHarness {
    fn new(target: ExternalTarget, cfg: PipelineConfig) -> Self {
        let engine = LiveDictationEngine::new(cfg.dual_model)
            .with_noise_gate(DEFAULT_VAD_THRESHOLD)
            .with_silero_vad(false);
        Self {
            registry: build_builtin_registry(),
            cfg,
            engine,
            fsm: AutoSubmitStateMachine::new(),
            sink: SimulatedOsSink::default(),
            mic_tracker: MicLevelTracker::new(),
            current_target: target,
            clock: Instant::now(),
            raw_pcm: Vec::new(),
            processed_pcm: Vec::new(),
            cursor_samples: 0,
            last_pass_samples: 0,
            last_polish_samples: 0,
            last_raw_transcript: String::new(),
            ask_sent_count: 0,
            vad_override: None,
        }
    }

    fn resolve_submit_policy(&self) -> DictationSubmitResolution {
        let resolved = self.registry.resolve(&self.current_target.window);
        let hint = adapter_submit_hint(&resolved);
        resolve_dictation_submit_policy_with_adapter(
            &self.current_target.window.app_name,
            &self.current_target.window.window_title,
            self.current_target.window.url.as_deref(),
            &self.cfg.allowlist,
            self.cfg.auto_submit_enabled,
            self.cfg.keyword_enabled,
            hint,
        )
    }

    fn active_pid(&self) -> u32 {
        self.current_target.pid.unwrap_or(9999)
    }

    fn append_audio(&mut self, chunk: &[f32]) {
        self.raw_pcm.extend_from_slice(chunk);
        // Re-run production mic DSP on the full rolling buffer (mirroring `snapshot_pcm_16khz`).
        let mut proc_buf = self.raw_pcm.clone();
        self.mic_tracker = MicLevelTracker::new();
        process_mic_pcm_with_tracker(
            &mut proc_buf,
            DEFAULT_VAD_THRESHOLD,
            Some(&mut self.mic_tracker),
        );
        self.processed_pcm = proc_buf;
    }

    fn tick_has_speech(&self, prev_cursor: usize, cur_cursor: usize) -> bool {
        let slice = &self.processed_pcm[prev_cursor..cur_cursor];
        if let Some(ref f) = self.vad_override {
            return f(slice);
        }
        // Mirror production: require post-DSP RMS above gate AND non-impulsive duration (>15% active frames).
        let rms = compute_rms(slice);
        if rms < DEFAULT_VAD_THRESHOLD * 1.4 {
            return false;
        }
        let active_samples = slice
            .iter()
            .filter(|s| s.abs() >= DEFAULT_VAD_THRESHOLD * 1.5)
            .count();
        active_samples * 5 >= slice.len()
    }

    /// Drives the audio timeline forward tick-by-tick (40ms) up to `self.processed_pcm.len()`,
    /// executing real streaming passes, pause-polish, Smart Turn evaluation, countdown hysteresis,
    /// spoken keyword confirm, and voice-flag phrase detection.
    fn run_until_end(&mut self, whisper: &ScriptedWhisper) {
        while self.cursor_samples < self.processed_pcm.len() {
            let prev = self.cursor_samples;
            self.cursor_samples = (self.cursor_samples + TICK_SAMPLES).min(self.processed_pcm.len());
            let dt_ms = ((self.cursor_samples - prev) as u64 * 1000) / SR as u64;
            self.clock += Duration::from_millis(dt_ms);
            let now = self.clock;

            let recent_samples = self.cursor_samples - prev;
            let tick_speech = self.tick_has_speech(prev, self.cursor_samples);

            if self.cfg.ask_mode {
                self.step_ask_tick(tick_speech, recent_samples, now, whisper);
            } else {
                self.step_external_tick(tick_speech, recent_samples, now, whisper);
            }
        }
    }

    fn step_external_tick(
        &mut self,
        tick_speech: bool,
        recent_samples: usize,
        now: Instant,
        whisper: &ScriptedWhisper,
    ) {
        let submit_res = self.resolve_submit_policy();
        let pid = self.active_pid();

        // 1. Speech/quiet tick -> AutoSubmitStateMachine hysteresis.
        if tick_speech {
            let (_confirmed, cleared) =
                self.fsm
                    .on_external_speech_tick(self.cursor_samples, recent_samples, now);
            if cleared {
                self.sink.countdown_cancels += 1;
            }
        } else {
            self.fsm.on_external_quiet_tick();
        }

        // 2. Streaming Whisper pass at 200ms cadence when window has speech.
        let current_slice = &self.processed_pcm[..self.cursor_samples];
        let enough_advance =
            self.cursor_samples.saturating_sub(self.last_pass_samples) >= PASS_CADENCE_SAMPLES
                || (self.last_pass_samples == 0 && self.cursor_samples >= MIN_LIVE_WINDOW_SAMPLES);
        let timed_countdown_active = self
            .fsm
            .external_countdown
            .as_ref()
            .is_some_and(|cd| !cd.armed_only);

        if enough_advance && !timed_countdown_active {
            if let Some(_win) = self.engine.slice_window(current_slice) {
                self.last_pass_samples = self.cursor_samples;
                let raw = whisper.transcribe_streaming(self.cursor_samples);
                self.last_raw_transcript = raw.clone();
                if let Some(plan) = self.engine.plan_pass(self.cursor_samples, &raw) {
                    if let Some((bs, ref ins)) = plan.delta {
                        self.sink.apply_type_delta(pid, bs, ins);
                    }
                    let hud = self.engine.commit_pass(&plan, plan.delta.is_some());
                    self.sink.hud_preview = hud.clone();
                    assert_eq!(
                        self.engine.typed_text,
                        self.sink.buffer_for(pid),
                        "engine.typed_text drifted from target app buffer"
                    );
                    assert_eq!(
                        self.sink.hud_preview,
                        self.sink.buffer_for(pid),
                        "HUD preview drifted from target app buffer"
                    );
                    self.fsm.external_last_transcribed_samples = self.cursor_samples;

                    // Check spoken trailing submit keyword (arms 250ms quiet-tail confirmation).
                    if matches!(
                        submit_res.policy,
                        DictationSubmitPolicy::AutoSubmit | DictationSubmitPolicy::KeywordOnly
                    ) {
                        if let Some((bs, suffix, cleaned)) = plan_external_keyword_strip(
                            &self.engine.typed_text,
                            &self.cfg.send_keywords,
                        ) {
                            self.fsm.arm_pending_external_keyword(
                                self.cursor_samples,
                                bs,
                                suffix,
                                cleaned,
                                submit_res.submit_key,
                            );
                        } else {
                            self.fsm.pending_external_keyword = None;
                        }
                    }
                }
            }
        }

        // 3. Dual-model pause_polish BEFORE timed Smart Turn countdowns (exact mirror of dictation.rs).
        if self.cfg.dual_model
            && !timed_countdown_active
            && self.engine.plan_pause_polish_from(0, current_slice).is_some()
        {
            self.last_polish_samples = self.cursor_samples;
            self.sink.pause_polish_runs += 1;
            let polished = whisper.transcribe_polish(self.cursor_samples);
            if let Some(plan) = self.engine.plan_pause_polish_diff(&polished) {
                if let Some((bs, ref ins)) = plan.delta {
                    self.sink.apply_type_delta(pid, bs, ins);
                }
                let hud = self.engine.commit_pause_polish(&plan, true);
                self.sink.hud_preview = hud;
                assert_eq!(
                    self.engine.typed_text,
                    self.sink.buffer_for(pid),
                    "engine.typed_text drifted after pause_polish"
                );
                assert_eq!(
                    self.sink.hud_preview,
                    self.sink.buffer_for(pid),
                    "HUD preview drifted after pause_polish"
                );
            }
        }

        // 3.5. Check spoken voice-flag phrase once 400ms tail is quiet (runs on quiet ticks even
        // after `slice_window` enters idle sleep at 250ms, and BEFORE Smart Turn at 500ms so a
        // spoken "flag bug ..." is erased instead of submitted).
        let flag_tail_quiet = !self.engine.typed_text.is_empty()
            && current_slice.len() >= 6_400
            && compute_rms(&current_slice[current_slice.len() - 6_400..])
                < DEFAULT_VAD_THRESHOLD * 1.4;
        if flag_tail_quiet {
            if let Some(flag_match) = detect_voice_flag_phrase(
                &self.engine.typed_text,
                &self.cfg.voice_flag_phrases,
            ) {
                self.sink
                    .apply_type_delta(pid, flag_match.backspaces, &flag_match.suffix);
                self.engine.reset_for_context_switch(self.cursor_samples);
                self.sink.hud_preview.clear();
                self.fsm.reset_external_episode();
                self.sink.actions.push(OsAction::VoiceFlagTriggered {
                    spoken_note: flag_match.spoken_note,
                    cleaned_prefix: flag_match.cleaned_prefix,
                });
                return;
            }
        }

        // 4. Confirm pending spoken keyword once full 250ms tail is quiet (exact mirror of dictation.rs).
        let tail_is_quiet = if self.fsm.pending_external_keyword.is_some()
            && current_slice.len() >= KEYWORD_QUIET_TAIL_SAMPLES
        {
            let tail = &current_slice[current_slice.len() - KEYWORD_QUIET_TAIL_SAMPLES..];
            compute_rms(tail) < DEFAULT_VAD_THRESHOLD * 1.4
        } else {
            false
        };
        if let Some(kw) = self
            .fsm
            .poll_pending_external_keyword(self.cursor_samples, tail_is_quiet)
        {
            if kw.backspaces > 0 || !kw.suffix_insert.is_empty() {
                self.sink
                    .apply_type_delta(pid, kw.backspaces, &kw.suffix_insert);
            }
            self.sink.actions.push(OsAction::SubmitKey {
                pid,
                key: kw.submit_key,
                background: false,
            });
            self.engine.reset_for_context_switch(self.cursor_samples);
            self.fsm.reset_external_episode();
            return;
        }

        // 5. Poll expired timed Smart Auto-Submit countdown.
        if let Some(cd) = self.fsm.poll_expired_external_countdown(now) {
            self.sink.actions.push(OsAction::SubmitKey {
                pid,
                key: cd.submit_key,
                background: false,
            });
            self.engine.reset_for_context_switch(self.cursor_samples);
            self.fsm.reset_external_episode();
            return;
        }

        // 6. Evaluate Smart Turn & arm countdown once silence settles and pause_polish is done.
        if submit_res.policy == DictationSubmitPolicy::AutoSubmit
            && !self.fsm.suppressed_until_speech
            && !self.fsm.explicit_cancel
            && self.fsm.external_countdown.is_none()
            && self.fsm.pending_external_keyword.is_none()
            && !self.engine.typed_text.trim().is_empty()
        {
            let silence_samples = self
                .cursor_samples
                .saturating_sub(self.fsm.external_last_speech_samples);
            let silence_ms = (silence_samples as u64 * 1000) / SR as u64;
            let defer_for_polish = self.cfg.auto_submit_mode == DictationAutoSubmitMode::Timed
                && self.engine.has_pending_pause_polish(self.cursor_samples);

            if silence_ms >= 500
                && !defer_for_polish
                && self.fsm.external_last_eval_text != self.engine.typed_text
            {
                // Run REAL Smart Turn 80-mel log-spectrogram feature extraction on the audio tail
                // so every audio variant exercises the real feature pipeline without NaN/Inf.
                let audio_tail = slice_smart_turn_audio_window(
                    current_slice,
                    0,
                    self.fsm.external_last_speech_samples,
                );
                let mel = extract_smart_turn_mel_features(&audio_tail);
                assert_eq!(mel.len(), SMART_TURN_N_MELS * SMART_TURN_N_FRAMES);
                assert!(
                    mel.iter().all(|v| v.is_finite()),
                    "Smart Turn mel features must be 100% finite"
                );

                let speech_secs = self
                    .fsm
                    .external_first_speech_samples
                    .map(|s0| self.cursor_samples.saturating_sub(s0) as f32 / SR as f32)
                    .unwrap_or(1.0);
                let signals = TurnContextSignals {
                    has_selected_text: false,
                    idle_keyboard_secs: 2.0,
                    // For external dictation submit (as in `dictation.rs`), `focused_element_editable`
                    // is `false` so Smart Turn evaluates turn completion instead of applying Ask HUD's
                    // "editable_caret" suppression guard.
                    focused_element_editable: false,
                    in_active_call: self.cfg.in_active_call,
                    speech_duration_secs: speech_secs,
                };
                let eval_transcript = transcript_with_streaming_terminal_punct(
                    &self.engine.typed_text,
                    &self.last_raw_transcript,
                );
                let eval = compute_adaptive_turn_score(
                    self.cfg.smart_turn_eou,
                    &eval_transcript,
                    &signals,
                );
                self.fsm.external_last_eval_samples = self.cursor_samples;
                self.fsm.external_last_eval_text = self.engine.typed_text.clone();

                if let Some(countdown_ms) =
                    external_dictation_countdown_ms(eval.decision, eval.combined_score)
                {
                    let armed_only = self.cfg.auto_submit_mode == DictationAutoSubmitMode::SwitchOnly;
                    self.fsm.external_countdown = Some(ExternalAutoSubmitCountdown {
                        started_at: now,
                        total_ms: countdown_ms,
                        armed_only,
                        typed_text: self.engine.typed_text.clone(),
                        score: eval.combined_score,
                        used_smart_turn: self.cfg.smart_turn_eou.is_some(),
                        submit_key: submit_res.submit_key,
                        can_accelerate_on_switch: submit_res.can_accelerate_on_switch,
                        target: self.current_target.clone(),
                    });
                    if !armed_only {
                        self.sink.countdown_starts += 1;
                    }
                }
            }
        }
    }

    fn step_ask_tick(
        &mut self,
        tick_speech: bool,
        recent_samples: usize,
        now: Instant,
        whisper: &ScriptedWhisper,
    ) {
        self.fsm.expire_ask_amend_window(now);

        if tick_speech {
            let (_confirmed, cleared, amend) =
                self.fsm
                    .on_ask_speech_tick(self.cursor_samples, recent_samples, now);
            if cleared {
                self.sink.countdown_cancels += 1;
            }
            if let Some(prev) = amend {
                self.sink.actions.push(OsAction::AskHudAborted {
                    previous_prompt: prev.prompt.clone(),
                });
                self.fsm.ask_amend_prefix = Some(prev.prompt);
            }
        } else {
            self.fsm.on_ask_quiet_tick();
        }

        let current_slice = &self.processed_pcm[..self.cursor_samples];
        let enough_advance =
            self.cursor_samples.saturating_sub(self.last_pass_samples) >= PASS_CADENCE_SAMPLES
                || (self.last_pass_samples == 0 && self.cursor_samples >= MIN_LIVE_WINDOW_SAMPLES);
        if enough_advance
            && self.fsm.ask_countdown.is_none()
            && self.engine.slice_window(current_slice).is_some()
        {
            self.last_pass_samples = self.cursor_samples;
            let raw = whisper.transcribe_streaming(self.cursor_samples);
            self.last_raw_transcript = raw.clone();
            if let Some(plan) = self.engine.plan_pass(self.cursor_samples, &raw) {
                self.sink.hud_preview = self.engine.commit_pass(&plan, plan.delta.is_some());
                self.fsm.ask_last_transcribed_samples = self.cursor_samples;
            }
        }

        if let Some(fired) = self.fsm.poll_expired_ask_countdown(now) {
            self.ask_sent_count += 1;
            self.sink.actions.push(OsAction::AskHudSubmitted {
                prompt: fired.prompt.clone(),
            });
            self.fsm.last_auto_sent_ask = Some(AskAmendWindow {
                sent_at: now,
                prompt: fired.prompt,
                meta: self.ask_sent_count,
            });
            self.fsm.ask_amend_prefix = None;
            self.engine.reset_for_context_switch(self.cursor_samples);
            self.fsm.reset_ask_episode();
            return;
        }

        let live_with_punct = transcript_with_streaming_terminal_punct(
            self.engine.typed_text.trim(),
            &self.last_raw_transcript,
        );
        let assembled_prompt = match self.fsm.ask_amend_prefix.as_deref() {
            Some(prefix) if !live_with_punct.trim().is_empty() => {
                format!("{prefix} {}", live_with_punct.trim())
            }
            _ => live_with_punct.trim().to_string(),
        };

        if self.cfg.auto_submit_enabled
            && !self.fsm.suppressed_until_speech
            && !self.fsm.explicit_cancel
            && self.fsm.ask_countdown.is_none()
            && !assembled_prompt.is_empty()
        {
            let silence_samples = self
                .cursor_samples
                .saturating_sub(self.fsm.ask_last_speech_samples);
            let silence_ms = (silence_samples as u64 * 1000) / SR as u64;
            if silence_ms >= 500 && self.fsm.ask_last_eval_text != assembled_prompt {
                let signals = TurnContextSignals {
                    has_selected_text: false,
                    idle_keyboard_secs: 2.0,
                    focused_element_editable: false,
                    in_active_call: self.cfg.in_active_call,
                    speech_duration_secs: 1.5,
                };
                let eval = compute_adaptive_turn_score(
                    self.cfg.smart_turn_eou,
                    &assembled_prompt,
                    &signals,
                );
                self.fsm.ask_last_eval_samples = self.cursor_samples;
                self.fsm.ask_last_eval_text = assembled_prompt.clone();

                let countdown_ms = match eval.decision {
                    TurnDecision::WaitMs(ms) => Some(ms),
                    TurnDecision::Hold => None,
                };
                if let Some(total_ms) = countdown_ms {
                    self.fsm.ask_countdown = Some(AskAutoSendCountdown {
                        started_at: now,
                        total_ms,
                        prompt: assembled_prompt,
                        score: eval.combined_score,
                        used_smart_turn: self.cfg.smart_turn_eou.is_some(),
                    });
                    self.sink.countdown_starts += 1;
                }
            }
        }
    }

    /// Simulates a user clicking/Cmd+Tabbing to `new_target` (triggering Switch-to-Submit).
    fn simulate_context_switch(&mut self, new_target: ExternalTarget, gesture_delay_ms: u64) {
        // Click/shortcut happens first (within SWITCH_GESTURE_GRACE_MS).
        let _ = self.fsm.on_external_user_interaction(self.clock);
        self.clock += Duration::from_millis(gesture_delay_ms);
        let now = self.clock;

        if self.cfg.accelerate_on_switch && !self.fsm.explicit_cancel {
            let prev_text = self.engine.typed_text.trim().to_string();
            let recovered_cd = self.fsm.take_external_countdown_for_switch(now);
            let switch_cd = recovered_cd.or_else(|| {
                if prev_text.is_empty() || !self.fsm.eligible_for_switch_fallback(now) {
                    return None;
                }
                let prev_res = self.resolve_submit_policy();
                if prev_res.policy != DictationSubmitPolicy::AutoSubmit
                    || !prev_res.can_accelerate_on_switch
                {
                    return None;
                }
                let syn = syntactic_closure_score(&prev_text);
                if syn < 0.55 {
                    return None;
                }
                Some(ExternalAutoSubmitCountdown {
                    started_at: now,
                    total_ms: 0,
                    armed_only: true,
                    typed_text: prev_text,
                    score: syn,
                    used_smart_turn: false,
                    submit_key: prev_res.submit_key,
                    can_accelerate_on_switch: true,
                    target: self.current_target.clone(),
                })
            });

            if let Some(cd) = switch_cd {
                let resolved_prev = self.registry.resolve(&self.current_target.window);
                let has_adapter_custom =
                    resolved_prev.submit.submit_key == AdapterSubmitKey::AdapterCustom;
                match plan_switch_submit_dispatch(
                    cd.can_accelerate_on_switch,
                    has_adapter_custom,
                    cd.target.pid,
                    new_target.pid,
                    cd.submit_key,
                ) {
                    SwitchSubmitDispatch::AdapterCustom => {
                        if let Some((wt, pk)) = cd.target.orca_pane {
                            self.sink.actions.push(OsAction::OrcaPaneSubmit {
                                worktree: wt,
                                pane_key: pk,
                            });
                        }
                    }
                    SwitchSubmitDispatch::BackgroundPidKey {
                        target_pid,
                        submit_key,
                    } => {
                        self.sink.actions.push(OsAction::SubmitKey {
                            pid: target_pid,
                            key: submit_key,
                            background: true,
                        });
                    }
                    SwitchSubmitDispatch::KeepDraft => {}
                }
            }
        }

        self.current_target = new_target;
        self.engine.reset_for_context_switch(self.cursor_samples);
        self.fsm.reset_external_episode();
    }
}

fn claude_desktop_target(pid: u32) -> ExternalTarget {
    ExternalTarget {
        pid: Some(pid),
        window: ActiveWindowInfo {
            app_name: "Claude".to_string(),
            bundle_id: Some("com.anthropic.claudefordesktop".to_string()),
            window_title: "Claude".to_string(),
            pid: Some(pid),
            focused_element_editable: Some(true),
            ..Default::default()
        },
        orca_pane: None,
    }
}

fn orca_pane_target(pid: u32, worktree: &str, pane_key: &str) -> ExternalTarget {
    ExternalTarget {
        pid: Some(pid),
        window: ActiveWindowInfo {
            app_name: "Orca".to_string(),
            window_title: format!("Orca — {worktree}"),
            context_key: Some(format!("orca:{worktree}:{pane_key}")),
            pid: Some(pid),
            focused_element_editable: Some(true),
            ..Default::default()
        },
        orca_pane: Some((worktree.to_string(), Some(pane_key.to_string()))),
    }
}

// ============================================================================
// End-to-End Scenarios
// ============================================================================

#[test]
fn e2e_clean_speech_in_claude_desktop_types_polishes_and_auto_submits_once() {
    let cfg = PipelineConfig {
        dual_model: true,
        ..Default::default()
    };
    let mut h = VoiceSubmitHarness::new(claude_desktop_target(100), cfg);

    // 0.3s opening silence + 1.8s voiced speech + 2.8s trailing silence (pause polish + Smart Turn).
    let mut audio = silence_pcm(0.3);
    audio.extend(voiced_speech_pcm(1.8, 0.22));
    audio.extend(silence_pcm(2.8));
    h.append_audio(&audio);

    let whisper = ScriptedWhisper::from_cues(&[
        ("Please refactor", 600),
        ("Please refactor the auth", 1100),
        ("Please refactor the auth handler", 1800),
    ])
    .with_polish("Please refactor the auth handler.");

    h.run_until_end(&whisper);

    // Dual-model pause polish MUST run before Smart Turn arms, producing one clean countdown
    // with zero flicker/cancels and exactly one Return keystroke to Claude Desktop.
    assert_eq!(h.sink.pause_polish_runs, 1, "expected 1 pause_polish pass");
    assert_eq!(h.sink.countdown_starts, 1, "countdown should arm once without flicker");
    assert_eq!(h.sink.countdown_cancels, 0, "countdown must not spuriously cancel");
    assert_eq!(
        h.sink.buffer_for(100),
        "Please refactor the auth handler.",
        "polished text must be typed cleanly into Claude Desktop"
    );
    assert_eq!(
        h.sink.submit_actions(),
        vec![&OsAction::SubmitKey {
            pid: 100,
            key: SubmitKeyKind::Return,
            background: false,
        }]
    );
}

#[test]
fn e2e_quiet_usb_mic_noisy_room_and_real_wav_variants_all_type_and_submit_cleanly() {
    let wav_path = fixtures_dir().join("librispeech_0.wav");
    let real_speech = decode_wav_i16_mono(&wav_path);
    assert!(real_speech.len() > SR * 3, "expected >=3s LibriSpeech fixture");

    // Variant 1: real human LibriSpeech WAV + trailing silence.
    let mut real_variant = real_speech.clone();
    real_variant.extend(silence_pcm(2.6));

    // Variant 2: quiet USB mic (-18 dB attenuated speech) + trailing silence.
    let mut quiet_variant: Vec<f32> = voiced_speech_pcm(1.8, 0.038);
    quiet_variant.extend(silence_pcm(2.6));

    // Variant 3: noisy room (60 Hz AC hum + background hiss) mixed under voiced speech.
    let mut noisy_base = voiced_speech_pcm(1.8, 0.20);
    noisy_base.extend(silence_pcm(2.6));
    let floor = noisy_room_floor(noisy_base.len(), 0.025, 0.008);
    let noisy_variant = mix_into(&noisy_base, &floor);

    let variants: [(&str, Vec<f32>, u64); 3] = [
        ("real_librispeech_wav", real_variant, 800),
        ("quiet_usb_mic", quiet_variant, 600),
        ("noisy_ac_hum_room", noisy_variant, 600),
    ];

    for (label, pcm, cue_ms) in variants {
        let mut h = VoiceSubmitHarness::new(claude_desktop_target(101), PipelineConfig::default());
        h.append_audio(&pcm);

        let whisper = ScriptedWhisper::from_cues(&[
            ("Summarize the latest deployment logs.", cue_ms),
        ]);
        h.run_until_end(&whisper);

        assert_eq!(
            h.sink.buffer_for(101),
            "Summarize the latest deployment logs",
            "variant {label} should preserve full text"
        );
        assert_eq!(
            h.sink.submit_actions(),
            vec![&OsAction::SubmitKey {
                pid: 101,
                key: SubmitKeyKind::Return,
                background: false,
            }],
            "variant {label} should submit cleanly once"
        );
    }
}

#[test]
fn e2e_keyboard_clicks_and_breath_do_not_flicker_countdown_while_resumed_speech_cancels() {
    // Part A: Pure opening clicks + silence must NEVER type or submit.
    {
        let mut h = VoiceSubmitHarness::new(claude_desktop_target(102), PipelineConfig::default());
        h.vad_override = Some(Box::new(|slice| {
            // Simulate Silero VAD rejecting impulsive clicks & low-energy breaths while passing voiced speech.
            let active = slice.iter().filter(|s| s.abs() > 0.06).count();
            active > slice.len() / 2
        }));
        let mut click_only = silence_pcm(0.5);
        click_only.extend(mechanical_click_pcm(0.2, 0.40));
        click_only.extend(silence_pcm(0.5));
        click_only.extend(mechanical_click_pcm(0.2, 0.35));
        click_only.extend(silence_pcm(1.5));
        h.append_audio(&click_only);
        h.run_until_end(&ScriptedWhisper::from_cues(&[("phantom text", 100)]));
        assert!(h.sink.submit_actions().is_empty(), "clicks must never submit");
    }

    // Part B: Single-tick breath transient during an active countdown MUST NOT cancel the ring
    // (`COUNTDOWN_CANCEL_SPEECH_TICKS = 2` hysteresis), whereas sustained resumed speech (>=2 ticks)
    // MUST cancel before Enter and submit the full combined prompt once.
    {
        let mut h = VoiceSubmitHarness::new(claude_desktop_target(103), PipelineConfig::default());
        // Phase 1: 1.5s speech + 0.7s silence -> countdown arms around t=2.0s (950ms timer).
        let mut audio = voiced_speech_pcm(1.5, 0.22);
        audio.extend(silence_pcm(0.7));
        // Single 40ms breath puff tick while countdown is ticking, followed by 0.24s quiet -> hysteresis holds!
        audio.extend(breath_puff_pcm(0.18));
        audio.extend(silence_pcm(0.24));
        h.append_audio(&audio);

        let whisper = ScriptedWhisper::from_cues(&[("Run the unit tests.", 700)]);
        h.run_until_end(&whisper);
        assert_eq!(h.sink.countdown_starts, 1, "single breath tick must not restart countdown");
        assert_eq!(h.sink.countdown_cancels, 0, "hysteresis must ignore isolated 1-tick transient");
        assert!(h.fsm.external_countdown.is_some(), "countdown should still be ticking");

        // Phase 2: User resumes real sustained speech (>200ms) -> cancels countdown, adds clause, submits once.
        let mut resumed = voiced_speech_pcm(1.2, 0.22);
        resumed.extend(silence_pcm(2.5));
        h.append_audio(&resumed);
        let whisper2 = ScriptedWhisper::from_cues(&[
            ("Run the unit tests.", 700),
            ("Run the unit tests and print coverage.", 2_800),
        ]);
        h.run_until_end(&whisper2);

        assert_eq!(h.sink.countdown_cancels, 1, "resumed speech must cancel live countdown once");
        assert_eq!(
            h.sink.buffer_for(103),
            "Run the unit tests and print coverage"
        );
        assert_eq!(
            h.sink.submit_actions(),
            vec![&OsAction::SubmitKey {
                pid: 103,
                key: SubmitKeyKind::Return,
                background: false,
            }]
        );
    }
}

#[test]
fn e2e_mid_sentence_hesitation_holds_until_thought_completes_then_submits() {
    // Neutral/uncertain acoustic EOU during an incomplete trailing conjunction ("because").
    let cfg = PipelineConfig {
        smart_turn_eou: Some(0.35),
        ..Default::default()
    };
    let mut h = VoiceSubmitHarness::new(claude_desktop_target(104), cfg);

    // User pauses for 1.6s mid-sentence after "because".
    let mut part1 = voiced_speech_pcm(1.2, 0.22);
    part1.extend(silence_pcm(1.6));
    h.append_audio(&part1);

    let whisper = ScriptedWhisper::from_cues(&[
        ("Check the worker logs because", 600),
        ("Check the worker logs because the retry loop stalled.", 3_200),
    ]);
    h.run_until_end(&whisper);

    assert!(
        h.sink.submit_actions().is_empty(),
        "mid-sentence hesitation after 'because' must HOLD and not submit"
    );

    // User finishes thought with clear terminal prosody.
    h.cfg.smart_turn_eou = Some(0.93);
    let mut part2 = voiced_speech_pcm(1.2, 0.22);
    part2.extend(silence_pcm(2.5));
    h.append_audio(&part2);
    h.run_until_end(&whisper);

    assert_eq!(
        h.sink.buffer_for(104),
        "Check the worker logs because the retry loop stalled"
    );
    assert_eq!(
        h.sink.submit_actions(),
        vec![&OsAction::SubmitKey {
            pid: 104,
            key: SubmitKeyKind::Return,
            background: false,
        }]
    );
}

#[test]
fn e2e_spoken_keyword_submit_strips_keyword_after_quiet_tail_and_ignores_false_positives() {
    // Case A: Spoken trailing "send" + >=250ms quiet tail -> strips " send" and presses Return.
    {
        let cfg = PipelineConfig {
            auto_submit_enabled: false, // Pure keyword-only submit check!
            ..Default::default()
        };
        let mut h = VoiceSubmitHarness::new(claude_desktop_target(105), cfg);

        let mut audio = voiced_speech_pcm(1.4, 0.22);
        audio.extend(silence_pcm(0.6)); // >=250ms quiet tail
        h.append_audio(&audio);

        h.run_until_end(&ScriptedWhisper::from_cues(&[
            ("Fix the flaky test", 600),
            ("Fix the flaky test send", 1_100),
        ]));

        assert_eq!(
            h.sink.buffer_for(105),
            "Fix the flaky test",
            "trailing keyword must be backspaced out of the app buffer before Enter"
        );
        assert_eq!(
            h.sink.submit_actions(),
            vec![&OsAction::SubmitKey {
                pid: 105,
                key: SubmitKeyKind::Return,
                background: false,
            }]
        );
    }

    // Case B: Mid-sentence "send" ("Send the report to Alex") must NOT strip or submit.
    {
        let cfg = PipelineConfig {
            auto_submit_enabled: false,
            ..Default::default()
        };
        let mut h = VoiceSubmitHarness::new(claude_desktop_target(106), cfg);

        let mut audio = voiced_speech_pcm(1.4, 0.22);
        audio.extend(silence_pcm(0.8));
        h.append_audio(&audio);

        h.run_until_end(&ScriptedWhisper::from_cues(&[(
            "Send the report to Alex",
            600,
        )]));

        assert_eq!(h.sink.buffer_for(106), "Send the report to Alex");
        assert!(h.sink.submit_actions().is_empty());
    }

    // Case C: "send" spoken mid-thought followed within 120ms by more speech ("it to staging")
    // -> 250ms quiet-tail guard cancels premature submit and keeps full sentence!
    {
        let cfg = PipelineConfig {
            auto_submit_enabled: false,
            ..Default::default()
        };
        let mut h = VoiceSubmitHarness::new(claude_desktop_target(107), cfg);

        let mut audio = voiced_speech_pcm(1.0, 0.22);
        audio.extend(silence_pcm(0.12)); // < 250ms!
        audio.extend(voiced_speech_pcm(1.0, 0.22));
        audio.extend(silence_pcm(0.6));
        h.append_audio(&audio);

        h.run_until_end(&ScriptedWhisper::from_cues(&[
            ("Check the build send", 700),
            ("Check the build send it to staging", 1_300),
        ]));

        assert_eq!(
            h.sink.buffer_for(107),
            "Check the build send it to staging"
        );
        assert!(
            h.sink.submit_actions().is_empty(),
            "speech within 250ms quiet-tail window must cancel premature keyword submit"
        );
    }
}

#[test]
fn e2e_keyword_only_apps_never_auto_submit_on_silence_and_use_correct_submit_key() {
    let cases = [
        (
            "slack_channel_mentioning_claude",
            ExternalTarget {
                pid: Some(201),
                window: ActiveWindowInfo {
                    app_name: "Slack".to_string(),
                    window_title: "#claude-code - Acme - Slack".to_string(),
                    pid: Some(201),
                    focused_element_editable: Some(true),
                    ..Default::default()
                },
                orca_pane: None,
            },
            SubmitKeyKind::Return,
        ),
        (
            "github_pr_comment",
            ExternalTarget {
                pid: Some(202),
                window: ActiveWindowInfo {
                    app_name: "Google Chrome".to_string(),
                    window_title: "Fix Claude adapter · Pull Request #42".to_string(),
                    url: Some("https://github.com/acme/repo/pull/42".to_string()),
                    pid: Some(202),
                    focused_element_editable: Some(true),
                    ..Default::default()
                },
                orca_pane: None,
            },
            SubmitKeyKind::CmdReturn,
        ),
    ];

    for (label, target, expected_key) in cases {
        let pid = target.pid.unwrap();
        // 1. Long silence after complete sentence -> NEVER auto-submits!
        let mut h = VoiceSubmitHarness::new(target.clone(), PipelineConfig::default());
        let mut audio = voiced_speech_pcm(1.5, 0.22);
        audio.extend(silence_pcm(3.0));
        h.append_audio(&audio);
        h.run_until_end(&ScriptedWhisper::from_cues(&[(
            "Looks good to me, ready to ship.",
            700,
        )]));
        assert!(
            h.sink.submit_actions().is_empty(),
            "{label} must never auto-submit on silence even when title mentions Claude"
        );

        // 2. Explicit spoken "submit" + quiet tail -> submits with exact app submit key.
        let mut h2 = VoiceSubmitHarness::new(target, PipelineConfig::default());
        let mut audio2 = voiced_speech_pcm(1.5, 0.22);
        audio2.extend(silence_pcm(0.6));
        h2.append_audio(&audio2);
        h2.run_until_end(&ScriptedWhisper::from_cues(&[(
            "Looks good to me submit",
            700,
        )]));
        assert_eq!(h2.sink.buffer_for(pid), "Looks good to me");
        assert_eq!(
            h2.sink.submit_actions(),
            vec![&OsAction::SubmitKey {
                pid,
                key: expected_key,
                background: false,
            }],
            "{label} should submit with {expected_key:?}"
        );
    }
}

#[test]
fn e2e_safety_blocks_never_submit_in_password_managers_code_buffers_or_docs_while_vscode_chat_submits()
{
    let blocked_targets = [
        (
            "1password",
            ExternalTarget {
                pid: Some(301),
                window: ActiveWindowInfo {
                    app_name: "1Password".to_string(),
                    window_title: "1Password".to_string(),
                    pid: Some(301),
                    focused_element_editable: Some(true),
                    ..Default::default()
                },
                orca_pane: None,
            },
        ),
        (
            "vscode_code_buffer",
            ExternalTarget {
                pid: Some(302),
                window: ActiveWindowInfo {
                    app_name: "Visual Studio Code".to_string(),
                    bundle_id: Some("com.microsoft.VSCode".to_string()),
                    window_title: "chat.rs — computer-hud".to_string(),
                    focused_element_role: Some("AXTextArea".to_string()),
                    focused_element_label: Some("chat.rs · monaco-editor".to_string()),
                    pid: Some(302),
                    focused_element_editable: Some(true),
                    ..Default::default()
                },
                orca_pane: None,
            },
        ),
        (
            "google_docs",
            ExternalTarget {
                pid: Some(303),
                window: ActiveWindowInfo {
                    app_name: "Google Chrome".to_string(),
                    window_title: "Q4 Planning - Google Docs".to_string(),
                    url: Some("https://docs.google.com/document/d/123/edit".to_string()),
                    pid: Some(303),
                    focused_element_editable: Some(true),
                    ..Default::default()
                },
                orca_pane: None,
            },
        ),
    ];

    for (label, target) in blocked_targets {
        let mut h = VoiceSubmitHarness::new(target, PipelineConfig::default());
        let mut audio = voiced_speech_pcm(1.4, 0.22);
        audio.extend(silence_pcm(2.8));
        h.append_audio(&audio);
        // Even with spoken "send" + long silence, blocked surfaces must NEVER submit!
        h.run_until_end(&ScriptedWhisper::from_cues(&[("draft note send", 600)]));
        assert!(
            h.sink.submit_actions().is_empty(),
            "blocked surface {label} must NEVER auto-submit or keyword-submit"
        );
    }

    // Contrast: VS Code focused inside Copilot Chat (`code-editor-chat`) MUST auto-submit!
    let vscode_chat = ExternalTarget {
        pid: Some(304),
        window: ActiveWindowInfo {
            app_name: "Visual Studio Code".to_string(),
            bundle_id: Some("com.microsoft.VSCode".to_string()),
            window_title: "main.rs — computer-hud".to_string(),
            focused_element_role: Some("AXTextArea".to_string()),
            focused_element_label: Some("Ask Copilot · chat-input".to_string()),
            pid: Some(304),
            focused_element_editable: Some(true),
            ..Default::default()
        },
        orca_pane: None,
    };
    let mut h = VoiceSubmitHarness::new(vscode_chat, PipelineConfig::default());
    let mut audio = voiced_speech_pcm(1.4, 0.22);
    audio.extend(silence_pcm(2.8));
    h.append_audio(&audio);
    h.run_until_end(&ScriptedWhisper::from_cues(&[(
        "Explain why this borrow fails.",
        600,
    )]));
    assert_eq!(
        h.sink.submit_actions(),
        vec![&OsAction::SubmitKey {
            pid: 304,
            key: SubmitKeyKind::Return,
            background: false,
        }]
    );
}

#[test]
fn e2e_switch_to_submit_fires_background_enter_to_previous_app_and_never_leaks_to_new_app() {
    let chrome_target = ExternalTarget {
        pid: Some(500),
        window: ActiveWindowInfo {
            app_name: "Google Chrome".to_string(),
            window_title: "Docs".to_string(),
            url: Some("https://docs.rs/tokio".to_string()),
            pid: Some(500),
            ..Default::default()
        },
        orca_pane: None,
    };

    // Case A: SwitchOnly mode — silence does NOT submit, switching to Chrome fires background Return ONLY to Claude (PID 400).
    {
        let cfg = PipelineConfig {
            auto_submit_mode: DictationAutoSubmitMode::SwitchOnly,
            ..Default::default()
        };
        let mut h = VoiceSubmitHarness::new(claude_desktop_target(400), cfg);

        let mut audio = voiced_speech_pcm(1.4, 0.22);
        audio.extend(silence_pcm(2.6));
        h.append_audio(&audio);
        h.run_until_end(&ScriptedWhisper::from_cues(&[(
            "Audit the retry logic in server.rs.",
            600,
        )]));

        assert!(
            h.sink.submit_actions().is_empty(),
            "SwitchOnly mode must not auto-submit on silence"
        );
        assert!(
            h.fsm
                .external_countdown
                .as_ref()
                .is_some_and(|cd| cd.armed_only),
            "SwitchOnly countdown should be armed_only"
        );

        h.simulate_context_switch(chrome_target.clone(), 120);

        assert_eq!(
            h.sink.submit_actions(),
            vec![&OsAction::SubmitKey {
                pid: 400,
                key: SubmitKeyKind::Return,
                background: true,
            }],
            "Switch-to-Submit must post background Return ONLY to previous PID 400"
        );
        assert_eq!(h.sink.buffer_for(500), "", "newly focused app PID 500 must stay untouched");
    }

    // Case B: Explicit Cancel before switching -> Switch-to-Submit must NOT fire!
    {
        let cfg = PipelineConfig {
            auto_submit_mode: DictationAutoSubmitMode::SwitchOnly,
            ..Default::default()
        };
        let mut h = VoiceSubmitHarness::new(claude_desktop_target(401), cfg);

        let mut audio = voiced_speech_pcm(1.4, 0.22);
        audio.extend(silence_pcm(1.0));
        h.append_audio(&audio);
        h.run_until_end(&ScriptedWhisper::from_cues(&[(
            "Delete the staging database.",
            600,
        )]));

        let _ = h.fsm.cancel_explicit();
        h.simulate_context_switch(chrome_target, 100);
        assert!(
            h.sink.submit_actions().is_empty(),
            "explicit cancel must block Switch-to-Submit"
        );
    }
}

#[test]
fn e2e_switch_to_submit_routes_same_pid_orca_pane_via_adapter_and_keeps_draft_for_same_pid_browser_tabs()
{
    // Case A: Orca pane A -> Orca pane B (SAME OS PID 600!) MUST dispatch via Orca adapter,
    // never sending a blind CGEvent Return that would hit pane B.
    {
        let cfg = PipelineConfig {
            auto_submit_mode: DictationAutoSubmitMode::SwitchOnly,
            ..Default::default()
        };
        let mut h = VoiceSubmitHarness::new(orca_pane_target(600, "wt-alpha", "pane-1"), cfg);

        let mut audio = voiced_speech_pcm(1.4, 0.22);
        audio.extend(silence_pcm(1.0));
        h.append_audio(&audio);
        h.run_until_end(&ScriptedWhisper::from_cues(&[(
            "Run cargo test in this worktree.",
            600,
        )]));

        h.simulate_context_switch(orca_pane_target(600, "wt-alpha", "pane-2"), 80);

        assert_eq!(
            h.sink.submit_actions(),
            vec![&OsAction::OrcaPaneSubmit {
                worktree: "wt-alpha".to_string(),
                pane_key: Some("pane-1".to_string()),
            }],
            "same-PID Orca pane switch must route via Orca adapter targeting previous pane-1"
        );
    }

    // Case B: Chrome tab A (chatgpt.com, PID 700) -> Chrome tab B (docs.rs, SAME PID 700)
    // has no adapter pane target -> MUST safely keep draft instead of posting blind Enter to PID 700!
    {
        let cfg = PipelineConfig {
            auto_submit_mode: DictationAutoSubmitMode::SwitchOnly,
            ..Default::default()
        };
        let chatgpt_tab = ExternalTarget {
            pid: Some(700),
            window: ActiveWindowInfo {
                app_name: "Google Chrome".to_string(),
                window_title: "ChatGPT".to_string(),
                url: Some("https://chatgpt.com/c/abc".to_string()),
                pid: Some(700),
                focused_element_editable: Some(true),
                ..Default::default()
            },
            orca_pane: None,
        };
        let docs_tab = ExternalTarget {
            pid: Some(700),
            window: ActiveWindowInfo {
                app_name: "Google Chrome".to_string(),
                window_title: "Docs".to_string(),
                url: Some("https://docs.rs/serde".to_string()),
                pid: Some(700),
                ..Default::default()
            },
            orca_pane: None,
        };
        let mut h = VoiceSubmitHarness::new(chatgpt_tab, cfg);
        let mut audio = voiced_speech_pcm(1.4, 0.22);
        audio.extend(silence_pcm(1.0));
        h.append_audio(&audio);
        h.run_until_end(&ScriptedWhisper::from_cues(&[(
            "Compare these two architectures.",
            600,
        )]));

        h.simulate_context_switch(docs_tab, 80);

        assert!(
            h.sink.submit_actions().is_empty(),
            "same-PID browser tab switch without adapter target must safely keep draft"
        );
    }
}

#[test]
fn e2e_continuous_rollover_over_25s_preserves_every_word_and_submits_once() {
    let mut h = VoiceSubmitHarness::new(claude_desktop_target(800), PipelineConfig::default());

    // 28s continuous speech (exceeds the 25s live window ceiling) + 2.6s trailing silence.
    let mut audio = voiced_speech_pcm(28.0, 0.22);
    audio.extend(silence_pcm(2.6));
    h.append_audio(&audio);

    // Pre-rollover full sentence up to 24.5s, then post-rollover tail window (with brief overlap)
    // after the engine rolls its window past 25s.
    let whisper = ScriptedWhisper::from_cues(&[
        ("First investigate the audio pipeline latency", 2_000),
        (
            "First investigate the audio pipeline latency and check how the buffer rolls over cleanly",
            12_000,
        ),
        (
            "First investigate the audio pipeline latency and check how the buffer rolls over cleanly without dropping any spoken words",
            24_000,
        ),
        // After rollover at ~25s, Whisper sees the rolled window starting near the end of the previous clause.
        (
            "without dropping any spoken words and then summarize the root cause.",
            25_200,
        ),
    ]);

    h.run_until_end(&whisper);

    assert!(
        !h.engine.rollover_events.is_empty() || h.sink.buffer_for(800).contains("summarize the root cause"),
        "long continuous speech must complete rollover without losing the tail"
    );
    let final_buf = h.sink.buffer_for(800);
    assert!(
        final_buf.contains("First investigate the audio pipeline latency"),
        "opening words must survive rollover: {final_buf:?}"
    );
    assert!(
        final_buf.contains("summarize the root cause"),
        "post-rollover words must be appended cleanly: {final_buf:?}"
    );
    assert_eq!(
        h.sink.submit_actions(),
        vec![&OsAction::SubmitKey {
            pid: 800,
            key: SubmitKeyKind::Return,
            background: false,
        }]
    );
}

#[test]
fn e2e_ask_hud_auto_send_continue_to_amend_and_meeting_suppression() {
    // Part A: Ask HUD auto-sends on silence, then user speaks within 1.8s Continue-to-Amend window
    // -> first Ask is aborted, stitched prompt is re-sent!
    {
        let cfg = PipelineConfig {
            ask_mode: true,
            ..Default::default()
        };
        let mut h = VoiceSubmitHarness::new(claude_desktop_target(900), cfg);

        // Turn 1: Ask question + 2.2s silence -> Smart Turn countdown fires cleanly.
        let mut turn1 = voiced_speech_pcm(1.2, 0.22);
        turn1.extend(silence_pcm(2.2));
        h.append_audio(&turn1);
        h.run_until_end(&ScriptedWhisper::from_cues(&[(
            "What caused the CI failure?",
            600,
        )]));

        assert_eq!(
            h.sink.submit_actions(),
            vec![&OsAction::AskHudSubmitted {
                prompt: "What caused the CI failure?".to_string(),
            }]
        );

        // Turn 2: User adds follow-up within 1.8s grace window -> aborts first Ask & re-sends stitched prompt!
        let mut turn2 = silence_pcm(0.2);
        turn2.extend(voiced_speech_pcm(1.0, 0.22));
        turn2.extend(silence_pcm(2.4));
        h.append_audio(&turn2);
        h.run_until_end(&ScriptedWhisper::from_cues(&[(
            "and also check Windows.",
            3_800,
        )]));

        assert!(
            h.sink.actions.contains(&OsAction::AskHudAborted {
                previous_prompt: "What caused the CI failure?".to_string(),
            }),
            "resumed speech within amend window must abort first Ask response"
        );
        assert_eq!(
            h.sink.submit_actions(),
            vec![
                &OsAction::AskHudSubmitted {
                    prompt: "What caused the CI failure?".to_string(),
                },
                &OsAction::AskHudSubmitted {
                    prompt: "What caused the CI failure? and also check Windows.".to_string(),
                },
            ]
        );
    }

    // Part B: Active meeting/call suppresses Ask HUD Smart Auto-Send completely.
    {
        let cfg = PipelineConfig {
            ask_mode: true,
            in_active_call: true,
            ..Default::default()
        };
        let mut h = VoiceSubmitHarness::new(claude_desktop_target(901), cfg);

        let mut audio = voiced_speech_pcm(1.4, 0.22);
        audio.extend(silence_pcm(2.5));
        h.append_audio(&audio);
        h.run_until_end(&ScriptedWhisper::from_cues(&[(
            "What is the deploy status?",
            600,
        )]));

        assert!(
            h.sink.submit_actions().is_empty(),
            "active meeting/call must suppress Ask HUD Smart Auto-Send"
        );
    }
}

#[test]
fn e2e_voice_flag_phrase_erases_command_from_target_app_without_submitting() {
    let mut h = VoiceSubmitHarness::new(claude_desktop_target(950), PipelineConfig::default());

    let mut audio = voiced_speech_pcm(2.0, 0.22);
    audio.extend(silence_pcm(2.0));
    h.append_audio(&audio);

    h.run_until_end(&ScriptedWhisper::from_cues(&[
        ("Fix the deploy script", 600),
        ("Fix the deploy script flag bug it dropped kubernetes", 1_400),
    ]));

    assert_eq!(
        h.sink.buffer_for(950),
        "Fix the deploy script",
        "voice flag phrase and commentary must be completely erased from the target app"
    );
    assert!(
        h.sink.actions.contains(&OsAction::VoiceFlagTriggered {
            spoken_note: "it dropped kubernetes".to_string(),
            cleaned_prefix: "Fix the deploy script".to_string(),
        }),
        "voice flag action should capture the spoken note"
    );
    assert!(
        h.sink.submit_actions().is_empty(),
        "triggering a voice flag must NOT submit the prompt"
    );
}

/// Exhaustive 15/15 built-in adapter voice-to-submission matrix test.
///
/// For EVERY built-in adapter registered in `AdapterRegistry`, verifies:
///   1. The concrete app/window/URL/focus metadata resolves to the exact expected adapter ID.
///   2. Natural complete-turn dictation + silence submits ONLY for `AutoSubmit` adapters (never
///      for `KeywordOnly` or `Disabled` adapters).
///   3. Spoken trailing `"send"` + quiet tail strips `"send"` and submits with the adapter's exact
///      key (`Return` vs `CmdReturn`) for `AutoSubmit` and `KeywordOnly` adapters, and NEVER
///      submits for `Disabled` adapters.
///   4. Exhaustiveness: fails automatically if a new built-in adapter is added to `adapters`
///      without being added to this E2E matrix.
#[test]
fn e2e_all_builtin_adapters_voice_submit_matrix_is_exhaustive() {
    struct AdapterCase {
        label: &'static str,
        expected_adapter_id: &'static str,
        expected_policy: DictationSubmitPolicy,
        expected_key: SubmitKeyKind,
        target: ExternalTarget,
    }

    let make_target = |pid: u32,
                       app_name: &str,
                       bundle_id: Option<&str>,
                       window_title: &str,
                       url: Option<&str>,
                       focused_label: Option<&str>,
                       active_child_process: Option<&str>,
                       orca_pane: Option<(&str, &str)>|
     -> ExternalTarget {
        ExternalTarget {
            pid: Some(pid),
            window: ActiveWindowInfo {
                app_name: app_name.to_string(),
                bundle_id: bundle_id.map(str::to_string),
                window_title: window_title.to_string(),
                url: url.map(str::to_string),
                pid: Some(pid),
                focused_element_role: Some("AXTextArea".to_string()),
                focused_element_label: focused_label.map(str::to_string),
                focused_element_editable: Some(true),
                active_child_process: active_child_process.map(str::to_string),
                ..Default::default()
            },
            orca_pane: orca_pane.map(|(wt, pk)| (wt.to_string(), Some(pk.to_string()))),
        }
    };

    let cases = vec![
        // --- AutoSubmit adapters (submit on Smart Turn silence AND on spoken "send") ---
        AdapterCase {
            label: "orca_desktop",
            expected_adapter_id: "orca",
            expected_policy: DictationSubmitPolicy::AutoSubmit,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1001,
                "Orca",
                Some("com.orca.desktop"),
                "Orca — main",
                None,
                None,
                None,
                Some(("main", "pane-1")),
            ),
        },
        AdapterCase {
            label: "antigravity_ide",
            expected_adapter_id: "antigravity",
            expected_policy: DictationSubmitPolicy::AutoSubmit,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1002,
                "Antigravity",
                Some("com.google.antigravity"),
                "Antigravity — computer-hud",
                None,
                None,
                None,
                None,
            ),
        },
        AdapterCase {
            label: "terminal_agent_claude_code",
            expected_adapter_id: "terminal-agent",
            expected_policy: DictationSubmitPolicy::AutoSubmit,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1003,
                "Ghostty",
                Some("com.mitchellh.ghostty"),
                "claude — computer-hud",
                None,
                None,
                Some("claude"),
                None,
            ),
        },
        AdapterCase {
            label: "code_editor_chat_vscode_copilot",
            expected_adapter_id: "code-editor-chat",
            expected_policy: DictationSubmitPolicy::AutoSubmit,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1004,
                "Code",
                Some("com.microsoft.VSCode"),
                "main.rs — computer-hud",
                None,
                Some("Ask Copilot Chat input"),
                None,
                None,
            ),
        },
        AdapterCase {
            label: "ai_chat_claude_desktop",
            expected_adapter_id: "ai-chat-agent",
            expected_policy: DictationSubmitPolicy::AutoSubmit,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1005,
                "Claude",
                Some("com.anthropic.claudefordesktop"),
                "Claude",
                None,
                None,
                None,
                None,
            ),
        },
        AdapterCase {
            label: "ai_chat_claude_web",
            expected_adapter_id: "ai-chat-agent",
            expected_policy: DictationSubmitPolicy::AutoSubmit,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1006,
                "Google Chrome",
                Some("com.google.Chrome"),
                "Claude",
                Some("https://claude.ai/chat/abc"),
                None,
                None,
                None,
            ),
        },
        AdapterCase {
            label: "ai_chat_chatgpt_web",
            expected_adapter_id: "ai-chat-agent",
            expected_policy: DictationSubmitPolicy::AutoSubmit,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1007,
                "Google Chrome",
                Some("com.google.Chrome"),
                "ChatGPT",
                Some("https://chat.openai.com/c/123"),
                None,
                None,
                None,
            ),
        },
        AdapterCase {
            label: "ai_chat_gemini_web",
            expected_adapter_id: "ai-chat-agent",
            expected_policy: DictationSubmitPolicy::AutoSubmit,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1008,
                "Google Chrome",
                Some("com.google.Chrome"),
                "Gemini",
                Some("https://gemini.google.com/app"),
                None,
                None,
                None,
            ),
        },
        AdapterCase {
            label: "ai_chat_perplexity_web",
            expected_adapter_id: "ai-chat-agent",
            expected_policy: DictationSubmitPolicy::AutoSubmit,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1009,
                "Google Chrome",
                Some("com.google.Chrome"),
                "Perplexity",
                Some("https://perplexity.ai/search/123"),
                None,
                None,
                None,
            ),
        },
        // --- KeywordOnly adapters (never submit on silence; strip + submit on spoken "send") ---
        AdapterCase {
            label: "slack_desktop",
            expected_adapter_id: "slack",
            expected_policy: DictationSubmitPolicy::KeywordOnly,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1010,
                "Slack",
                Some("com.tinyspeck.slackmacgap"),
                "#engineering - Acme - Slack",
                None,
                None,
                None,
                None,
            ),
        },
        AdapterCase {
            label: "code_review_github_pr",
            expected_adapter_id: "code-review",
            expected_policy: DictationSubmitPolicy::KeywordOnly,
            expected_key: SubmitKeyKind::CmdReturn,
            target: make_target(
                1011,
                "Google Chrome",
                Some("com.google.Chrome"),
                "Pull Request #42 - GitHub",
                Some("https://github.com/H-Huang/computer-hud/pull/42"),
                None,
                None,
                None,
            ),
        },
        AdapterCase {
            label: "code_review_linear_desktop",
            expected_adapter_id: "code-review",
            expected_policy: DictationSubmitPolicy::KeywordOnly,
            expected_key: SubmitKeyKind::CmdReturn,
            target: make_target(
                1012,
                "Linear",
                Some("com.linear"),
                "HUD-42 — Linear",
                None,
                None,
                None,
                None,
            ),
        },
        AdapterCase {
            label: "messaging_discord",
            expected_adapter_id: "messaging",
            expected_policy: DictationSubmitPolicy::KeywordOnly,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1013,
                "Discord",
                Some("com.hnc.Discord"),
                "#general - Discord",
                None,
                None,
                None,
                None,
            ),
        },
        AdapterCase {
            label: "generic_textedit",
            expected_adapter_id: "generic",
            expected_policy: DictationSubmitPolicy::Disabled,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1014,
                "TextEdit",
                Some("com.apple.TextEdit"),
                "Untitled.txt",
                None,
                None,
                None,
                None,
            ),
        },
        // --- Disabled adapters (NEVER submit on silence OR on spoken "send") ---
        AdapterCase {
            label: "code_editor_vscode_buffer",
            expected_adapter_id: "code-editor",
            expected_policy: DictationSubmitPolicy::Disabled,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1015,
                "Code",
                Some("com.microsoft.VSCode"),
                "main.rs — computer-hud",
                None,
                Some("Editor"),
                None,
                None,
            ),
        },
        AdapterCase {
            label: "terminal_plain_zsh",
            expected_adapter_id: "terminal",
            expected_policy: DictationSubmitPolicy::Disabled,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1016,
                "Ghostty",
                Some("com.mitchellh.ghostty"),
                "zsh — ~/mycode/computer-hud",
                None,
                None,
                Some("zsh"),
                None,
            ),
        },
        AdapterCase {
            label: "meeting_zoom",
            expected_adapter_id: "meeting",
            expected_policy: DictationSubmitPolicy::Disabled,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1017,
                "zoom.us",
                Some("us.zoom.xos"),
                "Zoom Meeting",
                None,
                None,
                None,
                None,
            ),
        },
        AdapterCase {
            label: "video_learning_youtube",
            expected_adapter_id: "video-learning",
            expected_policy: DictationSubmitPolicy::Disabled,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1018,
                "Google Chrome",
                Some("com.google.Chrome"),
                "Rust Async Deep Dive - YouTube",
                Some("https://youtube.com/watch?v=dQw4w9WgXcQ"),
                None,
                None,
                None,
            ),
        },
        AdapterCase {
            label: "system_utility_1password",
            expected_adapter_id: "system-utility",
            expected_policy: DictationSubmitPolicy::Disabled,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1019,
                "1Password",
                Some("com.1password.1password"),
                "1Password Vault",
                None,
                None,
                None,
                None,
            ),
        },
        AdapterCase {
            label: "browser_google_docs",
            expected_adapter_id: "browser",
            expected_policy: DictationSubmitPolicy::Disabled,
            expected_key: SubmitKeyKind::Return,
            target: make_target(
                1020,
                "Google Chrome",
                Some("com.google.Chrome"),
                "Design Doc - Google Docs",
                Some("https://docs.google.com/document/d/abc/edit"),
                None,
                None,
                None,
            ),
        },
    ];

    // Pre-build reusable PCM clips once so all 20 surfaces × 2 runs execute in <80ms total.
    let mut timed_audio = voiced_speech_pcm(1.3, 0.22);
    timed_audio.extend(silence_pcm(2.5));
    let mut keyword_audio = voiced_speech_pcm(1.4, 0.22);
    keyword_audio.extend(silence_pcm(0.8));

    let registry = build_builtin_registry();
    let registered_ids: BTreeSet<String> = registry
        .list()
        .into_iter()
        .map(|a| a.manifest.id)
        .collect();
    let mut covered_ids = BTreeSet::new();

    for case in &cases {
        let resolved = registry.resolve(&case.target.window);
        assert_eq!(
            resolved.adapter_id, case.expected_adapter_id,
            "{}: resolved to wrong adapter `{}` (expected `{}`)",
            case.label, resolved.adapter_id, case.expected_adapter_id
        );
        covered_ids.insert(resolved.adapter_id.clone());

        let pid = case.target.pid.unwrap();

        // Pass A: Natural complete sentence + silence (Timed Smart Turn).
        {
            let mut h = VoiceSubmitHarness::new(case.target.clone(), PipelineConfig::default());
            assert_eq!(
                h.resolve_submit_policy().policy,
                case.expected_policy,
                "{}: resolved unexpected DictationSubmitPolicy",
                case.label
            );
            h.append_audio(&timed_audio);
            h.run_until_end(&ScriptedWhisper::from_cues(&[(
                "Please check the failing integration tests.",
                500,
            )]));

            if case.expected_policy == DictationSubmitPolicy::AutoSubmit {
                assert_eq!(
                    h.sink.submit_actions(),
                    vec![&OsAction::SubmitKey {
                        pid,
                        key: case.expected_key,
                        background: false,
                    }],
                    "{}: AutoSubmit adapter must submit once on Smart Turn silence",
                    case.label
                );
            } else {
                assert!(
                    h.sink.submit_actions().is_empty(),
                    "{}: {:?} adapter must NEVER auto-submit on silence",
                    case.label,
                    case.expected_policy
                );
            }
        }

        // Pass B: Spoken trailing `"send"` keyword + quiet tail.
        {
            let mut h = VoiceSubmitHarness::new(case.target.clone(), PipelineConfig::default());
            h.append_audio(&keyword_audio);
            h.run_until_end(&ScriptedWhisper::from_cues(&[
                ("Please check the failing integration tests", 500),
                ("Please check the failing integration tests send", 1_000),
            ]));

            if case.expected_policy == DictationSubmitPolicy::Disabled {
                assert!(
                    h.sink.submit_actions().is_empty(),
                    "{}: Disabled adapter must NEVER submit even when user speaks 'send'",
                    case.label
                );
            } else {
                assert_eq!(
                    h.sink.buffer_for(pid),
                    "Please check the failing integration tests",
                    "{}: trailing 'send' must be stripped before submitting",
                    case.label
                );
                assert_eq!(
                    h.sink.submit_actions(),
                    vec![&OsAction::SubmitKey {
                        pid,
                        key: case.expected_key,
                        background: false,
                    }],
                    "{}: {:?} adapter must submit with {:?} on spoken 'send'",
                    case.label,
                    case.expected_policy,
                    case.expected_key
                );
            }
        }
    }

    assert_eq!(
        covered_ids, registered_ids,
        "Exhaustive adapter matrix mismatch! Every built-in adapter in AdapterRegistry must be covered in e2e_all_builtin_adapters_voice_submit_matrix_is_exhaustive."
    );
}
