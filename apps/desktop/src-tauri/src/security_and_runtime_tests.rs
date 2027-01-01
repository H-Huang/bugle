//! Security, privacy, data-safety, Owner Voiceprint, Always-On Voice, and
//! Tier-2 ToolProcessSupervisor backend tests against an isolated `AppState`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use call_core::SpeakerClusterer;
use chrono::Utc;
use context_engine::{ContextStore, RecentWindowBuffer, SentContextTracker};
use dictation_core::voiceprint::{OwnerVerifyOutcome, SpeakerEmbedder};
use parking_lot::{Mutex, RwLock};
use perception::{
    AudioRecorderHandle, HybridSpeakerEmbedder, SystemAudioHandle, VoiceDatasetStore,
    VoiceprintStore,
};
use shared_types::{
    ActiveWindowInfo, AlwaysOnVoiceScope, AppSettings, ContextSnapshot, HudCard, HudCardStatus,
    HudEvent, PrivacyConfig,
};
use tokio::sync::broadcast;

use crate::always_on_voice::{
    evaluate_always_on_voice_eligibility, release_auto_armed_live_dictation_for_prompt_bar,
    should_defer_mic_during_onboarding, should_keep_mic_vad_open, AlwaysOnEligibilityInput,
    DEFAULT_ALWAYS_ON_AFK_DISARM_SECS,
};
use crate::owner_voice::{
    build_owner_voiceprint_status, refresh_owner_voiceprint_cache, select_active_rival_centroids,
    slice_owner_verify_probe, verify_owner_pcm, verify_owner_pcm_with_min_voiced,
};
use crate::{
    check_target_window_privacy_blocked, scrub_window_if_redacted, AppState, LiveDictationSession,
    ToolOverrides,
};

struct TempTestDir(PathBuf);

impl TempTestDir {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create isolated temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Builds a fully isolated `AppState` rooted strictly inside `tmp_dir` with zero
/// real user home-directory I/O and zero hardware microphone/screen capture.
fn make_isolated_test_app_state(tmp_dir: &Path) -> AppState {
    let db_path = tmp_dir.join("dashcam").join("dashcam.sqlite3");
    let frames_dir = tmp_dir.join("dashcam").join("frames");
    let latest_json = tmp_dir.join("dashcam").join("latest.json");
    let store = Arc::new(
        ContextStore::open_persistent(db_path, frames_dir, latest_json)
            .expect("open isolated sqlite ContextStore"),
    );
    let voice_dataset = Arc::new(VoiceDatasetStore::new(tmp_dir.join("voice-dataset")));
    let voiceprints = Arc::new(VoiceprintStore::new(tmp_dir));
    let call_embedder = Arc::new(HybridSpeakerEmbedder::acoustic_only());
    let initial_diarizer = SpeakerClusterer::new(
        call_embedder.backend_id(),
        call_embedder.default_threshold(),
        8,
    );
    let (events_tx, _) = broadcast::channel::<HudEvent>(64);
    let (activity_log_tx, _activity_rx) = std::sync::mpsc::channel();
    let adapter_registry = Arc::new(hud_sdk::AdapterRegistry::new(tmp_dir.join("adapters")));

    AppState {
        settings: Arc::new(RwLock::new(AppSettings::default())),
        store,
        capture_single_flight: Arc::new(crate::prompt_routing::CaptureSingleFlight::default()),
        attention_queue: Arc::new(RwLock::new(shared_types::AttentionQueueState::new())),
        thread_watches: Arc::new(crate::attention::ThreadWatchManager::new()),
        work_context: Arc::new(crate::work_context::WorkContextRuntime::new()),
        voice_dataset,
        user_profile: Arc::new(desktop_core::user_profile::UserProfileStore::new(
            tmp_dir.to_path_buf(),
        )),
        personal_lora: Arc::new(crate::personal_lora::PersonalLoraManager::new()),
        cards: Arc::new(RwLock::new(Vec::new())),
        secrets: agent_bus::SecretStore,
        audio: AudioRecorderHandle::spawn(),
        sys_audio: SystemAudioHandle::spawn(),
        call_mode_active: Arc::new(AtomicBool::new(false)),
        call_paused: Arc::new(AtomicBool::new(false)),
        call_mic_before_pause: Arc::new(AtomicBool::new(false)),
        dashcam_sys_audio_active: Arc::new(AtomicBool::new(false)),
        tool_sys_audio_lease_active: Arc::new(AtomicBool::new(false)),
        call_mic_active: Arc::new(AtomicBool::new(false)),
        meeting_auto_mic_active: Arc::new(AtomicBool::new(false)),
        meeting_mic_user_muted: Arc::new(AtomicBool::new(false)),
        call_auto_answer: Arc::new(AtomicBool::new(false)),
        always_on_voice_muted: Arc::new(AtomicBool::new(false)),
        mic_startup_deferred: Arc::new(AtomicBool::new(false)),
        call_mic_draining_until_epoch: Arc::new(AtomicU64::new(0)),
        call_session: Arc::new(Mutex::new(call_core::CallSessionTracker::new())),
        call_echo_dedup: Arc::new(Mutex::new(call_core::EchoDeduplicator::new(6_000, 24))),
        call_embedder,
        call_diarizer: Arc::new(Mutex::new(initial_diarizer)),
        voiceprints,
        owner_voiceprint: Arc::new(RwLock::new(None)),
        room_conversation_cooldown: Arc::new(Mutex::new(None)),
        last_owner_verified_at: Arc::new(Mutex::new(None)),
        owner_enroll_capture_active: Arc::new(AtomicBool::new(false)),
        app_boot_instant: std::time::Instant::now(),
        last_call_ai_at: Arc::new(Mutex::new(None)),
        call_words_since_ai: Arc::new(AtomicUsize::new(0)),
        call_final_inflight: Arc::new(AtomicUsize::new(0)),
        call_interim_abort: Arc::new(AtomicBool::new(false)),
        dictation_priority_count: Arc::new(AtomicUsize::new(0)),
        dictation_priority_grace_until_ms: Arc::new(AtomicU64::new(0)),
        dictation_priority_notify: Arc::new(tokio::sync::Notify::new()),
        last_finalized_sys_epoch: Arc::new(AtomicU64::new(0)),
        last_finalized_mic_epoch: Arc::new(AtomicU64::new(0)),
        events_tx,
        mcp_token: Arc::new(RwLock::new("test-master-token".to_string())),
        mcp_token_path: tmp_dir.join("mcp-token"),
        mcp_server_task: Arc::new(Mutex::new(None)),
        mcp_clips_dir: Arc::new(RwLock::new(None)),
        mcp_usage: Arc::new(RwLock::new(agent_bus::McpUsageStats::default())),
        active_stream_task: Arc::new(Mutex::new(None)),
        pending_ask_prewarm: Arc::new(Mutex::new(None)),
        pending_ask_prewarm_task: Arc::new(Mutex::new(None)),
        call_inspect_task: Arc::new(Mutex::new(None)),
        focused_window: Arc::new(RwLock::new(None)),
        focused_window_redaction: Arc::new(RwLock::new(None)),
        active_media_scope: Arc::new(RwLock::new(None)),
        recent_windows: Arc::new(Mutex::new(RecentWindowBuffer::new(6))),
        computer_activity: Arc::new(RwLock::new(
            shared_types::ComputerActivitySnapshot::default(),
        )),
        sent_context_tracker: Arc::new(Mutex::new(SentContextTracker::default())),
        hud_focused: Arc::new(AtomicBool::new(false)),
        prompt_bar_focused: Arc::new(AtomicBool::new(false)),
        pre_hud_focus_target: Arc::new(Mutex::new(None)),
        last_system_speech_at: Arc::new(Mutex::new(None)),
        tool_overrides: Arc::new(RwLock::new(ToolOverrides::default())),
        tool_registry: Arc::new(hud_sdk::ToolRegistry::new(tmp_dir.join("tools"))),
        adapter_registry,
        tool_tokens: Arc::new(hud_sdk::ToolTokenStore::new()),
        transcription_leases: Arc::new(hud_sdk::TranscriptionLeaseManager::new()),
        tool_supervisor: Arc::new(crate::tools::extensibility::ToolProcessSupervisor::new()),
        live_dictation: Arc::new(Mutex::new(None)),
        ask_keyword_listener: Arc::new(Mutex::new(None)),
        anchor_pill_dictation: Arc::new(Mutex::new(None)),
        prompt_bar_dictation: Arc::new(Mutex::new(None)),
        last_prompt_bar_session_gen: Arc::new(AtomicU64::new(0)),
        recent_dictation_repros: Arc::new(Mutex::new(Vec::new())),
        dictation_friction: Arc::new(Mutex::new(
            hud_devtools::friction_detector::DictationFrictionTracker::new(),
        )),
        recent_record_segment_audio: Arc::new(Mutex::new(std::collections::VecDeque::new())),
        ptt_pressed_at: Arc::new(Mutex::new(None)),
        ptt_toggle_active: Arc::new(AtomicBool::new(false)),
        ptt_start_in_flight: Arc::new(AtomicBool::new(false)),
        ptt_release_pending: Arc::new(AtomicBool::new(false)),
        mode_lock: Arc::new(tokio::sync::Mutex::new(())),
        voice_session_gen: Arc::new(AtomicU64::new(0)),
        voice_stopping_gen: Arc::new(AtomicU64::new(crate::VOICE_STOPPING_GEN_IDLE)),
        outbound_send_in_flight: Arc::new(AtomicUsize::new(0)),
        watcher_notify: Arc::new(tokio::sync::Notify::new()),
        whisper_preload_task: Arc::new(Mutex::new(None)),
        activity_log_tx,
        app_handle: Arc::new(Mutex::new(None)),
        armed_ask_send_shortcut: Arc::new(Mutex::new(None)),
        armed_cancel_auto_send_shortcut: Arc::new(Mutex::new(None)),
        anchor_pill: Arc::new(Mutex::new(crate::anchor_pill::AnchorPillRuntime::default())),
        updater: Arc::new(crate::updater::UpdaterRuntime::new()),
        voice_flag: Arc::new(Mutex::new(None)),
        tts_active_card_id: Arc::new(Mutex::new(None)),
        tts_watch_gen: Arc::new(AtomicU64::new(0)),
        instance_lock: Arc::new(Mutex::new(None)),
        shutdown_started: Arc::new(AtomicBool::new(false)),
    }
}

fn sample_window(app: &str, title: &str, url: Option<&str>) -> ActiveWindowInfo {
    ActiveWindowInfo {
        app_name: app.to_string(),
        window_title: title.to_string(),
        url: url.map(str::to_string),
        context_label: Some("Sensitive Context".to_string()),
        context_key: Some("sensitive-key".to_string()),
        focused_element_role: Some("AXTextField".to_string()),
        focused_element_label: Some("Account Number".to_string()),
        active_child_process: Some("vault-cli".to_string()),
        ..Default::default()
    }
}

/// Loads a 16-bit mono PCM WAV fixture from `apps/desktop/src-tauri/tests/fixtures/` as f32 samples.
fn load_test_wav_pcm(rel_path: &str) -> Vec<f32> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(rel_path);
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("failed to read test WAV fixture {}: {e}", path.display()));
    assert!(bytes.len() > 44 && &bytes[0..4] == b"RIFF", "invalid WAV header");
    // Locate `data` chunk cleanly even if extra metadata chunks precede it.
    let mut off = 12usize;
    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let size = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        off += 8;
        if id == b"data" {
            let end = (off + size).min(bytes.len());
            let (chunks, _) = bytes[off..end].as_chunks::<2>();
            return chunks
                .iter()
                .map(|c| i16::from_le_bytes(*c) as f32 / 32768.0)
                .collect();
        }
        off = off.saturating_add(size + (size & 1));
    }
    panic!("WAV fixture {} has no data chunk", path.display());
}

// ---------------------------------------------------------------------------
// 1. Privacy, Redaction, Secrets & Data-Safety Invariants
// ---------------------------------------------------------------------------

#[test]
fn privacy_redaction_strips_all_sensitive_fields_for_blocked_apps_urls_and_incognito() {
    let privacy = PrivacyConfig {
        blocked_apps: vec!["1Password".to_string()],
        blocked_url_patterns: vec!["bank.example.com".to_string()],
        pause_on_incognito: true,
    };

    // 1. Blocked app -> all sensitive fields scrubbed
    let (scrubbed, reason) = scrub_window_if_redacted(
        sample_window("1Password", "Master Vault — Personal", None),
        &privacy,
    );
    assert!(reason.is_some(), "blocked app must return redaction reason");
    assert!(scrubbed.window_title.is_empty());
    assert!(scrubbed.url.is_none());
    assert!(scrubbed.context_label.is_none());
    assert!(scrubbed.context_key.is_none());
    assert!(scrubbed.focused_element_role.is_none());
    assert!(scrubbed.focused_element_label.is_none());
    assert!(scrubbed.active_child_process.is_none());

    // 2. Blocked URL pattern -> all sensitive fields scrubbed
    let (scrubbed_url, reason_url) = scrub_window_if_redacted(
        sample_window(
            "Google Chrome",
            "Checking Account — Example Bank",
            Some("https://portal.bank.example.com/wire"),
        ),
        &privacy,
    );
    assert!(reason_url.is_some(), "blocked URL must be redacted");
    assert!(scrubbed_url.window_title.is_empty());
    assert!(scrubbed_url.url.is_none());

    // 3. Incognito window -> scrubbed even when URL is absent
    let (scrubbed_incog, reason_incog) = scrub_window_if_redacted(
        sample_window("Google Chrome", "Medical Portal (Incognito)", None),
        &privacy,
    );
    assert!(reason_incog.is_some(), "incognito window must be redacted");
    assert!(scrubbed_incog.window_title.is_empty());

    // 4. Clean developer window passes through completely intact
    let clean_in = sample_window(
        "Cursor",
        "lib.rs — computer-hud",
        Some("https://github.com/H-Huang/bugle"),
    );
    let (clean_out, clean_reason) = scrub_window_if_redacted(clean_in.clone(), &privacy);
    assert!(clean_reason.is_none());
    assert_eq!(clean_out.window_title, clean_in.window_title);
    assert_eq!(clean_out.url, clean_in.url);
    assert_eq!(clean_out.context_label, clean_in.context_label);
}

#[test]
fn target_window_privacy_gate_stays_blocked_after_window_fields_were_scrubbed() {
    let tmp = TempTestDir::new("hud-privacy-gate");
    let state = make_isolated_test_app_state(tmp.path());

    // Simulate poller storing a scrubbed window AND preserving `focused_window_redaction`.
    let scrubbed = ActiveWindowInfo {
        app_name: "Google Chrome".to_string(),
        window_title: String::new(),
        url: None,
        ..Default::default()
    };
    *state.focused_window_redaction.write() = Some("Incognito / Private browsing".to_string());

    let blocked = check_target_window_privacy_blocked(&state, Some(&scrubbed));
    assert!(
        blocked.is_some(),
        "downstream privacy gate must still block even after title/URL were scrubbed"
    );

    // Clearing redaction unblocks a clean non-blocked window (unless OS Secure Event Input is active).
    *state.focused_window_redaction.write() = None;
    if !perception::is_secure_event_input_enabled() {
        assert!(check_target_window_privacy_blocked(&state, Some(&scrubbed)).is_none());
    }
}

#[test]
fn settings_json_never_contains_secret_api_keys_and_data_stores_clear_completely() {
    let tmp = TempTestDir::new("hud-data-safety");
    let state = make_isolated_test_app_state(tmp.path());

    // 1. Verify serialized AppSettings schema has no API key / token fields
    let serialized = serde_json::to_string(&*state.settings.read()).expect("serialize settings");
    for forbidden in ["apiKey", "api_key", "secretKey", "mcpToken", "OPENAI_API_KEY"] {
        assert!(
            !serialized.contains(forbidden),
            "AppSettings JSON must never contain secret field {forbidden}"
        );
    }

    // 2. Dashcam store clear wipes unpinned snapshots & transcripts completely
    state.store.push_snapshot(ContextSnapshot {
        id: uuid::Uuid::new_v4(),
        timestamp: Utc::now(),
        window: sample_window("Cursor", "main.rs", None),
        ax_text: None,
        ocr_text: Some("fn main() {}".to_string()),
        combined_text: "fn main() {}".to_string(),
        image_hash: None,
        screenshot_path: None,
        screenshot_thumb_base64: None,
        screenshot_mime: None,
        screenshot_width: None,
        screenshot_height: None,
        recent_transcripts: Vec::new(),
        redacted: false,
        redaction_reason: None,
        watcher_summary: None,
    });
    assert_eq!(state.store.list_snapshots(10).len(), 1);
    state.store.clear_all_unpinned();
    assert_eq!(
        state.store.list_snapshots(10).len(),
        0,
        "clear_all_unpinned must remove all unpinned dashcam snapshots"
    );

    // 3. Path traversal guard blocks escaping HUD roots
    let allowed_root = tmp.path().join("allowed");
    std::fs::create_dir_all(&allowed_root).unwrap();
    let outside = tmp.path().join("outside.txt");
    std::fs::write(&outside, "secret").unwrap();
    assert!(
        desktop_core::my_data::validate_path_inside_hud_roots(
            &outside.to_string_lossy(),
            std::slice::from_ref(&allowed_root),
        )
        .is_err(),
        "path outside allowed HUD roots must be rejected"
    );
    let inside = allowed_root.join("ok.txt");
    std::fs::write(&inside, "ok").unwrap();
    assert!(
        desktop_core::my_data::validate_path_inside_hud_roots(
            &inside.to_string_lossy(),
            &[allowed_root],
        )
        .is_ok()
    );
}

// ---------------------------------------------------------------------------
// 2. Owner Voiceprint ("Voice Lock") Runtime Tests
// ---------------------------------------------------------------------------

#[test]
fn owner_voiceprint_status_and_verify_handle_unenrolled_legacy_and_active_profiles() {
    let tmp = TempTestDir::new("hud-owner-vp");
    let state = make_isolated_test_app_state(tmp.path());
    let active_backend = state.call_embedder.backend_id().to_string();

    // 1. Fresh state -> unenrolled, verify returns None (never hard-rejects)
    let status0 = build_owner_voiceprint_status(&state);
    assert!(!status0.enrolled);
    assert!(!status0.needs_re_enroll);
    assert_eq!(status0.sample_count, 0);
    let owner_pcm = load_test_wav_pcm("voices/af_heart_complete_turn.wav");
    assert!(verify_owner_pcm(&state, &owner_pcm, 0.55).is_none());

    // 2. Legacy backend voiceprint -> flags `needs_re_enroll = true`, `enrolled = false`, returns None
    state
        .voiceprints
        .upsert_owner_sample("legacy-old-backend", &[0.5, 0.5, 0.5, 0.5])
        .expect("save legacy owner sample");
    let status_legacy = build_owner_voiceprint_status(&state);
    assert!(!status_legacy.enrolled);
    assert!(status_legacy.needs_re_enroll);
    assert!(verify_owner_pcm(&state, &owner_pcm, 0.55).is_none());

    // 3. Enroll 3 samples for the active backend using speech extracted through the same path
    state.voiceprints.clear_owner().expect("clear legacy owner");
    let speech_for_enroll = perception::silero_vad::extract_human_speech_pcm(
        &owner_pcm,
        perception::silero_vad::DEFAULT_SILERO_SPEECH_THRESHOLD,
    )
    .unwrap_or_else(|| owner_pcm.clone());
    let emb = state
        .call_embedder
        .embed(&speech_for_enroll)
        .expect("acoustic embedder extracts embedding for real speech WAV");
    for _ in 0..3 {
        state
            .voiceprints
            .upsert_owner_sample(&active_backend, &emb)
            .expect("upsert owner sample");
    }
    refresh_owner_voiceprint_cache(&state);
    let status_enrolled = build_owner_voiceprint_status(&state);
    assert!(status_enrolled.enrolled);
    assert!(!status_enrolled.needs_re_enroll);
    assert_eq!(status_enrolled.sample_count, 3);
    assert!(state.has_active_owner_voiceprint());

    // Brief audio (< OWNER_VERIFY_MIN_SAMPLES) must return None (never reject short utterances)
    assert!(verify_owner_pcm(&state, &vec![0.1; 1_000], 0.55).is_none());

    // Identical owner voice signal must verify as Accept
    match verify_owner_pcm(&state, &owner_pcm, 0.55) {
        Some(OwnerVerifyOutcome::Accept { similarity, .. }) => {
            assert!(
                similarity > 0.9,
                "same owner signal should match with high similarity, got {similarity}"
            );
        }
        other => panic!("expected OwnerVerifyOutcome::Accept for identical owner voice, got {other:?}"),
    }

    // Mid-session probe dominated by a thinking pause (< 1.0s voiced speech inside a 3s window)
    // must return None when Silero VAD is active, rather than scoring a brief onset fragment.
    if perception::silero_vad::is_silero_vad_available() && speech_for_enroll.len() >= 10_000 {
        let mut pause_dominated = vec![0.0f32; 38_000];
        pause_dominated.extend_from_slice(&speech_for_enroll[..9_600]); // ~0.6s voiced tail
        assert!(
            verify_owner_pcm_with_min_voiced(
                &state,
                &pause_dominated,
                0.55,
                desktop_core::dictation_policy::MID_SESSION_VOICE_LOCK_MIN_VOICED_SAMPLES,
            )
            .is_none(),
            "mid-session probe with <1.0s voiced speech must return None instead of risking a false reject"
        );
    }

    // Clearing owner voiceprint resets status and cache
    state.voiceprints.clear_owner().expect("clear owner");
    refresh_owner_voiceprint_cache(&state);
    assert!(!state.has_active_owner_voiceprint());
    assert!(!build_owner_voiceprint_status(&state).enrolled);
}

#[test]
fn active_rival_centroids_require_live_system_speech_and_match_active_scope() {
    let mut diarizer = call_core::diarization::SpeakerClusterer::new("coreml-campplus-v1", 0.44, 8);
    diarizer.set_source_scope(Some("meeting:zoom:demo".to_string()));
    diarizer.assign(&[1.0, 0.0, 0.0], 3.0);

    diarizer.set_source_scope(Some("youtube:vid-b".to_string()));
    diarizer.assign(&[0.0, 1.0, 0.0], 3.0);

    // 1. Silent system audio (e.g. idle Dashcam minutes after a meeting ended) -> zero rivals.
    assert!(
        select_active_rival_centroids(false, diarizer.active_source_scope(), diarizer.clusters(), 3)
            .is_empty(),
        "silent speakers cannot physically bleed into the mic"
    );

    // 2. Actively speaking on YouTube Video B -> only Video B's cluster is returned; stale Zoom
    // speaker from earlier session is excluded.
    let active_rivals =
        select_active_rival_centroids(true, diarizer.active_source_scope(), diarizer.clusters(), 3);
    assert_eq!(active_rivals.len(), 1);
    assert!((active_rivals[0][1] - 1.0).abs() < 1e-5);

    // 3. Switched to a fresh video scope with no clustered speakers yet -> do not borrow stale
    // speakers from previous calls/videos.
    diarizer.set_source_scope(Some("youtube:vid-c".to_string()));
    assert!(
        select_active_rival_centroids(true, diarizer.active_source_scope(), diarizer.clusters(), 3)
            .is_empty()
    );

    // 4. Dimension mismatch is filtered safely.
    diarizer.set_source_scope(Some("youtube:vid-b".to_string()));
    assert!(
        select_active_rival_centroids(true, diarizer.active_source_scope(), diarizer.clusters(), 4)
            .is_empty()
    );
}

#[test]
fn verify_owner_pcm_ignores_idle_dashcam_and_self_matching_diarizer_clusters() {
    let tmp = TempTestDir::new("hud-owner-vp-idle-rival");
    let state = make_isolated_test_app_state(tmp.path());
    let active_backend = state.call_embedder.backend_id().to_string();

    let owner_pcm = load_test_wav_pcm("voices/af_heart_complete_turn.wav");
    // Embed the exact trailing probe window that `verify_owner_pcm` scores so `live_emb` matches
    // `candidate_emb` deterministically both with Silero VAD cached locally and on clean CI runners
    // where Silero VAD falls back to raw probe PCM.
    let probe_pcm = slice_owner_verify_probe(&owner_pcm);
    let speech_for_enroll = perception::silero_vad::extract_human_speech_pcm(
        probe_pcm,
        perception::silero_vad::DEFAULT_SILERO_SPEECH_THRESHOLD,
    )
    .unwrap_or_else(|| probe_pcm.to_vec());
    let live_emb = state
        .call_embedder
        .embed(&speech_for_enroll)
        .expect("embedder extracts owner embedding");

    // Construct an enrolled owner centroid with realistic mic/prosody drift (~0.58 cosine sim to
    // `live_emb`) so a stale `call_diarizer` cluster matching `live_emb` (~1.00 sim) beats the
    // enrolled centroid by far more than +0.08 — reproducing the exact mid-session self-poisoning
    // failure mode when Dashcam system-audio capture is armed in a silent room.
    let mut ortho = vec![0.0f32; live_emb.len()];
    if let Some((idx, _)) = live_emb
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
    {
        ortho[idx] = 1.0;
    }
    let dot_ol: f32 = ortho.iter().zip(&live_emb).map(|(a, b)| a * b).sum();
    for (o, &l) in ortho.iter_mut().zip(&live_emb) {
        *o -= dot_ol * l;
    }
    assert!(dictation_core::voiceprint::l2_normalize(&mut ortho));

    let mut drifted_owner: Vec<f32> = live_emb
        .iter()
        .zip(&ortho)
        .map(|(&l, &o)| 0.58 * l + (1.0f32 - 0.58 * 0.58).sqrt() * o)
        .collect();
    assert!(dictation_core::voiceprint::l2_normalize(&mut drifted_owner));

    state
        .voiceprints
        .upsert_owner_sample(&active_backend, &drifted_owner)
        .expect("save drifted owner voiceprint");
    refresh_owner_voiceprint_cache(&state);

    // Seed `call_diarizer` with a stale cluster from earlier system-audio playback matching the
    // owner's live voice, and arm Dashcam system-audio capture while speakers are silent.
    {
        let mut diarizer = state.call_diarizer.lock();
        diarizer.set_source_scope(Some("meeting:zoom:earlier".to_string()));
        diarizer.assign(&live_emb, 4.0);
    }
    state
        .dashcam_sys_audio_active
        .store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(state.is_any_system_audio_session_active());
    assert!(!crate::always_on_voice::is_system_audio_recently_speaking(&state));

    // Entry (0.38) and mid-session (0.26) checks must both Accept with `rival_similarity == None`.
    for thr in [0.38f32, 0.26f32] {
        match verify_owner_pcm(&state, &owner_pcm, thr) {
            Some(OwnerVerifyOutcome::Accept {
                similarity,
                rival_similarity,
            }) => {
                assert!(
                    similarity > 0.50,
                    "expected drifted owner similarity > 0.50 at thr={thr}, got {similarity}"
                );
                assert!(
                    rival_similarity.is_none(),
                    "silent Dashcam session must not supply rival centroids (got {rival_similarity:?})"
                );
            }
            other => panic!(
                "expected Accept with no rival when Dashcam is armed but silent (thr={thr}), got {other:?}"
            ),
        }
    }
}

#[test]
fn owner_voice_sample_remove_and_replace_rebuilds_exact_centroid() {
    let tmp = TempTestDir::new("hud-owner-vp-remove-replace");
    let state = make_isolated_test_app_state(tmp.path());
    let backend = state.call_embedder.backend_id().to_string();

    let owner_a = load_test_wav_pcm("voices/af_heart_complete_turn.wav");
    let owner_b = load_test_wav_pcm("voices/af_bella_fast_switch_submit.wav");
    let intruder = load_test_wav_pcm("voices/bm_george_false_positive_send.wav");
    let intruder_emb = state
        .call_embedder
        .embed(&intruder)
        .expect("embedder extracts intruder embedding");

    let clip1 = state
        .voice_dataset
        .save_gold_enrollment_clip(&owner_a, "Sample prompt one.", "en", &backend, 100)
        .unwrap()
        .expect("clip 1 saved");
    let clip2_bad = state
        .voice_dataset
        .save_gold_enrollment_clip(&intruder, "Sample prompt two.", "en", &backend, 100)
        .unwrap()
        .expect("clip 2 saved");
    let clip3 = state
        .voice_dataset
        .save_gold_enrollment_clip(&owner_a, "Sample prompt three.", "en", &backend, 100)
        .unwrap()
        .expect("clip 3 saved");

    // Initial centroid with contaminated middle clip.
    let vp_contaminated = crate::owner_voice::rebuild_owner_voiceprint_from_clips(&state)
        .expect("rebuild contaminated")
        .expect("owner vp present");
    assert_eq!(vp_contaminated.sample_count, 3);
    let intruder_sim_before =
        dictation_core::voiceprint::cosine_similarity(&vp_contaminated.embedding, &intruder_emb);

    // Replace bad middle clip in place with clean speech and rebuild centroid.
    let clip2_replaced = state
        .voice_dataset
        .replace_gold_enrollment_clip(&clip2_bad, &owner_b, "Sample prompt two.", "en", &backend, 100)
        .expect("replace clip 2");
    let vp_replaced = crate::owner_voice::rebuild_owner_voiceprint_from_clips(&state)
        .expect("rebuild after replace")
        .expect("owner vp present");
    assert_eq!(vp_replaced.sample_count, 3);
    let intruder_sim_after_replace =
        dictation_core::voiceprint::cosine_similarity(&vp_replaced.embedding, &intruder_emb);
    assert!(
        intruder_sim_after_replace < intruder_sim_before - 0.05,
        "replacing contaminated clip must reduce similarity to removed speaker: before={intruder_sim_before:.3}, after={intruder_sim_after_replace:.3}"
    );
    let clips = state.voice_dataset.list_enrollment_clips();
    assert_eq!(
        clips.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(),
        vec![clip1.as_str(), clip2_replaced.as_str(), clip3.as_str()],
        "in-place replace must keep slot ordering intact"
    );

    // Delete replaced middle clip -> centroid rebuilds cleanly from the remaining 2 clips.
    assert!(state
        .voice_dataset
        .delete_enrollment_clip(&clip2_replaced)
        .unwrap());
    let vp_two = crate::owner_voice::rebuild_owner_voiceprint_from_clips(&state)
        .expect("rebuild after delete")
        .expect("owner vp present");
    assert_eq!(vp_two.sample_count, 2);
    assert_eq!(
        state
            .owner_voiceprint
            .read()
            .as_ref()
            .map(|v| v.sample_count),
        Some(2)
    );

    // Removing the last clips clears the owner voiceprint cleanly.
    assert!(state.voice_dataset.delete_enrollment_clip(&clip1).unwrap());
    assert!(state.voice_dataset.delete_enrollment_clip(&clip3).unwrap());
    let vp_none = crate::owner_voice::rebuild_owner_voiceprint_from_clips(&state)
        .expect("rebuild empty");
    assert!(vp_none.is_none());
    assert!(state.owner_voiceprint.read().is_none());
    let status = crate::owner_voice::build_owner_voiceprint_status(&state);
    assert!(!status.enrolled);
    assert_eq!(status.sample_count, 0);
    assert!(status.enrollment_clips.is_empty());
}

#[test]
fn transcript_recording_pause_gates_audio_without_pausing_dashcam() {
    let tmp = TempTestDir::new("hud-transcript-pause");
    let state = make_isolated_test_app_state(tmp.path());

    // Active Dashcam + foreground transcript recording.
    {
        let mut s = state.settings.write();
        s.dashcam.enabled = true;
        s.dashcam.paused = false;
        s.dashcam.auto_system_audio = true;
        s.dashcam.recording_consent_acknowledged_at = Some("2026-04-20T00:00:00Z".to_string());
    }
    state.call_mode_active.store(true, Ordering::SeqCst);
    state.dashcam_sys_audio_active.store(true, Ordering::SeqCst);

    assert!(state.is_any_system_audio_session_active());
    assert!(!crate::dashcam::should_skip_system_audio_transcription(&state));

    // Pausing transcript recording suppresses system audio transcription & session activity
    // WITHOUT pausing Dashcam itself.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio rt");
    let paused = rt
        .block_on(crate::call_copilot::set_call_paused_internal(&state, true))
        .expect("pause transcript recording");
    assert!(paused);
    assert!(state.call_paused.load(Ordering::SeqCst));
    assert!(!state.settings.read().dashcam.paused, "Dashcam must stay unpaused");
    assert!(state.call_mode_active.load(Ordering::SeqCst), "Transcript drawer stays open");
    assert!(!state.is_any_system_audio_session_active());
    assert!(crate::dashcam::should_skip_system_audio_transcription(&state));

    // Background Dashcam audio ensure must respect `call_paused` and stay stopped.
    let bg_started = rt
        .block_on(crate::call_copilot::ensure_dashcam_system_audio(&state))
        .expect("ensure_dashcam_system_audio while paused");
    assert!(!bg_started);

    // Toggling call mic while paused must be a safe no-op.
    let mic_res = rt
        .block_on(crate::call_copilot::toggle_call_mic_internal(&state))
        .expect("toggle_call_mic while paused");
    assert!(!mic_res);
    assert!(!state.call_mic_active.load(Ordering::SeqCst));

    // Unpausing clears the skip gate immediately (when call_mode_active is false, no live tap required).
    state.call_mode_active.store(false, Ordering::SeqCst);
    {
        let mut s = state.settings.write();
        s.dashcam.auto_system_audio = false;
    }
    let still_paused = rt
        .block_on(crate::call_copilot::set_call_paused_internal(&state, false))
        .expect("resume transcript recording");
    assert!(!still_paused);
    assert!(!state.call_paused.load(Ordering::SeqCst));
    assert!(!crate::dashcam::should_skip_system_audio_transcription(&state));
}

// ---------------------------------------------------------------------------
// 3. Always-On Voice Eligibility & State Transition Tests
// ---------------------------------------------------------------------------

#[test]
fn always_on_voice_eligibility_and_mic_lifecycle_cover_all_guards() {
    // Mic stream stays closed when muted (even if always_on_voice_type = true)
    assert!(!should_keep_mic_vad_open(false, true, true, false));
    assert!(should_keep_mic_vad_open(false, true, false, false));
    assert!(should_keep_mic_vad_open(false, true, true, true)); // Call Mic overrides mute
    assert!(should_defer_mic_during_onboarding(false, false));
    assert!(!should_defer_mic_during_onboarding(true, false));
    assert!(!should_defer_mic_during_onboarding(false, true));

    let base = || AlwaysOnEligibilityInput {
        enabled: true,
        muted: false,
        provider_supported: true,
        call_mic_active: false,
        active_meeting_context: false,
        room_conversation_cooldown: false,
        window_redacted: false,
        hud_focused: false,
        prompt_bar_focused: false,
        anchor_pill_dictating: false,
        prompt_bar_dictating: false,
        dictate_ready: true,
        focused_element_editable: Some(true),
        scope: AlwaysOnVoiceScope::AiAndCodingAppsOnly,
        app_name: "Cursor",
        window_title: "lib.rs",
        url: None,
        auto_submit_apps: &[],
        adapter_always_on_eligible: None,
        user_idle_secs: Some(5.0),
        afk_disarm_secs: DEFAULT_ALWAYS_ON_AFK_DISARM_SECS,
    };

    // Armed in editable coding editor
    let (armed, reason) = evaluate_always_on_voice_eligibility(&base());
    assert!(armed, "Cursor editable input must arm: {reason}");

    // Every pause/disarm guard must disarm cleanly
    let cases: Vec<(&str, AlwaysOnEligibilityInput<'_>, &str)> = vec![
        ("disabled", { let mut i = base(); i.enabled = false; i }, "off"),
        ("muted", { let mut i = base(); i.muted = true; i }, "Muted"),
        ("cloud stt", { let mut i = base(); i.provider_supported = false; i }, "Whisper"),
        ("call mic", { let mut i = base(); i.call_mic_active = true; i }, "Transcript mic"),
        ("meeting", { let mut i = base(); i.active_meeting_context = true; i }, "meeting"),
        ("room conversation", { let mut i = base(); i.room_conversation_cooldown = true; i }, "Room conversation"),
        ("privacy", { let mut i = base(); i.window_redacted = true; i }, "Privacy"),
        ("afk", { let mut i = base(); i.user_idle_secs = Some(120.0); i }, "Away"),
        ("hud focused", { let mut i = base(); i.hud_focused = true; i }, "HUD focused"),
        ("password/button", { let mut i = base(); i.focused_element_editable = Some(false); i }, "text input"),
        ("non-coding app in AI scope", { let mut i = base(); i.app_name = "Mail"; i.window_title = "Inbox"; i }, "AI & coding"),
        ("adapter override false in AllEditableInputs", {
            let mut i = base();
            i.scope = AlwaysOnVoiceScope::AllEditableInputs;
            i.adapter_always_on_eligible = Some(false);
            i
        }, "adapter"),
    ];
    for (label, input, expected_substr) in cases {
        let (ok, why) = evaluate_always_on_voice_eligibility(&input);
        assert!(!ok, "{label} must NOT arm (got reason={why:?})");
        assert!(
            why.contains(expected_substr),
            "{label}: expected reason containing {expected_substr:?}, got {why:?}"
        );
    }

    // HUD focused + PromptBar focused -> arms for Ask HUD!
    let mut ask_input = base();
    ask_input.hud_focused = true;
    ask_input.prompt_bar_focused = true;
    let (ok, why) = evaluate_always_on_voice_eligibility(&ask_input);
    assert!(ok && why.contains("Ask HUD"), "PromptBar focus must arm Ask HUD: {why:?}");
}

#[tokio::test]
async fn release_auto_armed_live_dictation_for_prompt_bar_respects_manual_and_auto_sessions() {
    let tmp = TempTestDir::new("hud-release-auto");
    let state = make_isolated_test_app_state(tmp.path());

    // 1. No active session -> false
    assert!(!release_auto_armed_live_dictation_for_prompt_bar(&state));

    let make_session = |auto_armed: bool,
                        stop_flag: Arc<AtomicBool>,
                        card_id: &str,
                        typed: &str| LiveDictationSession {
        auto_armed,
        stop_flag,
        split_episode_requested: Arc::new(AtomicBool::new(false)),
        ask_mode_active: Arc::new(AtomicBool::new(false)),
        send_ask_requested: Arc::new(AtomicBool::new(false)),
        cancel_auto_send_requested: Arc::new(AtomicBool::new(false)),
        active_timed_countdown: Arc::new(AtomicBool::new(false)),
        target_pid: Arc::new(Mutex::new(Some(1234))),
        target_app_name: Arc::new(Mutex::new("Cursor".to_string())),
        target_context_key: Arc::new(Mutex::new(None)),
        user_touched_after_inject: Arc::new(AtomicBool::new(false)),
        card_id: Arc::new(Mutex::new(card_id.to_string())),
        typed_text: Arc::new(Mutex::new(typed.to_string())),
        engine_snapshot: Arc::new(Mutex::new(dictation_core::LiveDictationEngine::new(false))),
        trace_recorder: Arc::new(Mutex::new(
            crate::dictation_trace::DictationTraceRecorder::new("sess-1", "Cursor", false),
        )),
        last_infer_ms: Arc::new(Mutex::new(None)),
        last_model_id: Arc::new(Mutex::new(None)),
        initial_prompt: Arc::new(Mutex::new(None)),
        handle: tauri::async_runtime::spawn(async {}),
    };

    // 2. Manual (non-auto-armed) session must NOT be released by PromptBar focus
    let manual_stop = Arc::new(AtomicBool::new(false));
    *state.live_dictation.lock() = Some(make_session(
        false,
        manual_stop.clone(),
        "manual-card",
        "keep going",
    ));
    assert!(!release_auto_armed_live_dictation_for_prompt_bar(&state));
    assert!(!manual_stop.load(Ordering::Relaxed));

    // 2b. Auto-armed session with an active timed countdown or pending manual send must NOT be killed
    let cd_stop = Arc::new(AtomicBool::new(false));
    let cd_session = make_session(true, cd_stop.clone(), "cd-card", "submitting soon");
    cd_session.active_timed_countdown.store(true, Ordering::Relaxed);
    *state.live_dictation.lock() = Some(cd_session);
    assert!(
        !release_auto_armed_live_dictation_for_prompt_bar(&state),
        "must not release auto-armed session while timed countdown is active"
    );
    assert!(!cd_stop.load(Ordering::Relaxed));

    let send_stop = Arc::new(AtomicBool::new(false));
    let send_session = make_session(true, send_stop.clone(), "send-card", "send now");
    send_session.send_ask_requested.store(true, Ordering::SeqCst);
    *state.live_dictation.lock() = Some(send_session);
    assert!(
        !release_auto_armed_live_dictation_for_prompt_bar(&state),
        "must not release auto-armed session while manual send is pending"
    );
    assert!(!send_stop.load(Ordering::Relaxed));

    // 3. Auto-armed session with typed text -> marks card Done, stops session, returns true
    let now = Utc::now();
    state.cards.write().push(HudCard {
        id: "auto-card".to_string(),
        title: "Dictating".to_string(),
        subtitle: None,
        markdown: "hello world".to_string(),
        status: HudCardStatus::Streaming,
        source: "voice".to_string(),
        created_at: now,
        updated_at: now,
        actions: vec![],
        metadata: serde_json::Value::Null,
    });
    let auto_stop = Arc::new(AtomicBool::new(false));
    *state.live_dictation.lock() = Some(make_session(
        true,
        auto_stop.clone(),
        "auto-card",
        "hello world",
    ));
    assert!(release_auto_armed_live_dictation_for_prompt_bar(&state));
    assert!(auto_stop.load(Ordering::Relaxed));
    assert!(state.live_dictation.lock().is_none());
    let card_status = state
        .cards
        .read()
        .iter()
        .find(|c| c.id == "auto-card")
        .map(|c| c.status.clone());
    assert_eq!(card_status, Some(HudCardStatus::Done));
}

// ---------------------------------------------------------------------------
// 4. Tier-2 `ToolProcessSupervisor` Real Subprocess Lifecycle & Lease Cleanup
// ---------------------------------------------------------------------------

#[tokio::test]
async fn tool_process_supervisor_spawns_reconciles_and_revokes_tokens_and_leases_on_stop() {
    let tmp = TempTestDir::new("hud-tool-supervisor");
    let state = make_isolated_test_app_state(tmp.path());
    state.settings.write().mcp_enabled = true;

    let tool_dir = tmp.path().join("tools").join("echo-sleeper");
    std::fs::create_dir_all(&tool_dir).unwrap();

    #[cfg(unix)]
    let (cmd, args_v1, args_v2) = ("/bin/sh", vec!["-c", "sleep 30"], vec!["-c", "sleep 25"]);
    #[cfg(windows)]
    let (cmd, args_v1, args_v2) = ("cmd", vec!["/C", "timeout /T 30 /NOBREAK"], vec!["/C", "timeout /T 25 /NOBREAK"]);

    let write_manifest = |args: &[&str]| {
        let manifest = serde_json::json!({
            "schemaVersion": 1,
            "id": "test.sleeper",
            "name": "Test Sleeper",
            "version": "0.1.0",
            "description": "Integration test child tool",
            "capabilities": ["transcript_read", "transcription_lease"],
            "runtime": {
                "type": "process",
                "command": cmd,
                "args": args,
                "env": {}
            }
        });
        std::fs::write(
            tool_dir.join("tool.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();
    };

    write_manifest(&args_v1);
    let enabled: HashSet<String> = ["test.sleeper".to_string()].into_iter().collect();
    state
        .tool_registry
        .reload_from_disk(&enabled)
        .expect("reload tool registry");

    // 1. Sync spawns child, issues capability token, marks running = true
    state.tool_supervisor.sync_with_registry(&state);
    assert!(
        state.tool_tokens.is_active("test.sleeper"),
        "supervisor must issue an active capability token for spawned Tier-2 tool"
    );
    assert!(
        state
            .tool_registry
            .get("test.sleeper")
            .is_some_and(|t| t.running),
        "tool must report running=true after spawn"
    );

    // Acquire a transcription lease owned by this tool so we verify cleanup on stop
    let (_lease, _transition) = state.transcription_leases.acquire(
        "test.sleeper",
        hud_sdk::TranscriptionLeaseRequest {
            sources: hud_sdk::AudioStreamKind::Microphone,
            diarize: false,
            vocab_hints: vec!["custom-term".to_string()],
            ttl_secs: Some(60),
        },
    );
    assert_eq!(state.transcription_leases.list_active().len(), 1);

    // 2. Updating manifest args causes fingerprint mismatch -> clean restart
    write_manifest(&args_v2);
    state
        .tool_registry
        .reload_from_disk(&enabled)
        .expect("reload updated manifest");
    state.tool_supervisor.sync_with_registry(&state);
    assert!(state.tool_tokens.is_active("test.sleeper"));
    assert!(
        state
            .tool_registry
            .get("test.sleeper")
            .is_some_and(|t| t.running),
        "tool must restart cleanly after manifest change"
    );
    // Lease from previous generation was automatically released on restart
    assert_eq!(state.transcription_leases.list_active().len(), 0);

    // 3. Disabling tool stops child, revokes token, and sets running = false
    state.tool_registry.set_enabled("test.sleeper", false);
    state.tool_supervisor.sync_with_registry(&state);
    assert!(
        !state.tool_tokens.is_active("test.sleeper"),
        "disabling tool must revoke its capability token"
    );
    assert!(
        state
            .tool_registry
            .get("test.sleeper")
            .is_some_and(|t| !t.running),
        "disabled tool must report running=false"
    );

    state.tool_supervisor.stop_all(&state);
}

#[cfg(unix)]
#[tokio::test]
async fn tier2_tool_supervisor_auto_reaps_crashed_child_captures_stderr_and_releases_leases() {
    let tmp = TempTestDir::new("hud-tool-supervisor-crash-reap");
    let state = make_isolated_test_app_state(tmp.path());
    state.settings.write().mcp_enabled = true;

    let tool_dir = tmp.path().join("tools").join("crasher");
    std::fs::create_dir_all(&tool_dir).unwrap();
    let manifest = serde_json::json!({
        "schemaVersion": 1,
        "id": "test.crasher",
        "name": "Crasher",
        "version": "1.0.0",
        "capabilities": ["transcription_lease"],
        "runtime": {
            "type": "process",
            "command": "/bin/sh",
            "args": ["-c", "sleep 0.15; echo 'fatal boom from tool stderr' >&2; exit 2"],
            "env": {}
        }
    });
    std::fs::write(
        tool_dir.join("tool.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let enabled: HashSet<String> = ["test.crasher".to_string()].into_iter().collect();
    state
        .tool_registry
        .reload_from_disk(&enabled)
        .expect("reload tool registry");

    state.tool_supervisor.sync_with_registry(&state);
    assert!(state.tool_tokens.is_active("test.crasher"));

    let (_lease, _transition) = state.transcription_leases.acquire(
        "test.crasher",
        hud_sdk::TranscriptionLeaseRequest {
            sources: hud_sdk::AudioStreamKind::Microphone,
            diarize: false,
            vocab_hints: vec![],
            ttl_secs: Some(60),
        },
    );
    assert_eq!(state.transcription_leases.list_active().len(), 1);

    // Without calling `sync_with_registry` again, the background watcher must automatically
    // reap the crashed child, capture its stderr in `last_error`, revoke its token, and drop leases.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while std::time::Instant::now() < deadline {
        let exited = state
            .tool_registry
            .get("test.crasher")
            .is_some_and(|t| !t.running && t.last_error.is_some());
        if exited {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }

    let tool = state
        .tool_registry
        .get("test.crasher")
        .expect("tool still listed");
    assert!(!tool.running, "crashed tool must automatically flip to running=false");
    let err = tool.last_error.as_deref().unwrap_or_default();
    assert!(
        err.contains("fatal boom from tool stderr"),
        "last_error should include captured stderr tail, got: {err:?}"
    );
    assert!(
        !state.tool_tokens.is_active("test.crasher"),
        "crashed tool token must be revoked automatically"
    );
    assert_eq!(
        state.transcription_leases.list_active().len(),
        0,
        "crashed tool transcription leases must be released automatically"
    );
}

#[tokio::test]
async fn wake_word_hot_pivot_atomic_handoff_respects_voice_stopping_and_cleans_up_cards() {
    let tmp = TempTestDir::new("hud-wake-pivot-atomic");
    let state = make_isolated_test_app_state(tmp.path());
    state.settings.write().stt.provider = shared_types::SttProviderKind::LocalWhisper;
    let fake_win = shared_types::ActiveWindowInfo {
        app_name: "Acme Editor".to_string(),
        bundle_id: Some("com.acme.editor".to_string()),
        window_title: "notes.md".to_string(),
        pid: Some(4242),
        context_key: Some("acme:notes.md".to_string()),
        context_label: Some("notes.md".to_string()),
        focused_element_editable: Some(true),
        ..Default::default()
    };

    let make_live = |stop_flag: Arc<AtomicBool>, card_id: &str| LiveDictationSession {
        auto_armed: false,
        stop_flag,
        split_episode_requested: Arc::new(AtomicBool::new(false)),
        ask_mode_active: Arc::new(AtomicBool::new(false)),
        send_ask_requested: Arc::new(AtomicBool::new(false)),
        cancel_auto_send_requested: Arc::new(AtomicBool::new(false)),
        active_timed_countdown: Arc::new(AtomicBool::new(false)),
        target_pid: Arc::new(Mutex::new(Some(4242))),
        target_app_name: Arc::new(Mutex::new("Acme Editor".to_string())),
        target_context_key: Arc::new(Mutex::new(Some("acme:notes.md".to_string()))),
        user_touched_after_inject: Arc::new(AtomicBool::new(false)),
        card_id: Arc::new(Mutex::new(card_id.to_string())),
        typed_text: Arc::new(Mutex::new(String::new())),
        engine_snapshot: Arc::new(Mutex::new(dictation_core::LiveDictationEngine::new(false))),
        trace_recorder: Arc::new(Mutex::new(
            crate::dictation_trace::DictationTraceRecorder::new("sess-pivot", "Acme Editor", false),
        )),
        last_infer_ms: Arc::new(Mutex::new(None)),
        last_model_id: Arc::new(Mutex::new(None)),
        initial_prompt: Arc::new(Mutex::new(None)),
        handle: tauri::async_runtime::spawn(async {}),
    };

    // 1. Concurrent same-generation stop (`voice_stopping_gen == N`) BEFORE stopper locks
    //    `live_dictation`: hot-pivot must refuse to steal `live_dictation`, preserve the slot
    //    even when `DisarmAskSendHotkeyGuard` drops, and leave zero orphaned Ask HUD cards.
    state.voice_session_gen.store(5, Ordering::SeqCst);
    let live_card_1 = state.upsert_card(HudCard::new(
        "Dictating",
        None,
        "",
        "voice",
        HudCardStatus::Streaming,
    ));
    let stop_1 = Arc::new(AtomicBool::new(false));
    *state.live_dictation.lock() = Some(make_live(stop_1.clone(), &live_card_1.id));
    state.voice_stopping_gen.store(5, Ordering::SeqCst);
    assert!(
        !crate::dictation::maybe_start_ask_keyword_listener(&state, 5, Some(fake_win.clone())),
        "non-handoff Ask listener must abort when its own generation is stopping"
    );
    {
        let mut guard = crate::dictation::DisarmAskSendHotkeyGuard::new(
            state.clone(),
            crate::dictation::VoiceSendSessionSlot::LiveDictation,
            stop_1.clone(),
        );
        let pivoted = crate::dictation::hot_pivot_live_dictation_to_wake_word_ask(
            &state,
            &stop_1,
            &live_card_1.id,
            &mut guard,
            Some(fake_win.clone()),
            "Bugle".to_string(),
            Some("summarize this".to_string()),
            false,
        );
        assert!(
            !pivoted,
            "hot-pivot must abort when its own generation is stopping"
        );
    }
    // Guard dropped above; live_dictation must STILL be intact for the in-flight stopper.
    assert!(
        state
            .live_dictation
            .lock()
            .as_ref()
            .is_some_and(|s| Arc::ptr_eq(&s.stop_flag, &stop_1)),
        "live_dictation slot must stay intact for spawn_stop_voice_and_route"
    );
    assert!(state.ask_keyword_listener.lock().is_none());
    assert!(
        !state.cards.read().iter().any(|c| c.source == "ask-listening"),
        "aborted hot-pivot must not leave an orphaned Ask HUD card"
    );
    assert!(
        state.cards.read().iter().any(|c| c.id == live_card_1.id),
        "live dictation card must remain owned by the in-flight stopper"
    );
    // Clean up gen 5 slot while leaving `voice_stopping_gen == 5` to simulate gen 5's
    // `handle.await` still draining while a rapid follow-up session (gen 6) starts.
    let _ = state.live_dictation.lock().take();
    state.dismiss_card(&live_card_1.id);

    // 1b. Rapid follow-up generation (`N + 1 = 6`) while generation `5` is still draining:
    //     both non-handoff Ask listener and hot-pivot MUST succeed without being poisoned by gen 5,
    //     stopping gen 6 while gen 5 is still draining must succeed, and gen 5's guard dropping
    //     afterwards must NOT clobber gen 6's stopping state.
    let gen5_stopping_guard =
        crate::dictation::VoiceStoppingGuard::new(state.voice_stopping_gen.clone(), 5);
    state.voice_session_gen.store(6, Ordering::SeqCst);
    assert!(
        !state.is_current_voice_session_stopping(),
        "gen 5 draining must not mark active gen 6 as stopping"
    );
    assert!(
        crate::dictation::maybe_start_ask_keyword_listener(&state, 6, Some(fake_win.clone())),
        "rapid follow-up session N+1 must not be blocked by gen N draining its stop handle"
    );
    crate::dictation::abort_ask_keyword_listener(&state);
    let live_card_gen6 = state.upsert_card(HudCard::new(
        "Dictating",
        None,
        "",
        "voice",
        HudCardStatus::Streaming,
    ));
    let stop_gen6 = Arc::new(AtomicBool::new(false));
    *state.live_dictation.lock() = Some(make_live(stop_gen6.clone(), &live_card_gen6.id));
    {
        let mut guard = crate::dictation::DisarmAskSendHotkeyGuard::new(
            state.clone(),
            crate::dictation::VoiceSendSessionSlot::LiveDictation,
            stop_gen6.clone(),
        );
        let pivoted = crate::dictation::hot_pivot_live_dictation_to_wake_word_ask(
            &state,
            &stop_gen6,
            &live_card_gen6.id,
            &mut guard,
            Some(fake_win.clone()),
            "Bugle".to_string(),
            Some("follow-up question".to_string()),
            false,
        );
        assert!(
            pivoted,
            "hot-pivot for gen N+1 must succeed even while gen N stop is still draining"
        );
    }
    let gen6_ask_card_id = state
        .ask_keyword_listener
        .lock()
        .as_ref()
        .expect("gen 6 ask_keyword_listener must be installed")
        .card_id
        .clone();
    // Stopping gen 6 while gen 5 is still draining (`voice_stopping_gen == 5`) must succeed
    // synchronously and dismiss gen 6's Ask HUD card.
    crate::dictation::spawn_stop_voice_and_route(state.clone());
    assert!(
        state.ask_keyword_listener.lock().is_none(),
        "stopping gen N+1 while gen N drains must synchronously claim gen N+1's slot"
    );
    for _ in 0..40 {
        if !state.cards.read().iter().any(|c| c.id == gen6_ask_card_id)
            && !state.is_voice_stopping()
        {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
    }
    assert!(
        !state.cards.read().iter().any(|c| c.id == gen6_ask_card_id),
        "gen 6 stop while gen 5 drained must dismiss gen 6's Ask HUD card"
    );
    // Deterministically verify that dropping an older gen's VoiceStoppingGuard never clears
    // a newer gen's active stopping state.
    state.voice_stopping_gen.store(6, Ordering::SeqCst);
    drop(gen5_stopping_guard);
    assert!(
        state.is_voice_stopping_for_gen(6),
        "dropping older gen 5 VoiceStoppingGuard must not clear newer gen 6 stopping state"
    );
    state
        .voice_stopping_gen
        .store(crate::VOICE_STOPPING_GEN_IDLE, Ordering::SeqCst);

    // 2. Normal atomic handoff (idle), followed immediately by `spawn_stop_voice_and_route`:
    //    `live_dictation` becomes None, `ask_keyword_listener` is installed with
    //    `wake_word_triggered == true`, old live card is dismissed, and
    //    `spawn_stop_voice_and_route` synchronously claims `ask_keyword_listener` and dismisses
    //    its Ask HUD card.
    state.voice_session_gen.store(7, Ordering::SeqCst);
    let live_card_2 = state.upsert_card(HudCard::new(
        "Dictating",
        None,
        "",
        "voice",
        HudCardStatus::Streaming,
    ));
    let stop_2 = Arc::new(AtomicBool::new(false));
    *state.live_dictation.lock() = Some(make_live(stop_2.clone(), &live_card_2.id));
    {
        let mut guard = crate::dictation::DisarmAskSendHotkeyGuard::new(
            state.clone(),
            crate::dictation::VoiceSendSessionSlot::LiveDictation,
            stop_2.clone(),
        );
        let pivoted = crate::dictation::hot_pivot_live_dictation_to_wake_word_ask(
            &state,
            &stop_2,
            &live_card_2.id,
            &mut guard,
            Some(fake_win),
            "Bugle".to_string(),
            Some("summarize this".to_string()),
            false,
        );
        assert!(pivoted, "hot-pivot must succeed when idle on LocalWhisper");
    }
    assert!(state.live_dictation.lock().is_none());
    let ask_card_id = {
        let guard = state.ask_keyword_listener.lock();
        let listener = guard
            .as_ref()
            .expect("ask_keyword_listener must be installed atomically");
        assert!(listener.wake_word_triggered);
        listener.card_id.clone()
    };
    assert!(
        !state.cards.read().iter().any(|c| c.id == live_card_2.id),
        "old live dictation card must be dismissed on successful pivot"
    );
    assert!(state.cards.read().iter().any(|c| c.id == ask_card_id));

    crate::dictation::spawn_stop_voice_and_route(state.clone());
    assert!(
        state.ask_keyword_listener.lock().is_none(),
        "spawn_stop_voice_and_route must synchronously take ask_keyword_listener"
    );
    // Allow spawned stop task (which sees `!audio.is_recording()`) to drop its DismissCardGuard.
    for _ in 0..40 {
        if !state.is_voice_stopping()
            && !state.cards.read().iter().any(|c| c.id == ask_card_id)
        {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
    }
    assert!(
        !state.cards.read().iter().any(|c| c.id == ask_card_id),
        "Ask HUD card must be dismissed when stop runs right after hot-pivot"
    );

    // 3. Defense-in-depth: AskKeywordListener self-exit (without external stopper) cleans up
    //    both its slot and its Streaming card via DisarmAskSendHotkeyGuard::drop.
    let orphan_card = state.upsert_card(HudCard::new(
        "Ask HUD",
        None,
        "",
        "ask-listening",
        HudCardStatus::Streaming,
    ));
    let orphan_stop = Arc::new(AtomicBool::new(false));
    *state.ask_keyword_listener.lock() = Some(crate::AskKeywordListenerSession {
        stop_flag: orphan_stop.clone(),
        cancel_auto_send_requested: Arc::new(AtomicBool::new(false)),
        card_id: orphan_card.id.clone(),
        wake_word_triggered: true,
        handle: tauri::async_runtime::spawn(async {}),
    });
    {
        let _guard = crate::dictation::DisarmAskSendHotkeyGuard::new(
            state.clone(),
            crate::dictation::VoiceSendSessionSlot::AskKeywordListener,
            orphan_stop,
        );
    }
    assert!(state.ask_keyword_listener.lock().is_none());
    assert!(
        !state.cards.read().iter().any(|c| c.id == orphan_card.id),
        "self-exiting AskKeywordListener guard must dismiss its Streaming card"
    );
}

#[test]
fn foreground_busy_reasons_covers_dictation_pending_send_and_mid_send() {
    let tmp = TempTestDir::new("bugle-foreground-busy-test");
    let state = make_isolated_test_app_state(tmp.path());

    // 1. Fresh idle state reports zero busy reasons.
    assert!(
        state.foreground_busy_reasons().is_empty(),
        "idle state should not block dev hot-swap"
    );

    // 2. Active dictation (utterance in progress) reports "dictation".
    state
        .dictation_priority_count
        .store(1, Ordering::SeqCst);
    assert_eq!(state.foreground_busy_reasons(), vec!["dictation"]);
    state
        .dictation_priority_count
        .store(0, Ordering::SeqCst);
    assert!(state.foreground_busy_reasons().is_empty());

    // 3. Before sending: Smart Auto-Submit / Ask Auto-Send countdown ring reports "pending_send".
    let mut countdown_card = HudCard::new(
        "Voice Type",
        None,
        "Run the unit tests",
        "dictation",
        HudCardStatus::Done,
    );
    countdown_card.metadata = serde_json::json!({
        "autoSendCountdown": { "totalMs": 3200, "startedAtMs": 12345 }
    });
    let inserted = state.upsert_card(countdown_card);
    assert_eq!(state.foreground_busy_reasons(), vec!["pending_send"]);

    // Clearing the countdown metadata returns to idle.
    state.dismiss_card(&inserted.id);
    assert!(state.foreground_busy_reasons().is_empty());

    // 4. Before sending: Ask prompt bar focus and PTT release transition report "pending_send".
    state.prompt_bar_focused.store(true, Ordering::Relaxed);
    assert_eq!(state.foreground_busy_reasons(), vec!["pending_send"]);
    state.prompt_bar_focused.store(false, Ordering::Relaxed);
    state.ptt_release_pending.store(true, Ordering::SeqCst);
    assert_eq!(state.foreground_busy_reasons(), vec!["pending_send"]);
    state.ptt_release_pending.store(false, Ordering::SeqCst);
    assert!(state.foreground_busy_reasons().is_empty());

    // 5. Mid-send: RAII OutboundSendGuard reports "sending" (including nested guards) and clears on drop.
    {
        let outer = state.enter_outbound_send();
        assert_eq!(state.foreground_busy_reasons(), vec!["sending"]);
        {
            let inner = state.enter_outbound_send();
            assert_eq!(state.foreground_busy_reasons(), vec!["sending"]);
            drop(inner);
        }
        assert_eq!(
            state.foreground_busy_reasons(),
            vec!["sending"],
            "outer send guard must keep sending active until all outbound submits finish"
        );
        drop(outer);
    }
    assert!(
        state.foreground_busy_reasons().is_empty(),
        "dropping all send guards must return to idle"
    );

    // 6. Voice drain / TTS playback also defer hot-swap.
    state.voice_stopping_gen.store(7, Ordering::SeqCst);
    *state.tts_active_card_id.lock() = Some("card-1".to_string());
    let reasons = state.foreground_busy_reasons();
    assert!(reasons.contains(&"voice_stop".to_string()));
    assert!(reasons.contains(&"tts".to_string()));
    state
        .voice_stopping_gen
        .store(crate::VOICE_STOPPING_GEN_IDLE, Ordering::SeqCst);
    *state.tts_active_card_id.lock() = None;
    assert!(state.foreground_busy_reasons().is_empty());
}

#[test]
fn shutdown_cleanup_is_idempotent_and_strictly_bounded() {
    let tmp = TempTestDir::new("hud-shutdown-cleanup-bounded");
    let state = make_isolated_test_app_state(tmp.path());

    assert!(!state.shutdown_started.load(Ordering::SeqCst));
    state.call_mode_active.store(true, Ordering::SeqCst);

    let t0 = std::time::Instant::now();
    crate::background::shutdown_cleanup(&state);
    let first_elapsed = t0.elapsed();

    assert!(state.shutdown_started.load(Ordering::SeqCst));
    assert!(!state.call_mode_active.load(Ordering::SeqCst));
    assert!(
        first_elapsed < std::time::Duration::from_millis(750),
        "first shutdown_cleanup must remain well below macOS AppKit termination watchdogs (elapsed={first_elapsed:?})"
    );

    // Second invocation (e.g. tray Quit followed by RunEvent::Exit) must short-circuit as a no-op
    // rather than re-running teardown.
    state.call_mode_active.store(true, Ordering::SeqCst);
    let t1 = std::time::Instant::now();
    crate::background::shutdown_cleanup(&state);
    let second_elapsed = t1.elapsed();
    assert!(
        state.call_mode_active.load(Ordering::SeqCst),
        "repeated shutdown_cleanup must short-circuit without re-running teardown"
    );
    assert!(
        second_elapsed < std::time::Duration::from_millis(20),
        "repeated shutdown_cleanup must return immediately (elapsed={second_elapsed:?})"
    );
}
