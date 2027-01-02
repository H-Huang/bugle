pub mod diff;
pub mod memory;
pub mod perf;
pub mod privacy;
pub mod routing;
pub mod triggers;

pub use diff::{compute_added_lines, token_change_ratio, ChangeDetector};
pub use perf::{
    global_pipeline_perf, PipelinePerfSnapshot, PipelinePerfTracker, PipelineStageStats,
    PipelineTickSample, StageLatencySummary, SLOW_TICK_THRESHOLD_MS,
};
pub use memory::store;
pub use memory::{
    alias_fingerprint, build_deterministic_thread_card, clean_screen_excerpt, count_shortcut_keys,
    default_clips_dir, export_pinned_session_clip, export_retroactive_clip, extract_json_object,
    extract_scrubbed_url_path, extract_url_domain, fnv1a_hex, is_cloud_sync_eligible_path,
    parse_and_render_llm_work_brief, parse_llm_thread_card_json, parse_memory_query,
    render_deterministic_work_brief, retrieve_dashcam_context,
    retrieve_dashcam_context_with_options, sanitize_fts_query, scrub_trace_text,
    should_auto_rename_thread, token_jaccard, CachedWorkBrief, CaptureTrigger, ContextStore,
    DevCrashAnalyticsSummary, DevCrashCommitBucket, DevCrashRow, DevCrashSignatureBucket,
    DevFlagRow, DevFrictionAnalyticsSummary, DevFrictionBucketStats, DevFrictionSignalRow,
    DevSessionRow, DevUtteranceRow, ExportClipOptions, HotUiMoment, HotUiMomentSummary,
    McpClientUsageStats,
    McpDailyUsageBucket, McpToolEventRow, McpToolUsageAnalyticsSummary, McpToolUsageBucketStats,
    MemoryDbTableCounts, MemoryQueryIntent, ParsedMemoryQuery, PruneReport,
    RetrievedMemoryContext, ShortcutUsageAnalyticsSummary, ShortcutUsageBucketStats,
    ShortcutUsageEventRow, ThreadCatchupCard, TraceExportManifest, TraceExportOptions,
    TraceExportPreview, TraceExportResult, TraceRedactionSample, TranscriptSessionContext,
    TranscriptSessionIngestOutcome, WorkBriefBuildData, WorkEpisodeDetail,
    WorkEpisodeExportRecord, WorkEpisodeRow, WorkEventInput, WorkEventRow, WorkstreamSummaryItem,
    DEFAULT_DEV_TELEMETRY_RETENTION_DAYS, DEFAULT_TRANSCRIPT_SESSIONS_MAX_BYTES,
    DEFAULT_TRANSCRIPT_SESSIONS_MAX_COUNT, DEFAULT_TRANSCRIPT_SESSIONS_RETENTION_DAYS,
    EPISODE_IDLE_GAP_MS, MAX_HOT_MOMENTS, MAX_HOT_MOMENT_AGE_SECS, MAX_HOT_MOMENT_BYTES,
    MCP_SLOW_CALL_ANALYTICS_THRESHOLD_MS, TRACE_EXPORT_SCHEMA_VERSION,
};
pub use privacy::PrivacyGuard;
pub use routing::context_router as router;
pub use routing::context_router::{
    build_ollama_router_prompt, extract_workspace_project, is_coding_agent_input_window,
    parse_ollama_decision, refine_decision_with_ollama, resolve_workspace_subject,
    route_context_local, window_context_key, window_display_label, ContextDecision,
    ContextOverride, ContextRouteInput, ContextRoutingSource, ContextWindowChoice,
    RecentWindowBuffer, RecentWindowEntry, SentContextRecord, SentContextTracker,
    TranscriptAttachment, WorkspaceSubject,
};
pub use routing::tool_router::{
    detect_active_meeting_from_activity, evaluate_active_tools, is_coding_or_text_window,
    is_dedicated_meeting_audio_app, is_ignored_audio_app, is_meeting_compatible_audio_app,
    is_meeting_window, is_visible_meeting_window, resolve_dictation_style_preset,
    resolve_voice_app_dictate_with_hint, AdapterRouteHint, ContextSignals, HudScenario,
    ToolOverrides, ToolRouteState, VoiceHotkeyAction,
};
pub use triggers::{TriggerEngine, TriggerMatch};

use anyhow::Result;
use chrono::Utc;
use perception::{
    CaptureProbe, CapturedFrame, ExcludedWindow, OcrEngine, ScreenCapturer, WindowInspector,
};
use shared_types::{ActiveWindowInfo, ContextSnapshot, PrivacyConfig};
use uuid::Uuid;

/// Enumerates visible on-screen windows across connected displays and returns those matched by
/// `PrivacyGuard` so callers can capture the full display while excluding sensitive windows.
pub fn find_excluded_visible_windows(
    active_window: Option<&ActiveWindowInfo>,
    privacy: &PrivacyConfig,
) -> Vec<ExcludedWindow> {
    let windows = perception::list_visible_windows(active_window).unwrap_or_default();
    windows
        .iter()
        .filter(|w| PrivacyGuard::check(&w.to_active_window_info(), privacy).is_some())
        .map(ExcludedWindow::from_visible)
        .collect()
}

pub struct CollectionResult {
    pub snapshot: ContextSnapshot,
    pub frame: Option<CapturedFrame>,
    pub changed: bool,
    pub perf_tick: PipelineTickSample,
}

/// Returns true when the focused app is a web browser whose macOS Accessibility tree
/// typically exposes only toolbar/tab chrome (~500–1200 chars) rather than the rendered DOM body.
pub fn is_browser_app_name(app_name: &str) -> bool {
    let lower = app_name.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "google chrome"
            | "google chrome canary"
            | "chrome"
            | "chromium"
            | "safari"
            | "safari technology preview"
            | "arc"
            | "brave browser"
            | "brave"
            | "microsoft edge"
            | "edge"
            | "firefox"
            | "firefox developer edition"
            | "vivaldi"
            | "opera"
            | "zen"
            | "zen browser"
            | "orion"
    )
}

/// Minimum interval between repeated heavy Vision OCR passes for passive background Dashcam
/// captures when the user stays on the exact same app, window title, URL, and context key (e.g.
/// watching a video, streaming agent output, or typing in an IDE). App/tab/URL/pane changes,
/// forced Ask captures, and major visual jumps (modals/drawers/page changes) bypass this immediately.
const BACKGROUND_OCR_COOLDOWN_SECS: i64 = 20;
/// Minimum interval between persistent Tier-3 SQLite + JPEG Dashcam snapshots while staying on
/// the exact same `(app_name, window_title, url, context_key)` during passive background polling.
/// Rapid visual changes within this window are still captured at full speed into the Tier-1
/// in-RAM `HotUiMoment` ring (`get_recent_moments` + contact sheets) without flooding `memory.db`,
/// FTS5 search, or `frames/` with near-duplicate JPEGs.
const SAME_WINDOW_PERSIST_COOLDOWN_SECS: i64 = 12;
/// Visual dHash Hamming distance (>= 25% of 64 bits) that indicates a major layout transition
/// (modal, drawer, full page change) even when `(app_name, window_title, url, context_key)` stayed
/// unchanged — wakes up OCR immediately without firing on small scrolls/cursor/video motion.
const VISUAL_OCR_WAKEUP_HAMMING: u32 = 16;

fn is_same_window_identity(prev: &ContextSnapshot, cur: &ContextSnapshot) -> bool {
    prev.window.app_name == cur.window.app_name
        && prev.window.window_title == cur.window.window_title
        && prev.window.url == cur.window.url
        && prev.window.context_key == cur.window.context_key
}

fn should_persist_snapshot(
    prev: Option<&ContextSnapshot>,
    cur: &ContextSnapshot,
    force_capture: bool,
    trigger_kind: &str,
) -> bool {
    if force_capture {
        return true;
    }
    if matches!(
        trigger_kind,
        "app_switch" | "manual" | "auto_next" | "attention_jump"
    ) {
        return true;
    }
    let Some(p) = prev else {
        return true;
    };
    if p.redacted != cur.redacted || !is_same_window_identity(p, cur) {
        return true;
    }
    let elapsed = cur.timestamp.signed_duration_since(p.timestamp);
    elapsed < chrono::Duration::zero()
        || elapsed >= chrono::Duration::seconds(SAME_WINDOW_PERSIST_COOLDOWN_SECS)
}

/// Returns cached non-empty OCR text when a non-forced capture (`force_capture == false`)
/// lands on the exact same window identity AND exact same 64-bit dHash (`hd == 0`) as either
/// the most recent OCR execution or the latest persisted snapshot. Prevents duplicate Vision
/// OCR passes on unchanged pixels even when `trigger.force_ocr` is true (e.g. an `app_switch`
/// burst landing right after a watcher tick already OCR'd the same frame).
fn cached_identical_hash_ocr(
    prev: Option<&ContextSnapshot>,
    last_ocr: Option<&store::CachedOcrRun>,
    cur: &ContextSnapshot,
    force_capture: bool,
) -> Option<String> {
    if force_capture {
        return None;
    }
    let cur_hash = cur.image_hash?;
    if let Some(cached) = last_ocr {
        if cached.image_hash == Some(cur_hash) {
            if let Some(text) = cached.ocr_text.as_deref().filter(|s| !s.trim().is_empty()) {
                return Some(text.to_string());
            }
        }
    }
    if let Some(p) = prev {
        if !p.redacted && is_same_window_identity(p, cur) && p.image_hash == Some(cur_hash) {
            if let Some(text) = p.ocr_text.as_deref().filter(|s| !s.trim().is_empty()) {
                return Some(text.to_string());
            }
        }
    }
    None
}

fn should_reuse_prev_ocr(
    prev: Option<&ContextSnapshot>,
    cur: &ContextSnapshot,
    last_ocr_ts: Option<chrono::DateTime<Utc>>,
    force_ocr: bool,
) -> bool {
    if force_ocr {
        return false;
    }
    let Some(p) = prev else {
        return false;
    };
    if p.redacted || p.ocr_text.is_none() {
        return false;
    }
    if !is_same_window_identity(p, cur) {
        return false;
    }
    // If pixels jumped substantially on the same URL/title/context (e.g. modal, drawer, full page
    // transition), wake OCR immediately so transient UI becomes searchable in memory.
    if let (Some(h1), Some(h2)) = (p.image_hash, cur.image_hash) {
        if perception::hamming_distance(h1, h2) >= VISUAL_OCR_WAKEUP_HAMMING {
            return false;
        }
    }
    // Check elapsed time since Vision OCR *actually ran* for this window (not `prev.timestamp`),
    // so continuous visual changes every few seconds never infinitely reset the cooldown timer.
    let Some(ocr_ts) = last_ocr_ts else {
        return false;
    };
    let elapsed = cur.timestamp.signed_duration_since(ocr_ts);
    elapsed >= chrono::Duration::zero()
        && elapsed < chrono::Duration::seconds(BACKGROUND_OCR_COOLDOWN_SECS)
}

/// Decides whether on-device Vision OCR should run for a captured snapshot.
///
/// Ordinary native apps with >=300 chars of AX text skip redundant OCR, while web browsers
/// (whose AX tree without `AXEnhancedUserInterface` only contains toolbar/tab labels, not page
/// content) run OCR on forced Ask captures and whenever AX text is toolbar-sized (<1600 chars).
fn should_run_ocr(app_name: &str, ax_text: Option<&str>, force_capture: bool) -> bool {
    let ax_len = ax_text.map(str::len).unwrap_or(0);
    if ax_len < 300 {
        return true;
    }
    if is_browser_app_name(app_name) {
        return force_capture || ax_len < 1600;
    }
    false
}

/// Captures active window metadata, enforces PrivacyGuard, captures screenshot,
/// runs Tier 0 diffing, and conditionally runs local OCR when AX text is sparse.
#[allow(clippy::too_many_arguments)]
pub fn collect_context_snapshot(
    inspector: &dyn WindowInspector,
    capturer: &dyn ScreenCapturer,
    ocr: &dyn OcrEngine,
    privacy: &PrivacyConfig,
    store: &ContextStore,
    detector: &ChangeDetector,
    enable_ocr: bool,
    force_capture: bool,
) -> Result<CollectionResult> {
    let trigger = if force_capture {
        CaptureTrigger::manual()
    } else {
        CaptureTrigger::poll()
    };
    collect_context_snapshot_with_trigger(
        inspector,
        capturer,
        ocr,
        privacy,
        store,
        detector,
        enable_ocr,
        force_capture,
        &trigger,
    )
}

/// Trigger-aware variant of `collect_context_snapshot` that tags Tier-1 in-RAM `HotUiMoment`
/// entries with what caused the capture (`click`, `app_switch`, `shortcut`, `poll`, `manual`)
/// and computes a concise line-level `added_text` diff against the previous snapshot.
#[allow(clippy::too_many_arguments)]
pub fn collect_context_snapshot_with_trigger(
    inspector: &dyn WindowInspector,
    capturer: &dyn ScreenCapturer,
    ocr: &dyn OcrEngine,
    privacy: &PrivacyConfig,
    store: &ContextStore,
    detector: &ChangeDetector,
    enable_ocr: bool,
    force_capture: bool,
    trigger: &CaptureTrigger,
) -> Result<CollectionResult> {
    let tick_start = std::time::Instant::now();
    let need_url_for_privacy = !privacy.blocked_url_patterns.is_empty() || privacy.pause_on_incognito;
    if inspector.is_secure_event_input_enabled() {
        let inspect_start = std::time::Instant::now();
        let info = inspector.inspect_focused_window_basic();
        let inspect_ms = inspect_start.elapsed().as_secs_f64() * 1000.0;
        let app_name = info.app_name.clone();
        let mut snap = ContextSnapshot::redacted(
            info,
            "Secure Event Input active (password or protected input)".to_string(),
        );
        snap.recent_transcripts = store.recent_transcripts(8);
        let prev = store.latest_snapshot();
        let changed = detector.has_changed(prev.as_ref(), &snap);
        let mut store_ms = 0.0;
        if changed || force_capture {
            let store_start = std::time::Instant::now();
            store.push_snapshot(snap.clone());
            store_ms = store_start.elapsed().as_secs_f64() * 1000.0;
        }
        let perf_tick = PipelineTickSample {
            ts_ms: Utc::now().timestamp_millis(),
            force_capture,
            outcome: "redacted".to_string(),
            app_name,
            total_ms: tick_start.elapsed().as_secs_f64() * 1000.0,
            inspect_ms,
            store_ms,
            ..Default::default()
        };
        global_pipeline_perf().record_tick(perf_tick.clone(), false, false);
        return Ok(CollectionResult {
            snapshot: snap,
            frame: None,
            changed,
            perf_tick,
        });
    }
    let inspect_start = std::time::Instant::now();
    let (mut win_ctx, pre_block_reason) = inspector.inspect_active_window_guarded(
        need_url_for_privacy,
        &|info| PrivacyGuard::check(info, privacy),
    )?;
    let inspect_ms = inspect_start.elapsed().as_secs_f64() * 1000.0;

    // If the user clicked inside Computer HUD itself (e.g. clicking Snap & Ask),
    // preserve the last non-HUD window metadata so context describes what's underneath the HUD.
    // Crucially, if the previous snapshot was already redacted (which cleared its title/URL),
    // preserve its redaction reason so focusing the HUD never bypasses PrivacyGuard!
    let mut hud_self_focused = false;
    let mut prev_redaction_reason: Option<String> = None;
    if win_ctx.info.pid == Some(std::process::id())
        || (pre_block_reason.is_none()
            && win_ctx.info.app_name.trim().is_empty()
            && win_ctx.info.window_title.trim().is_empty())
    {
        hud_self_focused = true;
        // Never leak the HUD's own accessibility tree as the underlying app's text.
        win_ctx.ax_text = None;
        if let Some(prev) = store.latest_snapshot() {
            if prev.redacted {
                prev_redaction_reason = Some(
                    prev.redaction_reason
                        .unwrap_or_else(|| "Sensitive window".to_string()),
                );
            }
            if prev.window.pid != Some(std::process::id()) && !prev.window.app_name.is_empty() {
                win_ctx.info = prev.window;
            } else {
                win_ctx.info.app_name = "Active Display".to_string();
                win_ctx.info.window_title.clear();
                win_ctx.info.pid = None;
                win_ctx.info.bundle_id = None;
                win_ctx.info.url = None;
            }
        } else {
            win_ctx.info.app_name = "Active Display".to_string();
            win_ctx.info.window_title.clear();
            win_ctx.info.pid = None;
            win_ctx.info.bundle_id = None;
            win_ctx.info.url = None;
        }
    }

    let block_reason = if hud_self_focused {
        prev_redaction_reason.or_else(|| PrivacyGuard::check(&win_ctx.info, privacy))
    } else {
        pre_block_reason.or_else(|| PrivacyGuard::check(&win_ctx.info, privacy))
    };

    if let Some(reason) = block_reason {
        let app_name = win_ctx.info.app_name.clone();
        let mut snap = ContextSnapshot::redacted(win_ctx.info, reason);
        snap.recent_transcripts = store.recent_transcripts(8);
        let prev = store.latest_snapshot();
        let changed = detector.has_changed(prev.as_ref(), &snap);
        let mut store_ms = 0.0;
        if changed || force_capture {
            let store_start = std::time::Instant::now();
            store.push_snapshot(snap.clone());
            store_ms = store_start.elapsed().as_secs_f64() * 1000.0;
        }
        let perf_tick = PipelineTickSample {
            ts_ms: Utc::now().timestamp_millis(),
            force_capture,
            outcome: "redacted".to_string(),
            app_name,
            total_ms: tick_start.elapsed().as_secs_f64() * 1000.0,
            inspect_ms,
            store_ms,
            ..Default::default()
        };
        global_pipeline_perf().record_tick(perf_tick.clone(), false, false);
        return Ok(CollectionResult {
            snapshot: snap,
            frame: None,
            changed,
            perf_tick,
        });
    }

    // Scrub secrets, tokens, private keys, and sensitive PII from window metadata and AX text
    // BEFORE Tier-0 dHash skip, ChangeDetector comparison, and OCR cooldown keys so URLs with
    // redacted query parameters (`?token=...`) compare identically across ticks instead of
    // thrashing capture & OCR every poll cycle.
    let redact_start = std::time::Instant::now();
    if !win_ctx.info.window_title.is_empty() {
        win_ctx.info.window_title =
            shared_types::redact::redact_secrets_and_pii(&win_ctx.info.window_title);
    }
    if let Some(url) = win_ctx.info.url.as_deref() {
        win_ctx.info.url = Some(shared_types::redact::redact_url(url));
    }
    if let Some(label) = win_ctx.info.context_label.as_deref() {
        win_ctx.info.context_label = Some(shared_types::redact::redact_secrets_and_pii(label));
    }
    if let Some(key) = win_ctx.info.context_key.as_deref() {
        win_ctx.info.context_key = Some(shared_types::redact::redact_secrets_and_pii(key));
    }
    if let Some(focused) = win_ctx.info.focused_element_label.as_deref() {
        win_ctx.info.focused_element_label =
            Some(shared_types::redact::redact_secrets_and_pii(focused));
    }
    if let Some(ax) = win_ctx.ax_text.as_deref() {
        win_ctx.ax_text = Some(shared_types::redact::redact_secrets_and_pii(ax));
    }
    let pre_redact_ms = redact_start.elapsed().as_secs_f64() * 1000.0;

    let prev = store.latest_snapshot();

    // Fast Tier-0 shortcut: when background watching (force_capture == false) and window metadata
    // + raw AX text haven't changed from `prev`, probe the display's 64-bit dHash (~2µs) BEFORE
    // paying for image resizing, JPEG encoding, thumbnail generation, OCR, or disk writes.
    let meta_or_ax_changed = match prev.as_ref() {
        None => true,
        Some(p) => {
            p.redacted
                || p.window.app_name != win_ctx.info.app_name
                || p.window.window_title != win_ctx.info.window_title
                || p.window.url != win_ctx.info.url
                || p.window.context_key != win_ctx.info.context_key
                || token_change_ratio(
                    p.ax_text.as_deref().unwrap_or(""),
                    win_ctx.ax_text.as_deref().unwrap_or(""),
                ) >= detector.text_change_threshold
        }
    };

    // Multi-window privacy: keep full-display capture while automatically excluding any visible
    // sensitive windows (e.g. 1Password, Keychain, Incognito, banking tabs, SecurityAgent) via
    // ScreenCaptureKit `excludingWindows` (macOS) or pixel-rect masking (Windows/Linux).
    let exclude_start = std::time::Instant::now();
    let excluded_windows = if cfg!(test) {
        Vec::new()
    } else {
        find_excluded_visible_windows(Some(&win_ctx.info), privacy)
    };
    let exclude_windows_ms = exclude_start.elapsed().as_secs_f64() * 1000.0;

    let capture_start = std::time::Instant::now();
    let frame = if !force_capture && !meta_or_ax_changed {
        let prev_hash = prev.as_ref().and_then(|p| p.image_hash);
        match capturer.capture_if_changed_with_exclusions(
            Some(&win_ctx.info),
            prev_hash,
            detector.image_hash_threshold,
            &excluded_windows,
        ) {
            Ok(CaptureProbe::Unchanged { .. }) => {
                let capture_ms = capture_start.elapsed().as_secs_f64() * 1000.0;
                if let Some(prev_snap) = prev {
                    let perf_tick = PipelineTickSample {
                        ts_ms: Utc::now().timestamp_millis(),
                        force_capture,
                        outcome: "unchanged_probe".to_string(),
                        app_name: prev_snap.window.app_name.clone(),
                        total_ms: tick_start.elapsed().as_secs_f64() * 1000.0,
                        inspect_ms,
                        exclude_windows_ms,
                        capture_ms,
                        ..Default::default()
                    };
                    global_pipeline_perf().record_tick(perf_tick.clone(), false, false);
                    return Ok(CollectionResult {
                        snapshot: prev_snap,
                        frame: None,
                        changed: false,
                        perf_tick,
                    });
                }
                None
            }
            Ok(CaptureProbe::Captured(f)) => Some(f),
            Err(_) => None,
        }
    } else {
        capturer
            .capture_active_with_exclusions(Some(&win_ctx.info), &excluded_windows)
            .ok()
    };
    let capture_ms = capture_start.elapsed().as_secs_f64() * 1000.0;

    // Quick pre-OCR check to avoid running OCR on completely unchanged frames during background watching.
    // Leave `combined_text` empty until after OCR so `ChangeDetector` compares raw `ax_text` vs `prev.ax_text`.
    let mut snapshot = ContextSnapshot {
        id: Uuid::new_v4(),
        timestamp: Utc::now(),
        window: win_ctx.info,
        ax_text: win_ctx.ax_text,
        ocr_text: None,
        combined_text: String::new(),
        image_hash: frame.as_ref().map(|f| f.image_hash),
        screenshot_path: frame.as_ref().and_then(|f| f.saved_path.clone()),
        screenshot_thumb_base64: frame.as_ref().and_then(|f| f.thumb_base64.clone()),
        screenshot_mime: frame.as_ref().map(|f| f.mime_type.clone()),
        screenshot_width: frame.as_ref().map(|f| f.width),
        screenshot_height: frame.as_ref().map(|f| f.height),
        recent_transcripts: store.recent_transcripts(8),
        redacted: false,
        redaction_reason: None,
        watcher_summary: None,
    };

    // Avoid re-running `token_change_ratio` on `ax_text` a second time: `meta_or_ax_changed`
    // already checked `prev.is_none()`, `redacted`, `app_name`, `window_title`, `url`, and
    // `ax_text` token diff. When it is `false`, only a visual `image_hash` change can trigger.
    let changed = force_capture
        || meta_or_ax_changed
        || match (prev.as_ref().and_then(|p| p.image_hash), snapshot.image_hash) {
            (Some(h1), Some(h2)) => {
                perception::hamming_distance(h1, h2) >= detector.image_hash_threshold
            }
            (None, Some(_)) => true,
            _ => false,
        };

    let persist_snapshot =
        changed && should_persist_snapshot(prev.as_ref(), &snapshot, force_capture, &trigger.kind);

    let mut ocr_ms = 0.0;
    let mut ocr_ran = false;
    let mut ocr_reused = false;
    let force_ocr = force_capture || trigger.force_ocr;
    let major_visual_jump = match (prev.as_ref().and_then(|p| p.image_hash), snapshot.image_hash) {
        (Some(h1), Some(h2)) => {
            perception::hamming_distance(h1, h2) >= VISUAL_OCR_WAKEUP_HAMMING
        }
        _ => false,
    };
    let is_interaction_ocr_wakeup =
        matches!(trigger.kind.as_str(), "click" | "shortcut") && major_visual_jump;
    let last_ocr = store.last_ocr_run_for(
        &snapshot.window.app_name,
        &snapshot.window.window_title,
        snapshot.window.url.as_deref(),
        snapshot.window.context_key.as_deref(),
    );
    if (persist_snapshot || (changed && (force_ocr || is_interaction_ocr_wakeup)))
        && enable_ocr
        && should_run_ocr(
            &snapshot.window.app_name,
            snapshot.ax_text.as_deref(),
            force_ocr,
        )
    {
        if let Some(reused) =
            cached_identical_hash_ocr(prev.as_ref(), last_ocr.as_ref(), &snapshot, force_capture)
        {
            snapshot.ocr_text = Some(reused);
            ocr_reused = true;
        } else if should_reuse_prev_ocr(
            prev.as_ref(),
            &snapshot,
            last_ocr.as_ref().map(|r| r.timestamp),
            force_ocr,
        ) {
            snapshot.ocr_text = last_ocr
                .as_ref()
                .and_then(|r| r.ocr_text.clone())
                .or_else(|| prev.as_ref().and_then(|p| p.ocr_text.clone()));
            ocr_reused = true;
        } else if let Some(f) = &frame {
            let ocr_start = std::time::Instant::now();
            ocr_ran = true;
            if let Ok(ocr_opt) = ocr.extract_text(&f.bytes) {
                let scrubbed_ocr = ocr_opt
                    .as_deref()
                    .map(shared_types::redact::redact_secrets_and_pii);
                store.record_ocr_run(
                    &snapshot.window.app_name,
                    &snapshot.window.window_title,
                    snapshot.window.url.as_deref(),
                    snapshot.window.context_key.as_deref(),
                    snapshot.timestamp,
                    snapshot.image_hash,
                    scrubbed_ocr.clone(),
                );
                snapshot.ocr_text = scrubbed_ocr;
            }
            ocr_ms = ocr_start.elapsed().as_secs_f64() * 1000.0;
        }
    } else if !persist_snapshot {
        // Carry forward the latest same-window OCR text for Tier-1 Hot UI Moment excerpts
        // (and unchanged snapshots) without burning heavy Vision OCR on rapid same-window motion.
        let prev_same_window_ocr = prev
            .as_ref()
            .filter(|p| !p.redacted && is_same_window_identity(p, &snapshot))
            .and_then(|p| p.ocr_text.clone());
        if let Some(prev_ocr) = last_ocr.and_then(|r| r.ocr_text).or(prev_same_window_ocr) {
            snapshot.ocr_text = Some(prev_ocr);
            ocr_reused = true;
        }
    }

    // Scrub OCR text (window_title, url, and ax_text were already scrubbed above before
    // Tier-0 / ChangeDetector / OCR-cooldown checks).
    let post_redact_start = std::time::Instant::now();
    if let Some(ocr_t) = snapshot.ocr_text.as_deref() {
        snapshot.ocr_text = Some(shared_types::redact::redact_secrets_and_pii(ocr_t));
    }

    snapshot.combined_text = merge_text_sources(
        &snapshot.window.app_name,
        &snapshot.window.window_title,
        snapshot.window.url.as_deref(),
        snapshot.ax_text.as_deref(),
        snapshot.ocr_text.as_deref(),
    );
    let redact_ms = pre_redact_ms + post_redact_start.elapsed().as_secs_f64() * 1000.0;

    let mut store_ms = 0.0;
    if persist_snapshot {
        let store_start = std::time::Instant::now();
        store.push_snapshot(snapshot.clone());
        store_ms = store_start.elapsed().as_secs_f64() * 1000.0;
    } else if let Some(saved_path) = snapshot.screenshot_path.take() {
        // Avoid leaking an unstored freshly captured JPEG in `frames_dir` when a pass
        // concludes `!changed` or buffers into Tier-1 RAM `HotUiMoment` only.
        let is_same_as_prev = prev
            .as_ref()
            .and_then(|p| p.screenshot_path.as_deref())
            == Some(saved_path.as_str());
        if !is_same_as_prev {
            let _ = std::fs::remove_file(&saved_path);
        }
    }

    // Push non-redacted captured frames into the Tier-1 in-RAM Hot UI Moment ring so agents can
    // inspect transient UI (clicks, modals, error toasts, fast switches) from the last 3 minutes
    // with instant contact sheets and line-level `added_text` diffs.
    let is_interaction_trigger = matches!(
        trigger.kind.as_str(),
        "click" | "app_switch" | "shortcut" | "manual" | "auto_next" | "attention_jump"
    );
    if !snapshot.redacted && (changed || is_interaction_trigger) {
        if let Some(ref f) = frame {
            if !f.bytes.is_empty() {
                let prev_text = prev
                    .as_ref()
                    .filter(|p| !p.redacted)
                    .map(|p| p.combined_text.as_str())
                    .unwrap_or("");
                let added_text = compute_added_lines(prev_text, &snapshot.combined_text, 600);
                let effective_trigger = if trigger.kind == "poll" && changed && !meta_or_ax_changed {
                    "visual_change".to_string()
                } else if trigger.kind.is_empty() {
                    "poll".to_string()
                } else {
                    trigger.kind.clone()
                };
                let scrubbed_trigger_label = trigger
                    .label
                    .as_deref()
                    .map(shared_types::redact::redact_secrets_and_pii);
                store.push_hot_moment(HotUiMoment {
                    id: snapshot.id.to_string(),
                    timestamp: snapshot.timestamp,
                    trigger: effective_trigger,
                    trigger_label: scrubbed_trigger_label,
                    app_name: snapshot.window.app_name.clone(),
                    window_title: snapshot.window.window_title.clone(),
                    url: snapshot.window.url.clone(),
                    context_label: snapshot.window.context_label.clone(),
                    added_text,
                    excerpt: clean_screen_excerpt(&snapshot.combined_text, 220),
                    image_hash: Some(f.image_hash),
                    image_mime: f.mime_type.clone(),
                    width: f.width,
                    height: f.height,
                    image_bytes: std::sync::Arc::new(f.bytes.clone()),
                });
            }
        }
    }

    let perf_tick = PipelineTickSample {
        ts_ms: Utc::now().timestamp_millis(),
        force_capture,
        outcome: if persist_snapshot {
            "changed".to_string()
        } else if changed {
            "hot_moment_only".to_string()
        } else {
            "unchanged_post_capture".to_string()
        },
        app_name: snapshot.window.app_name.clone(),
        total_ms: tick_start.elapsed().as_secs_f64() * 1000.0,
        inspect_ms,
        exclude_windows_ms,
        capture_ms,
        ocr_ms,
        redact_ms,
        store_ms,
    };
    global_pipeline_perf().record_tick(perf_tick.clone(), ocr_ran, ocr_reused);

    Ok(CollectionResult {
        snapshot,
        frame,
        changed: persist_snapshot,
        perf_tick,
    })
}

pub fn merge_text_sources(
    app: &str,
    title: &str,
    url: Option<&str>,
    ax: Option<&str>,
    ocr: Option<&str>,
) -> String {
    let mut parts = Vec::new();
    if !app.is_empty() && !title.is_empty() {
        parts.push(format!("Active App: {} — {}", app, title));
    } else if !app.is_empty() {
        parts.push(format!("Active App: {}", app));
    } else if !title.is_empty() {
        parts.push(format!("Active Window: {}", title));
    }
    if let Some(u) = url.filter(|s| !s.is_empty()) {
        parts.push(format!("URL: {u}"));
    }
    if let Some(a) = ax.filter(|s| !s.trim().is_empty()) {
        parts.push(format!("--- Accessibility Text ---\n{}", truncate(a, 5000)));
    }
    if let Some(o) = ocr.filter(|s| !s.trim().is_empty()) {
        parts.push(format!("--- OCR Text ---\n{}", truncate(o, 5000)));
    }
    parts.join("\n\n")
}

fn truncate(s: &str, max_chars: usize) -> &str {
    if s.len() <= max_chars {
        return s;
    }
    let mut idx = max_chars;
    while !s.is_char_boundary(idx) && idx > 0 {
        idx -= 1;
    }
    &s[..idx]
}

#[cfg(test)]
mod tests {
    use super::*;
    use perception::{CapturedFrame, WindowContext};
    use shared_types::ActiveWindowInfo;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct GuardedMockInspector {
        ax_dumped: AtomicBool,
    }

    impl WindowInspector for GuardedMockInspector {
        fn inspect_active_window(&self) -> Result<WindowContext> {
            self.ax_dumped.store(true, Ordering::SeqCst);
            Ok(WindowContext {
                info: ActiveWindowInfo {
                    app_name: "1Password".to_string(),
                    window_title: "Vault".to_string(),
                    ..Default::default()
                },
                ax_text: Some("SECRET-PASSWORD".to_string()),
            })
        }

        fn inspect_active_window_guarded(
            &self,
            _need_url_for_privacy: bool,
            is_blocked: &dyn Fn(&ActiveWindowInfo) -> Option<String>,
        ) -> Result<(WindowContext, Option<String>)> {
            let info = ActiveWindowInfo {
                app_name: "1Password".to_string(),
                window_title: "Vault".to_string(),
                ..Default::default()
            };
            if let Some(reason) = is_blocked(&info) {
                return Ok((WindowContext { info, ax_text: None }, Some(reason)));
            }
            Ok((self.inspect_active_window()?, None))
        }
    }

    struct PanicCapturer;
    impl ScreenCapturer for PanicCapturer {
        fn capture_active(&self, _window: Option<&ActiveWindowInfo>) -> Result<CapturedFrame> {
            panic!("capturer must not run on privacy-blocked apps");
        }
    }

    struct NoopOcr;
    impl OcrEngine for NoopOcr {
        fn extract_text(&self, _image_bytes: &[u8]) -> Result<Option<String>> {
            panic!("OCR must not run on privacy-blocked apps");
        }
    }

    #[test]
    fn privacy_blocked_app_never_triggers_ax_dump_or_capture() {
        let inspector = GuardedMockInspector {
            ax_dumped: AtomicBool::new(false),
        };
        let privacy = PrivacyConfig::default();
        let store = ContextStore::default();
        let detector = ChangeDetector::default();

        let res = collect_context_snapshot(
            &inspector,
            &PanicCapturer,
            &NoopOcr,
            &privacy,
            &store,
            &detector,
            true,
            true,
        )
        .expect("collect redacted snapshot");

        assert!(res.snapshot.redacted);
        assert!(res.snapshot.ax_text.is_none());
        assert!(
            !inspector.ax_dumped.load(Ordering::SeqCst),
            "AX tree dump must be skipped when PrivacyGuard blocks the app"
        );
    }

    #[test]
    fn secure_event_input_redacts_without_ax_dump_or_capture() {
        struct SecureInputInspector;
        impl WindowInspector for SecureInputInspector {
            fn is_secure_event_input_enabled(&self) -> bool {
                true
            }

            fn inspect_focused_window_basic(&self) -> ActiveWindowInfo {
                ActiveWindowInfo {
                    app_name: "Terminal".to_string(),
                    window_title: "sudo".to_string(),
                    ..Default::default()
                }
            }

            fn inspect_active_window(&self) -> Result<WindowContext> {
                panic!("AX inspection must not run while Secure Event Input is active");
            }
        }

        let privacy = PrivacyConfig::default();
        let store = ContextStore::default();
        let detector = ChangeDetector::default();

        let res = collect_context_snapshot(
            &SecureInputInspector,
            &PanicCapturer,
            &NoopOcr,
            &privacy,
            &store,
            &detector,
            true,
            true,
        )
        .expect("collect secure-input redacted snapshot");

        assert!(res.snapshot.redacted);
        assert!(res.frame.is_none());
        assert_eq!(res.perf_tick.outcome, "redacted");
        assert_eq!(
            res.snapshot.redaction_reason.as_deref(),
            Some("Secure Event Input active (password or protected input)")
        );
    }

    struct HudSelfFocusInspector;
    impl WindowInspector for HudSelfFocusInspector {
        fn inspect_active_window(&self) -> Result<WindowContext> {
            Ok(WindowContext {
                info: ActiveWindowInfo {
                    app_name: "Computer HUD".to_string(),
                    window_title: "Computer HUD".to_string(),
                    pid: Some(std::process::id()),
                    ..Default::default()
                },
                ax_text: Some("HUD UI".to_string()),
            })
        }
    }

    #[test]
    fn hud_self_focus_over_redacted_window_stays_redacted() {
        let privacy = PrivacyConfig::default();
        let store = ContextStore::default();
        let detector = ChangeDetector::default();

        // Simulate a browser tab redacted by URL/title (ContextSnapshot::redacted strips title + URL)
        let redacted_browser = ContextSnapshot::redacted(
            ActiveWindowInfo {
                app_name: "Google Chrome".to_string(),
                window_title: "Online Banking — Sign In".to_string(),
                pid: Some(999_999),
                url: Some("https://bank.example.com/login".to_string()),
                ..Default::default()
            },
            "Blocked URL pattern: bank",
        );
        store.push_snapshot(redacted_browser);

        let res = collect_context_snapshot(
            &HudSelfFocusInspector,
            &PanicCapturer,
            &NoopOcr,
            &privacy,
            &store,
            &detector,
            true,
            true,
        )
        .expect("collect snapshot while HUD is focused over redacted window");

        assert!(
            res.snapshot.redacted,
            "focusing the HUD over a URL/title-redacted browser tab must keep the snapshot redacted"
        );
        assert!(res.frame.is_none());
        assert_eq!(
            res.snapshot.redaction_reason.as_deref(),
            Some("Blocked URL pattern: bank")
        );
    }

    #[test]
    fn browser_toolbar_ax_text_still_triggers_ocr_for_page_content() {
        let chrome_toolbar_ax = "Back\nForward\nReload\nAddress and search bar\n".repeat(20);
        assert!(chrome_toolbar_ax.len() > 700);
        // Google Chrome's toolbar/tab AX text must still run Vision OCR to read actual webpage text.
        assert!(should_run_ocr("Google Chrome", Some(&chrome_toolbar_ax), false));
        assert!(should_run_ocr("Google Chrome", Some(&chrome_toolbar_ax), true));
        assert!(should_run_ocr("Safari", Some(&chrome_toolbar_ax), false));
        // Even large browser AX trees run OCR on explicit forced Ask captures.
        let large_ax = "x".repeat(2000);
        assert!(should_run_ocr("Google Chrome", Some(&large_ax), true));
        assert!(!should_run_ocr("Google Chrome", Some(&large_ax), false));
        // Native apps with rich AX text still skip redundant OCR.
        assert!(!should_run_ocr("Notes", Some(&chrome_toolbar_ax), false));
        assert!(!should_run_ocr("Notes", Some(&chrome_toolbar_ax), true));
        // Any app with sparse AX text (<300 chars) runs OCR.
        assert!(should_run_ocr("Orca", Some("● Orca"), false));
    }

    #[test]
    fn background_ocr_cooldown_reuses_same_window_ocr_and_runs_immediately_on_switch_or_force() {
        let now = Utc::now();
        let make = |app: &str, title: &str, url: Option<&str>, ts, ocr: Option<&str>| ContextSnapshot {
            id: Uuid::new_v4(),
            timestamp: ts,
            window: ActiveWindowInfo {
                app_name: app.to_string(),
                window_title: title.to_string(),
                url: url.map(str::to_string),
                ..Default::default()
            },
            ax_text: None,
            ocr_text: ocr.map(str::to_string),
            combined_text: String::new(),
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
        };

        let prev = make(
            "Google Chrome",
            "YouTube",
            Some("https://youtube.com/watch?v=1"),
            now,
            Some("video page text"),
        );
        // Same window 5s later in background -> reuse prev OCR instead of pinning CPU.
        let cur_same = make(
            "Google Chrome",
            "YouTube",
            Some("https://youtube.com/watch?v=1"),
            now + chrono::Duration::seconds(5),
            None,
        );
        assert!(should_reuse_prev_ocr(
            Some(&prev),
            &cur_same,
            Some(now),
            false
        ));
        // Forced Ask capture -> always run fresh OCR.
        assert!(!should_reuse_prev_ocr(
            Some(&prev),
            &cur_same,
            Some(now),
            true
        ));
        // Sliding-window regression: even if intermediate snapshots pushed at t=18s reused OCR,
        // once t=21s elapses since the actual `last_ocr_ts = now`, OCR must refresh (not starve).
        let prev_reused_at_18s = make(
            "Google Chrome",
            "YouTube",
            Some("https://youtube.com/watch?v=1"),
            now + chrono::Duration::seconds(18),
            Some("video page text"),
        );
        let cur_expired = make(
            "Google Chrome",
            "YouTube",
            Some("https://youtube.com/watch?v=1"),
            now + chrono::Duration::seconds(21),
            None,
        );
        assert!(!should_reuse_prev_ocr(
            Some(&prev_reused_at_18s),
            &cur_expired,
            Some(now),
            false
        ));
        // Tab / window title change -> run fresh OCR immediately.
        let cur_diff_tab = make(
            "Google Chrome",
            "GitHub PR #42",
            Some("https://github.com/org/repo/pull/42"),
            now + chrono::Duration::seconds(2),
            None,
        );
        assert!(!should_reuse_prev_ocr(
            Some(&prev),
            &cur_diff_tab,
            Some(now),
            false
        ));
    }

    #[test]
    fn collect_context_snapshot_empty_window_preserves_previous_redaction() {
        use perception::{
            CaptureProbe, CapturedFrame, OcrEngine, ScreenCapturer, WindowContext, WindowInspector,
        };

        struct EmptyWindowInspector;
        impl WindowInspector for EmptyWindowInspector {
            fn inspect_active_window(&self) -> anyhow::Result<WindowContext> {
                Ok(WindowContext {
                    info: ActiveWindowInfo::default(),
                    ax_text: None,
                })
            }
        }

        struct PanicCapturer;
        impl ScreenCapturer for PanicCapturer {
            fn capture_active(
                &self,
                _window: Option<&ActiveWindowInfo>,
            ) -> anyhow::Result<CapturedFrame> {
                panic!("capture_active must not run when window info is empty");
            }
            fn capture_if_changed(
                &self,
                _window: Option<&ActiveWindowInfo>,
                _last_hash: Option<u64>,
                _hash_threshold: u32,
            ) -> anyhow::Result<CaptureProbe> {
                panic!("capture_if_changed must not run when window info is empty");
            }
        }

        struct NoopOcr;
        impl OcrEngine for NoopOcr {
            fn extract_text(&self, _image_bytes: &[u8]) -> anyhow::Result<Option<String>> {
                Ok(None)
            }
        }

        let dir = std::env::temp_dir().join(format!("ctx-empty-win-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = ContextStore::open_persistent(
            dir.join("ctx.sqlite"),
            dir.join("frames"),
            dir.join("latest.json"),
        )
        .unwrap();
        let redacted_prev = ContextSnapshot {
            id: Uuid::new_v4(),
            timestamp: Utc::now(),
            window: ActiveWindowInfo {
                app_name: "[Redacted]".into(),
                window_title: "[Redacted]".into(),
                ..Default::default()
            },
            ax_text: None,
            ocr_text: None,
            combined_text: String::new(),
            image_hash: None,
            screenshot_path: None,
            screenshot_thumb_base64: None,
            screenshot_mime: None,
            screenshot_width: None,
            screenshot_height: None,
            recent_transcripts: Vec::new(),
            redacted: true,
            redaction_reason: Some("Blocked app: 1Password".into()),
            watcher_summary: None,
        };
        store.push_snapshot(redacted_prev);

        let privacy = PrivacyConfig::default();
        let detector = ChangeDetector::default();
        let result = collect_context_snapshot(
            &EmptyWindowInspector,
            &PanicCapturer,
            &NoopOcr,
            &privacy,
            &store,
            &detector,
            false,
            false,
        )
        .unwrap();

        assert!(result.snapshot.redacted);
        assert_eq!(
            result.snapshot.redaction_reason.as_deref(),
            Some("Blocked app: 1Password")
        );
        assert!(!result.changed);

        // Also verify that a live blocked window whose `app_name` & `window_title` are empty
        // (matched via `bundle_id`) does NOT discard `pre_block_reason` by falling into the
        // empty-window self-focus cache branch.
        struct BlockedEmptyNameInspector;
        impl WindowInspector for BlockedEmptyNameInspector {
            fn inspect_active_window(&self) -> anyhow::Result<WindowContext> {
                Ok(WindowContext {
                    info: ActiveWindowInfo {
                        app_name: String::new(),
                        window_title: String::new(),
                        bundle_id: Some("com.1password.1password".into()),
                        ..Default::default()
                    },
                    ax_text: None,
                })
            }
        }
        // Push an unredacted prior snapshot first so discarding `pre_block_reason` would leak it.
        store.push_snapshot(ContextSnapshot {
            id: Uuid::new_v4(),
            timestamp: Utc::now(),
            window: ActiveWindowInfo {
                app_name: "Notes".into(),
                window_title: "Daily".into(),
                ..Default::default()
            },
            ax_text: None,
            ocr_text: None,
            combined_text: String::new(),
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
        let blocked_res = collect_context_snapshot(
            &BlockedEmptyNameInspector,
            &PanicCapturer,
            &NoopOcr,
            &privacy,
            &store,
            &detector,
            false,
            false,
        )
        .unwrap();
        assert!(blocked_res.snapshot.redacted);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn same_window_persist_cooldown_buffers_tier1_hot_moments_without_tier3_spam() {
        use std::sync::atomic::AtomicUsize;

        struct DynamicInspector {
            context_key: std::sync::Mutex<Option<String>>,
        }
        impl WindowInspector for DynamicInspector {
            fn inspect_active_window(&self) -> Result<WindowContext> {
                Ok(WindowContext {
                    info: ActiveWindowInfo {
                        app_name: "Orca".into(),
                        window_title: "● Orca".into(),
                        context_key: self.context_key.lock().unwrap().clone(),
                        ..Default::default()
                    },
                    ax_text: Some("● Orca".into()),
                })
            }
        }

        struct ChangingCapturer {
            dir: std::path::PathBuf,
            seq: AtomicUsize,
        }
        impl ScreenCapturer for ChangingCapturer {
            fn capture_active(
                &self,
                _active_window: Option<&ActiveWindowInfo>,
            ) -> Result<CapturedFrame> {
                let n = self.seq.fetch_add(1, Ordering::SeqCst);
                let hash = if n.is_multiple_of(2) {
                    0x0000_0000_0000_0000
                } else {
                    0xFFFF_FFFF_FFFF_FFFF
                };
                let saved = self.dir.join(format!("snap-{n}.jpg"));
                let bytes = vec![0xABu8; 64];
                std::fs::write(&saved, &bytes)?;
                Ok(CapturedFrame {
                    bytes,
                    mime_type: "image/jpeg".into(),
                    width: 640,
                    height: 360,
                    image_hash: hash,
                    saved_path: Some(saved.to_string_lossy().to_string()),
                    thumb_base64: None,
                    appearance: None,
                })
            }
        }

        struct CountingOcr {
            calls: AtomicUsize,
        }
        impl OcrEngine for CountingOcr {
            fn extract_text(&self, _image_bytes: &[u8]) -> Result<Option<String>> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
                Ok(Some(format!("ocr pass {n}")))
            }
        }

        let dir = std::env::temp_dir().join(format!("hud-tier-dedup-{}", Uuid::new_v4()));
        let frames_dir = dir.join("frames");
        let store = ContextStore::open_persistent(
            dir.join("memory.db"),
            frames_dir.clone(),
            dir.join("latest.json"),
        )
        .expect("open store");
        let inspector = DynamicInspector {
            context_key: std::sync::Mutex::new(Some("orca:pane-A".into())),
        };
        let capturer = ChangingCapturer {
            dir: frames_dir.clone(),
            seq: AtomicUsize::new(0),
        };
        let ocr = CountingOcr {
            calls: AtomicUsize::new(0),
        };
        let privacy = PrivacyConfig::default();
        let detector = ChangeDetector::default();

        // 1. Initial snapshot persists to Tier-3 SQLite + runs OCR + pushes Tier-1 HotUiMoment.
        let r1 = collect_context_snapshot_with_trigger(
            &inspector,
            &capturer,
            &ocr,
            &privacy,
            &store,
            &detector,
            true,
            false,
            &CaptureTrigger::poll(),
        )
        .expect("first capture");
        assert!(r1.changed);
        assert_eq!(r1.perf_tick.outcome, "changed");
        assert_eq!(store.list_snapshots(10).len(), 1);
        assert_eq!(store.hot_moment_stats().0, 1);
        assert_eq!(ocr.calls.load(Ordering::SeqCst), 1);

        // 2. Rapid visual change (<12s) on the EXACT same Orca pane:
        //    - Buffered into Tier-1 RAM HotUiMoment (now 2 moments)
        //    - NOT duplicated into Tier-3 SQLite (still 1 snapshot)
        //    - Does NOT re-run Vision OCR (still 1 OCR call)
        //    - Unlinks temporary JPEG on disk so no orphan leaks!
        let r2 = collect_context_snapshot_with_trigger(
            &inspector,
            &capturer,
            &ocr,
            &privacy,
            &store,
            &detector,
            true,
            false,
            &CaptureTrigger::poll(),
        )
        .expect("second capture");
        assert!(!r2.changed);
        assert_eq!(r2.perf_tick.outcome, "hot_moment_only");
        assert_eq!(store.list_snapshots(10).len(), 1);
        assert_eq!(store.hot_moment_stats().0, 2);
        assert_eq!(ocr.calls.load(Ordering::SeqCst), 1);
        assert!(
            !frames_dir.join("snap-1.jpg").exists(),
            "unpersisted temp JPEG must be unlinked immediately"
        );

        // 3. Switching Orca pane (`context_key` changes even though title is still "● Orca"):
        //    persists immediately to Tier-3 SQLite and runs fresh OCR!
        *inspector.context_key.lock().unwrap() = Some("orca:pane-B".into());
        let r3 = collect_context_snapshot_with_trigger(
            &inspector,
            &capturer,
            &ocr,
            &privacy,
            &store,
            &detector,
            true,
            false,
            &CaptureTrigger::poll(),
        )
        .expect("pane switch capture");
        assert!(r3.changed);
        assert_eq!(r3.perf_tick.outcome, "changed");
        assert_eq!(store.list_snapshots(10).len(), 2);
        assert_eq!(store.hot_moment_stats().0, 3);
        assert_eq!(ocr.calls.load(Ordering::SeqCst), 2);

        // 4. Explicit force_capture (e.g. Ask HUD) bypasses cooldown immediately.
        let r4 = collect_context_snapshot_with_trigger(
            &inspector,
            &capturer,
            &ocr,
            &privacy,
            &store,
            &detector,
            true,
            true,
            &CaptureTrigger::manual(),
        )
        .expect("forced capture");
        assert!(r4.changed);
        assert_eq!(store.list_snapshots(10).len(), 3);
        assert_eq!(ocr.calls.load(Ordering::SeqCst), 3);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn interaction_ocr_dedups_identical_hash_respects_cooldown_and_wakes_on_modal_or_force() {
        use std::sync::atomic::{AtomicU64, AtomicUsize};

        struct ControlledInspector {
            context_key: std::sync::Mutex<Option<String>>,
            ax_text: std::sync::Mutex<String>,
        }
        impl WindowInspector for ControlledInspector {
            fn inspect_active_window(&self) -> Result<WindowContext> {
                Ok(WindowContext {
                    info: ActiveWindowInfo {
                        app_name: "Acme IDE".into(),
                        window_title: "Workspace".into(),
                        context_key: self.context_key.lock().unwrap().clone(),
                        ..Default::default()
                    },
                    ax_text: Some(self.ax_text.lock().unwrap().clone()),
                })
            }
        }

        struct ControlledCapturer {
            hash: AtomicU64,
        }
        impl ScreenCapturer for ControlledCapturer {
            fn capture_active(
                &self,
                _active_window: Option<&ActiveWindowInfo>,
            ) -> Result<CapturedFrame> {
                Ok(CapturedFrame {
                    bytes: vec![0xCDu8; 64],
                    mime_type: "image/jpeg".into(),
                    width: 1440,
                    height: 900,
                    image_hash: self.hash.load(Ordering::SeqCst),
                    saved_path: None,
                    thumb_base64: None,
                    appearance: None,
                })
            }
        }

        struct CountingOcr {
            calls: AtomicUsize,
        }
        impl OcrEngine for CountingOcr {
            fn extract_text(&self, _image_bytes: &[u8]) -> Result<Option<String>> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
                Ok(Some(format!("screen text pass {n}")))
            }
        }

        let dir = std::env::temp_dir().join(format!("hud-ocr-dedup-{}", Uuid::new_v4()));
        let store = ContextStore::open_persistent(
            dir.join("memory.db"),
            dir.join("frames"),
            dir.join("latest.json"),
        )
        .expect("open store");
        let inspector = ControlledInspector {
            context_key: std::sync::Mutex::new(Some("ide:pane-1".into())),
            ax_text: std::sync::Mutex::new("short ax".into()),
        };
        let capturer = ControlledCapturer {
            hash: AtomicU64::new(0x0000_0000_0000_0000),
        };
        let ocr = CountingOcr {
            calls: AtomicUsize::new(0),
        };
        let privacy = PrivacyConfig::default();
        let detector = ChangeDetector::default();

        // 1. Initial capture runs OCR once.
        let r1 = collect_context_snapshot_with_trigger(
            &inspector,
            &capturer,
            &ocr,
            &privacy,
            &store,
            &detector,
            true,
            false,
            &CaptureTrigger::poll(),
        )
        .expect("initial");
        assert_eq!(ocr.calls.load(Ordering::SeqCst), 1);
        assert_eq!(r1.snapshot.ocr_text.as_deref(), Some("screen text pass 1"));

        // 2. Identical image_hash (hd == 0) on an app_switch trigger (even with force_ocr = true
        //    AND ax_text changed so `changed == true` & `persist_snapshot == true`!) must reuse
        //    cached OCR via `cached_identical_hash_ocr` instead of re-running Vision on unchanged pixels.
        *inspector.ax_text.lock().unwrap() = "slightly updated ax".into();
        let r2 = collect_context_snapshot_with_trigger(
            &inspector,
            &capturer,
            &ocr,
            &privacy,
            &store,
            &detector,
            true,
            false,
            &CaptureTrigger::app_switch(),
        )
        .expect("identical hash app_switch");
        assert!(r2.changed);
        assert_eq!(ocr.calls.load(Ordering::SeqCst), 1);
        assert_eq!(r2.snapshot.ocr_text.as_deref(), Some("screen text pass 1"));

        // 3. Same-window click with medium visual change (hd = 10 < 16) captures HotUiMoment
        //    but respects the 20s OCR cooldown (does not burn Vision CPU).
        capturer.hash.store(0x0000_0000_0000_03FF, Ordering::SeqCst); // 10 bits flipped
        let moments_before = store.hot_moment_stats().0;
        let r3 = collect_context_snapshot_with_trigger(
            &inspector,
            &capturer,
            &ocr,
            &privacy,
            &store,
            &detector,
            true,
            false,
            &CaptureTrigger::click(Some("Button".into())),
        )
        .expect("medium click");
        assert_eq!(ocr.calls.load(Ordering::SeqCst), 1);
        assert_eq!(r3.snapshot.ocr_text.as_deref(), Some("screen text pass 1"));
        assert!(store.hot_moment_stats().0 >= moments_before);

        // 4. Same-window click opening a major modal/page jump (hd = 32 >= 16) wakes OCR immediately.
        capturer.hash.store(0x0000_0000_FFFF_FFFF, Ordering::SeqCst); // 32 bits flipped
        let r4 = collect_context_snapshot_with_trigger(
            &inspector,
            &capturer,
            &ocr,
            &privacy,
            &store,
            &detector,
            true,
            false,
            &CaptureTrigger::click(Some("Open Modal".into())),
        )
        .expect("modal click");
        assert_eq!(ocr.calls.load(Ordering::SeqCst), 2);
        assert_eq!(r4.snapshot.ocr_text.as_deref(), Some("screen text pass 2"));

        // 5. Follow-up shortcut/click on that exact same (non-persisted) modal hash reuses
        //    `LastOcrRun` cache without running a duplicate Vision pass.
        let r5 = collect_context_snapshot_with_trigger(
            &inspector,
            &capturer,
            &ocr,
            &privacy,
            &store,
            &detector,
            true,
            false,
            &CaptureTrigger::shortcut(),
        )
        .expect("modal repeat");
        assert_eq!(ocr.calls.load(Ordering::SeqCst), 2);
        assert_eq!(r5.snapshot.ocr_text.as_deref(), Some("screen text pass 2"));

        // 6. Switching pane (window identity changes) runs fresh OCR immediately.
        *inspector.context_key.lock().unwrap() = Some("ide:pane-2".into());
        let r6 = collect_context_snapshot_with_trigger(
            &inspector,
            &capturer,
            &ocr,
            &privacy,
            &store,
            &detector,
            true,
            false,
            &CaptureTrigger::click(None),
        )
        .expect("pane switch");
        assert_eq!(ocr.calls.load(Ordering::SeqCst), 3);
        assert_eq!(r6.snapshot.ocr_text.as_deref(), Some("screen text pass 3"));

        // 7. Negative guard: explicit user Ask HUD (`force_capture = true`) STILL runs fresh OCR
        //    even when `image_hash` is identical.
        let r7 = collect_context_snapshot_with_trigger(
            &inspector,
            &capturer,
            &ocr,
            &privacy,
            &store,
            &detector,
            true,
            true,
            &CaptureTrigger::manual(),
        )
        .expect("manual ask");
        assert_eq!(ocr.calls.load(Ordering::SeqCst), 4);
        assert_eq!(r7.snapshot.ocr_text.as_deref(), Some("screen text pass 4"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
