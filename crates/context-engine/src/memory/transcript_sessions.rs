use chrono::{DateTime, Local, TimeZone, Utc};
use rusqlite::{params, Connection, OptionalExtension};
use shared_types::{
    TranscriptSegment, TranscriptSessionChangeKind, TranscriptSessionCutoffReason,
    TranscriptSessionDetail, TranscriptSessionFlag, TranscriptSessionPageContext,
    TranscriptSessionSourceKind, TranscriptSessionSummary,
};
use std::collections::{HashSet, VecDeque};
use uuid::Uuid;

/// Auto-resume window for videos, podcasts, courses, and local media files (`youtube:*`, `video:*`, `media:*`).
/// Pausing a video and returning to it hours later (even after a meeting or another video) resumes the same session.
pub const VIDEO_MEDIA_AUTO_RESUME_MS: i64 = 24 * 60 * 60 * 1000;
/// Auto-resume window for named meeting rooms (handles dropped calls/reconnects without merging recurring meetings).
pub const NAMED_MEETING_AUTO_RESUME_MS: i64 = 15 * 60 * 1000;
/// Auto-resume window for generic native meeting titles (e.g. `"Zoom Meeting"` with no unique room ID).
pub const GENERIC_MEETING_AUTO_RESUME_MS: i64 = 5 * 60 * 1000;
/// Universal silence/idle cutoff for unlabeled / general mic sessions.
pub const UNLABELED_SILENCE_GAP_MS: i64 = 10 * 60 * 1000;
/// Minimum pause duration before inserting an inline `"Resumed"` divider inside the same session.
pub const RESUME_MARKER_MIN_GAP_MS: i64 = 60 * 1000;
/// Grace window for adopting a newly detected `source_key` onto a brand-new unlabeled session.
pub const SOURCE_ADOPTION_MAX_SEGS: usize = 3;
pub const SOURCE_ADOPTION_MAX_ELAPSED_MS: i64 = 60 * 1000;
/// Window after auto-resuming during which rewound/repeated speech is deduplicated.
pub const REWIND_DEDUP_WINDOW_MS: i64 = 35 * 1000;
const REWIND_DEDUP_MIN_WORDS: usize = 5;
const REWIND_DEDUP_OVERLAP_THRESHOLD: f64 = 0.78;
const MAX_PREVIEW_CHARS: usize = 160;
const MAX_SESSION_SEGMENTS: usize = 6_000;

/// Rolling retention & storage caps for app-data `transcript_sessions` in `memory.db`.
pub const DEFAULT_TRANSCRIPT_SESSIONS_RETENTION_DAYS: u32 = 90;
pub const DEFAULT_TRANSCRIPT_SESSIONS_MAX_COUNT: usize = 500;
pub const DEFAULT_TRANSCRIPT_SESSIONS_MAX_BYTES: u64 = 50 * 1024 * 1024;

#[derive(Debug, Clone, Default)]
pub struct TranscriptSessionContext {
    pub source_key: Option<String>,
    pub source_label: Option<String>,
    pub source_url: Option<String>,
    pub context_label: Option<String>,
}

#[derive(Debug, Clone)]
pub struct TranscriptSessionIngestOutcome {
    pub change: TranscriptSessionChangeKind,
    pub active_session: TranscriptSessionSummary,
    pub sealed_session: Option<TranscriptSessionDetail>,
    /// Populated when the active session switched (auto-cutoff to a new session or auto-resume of a past session).
    pub replaced_live_segments: Option<Vec<TranscriptSegment>>,
    pub resume_markers_ms: Vec<i64>,
    pub deduplicated_rewind: bool,
}

pub fn init_transcript_sessions_schema(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS transcript_sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            source_kind TEXT NOT NULL,
            source_key TEXT,
            source_url TEXT,
            context_label TEXT,
            started_at_ms INTEGER NOT NULL,
            ended_at_ms INTEGER NOT NULL,
            duration_secs INTEGER NOT NULL DEFAULT 0,
            segment_count INTEGER NOT NULL DEFAULT 0,
            word_count INTEGER NOT NULL DEFAULT 0,
            speakers_json TEXT NOT NULL DEFAULT '[]',
            preview_text TEXT NOT NULL DEFAULT '',
            cutoff_reason TEXT NOT NULL DEFAULT 'active',
            is_active INTEGER NOT NULL DEFAULT 0,
            resumed_count INTEGER NOT NULL DEFAULT 0,
            resume_markers_json TEXT NOT NULL DEFAULT '[]',
            segments_json TEXT NOT NULL DEFAULT '[]',
            flagged_json TEXT NOT NULL DEFAULT '[]',
            page_contexts_json TEXT NOT NULL DEFAULT '[]',
            markdown_file_name TEXT,
            markdown_path TEXT,
            updated_at_ms INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_transcript_sessions_ended
            ON transcript_sessions(ended_at_ms DESC);
        CREATE INDEX IF NOT EXISTS idx_transcript_sessions_source_key
            ON transcript_sessions(source_key, ended_at_ms DESC);
        CREATE INDEX IF NOT EXISTS idx_transcript_sessions_active
            ON transcript_sessions(is_active, ended_at_ms DESC);",
    )?;
    Ok(())
}

pub fn classify_source_kind(source_key: Option<&str>) -> TranscriptSessionSourceKind {
    let Some(key) = source_key.map(str::trim).filter(|s| !s.is_empty()) else {
        return TranscriptSessionSourceKind::Recording;
    };
    let lower = key.to_ascii_lowercase();
    if lower.starts_with("meeting:") || lower.starts_with("meeting-title:") {
        TranscriptSessionSourceKind::Meeting
    } else if lower.starts_with("youtube:")
        || lower.starts_with("youtube-title:")
        || lower.starts_with("video:")
        || lower.starts_with("vimeo")
        || lower.starts_with("twitch")
        || lower.starts_with("loom")
        || lower.starts_with("netflix")
        || lower.starts_with("bilibili")
        || lower.starts_with("coursera")
        || lower.starts_with("udemy")
        || lower.starts_with("kick")
        || lower.starts_with("dailymotion")
        || lower.starts_with("rumble")
        || lower.starts_with("tiktok")
    {
        TranscriptSessionSourceKind::Video
    } else if lower.starts_with("media:") || lower.starts_with("spotify") {
        TranscriptSessionSourceKind::Media
    } else {
        TranscriptSessionSourceKind::Recording
    }
}

pub fn is_generic_meeting_key(source_key: &str) -> bool {
    let lower = source_key.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "meeting:zoom"
            | "meeting:zoom-us"
            | "meeting:zoom:zoom-meeting"
            | "meeting:zoom-us:zoom-meeting"
            | "meeting:zoom-us:zoom-workplace"
            | "meeting:facetime"
            | "meeting:microsoft-teams"
            | "meeting:webex"
            | "meeting:cisco-webex-meetings"
            | "meeting:meet.google.com"
            | "meeting:zoom.us"
            | "meeting:teams.microsoft.com"
    )
}

pub fn auto_resume_window_ms(source_key: Option<&str>) -> i64 {
    let Some(key) = source_key.map(str::trim).filter(|s| !s.is_empty()) else {
        return UNLABELED_SILENCE_GAP_MS;
    };
    match classify_source_kind(Some(key)) {
        TranscriptSessionSourceKind::Video | TranscriptSessionSourceKind::Media => {
            VIDEO_MEDIA_AUTO_RESUME_MS
        }
        TranscriptSessionSourceKind::Meeting => {
            if is_generic_meeting_key(key) {
                GENERIC_MEETING_AUTO_RESUME_MS
            } else {
                NAMED_MEETING_AUTO_RESUME_MS
            }
        }
        TranscriptSessionSourceKind::Recording => UNLABELED_SILENCE_GAP_MS,
    }
}

fn default_session_title(
    source_kind: TranscriptSessionSourceKind,
    ctx: &TranscriptSessionContext,
    started_at_ms: i64,
) -> String {
    if let Some(label) = ctx
        .source_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return truncate_chars(label, 96);
    }
    if let Some(context) = ctx
        .context_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return truncate_chars(context, 96);
    }
    let dt: DateTime<Utc> = Utc
        .timestamp_millis_opt(started_at_ms)
        .single()
        .unwrap_or_else(Utc::now);
    let time_str = dt.with_timezone(&Local).format("%b %-d, %-I:%M %p");
    let prefix = match source_kind {
        TranscriptSessionSourceKind::Meeting => "Meeting",
        TranscriptSessionSourceKind::Video => "Video",
        TranscriptSessionSourceKind::Media => "Media",
        TranscriptSessionSourceKind::Recording => "Transcript",
    };
    format!("{prefix} · {time_str}")
}

fn truncate_chars(raw: &str, max_chars: usize) -> String {
    let clean = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if clean.chars().count() <= max_chars {
        return clean;
    }
    let cut: String = clean.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{}…", cut.trim_end())
}

fn compute_speakers(segments: &[TranscriptSegment]) -> Vec<String> {
    let mut seen = HashSet::<String>::new();
    let mut out = Vec::<String>::new();
    for seg in segments {
        let label = seg.display_speaker().trim().to_string();
        if label.is_empty() {
            continue;
        }
        let key = label.to_ascii_lowercase();
        if seen.insert(key) {
            out.push(label);
        }
    }
    out
}

fn compute_word_count(segments: &[TranscriptSegment]) -> usize {
    segments
        .iter()
        .map(|s| s.text.split_whitespace().count())
        .sum()
}

fn compute_preview(segments: &[TranscriptSegment]) -> String {
    let mut joined = String::new();
    for seg in segments {
        let t = seg.text.trim();
        if t.is_empty() {
            continue;
        }
        if !joined.is_empty() {
            joined.push(' ');
        }
        joined.push_str(t);
        if joined.chars().count() >= MAX_PREVIEW_CHARS + 20 {
            break;
        }
    }
    truncate_chars(&joined, MAX_PREVIEW_CHARS)
}

fn normalize_words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|w| w.trim_matches('\'').to_ascii_lowercase())
        .filter(|w| !w.is_empty())
        .collect()
}

/// Detects whether `incoming_text` is a rewind repeat of one of the last few segments right after
/// resuming a paused video/media session.
pub fn is_rewind_duplicate(recent_segments: &[TranscriptSegment], incoming_text: &str) -> bool {
    let incoming_words = normalize_words(incoming_text);
    if incoming_words.len() < REWIND_DEDUP_MIN_WORDS {
        return false;
    }
    let incoming_set: HashSet<&str> = incoming_words.iter().map(String::as_str).collect();
    for prev in recent_segments.iter().rev().take(3) {
        let prev_words = normalize_words(&prev.text);
        if prev_words.len() < REWIND_DEDUP_MIN_WORDS {
            continue;
        }
        let prev_set: HashSet<&str> = prev_words.iter().map(String::as_str).collect();
        let intersection = incoming_set.intersection(&prev_set).count();
        let denom = incoming_set.len().min(prev_set.len()).max(1);
        let overlap = intersection as f64 / denom as f64;
        if overlap >= REWIND_DEDUP_OVERLAP_THRESHOLD {
            return true;
        }
    }
    false
}

fn recompute_detail_stats(detail: &mut TranscriptSessionDetail) {
    if detail.segments.len() > MAX_SESSION_SEGMENTS {
        let drain_n = detail.segments.len() - MAX_SESSION_SEGMENTS;
        detail.segments.drain(0..drain_n);
    }
    if let (Some(first), Some(last)) = (detail.segments.first(), detail.segments.last()) {
        let first_ms = first.timestamp.timestamp_millis();
        let last_ms = last.timestamp.timestamp_millis();
        if detail.summary.started_at_ms == 0 || first_ms < detail.summary.started_at_ms {
            detail.summary.started_at_ms = first_ms;
        }
        detail.summary.ended_at_ms = detail.summary.ended_at_ms.max(last_ms);
    }
    let span_ms = (detail.summary.ended_at_ms - detail.summary.started_at_ms).max(0);
    detail.summary.duration_secs = (span_ms / 1000) as u64;
    detail.summary.segment_count = detail.segments.len();
    detail.summary.word_count = compute_word_count(&detail.segments);
    detail.summary.speakers = compute_speakers(&detail.segments);
    detail.summary.preview_text = compute_preview(&detail.segments);
}

fn row_to_summary(row: &rusqlite::Row<'_>) -> rusqlite::Result<TranscriptSessionSummary> {
    let source_kind_raw: String = row.get(2)?;
    let speakers_json: String = row.get(11)?;
    let cutoff_raw: String = row.get(13)?;
    let is_active_int: i64 = row.get(14)?;
    Ok(TranscriptSessionSummary {
        id: row.get(0)?,
        title: row.get(1)?,
        source_kind: TranscriptSessionSourceKind::from_db_str(&source_kind_raw),
        source_key: row.get(3)?,
        source_url: row.get(4)?,
        context_label: row.get(5)?,
        started_at_ms: row.get(6)?,
        ended_at_ms: row.get(7)?,
        duration_secs: row.get::<_, i64>(8)?.max(0) as u64,
        segment_count: row.get::<_, i64>(9)?.max(0) as usize,
        word_count: row.get::<_, i64>(10)?.max(0) as usize,
        speakers: serde_json::from_str(&speakers_json).unwrap_or_default(),
        preview_text: row.get(12)?,
        cutoff_reason: TranscriptSessionCutoffReason::from_db_str(&cutoff_raw),
        is_active: is_active_int != 0,
        resumed_count: row.get::<_, i64>(15)?.max(0) as u32,
        markdown_file_name: row.get(16)?,
        markdown_path: row.get(17)?,
    })
}

fn row_to_detail(row: &rusqlite::Row<'_>) -> rusqlite::Result<TranscriptSessionDetail> {
    let summary = row_to_summary(row)?;
    let resume_markers_json: String = row.get(18)?;
    let segments_json: String = row.get(19)?;
    let flagged_json: String = row.get(20)?;
    let page_contexts_json: String = row.get(21)?;
    Ok(TranscriptSessionDetail {
        summary,
        resume_markers_ms: serde_json::from_str(&resume_markers_json).unwrap_or_default(),
        segments: serde_json::from_str(&segments_json).unwrap_or_default(),
        flagged_excerpts: serde_json::from_str(&flagged_json).unwrap_or_default(),
        page_contexts: serde_json::from_str(&page_contexts_json).unwrap_or_default(),
    })
}

const SELECT_SUMMARY_COLS: &str = "id, title, source_kind, source_key, source_url, context_label,
    started_at_ms, ended_at_ms, duration_secs, segment_count, word_count, speakers_json,
    preview_text, cutoff_reason, is_active, resumed_count, markdown_file_name, markdown_path";

const SELECT_DETAIL_COLS: &str = "id, title, source_kind, source_key, source_url, context_label,
    started_at_ms, ended_at_ms, duration_secs, segment_count, word_count, speakers_json,
    preview_text, cutoff_reason, is_active, resumed_count, markdown_file_name, markdown_path,
    resume_markers_json, segments_json, flagged_json, page_contexts_json";

fn upsert_detail(conn: &Connection, detail: &TranscriptSessionDetail) -> rusqlite::Result<()> {
    let s = &detail.summary;
    let speakers_json = serde_json::to_string(&s.speakers).unwrap_or_else(|_| "[]".to_string());
    let resume_markers_json =
        serde_json::to_string(&detail.resume_markers_ms).unwrap_or_else(|_| "[]".to_string());
    let segments_json = serde_json::to_string(&detail.segments).unwrap_or_else(|_| "[]".to_string());
    let flagged_json =
        serde_json::to_string(&detail.flagged_excerpts).unwrap_or_else(|_| "[]".to_string());
    let page_contexts_json =
        serde_json::to_string(&detail.page_contexts).unwrap_or_else(|_| "[]".to_string());
    let updated_at_ms = Utc::now().timestamp_millis();

    conn.execute(
        "INSERT OR REPLACE INTO transcript_sessions (
            id, title, source_kind, source_key, source_url, context_label,
            started_at_ms, ended_at_ms, duration_secs, segment_count, word_count,
            speakers_json, preview_text, cutoff_reason, is_active, resumed_count,
            resume_markers_json, segments_json, flagged_json, page_contexts_json,
            markdown_file_name, markdown_path, updated_at_ms
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23)",
        params![
            s.id,
            s.title,
            s.source_kind.as_str(),
            s.source_key,
            s.source_url,
            s.context_label,
            s.started_at_ms,
            s.ended_at_ms,
            s.duration_secs as i64,
            s.segment_count as i64,
            s.word_count as i64,
            speakers_json,
            s.preview_text,
            s.cutoff_reason.as_str(),
            if s.is_active { 1_i64 } else { 0_i64 },
            s.resumed_count as i64,
            resume_markers_json,
            segments_json,
            flagged_json,
            page_contexts_json,
            s.markdown_file_name,
            s.markdown_path,
            updated_at_ms,
        ],
    )?;
    Ok(())
}

pub fn get_active_session(conn: &Connection) -> Option<TranscriptSessionDetail> {
    let sql = format!(
        "SELECT {SELECT_DETAIL_COLS} FROM transcript_sessions
         WHERE is_active = 1
         ORDER BY ended_at_ms DESC
         LIMIT 1"
    );
    conn.query_row(&sql, [], row_to_detail).optional().ok().flatten()
}

pub fn get_session_detail(conn: &Connection, session_id: &str) -> Option<TranscriptSessionDetail> {
    let sql = format!("SELECT {SELECT_DETAIL_COLS} FROM transcript_sessions WHERE id = ?1");
    conn.query_row(&sql, params![session_id], row_to_detail)
        .optional()
        .ok()
        .flatten()
}

fn find_resumable_session_by_source_key(
    conn: &Connection,
    source_key: &str,
    now_ms: i64,
    exclude_id: Option<&str>,
) -> Option<TranscriptSessionDetail> {
    let window_ms = auto_resume_window_ms(Some(source_key));
    let min_ended_ms = now_ms.saturating_sub(window_ms);
    let sql = format!(
        "SELECT {SELECT_DETAIL_COLS} FROM transcript_sessions
         WHERE source_key = ?1 AND ended_at_ms >= ?2 AND (?3 IS NULL OR id != ?3)
         ORDER BY ended_at_ms DESC
         LIMIT 1"
    );
    conn.query_row(&sql, params![source_key, min_ended_ms, exclude_id], row_to_detail)
        .optional()
        .ok()
        .flatten()
}

fn seal_detail_in_db(
    conn: &Connection,
    mut detail: TranscriptSessionDetail,
    reason: TranscriptSessionCutoffReason,
) -> Option<TranscriptSessionDetail> {
    if detail.segments.is_empty() && detail.flagged_excerpts.is_empty() && detail.page_contexts.is_empty()
    {
        let _ = conn.execute(
            "DELETE FROM transcript_sessions WHERE id = ?1",
            params![detail.summary.id],
        );
        return None;
    }
    detail.summary.is_active = false;
    detail.summary.cutoff_reason = reason;
    recompute_detail_stats(&mut detail);
    let _ = upsert_detail(conn, &detail);
    Some(detail)
}

/// Core smart cutoff & auto-resume ingestion function.
///
/// Called whenever a finalized transcript segment arrives:
/// - **Lazy split on speech**: switching tabs/videos never splits until speech arrives under the new source.
/// - **Source-aware auto-resume**: returning to a paused video/media within 24h (or named meeting within 15m,
///   generic meeting within 5m) automatically re-opens that session, inserts a `"Resumed"` divider, and appends.
/// - **Rewind deduplication**: skips repeated sentences from rewinding a video right after resuming.
/// - **Silence fallback**: >10m gap on unlabeled audio seals the old session and starts fresh.
pub fn ingest_transcript_segment(
    conn: &Connection,
    mut segment: TranscriptSegment,
    ctx: &TranscriptSessionContext,
) -> rusqlite::Result<TranscriptSessionIngestOutcome> {
    // Scrub secrets/PII from transcript text, speaker label, and source metadata before persisting
    // to SQLite or replacing the live in-memory transcript ring.
    segment.text = shared_types::redact::redact_secrets_and_pii(&segment.text);
    segment.speaker_label = segment
        .speaker_label
        .as_deref()
        .map(shared_types::redact::redact_secrets_and_pii);
    let scrubbed_ctx = TranscriptSessionContext {
        source_key: ctx
            .source_key
            .as_deref()
            .map(shared_types::redact::redact_secrets_and_pii),
        source_label: ctx
            .source_label
            .as_deref()
            .map(shared_types::redact::redact_secrets_and_pii),
        source_url: ctx.source_url.as_deref().map(shared_types::redact::redact_url),
        context_label: ctx
            .context_label
            .as_deref()
            .map(shared_types::redact::redact_secrets_and_pii),
    };
    let ctx = &scrubbed_ctx;
    let now_ms = segment.timestamp.timestamp_millis();
    let incoming_key = ctx
        .source_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let active_opt = get_active_session(conn);

    // 1. Check whether we can continue the currently active session.
    if let Some(mut active) = active_opt {
        let gap_ms = (now_ms - active.summary.ended_at_ms).max(0);
        let active_key = active.summary.source_key.clone();

        let same_or_background_scope = match (&active_key, &incoming_key) {
            (Some(a), Some(b)) => a == b,
            // Focused window is a non-media app (IDE/Notes/HUD) -> keep active session!
            (_, None) => true,
            // Active session started unlabeled and just discovered a media/meeting key within grace window.
            (None, Some(_)) => {
                active.segments.len() <= SOURCE_ADOPTION_MAX_SEGS
                    && (now_ms - active.summary.started_at_ms).max(0)
                        <= SOURCE_ADOPTION_MAX_ELAPSED_MS
            }
        };

        if same_or_background_scope {
            let effective_key = incoming_key.as_deref().or(active_key.as_deref());
            let max_gap_ms = auto_resume_window_ms(effective_key);

            if gap_ms <= max_gap_ms {
                // Adopt newly detected source key/title onto a fresh unlabeled session.
                if active.summary.source_key.is_none() {
                    if let Some(new_key) = incoming_key.as_ref() {
                        active.summary.source_key = Some(new_key.clone());
                        active.summary.source_kind = classify_source_kind(Some(new_key));
                        if let Some(lbl) = ctx
                            .source_label
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            active.summary.title = truncate_chars(lbl, 96);
                        }
                        if active.summary.source_url.is_none() {
                            active.summary.source_url = ctx.source_url.clone();
                        }
                    }
                } else if active.summary.source_url.is_none() && ctx.source_url.is_some() {
                    active.summary.source_url = ctx.source_url.clone();
                }

                let mut resumed_in_place = false;
                if gap_ms >= RESUME_MARKER_MIN_GAP_MS && !active.segments.is_empty() {
                    let near_last_marker = active
                        .resume_markers_ms
                        .last()
                        .map(|m| (now_ms - *m).abs() < RESUME_MARKER_MIN_GAP_MS)
                        .unwrap_or(false);
                    if !near_last_marker {
                        active.resume_markers_ms.push(now_ms);
                        active.summary.resumed_count = active.summary.resumed_count.saturating_add(1);
                        resumed_in_place = true;
                    }
                }

                let in_rewind_window = active
                    .resume_markers_ms
                    .last()
                    .map(|m| (now_ms - *m).max(0) <= REWIND_DEDUP_WINDOW_MS)
                    .unwrap_or(false);
                if in_rewind_window && is_rewind_duplicate(&active.segments, &segment.text) {
                    active.summary.ended_at_ms = active.summary.ended_at_ms.max(now_ms);
                    recompute_detail_stats(&mut active);
                    upsert_detail(conn, &active)?;
                    return Ok(TranscriptSessionIngestOutcome {
                        change: if resumed_in_place {
                            TranscriptSessionChangeKind::Resumed
                        } else {
                            TranscriptSessionChangeKind::Updated
                        },
                        active_session: active.summary,
                        sealed_session: None,
                        replaced_live_segments: None,
                        resume_markers_ms: active.resume_markers_ms,
                        deduplicated_rewind: true,
                    });
                }

                active.segments.push(segment);
                active.summary.ended_at_ms = active.summary.ended_at_ms.max(now_ms);
                recompute_detail_stats(&mut active);
                upsert_detail(conn, &active)?;
                return Ok(TranscriptSessionIngestOutcome {
                    change: if resumed_in_place {
                        TranscriptSessionChangeKind::Resumed
                    } else {
                        TranscriptSessionChangeKind::Updated
                    },
                    active_session: active.summary,
                    sealed_session: None,
                    replaced_live_segments: None,
                    resume_markers_ms: active.resume_markers_ms,
                    deduplicated_rewind: false,
                });
            }

            // Gap exceeded auto-resume / silence window -> seal old session & start fresh.
            let sealed = seal_detail_in_db(conn, active, TranscriptSessionCutoffReason::SilenceGap);
            let created = create_new_active_session(conn, segment, ctx, incoming_key)?;
            return Ok(TranscriptSessionIngestOutcome {
                change: TranscriptSessionChangeKind::Started,
                active_session: created.summary,
                sealed_session: sealed,
                replaced_live_segments: Some(created.segments),
                resume_markers_ms: created.resume_markers_ms,
                deduplicated_rewind: false,
            });
        }

        // Different media/meeting source key -> seal current active session, then check auto-resume!
        let old_id = active.summary.id.clone();
        let sealed = seal_detail_in_db(conn, active, TranscriptSessionCutoffReason::MediaSwitch);

        if let Some(ref new_key) = incoming_key {
            if let Some(resumed) =
                find_resumable_session_by_source_key(conn, new_key, now_ms, Some(&old_id))
            {
                let (resumed_detail, dedup) =
                    reopen_and_append_session(conn, resumed, segment, ctx, now_ms)?;
                return Ok(TranscriptSessionIngestOutcome {
                    change: TranscriptSessionChangeKind::Resumed,
                    active_session: resumed_detail.summary,
                    sealed_session: sealed,
                    replaced_live_segments: Some(resumed_detail.segments),
                    resume_markers_ms: resumed_detail.resume_markers_ms,
                    deduplicated_rewind: dedup,
                });
            }
        }

        let created = create_new_active_session(conn, segment, ctx, incoming_key)?;
        return Ok(TranscriptSessionIngestOutcome {
            change: TranscriptSessionChangeKind::Started,
            active_session: created.summary,
            sealed_session: sealed,
            replaced_live_segments: Some(created.segments),
            resume_markers_ms: created.resume_markers_ms,
            deduplicated_rewind: false,
        });
    }

    // 2. No active session right now -> check if we should auto-resume a matching paused session!
    if let Some(ref new_key) = incoming_key {
        if let Some(resumed) = find_resumable_session_by_source_key(conn, new_key, now_ms, None) {
            let (resumed_detail, dedup) =
                reopen_and_append_session(conn, resumed, segment, ctx, now_ms)?;
            return Ok(TranscriptSessionIngestOutcome {
                change: TranscriptSessionChangeKind::Resumed,
                active_session: resumed_detail.summary,
                sealed_session: None,
                replaced_live_segments: Some(resumed_detail.segments),
                resume_markers_ms: resumed_detail.resume_markers_ms,
                deduplicated_rewind: dedup,
            });
        }
    }

    // 3. Start a brand-new session.
    let created = create_new_active_session(conn, segment, ctx, incoming_key)?;
    Ok(TranscriptSessionIngestOutcome {
        change: TranscriptSessionChangeKind::Started,
        active_session: created.summary,
        sealed_session: None,
        replaced_live_segments: Some(created.segments),
        resume_markers_ms: created.resume_markers_ms,
        deduplicated_rewind: false,
    })
}

fn reopen_and_append_session(
    conn: &Connection,
    mut detail: TranscriptSessionDetail,
    segment: TranscriptSegment,
    ctx: &TranscriptSessionContext,
    now_ms: i64,
) -> rusqlite::Result<(TranscriptSessionDetail, bool)> {
    // Ensure no other session remains marked active.
    conn.execute("UPDATE transcript_sessions SET is_active = 0 WHERE is_active = 1", [])?;
    detail.summary.is_active = true;
    detail.summary.cutoff_reason = TranscriptSessionCutoffReason::Active;
    detail.summary.resumed_count = detail.summary.resumed_count.saturating_add(1);
    let near_last_marker = detail
        .resume_markers_ms
        .last()
        .map(|m| (now_ms - *m).abs() < 15_000)
        .unwrap_or(false);
    if !near_last_marker {
        detail.resume_markers_ms.push(now_ms);
    }
    if detail.summary.source_url.is_none() && ctx.source_url.is_some() {
        detail.summary.source_url = ctx.source_url.clone();
    }

    let dedup = is_rewind_duplicate(&detail.segments, &segment.text);
    if !dedup {
        detail.segments.push(segment);
    }
    detail.summary.ended_at_ms = detail.summary.ended_at_ms.max(now_ms);
    recompute_detail_stats(&mut detail);
    upsert_detail(conn, &detail)?;
    Ok((detail, dedup))
}

fn create_new_active_session(
    conn: &Connection,
    segment: TranscriptSegment,
    ctx: &TranscriptSessionContext,
    incoming_key: Option<String>,
) -> rusqlite::Result<TranscriptSessionDetail> {
    conn.execute("UPDATE transcript_sessions SET is_active = 0 WHERE is_active = 1", [])?;
    let started_at_ms = segment.timestamp.timestamp_millis();
    let source_kind = classify_source_kind(incoming_key.as_deref());
    let title = default_session_title(source_kind, ctx, started_at_ms);

    let mut detail = TranscriptSessionDetail {
        summary: TranscriptSessionSummary {
            id: Uuid::new_v4().to_string(),
            title,
            source_kind,
            source_key: incoming_key,
            source_url: ctx.source_url.clone(),
            context_label: ctx.context_label.clone(),
            started_at_ms,
            ended_at_ms: started_at_ms,
            duration_secs: 0,
            segment_count: 1,
            word_count: 0,
            speakers: Vec::new(),
            preview_text: String::new(),
            cutoff_reason: TranscriptSessionCutoffReason::Active,
            is_active: true,
            resumed_count: 0,
            markdown_file_name: None,
            markdown_path: None,
        },
        segments: vec![segment],
        resume_markers_ms: Vec::new(),
        flagged_excerpts: Vec::new(),
        page_contexts: Vec::new(),
    };
    recompute_detail_stats(&mut detail);
    upsert_detail(conn, &detail)?;
    Ok(detail)
}

/// Seals the currently active session (if any) with the given cutoff reason and returns its full detail.
pub fn seal_active_session(
    conn: &Connection,
    reason: TranscriptSessionCutoffReason,
) -> Option<TranscriptSessionDetail> {
    let active = get_active_session(conn)?;
    seal_detail_in_db(conn, active, reason)
}

/// Used when the user clicks destructive Clear on the live transcript.
/// - If the active session was fresh (`resumed_count == 0`), discards it cleanly without touching past history.
/// - If the active session had previously been resumed from history (`resumed_count > 0`), seals it
///   instead of deleting so earlier saved history isn't unexpectedly lost.
pub fn clear_active_session_on_discard(conn: &Connection) -> Option<TranscriptSessionDetail> {
    let active = get_active_session(conn)?;
    if active.summary.resumed_count > 0 {
        return seal_detail_in_db(conn, active, TranscriptSessionCutoffReason::Manual);
    }
    let _ = conn.execute(
        "DELETE FROM transcript_sessions WHERE id = ?1",
        params![active.summary.id],
    );
    None
}

pub fn list_sessions(
    conn: &Connection,
    limit: usize,
    query: Option<&str>,
) -> Vec<TranscriptSessionSummary> {
    let lim = limit.clamp(1, 500) as i64;
    let q = query.map(str::trim).filter(|s| !s.is_empty());

    if let Some(needle) = q {
        let escaped = needle
            .to_ascii_lowercase()
            .replace('\\', "\\\\")
            .replace('%', "\\%")
            .replace('_', "\\_");
        let like = format!("%{escaped}%");
        let sql = format!(
            "SELECT {SELECT_SUMMARY_COLS} FROM transcript_sessions
             WHERE LOWER(title) LIKE ?1 ESCAPE '\\'
                OR LOWER(COALESCE(context_label, '')) LIKE ?1 ESCAPE '\\'
                OR LOWER(speakers_json) LIKE ?1 ESCAPE '\\'
                OR LOWER(preview_text) LIKE ?1 ESCAPE '\\'
                OR LOWER(segments_json) LIKE ?1 ESCAPE '\\'
             ORDER BY is_active DESC, ended_at_ms DESC
             LIMIT ?2"
        );
        let mut stmt = match conn.prepare(&sql) {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };
        let rows = match stmt.query_map(params![like, lim], row_to_summary) {
            Ok(r) => r,
            Err(_) => return Vec::new(),
        };
        return rows.flatten().collect();
    }

    let sql = format!(
        "SELECT {SELECT_SUMMARY_COLS} FROM transcript_sessions
         ORDER BY is_active DESC, ended_at_ms DESC
         LIMIT ?1"
    );
    let mut stmt = match conn.prepare(&sql) {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };
    let rows = match stmt.query_map(params![lim], row_to_summary) {
        Ok(r) => r,
        Err(_) => return Vec::new(),
    };
    rows.flatten().collect()
}

pub fn rename_session(
    conn: &Connection,
    session_id: &str,
    new_title: &str,
) -> Result<TranscriptSessionSummary, String> {
    let scrubbed = shared_types::redact::redact_secrets_and_pii(new_title);
    let clean = truncate_chars(&scrubbed, 120);
    if clean.is_empty() {
        return Err("Session title cannot be empty".to_string());
    }
    let mut detail = get_session_detail(conn, session_id)
        .ok_or_else(|| "Transcript session not found".to_string())?;
    detail.summary.title = clean;
    upsert_detail(conn, &detail).map_err(|e| format!("Failed to rename session: {e}"))?;
    Ok(detail.summary)
}

/// Deletes a transcript session by ID and returns its optional `markdown_file_name`.
pub fn delete_session(conn: &Connection, session_id: &str) -> Result<Option<String>, String> {
    let existing = get_session_detail(conn, session_id);
    let md_name = existing
        .as_ref()
        .and_then(|d| d.summary.markdown_file_name.clone());
    let deleted = conn
        .execute("DELETE FROM transcript_sessions WHERE id = ?1", params![session_id])
        .map_err(|e| format!("Failed to delete session: {e}"))?;
    if deleted == 0 {
        return Err("Transcript session not found".to_string());
    }
    Ok(md_name)
}

/// Merges two sessions chronologically (`older_id` absorbs `newer_id`, deleting `newer_id`).
/// Returns the merged session detail and the removed session's optional `markdown_file_name`.
pub fn merge_sessions(
    conn: &Connection,
    older_id: &str,
    newer_id: &str,
) -> Result<(TranscriptSessionDetail, Option<String>), String> {
    if older_id == newer_id {
        return Err("Cannot merge a session with itself".to_string());
    }
    let mut a = get_session_detail(conn, older_id)
        .ok_or_else(|| "Older transcript session not found".to_string())?;
    let mut b = get_session_detail(conn, newer_id)
        .ok_or_else(|| "Newer transcript session not found".to_string())?;

    // Ensure `a` is chronologically earlier than `b`.
    if a.summary.started_at_ms > b.summary.started_at_ms {
        std::mem::swap(&mut a, &mut b);
    }

    let removed_id = b.summary.id.clone();
    let removed_md = b.summary.markdown_file_name.clone();

    let mut seen_seg_ids: HashSet<Uuid> = a.segments.iter().map(|s| s.id).collect();
    let boundary_ts = b
        .segments
        .first()
        .map(|s| s.timestamp.timestamp_millis())
        .unwrap_or(b.summary.started_at_ms);

    for seg in b.segments {
        if seen_seg_ids.insert(seg.id) {
            a.segments.push(seg);
        }
    }
    a.segments.sort_by_key(|s| s.timestamp.timestamp_millis());

    if boundary_ts > a.summary.ended_at_ms + RESUME_MARKER_MIN_GAP_MS {
        a.resume_markers_ms.push(boundary_ts);
    }
    for m in b.resume_markers_ms {
        if !a.resume_markers_ms.contains(&m) {
            a.resume_markers_ms.push(m);
        }
    }
    a.resume_markers_ms.sort_unstable();

    for flag in b.flagged_excerpts {
        if !a
            .flagged_excerpts
            .iter()
            .any(|f| f.text == flag.text && f.speaker_label == flag.speaker_label)
        {
            a.flagged_excerpts.push(flag);
        }
    }
    for ctx in b.page_contexts {
        if !a
            .page_contexts
            .iter()
            .any(|c| c.window_title == ctx.window_title && c.text == ctx.text)
        {
            a.page_contexts.push(ctx);
        }
    }

    a.summary.ended_at_ms = a.summary.ended_at_ms.max(b.summary.ended_at_ms);
    a.summary.is_active = a.summary.is_active || b.summary.is_active;
    if a.summary.is_active {
        a.summary.cutoff_reason = TranscriptSessionCutoffReason::Active;
    } else {
        a.summary.cutoff_reason = b.summary.cutoff_reason;
    }
    a.summary.resumed_count = a
        .summary
        .resumed_count
        .saturating_add(b.summary.resumed_count)
        .saturating_add(1);
    if a.summary.source_url.is_none() {
        a.summary.source_url = b.summary.source_url;
    }
    recompute_detail_stats(&mut a);

    struct SavepointGuard<'a> {
        conn: &'a Connection,
        name: &'static str,
        committed: bool,
    }
    impl<'a> SavepointGuard<'a> {
        fn begin(conn: &'a Connection, name: &'static str) -> rusqlite::Result<Self> {
            conn.execute_batch(&format!("SAVEPOINT {name};"))?;
            Ok(Self {
                conn,
                name,
                committed: false,
            })
        }
        fn commit(mut self) -> rusqlite::Result<()> {
            self.conn
                .execute_batch(&format!("RELEASE SAVEPOINT {};", self.name))?;
            self.committed = true;
            Ok(())
        }
    }
    impl Drop for SavepointGuard<'_> {
        fn drop(&mut self) {
            if !self.committed {
                let _ = self.conn.execute_batch(&format!(
                    "ROLLBACK TO SAVEPOINT {0}; RELEASE SAVEPOINT {0};",
                    self.name
                ));
            }
        }
    }

    let sp = SavepointGuard::begin(conn, "merge_transcript_sessions")
        .map_err(|e| format!("Failed to start merge transaction: {e}"))?;
    upsert_detail(conn, &a).map_err(|e| format!("Failed to save merged session: {e}"))?;
    conn.execute("DELETE FROM transcript_sessions WHERE id = ?1", params![removed_id])
        .map_err(|e| format!("Failed to remove merged session: {e}"))?;
    sp.commit()
        .map_err(|e| format!("Failed to commit merge transaction: {e}"))?;

    Ok((a, removed_md))
}

pub fn update_session_markdown_meta(
    conn: &Connection,
    session_id: &str,
    file_name: &str,
    path: &str,
) {
    let _ = conn.execute(
        "UPDATE transcript_sessions
         SET markdown_file_name = ?1, markdown_path = ?2, updated_at_ms = ?3
         WHERE id = ?4",
        params![file_name, path, Utc::now().timestamp_millis(), session_id],
    );
}

pub fn sync_session_extras(
    conn: &Connection,
    session_id: &str,
    flagged: Vec<TranscriptSessionFlag>,
    page_contexts: Vec<TranscriptSessionPageContext>,
    title_override: Option<&str>,
) -> Option<TranscriptSessionDetail> {
    let mut detail = get_session_detail(conn, session_id)?;
    if !flagged.is_empty() {
        detail.flagged_excerpts = flagged
            .into_iter()
            .map(|mut f| {
                f.text = shared_types::redact::redact_secrets_and_pii(&f.text);
                f.speaker_label = shared_types::redact::redact_secrets_and_pii(&f.speaker_label);
                f
            })
            .collect();
    }
    if !page_contexts.is_empty() {
        detail.page_contexts = page_contexts
            .into_iter()
            .map(|mut p| {
                p.window_title = shared_types::redact::redact_secrets_and_pii(&p.window_title);
                p.url = p.url.as_deref().map(shared_types::redact::redact_url);
                p.text = shared_types::redact::redact_secrets_and_pii(&p.text);
                p
            })
            .collect();
    }
    if let Some(title) = title_override.map(str::trim).filter(|s| !s.is_empty()) {
        let scrubbed = shared_types::redact::redact_secrets_and_pii(title);
        detail.summary.title = truncate_chars(&scrubbed, 120);
    }
    recompute_detail_stats(&mut detail);
    let _ = upsert_detail(conn, &detail);
    Some(detail)
}

pub fn rename_speaker_in_active_session(conn: &Connection, speaker_id: &str, new_label: &str) {
    let Some(mut active) = get_active_session(conn) else {
        return;
    };
    let clean_label = shared_types::redact::redact_secrets_and_pii(new_label);
    let mut changed = false;
    for seg in &mut active.segments {
        if seg.speaker_id.as_deref() == Some(speaker_id) {
            seg.speaker_label = Some(clean_label.clone());
            changed = true;
        }
    }
    if changed {
        recompute_detail_stats(&mut active);
        let _ = upsert_detail(conn, &active);
    }
}

pub fn merge_speakers_in_active_session(
    conn: &Connection,
    source_id: &str,
    target_id: &str,
    target_label: &str,
    target_color: Option<u8>,
) {
    let Some(mut active) = get_active_session(conn) else {
        return;
    };
    let clean_label = shared_types::redact::redact_secrets_and_pii(target_label);
    let mut changed = false;
    for seg in &mut active.segments {
        if seg.speaker_id.as_deref() == Some(source_id) {
            seg.speaker_id = Some(target_id.to_string());
            seg.speaker_label = Some(clean_label.clone());
            if target_color.is_some() {
                seg.speaker_color = target_color;
            }
            changed = true;
        }
    }
    if changed {
        recompute_detail_stats(&mut active);
        let _ = upsert_detail(conn, &active);
    }
}

/// Replaces the in-memory live `transcripts` ring buffer with a session's segments (e.g. on auto-split or auto-resume).
pub fn replace_live_ring(
    ring: &mut VecDeque<TranscriptSegment>,
    segments: &[TranscriptSegment],
    max_transcripts: usize,
) {
    ring.clear();
    let start = segments.len().saturating_sub(max_transcripts);
    for seg in &segments[start..] {
        ring.push_back(seg.clone());
    }
}

/// Returns `(session_count, approx_payload_bytes)` for `transcript_sessions` in `memory.db`.
pub fn sessions_storage_stats(conn: &Connection) -> (usize, u64) {
    conn.query_row(
        "SELECT COUNT(*),
                COALESCE(SUM(
                    LENGTH(CAST(title AS BLOB))
                    + LENGTH(CAST(preview_text AS BLOB))
                    + LENGTH(CAST(speakers_json AS BLOB))
                    + LENGTH(CAST(resume_markers_json AS BLOB))
                    + LENGTH(CAST(segments_json AS BLOB))
                    + LENGTH(CAST(flagged_json AS BLOB))
                    + LENGTH(CAST(page_contexts_json AS BLOB))
                ), 0)
         FROM transcript_sessions",
        [],
        |r| {
            Ok((
                r.get::<_, i64>(0)?.max(0) as usize,
                r.get::<_, i64>(1)?.max(0) as u64,
            ))
        },
    )
    .unwrap_or((0, 0))
}

/// Enforces rolling retention (age, session count, and byte budget) on archived `transcript_sessions`
/// inside `memory.db`. Never deletes an active live session (`is_active = 1`).
pub fn prune_sessions(
    conn: &Connection,
    now_ms: i64,
    max_age_days: u32,
    max_sessions: usize,
    max_bytes: u64,
) -> usize {
    let mut deleted_total = 0usize;

    // 1. Prune inactive sessions older than `max_age_days`.
    if max_age_days > 0 {
        let cutoff_ms = now_ms.saturating_sub(i64::from(max_age_days) * 24 * 60 * 60 * 1000);
        if let Ok(n) = conn.execute(
            "DELETE FROM transcript_sessions WHERE is_active = 0 AND ended_at_ms < ?1",
            params![cutoff_ms],
        ) {
            deleted_total += n;
        }
    }

    // 2. Enforce max archived session count (evict oldest by `ended_at_ms`).
    if max_sessions > 0 {
        let excess_ids: Vec<String> = conn
            .prepare(
                "SELECT id FROM transcript_sessions
                 WHERE is_active = 0
                 ORDER BY ended_at_ms DESC
                 LIMIT -1 OFFSET ?1",
            )
            .ok()
            .and_then(|mut s| {
                s.query_map(params![max_sessions as i64], |r| r.get::<_, String>(0))
                    .ok()
                    .map(|it| it.flatten().collect())
            })
            .unwrap_or_default();
        for id in excess_ids {
            if conn
                .execute("DELETE FROM transcript_sessions WHERE id = ?1", params![id])
                .unwrap_or(0)
                > 0
            {
                deleted_total += 1;
            }
        }
    }

    // 3. Enforce max byte cap (evict oldest inactive sessions until total payload <= max_bytes).
    if max_bytes > 0 {
        let rows: Vec<(String, u64)> = conn
            .prepare(
                "SELECT id,
                        (LENGTH(CAST(title AS BLOB))
                         + LENGTH(CAST(preview_text AS BLOB))
                         + LENGTH(CAST(speakers_json AS BLOB))
                         + LENGTH(CAST(resume_markers_json AS BLOB))
                         + LENGTH(CAST(segments_json AS BLOB))
                         + LENGTH(CAST(flagged_json AS BLOB))
                         + LENGTH(CAST(page_contexts_json AS BLOB))) AS sz
                 FROM transcript_sessions
                 WHERE is_active = 0
                 ORDER BY ended_at_ms ASC",
            )
            .ok()
            .and_then(|mut s| {
                s.query_map([], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?.max(0) as u64))
                })
                .ok()
                .map(|it| it.flatten().collect())
            })
            .unwrap_or_default();

        let mut total_bytes: u64 = rows.iter().map(|(_, sz)| *sz).sum();
        for (id, sz) in rows {
            if total_bytes <= max_bytes {
                break;
            }
            if conn
                .execute("DELETE FROM transcript_sessions WHERE id = ?1", params![id])
                .unwrap_or(0)
                > 0
            {
                deleted_total += 1;
                total_bytes = total_bytes.saturating_sub(sz);
            }
        }
    }

    deleted_total
}

/// Clears all saved transcript sessions from `memory.db` (called from Settings → My Data → Clear).
pub fn clear_all_sessions(conn: &Connection) -> usize {
    conn.execute("DELETE FROM transcript_sessions", [])
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use shared_types::{TranscriptSource, TranscriptSpeaker};

    fn test_db() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        init_transcript_sessions_schema(&conn).unwrap();
        conn
    }

    fn seg_at(ts_ms: i64, text: &str, speaker: TranscriptSpeaker) -> TranscriptSegment {
        let mut s = TranscriptSegment::new(speaker, TranscriptSource::SystemAudio, text);
        s.timestamp = Utc.timestamp_millis_opt(ts_ms).unwrap();
        s
    }

    fn yt_ctx(vid: &str, title: &str) -> TranscriptSessionContext {
        TranscriptSessionContext {
            source_key: Some(format!("youtube:{vid}")),
            source_label: Some(title.to_string()),
            source_url: Some(format!("https://www.youtube.com/watch?v={vid}")),
            context_label: Some(format!("Google Chrome — {title} - YouTube")),
        }
    }

    fn meet_ctx(room: &str, title: &str) -> TranscriptSessionContext {
        TranscriptSessionContext {
            source_key: Some(format!("meeting:meet.google.com:{room}")),
            source_label: Some(title.to_string()),
            source_url: Some(format!("https://meet.google.com/{room}")),
            context_label: Some(format!("Google Chrome — {title}")),
        }
    }

    #[test]
    fn splits_cleanly_between_youtube_videos_and_auto_resumes_paused_video() {
        let conn = test_db();
        let t0 = 1_700_000_000_000_i64;

        // 1. Start watching Video A
        let r1 = ingest_transcript_segment(
            &conn,
            seg_at(t0, "Welcome to this deep dive on Rust async runtimes.", TranscriptSpeaker::System),
            &yt_ctx("vidA", "Rust Async Deep Dive"),
        )
        .unwrap();
        assert_eq!(r1.change, TranscriptSessionChangeKind::Started);
        assert_eq!(r1.active_session.title, "Rust Async Deep Dive");
        assert_eq!(r1.active_session.source_kind, TranscriptSessionSourceKind::Video);
        let vid_a_id = r1.active_session.id.clone();

        // 2. Alt-tab to VS Code (source_key = None) while Video A keeps playing -> stays in Video A!
        let r2 = ingest_transcript_segment(
            &conn,
            seg_at(t0 + 10_000, "Tokio schedules tasks across worker threads.", TranscriptSpeaker::System),
            &TranscriptSessionContext::default(),
        )
        .unwrap();
        assert_eq!(r2.change, TranscriptSessionChangeKind::Updated);
        assert_eq!(r2.active_session.id, vid_a_id);
        assert_eq!(r2.active_session.segment_count, 2);

        // 3. Switch to Video B -> seals Video A with MediaSwitch and starts Video B
        let r3 = ingest_transcript_segment(
            &conn,
            seg_at(t0 + 60_000, "Today we are making sourdough bread from scratch.", TranscriptSpeaker::System),
            &yt_ctx("vidB", "Sourdough Bread Guide"),
        )
        .unwrap();
        assert_eq!(r3.change, TranscriptSessionChangeKind::Started);
        assert_ne!(r3.active_session.id, vid_a_id);
        assert_eq!(r3.active_session.title, "Sourdough Bread Guide");
        let sealed_a = r3.sealed_session.expect("Video A should be sealed");
        assert_eq!(sealed_a.summary.id, vid_a_id);
        assert_eq!(
            sealed_a.summary.cutoff_reason,
            TranscriptSessionCutoffReason::MediaSwitch
        );

        // 4. Two hours later, return to Video A with a rewound repeat sentence -> auto-resumes Video A & deduplicates!
        let two_hours = 2 * 60 * 60 * 1000;
        let r4 = ingest_transcript_segment(
            &conn,
            seg_at(
                t0 + two_hours,
                "Tokio schedules tasks across worker threads.",
                TranscriptSpeaker::System,
            ),
            &yt_ctx("vidA", "Rust Async Deep Dive"),
        )
        .unwrap();
        assert_eq!(r4.change, TranscriptSessionChangeKind::Resumed);
        assert_eq!(r4.active_session.id, vid_a_id);
        assert!(r4.deduplicated_rewind);
        assert_eq!(r4.active_session.segment_count, 2);
        assert_eq!(r4.active_session.resumed_count, 1);
        assert_eq!(r4.resume_markers_ms.len(), 1);

        // 5. Next fresh sentence on Video A appends normally!
        let r5 = ingest_transcript_segment(
            &conn,
            seg_at(
                t0 + two_hours + 8_000,
                "Now let's look at work stealing queues.",
                TranscriptSpeaker::System,
            ),
            &yt_ctx("vidA", "Rust Async Deep Dive"),
        )
        .unwrap();
        assert_eq!(r5.change, TranscriptSessionChangeKind::Updated);
        assert_eq!(r5.active_session.id, vid_a_id);
        assert_eq!(r5.active_session.segment_count, 3);
    }

    #[test]
    fn recurring_meeting_does_not_merge_next_day_but_handles_quick_reconnect() {
        let conn = test_db();
        let t0 = 1_700_000_000_000_i64;
        let standup = meet_ctx("abc-defg-hij", "Daily Standup");

        let r1 = ingest_transcript_segment(
            &conn,
            seg_at(t0, "Morning everyone, let's check sprint status.", TranscriptSpeaker::System),
            &standup,
        )
        .unwrap();
        let day1_id = r1.active_session.id.clone();

        // Seal as stopped (e.g. Wi-Fi dropped), then rejoin 4 minutes later -> resumes Day 1!
        let sealed = seal_active_session(&conn, TranscriptSessionCutoffReason::Stopped);
        assert!(sealed.is_some());

        let r2 = ingest_transcript_segment(
            &conn,
            seg_at(
                t0 + 4 * 60 * 1000,
                "Sorry I dropped for a second, back now.",
                TranscriptSpeaker::User,
            ),
            &standup,
        )
        .unwrap();
        assert_eq!(r2.change, TranscriptSessionChangeKind::Resumed);
        assert_eq!(r2.active_session.id, day1_id);
        assert_eq!(r2.active_session.segment_count, 2);

        // Seal Day 1, then join the exact same Meet URL 24 hours later -> brand new Day 2 session!
        seal_active_session(&conn, TranscriptSessionCutoffReason::MeetingEnded);
        let r3 = ingest_transcript_segment(
            &conn,
            seg_at(
                t0 + 24 * 60 * 60 * 1000,
                "Good morning, Day 2 updates.",
                TranscriptSpeaker::System,
            ),
            &standup,
        )
        .unwrap();
        assert_eq!(r3.change, TranscriptSessionChangeKind::Started);
        assert_ne!(r3.active_session.id, day1_id);

        let all = list_sessions(&conn, 10, None);
        assert_eq!(all.len(), 2);
    }

    #[test]
    fn unlabeled_silence_gap_splits_and_merge_recombines_sessions() {
        let conn = test_db();
        let t0 = 1_700_000_000_000_i64;

        let r1 = ingest_transcript_segment(
            &conn,
            seg_at(t0, "First part of our whiteboard discussion.", TranscriptSpeaker::User),
            &TranscriptSessionContext::default(),
        )
        .unwrap();
        let id1 = r1.active_session.id.clone();

        // 15 minute silence gap (> 10m unlabeled threshold) -> new session
        let r2 = ingest_transcript_segment(
            &conn,
            seg_at(
                t0 + 15 * 60 * 1000,
                "Second part after grabbing coffee.",
                TranscriptSpeaker::User,
            ),
            &TranscriptSessionContext::default(),
        )
        .unwrap();
        assert_eq!(r2.change, TranscriptSessionChangeKind::Started);
        let id2 = r2.active_session.id.clone();
        assert_ne!(id1, id2);

        // Merge them back together
        let (merged, _) = merge_sessions(&conn, &id1, &id2).unwrap();
        assert_eq!(merged.summary.id, id1);
        assert_eq!(merged.segments.len(), 2);
        assert_eq!(merged.resume_markers_ms.len(), 1);
        assert_eq!(list_sessions(&conn, 10, None).len(), 1);
    }

    #[test]
    fn adopts_source_key_when_detected_shortly_after_unlabeled_start() {
        let conn = test_db();
        let t0 = 1_700_000_000_000_i64;

        let r1 = ingest_transcript_segment(
            &conn,
            seg_at(t0, "Hey everyone can you hear me?", TranscriptSpeaker::User),
            &TranscriptSessionContext::default(),
        )
        .unwrap();
        let id1 = r1.active_session.id.clone();

        let r2 = ingest_transcript_segment(
            &conn,
            seg_at(t0 + 8_000, "Yep loud and clear!", TranscriptSpeaker::System),
            &meet_ctx("xyz-123", "Design Review"),
        )
        .unwrap();
        assert_eq!(r2.change, TranscriptSessionChangeKind::Updated);
        assert_eq!(r2.active_session.id, id1);
        assert_eq!(r2.active_session.title, "Design Review");
        assert_eq!(
            r2.active_session.source_kind,
            TranscriptSessionSourceKind::Meeting
        );
    }

    #[test]
    fn search_and_rename_and_delete_sessions() {
        let conn = test_db();
        let t0 = 1_700_000_000_000_i64;

        let r1 = ingest_transcript_segment(
            &conn,
            seg_at(t0, "Discussing Kubernetes ingress controllers.", TranscriptSpeaker::System),
            &yt_ctx("k8s1", "K8s Networking"),
        )
        .unwrap();
        let id1 = r1.active_session.id;

        let renamed = rename_session(&conn, &id1, "Infrastructure Review").unwrap();
        assert_eq!(renamed.title, "Infrastructure Review");

        // Search matches both renamed title and transcript body text
        assert_eq!(list_sessions(&conn, 10, Some("infrastructure")).len(), 1);
        assert_eq!(list_sessions(&conn, 10, Some("kubernetes")).len(), 1);
        assert_eq!(list_sessions(&conn, 10, Some("nonexistent")).len(), 0);

        delete_session(&conn, &id1).unwrap();
        assert!(list_sessions(&conn, 10, None).is_empty());
    }

    #[test]
    fn prune_enforces_age_count_and_byte_caps_while_preserving_active_session() {
        let conn = test_db();
        let day_ms = 24 * 60 * 60 * 1000_i64;
        let now_ms = 1_800_000_000_000_i64;

        // 1. Old archived session (100 days old) -> should be pruned by 90d age limit
        ingest_transcript_segment(
            &conn,
            seg_at(now_ms - 100 * day_ms, "Ancient meeting notes.", TranscriptSpeaker::System),
            &yt_ctx("old1", "Old Session"),
        )
        .unwrap();
        seal_active_session(&conn, TranscriptSessionCutoffReason::Stopped);

        // 2. Three recent archived sessions
        for idx in 1..=3 {
            let text = format!("Recent video transcript payload number {idx} {}", "word ".repeat(80));
            ingest_transcript_segment(
                &conn,
                seg_at(now_ms - (4 - idx as i64) * day_ms, &text, TranscriptSpeaker::System),
                &yt_ctx(&format!("recent{idx}"), &format!("Recent {idx}")),
            )
            .unwrap();
            seal_active_session(&conn, TranscriptSessionCutoffReason::Stopped);
        }

        // 3. One currently active live session (must NEVER be pruned)
        ingest_transcript_segment(
            &conn,
            seg_at(now_ms, "Currently active live session.", TranscriptSpeaker::System),
            &yt_ctx("live1", "Live Video"),
        )
        .unwrap();

        let (count_before, bytes_before) = sessions_storage_stats(&conn);
        assert_eq!(count_before, 5);
        assert!(bytes_before > 500);

        // Prune with 90d age + max 2 archived sessions -> deletes ancient + oldest recent (2 deleted)
        let deleted = prune_sessions(&conn, now_ms, 90, 2, 10 * 1024 * 1024);
        assert_eq!(deleted, 2);
        let remaining = list_sessions(&conn, 10, None);
        assert_eq!(remaining.len(), 3); // 1 active + 2 newest archived
        assert!(remaining.iter().any(|s| s.is_active && s.title == "Live Video"));
        assert!(remaining.iter().any(|s| s.title == "Recent 3"));
        assert!(remaining.iter().any(|s| s.title == "Recent 2"));

        // Enforce a tight byte cap (1 byte) -> evicts remaining archived sessions but keeps active!
        let deleted_by_bytes = prune_sessions(&conn, now_ms, 90, 10, 1);
        assert_eq!(deleted_by_bytes, 2);
        let after_byte_cap = list_sessions(&conn, 10, None);
        assert_eq!(after_byte_cap.len(), 1);
        assert!(after_byte_cap[0].is_active);
    }

    #[test]
    fn redacts_secrets_and_escapes_like_wildcards_in_transcript_sessions() {
        let conn = test_db();
        let t0 = 1_750_000_000_000_i64;
        let dummy_key = "sk-proj-abcdefghijklmnopqrstuvwxyz123456";
        let ctx = TranscriptSessionContext {
            source_key: Some("meeting:meet.example.com:room_1".into()),
            source_label: Some(format!("Sync with user@example.com {dummy_key}")),
            source_url: Some(format!(
                "https://meet.example.com/room?token={dummy_key}&tab=notes"
            )),
            context_label: Some(format!("Chrome — {dummy_key}")),
        };
        let outcome = ingest_transcript_segment(
            &conn,
            seg_at(t0, &format!("Rotate {dummy_key} for 50% target_rate"), TranscriptSpeaker::User),
            &ctx,
        )
        .unwrap();
        let id = outcome.active_session.id.clone();

        assert!(!outcome.active_session.title.contains(dummy_key));
        assert!(!outcome.active_session.preview_text.contains(dummy_key));
        assert!(
            !outcome
                .active_session
                .source_url
                .as_deref()
                .unwrap_or("")
                .contains(dummy_key)
        );
        assert!(
            !outcome
                .active_session
                .context_label
                .as_deref()
                .unwrap_or("")
                .contains(dummy_key)
        );

        let synced = sync_session_extras(
            &conn,
            &id,
            vec![TranscriptSessionFlag {
                is_phrase: false,
                timestamp_ms: Some(t0),
                speaker_label: "user@example.com".into(),
                text: format!("Flagged {dummy_key}"),
            }],
            vec![TranscriptSessionPageContext {
                captured_at: Some("2026-12-28T10:00:00Z".into()),
                app_name: "Chrome".into(),
                window_title: format!("Docs {dummy_key}"),
                url: Some(format!("https://docs.example.com/page?api_key={dummy_key}")),
                text: format!("Body {dummy_key}"),
            }],
            Some(&format!("Review {dummy_key}")),
        )
        .unwrap();
        assert!(!synced.summary.title.contains(dummy_key));
        assert!(!synced.flagged_excerpts[0].text.contains(dummy_key));
        assert!(!synced.page_contexts[0].window_title.contains(dummy_key));
        assert!(!synced.page_contexts[0].text.contains(dummy_key));
        assert!(
            !synced.page_contexts[0]
                .url
                .as_deref()
                .unwrap_or("")
                .contains(dummy_key)
        );

        let renamed = rename_session(&conn, &id, &format!("Notes {dummy_key}")).unwrap();
        assert!(!renamed.title.contains(dummy_key));

        // LIKE wildcard escaping: literal `%` and `_` must not match unrelated sessions.
        ingest_transcript_segment(
            &conn,
            seg_at(t0 + 20 * 60 * 1000, "Plain status update without wildcards", TranscriptSpeaker::User),
            &yt_ctx("plain1", "Plain Status"),
        )
        .unwrap();
        let pct_hits = list_sessions(&conn, 10, Some("50%"));
        assert_eq!(pct_hits.len(), 1);
        assert_eq!(pct_hits[0].id, id);
        let underscore_hits = list_sessions(&conn, 10, Some("target_rate"));
        assert_eq!(underscore_hits.len(), 1);
        assert_eq!(underscore_hits[0].id, id);
        assert!(list_sessions(&conn, 10, Some("50_")).is_empty());
    }
}
