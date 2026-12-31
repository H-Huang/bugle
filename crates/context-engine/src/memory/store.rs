use chrono::{DateTime, TimeZone, Utc};
use parking_lot::{Mutex, RwLock};
use rusqlite::{params, Connection, OptionalExtension, Transaction, TransactionBehavior};
use shared_types::{
    ContextSnapshot, DashcamSettings, DashcamStatus, MemorySearchHit, SavedDashcamClip,
    TimelineItem, TranscriptSegment, TranscriptSpeaker,
};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use uuid::Uuid;

#[derive(Debug, Clone)]
struct ActivePinnedSession {
    id: String,
    title: String,
    started_at: DateTime<Utc>,
}

#[derive(Debug, Clone)]
pub(crate) struct CachedOcrRun {
    pub(crate) timestamp: DateTime<Utc>,
    pub(crate) image_hash: Option<u64>,
    pub(crate) ocr_text: Option<String>,
}

struct LastOcrRun {
    app_name: String,
    window_title: String,
    url: Option<String>,
    context_key: Option<String>,
    timestamp: DateTime<Utc>,
    image_hash: Option<u64>,
    ocr_text: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PruneReport {
    pub deleted_snapshots: usize,
    pub deleted_transcripts: usize,
    pub deleted_frame_files: usize,
    pub freed_bytes: u64,
}

#[inline]
fn starts_with_ascii_icase(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len() && s.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

/// Strips boilerplate metadata/section headers (`Active App:`, `URL:`, `--- OCR Text ---`, etc.)
/// from `combined_text` and collapses whitespace into a concise, high-signal single-line excerpt.
pub fn clean_screen_excerpt(raw: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut out = String::with_capacity(max_chars.min(raw.len()).saturating_add(4));
    let mut char_count = 0usize;
    let mut truncated = false;
    let mut has_any_line = false;

    'lines: for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if starts_with_ascii_icase(trimmed, "active app:")
            || starts_with_ascii_icase(trimmed, "window:")
            || starts_with_ascii_icase(trimmed, "url:")
            || trimmed.eq_ignore_ascii_case("--- accessibility text ---")
            || trimmed.eq_ignore_ascii_case("--- ocr text ---")
            || trimmed.eq_ignore_ascii_case("--- selected text ---")
        {
            continue;
        }

        let mut first_word = true;
        for word in trimmed.split_whitespace() {
            if first_word {
                if has_any_line {
                    // Emit " · " (3 chars) between non-empty lines
                    for ch in [' ', '·', ' '] {
                        if char_count >= max_chars {
                            truncated = true;
                            break 'lines;
                        }
                        out.push(ch);
                        char_count += 1;
                    }
                }
                has_any_line = true;
                first_word = false;
            } else {
                if char_count >= max_chars {
                    truncated = true;
                    break 'lines;
                }
                out.push(' ');
                char_count += 1;
            }

            if word.is_ascii() {
                let remaining = max_chars.saturating_sub(char_count);
                if word.len() <= remaining {
                    out.push_str(word);
                    char_count += word.len();
                } else {
                    out.push_str(&word[..remaining]);
                    truncated = true;
                    break 'lines;
                }
            } else {
                for ch in word.chars() {
                    if char_count >= max_chars {
                        truncated = true;
                        break 'lines;
                    }
                    out.push(ch);
                    char_count += 1;
                }
            }
        }
    }

    if truncated {
        let trimmed_len = out.trim_end().len();
        out.truncate(trimmed_len);
        out.push('…');
    }
    out
}

pub struct ContextStore {
    max_snapshots: usize,
    max_transcripts: usize,
    snapshots: RwLock<VecDeque<ContextSnapshot>>,
    transcripts: RwLock<VecDeque<TranscriptSegment>>,
    db: Mutex<Connection>,
    frames_dir: PathBuf,
    latest_json_path: PathBuf,
    /// Monotonic sequence assigned under `self.db.lock()` and checked under `latest_json_lock`
    /// so concurrent writers outside `self.db.lock()` can never clobber a newer `latest.json`.
    latest_json_seq: AtomicU64,
    latest_json_lock: Mutex<u64>,
    dir_ready: AtomicBool,
    active_session: RwLock<Option<ActivePinnedSession>>,
    /// Timestamp of the last actual Vision OCR execution for `(app_name, window_title, url)`
    /// so repeated passive snapshots reusing OCR text never infinitely reset the cooldown timer.
    last_ocr_run: Mutex<Option<LastOcrRun>>,
    /// Tier-1 in-RAM hot UI moment ring (last ~3 minutes of click/switch/visual-change keyframes).
    hot_moments: RwLock<super::moments::HotMomentRing>,
}

impl Default for ContextStore {
    fn default() -> Self {
        let base = dirs::cache_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join(shared_types::brand::APP_SLUG)
            .join("snapshots");
        Self::new(40, 400, base.join("latest.json"))
    }
}

fn escape_sql_like(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' | '%' | '_' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

/// FTS5 query for `search_memory_filtered`.
/// Ordering strictly by `f.rank` (without a secondary column or alias collision) enables SQLite
/// FTS5's native BM25-sorted scan (`INDEX 32`), streaming top hits directly without a `TEMP B-TREE`
/// and computing `snippet()` + `snapshots` joins only for rows up to `LIMIT`.
const SEARCH_MEMORY_FTS_SQL: &str = "
    SELECT
        f.kind,
        f.item_id,
        f.ts_ms,
        f.app_name,
        f.speaker_label,
        f.title,
        snippet(memory_fts, 6, '', '', '…', 28) AS snip,
        f.rank AS bm25_score,
        s.url,
        s.frame_path,
        s.redacted
    FROM memory_fts f
    LEFT JOIN snapshots s ON f.kind = 'screen' AND s.id = f.item_id
    WHERE memory_fts MATCH ?1
      AND f.ts_ms >= ?2
      AND f.ts_ms <= ?3
      AND (?4 IS NULL OR f.kind = ?4)
      AND (?5 IS NULL OR instr(lower(f.app_name), ?5) > 0)
      AND (?6 IS NULL OR (f.kind = 'screen' AND instr(lower(COALESCE(s.url, '')), ?6) > 0))
      AND (f.kind != 'screen' OR COALESCE(s.redacted, 0) = 0)
    ORDER BY f.rank
    LIMIT ?7
";

impl ContextStore {
    /// Creates an in-memory SQLite FTS5-backed store (ideal for tests and isolated instances).
    pub fn new(max_snapshots: usize, max_transcripts: usize, latest_json_path: PathBuf) -> Self {
        let conn = Connection::open_in_memory().expect("open in-memory SQLite dashcam DB");
        init_schema(&conn).expect("init in-memory dashcam schema");
        let frames_dir = latest_json_path
            .parent()
            .map(|p| p.join("frames"))
            .unwrap_or_else(|| {
                std::env::temp_dir().join(format!("{}-frames", shared_types::brand::APP_SLUG))
            });
        Self {
            max_snapshots: max_snapshots.max(1),
            max_transcripts: max_transcripts.max(1),
            snapshots: RwLock::new(VecDeque::with_capacity(max_snapshots.max(1))),
            transcripts: RwLock::new(VecDeque::with_capacity(max_transcripts.max(1))),
            db: Mutex::new(conn),
            frames_dir,
            latest_json_path,
            latest_json_seq: AtomicU64::new(0),
            latest_json_lock: Mutex::new(0),
            dir_ready: AtomicBool::new(false),
            active_session: RwLock::new(None),
            last_ocr_run: Mutex::new(None),
            hot_moments: RwLock::new(super::moments::HotMomentRing::default()),
        }
    }

    /// Opens the persistent Dashcam SQLite WAL + FTS5 ring buffer at the default app data directory.
    pub fn open_persistent_default() -> anyhow::Result<Self> {
        let data_dir = dirs::data_local_dir()
            .or_else(dirs::config_dir)
            .unwrap_or_else(std::env::temp_dir)
            .join(shared_types::brand::APP_SLUG)
            .join("dashcam");
        let cache_dir = dirs::cache_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join(shared_types::brand::APP_SLUG)
            .join("snapshots");
        Self::open_persistent(
            data_dir.join("memory.db"),
            data_dir.join("frames"),
            cache_dir.join("latest.json"),
        )
    }

    /// Opens a persistent SQLite WAL + FTS5 store at explicit paths and warms hot RAM caches.
    pub fn open_persistent(
        db_path: PathBuf,
        frames_dir: PathBuf,
        latest_json_path: PathBuf,
    ) -> anyhow::Result<Self> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
            }
        }
        std::fs::create_dir_all(&frames_dir)?;
        let conn = Connection::open(&db_path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&db_path, std::fs::Permissions::from_mode(0o600));
        }
        let _ = conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             PRAGMA temp_store=MEMORY;
             PRAGMA busy_timeout=5000;",
        );
        init_schema(&conn)?;
        // Any `pinned_session_id` left over from a prior process crash or abrupt quit has no
        // active in-memory session; unpin those rows on startup so retention/Clear Dashcam works.
        let _ = with_immediate_tx(&conn, |tx| {
            tx.execute(
                "UPDATE snapshots SET pinned_session_id = NULL WHERE pinned_session_id IS NOT NULL",
                [],
            )?;
            tx.execute(
                "UPDATE transcripts SET pinned_session_id = NULL WHERE pinned_session_id IS NOT NULL",
                [],
            )?;
            Ok(())
        });

        let max_snapshots = 40;
        let max_transcripts = 400;
        let warm_snaps = load_recent_snapshots_from_db(&conn, max_snapshots);
        let warm_transcripts = load_recent_transcripts_from_db(&conn, max_transcripts);

        Ok(Self {
            max_snapshots,
            max_transcripts,
            snapshots: RwLock::new(warm_snaps),
            transcripts: RwLock::new(warm_transcripts),
            db: Mutex::new(conn),
            frames_dir,
            latest_json_path,
            latest_json_seq: AtomicU64::new(0),
            latest_json_lock: Mutex::new(0),
            dir_ready: AtomicBool::new(false),
            active_session: RwLock::new(None),
            last_ocr_run: Mutex::new(None),
            hot_moments: RwLock::new(super::moments::HotMomentRing::default()),
        })
    }

    pub(crate) fn last_ocr_run_for(
        &self,
        app_name: &str,
        window_title: &str,
        url: Option<&str>,
        context_key: Option<&str>,
    ) -> Option<CachedOcrRun> {
        let guard = self.last_ocr_run.lock();
        guard.as_ref().and_then(|last| {
            if last.app_name == app_name
                && last.window_title == window_title
                && last.url.as_deref() == url
                && last.context_key.as_deref() == context_key
            {
                Some(CachedOcrRun {
                    timestamp: last.timestamp,
                    image_hash: last.image_hash,
                    ocr_text: last.ocr_text.clone(),
                })
            } else {
                None
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_ocr_run(
        &self,
        app_name: &str,
        window_title: &str,
        url: Option<&str>,
        context_key: Option<&str>,
        ts: DateTime<Utc>,
        image_hash: Option<u64>,
        ocr_text: Option<String>,
    ) {
        *self.last_ocr_run.lock() = Some(LastOcrRun {
            app_name: app_name.to_string(),
            window_title: window_title.to_string(),
            url: url.map(str::to_string),
            context_key: context_key.map(str::to_string),
            timestamp: ts,
            image_hash,
            ocr_text,
        });
    }

    pub fn push_hot_moment(&self, moment: super::moments::HotUiMoment) {
        self.hot_moments.write().push(moment);
    }

    pub fn query_hot_moments(
        &self,
        start_ms: i64,
        end_ms: i64,
        app_name: Option<&str>,
        only_with_changes: bool,
        limit: usize,
    ) -> Vec<super::moments::HotUiMoment> {
        let mut ring = self.hot_moments.write();
        ring.evict_expired(Utc::now());
        ring.query(start_ms, end_ms, app_name, only_with_changes, limit)
    }

    pub fn get_hot_moment_by_id(&self, id: &str) -> Option<super::moments::HotUiMoment> {
        let mut ring = self.hot_moments.write();
        ring.evict_expired(Utc::now());
        ring.get_by_id(id)
    }

    pub fn hot_moment_stats(&self) -> (usize, u64) {
        let mut ring = self.hot_moments.write();
        ring.evict_expired(Utc::now());
        ring.stats()
    }

    pub fn frames_dir(&self) -> &Path {
        &self.frames_dir
    }

    pub fn push_snapshot(&self, mut snapshot: ContextSnapshot) -> PathBuf {
        // Defense-in-depth: scrub granular window metadata before persisting to SQLite/JSON/RAM.
        if !snapshot.window.window_title.is_empty() {
            snapshot.window.window_title =
                shared_types::redact::redact_secrets_and_pii(&snapshot.window.window_title);
        }
        if let Some(url) = snapshot.window.url.as_deref() {
            snapshot.window.url = Some(shared_types::redact::redact_url(url));
        }
        if let Some(label) = snapshot.window.context_label.as_deref() {
            snapshot.window.context_label =
                Some(shared_types::redact::redact_secrets_and_pii(label));
        }
        if let Some(key) = snapshot.window.context_key.as_deref() {
            snapshot.window.context_key = Some(shared_types::redact::redact_secrets_and_pii(key));
        }
        if let Some(focused) = snapshot.window.focused_element_label.as_deref() {
            snapshot.window.focused_element_label =
                Some(shared_types::redact::redact_secrets_and_pii(focused));
        }
        // Persist to SQLite WAL + FTS5 (excluding bulky base64 thumbnail & redacted content)
        // Temporarily detach `screenshot_thumb_base64` instead of cloning the full snapshot.
        let saved_thumb = snapshot.screenshot_thumb_base64.take();
        let frame_bytes = snapshot
            .screenshot_path
            .as_deref()
            .and_then(|p| std::fs::metadata(p).ok().map(|m| m.len()))
            .unwrap_or(0);
        let serialized_json = serde_json::to_string(&snapshot).ok();

        let write_seq = {
            let conn = self.db.lock();
            if let Some(ref json) = serialized_json {
                let pinned_session_id =
                    self.active_session.read().as_ref().map(|s| s.id.clone());
                let ts_ms = snapshot.timestamp.timestamp_millis();
                let id_str = snapshot.id.to_string();
                let img_hash_i64 = snapshot.image_hash.map(|h| h as i64);
                let _ = with_immediate_tx(&conn, |tx| {
                    let mut insert_stmt = tx.prepare_cached(
                        "INSERT OR REPLACE INTO snapshots (
                            id, ts_ms, app_name, bundle_id, window_title, url, context_label, context_key,
                            ax_text, ocr_text, combined_text, image_hash, frame_path, frame_bytes,
                            redacted, redaction_reason, pinned_session_id, payload_json
                        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18)",
                    )?;
                    insert_stmt.execute(params![
                        id_str,
                        ts_ms,
                        snapshot.window.app_name,
                        snapshot.window.bundle_id,
                        snapshot.window.window_title,
                        snapshot.window.url,
                        snapshot.window.context_label,
                        snapshot.window.context_key,
                        snapshot.ax_text,
                        snapshot.ocr_text,
                        snapshot.combined_text,
                        img_hash_i64,
                        snapshot.screenshot_path,
                        frame_bytes as i64,
                        if snapshot.redacted { 1 } else { 0 },
                        snapshot.redaction_reason,
                        pinned_session_id,
                        json,
                    ])?;
                    // PrivacyGuard: NEVER index redacted snapshots in FTS5.
                    if snapshot.redacted {
                        fts_delete_item(tx, "screen", &id_str)?;
                    } else {
                        fts_upsert_item(
                            tx,
                            "screen",
                            &id_str,
                            ts_ms,
                            &snapshot.window.app_name,
                            "",
                            &snapshot.window.window_title,
                            &snapshot.combined_text,
                        )?;
                    }
                    Ok(())
                });
            }
            snapshot.screenshot_thumb_base64 = saved_thumb;
            // Update the hot RAM ring under `self.db.lock()` so concurrent `clear_all_unpinned`
            // and `push_snapshot` calls serialize identically across SQLite, RAM ring, and `latest.json`.
            {
                let mut guard = self.snapshots.write();
                if guard.len() >= self.max_snapshots {
                    guard.pop_front();
                }
                guard.push_back(snapshot);
            }
            serialized_json
                .as_ref()
                .map(|_| self.latest_json_seq.fetch_add(1, Ordering::SeqCst) + 1)
        };

        if let (Some(seq), Some(json)) = (write_seq, serialized_json.as_deref()) {
            // Atomic sibling write for latest.json outside the SQLite lock so external MCP
            // readers stay 100% compatible without blocking DB reads/writes on disk rename I/O,
            // serialized with monotonic sequence checking so older writers cannot clobber newer ones.
            self.write_latest_json_ordered(seq, Some(json));
        }

        self.latest_json_path.clone()
    }

    fn write_latest_json_ordered(&self, seq: u64, json: Option<&str>) {
        let mut last_seq = self.latest_json_lock.lock();
        if seq < *last_seq {
            return;
        }
        *last_seq = seq;

        let Some(json) = json else {
            let _ = std::fs::remove_file(&self.latest_json_path);
            return;
        };

        if !self.dir_ready.load(Ordering::Relaxed) {
            if let Some(parent) = self.latest_json_path.parent() {
                if std::fs::create_dir_all(parent).is_ok() {
                    self.dir_ready.store(true, Ordering::Relaxed);
                }
            }
        }
        let tmp_path = self.latest_json_path.with_file_name(format!(
            ".{}.tmp-{}",
            self.latest_json_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("latest.json"),
            Uuid::new_v4()
        ));
        let write_and_rename = (|| -> std::io::Result<()> {
            use std::io::Write;
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut f = opts.open(&tmp_path)?;
            f.write_all(json.as_bytes())?;
            std::fs::rename(&tmp_path, &self.latest_json_path)?;
            Ok(())
        })();
        if write_and_rename.is_err() {
            let _ = std::fs::remove_file(&tmp_path);
        }
    }

    pub fn latest_snapshot(&self) -> Option<ContextSnapshot> {
        self.snapshots.read().back().cloned()
    }

    pub fn list_snapshots(&self, limit: usize) -> Vec<ContextSnapshot> {
        if limit == 0 {
            return Vec::new();
        }
        let hot_len = self.snapshots.read().len();
        if limit <= hot_len {
            let guard = self.snapshots.read();
            return guard.iter().rev().take(limit).cloned().collect();
        }
        let conn = self.db.lock();
        let mut stmt = match conn.prepare(
            "SELECT payload_json FROM snapshots ORDER BY ts_ms DESC, rowid DESC LIMIT ?1",
        ) {
            Ok(s) => s,
            Err(_) => {
                let guard = self.snapshots.read();
                return guard.iter().rev().take(limit).cloned().collect();
            }
        };
        let rows = stmt
            .query_map(params![limit as i64], |r| r.get::<_, String>(0))
            .ok();
        match rows {
            Some(iter) => iter
                .filter_map(|r| r.ok())
                .filter_map(|j| serde_json::from_str::<ContextSnapshot>(&j).ok())
                .collect(),
            None => Vec::new(),
        }
    }

    pub fn get_snapshot_by_id(&self, id: &str) -> Option<ContextSnapshot> {
        let conn = self.db.lock();
        let json: Option<String> = conn
            .query_row(
                "SELECT payload_json FROM snapshots WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten();
        json.and_then(|j| serde_json::from_str(&j).ok())
    }

    pub fn push_transcript(&self, mut segment: TranscriptSegment) {
        segment.text = shared_types::redact::redact_secrets_and_pii(&segment.text);
        segment.speaker_label = segment
            .speaker_label
            .as_deref()
            .map(shared_types::redact::redact_secrets_and_pii);
        let serialized = serde_json::to_string(&segment).ok();
        let conn = self.db.lock();
        if let Some(json) = serialized {
            let pinned_session_id = self.active_session.read().as_ref().map(|s| s.id.clone());
            let id_str = segment.id.to_string();
            let ts_ms = segment.timestamp.timestamp_millis();
            let speaker_str = serde_json::to_string(&segment.speaker)
                .unwrap_or_else(|_| "\"system\"".to_string());
            let source_str = serde_json::to_string(&segment.source)
                .unwrap_or_else(|_| "\"systemAudio\"".to_string());
            let display_speaker = segment.display_speaker().to_string();
            let _ = with_immediate_tx(&conn, |tx| {
                let mut insert_stmt = tx.prepare_cached(
                    "INSERT OR REPLACE INTO transcripts (
                        id, ts_ms, speaker, source, speaker_id, speaker_label, speaker_color,
                        text, pinned_session_id, payload_json
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                )?;
                insert_stmt.execute(params![
                    id_str,
                    ts_ms,
                    speaker_str,
                    source_str,
                    segment.speaker_id,
                    segment.speaker_label,
                    segment.speaker_color.map(i64::from),
                    segment.text,
                    pinned_session_id,
                    json,
                ])?;
                fts_upsert_item(
                    tx,
                    "transcript",
                    &id_str,
                    ts_ms,
                    "",
                    &display_speaker,
                    "",
                    &segment.text,
                )?;
                Ok(())
            });
        }
        let mut guard = self.transcripts.write();
        if guard.back().map(|s| s.id) == Some(segment.id) {
            return;
        }
        if guard.len() >= self.max_transcripts {
            guard.pop_front();
        }
        guard.push_back(segment);
    }

    pub fn recent_transcripts(&self, limit: usize) -> Vec<TranscriptSegment> {
        if limit == 0 {
            return Vec::new();
        }
        let guard = self.transcripts.read();
        guard.iter().rev().take(limit).cloned().collect()
    }

    pub fn clear_transcripts(&self) {
        let conn = self.db.lock();
        let tx_ok = with_immediate_tx(&conn, |tx| {
            tx.execute(
                "DELETE FROM memory_fts WHERE rowid IN (
                    SELECT m.fts_rowid FROM fts_item_map m
                    JOIN transcripts t ON t.id = m.item_id
                    WHERE m.kind = 'transcript' AND t.pinned_session_id IS NULL
                )",
                [],
            )?;
            tx.execute(
                "DELETE FROM fts_item_map WHERE kind = 'transcript' AND item_id IN (
                    SELECT id FROM transcripts WHERE pinned_session_id IS NULL
                )",
                [],
            )?;
            tx.execute(
                "DELETE FROM transcripts WHERE pinned_session_id IS NULL",
                [],
            )?;
            Ok(())
        })
        .is_ok();
        if !tx_ok {
            return;
        }
        let pinned_ids: std::collections::HashSet<String> = conn
            .prepare("SELECT id FROM transcripts WHERE pinned_session_id IS NOT NULL")
            .ok()
            .and_then(|mut s| {
                s.query_map([], |r| r.get::<_, String>(0))
                    .ok()
                    .map(|it| it.flatten().collect())
            })
            .unwrap_or_default();
        let mut guard = self.transcripts.write();
        if pinned_ids.is_empty() {
            guard.clear();
        } else {
            guard.retain(|seg| pinned_ids.contains(&seg.id.to_string()));
        }
    }

    /// Deletes all unpinned snapshots (and their JPEG keyframes on disk), FTS index entries,
    /// and unpinned transcripts. Pinned recording sessions are preserved.
    pub fn clear_all_unpinned(&self) {
        let mut frames_to_delete: Vec<String> = Vec::new();
        let mut pinned_snap_ids = std::collections::HashSet::<String>::new();
        let mut pinned_tr_ids = std::collections::HashSet::<String>::new();
        let mut newest_pinned_json: Option<String> = None;

        let (tx_ok, clear_seq) = {
            let conn = self.db.lock();
            if let Ok(mut stmt) = conn.prepare(
                "SELECT frame_path FROM snapshots WHERE pinned_session_id IS NULL AND frame_path IS NOT NULL",
            ) {
                if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) {
                    for p in rows.flatten() {
                        frames_to_delete.push(p);
                    }
                }
            }
            let tx_ok = with_immediate_tx(&conn, |tx| {
                tx.execute(
                    "DELETE FROM memory_fts WHERE rowid IN (
                        SELECT m.fts_rowid FROM fts_item_map m
                        JOIN snapshots s ON s.id = m.item_id
                        WHERE m.kind = 'screen' AND s.pinned_session_id IS NULL
                    )",
                    [],
                )?;
                tx.execute(
                    "DELETE FROM fts_item_map WHERE kind = 'screen' AND item_id IN (
                        SELECT id FROM snapshots WHERE pinned_session_id IS NULL
                    )",
                    [],
                )?;
                tx.execute(
                    "DELETE FROM snapshots WHERE pinned_session_id IS NULL",
                    [],
                )?;
                tx.execute(
                    "DELETE FROM memory_fts WHERE rowid IN (
                        SELECT m.fts_rowid FROM fts_item_map m
                        JOIN transcripts t ON t.id = m.item_id
                        WHERE m.kind = 'transcript' AND t.pinned_session_id IS NULL
                    )",
                    [],
                )?;
                tx.execute(
                    "DELETE FROM fts_item_map WHERE kind = 'transcript' AND item_id IN (
                        SELECT id FROM transcripts WHERE pinned_session_id IS NULL
                    )",
                    [],
                )?;
                tx.execute(
                    "DELETE FROM transcripts WHERE pinned_session_id IS NULL",
                    [],
                )?;
                Ok(())
            })
            .is_ok();

            if tx_ok {
                if let Ok(mut stmt) =
                    conn.prepare("SELECT id FROM snapshots WHERE pinned_session_id IS NOT NULL")
                {
                    if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) {
                        pinned_snap_ids.extend(rows.flatten());
                    }
                }
                if let Ok(mut stmt) =
                    conn.prepare("SELECT id FROM transcripts WHERE pinned_session_id IS NOT NULL")
                {
                    if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) {
                        pinned_tr_ids.extend(rows.flatten());
                    }
                }
                newest_pinned_json = conn
                    .query_row(
                        "SELECT payload_json FROM snapshots WHERE pinned_session_id IS NOT NULL ORDER BY ts_ms DESC, rowid DESC LIMIT 1",
                        [],
                        |r| r.get::<_, String>(0),
                    )
                    .optional()
                    .ok()
                    .flatten();

                // Update RAM rings while holding `self.db.lock()` so concurrent `push_snapshot` /
                // `push_transcript` cannot interleave between DB clear and ring clear.
                {
                    let mut snaps = self.snapshots.write();
                    if pinned_snap_ids.is_empty() {
                        snaps.clear();
                    } else {
                        snaps.retain(|s| pinned_snap_ids.contains(&s.id.to_string()));
                    }
                }
                {
                    let mut trs = self.transcripts.write();
                    if pinned_tr_ids.is_empty() {
                        trs.clear();
                    } else {
                        trs.retain(|t| pinned_tr_ids.contains(&t.id.to_string()));
                    }
                }
                self.hot_moments.write().clear();
            }
            let seq = self.latest_json_seq.fetch_add(1, Ordering::SeqCst) + 1;
            (tx_ok, seq)
        };

        if !tx_ok {
            return;
        }

        for frame_path in frames_to_delete {
            let _ = self.delete_if_inside_frames_dir(&frame_path);
        }
        // Remove the hard-linked `frames/latest.jpg` pointer so cleared unpinned frame bytes
        // are not left behind on disk.
        let _ = std::fs::remove_file(self.frames_dir.join("latest.jpg"));
        // Also remove transient snapshots (`snap-*.jpg`, `latest.jpg`, `latest.png`) stored
        // alongside `latest.json` (e.g. from routed agent briefs or clipboard screenshots).
        if let Some(snap_dir) = self.latest_json_path.parent() {
            let _ = std::fs::remove_file(snap_dir.join("latest.jpg"));
            let _ = std::fs::remove_file(snap_dir.join("latest.png"));
            if let Ok(entries) = std::fs::read_dir(snap_dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                        if name.starts_with("snap-") && name.ends_with(".jpg") {
                            let _ = std::fs::remove_file(&path);
                        }
                    }
                }
            }
        }
        // Remove or refresh `latest.json` so cleared unpinned context cannot linger for MCP readers.
        self.write_latest_json_ordered(clear_seq, newest_pinned_json.as_deref());
    }

    /// Retroactively updates `speaker_label` on all stored transcripts belonging to `speaker_id`.
    /// Returns the number of segments updated.
    pub fn rename_transcript_speaker(&self, speaker_id: &str, new_label: &str) -> usize {
        let clean_label = shared_types::redact::redact_secrets_and_pii(new_label);
        let mut hot_count = 0usize;
        {
            let mut guard = self.transcripts.write();
            for seg in guard.iter_mut() {
                if seg.speaker_id.as_deref() == Some(speaker_id) {
                    seg.speaker_label = Some(clean_label.clone());
                    hot_count += 1;
                }
            }
        }

        let conn = self.db.lock();
        let rows: Vec<(String, String)> = conn
            .prepare("SELECT id, payload_json FROM transcripts WHERE speaker_id = ?1")
            .ok()
            .and_then(|mut s| {
                s.query_map(params![speaker_id], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })
                .ok()
                .map(|it| it.filter_map(|x| x.ok()).collect())
            })
            .unwrap_or_default();

        let mut db_count = 0usize;
        if !rows.is_empty() {
            let _ = with_immediate_tx(&conn, |tx| {
                for (id_str, payload) in rows {
                    if let Ok(mut seg) = serde_json::from_str::<TranscriptSegment>(&payload) {
                        seg.speaker_label = Some(clean_label.clone());
                        if let Ok(updated_json) = serde_json::to_string(&seg) {
                            tx.execute(
                                "UPDATE transcripts SET speaker_label = ?1, payload_json = ?2 WHERE id = ?3",
                                params![clean_label, updated_json, id_str],
                            )?;
                            fts_update_speaker_label(tx, &id_str, &clean_label)?;
                            db_count += 1;
                        }
                    }
                }
                Ok(())
            });
        }

        super::transcript_sessions::rename_speaker_in_active_session(
            &conn,
            speaker_id,
            &clean_label,
        );

        db_count.max(hot_count)
    }

    /// Retroactively reassigns all stored transcripts from `source_id` to `target_id` with its
    /// display label and color palette index. Returns the number of segments updated.
    pub fn merge_transcript_speakers(
        &self,
        source_id: &str,
        target_id: &str,
        target_label: &str,
        target_color: Option<u8>,
    ) -> usize {
        let clean_label = shared_types::redact::redact_secrets_and_pii(target_label);
        let mut hot_count = 0usize;
        {
            let mut guard = self.transcripts.write();
            for seg in guard.iter_mut() {
                if seg.speaker_id.as_deref() == Some(source_id) {
                    seg.speaker_id = Some(target_id.to_string());
                    seg.speaker_label = Some(clean_label.clone());
                    seg.speaker_color = target_color;
                    hot_count += 1;
                }
            }
        }

        let conn = self.db.lock();
        let rows: Vec<(String, String)> = conn
            .prepare("SELECT id, payload_json FROM transcripts WHERE speaker_id = ?1")
            .ok()
            .and_then(|mut s| {
                s.query_map(params![source_id], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })
                .ok()
                .map(|it| it.filter_map(|x| x.ok()).collect())
            })
            .unwrap_or_default();

        let mut db_count = 0usize;
        if !rows.is_empty() {
            let _ = with_immediate_tx(&conn, |tx| {
                for (id_str, payload) in rows {
                    if let Ok(mut seg) = serde_json::from_str::<TranscriptSegment>(&payload) {
                        seg.speaker_id = Some(target_id.to_string());
                        seg.speaker_label = Some(clean_label.clone());
                        seg.speaker_color = target_color;
                        if let Ok(updated_json) = serde_json::to_string(&seg) {
                            tx.execute(
                                "UPDATE transcripts SET speaker_id = ?1, speaker_label = ?2, speaker_color = ?3, payload_json = ?4 WHERE id = ?5",
                                params![
                                    target_id,
                                    clean_label,
                                    target_color.map(i64::from),
                                    updated_json,
                                    id_str
                                ],
                            )?;
                            fts_update_speaker_label(tx, &id_str, &clean_label)?;
                            db_count += 1;
                        }
                    }
                }
                Ok(())
            });
        }

        super::transcript_sessions::merge_speakers_in_active_session(
            &conn,
            source_id,
            target_id,
            &clean_label,
            target_color,
        );

        db_count.max(hot_count)
    }

    pub fn latest_json_path(&self) -> &PathBuf {
        &self.latest_json_path
    }

    /// Full-text search across screen snapshots and spoken transcripts using SQLite FTS5 BM25.
    /// Redacted snapshots are never indexed or returned.
    pub fn search_memory(
        &self,
        query: &str,
        kind: Option<&str>,
        since_minutes: Option<u64>,
        app_name: Option<&str>,
        limit: usize,
    ) -> Vec<MemorySearchHit> {
        self.search_memory_filtered(query, kind, since_minutes, None, None, app_name, None, limit)
    }

    /// Full-text search with optional absolute time window (`start_ms` / `end_ms`) and URL `domain` filter.
    #[allow(clippy::too_many_arguments)]
    pub fn search_memory_filtered(
        &self,
        query: &str,
        kind: Option<&str>,
        since_minutes: Option<u64>,
        start_ms: Option<i64>,
        end_ms: Option<i64>,
        app_name: Option<&str>,
        domain: Option<&str>,
        limit: usize,
    ) -> Vec<MemorySearchHit> {
        let limit = limit.clamp(1, 50);
        let Some(fts_query) = sanitize_fts_query(query) else {
            return Vec::new();
        };
        let now_ms = Utc::now().timestamp_millis();
        let min_ts_ms = start_ms.unwrap_or_else(|| {
            since_minutes
                .map(|m| {
                    let delta_ms = i64::try_from(m)
                        .unwrap_or(i64::MAX)
                        .saturating_mul(60_000);
                    now_ms.saturating_sub(delta_ms)
                })
                .unwrap_or(0)
        });
        let max_ts_ms = end_ms.unwrap_or_else(|| now_ms.saturating_add(60_000));
        let kind_filter = kind
            .map(str::trim)
            .filter(|k| matches!(*k, "screen" | "transcript"));
        let app_filter = app_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());
        let domain_filter = domain
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());

        let conn = self.db.lock();
        let Ok(mut stmt) = conn.prepare_cached(SEARCH_MEMORY_FTS_SQL) else {
            return Vec::new();
        };
        let Ok(rows) = stmt.query_map(
            params![
                fts_query,
                min_ts_ms,
                max_ts_ms,
                kind_filter,
                app_filter,
                domain_filter,
                limit as i64
            ],
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, String>(6)?,
                    r.get::<_, f64>(7)?,
                    r.get::<_, Option<String>>(8)?,
                    r.get::<_, Option<String>>(9)?,
                ))
            },
        ) else {
            return Vec::new();
        };

        let mut hits = Vec::new();
        for row in rows.flatten() {
            let (hit_kind, id, ts_ms, app, speaker, title, snippet, rank, url, frame_path) = row;
            let timestamp = millis_to_utc(ts_ms);
            hits.push(MemorySearchHit {
                kind: hit_kind,
                id,
                timestamp,
                app_name: if app.is_empty() { None } else { Some(app) },
                window_title: if title.is_empty() { None } else { Some(title) },
                url,
                speaker_label: if speaker.is_empty() {
                    None
                } else {
                    Some(speaker)
                },
                snippet,
                // Convert SQLite's lower-is-better negative BM25 into a positive higher-is-better score
                score: (-rank).max(0.0),
                screenshot_path: frame_path,
            });
            if hits.len() >= limit {
                break;
            }
        }
        // Preserve deterministic newest-first tie-breaking when two rows share the same BM25 score.
        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.timestamp.cmp(&a.timestamp))
        });
        hits
    }

    /// Returns a chronological interleaved stream of screen transitions and diarized transcript turns.
    pub fn get_timeline(
        &self,
        since_minutes: Option<u64>,
        start_ms: Option<i64>,
        end_ms: Option<i64>,
        limit: usize,
    ) -> Vec<TimelineItem> {
        self.get_timeline_filtered(since_minutes, start_ms, end_ms, None, None, limit)
    }

    /// Chronological interleaved timeline with optional `app_name` and URL `domain` filtering.
    pub fn get_timeline_filtered(
        &self,
        since_minutes: Option<u64>,
        start_ms: Option<i64>,
        end_ms: Option<i64>,
        app_name: Option<&str>,
        domain: Option<&str>,
        limit: usize,
    ) -> Vec<TimelineItem> {
        let limit = limit.clamp(1, 500);
        let now_ms = Utc::now().timestamp_millis();
        let lo = start_ms.unwrap_or_else(|| {
            since_minutes
                .map(|m| {
                    let delta_ms = i64::try_from(m)
                        .unwrap_or(i64::MAX)
                        .saturating_mul(60_000);
                    now_ms.saturating_sub(delta_ms)
                })
                .unwrap_or(0)
        });
        let hi = end_ms.unwrap_or_else(|| now_ms.saturating_add(60_000));
        let app_like = app_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| format!("%{}%", escape_sql_like(s)));
        let domain_like = domain
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| format!("%{}%", escape_sql_like(s)));

        let mut items: Vec<(i64, TimelineItem)> = Vec::with_capacity(limit.saturating_mul(2));
        {
            let conn = self.db.lock();
            if let Ok(mut stmt) = conn.prepare_cached(
                "SELECT id, ts_ms, app_name, window_title, url, context_label, combined_text, frame_path, redacted
                 FROM snapshots
                 WHERE ts_ms >= ?1 AND ts_ms <= ?2
                   AND (?3 IS NULL
                        OR LOWER(app_name) LIKE LOWER(?3) ESCAPE '\\'
                        OR LOWER(window_title) LIKE LOWER(?3) ESCAPE '\\')
                   AND (?4 IS NULL
                        OR LOWER(COALESCE(url, '')) LIKE LOWER(?4) ESCAPE '\\')
                 ORDER BY ts_ms DESC, rowid DESC
                 LIMIT ?5",
            ) {
                if let Ok(rows) = stmt.query_map(
                    params![lo, hi, app_like.as_deref(), domain_like.as_deref(), limit as i64],
                    |r| {
                        let id: String = r.get(0)?;
                        let ts_ms: i64 = r.get(1)?;
                        let app_name: String = r.get(2)?;
                        let window_title: String = r.get(3)?;
                        let url: Option<String> = r.get(4)?;
                        let context_label: Option<String> = r.get(5)?;
                        let combined_text: String = r.get(6)?;
                        let frame_path: Option<String> = r.get(7)?;
                        let redacted_int: i64 = r.get(8)?;
                        Ok((
                            id,
                            ts_ms,
                            app_name,
                            window_title,
                            url,
                            context_label,
                            combined_text,
                            frame_path,
                            redacted_int != 0,
                        ))
                    },
                ) {
                    let mut snap_items: Vec<(i64, TimelineItem)> = Vec::new();
                    for row in rows.flatten() {
                        let (
                            id,
                            ts_ms,
                            app_name,
                            window_title,
                            url,
                            context_label,
                            combined_text,
                            frame_path,
                            redacted,
                        ) = row;
                        let excerpt = if redacted {
                            "[Redacted by PrivacyGuard]".to_string()
                        } else {
                            clean_screen_excerpt(&combined_text, 220)
                        };
                        snap_items.push((
                            ts_ms,
                            TimelineItem::Screen {
                                id,
                                timestamp: millis_to_utc(ts_ms),
                                app_name,
                                window_title,
                                url,
                                context_label,
                                excerpt,
                                screenshot_path: if redacted { None } else { frame_path },
                                redacted,
                            },
                        ));
                    }
                    snap_items.reverse();
                    items.extend(snap_items);
                }
            }

            if let Ok(mut stmt) = conn.prepare_cached(
                "SELECT id, ts_ms, speaker, speaker_label, text
                 FROM transcripts
                 WHERE ts_ms >= ?1 AND ts_ms <= ?2
                 ORDER BY ts_ms DESC, rowid DESC
                 LIMIT ?3",
            ) {
                if let Ok(rows) = stmt.query_map(params![lo, hi, limit as i64], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, i64>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, Option<String>>(3)?,
                        r.get::<_, String>(4)?,
                    ))
                }) {
                    let mut tr_items: Vec<(i64, TimelineItem)> = Vec::new();
                    for row in rows.flatten() {
                        let (id, ts_ms, speaker_raw, speaker_label_opt, text) = row;
                        let speaker = match speaker_raw.as_str() {
                            "\"user\"" => TranscriptSpeaker::User,
                            "\"system\"" => TranscriptSpeaker::System,
                            other => serde_json::from_str::<TranscriptSpeaker>(other)
                                .unwrap_or(TranscriptSpeaker::System),
                        };
                        let speaker_label = speaker_label_opt
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                            .unwrap_or_else(|| match speaker {
                                TranscriptSpeaker::User => "You".to_string(),
                                TranscriptSpeaker::System => "Them".to_string(),
                            });
                        tr_items.push((
                            ts_ms,
                            TimelineItem::Transcript {
                                id,
                                timestamp: millis_to_utc(ts_ms),
                                speaker,
                                speaker_label,
                                text,
                            },
                        ));
                    }
                    tr_items.reverse();
                    items.extend(tr_items);
                }
            };
        }

        items.sort_by_key(|(ts, _)| *ts);
        if items.len() > limit {
            items = items.split_off(items.len() - limit);
        }
        items.into_iter().map(|(_, item)| item).collect()
    }

    /// Returns the most recent `limit` snapshots within `[start_ms, end_ms]` in chronological order.
    pub fn get_snapshots_in_range(
        &self,
        start_ms: i64,
        end_ms: i64,
        limit: usize,
    ) -> Vec<ContextSnapshot> {
        self.get_snapshots_in_range_filtered(start_ms, end_ms, None, None, limit)
    }

    pub(crate) fn get_snapshots_in_range_filtered(
        &self,
        start_ms: i64,
        end_ms: i64,
        app_like: Option<&str>,
        domain_like: Option<&str>,
        limit: usize,
    ) -> Vec<ContextSnapshot> {
        if limit == 0 {
            return Vec::new();
        }
        let conn = self.db.lock();
        let Ok(mut stmt) = conn.prepare_cached(
            "SELECT payload_json FROM snapshots
             WHERE ts_ms >= ?1 AND ts_ms <= ?2
               AND (?3 IS NULL
                    OR LOWER(app_name) LIKE LOWER(?3) ESCAPE '\\'
                    OR LOWER(window_title) LIKE LOWER(?3) ESCAPE '\\')
               AND (?4 IS NULL
                    OR LOWER(COALESCE(url, '')) LIKE LOWER(?4) ESCAPE '\\')
             ORDER BY ts_ms DESC, rowid DESC
             LIMIT ?5",
        ) else {
            return Vec::new();
        };
        let Ok(rows) = stmt.query_map(
            params![start_ms, end_ms, app_like, domain_like, limit as i64],
            |r| r.get::<_, String>(0),
        ) else {
            return Vec::new();
        };
        let mut out: Vec<ContextSnapshot> = rows
            .flatten()
            .filter_map(|j| serde_json::from_str::<ContextSnapshot>(&j).ok())
            .collect();
        out.reverse();
        out
    }

    pub fn get_transcript_window(
        &self,
        since_minutes: Option<u64>,
        start_ms: Option<i64>,
        end_ms: Option<i64>,
        speaker: Option<&str>,
        limit: usize,
    ) -> Vec<TranscriptSegment> {
        let limit = limit.clamp(1, 1000);
        let now_ms = Utc::now().timestamp_millis();
        let lo = start_ms.unwrap_or_else(|| {
            since_minutes
                .map(|m| {
                    let delta_ms = i64::try_from(m)
                        .unwrap_or(i64::MAX)
                        .saturating_mul(60_000);
                    now_ms.saturating_sub(delta_ms)
                })
                .unwrap_or(0)
        });
        let hi = end_ms.unwrap_or_else(|| now_ms.saturating_add(60_000));
        let speaker_filter = speaker
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());

        let conn = self.db.lock();
        let mut out: Vec<TranscriptSegment> = if speaker_filter.is_none() {
            let Ok(mut stmt) = conn.prepare(
                "SELECT payload_json FROM transcripts
                 WHERE ts_ms >= ?1 AND ts_ms <= ?2
                 ORDER BY ts_ms DESC, rowid DESC
                 LIMIT ?3",
            ) else {
                return Vec::new();
            };
            let Ok(rows) = stmt.query_map(params![lo, hi, limit as i64], |r| r.get::<_, String>(0))
            else {
                return Vec::new();
            };
            rows.flatten()
                .filter_map(|j| serde_json::from_str::<TranscriptSegment>(&j).ok())
                .collect()
        } else {
            let wanted = speaker_filter.as_deref().unwrap_or("");
            let Ok(mut stmt) = conn.prepare(
                "SELECT payload_json FROM transcripts
                 WHERE ts_ms >= ?1 AND ts_ms <= ?2
                   AND INSTR(LOWER(CASE
                     WHEN speaker_label IS NOT NULL AND TRIM(speaker_label) != '' THEN TRIM(speaker_label)
                     WHEN speaker = '\"user\"' THEN 'You'
                     ELSE 'Them'
                   END), ?3) > 0
                 ORDER BY ts_ms DESC, rowid DESC
                 LIMIT ?4",
            ) else {
                return Vec::new();
            };
            let Ok(rows) =
                stmt.query_map(params![lo, hi, wanted, limit as i64], |r| r.get::<_, String>(0))
            else {
                return Vec::new();
            };
            rows.flatten()
                .filter_map(|j| serde_json::from_str::<TranscriptSegment>(&j).ok())
                .collect()
        };
        out.reverse();
        out
    }

    pub fn get_session_items(
        &self,
        session_id: &str,
    ) -> (Vec<ContextSnapshot>, Vec<TranscriptSegment>) {
        let conn = self.db.lock();
        let snaps = conn
            .prepare(
                "SELECT payload_json FROM snapshots WHERE pinned_session_id = ?1 ORDER BY ts_ms ASC, rowid ASC",
            )
            .ok()
            .and_then(|mut s| {
                s.query_map(params![session_id], |r| r.get::<_, String>(0))
                    .ok()
                    .map(|it| {
                        it.flatten()
                            .filter_map(|j| serde_json::from_str::<ContextSnapshot>(&j).ok())
                            .collect()
                    })
            })
            .unwrap_or_default();

        let transcripts = conn
            .prepare(
                "SELECT payload_json FROM transcripts WHERE pinned_session_id = ?1 ORDER BY ts_ms ASC, rowid ASC",
            )
            .ok()
            .and_then(|mut s| {
                s.query_map(params![session_id], |r| r.get::<_, String>(0))
                    .ok()
                    .map(|it| {
                        it.flatten()
                            .filter_map(|j| serde_json::from_str::<TranscriptSegment>(&j).ok())
                            .collect()
                    })
            })
            .unwrap_or_default();

        (snaps, transcripts)
    }

    pub fn start_pinned_session(&self, title: Option<String>) -> (String, String, DateTime<Utc>) {
        let started_at = Utc::now();
        let id = format!("sess-{}", Uuid::new_v4());
        let clean_title = title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("Session {}", started_at.format("%Y-%m-%d %H:%M")));
        let prev_session_id = {
            let mut guard = self.active_session.write();
            let prev = guard.as_ref().map(|s| s.id.clone());
            *guard = Some(ActivePinnedSession {
                id: id.clone(),
                title: clean_title.clone(),
                started_at,
            });
            prev
        };
        if let Some(prev_id) = prev_session_id {
            self.unpin_session(&prev_id);
        }
        (id, clean_title, started_at)
    }

    pub fn stop_pinned_session(&self) -> Option<(String, String, DateTime<Utc>)> {
        self.active_session
            .write()
            .take()
            .map(|s| (s.id, s.title, s.started_at))
    }

    pub fn active_pinned_session(&self) -> Option<(String, String, DateTime<Utc>)> {
        self.active_session
            .read()
            .as_ref()
            .map(|s| (s.id.clone(), s.title.clone(), s.started_at))
    }

    /// Evicts unpinned rows older than `retention_hours` and oldest unpinned frame files
    /// exceeding `max_disk_mb`. Pinned sessions are never evicted.
    pub fn prune(&self, retention_hours: u32, max_disk_mb: u32) -> PruneReport {
        let cutoff_ms = Utc::now()
            .timestamp_millis()
            .saturating_sub((retention_hours.max(1) as i64).saturating_mul(3_600_000));
        self.prune_with_cutoffs(cutoff_ms, cutoff_ms, max_disk_mb)
    }

    /// Tiered retention pruner:
    /// - Tier 2 (bulky JPEG keyframes on disk): expires unpinned frames older than `frame_retention_hours`
    ///   (and enforces `max_disk_mb`), keeping lightweight SQLite text/OCR metadata intact.
    /// - Tier 3 (text, OCR, transcripts, FTS5 index): expires unpinned rows older than `text_retention_days`.
    ///
    /// Pinned sessions are never evicted.
    pub fn prune_tiered(
        &self,
        frame_retention_hours: u32,
        text_retention_days: u32,
        max_disk_mb: u32,
    ) -> PruneReport {
        let now_ms = Utc::now().timestamp_millis();
        let frame_cutoff_ms =
            now_ms.saturating_sub((frame_retention_hours.max(1) as i64).saturating_mul(3_600_000));
        let text_days = i64::from(text_retention_days.clamp(1, 365));
        let text_cutoff_ms = now_ms
            .saturating_sub(text_days.saturating_mul(86_400_000))
            .min(frame_cutoff_ms);
        self.hot_moments.write().evict_expired(Utc::now());
        self.prune_with_cutoffs(frame_cutoff_ms, text_cutoff_ms, max_disk_mb)
    }

    fn prune_with_cutoffs(
        &self,
        frame_cutoff_ms: i64,
        text_cutoff_ms: i64,
        max_disk_mb: u32,
    ) -> PruneReport {
        let cutoff_ms = text_cutoff_ms;
        let max_bytes = (max_disk_mb.max(10) as u64).saturating_mul(1024 * 1024);
        let mut report = PruneReport::default();

        let mut expired_snap_ids = std::collections::HashSet::<String>::new();
        let mut expired_transcript_ids = std::collections::HashSet::<String>::new();
        let mut frame_cleared_snap_ids = std::collections::HashSet::<String>::new();
        let mut frames_to_delete: Vec<(String, u64)> = Vec::new();
        let mut referenced_frame_names = std::collections::HashSet::<String>::new();
        let mut latest_refresh: Option<(u64, bool, Option<String>)> = None;

        {
            let conn = self.db.lock();

            let prev_latest_id: Option<String> = conn
                .query_row(
                    "SELECT id FROM snapshots ORDER BY ts_ms DESC, rowid DESC LIMIT 1",
                    [],
                    |r| r.get::<_, String>(0),
                )
                .optional()
                .ok()
                .flatten();
            let prev_latest_frame_id: Option<String> = conn
                .query_row(
                    "SELECT id FROM snapshots WHERE frame_path IS NOT NULL ORDER BY ts_ms DESC, rowid DESC LIMIT 1",
                    [],
                    |r| r.get::<_, String>(0),
                )
                .optional()
                .ok()
                .flatten();

            // 1. Collect expired unpinned snapshots & transcripts before mutating in one transaction.
            let expired_snaps: Vec<(String, Option<String>, i64)> = conn
                .prepare(
                    "SELECT id, frame_path, frame_bytes FROM snapshots
                     WHERE pinned_session_id IS NULL AND ts_ms < ?1",
                )
                .ok()
                .and_then(|mut s| {
                    s.query_map(params![cutoff_ms], |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, Option<String>>(1)?,
                            r.get::<_, i64>(2)?,
                        ))
                    })
                    .ok()
                    .map(|it| it.flatten().collect())
                })
                .unwrap_or_default();

            for (id, frame_path, bytes) in expired_snaps {
                expired_snap_ids.insert(id);
                if let Some(p) = frame_path {
                    frames_to_delete.push((p, bytes.max(0) as u64));
                }
            }

            let expired_trs: Vec<String> = conn
                .prepare(
                    "SELECT id FROM transcripts
                     WHERE pinned_session_id IS NULL AND ts_ms < ?1",
                )
                .ok()
                .and_then(|mut s| {
                    s.query_map(params![cutoff_ms], |r| r.get::<_, String>(0))
                        .ok()
                        .map(|it| it.flatten().collect())
                })
                .unwrap_or_default();
            for id in expired_trs {
                expired_transcript_ids.insert(id);
            }

            // Batch time-based SQL + FTS deletes inside a single RAII transaction.
            let tx_ok = with_immediate_tx(&conn, |tx| {
                if !expired_snap_ids.is_empty() {
                    tx.execute(
                        "DELETE FROM memory_fts WHERE rowid IN (
                            SELECT m.fts_rowid FROM fts_item_map m
                            JOIN snapshots s ON s.id = m.item_id
                            WHERE m.kind = 'screen' AND s.pinned_session_id IS NULL AND s.ts_ms < ?1
                        )",
                        params![cutoff_ms],
                    )?;
                    tx.execute(
                        "DELETE FROM fts_item_map WHERE kind = 'screen' AND item_id IN (
                            SELECT id FROM snapshots WHERE pinned_session_id IS NULL AND ts_ms < ?1
                        )",
                        params![cutoff_ms],
                    )?;
                    report.deleted_snapshots += tx.execute(
                        "DELETE FROM snapshots WHERE pinned_session_id IS NULL AND ts_ms < ?1",
                        params![cutoff_ms],
                    )?;
                }

                if !expired_transcript_ids.is_empty() {
                    tx.execute(
                        "DELETE FROM memory_fts WHERE rowid IN (
                            SELECT m.fts_rowid FROM fts_item_map m
                            JOIN transcripts t ON t.id = m.item_id
                            WHERE m.kind = 'transcript' AND t.pinned_session_id IS NULL AND t.ts_ms < ?1
                        )",
                        params![cutoff_ms],
                    )?;
                    tx.execute(
                        "DELETE FROM fts_item_map WHERE kind = 'transcript' AND item_id IN (
                            SELECT id FROM transcripts WHERE pinned_session_id IS NULL AND ts_ms < ?1
                        )",
                        params![cutoff_ms],
                    )?;
                    report.deleted_transcripts += tx.execute(
                        "DELETE FROM transcripts WHERE pinned_session_id IS NULL AND ts_ms < ?1",
                        params![cutoff_ms],
                    )?;
                }

                // 2b. Tiered frame-only expiration: drop bulky JPEG files older than `frame_cutoff_ms`
                // while keeping lightweight text/OCR/FTS rows searchable until `text_cutoff_ms`.
                if frame_cutoff_ms > cutoff_ms {
                    let mut aged_frames: Vec<(String, String, u64)> = Vec::new();
                    if let Ok(mut stmt) = tx.prepare(
                        "SELECT id, frame_path, frame_bytes FROM snapshots
                         WHERE pinned_session_id IS NULL
                           AND frame_path IS NOT NULL
                           AND ts_ms >= ?1
                           AND ts_ms < ?2",
                    ) {
                        if let Ok(rows) = stmt.query_map(params![cutoff_ms, frame_cutoff_ms], |r| {
                            Ok((
                                r.get::<_, String>(0)?,
                                r.get::<_, String>(1)?,
                                r.get::<_, i64>(2)?.max(0) as u64,
                            ))
                        }) {
                            aged_frames.extend(rows.flatten());
                        }
                    }
                    if !aged_frames.is_empty() {
                        let mut update_stmt = tx.prepare(
                            "UPDATE snapshots
                             SET frame_path = NULL,
                                 frame_bytes = 0,
                                 payload_json = json_set(payload_json, '$.screenshotPath', NULL)
                             WHERE id = ?1",
                        )?;
                        for (id, frame_path, b) in aged_frames {
                            frames_to_delete.push((frame_path, b));
                            frame_cleared_snap_ids.insert(id.clone());
                            update_stmt.execute(params![id])?;
                        }
                    }
                }

                // 3. Disk-budget eviction of oldest unpinned frame files (keeps text metadata, drops bulky images)
                // Scope the rolling disk budget to unpinned frames so active pinned sessions cannot
                // starve rolling capture into deleting 100% of newly captured unpinned keyframes.
                let mut total_bytes: u64 = tx
                    .query_row(
                        "SELECT COALESCE(SUM(frame_bytes), 0) FROM snapshots WHERE pinned_session_id IS NULL AND frame_path IS NOT NULL AND frame_bytes > 0",
                        [],
                        |r| r.get::<_, i64>(0),
                    )
                    .unwrap_or(0)
                    .max(0) as u64;

                if total_bytes > max_bytes {
                    let mut to_evict: Vec<(String, String, u64)> = Vec::new();
                    if let Ok(mut stmt) = tx.prepare(
                        "SELECT id, frame_path, frame_bytes FROM snapshots
                         WHERE pinned_session_id IS NULL AND frame_path IS NOT NULL AND frame_bytes > 0
                         ORDER BY ts_ms ASC, rowid ASC",
                    ) {
                        if let Ok(mut rows) = stmt.query([]) {
                            while total_bytes > max_bytes {
                                match rows.next() {
                                    Ok(Some(row)) => {
                                        let id: String = match row.get(0) {
                                            Ok(v) => v,
                                            Err(_) => continue,
                                        };
                                        let frame_path: String = match row.get(1) {
                                            Ok(v) => v,
                                            Err(_) => continue,
                                        };
                                        let bytes: i64 = row.get(2).unwrap_or(0);
                                        let b = bytes.max(0) as u64;
                                        total_bytes = total_bytes.saturating_sub(b);
                                        to_evict.push((id, frame_path, b));
                                    }
                                    _ => break,
                                }
                            }
                        }
                    }

                    if !to_evict.is_empty() {
                        let mut update_stmt = tx.prepare(
                            "UPDATE snapshots
                             SET frame_path = NULL,
                                 frame_bytes = 0,
                                 payload_json = json_set(payload_json, '$.screenshotPath', NULL)
                             WHERE id = ?1",
                        )?;
                        for (id, frame_path, b) in to_evict {
                            frames_to_delete.push((frame_path, b));
                            frame_cleared_snap_ids.insert(id.clone());
                            update_stmt.execute(params![id])?;
                        }
                    }
                }
                Ok(())
            })
            .is_ok();

            if !tx_ok {
                return PruneReport::default();
            }

            let latest_affected = prev_latest_id.as_deref().is_some_and(|id| {
                expired_snap_ids.contains(id) || frame_cleared_snap_ids.contains(id)
            });
            let latest_frame_affected = prev_latest_frame_id.as_deref().is_some_and(|id| {
                expired_snap_ids.contains(id) || frame_cleared_snap_ids.contains(id)
            });
            if latest_affected {
                let prune_seq = self.latest_json_seq.fetch_add(1, Ordering::SeqCst) + 1;
                let newest_remaining: Option<String> = conn
                    .query_row(
                        "SELECT payload_json FROM snapshots ORDER BY ts_ms DESC, rowid DESC LIMIT 1",
                        [],
                        |r| r.get::<_, String>(0),
                    )
                    .optional()
                    .ok()
                    .flatten();
                latest_refresh = Some((prune_seq, true, newest_remaining));
            } else if latest_frame_affected {
                // Even if a newer frame-less (e.g. redacted) snapshot sits ahead of the evicted
                // frame-bearing row, unlink `frames/latest.jpg` so the hard-linked image dies.
                latest_refresh = Some((0, true, None));
            }

            // Collect currently referenced frame filenames so we can sweep any orphaned
            // JPEGs left behind in `frames_dir` by prior crashes/restarts outside the DB lock.
            if let Ok(mut stmt) =
                conn.prepare("SELECT frame_path FROM snapshots WHERE frame_path IS NOT NULL")
            {
                if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) {
                    for path in rows.flatten() {
                        if let Some(name) = Path::new(&path).file_name().and_then(|n| n.to_str()) {
                            referenced_frame_names.insert(name.to_string());
                        }
                    }
                }
            }
            drop(conn);
        }

        // Delete evicted frame files outside the SQLite lock.
        for (path, bytes) in frames_to_delete {
            if self.delete_if_inside_frames_dir(&path) {
                report.deleted_frame_files += 1;
                report.freed_bytes += bytes;
            }
        }

        // Sweep unreferenced orphaned frame files older than 60s (leaving a grace window for
        // any in-flight capture that wrote its JPEG just before inserting its SQLite row).
        let (orphan_files, orphan_bytes) = self.sweep_orphaned_frame_files_with_grace(
            &referenced_frame_names,
            std::time::Duration::from_secs(60),
        );
        report.deleted_frame_files += orphan_files;
        report.freed_bytes += orphan_bytes;

        if let Some((prune_seq, unlink_latest_jpg, newest_remaining_json)) = latest_refresh {
            if unlink_latest_jpg {
                let _ = std::fs::remove_file(self.frames_dir.join("latest.jpg"));
            }
            if prune_seq > 0 {
                self.write_latest_json_ordered(prune_seq, newest_remaining_json.as_deref());
            }
        }

        // Synchronize in-memory hot ring buffers so expired snapshots/transcripts and
        // evicted screenshot_path references never linger in RAM after pruning.
        if !expired_snap_ids.is_empty() || !frame_cleared_snap_ids.is_empty() {
            let mut snaps = self.snapshots.write();
            if !expired_snap_ids.is_empty() {
                snaps.retain(|s| !expired_snap_ids.contains(&s.id.to_string()));
            }
            if !frame_cleared_snap_ids.is_empty() {
                for s in snaps.iter_mut() {
                    if frame_cleared_snap_ids.contains(&s.id.to_string()) {
                        s.screenshot_path = None;
                    }
                }
            }
        }
        if !expired_transcript_ids.is_empty() {
            let mut trs = self.transcripts.write();
            trs.retain(|t| !expired_transcript_ids.contains(&t.id.to_string()));
        }

        report
    }

    /// Unpins all snapshots and transcripts belonging to `session_id` (typically right after
    /// exporting the session clip to disk) so they return to normal rolling retention and can
    /// be cleared by "Clear Dashcam" / `prune`.
    pub fn unpin_session(&self, session_id: &str) {
        let conn = self.db.lock();
        let _ = with_immediate_tx(&conn, |tx| {
            tx.execute(
                "UPDATE snapshots SET pinned_session_id = NULL WHERE pinned_session_id = ?1",
                params![session_id],
            )?;
            tx.execute(
                "UPDATE transcripts SET pinned_session_id = NULL WHERE pinned_session_id = ?1",
                params![session_id],
            )?;
            Ok(())
        });
    }

    fn sweep_orphaned_frame_files_with_grace(
        &self,
        referenced_frame_names: &std::collections::HashSet<String>,
        grace: std::time::Duration,
    ) -> (usize, u64) {
        let Ok(entries) = std::fs::read_dir(&self.frames_dir) else {
            return (0, 0);
        };
        let now = std::time::SystemTime::now();
        let mut deleted = 0usize;
        let mut freed = 0u64;
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_file() {
                continue;
            }
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name == "latest.jpg" || referenced_frame_names.contains(name) {
                continue;
            }
            let is_image = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| {
                    matches!(
                        ext.to_ascii_lowercase().as_str(),
                        "jpg" | "jpeg" | "png" | "webp"
                    )
                });
            if !is_image {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if !grace.is_zero() {
                let too_fresh = meta
                    .modified()
                    .ok()
                    .and_then(|m| now.duration_since(m).ok())
                    .is_none_or(|age| age < grace);
                if too_fresh {
                    continue;
                }
            }
            let bytes = meta.len();
            if self.delete_if_inside_frames_dir(&path.to_string_lossy()) {
                deleted += 1;
                freed = freed.saturating_add(bytes);
            }
        }
        (deleted, freed)
    }

    fn delete_if_inside_frames_dir(&self, path_str: &str) -> bool {
        let p = Path::new(path_str);
        if p.components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return false;
        }
        let Ok(frames_canon) = std::fs::canonicalize(&self.frames_dir) else {
            return false;
        };
        // Reject symlinks so a symlink placed inside `frames_dir` cannot unlink files outside it.
        let Ok(meta) = std::fs::symlink_metadata(p) else {
            return false;
        };
        if !meta.file_type().is_file() {
            return false;
        }
        let Ok(parent) = p.parent().ok_or(()).and_then(|d| std::fs::canonicalize(d).map_err(|_| ())) else {
            return false;
        };
        if parent.starts_with(&frames_canon) {
            return std::fs::remove_file(p).is_ok();
        }
        false
    }

    pub fn record_saved_clip(&self, clip: &SavedDashcamClip) {
        let conn = self.db.lock();
        let _ = conn.execute(
            "INSERT OR REPLACE INTO clips (
                id, title, kind, started_at_ms, ended_at_ms, folder_path, markdown_path,
                snapshot_count, transcript_count, frame_count, created_at_ms
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                clip.id,
                clip.title,
                clip.kind,
                clip.started_at.timestamp_millis(),
                clip.ended_at.timestamp_millis(),
                clip.folder_path,
                clip.markdown_path,
                clip.snapshot_count as i64,
                clip.transcript_count as i64,
                clip.frame_count as i64,
                Utc::now().timestamp_millis(),
            ],
        );
    }

    pub fn list_saved_clips(&self, limit: usize) -> Vec<SavedDashcamClip> {
        let conn = self.db.lock();
        let Ok(mut stmt) = conn.prepare(
            "SELECT id, title, kind, started_at_ms, ended_at_ms, folder_path, markdown_path,
                    snapshot_count, transcript_count, frame_count
             FROM clips ORDER BY created_at_ms DESC LIMIT ?1",
        ) else {
            return Vec::new();
        };
        let Ok(rows) = stmt.query_map(params![limit.clamp(1, 100) as i64], |r| {
            Ok(SavedDashcamClip {
                id: r.get(0)?,
                title: r.get(1)?,
                kind: r.get(2)?,
                started_at: millis_to_utc(r.get(3)?),
                ended_at: millis_to_utc(r.get(4)?),
                folder_path: r.get(5)?,
                markdown_path: r.get(6)?,
                snapshot_count: r.get::<_, i64>(7)?.max(0) as usize,
                transcript_count: r.get::<_, i64>(8)?.max(0) as usize,
                frame_count: r.get::<_, i64>(9)?.max(0) as usize,
            })
        }) else {
            return Vec::new();
        };
        rows.flatten().collect()
    }

    pub fn get_saved_clip_by_id(&self, clip_id: &str) -> Option<SavedDashcamClip> {
        let conn = self.db.lock();
        conn.query_row(
            "SELECT id, title, kind, started_at_ms, ended_at_ms, folder_path, markdown_path,
                    snapshot_count, transcript_count, frame_count
             FROM clips WHERE id = ?1",
            params![clip_id],
            |r| {
                Ok(SavedDashcamClip {
                    id: r.get(0)?,
                    title: r.get(1)?,
                    kind: r.get(2)?,
                    started_at: millis_to_utc(r.get(3)?),
                    ended_at: millis_to_utc(r.get(4)?),
                    folder_path: r.get(5)?,
                    markdown_path: r.get(6)?,
                    snapshot_count: r.get::<_, i64>(7)?.max(0) as usize,
                    transcript_count: r.get::<_, i64>(8)?.max(0) as usize,
                    frame_count: r.get::<_, i64>(9)?.max(0) as usize,
                })
            },
        )
        .optional()
        .ok()
        .flatten()
    }

    // ── Transcript Sessions (auto-saved meetings, videos & media over time) ──

    pub fn ingest_transcript_session_segment(
        &self,
        segment: TranscriptSegment,
        ctx: &super::transcript_sessions::TranscriptSessionContext,
    ) -> Option<super::transcript_sessions::TranscriptSessionIngestOutcome> {
        let conn = self.db.lock();
        let outcome =
            super::transcript_sessions::ingest_transcript_segment(&conn, segment, ctx).ok()?;
        if let Some(ref replaced) = outcome.replaced_live_segments {
            let mut guard = self.transcripts.write();
            super::transcript_sessions::replace_live_ring(
                &mut guard,
                replaced,
                self.max_transcripts,
            );
        }
        Some(outcome)
    }

    pub fn active_transcript_session(&self) -> Option<shared_types::TranscriptSessionDetail> {
        let conn = self.db.lock();
        super::transcript_sessions::get_active_session(&conn)
    }

    pub fn seal_active_transcript_session(
        &self,
        reason: shared_types::TranscriptSessionCutoffReason,
    ) -> Option<shared_types::TranscriptSessionDetail> {
        let conn = self.db.lock();
        super::transcript_sessions::seal_active_session(&conn, reason)
    }

    pub fn clear_active_transcript_session_on_discard(
        &self,
    ) -> Option<shared_types::TranscriptSessionDetail> {
        let conn = self.db.lock();
        super::transcript_sessions::clear_active_session_on_discard(&conn)
    }

    pub fn list_transcript_sessions(
        &self,
        limit: usize,
        query: Option<&str>,
    ) -> Vec<shared_types::TranscriptSessionSummary> {
        let conn = self.db.lock();
        super::transcript_sessions::list_sessions(&conn, limit, query)
    }

    pub fn get_transcript_session(
        &self,
        session_id: &str,
    ) -> Option<shared_types::TranscriptSessionDetail> {
        let conn = self.db.lock();
        super::transcript_sessions::get_session_detail(&conn, session_id)
    }

    pub fn rename_transcript_session(
        &self,
        session_id: &str,
        new_title: &str,
    ) -> Result<shared_types::TranscriptSessionSummary, String> {
        let conn = self.db.lock();
        super::transcript_sessions::rename_session(&conn, session_id, new_title)
    }

    pub fn delete_transcript_session(
        &self,
        session_id: &str,
    ) -> Result<Option<String>, String> {
        let conn = self.db.lock();
        super::transcript_sessions::delete_session(&conn, session_id)
    }

    pub fn merge_transcript_sessions(
        &self,
        older_id: &str,
        newer_id: &str,
    ) -> Result<(shared_types::TranscriptSessionDetail, Option<String>), String> {
        let conn = self.db.lock();
        super::transcript_sessions::merge_sessions(&conn, older_id, newer_id)
    }

    pub fn update_transcript_session_markdown_meta(
        &self,
        session_id: &str,
        file_name: &str,
        path: &str,
    ) {
        let conn = self.db.lock();
        super::transcript_sessions::update_session_markdown_meta(&conn, session_id, file_name, path);
    }

    pub fn sync_transcript_session_extras(
        &self,
        session_id: &str,
        flagged: Vec<shared_types::TranscriptSessionFlag>,
        page_contexts: Vec<shared_types::TranscriptSessionPageContext>,
        title_override: Option<&str>,
    ) -> Option<shared_types::TranscriptSessionDetail> {
        let conn = self.db.lock();
        super::transcript_sessions::sync_session_extras(
            &conn,
            session_id,
            flagged,
            page_contexts,
            title_override,
        )
    }

    pub fn transcript_sessions_stats(&self) -> (usize, u64) {
        let conn = self.db.lock();
        super::transcript_sessions::sessions_storage_stats(&conn)
    }

    pub fn prune_transcript_sessions(
        &self,
        max_age_days: u32,
        max_sessions: usize,
        max_bytes: u64,
    ) -> usize {
        let conn = self.db.lock();
        super::transcript_sessions::prune_sessions(
            &conn,
            Utc::now().timestamp_millis(),
            max_age_days,
            max_sessions,
            max_bytes,
        )
    }

    pub fn clear_all_transcript_sessions(&self) -> usize {
        let conn = self.db.lock();
        super::transcript_sessions::clear_all_sessions(&conn)
    }

    pub fn dashcam_status(
        &self,
        settings: &DashcamSettings,
        system_audio_active: bool,
    ) -> DashcamStatus {
        let active = self.active_session.read().clone();
        let conn = self.db.lock();

        let (snapshot_count, min_snap, max_snap, disk_bytes): (i64, Option<i64>, Option<i64>, i64) =
            conn.prepare_cached(
                "SELECT
                    (SELECT COUNT(*) FROM snapshots),
                    (SELECT MIN(ts_ms) FROM snapshots),
                    (SELECT MAX(ts_ms) FROM snapshots),
                    (SELECT COALESCE(SUM(frame_bytes), 0) FROM snapshots WHERE frame_bytes > 0)",
            )
            .and_then(|mut stmt| {
                stmt.query_row([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
            })
            .unwrap_or((0, None, None, 0));

        let (transcript_count, min_tr, max_tr): (i64, Option<i64>, Option<i64>) = conn
            .prepare_cached(
                "SELECT
                    (SELECT COUNT(*) FROM transcripts),
                    (SELECT MIN(ts_ms) FROM transcripts),
                    (SELECT MAX(ts_ms) FROM transcripts)",
            )
            .and_then(|mut stmt| stmt.query_row([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))))
            .unwrap_or((0, None, None));

        let oldest_ms = match (min_snap, min_tr) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let newest_ms = match (max_snap, max_tr) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };

        let (hot_moment_count, hot_moment_bytes) = self.hot_moment_stats();

        DashcamStatus {
            enabled: settings.enabled,
            paused: settings.paused,
            auto_system_audio: settings.auto_system_audio,
            system_audio_active,
            active_session_id: active.as_ref().map(|s| s.id.clone()),
            active_session_title: active.as_ref().map(|s| s.title.clone()),
            active_session_started_at: active.as_ref().map(|s| s.started_at),
            snapshot_count: snapshot_count.max(0) as usize,
            transcript_count: transcript_count.max(0) as usize,
            oldest_ts: oldest_ms.map(millis_to_utc),
            newest_ts: newest_ms.map(millis_to_utc),
            disk_bytes: disk_bytes.max(0) as u64,
            retention_hours: settings.retention_hours,
            text_retention_days: settings.text_retention_days,
            max_disk_mb: settings.max_disk_mb,
            hot_moment_count,
            hot_moment_bytes,
        }
    }

    pub fn record_dev_utterance_row(
        &self,
        row: &super::dev_telemetry::DevUtteranceRow,
    ) -> anyhow::Result<()> {
        let conn = self.db.lock();
        super::dev_telemetry::insert_dev_utterance(&conn, row)?;
        Ok(())
    }

    pub fn record_dev_friction_signal_row(
        &self,
        row: &super::dev_telemetry::DevFrictionSignalRow,
    ) -> anyhow::Result<()> {
        let conn = self.db.lock();
        super::dev_telemetry::insert_dev_friction_signal(&conn, row)?;
        Ok(())
    }

    pub fn record_dev_flag_row(
        &self,
        row: &super::dev_telemetry::DevFlagRow,
    ) -> anyhow::Result<()> {
        let conn = self.db.lock();
        super::dev_telemetry::insert_dev_flag(&conn, row)?;
        Ok(())
    }

    /// Prunes baseline `dev_utterances`, implicit `dev_friction_signals`, and unapproved
    /// `work_episodes`/`work_events` older than `max_age_days` while preserving explicit
    /// `dev_flags` and `'approved'` episodes permanently.
    pub fn prune_dev_telemetry_older_than(
        &self,
        max_age_days: u64,
    ) -> anyhow::Result<(usize, usize)> {
        let cutoff_ms = Utc::now().timestamp_millis()
            - (max_age_days.clamp(1, 3650) as i64).saturating_mul(86_400_000);
        let conn = self.db.lock();
        let mut pruned = (0usize, 0usize);
        with_immediate_tx(&conn, |tx| {
            pruned = super::dev_telemetry::prune_dev_telemetry(tx, cutoff_ms)?;
            let _ = super::work_traces::prune_work_traces(tx, cutoff_ms)?;
            Ok(())
        })?;
        Ok(pruned)
    }

    pub fn record_attention_events(
        &self,
        entries: &[shared_types::AttentionHistoryEntry],
    ) -> anyhow::Result<usize> {
        if entries.is_empty() {
            return Ok(0);
        }
        let conn = self.db.lock();
        let mut inserted = 0usize;
        with_immediate_tx(&conn, |tx| {
            inserted = super::work_traces::record_attention_events(tx, entries)?;
            Ok(())
        })?;
        Ok(inserted)
    }

    pub fn list_attention_events(
        &self,
        limit: usize,
    ) -> anyhow::Result<Vec<shared_types::AttentionHistoryEntry>> {
        let conn = self.db.lock();
        Ok(super::work_traces::list_attention_events(&conn, limit)?)
    }

    pub fn replace_attention_queue_items(
        &self,
        items: &[shared_types::AttentionItem],
    ) -> anyhow::Result<usize> {
        let conn = self.db.lock();
        let mut written = 0usize;
        with_immediate_tx(&conn, |tx| {
            written = super::work_traces::replace_attention_queue_items(tx, items)?;
            Ok(())
        })?;
        Ok(written)
    }

    pub fn load_attention_queue_items(
        &self,
        now: chrono::DateTime<chrono::Utc>,
    ) -> anyhow::Result<Vec<shared_types::AttentionItem>> {
        let conn = self.db.lock();
        Ok(super::work_traces::load_attention_queue_items(&conn, now)?)
    }

    pub fn build_work_brief_data(
        &self,
        aliases: &[shared_types::ProjectAlias],
        since_minutes: Option<u32>,
        now_ms: i64,
    ) -> anyhow::Result<super::work_brief::WorkBriefBuildData> {
        let conn = self.db.lock();
        super::work_brief::build_work_brief_data(&conn, aliases, since_minutes, now_ms)
    }

    pub fn load_cached_work_brief(&self) -> anyhow::Result<Option<super::work_brief::CachedWorkBrief>> {
        let conn = self.db.lock();
        super::work_brief::load_cached_work_brief(&conn)
    }

    pub fn save_cached_work_brief(
        &self,
        brief: &super::work_brief::CachedWorkBrief,
    ) -> anyhow::Result<()> {
        let conn = self.db.lock();
        super::work_brief::save_cached_work_brief(&conn, brief)
    }

    pub fn upsert_thread_catchup_card(
        &self,
        card: super::work_brief::ThreadCatchupCard,
    ) -> anyhow::Result<super::work_brief::ThreadCatchupCard> {
        let conn = self.db.lock();
        super::work_brief::upsert_thread_catchup_card(&conn, card)
    }

    pub fn get_thread_catchup_card(
        &self,
        thread_key: &str,
    ) -> anyhow::Result<Option<super::work_brief::ThreadCatchupCard>> {
        let conn = self.db.lock();
        super::work_brief::get_thread_catchup_card(&conn, thread_key)
    }

    pub fn find_thread_catchup_by_context_key(
        &self,
        context_key: &str,
    ) -> anyhow::Result<Option<super::work_brief::ThreadCatchupCard>> {
        let conn = self.db.lock();
        super::work_brief::find_thread_catchup_by_context_key(&conn, context_key)
    }

    pub fn list_thread_catchup_cards(
        &self,
        limit: usize,
    ) -> anyhow::Result<Vec<super::work_brief::ThreadCatchupCard>> {
        let conn = self.db.lock();
        super::work_brief::list_thread_catchup_cards(&conn, limit)
    }

    pub fn record_thread_user_prompt_by_context_key(
        &self,
        context_key: &str,
        prompt: &str,
    ) -> anyhow::Result<()> {
        let conn = self.db.lock();
        super::work_brief::record_thread_user_prompt_by_context_key(&conn, context_key, prompt)
    }

    pub fn record_thread_auto_rename(
        &self,
        thread_key: &str,
        previous_title: &str,
        new_title: &str,
        now_ms: i64,
    ) -> anyhow::Result<()> {
        let conn = self.db.lock();
        super::work_brief::record_thread_auto_rename(&conn, thread_key, previous_title, new_title, now_ms)
    }

    pub fn revert_thread_auto_rename(
        &self,
        thread_key: &str,
    ) -> anyhow::Result<Option<super::work_brief::ThreadCatchupCard>> {
        let conn = self.db.lock();
        super::work_brief::revert_thread_auto_rename(&conn, thread_key)
    }

    pub fn record_work_event(
        &self,
        input: &super::work_traces::WorkEventInput,
    ) -> anyhow::Result<String> {
        let conn = self.db.lock();
        let mut episode_id = String::new();
        with_immediate_tx(&conn, |tx| {
            episode_id = super::work_traces::record_work_event(tx, input)?;
            Ok(())
        })?;
        Ok(episode_id)
    }

    pub fn list_work_episodes(
        &self,
        share_state: Option<&str>,
        query: Option<&str>,
        limit: usize,
    ) -> anyhow::Result<Vec<super::work_traces::WorkEpisodeRow>> {
        let conn = self.db.lock();
        Ok(super::work_traces::list_work_episodes(
            &conn,
            share_state,
            query,
            limit,
        )?)
    }

    pub fn list_work_events(
        &self,
        query: Option<&str>,
        limit: usize,
    ) -> anyhow::Result<Vec<super::work_traces::WorkEventRow>> {
        let conn = self.db.lock();
        Ok(super::work_traces::list_work_events(&conn, query, limit)?)
    }

    pub fn get_work_episode_detail(
        &self,
        episode_id: &str,
    ) -> anyhow::Result<Option<super::work_traces::WorkEpisodeDetail>> {
        let conn = self.db.lock();
        Ok(super::work_traces::get_work_episode_detail(
            &conn, episode_id,
        )?)
    }

    pub fn update_work_episode_share_state(
        &self,
        episode_id: &str,
        share_state: &str,
        user_id: Option<&str>,
    ) -> anyhow::Result<bool> {
        let normalized = match share_state.trim().to_ascii_lowercase().as_str() {
            "local" => "local",
            "approved" => "approved",
            "excluded" => "excluded",
            other => anyhow::bail!("invalid work episode share_state: {other}"),
        };
        let conn = self.db.lock();
        Ok(super::work_traces::update_work_episode_share_state(
            &conn, episode_id, normalized, user_id,
        )?)
    }

    pub fn preview_approved_trace_export(
        &self,
        user_id: Option<&str>,
        opt_in_enabled: bool,
        options: &super::trace_export::TraceExportOptions,
    ) -> anyhow::Result<super::trace_export::TraceExportPreview> {
        // Load all approved episodes + events in 2 batched queries and drop the DB mutex
        // before running regex PII scrubbing and JSON serialization.
        let details = {
            let conn = self.db.lock();
            super::work_traces::load_approved_episode_details(&conn)?
        };
        super::trace_export::preview_approved_trace_export_from_details(
            details,
            user_id,
            opt_in_enabled,
            options,
        )
    }

    pub fn export_approved_work_traces(
        &self,
        exports_root: &std::path::Path,
        user_id: &str,
        auth_provider: &str,
        options: &super::trace_export::TraceExportOptions,
    ) -> anyhow::Result<super::trace_export::TraceExportResult> {
        let clean_uid = user_id.trim();
        if clean_uid.is_empty() {
            anyhow::bail!(
                "A connected account userId is required before exporting opt-in work traces."
            );
        }
        if !options.consent.is_valid_for_export() {
            anyhow::bail!(
                "A versioned consent stamp (policyVersion, at least one consentedPurpose, and consentedAt) is required before exporting work traces."
            );
        }
        // Release the SQLite mutex before CPU-heavy regex scrubbing, SHA-256 hashing, and disk I/O.
        let details = {
            let conn = self.db.lock();
            super::work_traces::load_approved_episode_details(&conn)?
        };
        super::trace_export::export_approved_work_traces_from_details(
            details,
            exports_root,
            clean_uid,
            auth_provider,
            options,
        )
    }

    /// Aggregates dictation friction rates by app and git commit over the last `since_days`.
    pub fn query_dev_friction_analytics(
        &self,
        since_days: u32,
        recent_limit: usize,
    ) -> anyhow::Result<super::dev_telemetry::DevFrictionAnalyticsSummary> {
        let clamped_days = since_days.clamp(1, 365);
        let since_ms =
            Utc::now().timestamp_millis() - i64::from(clamped_days).saturating_mul(86_400_000);
        let conn = self.db.lock();
        Ok(super::dev_telemetry::query_dev_friction_analytics(
            &conn,
            since_ms,
            clamped_days,
            recent_limit,
        )?)
    }

    pub fn memory_db_table_counts(&self) -> super::dev_telemetry::MemoryDbTableCounts {
        let conn = self.db.lock();
        super::dev_telemetry::query_memory_db_table_counts(&conn)
    }

    pub fn list_dev_utterances(
        &self,
        query: Option<&str>,
        limit: usize,
    ) -> anyhow::Result<Vec<super::dev_telemetry::DevUtteranceRow>> {
        let conn = self.db.lock();
        Ok(super::dev_telemetry::list_dev_utterances(&conn, query, limit)?)
    }

    pub fn list_dev_friction_signals(
        &self,
        status: Option<&str>,
        query: Option<&str>,
        limit: usize,
    ) -> anyhow::Result<Vec<super::dev_telemetry::DevFrictionSignalRow>> {
        let conn = self.db.lock();
        Ok(super::dev_telemetry::list_dev_friction_signals(
            &conn, status, query, limit,
        )?)
    }

    pub fn list_dev_flags(
        &self,
        query: Option<&str>,
        limit: usize,
    ) -> anyhow::Result<Vec<super::dev_telemetry::DevFlagRow>> {
        let conn = self.db.lock();
        Ok(super::dev_telemetry::list_dev_flags(&conn, query, limit)?)
    }

    pub fn insert_dev_session(
        &self,
        row: &super::dev_telemetry::DevSessionRow,
    ) -> anyhow::Result<()> {
        let conn = self.db.lock();
        super::dev_telemetry::insert_dev_session(&conn, row)?;
        Ok(())
    }

    pub fn mark_dev_session_clean_exit(
        &self,
        session_id: &str,
        ended_ts_ms: i64,
    ) -> anyhow::Result<bool> {
        let conn = self.db.lock();
        Ok(super::dev_telemetry::mark_dev_session_clean_exit(
            &conn,
            session_id,
            ended_ts_ms,
        )?)
    }

    pub fn insert_dev_crash(&self, row: &super::dev_telemetry::DevCrashRow) -> anyhow::Result<()> {
        let conn = self.db.lock();
        super::dev_telemetry::insert_dev_crash(&conn, row)?;
        Ok(())
    }

    pub fn list_dev_crashes(
        &self,
        status: Option<&str>,
        query: Option<&str>,
        limit: usize,
    ) -> anyhow::Result<Vec<super::dev_telemetry::DevCrashRow>> {
        let conn = self.db.lock();
        Ok(super::dev_telemetry::list_dev_crashes(
            &conn, status, query, limit,
        )?)
    }

    pub fn update_dev_crash_status(&self, id: &str, status: &str) -> anyhow::Result<bool> {
        let conn = self.db.lock();
        Ok(super::dev_telemetry::update_dev_crash_status(
            &conn, id, status,
        )?)
    }

    pub fn query_dev_crash_analytics(
        &self,
        since_days: u32,
        recent_limit: usize,
    ) -> anyhow::Result<super::dev_telemetry::DevCrashAnalyticsSummary> {
        let clamped_days = since_days.clamp(1, 365);
        let since_ms =
            Utc::now().timestamp_millis() - i64::from(clamped_days).saturating_mul(86_400_000);
        let conn = self.db.lock();
        Ok(super::dev_telemetry::query_dev_crash_analytics(
            &conn,
            since_ms,
            clamped_days,
            recent_limit,
        )?)
    }

    pub fn insert_shortcut_usage_event(
        &self,
        row: &super::dev_telemetry::ShortcutUsageEventRow,
    ) -> anyhow::Result<()> {
        let conn = self.db.lock();
        super::dev_telemetry::insert_shortcut_usage_event(&conn, row)?;
        Ok(())
    }

    pub fn list_shortcut_usage_events(
        &self,
        query: Option<&str>,
        limit: usize,
    ) -> anyhow::Result<Vec<super::dev_telemetry::ShortcutUsageEventRow>> {
        let conn = self.db.lock();
        Ok(super::dev_telemetry::list_shortcut_usage_events(
            &conn, query, limit,
        )?)
    }

    pub fn query_shortcut_usage_analytics(
        &self,
        since_days: u32,
        top_limit: usize,
    ) -> anyhow::Result<super::dev_telemetry::ShortcutUsageAnalyticsSummary> {
        let clamped_days = since_days.clamp(1, 365);
        let since_ms =
            Utc::now().timestamp_millis() - i64::from(clamped_days).saturating_mul(86_400_000);
        let conn = self.db.lock();
        Ok(super::dev_telemetry::query_shortcut_usage_analytics(
            &conn,
            since_ms,
            clamped_days,
            top_limit,
        )?)
    }

    pub fn insert_mcp_tool_event(
        &self,
        row: &super::dev_telemetry::McpToolEventRow,
    ) -> anyhow::Result<()> {
        let conn = self.db.lock();
        super::dev_telemetry::insert_mcp_tool_event(&conn, row)?;
        Ok(())
    }

    pub fn list_mcp_tool_events(
        &self,
        query: Option<&str>,
        limit: usize,
    ) -> anyhow::Result<Vec<super::dev_telemetry::McpToolEventRow>> {
        let conn = self.db.lock();
        Ok(super::dev_telemetry::list_mcp_tool_events(
            &conn, query, limit,
        )?)
    }

    pub fn query_mcp_tool_usage_analytics(
        &self,
        since_days: u32,
        registered_tools: &[String],
    ) -> anyhow::Result<super::dev_telemetry::McpToolUsageAnalyticsSummary> {
        let clamped_days = since_days.clamp(1, 365);
        let since_ms =
            Utc::now().timestamp_millis() - i64::from(clamped_days).saturating_mul(86_400_000);
        let conn = self.db.lock();
        Ok(super::dev_telemetry::query_mcp_tool_usage_analytics(
            &conn,
            since_ms,
            clamped_days,
            registered_tools,
        )?)
    }

    pub fn update_dev_friction_signal_status(
        &self,
        id: &str,
        status: &str,
    ) -> anyhow::Result<bool> {
        let normalized = match status.trim().to_ascii_lowercase().as_str() {
            "open" => "open",
            "ignored" => "ignored",
            "promoted" => "promoted",
            other => anyhow::bail!("invalid friction signal status: {other}"),
        };
        let conn = self.db.lock();
        Ok(super::dev_telemetry::update_dev_friction_signal_status(
            &conn, id, normalized,
        )?)
    }
}

fn init_schema(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS snapshots (
            id TEXT PRIMARY KEY,
            ts_ms INTEGER NOT NULL,
            app_name TEXT NOT NULL,
            bundle_id TEXT,
            window_title TEXT NOT NULL,
            url TEXT,
            context_label TEXT,
            context_key TEXT,
            ax_text TEXT,
            ocr_text TEXT,
            combined_text TEXT NOT NULL,
            image_hash INTEGER,
            frame_path TEXT,
            frame_bytes INTEGER NOT NULL DEFAULT 0,
            redacted INTEGER NOT NULL DEFAULT 0,
            redaction_reason TEXT,
            pinned_session_id TEXT,
            payload_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_snapshots_ts ON snapshots(ts_ms);
        CREATE INDEX IF NOT EXISTS idx_snapshots_ts_frame_bytes ON snapshots(ts_ms, frame_bytes);
        CREATE INDEX IF NOT EXISTS idx_snapshots_frame_bytes_pos
            ON snapshots(frame_bytes) WHERE frame_bytes > 0;
        CREATE INDEX IF NOT EXISTS idx_snapshots_session ON snapshots(pinned_session_id);
        DROP INDEX IF EXISTS idx_snapshots_unpinned_frames;
        CREATE INDEX IF NOT EXISTS idx_snapshots_unpinned_frames_ts
            ON snapshots(pinned_session_id, ts_ms)
            WHERE pinned_session_id IS NULL AND frame_path IS NOT NULL AND frame_bytes > 0;

        CREATE TABLE IF NOT EXISTS transcripts (
            id TEXT PRIMARY KEY,
            ts_ms INTEGER NOT NULL,
            speaker TEXT NOT NULL,
            source TEXT NOT NULL,
            speaker_id TEXT,
            speaker_label TEXT,
            speaker_color INTEGER,
            text TEXT NOT NULL,
            pinned_session_id TEXT,
            payload_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_transcripts_ts ON transcripts(ts_ms);
        CREATE INDEX IF NOT EXISTS idx_transcripts_speaker ON transcripts(speaker_id);
        CREATE INDEX IF NOT EXISTS idx_transcripts_session ON transcripts(pinned_session_id);

        CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
            kind UNINDEXED,
            item_id UNINDEXED,
            ts_ms UNINDEXED,
            app_name,
            speaker_label,
            title,
            content,
            tokenize='porter unicode61'
        );

        -- O(log N) lookup table mapping (kind, item_id) -> memory_fts.rowid so FTS5 deletes
        -- and updates use INTEGER PRIMARY KEY (rowid=?) instead of scanning UNINDEXED columns.
        CREATE TABLE IF NOT EXISTS fts_item_map (
            kind TEXT NOT NULL,
            item_id TEXT NOT NULL,
            fts_rowid INTEGER NOT NULL,
            PRIMARY KEY (kind, item_id)
        );

        CREATE TABLE IF NOT EXISTS clips (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            kind TEXT NOT NULL,
            started_at_ms INTEGER NOT NULL,
            ended_at_ms INTEGER NOT NULL,
            folder_path TEXT NOT NULL,
            markdown_path TEXT NOT NULL,
            snapshot_count INTEGER NOT NULL,
            transcript_count INTEGER NOT NULL,
            frame_count INTEGER NOT NULL,
            created_at_ms INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_clips_created ON clips(created_at_ms DESC);",
    )?;
    super::dev_telemetry::init_dev_telemetry_schema(conn)?;
    super::transcript_sessions::init_transcript_sessions_schema(conn)?;
    super::work_traces::init_work_traces_schema(conn)?;
    super::work_brief::init_work_brief_schema(conn)?;

    // Migration / self-healing sync: if an older build wrote to `memory_fts` without updating
    // `fts_item_map`, rebuild `fts_item_map` atomically on open so rowid lookups are always exact.
    let needs_sync: bool = conn
        .query_row(
            "SELECT (SELECT COUNT(*) FROM memory_fts) != (SELECT COUNT(*) FROM fts_item_map)",
            [],
            |r| r.get::<_, bool>(0),
        )
        .unwrap_or(false);
    if needs_sync {
        with_immediate_tx(conn, |tx| {
            tx.execute("DELETE FROM fts_item_map", [])?;
            tx.execute(
                "INSERT OR REPLACE INTO fts_item_map (kind, item_id, fts_rowid)
                 SELECT kind, item_id, rowid FROM memory_fts",
                [],
            )?;
            Ok(())
        })?;
    }
    Ok(())
}

/// Runs `f` inside an RAII `BEGIN IMMEDIATE` transaction that automatically rolls back on drop
/// if a panic or error unwinds, preventing a stuck open transaction on `self.db`.
fn with_immediate_tx<F>(conn: &Connection, f: F) -> rusqlite::Result<()>
where
    F: FnOnce(&Connection) -> rusqlite::Result<()>,
{
    let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    f(&tx)?;
    tx.commit()?;
    Ok(())
}

fn fts_delete_item(conn: &Connection, kind: &str, item_id: &str) -> rusqlite::Result<()> {
    let mut select_stmt = conn.prepare_cached(
        "SELECT fts_rowid FROM fts_item_map WHERE kind = ?1 AND item_id = ?2",
    )?;
    if let Some(fts_rowid) = select_stmt
        .query_row(params![kind, item_id], |r| r.get::<_, i64>(0))
        .optional()?
    {
        conn.prepare_cached("DELETE FROM memory_fts WHERE rowid = ?1")?
            .execute(params![fts_rowid])?;
        conn.prepare_cached("DELETE FROM fts_item_map WHERE kind = ?1 AND item_id = ?2")?
            .execute(params![kind, item_id])?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn fts_upsert_item(
    conn: &Connection,
    kind: &str,
    item_id: &str,
    ts_ms: i64,
    app_name: &str,
    speaker_label: &str,
    title: &str,
    content: &str,
) -> rusqlite::Result<()> {
    fts_delete_item(conn, kind, item_id)?;
    conn.prepare_cached(
        "INSERT INTO memory_fts (kind, item_id, ts_ms, app_name, speaker_label, title, content)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
    )?
    .execute(params![
        kind,
        item_id,
        ts_ms,
        app_name,
        speaker_label,
        title,
        content
    ])?;
    let rowid = conn.last_insert_rowid();
    conn.prepare_cached(
        "INSERT OR REPLACE INTO fts_item_map (kind, item_id, fts_rowid) VALUES (?1, ?2, ?3)",
    )?
    .execute(params![kind, item_id, rowid])?;
    Ok(())
}

fn fts_update_speaker_label(
    conn: &Connection,
    item_id: &str,
    new_label: &str,
) -> rusqlite::Result<()> {
    if let Some(fts_rowid) = conn
        .query_row(
            "SELECT fts_rowid FROM fts_item_map WHERE kind = 'transcript' AND item_id = ?1",
            params![item_id],
            |r| r.get::<_, i64>(0),
        )
        .optional()?
    {
        conn.execute(
            "UPDATE memory_fts SET speaker_label = ?1 WHERE rowid = ?2",
            params![new_label, fts_rowid],
        )?;
    }
    Ok(())
}

fn load_recent_snapshots_from_db(conn: &Connection, limit: usize) -> VecDeque<ContextSnapshot> {
    let mut rows: Vec<ContextSnapshot> = conn
        .prepare("SELECT payload_json FROM snapshots ORDER BY ts_ms DESC, rowid DESC LIMIT ?1")
        .ok()
        .and_then(|mut s| {
            s.query_map(params![limit as i64], |r| r.get::<_, String>(0))
                .ok()
                .map(|it| {
                    it.flatten()
                        .filter_map(|j| serde_json::from_str::<ContextSnapshot>(&j).ok())
                        .collect()
                })
        })
        .unwrap_or_default();
    rows.reverse(); // chronological oldest -> newest in VecDeque
    VecDeque::from(rows)
}

fn load_recent_transcripts_from_db(conn: &Connection, limit: usize) -> VecDeque<TranscriptSegment> {
    let mut rows: Vec<TranscriptSegment> = conn
        .prepare("SELECT payload_json FROM transcripts ORDER BY ts_ms DESC, rowid DESC LIMIT ?1")
        .ok()
        .and_then(|mut s| {
            s.query_map(params![limit as i64], |r| r.get::<_, String>(0))
                .ok()
                .map(|it| {
                    it.flatten()
                        .filter_map(|j| serde_json::from_str::<TranscriptSegment>(&j).ok())
                        .collect()
                })
        })
        .unwrap_or_default();
    rows.reverse();
    VecDeque::from(rows)
}

fn millis_to_utc(ms: i64) -> DateTime<Utc> {
    Utc.timestamp_millis_opt(ms)
        .single()
        .unwrap_or_else(Utc::now)
}

/// Converts a raw user/agent search string into a safe FTS5 MATCH expression
/// so special characters (`C++`, `p99`, URLs, punctuation) never fail SQLite parsing.
pub fn sanitize_fts_query(raw: &str) -> Option<String> {
    let mut terms: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in raw.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else if !cur.is_empty() {
            terms.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        terms.push(cur);
    }
    if terms.is_empty() {
        return None;
    }
    let quoted: Vec<String> = terms
        .into_iter()
        .take(12)
        .map(|t| format!("\"{}\"", t.replace('"', "")))
        .collect();
    Some(quoted.join(" OR "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;
    use shared_types::{ActiveWindowInfo, TranscriptSource, TranscriptSpeaker};
    use uuid::Uuid;

    fn sample_snap(app: &str, title: &str, text: &str, ts: DateTime<Utc>) -> ContextSnapshot {
        ContextSnapshot {
            id: Uuid::new_v4(),
            timestamp: ts,
            window: ActiveWindowInfo {
                app_name: app.to_string(),
                window_title: title.to_string(),
                ..Default::default()
            },
            ax_text: Some(text.to_string()),
            ocr_text: None,
            combined_text: text.to_string(),
            image_hash: Some(42),
            screenshot_path: None,
            screenshot_thumb_base64: None,
            screenshot_mime: None,
            screenshot_width: None,
            screenshot_height: None,
            recent_transcripts: Vec::new(),
            redacted: false,
            redaction_reason: None,
            watcher_summary: None,
        }
    }

    #[test]
    fn ring_buffer_caps_snapshots_and_persists_latest_json() {
        let tmp = std::env::temp_dir().join(format!("hud-store-test-{}.json", Uuid::new_v4()));
        let store = ContextStore::new(2, 2, tmp.clone());

        for i in 0..3 {
            store.push_snapshot(sample_snap(
                &format!("App-{i}"),
                "Window",
                &format!("text-{i}"),
                Utc::now() + Duration::milliseconds(i),
            ));
            store.push_transcript(TranscriptSegment::new(
                TranscriptSpeaker::User,
                TranscriptSource::PushToTalk,
                format!("msg-{i}"),
            ));
        }

        // Hot cache caps at 2, while SQLite keeps full history when querying > hot cache
        assert_eq!(store.list_snapshots(2).len(), 2);
        assert_eq!(store.latest_snapshot().unwrap().window.app_name, "App-2");
        assert_eq!(store.recent_transcripts(10).len(), 2);
        let persisted = std::fs::read_to_string(&tmp).expect("latest.json written");
        assert!(persisted.contains("App-2"));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn rename_and_merge_transcript_speakers_updates_history_and_fts_retroactively() {
        let tmp = std::env::temp_dir().join(format!("hud-store-spk-{}.json", Uuid::new_v4()));
        let store = ContextStore::new(4, 16, tmp.clone());

        store.push_transcript(
            TranscriptSegment::new(
                TranscriptSpeaker::System,
                TranscriptSource::SystemAudio,
                "Let's ship the Redis shard migration Friday.",
            )
            .with_speaker_identity("spk_1", "Speaker 1", Some(0)),
        );
        store.push_transcript(
            TranscriptSegment::new(
                TranscriptSpeaker::System,
                TranscriptSource::SystemAudio,
                "Sounds good to me.",
            )
            .with_speaker_identity("spk_2", "Speaker 2", Some(1)),
        );

        assert_eq!(store.rename_transcript_speaker("spk_1", "Sarah"), 1);
        assert_eq!(
            store.merge_transcript_speakers("spk_2", "spk_1", "Sarah", Some(0)),
            1
        );

        let all = store.recent_transcripts(10);
        assert_eq!(all.len(), 2);
        for seg in all {
            assert_eq!(seg.speaker_id.as_deref(), Some("spk_1"));
            assert_eq!(seg.display_speaker(), "Sarah");
            assert_eq!(seg.speaker_color, Some(0));
        }

        // FTS5 search reflects updated speaker_label
        let hits = store.search_memory("Sarah Redis", Some("transcript"), None, None, 10);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].speaker_label.as_deref(), Some("Sarah"));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn fts5_search_finds_screen_and_transcripts_and_never_leaks_redacted_content() {
        let tmp = std::env::temp_dir().join(format!("hud-store-fts-{}.json", Uuid::new_v4()));
        let store = ContextStore::new(10, 20, tmp.clone());

        let now = Utc::now();
        store.push_snapshot(sample_snap(
            "Google Chrome",
            "Checkout Service Traces",
            "Error: ECONNRESET on checkout Redis cluster p99=480ms",
            now - Duration::minutes(8),
        ));

        // Redacted snapshot must NEVER appear in FTS5 search
        let mut secret = ContextSnapshot::redacted(
            ActiveWindowInfo {
                app_name: "1Password".to_string(),
                window_title: "Vault".to_string(),
                ..Default::default()
            },
            "Blocked app",
        );
        secret.combined_text = "super-secret-master-key ECONNRESET".to_string();
        store.push_snapshot(secret);

        store.push_transcript(
            TranscriptSegment::new(
                TranscriptSpeaker::System,
                TranscriptSource::SystemAudio,
                "Did we trace that ECONNRESET spike on Redis?",
            )
            .with_speaker_identity("spk_1", "Interviewer", Some(0)),
        );

        let all_hits = store.search_memory("ECONNRESET Redis", None, Some(30), None, 10);
        assert_eq!(all_hits.len(), 2);
        assert!(all_hits.iter().all(|h| h.app_name.as_deref() != Some("1Password")));

        let screen_only = store.search_memory("ECONNRESET", Some("screen"), Some(30), Some("Chrome"), 10);
        assert_eq!(screen_only.len(), 1);
        assert_eq!(screen_only[0].app_name.as_deref(), Some("Google Chrome"));

        let timeline = store.get_timeline(Some(30), None, None, 10);
        assert_eq!(timeline.len(), 3);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn prune_evicts_expired_unpinned_items_while_preserving_pinned_sessions() {
        let dir = std::env::temp_dir().join(format!("hud-store-prune-{}", Uuid::new_v4()));
        let db_path = dir.join("memory.db");
        let frames_dir = dir.join("frames");
        let latest_json = dir.join("latest.json");
        let store = ContextStore::open_persistent(db_path, frames_dir.clone(), latest_json)
            .expect("open persistent store");

        // Create an old unpinned snapshot + frame file (6 hours ago)
        let old_frame = frames_dir.join("old.jpg");
        std::fs::write(&old_frame, vec![7u8; 2048]).expect("write old frame");
        let mut old_snap = sample_snap(
            "Chrome",
            "Old Page",
            "ancient unpinned data",
            Utc::now() - Duration::hours(6),
        );
        old_snap.screenshot_path = Some(old_frame.to_string_lossy().to_string());
        store.push_snapshot(old_snap);

        // Start a pinned session and push an equally old snapshot (must survive pruning!)
        let (sess_id, _, _) = store.start_pinned_session(Some("Architecture Interview".into()));
        let pinned_frame = frames_dir.join("pinned.jpg");
        std::fs::write(&pinned_frame, vec![9u8; 2048]).expect("write pinned frame");
        let mut pinned_snap = sample_snap(
            "Zoom",
            "Interview",
            "important pinned diagram",
            Utc::now() - Duration::hours(6),
        );
        pinned_snap.screenshot_path = Some(pinned_frame.to_string_lossy().to_string());
        store.push_snapshot(pinned_snap);
        store.stop_pinned_session();

        let report = store.prune(4, 500);
        assert_eq!(report.deleted_snapshots, 1);
        assert_eq!(report.deleted_frame_files, 1);
        assert!(!old_frame.exists(), "expired unpinned frame should be deleted");
        assert!(pinned_frame.exists(), "pinned session frame must survive pruning");

        let (sess_snaps, _) = store.get_session_items(&sess_id);
        assert_eq!(sess_snaps.len(), 1);
        assert_eq!(sess_snaps[0].window.app_name, "Zoom");

        // In-memory hot snapshot cache must also have evicted the expired unpinned snapshot.
        let hot = store.list_snapshots(10);
        assert_eq!(hot.len(), 1);
        assert_eq!(hot[0].window.app_name, "Zoom");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn snapshots_in_range_returns_most_recent_chronologically_and_handles_huge_since_minutes() {
        let dir = std::env::temp_dir().join(format!("hud-range-test-{}", Uuid::new_v4()));
        let store = ContextStore::new(16, 16, dir.join("latest.json"));
        let base = Utc::now() - Duration::minutes(10);
        for i in 0..5 {
            store.push_snapshot(sample_snap(
                "Chrome",
                &format!("Tab {i}"),
                &format!("content {i}"),
                base + Duration::seconds(i * 10),
            ));
        }

        let recent_two = store.get_snapshots_in_range(
            (base - Duration::seconds(5)).timestamp_millis(),
            (base + Duration::minutes(5)).timestamp_millis(),
            2,
        );
        assert_eq!(recent_two.len(), 2);
        assert_eq!(recent_two[0].window.window_title, "Tab 3");
        assert_eq!(recent_two[1].window.window_title, "Tab 4");

        // u64::MAX since_minutes must never overflow or panic.
        let hits = store.search_memory("content", Some("screen"), Some(u64::MAX), Some("chrome"), 5);
        assert_eq!(hits.len(), 5);
        let tl = store.get_timeline(Some(u64::MAX), None, None, 2);
        assert_eq!(tl.len(), 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fts_item_map_backfills_legacy_dbs_and_avoids_fts_full_table_scans() {
        let dir = std::env::temp_dir().join(format!("hud-fts-map-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let db_path = dir.join("memory.db");
        let frames_dir = dir.join("frames");
        let latest_json = dir.join("latest.json");

        // Simulate a legacy DB that has memory_fts rows before fts_item_map existed.
        {
            let store = ContextStore::open_persistent(
                db_path.clone(),
                frames_dir.clone(),
                latest_json.clone(),
            )
            .expect("init db");
            let snap = sample_snap("Cursor", "main.rs", "legacy indexed token alpha", Utc::now());
            store.push_snapshot(snap);
            let conn = store.db.lock();
            conn.execute("DELETE FROM fts_item_map", []).expect("clear map");
        }

        // Re-opening must backfill fts_item_map automatically.
        let store = ContextStore::open_persistent(db_path, frames_dir, latest_json)
            .expect("reopen persistent store");
        {
            let conn = store.db.lock();
            let map_count: i64 = conn
                .query_row("SELECT COUNT(*) FROM fts_item_map", [], |r| r.get(0))
                .expect("count map");
            assert_eq!(map_count, 1, "legacy memory_fts rows must be backfilled");

            // Confirm rowid-based FTS5 delete uses FTS5 rowid equality seek (`INDEX 0:=`),
            // rather than the old full-table scan (`INDEX 0:` with no `=` constraint).
            let plan: Vec<String> = conn
                .prepare("EXPLAIN QUERY PLAN DELETE FROM memory_fts WHERE rowid = ?1")
                .expect("prepare explain")
                .query_map(params![1i64], |r| r.get::<_, String>(3))
                .expect("query explain")
                .flatten()
                .collect();
            let joined = plan.join(" | ");
            assert!(
                joined.contains("VIRTUAL TABLE INDEX 0:=")
                    || joined.contains("INTEGER PRIMARY KEY")
                    || joined.contains("rowid=?"),
                "expected FTS5 rowid equality seek, got: {joined}"
            );
        }

        // Clearing unpinned snapshots must remove both memory_fts and fts_item_map entries.
        store.clear_all_unpinned();
        assert!(store.search_memory("alpha", None, None, None, 10).is_empty());
        {
            let conn = store.db.lock();
            let map_count: i64 = conn
                .query_row("SELECT COUNT(*) FROM fts_item_map", [], |r| r.get(0))
                .expect("count map after clear");
            let fts_count: i64 = conn
                .query_row("SELECT COUNT(*) FROM memory_fts", [], |r| r.get(0))
                .expect("count fts after clear");
            assert_eq!(map_count, 0);
            assert_eq!(fts_count, 0);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn search_memory_uses_fts5_native_rank_index_without_temp_btree() {
        let dir = std::env::temp_dir().join(format!("hud-fts-rank-{}", Uuid::new_v4()));
        let store = ContextStore::new(50, 50, dir.join("latest.json"));
        let t0 = Utc::now() - chrono::Duration::seconds(60);
        let t1 = Utc::now() - chrono::Duration::seconds(30);

        let older = sample_snap("Browser", "Alpha Notes", "release checklist alpha", t0);
        let newer = sample_snap("Browser", "Alpha Notes", "release checklist alpha", t1);
        let newer_id = newer.id.to_string();
        let older_id = older.id.to_string();
        store.push_snapshot(older);
        store.push_snapshot(newer);

        {
            let conn = store.db.lock();
            let explain_sql = format!("EXPLAIN QUERY PLAN {SEARCH_MEMORY_FTS_SQL}");
            let plan: Vec<String> = conn
                .prepare(&explain_sql)
                .expect("prepare explain")
                .query_map(
                    params![
                        "\"alpha\"",
                        0i64,
                        i64::MAX,
                        Option::<&str>::None,
                        Option::<&str>::None,
                        Option::<&str>::None,
                        20i64
                    ],
                    |r| r.get::<_, String>(3),
                )
                .expect("query explain")
                .flatten()
                .collect();
            let joined = plan.join(" | ");
            assert!(
                !joined.contains("USE TEMP B-TREE FOR ORDER BY"),
                "search_memory should use FTS5 native rank ordering without temp B-tree sort: {joined}"
            );
            assert!(
                joined.contains("VIRTUAL TABLE INDEX 32:"),
                "expected FTS5 native rank index (INDEX 32), got: {joined}"
            );
        }

        let hits = store.search_memory("alpha", None, None, None, 10);
        assert_eq!(hits.len(), 2);
        assert_eq!(
            hits[0].id, newer_id,
            "equal-BM25 ties should sort newest-first"
        );
        assert_eq!(hits[1].id, older_id);
        assert!(hits[0].snippet.to_lowercase().contains("alpha"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn clear_all_unpinned_removes_latest_jpg_and_latest_json() {
        let dir = std::env::temp_dir().join(format!("hud-clear-files-{}", Uuid::new_v4()));
        let frames_dir = dir.join("frames");
        let latest_json = dir.join("latest.json");
        let store = ContextStore::open_persistent(
            dir.join("memory.db"),
            frames_dir.clone(),
            latest_json.clone(),
        )
        .expect("init persistent store");

        let snap_jpg = frames_dir.join("snap-1.jpg");
        let latest_jpg = frames_dir.join("latest.jpg");
        std::fs::write(&snap_jpg, b"fakejpeg").unwrap();
        std::fs::write(&latest_jpg, b"fakejpeg").unwrap();

        let mut snap = sample_snap("Chrome", "Secrets", "sensitive page", Utc::now());
        snap.screenshot_path = Some(snap_jpg.to_string_lossy().to_string());
        store.push_snapshot(snap);
        assert!(latest_json.exists());

        store.clear_all_unpinned();
        assert!(!snap_jpg.exists(), "unpinned snap jpeg must be deleted");
        assert!(!latest_jpg.exists(), "latest.jpg hardlink/copy must be deleted");
        assert!(!latest_json.exists(), "latest.json must be removed when no pinned snaps remain");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_removes_latest_jpg_and_latest_json_on_expiry_and_unpin_session_releases_rows() {
        let dir = std::env::temp_dir().join(format!("hud-prune-unpin-{}", Uuid::new_v4()));
        let frames_dir = dir.join("frames");
        let latest_json = dir.join("latest.json");
        let store = ContextStore::open_persistent(
            dir.join("memory.db"),
            frames_dir.clone(),
            latest_json.clone(),
        )
        .expect("init persistent store");

        // 1. Expired latest snapshot: prune must unlink frames/latest.jpg and remove latest.json.
        let old_ts = Utc::now() - chrono::Duration::hours(48);
        let old_jpg = frames_dir.join("snap-old.jpg");
        let latest_jpg = frames_dir.join("latest.jpg");
        std::fs::write(&old_jpg, b"oldjpeg").unwrap();
        std::fs::write(&latest_jpg, b"oldjpeg").unwrap();
        let mut old_snap = sample_snap("Chrome", "Expired", "old secret", old_ts);
        old_snap.screenshot_path = Some(old_jpg.to_string_lossy().to_string());
        store.push_snapshot(old_snap);
        assert!(latest_json.exists());

        let rep = store.prune(24, 500);
        assert_eq!(rep.deleted_snapshots, 1);
        assert!(!old_jpg.exists());
        assert!(!latest_jpg.exists(), "prune must remove stale frames/latest.jpg");
        assert!(!latest_json.exists(), "prune must remove stale latest.json");

        // 2. Pinned session rows survive clear_all_unpinned until unpin_session is called.
        let session = store.start_pinned_session(Some("Demo".into()));
        store.push_snapshot(sample_snap("VS Code", "main.rs", "pinned code", Utc::now()));
        let _ = store.stop_pinned_session();
        store.clear_all_unpinned();
        assert_eq!(
            store.list_snapshots(10).len(),
            1,
            "pinned row survives while pinned"
        );

        store.unpin_session(&session.0);
        store.clear_all_unpinned();
        assert_eq!(
            store.list_snapshots(10).len(),
            0,
            "unpinned session rows must be clearable after export"
        );

        // 3. Prune unlinks frames/latest.jpg when newest frame-bearing snapshot is expired
        // even if a newer frame-less (redacted) snapshot sits ahead of it.
        let exp_jpg = frames_dir.join("snap-behind-redacted.jpg");
        std::fs::write(&exp_jpg, b"secretframe").unwrap();
        std::fs::write(&latest_jpg, b"secretframe").unwrap();
        let mut exp_snap = sample_snap("Chrome", "Old", "old text", old_ts);
        exp_snap.screenshot_path = Some(exp_jpg.to_string_lossy().to_string());
        store.push_snapshot(exp_snap);
        let mut redacted_snap = sample_snap("1Password", "", "", Utc::now());
        redacted_snap.redacted = true;
        store.push_snapshot(redacted_snap);
        let _ = store.prune(24, 500);
        assert!(
            !latest_jpg.exists(),
            "prune must remove frames/latest.jpg when newest frame-bearing row expires behind redacted row"
        );

        // 4. clear_all_unpinned removes transient snapshots alongside latest.json.
        let transient_snap = dir.join("snap-999.jpg");
        let transient_png = dir.join("latest.png");
        std::fs::write(&transient_snap, b"jpg").unwrap();
        std::fs::write(&transient_png, b"png").unwrap();
        store.clear_all_unpinned();
        assert!(!transient_snap.exists());
        assert!(!transient_png.exists());

        // 5. Reopening persistent store clears orphaned pins left from a prior process crash.
        let _ = store.start_pinned_session(Some("CrashSession".into()));
        store.push_snapshot(sample_snap("VS Code", "crash.rs", "orphaned", Utc::now()));
        drop(store);
        let reopened = ContextStore::open_persistent(
            dir.join("memory.db"),
            frames_dir.clone(),
            latest_json.clone(),
        )
        .expect("reopen persistent store");
        reopened.clear_all_unpinned();
        assert_eq!(
            reopened.list_snapshots(10).len(),
            0,
            "reopening store must clear orphaned pins from previous process lifetimes"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dev_telemetry_tables_track_rates_and_survive_dashcam_clear() {
        use super::super::dev_telemetry::{DevFlagRow, DevFrictionSignalRow, DevUtteranceRow};

        let store = ContextStore::default();
        let now_ms = Utc::now().timestamp_millis();
        let old_ms = now_ms - (120 * 86_400_000);

        for (id, app, git, ts) in [
            ("u1", "Antigravity", "abc1234", now_ms - 5_000),
            ("u2", "Antigravity", "abc1234", now_ms - 4_000),
            ("u3", "Orca", "abc1234", now_ms - 3_000),
            ("u4", "Orca", "def5678", now_ms - 2_000),
            ("u_old", "Antigravity", "old0000", old_ms),
        ] {
            store
                .record_dev_utterance_row(&DevUtteranceRow {
                    id: id.into(),
                    ts_ms: ts,
                    source: "always_on_idle_standby".into(),
                    app_name: app.into(),
                    context_label: None,
                    model: "small.en".into(),
                    raw_transcript: "hello world".into(),
                    typed_text: Some("hello world".into()),
                    final_text: "hello world".into(),
                    vad_threshold: 0.015,
                    raw_rms: Some(0.04),
                    processed_rms: Some(0.038),
                    audio_secs: 2.1,
                    dropped_words: Vec::new(),
                    anomalies: Vec::new(),
                    clip_dir: Some(format!("clips/{id}")),
                    git_head: Some(git.into()),
                })
                .expect("insert dev utterance");
        }

        store
            .record_dev_friction_signal_row(&DevFrictionSignalRow {
                id: "sig1".into(),
                ts_ms: now_ms - 4_500,
                trigger: "auto_missed_submit".into(),
                utterance_id: Some("u1".into()),
                app_name: "Antigravity".into(),
                context_label: Some("repo/main".into()),
                source: Some("always_on_idle_standby".into()),
                typed_text: "hello world".into(),
                typed_chars: 11,
                delay_ms: 2_200,
                backspaces: 0,
                word_deletes: 0,
                undos: 0,
                stt_model: "small.en".into(),
                vad_threshold: 0.015,
                raw_rms: Some(0.04),
                processed_rms: Some(0.038),
                audio_secs: 15.0,
                signal_dir: Some("signals/sig1".into()),
                note: Some("manual Return after standby".into()),
                git_head: Some("abc1234".into()),
                status: "open".into(),
            })
            .expect("insert recent signal");

        store
            .record_dev_friction_signal_row(&DevFrictionSignalRow {
                id: "sig_old".into(),
                ts_ms: old_ms,
                trigger: "auto_heavy_backspace".into(),
                utterance_id: Some("u_old".into()),
                app_name: "Antigravity".into(),
                context_label: None,
                source: Some("live_dictation".into()),
                typed_text: "old mishear".into(),
                typed_chars: 11,
                delay_ms: 1_100,
                backspaces: 6,
                word_deletes: 0,
                undos: 0,
                stt_model: "small.en".into(),
                vad_threshold: 0.015,
                raw_rms: None,
                processed_rms: None,
                audio_secs: 10.0,
                signal_dir: Some("signals/sig_old".into()),
                note: None,
                git_head: Some("old0000".into()),
                status: "open".into(),
            })
            .expect("insert old signal");

        store
            .record_dev_flag_row(&DevFlagRow {
                id: "flag_old".into(),
                ts_ms: old_ms,
                trigger: "hotkey".into(),
                app_name: Some("Antigravity".into()),
                context_label: None,
                card_id: None,
                typed_text: Some("explicit bug".into()),
                corrected_text: None,
                note: Some("real manual flag".into()),
                stt_model: "small.en".into(),
                vad_threshold: 0.015,
                raw_rms: Some(0.05),
                processed_rms: Some(0.05),
                audio_secs: 30.0,
                flag_dir: "flags/flag_old".into(),
                git_head: Some("old0000".into()),
                status: "open".into(),
            })
            .expect("insert explicit flag");

        // Dashcam clear must never delete dev telemetry tables.
        store.clear_all_unpinned();

        // 90-day pruning removes old utterances and implicit signals, never explicit dev_flags.
        let (pruned_u, pruned_s) = store
            .prune_dev_telemetry_older_than(90)
            .expect("prune old dev telemetry");
        assert_eq!(pruned_u, 1);
        assert_eq!(pruned_s, 1);

        let all_summary = store
            .query_dev_friction_analytics(365, 10)
            .expect("query 365-day analytics");
        assert_eq!(all_summary.total_utterances, 4);
        assert_eq!(all_summary.total_signals, 1);
        assert_eq!(all_summary.total_flags, 1, "explicit dev_flags survive pruning");
        assert!((all_summary.overall_friction_rate - 0.25).abs() < 1e-6);

        let agy = all_summary
            .by_app
            .iter()
            .find(|b| b.key == "Antigravity")
            .expect("Antigravity bucket");
        assert_eq!(agy.utterances, 2);
        assert_eq!(agy.missed_submits, 1);
        assert!((agy.friction_rate - 0.5).abs() < 1e-6);

        let commit = all_summary
            .by_commit
            .iter()
            .find(|b| b.key == "abc1234")
            .expect("commit abc1234 bucket");
        assert_eq!(commit.utterances, 3);
        assert_eq!(commit.total_signals, 1);
        assert_eq!(all_summary.recent_signals.len(), 1);
        assert_eq!(all_summary.recent_signals[0].utterance_id.as_deref(), Some("u1"));

        // Table counts, filtered listing, and status triage round-trip cleanly.
        let counts = store.memory_db_table_counts();
        assert_eq!(counts.dev_utterances, 4);
        assert_eq!(counts.dev_friction_signals, 1);
        assert_eq!(counts.dev_flags, 1);

        assert_eq!(
            store
                .list_dev_utterances(Some("Antigravity"), 20)
                .expect("list utterances")
                .len(),
            2
        );
        assert_eq!(
            store
                .list_dev_flags(Some("explicit"), 20)
                .expect("list flags")
                .len(),
            1
        );
        assert!(store
            .update_dev_friction_signal_status("sig1", "promoted")
            .expect("promote sig1"));
        assert!(store
            .update_dev_friction_signal_status("sig1", "bogus")
            .is_err());
        let promoted = store
            .list_dev_friction_signals(Some("promoted"), None, 20)
            .expect("list promoted signals");
        assert_eq!(promoted.len(), 1);
        assert_eq!(promoted[0].id, "sig1");
        assert_eq!(
            store
                .list_dev_friction_signals(Some("open"), None, 20)
                .expect("list open signals")
                .len(),
            0
        );

        // Ignored signals and positive thumbs-up flags must be excluded from friction analytics,
        // and dev_flags must scrub secrets/PII on insert.
        store
            .record_dev_friction_signal_row(&DevFrictionSignalRow {
                id: "sig_ignored".into(),
                ts_ms: now_ms - 1_500,
                trigger: "auto_heavy_backspace".into(),
                utterance_id: Some("u2".into()),
                app_name: "Antigravity".into(),
                context_label: None,
                source: Some("live_dictation".into()),
                typed_text: "false positive".into(),
                typed_chars: 14,
                delay_ms: 900,
                backspaces: 5,
                word_deletes: 0,
                undos: 0,
                stt_model: "small.en".into(),
                vad_threshold: 0.015,
                raw_rms: None,
                processed_rms: None,
                audio_secs: 2.0,
                signal_dir: None,
                note: None,
                git_head: Some("abc1234".into()),
                status: "ignored".into(),
            })
            .expect("insert ignored signal");

        store
            .record_dev_flag_row(&DevFlagRow {
                id: "flag_positive".into(),
                ts_ms: now_ms - 1_200,
                trigger: "card_feedback_good".into(),
                app_name: Some("Antigravity".into()),
                context_label: None,
                card_id: Some("c1".into()),
                typed_text: Some("great transcript".into()),
                corrected_text: None,
                note: Some("[good]".into()),
                stt_model: "small.en".into(),
                vad_threshold: 0.015,
                raw_rms: None,
                processed_rms: None,
                audio_secs: 1.5,
                flag_dir: "flags/flag_positive".into(),
                git_head: Some("abc1234".into()),
                status: "positive".into(),
            })
            .expect("insert positive flag");

        let secret = "sk-proj-1234567890abcdefghijklmnop";
        store
            .record_dev_flag_row(&DevFlagRow {
                id: "flag_secret".into(),
                ts_ms: now_ms - 1_000,
                trigger: "hotkey".into(),
                app_name: Some("Cursor".into()),
                context_label: None,
                card_id: None,
                typed_text: Some(format!("my key is {secret}")),
                corrected_text: Some(format!("fixed key {secret}")),
                note: Some(format!("note with {secret}")),
                stt_model: "small.en".into(),
                vad_threshold: 0.015,
                raw_rms: None,
                processed_rms: None,
                audio_secs: 2.0,
                flag_dir: "flags/flag_secret".into(),
                git_head: Some("abc1234".into()),
                status: "open".into(),
            })
            .expect("insert secret flag");

        let updated_summary = store
            .query_dev_friction_analytics(365, 10)
            .expect("query updated analytics");
        assert_eq!(
            updated_summary.total_signals, 1,
            "ignored friction signals must not inflate total_signals"
        );
        let agy_after = updated_summary
            .by_app
            .iter()
            .find(|b| b.key == "Antigravity")
            .unwrap();
        assert_eq!(agy_after.total_signals, 1);
        assert_eq!(agy_after.heavy_backspaces, 0);
        let commit_after = updated_summary
            .by_commit
            .iter()
            .find(|b| b.key == "abc1234")
            .unwrap();
        assert_eq!(commit_after.total_signals, 1);
        assert_eq!(
            updated_summary.total_flags, 2,
            "positive thumbs-up feedback must not increment total_flags"
        );

        let flags = store
            .list_dev_flags(Some("Cursor"), 10)
            .expect("list Cursor flags");
        assert_eq!(flags.len(), 1);
        assert!(!flags[0].typed_text.as_deref().unwrap_or("").contains(secret));
        assert!(!flags[0].corrected_text.as_deref().unwrap_or("").contains(secret));
        assert!(!flags[0].note.as_deref().unwrap_or("").contains(secret));
        assert!(flags[0]
            .typed_text
            .as_deref()
            .unwrap_or("")
            .contains("[REDACTED_API_KEY]"));
    }

    #[test]
    fn work_episodes_group_helper_hops_split_on_idle_or_project_and_preserve_approved_on_prune() {
        use super::super::work_traces::{
            extract_scrubbed_url_path, extract_url_domain, WorkEventInput, EPISODE_IDLE_GAP_MS,
        };

        assert_eq!(
            extract_url_domain(Some("https://user:secret@github.com:443/org/repo?token=xyz#top")),
            Some("github.com".to_string())
        );
        assert_eq!(
            extract_scrubbed_url_path(Some(
                "https://user:secret@github.com:443/org/repo/pull/673?token=xyz#diff"
            )),
            Some("github.com/org/repo/pull/673".to_string())
        );
        assert_eq!(
            extract_scrubbed_url_path(Some("https://app.example.com/?token=secret123")),
            None
        );
        // Query and fragment delimiters without a trailing `/` must never leak tokens into url_domain.
        assert_eq!(
            extract_url_domain(Some("https://app.example.com?token=secret123")),
            Some("app.example.com".to_string())
        );
        assert_eq!(
            extract_url_domain(Some("https://app.example.com#access_token=abc")),
            Some("app.example.com".to_string())
        );
        assert_eq!(extract_url_domain(Some("not-a-url")), None);

        let store = ContextStore::default();
        let now_ms = Utc::now().timestamp_millis();
        let base_ts = now_ms - 10_000;

        // 1. Start in Antigravity on project `computer-hud`.
        let ep1 = store
            .record_work_event(&WorkEventInput {
                ts_ms: base_ts,
                kind: "app_switch".into(),
                source: "context-switch".into(),
                app_name: "Antigravity".into(),
                window_title: Some("computer-hud".into()),
                context_label: Some("computer-hud / main".into()),
                url: None,
                workspace_project: Some("computer-hud".into()),
                trigger_action: Some("click".into()),
                summary: "Switched to Antigravity · computer-hud".into(),
                ref_table: None,
                ref_id: None,
                metadata: serde_json::json!({}),
            })
            .expect("ep1 switch");

        // 2. Helper hop to Chrome docs (no workspace_project) stays inside ep1 and strips URL query!
        let ep1_chrome = store
            .record_work_event(&WorkEventInput {
                ts_ms: base_ts + 5_000,
                kind: "app_switch".into(),
                source: "context-switch".into(),
                app_name: "Google Chrome".into(),
                window_title: Some("SQLite Docs".into()),
                context_label: None,
                url: Some("https://sqlite.org/fts5.html?secret=123".into()),
                workspace_project: None,
                trigger_action: Some("app_switch".into()),
                summary: "Switched to Chrome".into(),
                ref_table: None,
                ref_id: None,
                metadata: serde_json::json!({}),
            })
            .expect("ep1 chrome");
        assert_eq!(ep1, ep1_chrome, "helper browser hop should stay in same episode");

        // 3. Dictation + friction signal stay in ep1.
        let ep1_dict = store
            .record_work_event(&WorkEventInput {
                ts_ms: base_ts + 8_000,
                kind: "dictation".into(),
                source: "live-dictation".into(),
                app_name: "Antigravity".into(),
                window_title: Some("computer-hud".into()),
                context_label: Some("computer-hud / main".into()),
                url: None,
                workspace_project: Some("computer-hud".into()),
                trigger_action: None,
                summary: "Add work_episodes table to memory.db".into(),
                ref_table: Some("dev_utterances".into()),
                ref_id: Some("utt-1".into()),
                metadata: serde_json::json!({}),
            })
            .expect("ep1 dictation");
        assert_eq!(ep1, ep1_dict);

        // 4. Switching cleanly to another project starts ep2.
        let ep2 = store
            .record_work_event(&WorkEventInput {
                ts_ms: base_ts + 12_000,
                kind: "dictation".into(),
                source: "live-dictation".into(),
                app_name: "Orca".into(),
                window_title: Some("other-repo".into()),
                context_label: Some("other-repo / feat".into()),
                url: None,
                workspace_project: Some("other-repo".into()),
                trigger_action: None,
                summary: "Fix billing endpoint".into(),
                ref_table: None,
                ref_id: None,
                metadata: serde_json::json!({}),
            })
            .expect("ep2 project switch");
        assert_ne!(ep1, ep2, "distinct workspace project must open a new episode");

        // 5. Idle gap > 5m on same project opens ep3.
        let ep3 = store
            .record_work_event(&WorkEventInput {
                ts_ms: base_ts + 12_000 + EPISODE_IDLE_GAP_MS + 5_000,
                kind: "ask".into(),
                source: "ask-hud".into(),
                app_name: "Orca".into(),
                window_title: Some("other-repo".into()),
                context_label: Some("other-repo / feat".into()),
                url: None,
                workspace_project: Some("other-repo".into()),
                trigger_action: None,
                summary: "Summarize my diff".into(),
                ref_table: None,
                ref_id: None,
                metadata: serde_json::json!({}),
            })
            .expect("ep3 idle gap");
        assert_ne!(ep2, ep3, "idle gap > 5m must open a new episode");

        let detail = store
            .get_work_episode_detail(&ep1)
            .expect("query ep1 detail")
            .expect("ep1 exists");
        assert_eq!(detail.episode.event_count, 3);
        assert_eq!(detail.episode.dictation_count, 1);
        assert_eq!(detail.episode.apps, vec!["Antigravity", "Google Chrome"]);
        assert_eq!(detail.events[1].url_domain.as_deref(), Some("sqlite.org"));
        assert_eq!(
            detail.events[1].url_path.as_deref(),
            Some("sqlite.org/fts5.html")
        );

        // Persisted attention_events roundtrip
        let att_entry = shared_types::AttentionHistoryEntry {
            ts: Utc::now(),
            action: "enqueued".into(),
            item_id: "att-item-1".into(),
            dedupe_key: "orca:term-1".into(),
            source_label: "Orca".into(),
            priority: shared_types::AttentionPriority::Blocked,
            reason: "Asking a question".into(),
            title: "PR #673".into(),
            preview: "Want me to run the smoke check?".into(),
            detail: None,
        };
        assert_eq!(store.record_attention_events(&[att_entry]).unwrap(), 1);
        let persisted = store.list_attention_events(10).unwrap();
        assert_eq!(persisted.len(), 1);
        assert_eq!(persisted[0].action, "enqueued");
        assert_eq!(
            persisted[0].priority,
            shared_types::AttentionPriority::Blocked
        );

        // Approve ep1 for training/workflow mining and verify status filter + pruning protection.
        assert!(store
            .update_work_episode_share_state(&ep1, "approved", Some("usr_test1234"))
            .expect("approve ep1"));
        assert!(store
            .update_work_episode_share_state(&ep1, "bad_state", None)
            .is_err());
        let approved = store
            .list_work_episodes(Some("approved"), None, 20)
            .expect("list approved");
        assert_eq!(approved.len(), 1);
        assert_eq!(approved[0].id, ep1);
        assert_eq!(approved[0].user_id.as_deref(), Some("usr_test1234"));

        let counts = store.memory_db_table_counts();
        assert_eq!(counts.work_episodes, 3);
        assert_eq!(counts.work_events, 5);
    }

    #[test]
    fn approved_trace_export_scrubs_secrets_emails_paths_and_stamps_user_id() {
        use super::super::trace_export::TraceExportOptions;
        use super::super::work_traces::WorkEventInput;

        let dir = std::env::temp_dir().join(format!("computer-hud-trace-export-{}", Uuid::new_v4()));
        let store = ContextStore::default();
        let now_ms = Utc::now().timestamp_millis();

        let ep_id = store
            .record_work_event(&WorkEventInput {
                ts_ms: now_ms,
                kind: "dictation".into(),
                source: "live-dictation".into(),
                app_name: "Cursor".into(),
                window_title: Some("/Users/alice/mycode/secret-app — server.rs".into()),
                context_label: Some("alice@example.com · main".into()),
                url: Some("https://github.com/org/repo?token=supersecret".into()),
                workspace_project: Some("secret-app".into()),
                trigger_action: Some("live-dictation".into()),
                summary: "Email bob@company.io key sk-proj-1234567890abcdefghijklmnop on 10.20.30.40 at /Users/alice/env".into(),
                ref_table: None,
                ref_id: None,
                metadata: serde_json::json!({ "note": "contact carol@corp.org" }),
            })
            .expect("record dictation");

        // Unapproved episodes are not included in export preview or bundle.
        let consent = shared_types::ConsentStamp {
            policy_version: shared_types::CLOUD_CONSENT_POLICY_VERSION.to_string(),
            consented_purposes: vec![shared_types::CloudConsentPurpose::CloudSync],
            consented_at: Some("2026-12-30T18:05:00Z".to_string()),
        };
        let opts = TraceExportOptions {
            include_dictation_text: true,
            scrub_pii_and_paths: true,
            consent: consent.clone(),
        };
        let empty_preview = store
            .preview_approved_trace_export(Some("usr_abcdef1234567890"), true, &opts)
            .expect("empty preview");
        assert_eq!(empty_preview.approved_episode_count, 0);

        store
            .update_work_episode_share_state(&ep_id, "approved", Some("usr_abcdef1234567890"))
            .expect("approve");

        let preview = store
            .preview_approved_trace_export(Some("usr_abcdef1234567890"), true, &opts)
            .expect("preview");
        assert_eq!(preview.approved_episode_count, 1);
        assert_eq!(preview.total_event_count, 1);
        assert!(preview.redaction_count >= 5);
        assert!(!preview.redaction_samples.is_empty());
        assert_eq!(preview.consent, consent);

        // Missing user_id is rejected even if approved episodes exist.
        let exports_root = dir.join("trace-exports");
        assert!(store
            .export_approved_work_traces(&exports_root, "   ", "google", &opts)
            .is_err());

        // Missing consented purpose or consentedAt is strictly rejected even with valid user_id.
        assert!(store
            .export_approved_work_traces(
                &exports_root,
                "usr_abcdef1234567890",
                "google",
                &TraceExportOptions::default(),
            )
            .is_err());

        let result = store
            .export_approved_work_traces(&exports_root, "usr_abcdef1234567890", "google", &opts)
            .expect("export bundle");
        assert_eq!(result.manifest.schema_version, crate::TRACE_EXPORT_SCHEMA_VERSION);
        assert_eq!(result.manifest.user_id, "usr_abcdef1234567890");
        assert_eq!(result.manifest.auth_provider, "google");
        assert_eq!(result.manifest.consent, consent);
        assert!(result.manifest.biometric_voiceprints_excluded);
        assert_eq!(
            result.manifest.excluded_local_only_files,
            vec!["voiceprints.json".to_string()]
        );
        assert_eq!(result.manifest.episode_count, 1);
        assert_eq!(result.manifest.event_count, 1);
        assert_eq!(result.manifest.episodes_jsonl_sha256.len(), 64);

        let jsonl = std::fs::read_to_string(&result.jsonl_path).expect("read jsonl");
        assert!(jsonl.contains("\"userId\":\"usr_abcdef1234567890\""));
        assert!(jsonl.contains("\"policyVersion\":\"2026-12-30\""));
        assert!(jsonl.contains("\"consentedPurposes\":[\"cloudSync\"]"));
        assert!(jsonl.contains("\"consentedAt\":\"2026-12-30T18:05:00Z\""));
        // Sync-only consent must never stamp modelTraining or productAnalytics.
        assert!(!jsonl.contains("modelTraining"));
        assert!(!jsonl.contains("productAnalytics"));
        assert!(!jsonl.contains("alice@example.com"));
        assert!(!jsonl.contains("bob@company.io"));
        assert!(!jsonl.contains("carol@corp.org"));
        assert!(!jsonl.contains("/Users/alice"));
        assert!(!jsonl.contains("sk-proj-1234567890"));
        assert!(!jsonl.contains("10.20.30.40"));
        assert!(jsonl.contains("[REDACTED_EMAIL]"));
        assert!(jsonl.contains("[REDACTED_API_KEY]"));
        assert!(jsonl.contains("[REDACTED_IP]"));
        assert!(jsonl.contains("~/mycode/secret-app"));

        // Structure-only mode omits spoken text completely.
        let struct_preview = store
            .preview_approved_trace_export(
                Some("usr_abcdef1234567890"),
                true,
                &TraceExportOptions {
                    include_dictation_text: false,
                    scrub_pii_and_paths: true,
                    consent: consent.clone(),
                },
            )
            .expect("structure-only preview");
        let sample = struct_preview.sample_jsonl_line.expect("sample line");
        assert!(sample.contains("[TEXT_OMITTED]"));
        assert!(!sample.contains("Email"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn clean_screen_excerpt_strips_boilerplate_headers_and_truncates_cleanly() {
        let raw = "Active App: Orca — computer-hud\nURL: https://example.com\n\n--- Accessibility Text ---\nBuild failed in server.rs:42\n\n--- OCR Text ---\nerror[E0308]: mismatched types\n";
        let excerpt = clean_screen_excerpt(raw, 220);
        assert!(!excerpt.contains("Active App:"));
        assert!(!excerpt.contains("--- OCR Text ---"));
        assert!(!excerpt.contains("--- Accessibility Text ---"));
        assert!(excerpt.contains("Build failed in server.rs:42"));
        assert!(excerpt.contains("error[E0308]: mismatched types"));

        let short = clean_screen_excerpt(raw, 20);
        assert!(short.ends_with('…'));
        assert!(short.chars().count() <= 21);
    }

    #[test]
    fn get_timeline_filtered_pushes_app_and_domain_filters_into_sql() {
        let store = ContextStore::default();
        let now = Utc::now();

        // Insert 1 older target snapshot buried behind 120 unrelated snapshots (far past 4x limit=10).
        let mut older = sample_snap(
            "Google Chrome",
            "Linear Issue ENG-77",
            "Bug details",
            now - Duration::minutes(10),
        );
        older.window.url = Some("https://linear.app/acme/issue/ENG-77".to_string());
        store.push_snapshot(older);

        for i in 0..120i64 {
            let snap = sample_snap(
                "Cursor",
                &format!("file_{i}.rs"),
                "code",
                now - Duration::seconds(200 - i),
            );
            store.push_snapshot(snap);
        }

        let by_app = store.get_timeline_filtered(Some(60), None, None, Some("chrome"), None, 5);
        assert_eq!(
            by_app.len(),
            1,
            "SQL app filter must find older matching snapshot past recent noise"
        );
        let by_domain =
            store.get_timeline_filtered(Some(60), None, None, None, Some("linear.app"), 5);
        assert_eq!(
            by_domain.len(),
            1,
            "SQL domain filter must find older matching snapshot past recent noise"
        );
    }

    #[test]
    fn delete_if_inside_frames_dir_rejects_traversal_and_symlinks() {
        let dir = std::env::temp_dir().join(format!("hud-frames-guard-{}", Uuid::new_v4()));
        let outside = std::env::temp_dir().join(format!("hud-frames-out-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        let store = ContextStore::new(4, 4, dir.join("latest.json"));
        let frames_dir = store.frames_dir().to_path_buf();
        std::fs::create_dir_all(&frames_dir).unwrap();

        let inside_file = frames_dir.join("ok.jpg");
        let outside_file = outside.join("victim.jpg");
        std::fs::write(&inside_file, b"ok").unwrap();
        std::fs::write(&outside_file, b"keep").unwrap();

        // Reject `..` traversal path even if lexical prefix looks like frames_dir.
        let traversal = format!("{}/../outside.jpg", frames_dir.display());
        assert!(!store.delete_if_inside_frames_dir(&traversal));

        #[cfg(unix)]
        {
            let link = frames_dir.join("evil-link.jpg");
            std::os::unix::fs::symlink(&outside_file, &link).unwrap();
            assert!(!store.delete_if_inside_frames_dir(link.to_str().unwrap()));
            assert!(outside_file.exists(), "symlink target outside frames_dir must remain");
        }

        // Legitimate file inside frames_dir is deleted.
        assert!(store.delete_if_inside_frames_dir(inside_file.to_str().unwrap()));
        assert!(!inside_file.exists());

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&outside);
    }

    #[test]
    fn trace_export_scrubs_workspace_project_omits_friction_flag_text_and_sets_private_perms() {
        let dir = std::env::temp_dir().join(format!("hud-trace-sec-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = ContextStore::new(4, 4, dir.join("latest.json"));

        let ep_id = store
            .record_work_event(&crate::WorkEventInput {
                ts_ms: 1_700_000_000_000,
                kind: "friction".to_string(),
                source: "dev".to_string(),
                app_name: "Cursor".to_string(),
                window_title: Some("secret.rs".to_string()),
                context_label: None,
                url: None,
                workspace_project: Some("/Users/alice/private-repo".to_string()),
                trigger_action: None,
                summary: "Spoken secret draft text".to_string(),
                ref_table: None,
                ref_id: None,
                metadata: serde_json::json!({}),
            })
            .expect("record friction event");
        store
            .update_work_episode_share_state(&ep_id, "approved", Some("usr_test123"))
            .expect("approve");

        let exports_root = dir.join("exports");
        let res = store
            .export_approved_work_traces(
                &exports_root,
                "usr_test123",
                "google",
                &crate::TraceExportOptions {
                    include_dictation_text: false,
                    scrub_pii_and_paths: true,
                    consent: shared_types::ConsentStamp {
                        policy_version: shared_types::CLOUD_CONSENT_POLICY_VERSION.to_string(),
                        consented_purposes: vec![
                            shared_types::CloudConsentPurpose::CloudSync,
                            shared_types::CloudConsentPurpose::ProductAnalytics,
                        ],
                        consented_at: Some("2026-12-30T19:00:00Z".to_string()),
                    },
                },
            )
            .expect("export");
        let jsonl = std::fs::read_to_string(&res.jsonl_path).unwrap();
        assert!(!jsonl.contains("/Users/alice"), "workspace_project must be scrubbed");
        assert!(jsonl.contains("~/private-repo"));
        assert!(!jsonl.contains("Spoken secret draft text"), "friction text must be omitted");
        assert!(jsonl.contains("[TEXT_OMITTED]"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = std::fs::metadata(&res.export_dir).unwrap().permissions().mode() & 0o777;
            let jsonl_mode = std::fs::metadata(&res.jsonl_path).unwrap().permissions().mode() & 0o777;
            let manifest_mode = std::fs::metadata(&res.manifest_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700);
            assert_eq!(jsonl_mode, 0o600);
            assert_eq!(manifest_mode, 0o600);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_queries_use_partial_unpinned_frames_index_without_temp_btree() {
        let dir = std::env::temp_dir().join(format!("hud-eqp-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = ContextStore::new(10, 10, dir.join("latest.json"));
        let conn = store.db.lock();

        let explain = |sql: &str| -> String {
            let mut stmt = conn.prepare(&format!("EXPLAIN QUERY PLAN {sql}")).unwrap();
            let details: Vec<String> = stmt
                .query_map([], |r| r.get::<_, String>(3))
                .unwrap()
                .flatten()
                .collect();
            details.join(" | ")
        };

        let sum_plan = explain(
            "SELECT COALESCE(SUM(frame_bytes), 0) FROM snapshots \
             WHERE pinned_session_id IS NULL AND frame_path IS NOT NULL AND frame_bytes > 0",
        );
        let evict_plan = explain(
            "SELECT id, frame_path, frame_bytes FROM snapshots \
             WHERE pinned_session_id IS NULL AND frame_path IS NOT NULL AND frame_bytes > 0 \
             ORDER BY ts_ms ASC, rowid ASC",
        );
        assert!(
            sum_plan.contains("idx_snapshots_unpinned_frames_ts"),
            "SUM query should use partial index, got: {sum_plan}"
        );
        assert!(
            evict_plan.contains("idx_snapshots_unpinned_frames_ts"),
            "eviction query should use partial index, got: {evict_plan}"
        );
        assert!(
            !evict_plan.contains("TEMP B-TREE"),
            "eviction query must stream in index order without temp B-tree sort, got: {evict_plan}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "release performance benchmark"]
    fn bench_sqlite_hot_paths() {
        use std::hint::black_box;
        use std::time::Instant;

        let dir = std::env::temp_dir().join(format!("hud-sql-bench-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = ContextStore::new(40, 400, dir.join("latest.json"));
        let now_ms = Utc::now().timestamp_millis();

        // 1. Seed 3,000 snapshots (~4 KB payload_json each), 5,000 transcripts, 150 approved episodes x 15 events.
        {
            let conn = store.db.lock();
            let big_text = "Observed terminal build output and documentation snippet. ".repeat(65);
            with_immediate_tx(&conn, |tx| {
                let mut snap_stmt = tx.prepare(
                    "INSERT INTO snapshots (
                        id, ts_ms, app_name, bundle_id, window_title, url, context_label, context_key,
                        ax_text, ocr_text, combined_text, image_hash, frame_path, frame_bytes,
                        redacted, redaction_reason, pinned_session_id, payload_json
                    ) VALUES (?1, ?2, 'Cursor', NULL, 'store.rs', NULL, NULL, NULL,
                              NULL, NULL, ?3, 1, ?4, 100000, 0, NULL, NULL, ?5)",
                )?;
                for i in 0..3_000i64 {
                    let id = Uuid::new_v4();
                    let ts = now_ms - (3_000 - i) * 1_000;
                    let fp = format!("/tmp/fake-frame-{i}.jpg");
                    let snap = ContextSnapshot {
                        id,
                        timestamp: millis_to_utc(ts),
                        window: ActiveWindowInfo {
                            app_name: "Cursor".to_string(),
                            window_title: "store.rs".to_string(),
                            ..Default::default()
                        },
                        ax_text: None,
                        ocr_text: None,
                        combined_text: big_text.clone(),
                        image_hash: Some(1),
                        screenshot_path: Some(fp.clone()),
                        screenshot_mime: Some("image/jpeg".to_string()),
                        screenshot_thumb_base64: None,
                        screenshot_width: None,
                        screenshot_height: None,
                        recent_transcripts: Vec::new(),
                        redacted: false,
                        redaction_reason: None,
                        watcher_summary: None,
                    };
                    let json = serde_json::to_string(&snap).unwrap();
                    snap_stmt.execute(params![id.to_string(), ts, &big_text, fp, json])?;
                }

                let mut tr_stmt = tx.prepare(
                    "INSERT INTO transcripts (
                        id, ts_ms, speaker, source, speaker_id, speaker_label, speaker_color,
                        text, pinned_session_id, payload_json
                    ) VALUES (?1, ?2, ?3, '\"systemAudio\"', NULL, ?4, NULL, ?5, NULL, ?6)",
                )?;
                for i in 0..5_000i64 {
                    let id = Uuid::new_v4();
                    let ts = now_ms - (5_000 - i) * 500;
                    let is_target = i % 50 == 0;
                    let label = if is_target {
                        Some("Alice Chen".to_string())
                    } else if i % 3 == 0 {
                        Some("Bob".to_string())
                    } else {
                        None
                    };
                    let speaker = if i % 2 == 0 {
                        TranscriptSpeaker::User
                    } else {
                        TranscriptSpeaker::System
                    };
                    let seg = TranscriptSegment {
                        id,
                        timestamp: millis_to_utc(ts),
                        speaker,
                        source: TranscriptSource::SystemAudio,
                        text: format!("Utterance number {i} discussing architecture and benchmarks."),
                        speaker_id: None,
                        speaker_label: label.clone(),
                        speaker_color: None,
                    };
                    let speaker_str = serde_json::to_string(&seg.speaker).unwrap();
                    let json = serde_json::to_string(&seg).unwrap();
                    tr_stmt.execute(params![id.to_string(), ts, speaker_str, label, &seg.text, json])?;
                }
                Ok(())
            })
            .unwrap();
        }

        // Seed 150 approved work episodes x 15 events = 2,250 events.
        for ep_idx in 0..150i64 {
            let base_ts = now_ms - (200 - ep_idx) * 600_000;
            let mut ep_id = String::new();
            for step in 0..15i64 {
                ep_id = store
                    .record_work_event(&crate::WorkEventInput {
                        ts_ms: base_ts + step * 5_000,
                        kind: "dictation".to_string(),
                        source: "live-dictation".to_string(),
                        app_name: "Cursor".to_string(),
                        window_title: Some(format!("file_{step}.rs")),
                        context_label: None,
                        url: None,
                        workspace_project: Some(format!("project-{ep_idx}")),
                        trigger_action: None,
                        summary: format!("Step {step} in episode {ep_idx}"),
                        ref_table: None,
                        ref_id: None,
                        metadata: serde_json::json!({ "step": step }),
                    })
                    .unwrap();
            }
            store
                .update_work_episode_share_state(&ep_id, "approved", Some("usr_bench"))
                .unwrap();
        }

        // --- Benchmark A: get_transcript_window with speaker filter ---
        let old_transcript_scan = |conn: &Connection, lo: i64, hi: i64, wanted: &str, limit: usize| {
            let mut stmt = conn
                .prepare(
                    "SELECT payload_json FROM transcripts
                     WHERE ts_ms >= ?1 AND ts_ms <= ?2
                     ORDER BY ts_ms DESC, rowid DESC",
                )
                .unwrap();
            let rows = stmt
                .query_map(params![lo, hi], |r| r.get::<_, String>(0))
                .unwrap();
            let mut matched = Vec::with_capacity(limit);
            for j in rows.flatten() {
                if let Ok(seg) = serde_json::from_str::<TranscriptSegment>(&j) {
                    if seg.display_speaker().to_ascii_lowercase().contains(wanted) {
                        matched.push(seg);
                        if matched.len() >= limit {
                            break;
                        }
                    }
                }
            }
            matched.reverse();
            matched
        };

        let lo = now_ms - 5_000 * 1_000;
        let hi = now_ms + 60_000;
        let expected_tr = {
            let conn = store.db.lock();
            old_transcript_scan(&conn, lo, hi, "alice", 30)
        };
        let actual_tr = store.get_transcript_window(None, Some(lo), Some(hi), Some("Alice"), 30);
        assert_eq!(expected_tr.len(), 30);
        assert_eq!(
            expected_tr.iter().map(|s| s.id).collect::<Vec<_>>(),
            actual_tr.iter().map(|s| s.id).collect::<Vec<_>>(),
            "speaker-filtered transcript query parity"
        );

        let mut old_tr_ms = Vec::new();
        let mut new_tr_ms = Vec::new();
        for _ in 0..9 {
            let t0 = Instant::now();
            {
                let conn = store.db.lock();
                black_box(old_transcript_scan(&conn, lo, hi, "alice", 30));
            }
            old_tr_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

            let t1 = Instant::now();
            black_box(store.get_transcript_window(None, Some(lo), Some(hi), Some("Alice"), 30));
            new_tr_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
        }
        old_tr_ms.sort_by(|a, b| a.total_cmp(b));
        new_tr_ms.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH get_transcript_window(speaker, 5000 rows): old_median={:.2}ms (p95={:.2}ms) new_median={:.2}ms (p95={:.2}ms) speedup={:.1}x",
            old_tr_ms[4], old_tr_ms[8], new_tr_ms[4], new_tr_ms[8], old_tr_ms[4] / new_tr_ms[4].max(1e-6)
        );

        // --- Benchmark B: trace_export 2N+1 vs 2-query batch ---
        let old_trace_load = |conn: &Connection| -> Vec<crate::memory::work_traces::WorkEpisodeDetail> {
            let eps = crate::memory::work_traces::list_all_approved_work_episodes(conn).unwrap();
            eps.into_iter()
                .filter_map(|ep| crate::memory::work_traces::get_work_episode_detail(conn, &ep.id).unwrap())
                .collect()
        };
        let (old_eps, new_eps) = {
            let conn = store.db.lock();
            (
                old_trace_load(&conn),
                crate::memory::work_traces::load_approved_episode_details(&conn).unwrap(),
            )
        };
        assert_eq!(old_eps.len(), 150);
        assert_eq!(old_eps.len(), new_eps.len());
        for (a, b) in old_eps.iter().zip(new_eps.iter()) {
            assert_eq!(a.episode.id, b.episode.id);
            assert_eq!(
                a.events.iter().map(|e| &e.id).collect::<Vec<_>>(),
                b.events.iter().map(|e| &e.id).collect::<Vec<_>>(),
                "trace_export batch query parity"
            );
        }

        let mut old_ex_ms = Vec::new();
        let mut new_ex_ms = Vec::new();
        for _ in 0..9 {
            let conn = store.db.lock();
            let t0 = Instant::now();
            black_box(old_trace_load(&conn));
            old_ex_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

            let t1 = Instant::now();
            black_box(crate::memory::work_traces::load_approved_episode_details(&conn).unwrap());
            new_ex_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
        }
        old_ex_ms.sort_by(|a, b| a.total_cmp(b));
        new_ex_ms.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH trace_export load (150 eps x 15 events): old_median={:.2}ms (p95={:.2}ms) new_median={:.2}ms (p95={:.2}ms) speedup={:.1}x",
            old_ex_ms[4], old_ex_ms[8], new_ex_ms[4], new_ex_ms[8], old_ex_ms[4] / new_ex_ms[4].max(1e-6)
        );

        // --- Benchmark C: prune disk-budget eviction (select+serde vs streaming cursor+json_set) ---
        let mut old_prune_ms = Vec::new();
        let mut new_prune_ms = Vec::new();
        for _ in 0..7 {
            let conn = store.db.lock();
            // Run inside rolled-back SAVEPOINT so each iteration measures identical 3,000-row eviction of 50 frames.
            conn.execute_batch("SAVEPOINT bench_old;").unwrap();
            let t0 = Instant::now();
            let mut total = 3_000u64 * 100_000;
            let max_b = 2_950u64 * 100_000;
            let candidates: Vec<(String, String, i64, String)> = conn
                .prepare(
                    "SELECT id, frame_path, frame_bytes, payload_json FROM snapshots
                     WHERE pinned_session_id IS NULL AND frame_path IS NOT NULL AND frame_bytes > 0
                     ORDER BY ts_ms ASC, rowid ASC",
                )
                .unwrap()
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
                .unwrap()
                .flatten()
                .collect();
            for (id, _fp, bytes, payload_json) in candidates {
                if total <= max_b {
                    break;
                }
                let mut snap: ContextSnapshot = serde_json::from_str(&payload_json).unwrap();
                snap.screenshot_path = None;
                let new_json = serde_json::to_string(&snap).unwrap();
                conn.execute(
                    "UPDATE snapshots SET frame_path = NULL, frame_bytes = 0, payload_json = ?2 WHERE id = ?1",
                    params![id, new_json],
                )
                .unwrap();
                total = total.saturating_sub(bytes as u64);
            }
            old_prune_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            conn.execute_batch("ROLLBACK TO bench_old; RELEASE bench_old;").unwrap();

            conn.execute_batch("SAVEPOINT bench_new;").unwrap();
            let t1 = Instant::now();
            let mut total2 = 3_000u64 * 100_000;
            let mut to_evict = Vec::new();
            {
                let mut stmt = conn
                    .prepare(
                        "SELECT id, frame_path, frame_bytes FROM snapshots
                         WHERE pinned_session_id IS NULL AND frame_path IS NOT NULL AND frame_bytes > 0
                         ORDER BY ts_ms ASC, rowid ASC",
                    )
                    .unwrap();
                let mut rows = stmt.query([]).unwrap();
                while total2 > max_b {
                    if let Ok(Some(row)) = rows.next() {
                        let id: String = row.get(0).unwrap();
                        let fp: String = row.get(1).unwrap();
                        let bytes: i64 = row.get(2).unwrap();
                        total2 = total2.saturating_sub(bytes as u64);
                        to_evict.push((id, fp));
                    } else {
                        break;
                    }
                }
            }
            let mut upd = conn
                .prepare(
                    "UPDATE snapshots
                     SET frame_path = NULL, frame_bytes = 0,
                         payload_json = json_set(payload_json, '$.screenshotPath', NULL)
                     WHERE id = ?1",
                )
                .unwrap();
            for (id, _) in &to_evict {
                upd.execute(params![id]).unwrap();
            }
            new_prune_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
            // Parity verification on first evicted row
            let check_json: String = conn
                .query_row(
                    "SELECT payload_json FROM snapshots WHERE id = ?1",
                    params![&to_evict[0].0],
                    |r| r.get(0),
                )
                .unwrap();
            let parsed: ContextSnapshot = serde_json::from_str(&check_json).unwrap();
            assert_eq!(parsed.screenshot_path, None);
            assert_eq!(to_evict.len(), 50);
            conn.execute_batch("ROLLBACK TO bench_new; RELEASE bench_new;").unwrap();
        }
        old_prune_ms.sort_by(|a, b| a.total_cmp(b));
        new_prune_ms.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH prune disk-budget eviction (3000 snaps, evict 50): old_median={:.2}ms (p95={:.2}ms) new_median={:.2}ms (p95={:.2}ms) speedup={:.1}x",
            old_prune_ms[3], old_prune_ms[6], new_prune_ms[3], new_prune_ms[6], old_prune_ms[3] / new_prune_ms[3].max(1e-6)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_tiered_expires_old_frames_while_keeping_searchable_text_and_supports_domain_filter() {
        let dir = std::env::temp_dir().join(format!("hud-tiered-prune-{}", Uuid::new_v4()));
        let frames_dir = dir.join("frames");
        std::fs::create_dir_all(&frames_dir).unwrap();
        let store = ContextStore::open_persistent(
            dir.join("memory.db"),
            frames_dir.clone(),
            dir.join("latest.json"),
        )
        .unwrap();

        let aged_frame = frames_dir.join("aged-10h.jpg");
        std::fs::write(&aged_frame, vec![7u8; 4096]).unwrap();

        let mut aged = sample_snap(
            "Chrome",
            "GitHub PR #42",
            "Deployment failed with ECONNRESET",
            Utc::now() - chrono::Duration::hours(10),
        );
        aged.window.url = Some("https://github.com/H-Huang/bugle/pull/42".to_string());
        aged.screenshot_path = Some(aged_frame.to_string_lossy().to_string());
        store.push_snapshot(aged.clone());

        let very_old = sample_snap(
            "Chrome",
            "Ancient Tab",
            "Ancient expired text token",
            Utc::now() - chrono::Duration::days(20),
        );
        store.push_snapshot(very_old);

        // Keep frames 4h, keep text 14d: the 10h-old frame file must be deleted,
        // its text must stay FTS-searchable, and the 20d-old row must be completely evicted.
        let rep = store.prune_tiered(4, 14, 500);
        assert_eq!(rep.deleted_snapshots, 1);
        assert_eq!(rep.deleted_frame_files, 1);
        assert!(!aged_frame.exists(), "aged JPEG frame should be evicted after 4h");

        let surviving = store
            .get_snapshot_by_id(&aged.id.to_string())
            .expect("10h-old snapshot text must survive within 14d text retention");
        assert_eq!(surviving.screenshot_path, None);

        let domain_hits = store.search_memory_filtered(
            "ECONNRESET",
            Some("screen"),
            None,
            None,
            None,
            Some("chrome"),
            Some("github.com"),
            10,
        );
        assert_eq!(domain_hits.len(), 1);
        assert_eq!(domain_hits[0].id, aged.id.to_string());

        let wrong_domain = store.search_memory_filtered(
            "ECONNRESET",
            Some("screen"),
            None,
            None,
            None,
            None,
            Some("gitlab.com"),
            10,
        );
        assert!(wrong_domain.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shortcut_usage_telemetry_ranks_frequency_flags_long_chords_and_prunes() {
        use super::super::dev_telemetry::{count_shortcut_keys, ShortcutUsageEventRow};

        assert_eq!(count_shortcut_keys(""), 0);
        assert_eq!(count_shortcut_keys("Escape"), 1);
        assert_eq!(count_shortcut_keys("Alt+Space"), 2);
        assert_eq!(count_shortcut_keys("Alt+N"), 2);
        assert_eq!(count_shortcut_keys("Alt+S -> A"), 3);
        assert_eq!(count_shortcut_keys("CommandOrControl+Alt+Shift+G"), 4);

        let dir = std::env::temp_dir().join(format!("hud-shortcut-telemetry-{}", Uuid::new_v4()));
        let frames_dir = dir.join("frames");
        std::fs::create_dir_all(&frames_dir).unwrap();
        let store = ContextStore::open_persistent(
            dir.join("memory.db"),
            frames_dir,
            dir.join("latest.json"),
        )
        .expect("open store");
        let now_ms = Utc::now().timestamp_millis();

        // 8x frequent 2-key global Mute (should rank #1, NOT flagged to shorten)
        for i in 0..8 {
            store
                .insert_shortcut_usage_event(&ShortcutUsageEventRow {
                    id: format!("ev-mute-{i}"),
                    ts_ms: now_ms - (i as i64) * 1_000,
                    action_id: "voice_mute_or_ptt".into(),
                    trigger_kind: "global_hotkey".into(),
                    shortcut: "Alt+Space".into(),
                    key_count: count_shortcut_keys("Alt+Space"),
                    app_name: Some("Antigravity".into()),
                })
                .expect("insert mute event");
        }

        // 6x frequent 3-key leader sequence (should rank #2 and BE flagged as high_key_count_candidate)
        for i in 0..6 {
            store
                .insert_shortcut_usage_event(&ShortcutUsageEventRow {
                    id: format!("ev-auto-{i}"),
                    ts_ms: now_ms - (i as i64) * 1_000,
                    action_id: "toggle_auto_next".into(),
                    trigger_kind: "leader_key".into(),
                    shortcut: "Alt+S -> A".into(),
                    key_count: count_shortcut_keys("Alt+S -> A"),
                    app_name: Some("Orca".into()),
                })
                .expect("insert leader event");
        }

        // 1x rare 4-key global Ghost Mode (count < 5, NOT flagged to shorten)
        store
            .insert_shortcut_usage_event(&ShortcutUsageEventRow {
                id: "ev-stealth-0".into(),
                ts_ms: now_ms - 500,
                action_id: "toggle_stealth".into(),
                trigger_kind: "global_hotkey".into(),
                shortcut: "CommandOrControl+Alt+Shift+G".into(),
                key_count: count_shortcut_keys("CommandOrControl+Alt+Shift+G"),
                app_name: Some("Zoom".into()),
            })
            .expect("insert stealth event");

        // 1x aged event (120 days old) that should be excluded from 30d window and pruned at 90d
        store
            .insert_shortcut_usage_event(&ShortcutUsageEventRow {
                id: "ev-aged".into(),
                ts_ms: now_ms - 120 * 86_400_000,
                action_id: "mode_input".into(),
                trigger_kind: "global_hotkey".into(),
                shortcut: "Alt+1".into(),
                key_count: 2,
                app_name: Some("Chrome".into()),
            })
            .expect("insert aged event");

        let counts = store.memory_db_table_counts();
        assert_eq!(counts.shortcut_usage_events, 16);

        let summary = store
            .query_shortcut_usage_analytics(30, 10)
            .expect("query shortcut analytics");
        assert_eq!(summary.total_events, 15);
        assert_eq!(summary.by_action.len(), 3);
        assert_eq!(summary.by_action[0].action_id, "voice_mute_or_ptt");
        assert_eq!(summary.by_action[0].count, 8);
        assert_eq!(summary.by_action[0].key_count, 2);
        assert!(!summary.by_action[0].high_key_count_candidate);

        assert_eq!(summary.by_action[1].action_id, "toggle_auto_next");
        assert_eq!(summary.by_action[1].count, 6);
        assert_eq!(summary.by_action[1].key_count, 3);
        assert!(summary.by_action[1].high_key_count_candidate);

        assert_eq!(summary.by_action[2].action_id, "toggle_stealth");
        assert_eq!(summary.by_action[2].count, 1);
        assert_eq!(summary.by_action[2].key_count, 4);
        assert!(!summary.by_action[2].high_key_count_candidate);

        let filtered = store
            .list_shortcut_usage_events(Some("leader_key"), 20)
            .expect("filter leader events");
        assert_eq!(filtered.len(), 6);

        store
            .prune_dev_telemetry_older_than(90)
            .expect("prune aged telemetry");
        assert_eq!(store.memory_db_table_counts().shortcut_usage_events, 15);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mcp_tool_usage_telemetry_aggregates_frequency_errors_latency_unused_and_prunes() {
        use super::super::dev_telemetry::McpToolEventRow;

        let dir = std::env::temp_dir().join(format!("hud-mcp-telemetry-{}", Uuid::new_v4()));
        let store = ContextStore::open_persistent(
            dir.join("memory.db"),
            dir.join("frames"),
            dir.join("latest.json"),
        )
        .expect("open store");
        let now_ms = Utc::now().timestamp_millis();

        for (i, (dur, bytes, ok, err_code)) in [
            (12.4, 512, true, None),
            (18.2, 1024, true, None),
            (620.0, 2048, true, None),
            (9.5, 256, false, Some(-32602)),
        ]
        .into_iter()
        .enumerate()
        {
            store
                .insert_mcp_tool_event(&McpToolEventRow {
                    id: format!("mcp-ctx-{i}"),
                    ts_ms: now_ms - (i as i64) * 60_000,
                    tool_name: "get_current_context".into(),
                    client_name: Some("antigravity".into()),
                    ok,
                    error_code: err_code,
                    duration_ms: dur,
                    payload_bytes: bytes,
                    git_head: Some("abc1234".into()),
                })
                .expect("insert ctx event");
        }

        store
            .insert_mcp_tool_event(&McpToolEventRow {
                id: "mcp-log-1".into(),
                ts_ms: now_ms - 86_400_000,
                tool_name: "get_recent_runtime_logs".into(),
                client_name: None,
                ok: true,
                error_code: None,
                duration_ms: 4.0,
                payload_bytes: 1500,
                git_head: Some("abc1234".into()),
            })
            .expect("insert log event");

        // Aged event (> 90d) should be excluded from 30d analytics and pruned at 90d.
        store
            .insert_mcp_tool_event(&McpToolEventRow {
                id: "mcp-aged".into(),
                ts_ms: now_ms - 120 * 86_400_000,
                tool_name: "save_clip".into(),
                client_name: Some("cursor".into()),
                ok: true,
                error_code: None,
                duration_ms: 25.0,
                payload_bytes: 400,
                git_head: None,
            })
            .expect("insert aged mcp event");

        assert_eq!(store.memory_db_table_counts().mcp_tool_events, 6);

        let registered = vec![
            "get_current_context".to_string(),
            "get_recent_runtime_logs".to_string(),
            "save_clip".to_string(),
            "capture_screen".to_string(),
        ];
        let summary = store
            .query_mcp_tool_usage_analytics(30, &registered)
            .expect("query mcp analytics");

        assert_eq!(summary.total_calls, 5);
        assert_eq!(summary.error_calls, 1);
        assert_eq!(summary.slow_calls, 1);
        assert_eq!(summary.unique_tools_used, 2);
        assert_eq!(summary.registered_tool_count, 4);
        assert_eq!(
            summary.unused_tools,
            vec!["capture_screen".to_string(), "save_clip".to_string()]
        );

        assert_eq!(summary.by_tool[0].tool_name, "get_current_context");
        assert_eq!(summary.by_tool[0].calls, 4);
        assert_eq!(summary.by_tool[0].error_calls, 1);
        assert_eq!(summary.by_tool[0].slow_calls, 1);
        assert_eq!(summary.by_tool[0].max_ms, 620.0);
        assert_eq!(summary.by_tool[0].max_payload_bytes, 2048);

        assert_eq!(summary.by_client.len(), 2);
        assert_eq!(summary.by_client[0].client_name, "antigravity");
        assert_eq!(summary.by_client[0].calls, 4);
        assert_eq!(summary.by_client[1].client_name, "unknown");
        assert_eq!(summary.by_client[1].calls, 1);
        assert!(!summary.by_day.is_empty());

        let filtered = store
            .list_mcp_tool_events(Some("antigravity"), 20)
            .expect("list filtered mcp events");
        assert_eq!(filtered.len(), 4);

        store
            .prune_dev_telemetry_older_than(90)
            .expect("prune aged mcp events");
        assert_eq!(store.memory_db_table_counts().mcp_tool_events, 5);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn orphan_frame_sweep_deletes_stale_unreferenced_jpegs_and_preserves_referenced_and_fresh() {
        let dir = std::env::temp_dir().join(format!("hud-orphan-sweep-{}", Uuid::new_v4()));
        let frames_dir = dir.join("frames");
        let store = ContextStore::open_persistent(
            dir.join("memory.db"),
            frames_dir.clone(),
            dir.join("latest.json"),
        )
        .expect("open store");

        let keep_path = frames_dir.join("snap-keep.jpg");
        let orphan_path = frames_dir.join("snap-orphan.jpg");
        let latest_path = frames_dir.join("latest.jpg");
        std::fs::write(&keep_path, vec![1u8; 256]).expect("write keep");
        std::fs::write(&orphan_path, vec![2u8; 512]).expect("write orphan");
        std::fs::write(&latest_path, vec![3u8; 128]).expect("write latest");

        let mut referenced = std::collections::HashSet::new();
        referenced.insert("snap-keep.jpg".to_string());

        // With a 60s grace window, a brand-new unreferenced file (in-flight capture) is preserved.
        let (deleted_fresh, freed_fresh) = store.sweep_orphaned_frame_files_with_grace(
            &referenced,
            std::time::Duration::from_secs(60),
        );
        assert_eq!(deleted_fresh, 0);
        assert_eq!(freed_fresh, 0);
        assert!(orphan_path.exists());

        // Once outside the grace window, the orphan is deleted while referenced + latest.jpg survive.
        let (deleted, freed) = store.sweep_orphaned_frame_files_with_grace(
            &referenced,
            std::time::Duration::ZERO,
        );
        assert_eq!(deleted, 1);
        assert_eq!(freed, 512);
        assert!(!orphan_path.exists());
        assert!(keep_path.exists());
        assert!(latest_path.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn storage_tables_and_trace_export_redact_secrets_pii_and_url_domain_ips() {
        use super::super::dev_telemetry::{DevFlagRow, DevFrictionSignalRow, DevUtteranceRow};
        use super::super::trace_export::TraceExportOptions;
        use super::super::work_traces::WorkEventInput;
        use shared_types::{AttentionHistoryEntry, AttentionPriority};

        let dir = std::env::temp_dir().join(format!("hud-redact-store-{}", Uuid::new_v4()));
        let store = ContextStore::open_persistent(
            dir.join("memory.db"),
            dir.join("frames"),
            dir.join("latest.json"),
        )
        .expect("open store");
        let dummy_key = "sk-proj-abcdefghijklmnopqrstuvwxyz123456";
        let now_ms = Utc::now().timestamp_millis();

        // 1. Snapshot metadata scrubbing (context_label, context_key, focused_element_label)
        store.push_snapshot(ContextSnapshot {
            id: Uuid::new_v4(),
            timestamp: Utc::now(),
            window: ActiveWindowInfo {
                app_name: "Orca".into(),
                window_title: format!("Terminal {dummy_key}"),
                url: Some(format!("https://api.example.com/v1?token={dummy_key}")),
                context_label: Some(format!("repo · {dummy_key}")),
                context_key: Some(format!("key:{dummy_key}")),
                focused_element_label: Some(format!("input user@example.com {dummy_key}")),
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
        let snap = store.latest_snapshot().unwrap();
        assert!(!snap.window.window_title.contains(dummy_key));
        assert!(!snap.window.url.as_deref().unwrap_or("").contains(dummy_key));
        assert!(!snap.window.context_label.as_deref().unwrap_or("").contains(dummy_key));
        assert!(!snap.window.context_key.as_deref().unwrap_or("").contains(dummy_key));
        assert!(!snap.window.focused_element_label.as_deref().unwrap_or("").contains(dummy_key));

        // 2. Work events, attention events & trace export (including IPv4 url_domain)
        let ep_id = store
            .record_work_event(&WorkEventInput {
                ts_ms: now_ms,
                kind: "dictation".into(),
                source: "live_dictation".into(),
                app_name: "Orca".into(),
                window_title: Some(format!("Title {dummy_key}")),
                context_label: Some(format!("Ctx {dummy_key}")),
                url: Some("http://192.168.10.42:8080/admin".into()),
                workspace_project: Some(format!("proj-{dummy_key}")),
                trigger_action: None,
                summary: format!("Export {dummy_key} for user@example.com"),
                ref_table: None,
                ref_id: None,
                metadata: serde_json::json!({"nested": {"secret": dummy_key}}),
            })
            .expect("record work event");
        let detail = store.get_work_episode_detail(&ep_id).unwrap().unwrap();
        let ev = &detail.events[0];
        assert!(!ev.summary.contains(dummy_key));
        assert!(!ev.window_title.as_deref().unwrap_or("").contains(dummy_key));
        assert!(!ev.context_label.as_deref().unwrap_or("").contains(dummy_key));
        assert!(!ev.metadata.to_string().contains(dummy_key));

        store
            .update_work_episode_share_state(&ep_id, "approved", Some("usr_test"))
            .unwrap();
        let preview = store
            .preview_approved_trace_export(
                Some("usr_test"),
                true,
                &TraceExportOptions {
                    include_dictation_text: true,
                    scrub_pii_and_paths: true,
                    consent: shared_types::ConsentStamp {
                        policy_version: shared_types::CLOUD_CONSENT_POLICY_VERSION.to_string(),
                        consented_purposes: vec![shared_types::CloudConsentPurpose::ModelTraining],
                        consented_at: Some("2026-12-30T19:00:00Z".to_string()),
                    },
                },
            )
            .unwrap();
        let line = preview.sample_jsonl_line.unwrap();
        assert!(!line.contains("192.168.10.42"), "IPv4 url_domain must be scrubbed: {line}");
        assert!(!line.contains(dummy_key));

        store
            .record_attention_events(&[AttentionHistoryEntry {
                ts: Utc::now(),
                action: "created".into(),
                item_id: "att-1".into(),
                dedupe_key: "k-1".into(),
                source_label: "Orca".into(),
                priority: AttentionPriority::Ready,
                reason: "done".into(),
                title: format!("Attention {dummy_key}"),
                preview: format!("Preview {dummy_key}"),
                detail: Some(format!("Detail user@example.com {dummy_key}")),
            }])
            .unwrap();
        let att = store.list_attention_events(5).unwrap();
        assert!(!att[0].title.contains(dummy_key));
        assert!(!att[0].preview.contains(dummy_key));
        assert!(!att[0].detail.as_deref().unwrap_or("").contains(dummy_key));

        // 3. Dev telemetry tables (utterances, friction signals, flags)
        store
            .record_dev_utterance_row(&DevUtteranceRow {
                id: "utt-1".into(),
                ts_ms: now_ms,
                source: "live_dictation".into(),
                app_name: "Orca".into(),
                context_label: Some(format!("ctx {dummy_key}")),
                model: "whisper".into(),
                raw_transcript: format!("raw {dummy_key}"),
                typed_text: Some(format!("typed {dummy_key}")),
                final_text: format!("final {dummy_key}"),
                vad_threshold: 0.01,
                raw_rms: None,
                processed_rms: None,
                audio_secs: 2.0,
                dropped_words: vec![dummy_key.into()],
                anomalies: vec![],
                clip_dir: None,
                git_head: None,
            })
            .unwrap();
        let utts = store.list_dev_utterances(None, 5).unwrap();
        assert!(!utts[0].raw_transcript.contains(dummy_key));
        assert!(!utts[0].typed_text.as_deref().unwrap_or("").contains(dummy_key));
        assert!(!utts[0].final_text.contains(dummy_key));
        assert!(!utts[0].dropped_words[0].contains(dummy_key));

        store
            .record_dev_friction_signal_row(&DevFrictionSignalRow {
                id: "fric-1".into(),
                ts_ms: now_ms,
                trigger: "auto_heavy_backspace".into(),
                utterance_id: Some("utt-1".into()),
                app_name: "Orca".into(),
                context_label: Some(format!("ctx {dummy_key}")),
                source: Some("live_dictation".into()),
                typed_text: format!("typed {dummy_key}"),
                typed_chars: 40,
                delay_ms: 500,
                backspaces: 10,
                word_deletes: 0,
                undos: 0,
                stt_model: "whisper".into(),
                vad_threshold: 0.01,
                raw_rms: None,
                processed_rms: None,
                audio_secs: 2.0,
                signal_dir: None,
                note: Some(format!("note {dummy_key}")),
                git_head: None,
                status: "open".into(),
            })
            .unwrap();
        let frics = store.list_dev_friction_signals(None, None, 5).unwrap();
        assert!(!frics[0].typed_text.contains(dummy_key));
        assert!(!frics[0].note.as_deref().unwrap_or("").contains(dummy_key));

        store
            .record_dev_flag_row(&DevFlagRow {
                id: "flag-1".into(),
                ts_ms: now_ms,
                trigger: "hotkey".into(),
                app_name: Some("Orca".into()),
                context_label: Some(format!("ctx {dummy_key}")),
                card_id: None,
                typed_text: Some(format!("typed {dummy_key}")),
                corrected_text: Some(format!("fixed {dummy_key}")),
                note: Some(format!("note {dummy_key}")),
                stt_model: "whisper".into(),
                vad_threshold: 0.01,
                raw_rms: None,
                processed_rms: None,
                audio_secs: 2.0,
                flag_dir: "/tmp/flag".into(),
                git_head: None,
                status: "open".into(),
            })
            .unwrap();
        let flags = store.list_dev_flags(None, 5).unwrap();
        assert!(!flags[0].typed_text.as_deref().unwrap_or("").contains(dummy_key));
        assert!(!flags[0].corrected_text.as_deref().unwrap_or("").contains(dummy_key));
        assert!(!flags[0].note.as_deref().unwrap_or("").contains(dummy_key));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn attention_queue_items_roundtrip_filters_expired_redacts_display_and_clears() {
        let dir = std::env::temp_dir().join(format!("bugle-att-queue-{}", Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("memory.db");
        let store = ContextStore::open_persistent(
            db_path.clone(),
            dir.join("frames"),
            dir.join("latest.json"),
        )
        .expect("open persistent store");
        let now = Utc::now();
        let dummy_key = "sk-proj-abcdefghijklmnopqrstuvwxyz123456";

        let live = shared_types::AttentionItem {
            id: "item-live".into(),
            dedupe_key: "orca:term_alpha".into(),
            source_id: "orca".into(),
            source_label: "Orca".into(),
            title: format!("Review {dummy_key}"),
            subtitle: Some("acme · main".into()),
            reason: "Asking a question".into(),
            preview: format!("Token {dummy_key} ssn 123-45-6789"),
            priority: shared_types::AttentionPriority::Blocked,
            focus_target: shared_types::AttentionFocusTarget::AdapterTarget {
                adapter_id: "orca".into(),
                payload: serde_json::json!({
                    "handle": "term_alpha",
                    "worktreeId": "/Users/dev/orca/workspaces/acme/main",
                    "canCliFocus": true
                }),
            },
            auto_resolve: Some(shared_types::AttentionAutoResolve {
                context_key_prefix: Some("orca:/Users/dev/orca/workspaces/acme/main".into()),
                ..Default::default()
            }),
            created_at: now - chrono::Duration::seconds(20),
            updated_at: now,
            snoozed_until: Some(now + chrono::Duration::seconds(300)),
            expires_at: Some(now + chrono::Duration::seconds(3600)),
        };

        let mut expired = live.clone();
        expired.id = "item-expired".into();
        expired.dedupe_key = "orca:term_old".into();
        expired.expires_at = Some(now - chrono::Duration::seconds(10));

        assert_eq!(
            store
                .replace_attention_queue_items(&[live.clone(), expired])
                .unwrap(),
            2
        );

        // Re-open the DB from disk to verify real SQLite persistence across restarts.
        drop(store);
        let reopened = ContextStore::open_persistent(
            db_path,
            dir.join("frames"),
            dir.join("latest.json"),
        )
        .expect("reopen persistent store");
        let loaded = reopened.load_attention_queue_items(now).unwrap();
        assert_eq!(loaded.len(), 1, "expired row must not be loaded");
        assert_eq!(loaded[0].id, "item-live");
        assert_eq!(loaded[0].dedupe_key, "orca:term_alpha");
        assert!(loaded[0].snoozed_until.is_some());
        assert_eq!(loaded[0].focus_target, live.focus_target);
        assert!(!loaded[0].title.contains(dummy_key));
        assert!(!loaded[0].preview.contains(dummy_key));
        assert!(!loaded[0].preview.contains("123-45-6789"));

        // Replacing with an empty queue clears all rows.
        assert_eq!(reopened.replace_attention_queue_items(&[]).unwrap(), 0);
        assert!(reopened.load_attention_queue_items(now).unwrap().is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
