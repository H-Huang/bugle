use crate::memory::store::ContextStore;
use anyhow::Result;
use chrono::{DateTime, Local, Utc};
use shared_types::{ContextSnapshot, SavedDashcamClip, TranscriptSegment};
use std::path::{Path, PathBuf};
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct ExportClipOptions {
    pub title: Option<String>,
    pub kind: String, // "retroactive" | "session"
    pub base_dir: PathBuf,
    pub flagged_excerpts: Vec<String>,
}

pub fn default_clips_dir(custom_dir: Option<&str>) -> PathBuf {
    if let Some(dir) = custom_dir.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(dir);
    }
    dirs::document_dir()
        .or_else(dirs::home_dir)
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::CLIPS_FOLDER_NAME)
        .join("Clips")
}

/// Exports the last `last_minutes` from the Dashcam ring buffer into a permanent clip folder
/// containing `timeline.md`, `manifest.json`, and copied keyframes in `frames/`.
pub fn export_retroactive_clip(
    store: &ContextStore,
    last_minutes: u64,
    opts: ExportClipOptions,
) -> Result<SavedDashcamClip> {
    let ended_at = Utc::now();
    let clamped_mins = last_minutes.clamp(1, 24 * 60);
    let started_at = ended_at - chrono::Duration::minutes(clamped_mins as i64);
    let snaps = store.get_snapshots_in_range(
        started_at.timestamp_millis(),
        ended_at.timestamp_millis(),
        500,
    );
    let transcripts = store.get_transcript_window(
        None,
        Some(started_at.timestamp_millis()),
        Some(ended_at.timestamp_millis()),
        None,
        1000,
    );
    let title = opts
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("Dashcam Last {clamped_mins}m"));
    write_clip_bundle(
        store,
        &title,
        &opts.kind,
        started_at,
        ended_at,
        &snaps,
        &transcripts,
        &opts.flagged_excerpts,
        &opts.base_dir,
    )
}

/// Exports all items pinned under `session_id` into a permanent clip folder.
pub fn export_pinned_session_clip(
    store: &ContextStore,
    session_id: &str,
    title: &str,
    started_at: DateTime<Utc>,
    opts: ExportClipOptions,
) -> Result<SavedDashcamClip> {
    let ended_at = Utc::now();
    let (snaps, transcripts) = store.get_session_items(session_id);
    write_clip_bundle(
        store,
        title,
        "session",
        started_at,
        ended_at,
        &snaps,
        &transcripts,
        &opts.flagged_excerpts,
        &opts.base_dir,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_clip_bundle(
    store: &ContextStore,
    title: &str,
    kind: &str,
    started_at: DateTime<Utc>,
    ended_at: DateTime<Utc>,
    snapshots: &[ContextSnapshot],
    transcripts: &[TranscriptSegment],
    flagged_excerpts: &[String],
    base_dir: &Path,
) -> Result<SavedDashcamClip> {
    std::fs::create_dir_all(base_dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(base_dir, std::fs::Permissions::from_mode(0o700));
    }
    let local_stamp = ended_at.with_timezone(&Local).format("%Y-%m-%d_%H-%M-%S");
    let slug = sanitize_slug(title);
    let base_name = format!("{local_stamp}_{slug}");
    let mut folder_path = base_dir.join(&base_name);
    if folder_path.exists() {
        let short_id = &Uuid::new_v4().simple().to_string()[..6];
        folder_path = base_dir.join(format!("{base_name}_{short_id}"));
    }
    let frames_out = folder_path.join("frames");
    std::fs::create_dir_all(&frames_out)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&folder_path, std::fs::Permissions::from_mode(0o700));
        let _ = std::fs::set_permissions(&frames_out, std::fs::Permissions::from_mode(0o700));
    }

    // Copy non-redacted keyframes into `frames/` so saved clips survive ring-buffer pruning.
    let mut frame_rel_by_snap_id: std::collections::HashMap<Uuid, String> =
        std::collections::HashMap::new();
    let mut frame_count = 0usize;
    for snap in snapshots {
        if snap.redacted {
            continue;
        }
        if let Some(src_str) = snap.screenshot_path.as_deref() {
            let src = Path::new(src_str);
            if src.is_file() {
                let ext = src
                    .extension()
                    .and_then(|e| e.to_str())
                    .filter(|e| !e.is_empty())
                    .unwrap_or("jpg");
                frame_count += 1;
                let rel = format!("frames/{:03}.{}", frame_count, ext);
                let dst = folder_path.join(&rel);
                if std::fs::copy(src, &dst).is_ok() {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        let _ =
                            std::fs::set_permissions(&dst, std::fs::Permissions::from_mode(0o600));
                    }
                    frame_rel_by_snap_id.insert(snap.id, rel);
                } else {
                    frame_count -= 1;
                }
            }
        }
    }

    // Build chronological interleaved Markdown timeline
    let mut md = String::new();
    md.push_str(&format!("# {title}\n\n"));
    md.push_str(&format!(
        "- **Type:** {}\n- **Window:** {} → {}\n- **Captured:** {} screen snapshots ({} keyframes), {} transcript turns\n\n",
        kind,
        started_at.with_timezone(&Local).format("%Y-%m-%d %H:%M:%S"),
        ended_at.with_timezone(&Local).format("%H:%M:%S"),
        snapshots.len(),
        frame_count,
        transcripts.len()
    ));

    if !flagged_excerpts.is_empty() {
        md.push_str("## Flagged Highlights\n\n");
        for item in flagged_excerpts {
            let clean = shared_types::redact::redact_secrets_and_pii(item.trim());
            md.push_str(&format!("- {clean}\n"));
        }
        md.push('\n');
    }

    enum EventRef<'a> {
        Snap(&'a ContextSnapshot),
        Turn(&'a TranscriptSegment),
    }

    let mut events: Vec<(i64, EventRef<'_>)> = Vec::with_capacity(snapshots.len() + transcripts.len());
    for s in snapshots {
        events.push((s.timestamp.timestamp_millis(), EventRef::Snap(s)));
    }
    for t in transcripts {
        events.push((t.timestamp.timestamp_millis(), EventRef::Turn(t)));
    }
    events.sort_by_key(|(ts, _)| *ts);

    md.push_str("## Timeline\n\n");
    if events.is_empty() {
        md.push_str("_No screen or audio events were buffered in this window._\n");
    } else {
        for (_, ev) in events {
            match ev {
                EventRef::Snap(s) => {
                    let ts = s.timestamp.with_timezone(&Local).format("%H:%M:%S");
                    if s.redacted {
                        md.push_str(&format!(
                            "### [{ts}] {} _(Redacted by PrivacyGuard)_\n\n",
                            s.window.app_name
                        ));
                    } else {
                        let clean_title = shared_types::redact::redact_secrets_and_pii(
                            s.window.window_title.trim(),
                        );
                        let title_part = if clean_title.is_empty() {
                            String::new()
                        } else {
                            format!(" — {clean_title}")
                        };
                        md.push_str(&format!("### [{ts}] {}{title_part}\n", s.window.app_name));
                        if let Some(url) = s.window.url.as_deref().filter(|u| !u.is_empty()) {
                            let clean_url = shared_types::redact::redact_url(url);
                            md.push_str(&format!("- **URL:** {clean_url}\n"));
                        }
                        if let Some(rel) = frame_rel_by_snap_id.get(&s.id) {
                            md.push_str(&format!("\n![{}]({rel})\n", s.window.app_name));
                        }
                        let clean_combined =
                            shared_types::redact::redact_secrets_and_pii(s.combined_text.trim());
                        let snippet: String = clean_combined.chars().take(400).collect();
                        if !snippet.is_empty() {
                            md.push_str(&format!("\n> {}\n", snippet.replace('\n', "\n> ")));
                        }
                        md.push('\n');
                    }
                }
                EventRef::Turn(t) => {
                    let ts = t.timestamp.with_timezone(&Local).format("%H:%M:%S");
                    let clean_turn = shared_types::redact::redact_secrets_and_pii(t.text.trim());
                    md.push_str(&format!(
                        "- **[{ts}] {}:** {clean_turn}\n",
                        t.display_speaker(),
                    ));
                }
            }
        }
    }

    let markdown_path = folder_path.join("timeline.md");
    std::fs::write(&markdown_path, &md)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&markdown_path, std::fs::Permissions::from_mode(0o600));
    }

    let clip = SavedDashcamClip {
        id: format!("clip-{}", Uuid::new_v4()),
        title: title.to_string(),
        kind: kind.to_string(),
        started_at,
        ended_at,
        folder_path: folder_path.to_string_lossy().to_string(),
        markdown_path: markdown_path.to_string_lossy().to_string(),
        snapshot_count: snapshots.len(),
        transcript_count: transcripts.len(),
        frame_count,
    };

    let manifest_path = folder_path.join("manifest.json");
    let _ = std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&clip).unwrap_or_default(),
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&manifest_path, std::fs::Permissions::from_mode(0o600));
    }
    store.record_saved_clip(&clip);
    Ok(clip)
}

fn sanitize_slug(raw: &str) -> String {
    let mut out = String::new();
    let mut last_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash && !out.is_empty() {
            out.push('-');
            last_dash = true;
        }
        if out.len() >= 48 {
            break;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "dashcam-clip".to_string()
    } else {
        trimmed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shared_types::{ActiveWindowInfo, TranscriptSource, TranscriptSpeaker};

    #[test]
    fn retroactive_clip_exports_markdown_manifest_and_copied_keyframes() {
        let dir = std::env::temp_dir().join(format!("hud-clip-test-{}", Uuid::new_v4()));
        let store = ContextStore::new(10, 20, dir.join("latest.json"));
        std::fs::create_dir_all(&dir).unwrap();
        let src_frame = dir.join("snap.jpg");
        std::fs::write(&src_frame, b"fake-jpeg-bytes").unwrap();

        let snap = ContextSnapshot {
            id: Uuid::new_v4(),
            timestamp: Utc::now() - chrono::Duration::seconds(30),
            window: ActiveWindowInfo {
                app_name: "Orca".to_string(),
                window_title: "computer-hud — main".to_string(),
                ..Default::default()
            },
            ax_text: Some("Dashcam ring buffer plan".to_string()),
            ocr_text: None,
            combined_text: "Dashcam ring buffer plan".to_string(),
            image_hash: Some(1),
            screenshot_path: Some(src_frame.to_string_lossy().to_string()),
            screenshot_thumb_base64: None,
            screenshot_mime: Some("image/jpeg".to_string()),
            screenshot_width: Some(1280),
            screenshot_height: Some(800),
            recent_transcripts: Vec::new(),
            redacted: false,
            redaction_reason: None,
            watcher_summary: None,
        };
        store.push_snapshot(snap);
        store.push_transcript(
            TranscriptSegment::new(
                TranscriptSpeaker::System,
                TranscriptSource::SystemAudio,
                "Let's ship the SQLite FTS5 memory engine first.",
            )
            .with_speaker_identity("spk_1", "Alice", Some(0)),
        );

        let clip = export_retroactive_clip(
            &store,
            5,
            ExportClipOptions {
                title: Some("Design Sync".to_string()),
                kind: "retroactive".to_string(),
                base_dir: dir.join("clips"),
                flagged_excerpts: vec!["Alice: SQLite FTS5 memory engine".to_string()],
            },
        )
        .expect("export retroactive clip");

        assert_eq!(clip.snapshot_count, 1);
        assert_eq!(clip.transcript_count, 1);
        assert_eq!(clip.frame_count, 1);
        let md = std::fs::read_to_string(&clip.markdown_path).expect("read timeline.md");
        assert!(md.contains("# Design Sync"));
        assert!(md.contains("Flagged Highlights"));
        assert!(md.contains("![Orca](frames/001.jpg)"));
        assert!(md.contains("**["));
        assert!(md.contains("Alice:** Let's ship the SQLite FTS5 memory engine first."));
        assert!(Path::new(&clip.folder_path).join("frames/001.jpg").is_file());
        assert!(Path::new(&clip.folder_path).join("manifest.json").is_file());
        assert_eq!(store.list_saved_clips(10).len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
