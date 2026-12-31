//! Pure filesystem, timeline parsing, filtering, and path-safety helpers for "My Data".

use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use shared_types::MyDataTimelineItem;

pub fn hud_data_root_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
}

pub fn dir_size_and_latest_mtime(path: &Path) -> (u64, Option<SystemTime>) {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return (0, None);
    };
    if meta.is_file() {
        return (meta.len(), meta.modified().ok());
    }
    if !meta.is_dir() {
        return (0, None);
    }
    let mut total = 0u64;
    let mut latest = meta.modified().ok();
    let Ok(entries) = std::fs::read_dir(path) else {
        return (0, latest);
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if let Ok(m) = entry.metadata() {
            if m.is_file() {
                total = total.saturating_add(m.len());
                if let Ok(mt) = m.modified() {
                    latest = Some(latest.map_or(mt, |cur| cur.max(mt)));
                }
            } else if m.is_dir() {
                let (sub_bytes, sub_latest) = dir_size_and_latest_mtime(&p);
                total = total.saturating_add(sub_bytes);
                if let Some(mt) = sub_latest {
                    latest = Some(latest.map_or(mt, |cur| cur.max(mt)));
                }
            }
        }
    }
    (total, latest)
}

pub fn system_time_to_rfc3339(ts: Option<SystemTime>) -> Option<String> {
    ts.map(|t| chrono::DateTime::<chrono::Utc>::from(t).to_rfc3339())
}

pub fn dir_size_bytes(path: &Path) -> u64 {
    dir_size_and_latest_mtime(path).0
}

pub fn count_dir_entries(path: &Path) -> usize {
    std::fs::read_dir(path)
        .map(|rd| rd.flatten().count())
        .unwrap_or(0)
}

pub fn count_non_empty_lines(path: &Path) -> usize {
    let Ok(file) = std::fs::File::open(path) else {
        return 0;
    };
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut buf = Vec::with_capacity(512);
    let mut count = 0usize;
    loop {
        buf.clear();
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) => break,
            Ok(_) => {
                // Fast ASCII path: the first non-ASCII-whitespace byte decides immediately.
                let mut non_empty = false;
                let mut saw_non_ascii = false;
                for &b in &buf {
                    if b <= 0x7f {
                        if !b.is_ascii_whitespace() {
                            non_empty = true;
                            break;
                        }
                    } else {
                        saw_non_ascii = true;
                        break;
                    }
                }
                if non_empty {
                    count += 1;
                } else if saw_non_ascii {
                    if let Ok(s) = std::str::from_utf8(&buf) {
                        if !s.trim().is_empty() {
                            count += 1;
                        }
                    }
                }
            }
            Err(_) => break,
        }
    }
    count
}

pub fn classify_activity_source(source: &str) -> (&'static str, bool) {
    let lower = source.trim().to_ascii_lowercase();
    if lower == "live-dictation" {
        ("dictation", true)
    } else if lower == "context-switch" {
        ("contextSwitch", false)
    } else if lower == "voice" || lower == "ask-draft" {
        ("ask", true)
    } else if lower.starts_with("call") {
        ("call", true)
    } else {
        ("other", false)
    }
}

/// Reads at most the last `max_bytes` of an append-only JSONL activity log so opening "My Data"
/// stays O(1) even when `activity-log.jsonl` grows to tens of megabytes.
pub fn read_activity_log_tail(
    path: &Path,
    max_bytes: u64,
    max_rows: usize,
) -> Vec<MyDataTimelineItem> {
    let Ok(mut file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    if len == 0 {
        return Vec::new();
    }
    let start = len.saturating_sub(max_bytes);
    if start > 0 && file.seek(SeekFrom::Start(start)).is_err() {
        return Vec::new();
    }
    let mut buf = Vec::with_capacity((len - start).min(max_bytes) as usize);
    if file.read_to_end(&mut buf).is_err() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&buf);
    // If we sought into the middle of a line, discard the leading partial line up to `\n`.
    let slice = if start > 0 {
        match text.find('\n') {
            Some(pos) => &text[pos + 1..],
            None => return Vec::new(),
        }
    } else {
        text.as_ref()
    };
    parse_activity_log_lines(slice, max_rows)
}

pub fn parse_activity_log_lines(content: &str, max_rows: usize) -> Vec<MyDataTimelineItem> {
    let mut items = Vec::new();
    for line in content.lines().rev() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) else {
            continue;
        };
        let source = v
            .get("source")
            .and_then(|s| s.as_str())
            .unwrap_or("other")
            .to_string();
        let (kind, training_eligible) = classify_activity_source(&source);
        let id = v
            .get("id")
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .to_string();
        let timestamp = v
            .get("timestamp")
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .to_string();
        let app_name = v
            .get("talkingTo")
            .and_then(|s| s.as_str())
            .filter(|s| !s.trim().is_empty())
            .or_else(|| v.get("appName").and_then(|s| s.as_str()))
            .unwrap_or("Desktop")
            .to_string();
        let subtitle = v
            .get("subtitle")
            .and_then(|s| s.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let text = v
            .get("text")
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .trim()
            .to_string();

        items.push(MyDataTimelineItem {
            id: if id.is_empty() {
                format!("act-{}", items.len())
            } else {
                id
            },
            timestamp,
            kind: kind.to_string(),
            app_name,
            subtitle,
            text,
            source,
            training_eligible,
        });
        if items.len() >= max_rows {
            break;
        }
    }
    items
}

pub fn filter_timeline_items(
    items: Vec<MyDataTimelineItem>,
    filter: Option<&str>,
    query: Option<&str>,
    limit: usize,
) -> Vec<MyDataTimelineItem> {
    let filter_norm = filter.unwrap_or("all").trim().to_ascii_lowercase();
    let query_norm = query.unwrap_or("").trim().to_ascii_lowercase();

    items
        .into_iter()
        .filter(|item| match filter_norm.as_str() {
            "" | "all" => true,
            "voice" => matches!(item.kind.as_str(), "dictation" | "ask" | "call" | "transcript"),
            "ask" => item.kind == "ask",
            "call" => matches!(item.kind.as_str(), "call" | "transcript"),
            "training" => item.training_eligible,
            "screen" => matches!(item.kind.as_str(), "snapshot" | "transcript"),
            "activity" => item.kind == "contextSwitch",
            _ => true,
        })
        .filter(|item| {
            if query_norm.is_empty() {
                return true;
            }
            item.text.to_ascii_lowercase().contains(&query_norm)
                || item.app_name.to_ascii_lowercase().contains(&query_norm)
                || item
                    .subtitle
                    .as_deref()
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .contains(&query_norm)
                || item.source.to_ascii_lowercase().contains(&query_norm)
        })
        .take(limit)
        .collect()
}

pub fn validate_path_inside_hud_roots(
    raw_path: &str,
    allowed_roots: &[PathBuf],
) -> Result<PathBuf, String> {
    let target = PathBuf::from(raw_path.trim());
    if raw_path.trim().is_empty() {
        return Err("path cannot be empty".to_string());
    }
    let resolved_target = match std::fs::symlink_metadata(&target) {
        Ok(meta) if meta.file_type().is_symlink() => std::fs::canonicalize(&target)
            .map_err(|e| format!("invalid symlink target: {e}"))?,
        Ok(_) => std::fs::canonicalize(&target).map_err(|e| format!("invalid path: {e}"))?,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if let Some(parent) = target.parent() {
                let canon_parent = std::fs::canonicalize(parent)
                    .map_err(|e| format!("parent directory does not exist: {e}"))?;
                let name = target
                    .file_name()
                    .ok_or_else(|| "invalid target filename".to_string())?;
                let candidate = canon_parent.join(name);
                // Guard against trailing path separators (e.g. `/allowed/dangling/`): on Unix,
                // `lstat("/allowed/dangling/")` follows the symlink and yields `NotFound`,
                // whereas `lstat(&candidate)` without trailing `/` detects the dangling symlink.
                if std::fs::symlink_metadata(&candidate)
                    .is_ok_and(|m| m.file_type().is_symlink())
                {
                    return Err("invalid symlink target: dangling symlink".to_string());
                }
                candidate
            } else {
                return Err("invalid path".to_string());
            }
        }
        Err(err) => return Err(format!("invalid path: {err}")),
    };

    for root in allowed_roots {
        if let Ok(canon_root) = std::fs::canonicalize(root) {
            if resolved_target.starts_with(&canon_root) {
                return Ok(resolved_target);
            }
        }
    }
    Err(format!(
        "path is outside {} local data directories",
        shared_types::brand::APP_NAME
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_filters_activity_log_entries_cleanly() {
        let sample = r#"
{"id":"1","timestamp":"2026-12-26T01:00:00Z","source":"context-switch","talkingTo":"Orca · main","text":"Switched to Orca"}
{"id":"2","timestamp":"2026-12-26T01:01:00Z","source":"live-dictation","talkingTo":"Orca · main","subtitle":"✓ Sent","text":"Fix the whisper cold start"}
{"id":"3","timestamp":"2026-12-26T01:02:00Z","source":"voice","talkingTo":"Ask HUD (gpt-4o)","text":"Explain this stack trace"}
"#;
        let parsed = parse_activity_log_lines(sample, 50);
        assert_eq!(parsed.len(), 3);
        // Reverse chronological order
        assert_eq!(parsed[0].id, "3");
        assert_eq!(parsed[0].kind, "ask");
        assert!(parsed[0].training_eligible);
        assert_eq!(parsed[1].id, "2");
        assert_eq!(parsed[1].kind, "dictation");
        assert!(parsed[1].training_eligible);
        assert_eq!(parsed[2].id, "1");
        assert_eq!(parsed[2].kind, "contextSwitch");
        assert!(!parsed[2].training_eligible);

        let training_only = filter_timeline_items(parsed.clone(), Some("training"), None, 50);
        assert_eq!(training_only.len(), 2);

        let search_whisper = filter_timeline_items(parsed.clone(), Some("all"), Some("WHISPER"), 50);
        assert_eq!(search_whisper.len(), 1);
        assert_eq!(search_whisper[0].id, "2");

        // Local Data Explorer "ask" and "call" filters must restrict items rather than falling
        // through to the wildcard `_ => true` branch.
        let mut with_transcript = parsed;
        with_transcript.push(MyDataTimelineItem {
            id: "tr-1".to_string(),
            timestamp: "2026-12-26T00:04:00Z".to_string(),
            kind: "transcript".to_string(),
            app_name: "Transcript · Alice Chen".to_string(),
            subtitle: Some("SystemAudio".to_string()),
            text: "Let's ship the release candidate.".to_string(),
            source: "dashcam-transcript".to_string(),
            training_eligible: true,
        });
        let ask_only = filter_timeline_items(with_transcript.clone(), Some("ask"), None, 50);
        assert_eq!(ask_only.len(), 1);
        assert_eq!(ask_only[0].kind, "ask");

        let call_only = filter_timeline_items(with_transcript, Some("call"), None, 50);
        assert_eq!(call_only.len(), 1);
        assert_eq!(call_only[0].kind, "transcript");
    }

    #[test]
    fn path_validation_blocks_paths_outside_hud_data_root() {
        let dir = std::env::temp_dir().join(format!("hud-mydata-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let inside = dir.join("activity-log.jsonl");
        std::fs::write(&inside, b"").unwrap();

        assert!(validate_path_inside_hud_roots(
            inside.to_str().unwrap(),
            std::slice::from_ref(&dir),
        )
        .is_ok());

        assert!(
            validate_path_inside_hud_roots("/etc/passwd", std::slice::from_ref(&dir)).is_err()
        );

        #[cfg(unix)]
        {
            let dangling = dir.join("dangling-link");
            std::os::unix::fs::symlink("/nonexistent/outside/secret.txt", &dangling).unwrap();
            assert!(
                validate_path_inside_hud_roots(
                    dangling.to_str().unwrap(),
                    std::slice::from_ref(&dir),
                )
                .is_err(),
                "dangling symlink inside allowed root must be rejected"
            );
            assert!(
                validate_path_inside_hud_roots(
                    &format!("{}/", dangling.display()),
                    std::slice::from_ref(&dir),
                )
                .is_err(),
                "dangling symlink with trailing slash must also be rejected"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_activity_log_tail_reads_only_tail_bytes_and_drops_split_leading_line() {
        let dir = std::env::temp_dir().join(format!("hud-mydata-tail-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("activity-log.jsonl");

        let mut content = String::new();
        for i in 0..500 {
            content.push_str(&format!(
                "{{\"id\":\"row-{i}\",\"timestamp\":\"2026-12-26T01:{:02}:{:02}Z\",\"source\":\"live-dictation\",\"talkingTo\":\"Orca\",\"text\":\"Entry number {i} with padding text to grow file\"}}\n",
                (i / 60) % 60,
                i % 60
            ));
        }
        std::fs::write(&path, content.as_bytes()).unwrap();
        assert!(content.len() > 4096);

        let tail = read_activity_log_tail(&path, 2048, 400);
        assert!(!tail.is_empty());
        assert_eq!(tail[0].id, "row-499");
        // Must have read far fewer than all 500 rows because of the 2 KiB cap.
        assert!(tail.len() < 40, "expected tail-bounded rows, got {}", tail.len());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dir_size_and_latest_mtime_tracks_nested_files_and_formats_rfc3339() {
        let dir = std::env::temp_dir().join(format!("hud-mydata-mtime-{}", uuid::Uuid::new_v4()));
        let nested = dir.join("clips");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("a.wav"), b"123456").unwrap();
        std::fs::write(dir.join("manifest.jsonl"), b"abcd").unwrap();

        let (bytes, latest) = dir_size_and_latest_mtime(&dir);
        assert_eq!(bytes, 10);
        let iso = system_time_to_rfc3339(latest).expect("expected latest mtime");
        assert!(chrono::DateTime::parse_from_rfc3339(&iso).is_ok());

        let (missing_bytes, missing_mtime) = dir_size_and_latest_mtime(&dir.join("does-not-exist"));
        assert_eq!(missing_bytes, 0);
        assert!(missing_mtime.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
