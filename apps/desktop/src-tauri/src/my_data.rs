//! User-facing "My Data" transparency, activity explorer, and local model personalization hub.
//!
//! Exposes a unified local view over every on-device Computer HUD store:
//! - Dashcam SQLite memory + keyframes (`dashcam/`)
//! - Activity Log (`activity-log.jsonl`)
//! - Personal Voice Training Dataset & Learned Vocabulary (`voice-dataset/`)
//! - Dictation Repro & Correction Bundles (`dictation-repros/`)
//! - Dictation Latency Traces (`dictation-traces.jsonl`)
//! - Dev Flight Recorder (`dev-recorder/`)

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use shared_types::{
    DataStoreSummary, LearnedCorrectionSummary, MyDataOverview, MyDataTimelineItem,
    PersonalizationProfileSummary, VoiceDataCollectionMode,
};
use tauri::State;

use crate::{open_or_reveal_path_blocking, AppState};

pub fn hud_data_root_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("computer-hud")
}

fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    if !meta.is_dir() {
        return 0;
    }
    let mut total = 0u64;
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if let Ok(m) = entry.metadata() {
            if m.is_file() {
                total = total.saturating_add(m.len());
            } else if m.is_dir() {
                total = total.saturating_add(dir_size_bytes(&p));
            }
        }
    }
    total
}

fn count_dir_entries(path: &Path) -> usize {
    std::fs::read_dir(path)
        .map(|rd| rd.flatten().count())
        .unwrap_or(0)
}

fn count_non_empty_lines(path: &Path) -> usize {
    let Ok(file) = std::fs::File::open(path) else {
        return 0;
    };
    BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .count()
}

fn classify_activity_source(source: &str) -> (&'static str, bool) {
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

fn parse_activity_log_lines(content: &str, max_rows: usize) -> Vec<MyDataTimelineItem> {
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

fn filter_timeline_items(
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

pub fn build_my_data_overview(state: &AppState) -> MyDataOverview {
    let root = hud_data_root_dir();
    let dashcam_dir = root.join("dashcam");
    let activity_path = root.join("activity-log.jsonl");
    let traces_path = root.join("dictation-traces.jsonl");
    let repros_dir = crate::tools::dictation_trace::dictation_repros_dir();
    let dev_rec_dir = crate::dashcam::dev_recorder::dev_recorder_dir();
    let voice_dir = state.voice_dataset.root_dir().to_path_buf();

    let (dashcam_cfg, stt_cfg, dev_rec_cfg) = {
        let s = state.settings.read();
        (s.dashcam.clone(), s.stt.clone(), s.dev_recorder.clone())
    };
    let dashcam_status = crate::dashcam::current_dashcam_status(state);

    let voice_stats = state.voice_dataset.stats();
    let top_learned_terms = state.voice_dataset.top_learned_terms(20);
    let recent_corrections: Vec<LearnedCorrectionSummary> = state
        .voice_dataset
        .recent_correction_examples(10)
        .into_iter()
        .map(|ex| LearnedCorrectionSummary {
            heard: ex.heard,
            intended: ex.intended,
            timestamp: ex.timestamp,
        })
        .collect();

    let dashcam_bytes = dir_size_bytes(&dashcam_dir);
    let activity_bytes = dir_size_bytes(&activity_path);
    let activity_count = count_non_empty_lines(&activity_path);
    let voice_bytes = dir_size_bytes(&voice_dir);
    let repros_bytes = dir_size_bytes(&repros_dir);
    let repros_count = count_dir_entries(&repros_dir);
    let traces_bytes = dir_size_bytes(&traces_path);
    let traces_count = count_non_empty_lines(&traces_path);
    let dev_rec_bytes = dir_size_bytes(&dev_rec_dir);
    let dev_rec_clips = count_dir_entries(&dev_rec_dir.join("clips"));
    let dev_rec_flags = count_dir_entries(&dev_rec_dir.join("flags"));

    let stores = vec![
        DataStoreSummary {
            id: "voiceDataset".to_string(),
            label: "Voice Training Dataset & Personal Vocabulary".to_string(),
            description: "16 kHz WAV clips, manifest.jsonl, learned terms, and your manual corrections used to personalize local Whisper models.".to_string(),
            item_count: voice_stats.clip_count + voice_stats.learned_vocab_count,
            size_bytes: voice_bytes,
            path: voice_dir.to_string_lossy().to_string(),
            used_for_local_training: true,
            retention_note: format!("Capped at {} MB", stt_cfg.data_collection.max_storage_mb),
        },
        DataStoreSummary {
            id: "dashcam".to_string(),
            label: "Dashcam Screen & Transcript Memory".to_string(),
            description: "Local SQLite FTS5 index of screen OCR/AX text, keyframes, and diarized call/audio transcripts.".to_string(),
            item_count: dashcam_status.snapshot_count + dashcam_status.transcript_count,
            size_bytes: dashcam_bytes,
            path: dashcam_dir.to_string_lossy().to_string(),
            used_for_local_training: false,
            retention_note: format!(
                "Rolling {}h / {} MB cap",
                dashcam_cfg.retention_hours, dashcam_cfg.max_disk_mb
            ),
        },
        DataStoreSummary {
            id: "activityLog".to_string(),
            label: "Interaction & Activity Timeline".to_string(),
            description: "Chronological log of app/window switches, dictated text, Ask HUD prompts, and call interactions.".to_string(),
            item_count: activity_count,
            size_bytes: activity_bytes,
            path: activity_path.to_string_lossy().to_string(),
            used_for_local_training: true,
            retention_note: "Local JSONL (20 MB cap)".to_string(),
        },
        DataStoreSummary {
            id: "dictationRepros".to_string(),
            label: "Transcript Corrections & Repros".to_string(),
            description: "Audio + diff bundles from dictation cards you flagged or edited — high-value gold examples for local speech fine-tuning.".to_string(),
            item_count: repros_count,
            size_bytes: repros_bytes,
            path: repros_dir.to_string_lossy().to_string(),
            used_for_local_training: true,
            retention_note: "Saved until cleared".to_string(),
        },
        DataStoreSummary {
            id: "dictationTraces".to_string(),
            label: "Dictation Telemetry Traces".to_string(),
            description: "Per-pass Whisper latency, rollover, and Smart Turn diagnostics (no raw audio).".to_string(),
            item_count: traces_count,
            size_bytes: traces_bytes,
            path: traces_path.to_string_lossy().to_string(),
            used_for_local_training: false,
            retention_note: "Local JSONL".to_string(),
        },
        DataStoreSummary {
            id: "devRecorder".to_string(),
            label: "Dev Flight Recorder".to_string(),
            description: "Rolling pre/post-DSP audio clips and issue flag bundles for debugging recognition drops.".to_string(),
            item_count: dev_rec_clips + dev_rec_flags,
            size_bytes: dev_rec_bytes,
            path: dev_rec_dir.to_string_lossy().to_string(),
            used_for_local_training: false,
            retention_note: format!(
                "Rolling {}m / {} MB cap",
                dev_rec_cfg.clip_retention_mins, dev_rec_cfg.max_clip_storage_mb
            ),
        },
    ];

    let total_bytes = stores.iter().map(|s| s.size_bytes).sum();

    let personalization = PersonalizationProfileSummary {
        voice_collection_enabled: stt_cfg.data_collection.mode == VoiceDataCollectionMode::LocalOnly,
        auto_learn_vocabulary: stt_cfg.auto_learn_vocabulary,
        clip_count: voice_stats.clip_count,
        gold_count: voice_stats.gold_count,
        total_duration_secs: voice_stats.total_duration_secs,
        total_bytes: voice_stats.total_bytes,
        learned_vocab_count: voice_stats.learned_vocab_count,
        correction_count: voice_stats.correction_example_count,
        top_learned_terms,
        recent_corrections,
        dataset_dir: voice_stats.dataset_dir,
    };

    MyDataOverview {
        data_root_dir: root.to_string_lossy().to_string(),
        total_bytes,
        stores,
        personalization,
    }
}

pub fn query_timeline_items(
    state: &AppState,
    filter: Option<&str>,
    query: Option<&str>,
    limit: usize,
) -> Vec<MyDataTimelineItem> {
    let clamped_limit = limit.clamp(1, 200);
    let activity_path = hud_data_root_dir().join("activity-log.jsonl");
    let mut combined: Vec<MyDataTimelineItem> = std::fs::read_to_string(&activity_path)
        .map(|content| parse_activity_log_lines(&content, 400))
        .unwrap_or_default();

    // Include recent Dashcam screen snapshots and transcripts when viewing All / Screen / Voice.
    let filter_norm = filter.unwrap_or("all").trim().to_ascii_lowercase();
    if matches!(filter_norm.as_str(), "" | "all" | "screen" | "voice") {
        for snap in state.store.list_snapshots(60) {
            if snap.redacted {
                continue;
            }
            let snippet = snap
                .combined_text
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .take(3)
                .collect::<Vec<_>>()
                .join(" · ");
            let truncated = if snippet.chars().count() > 240 {
                format!("{}…", snippet.chars().take(240).collect::<String>())
            } else {
                snippet
            };
            combined.push(MyDataTimelineItem {
                id: format!("snap-{}", snap.id),
                timestamp: snap.timestamp.to_rfc3339(),
                kind: "snapshot".to_string(),
                app_name: snap.window.app_name.clone(),
                subtitle: Some(snap.window.window_title.clone())
                    .filter(|t| !t.trim().is_empty()),
                text: if truncated.is_empty() {
                    snap.window
                        .url
                        .clone()
                        .unwrap_or_else(|| snap.window.window_title.clone())
                } else {
                    truncated
                },
                source: "dashcam-snapshot".to_string(),
                training_eligible: false,
            });
        }
        for tr in state.store.recent_transcripts(60) {
            let speaker_label = tr
                .speaker_label
                .clone()
                .unwrap_or_else(|| format!("{:?}", tr.speaker));
            combined.push(MyDataTimelineItem {
                id: format!("tr-{}", tr.id),
                timestamp: tr.timestamp.to_rfc3339(),
                kind: "transcript".to_string(),
                app_name: format!("Transcript · {speaker_label}"),
                subtitle: Some(format!("{:?}", tr.source)),
                text: tr.text.trim().to_string(),
                source: "dashcam-transcript".to_string(),
                training_eligible: true,
            });
        }
    }

    combined.sort_by(|a, b| b.timestamp.cmp(&a.timestamp));
    filter_timeline_items(combined, filter, query, clamped_limit)
}

fn validate_path_inside_hud_roots(raw_path: &str, allowed_roots: &[PathBuf]) -> Result<PathBuf, String> {
    let target = PathBuf::from(raw_path.trim());
    if raw_path.trim().is_empty() {
        return Err("path cannot be empty".to_string());
    }
    let resolved_target = if target.exists() {
        std::fs::canonicalize(&target).map_err(|e| format!("invalid path: {e}"))?
    } else if let Some(parent) = target.parent() {
        let canon_parent = std::fs::canonicalize(parent)
            .map_err(|e| format!("parent directory does not exist: {e}"))?;
        let name = target
            .file_name()
            .ok_or_else(|| "invalid target filename".to_string())?;
        canon_parent.join(name)
    } else {
        return Err("invalid path".to_string());
    };

    for root in allowed_roots {
        if let Ok(canon_root) = std::fs::canonicalize(root) {
            if resolved_target.starts_with(&canon_root) {
                return Ok(resolved_target);
            }
        }
    }
    Err("path is outside Computer HUD local data directories".to_string())
}

#[tauri::command]
pub async fn get_my_data_overview(state: State<'_, AppState>) -> Result<MyDataOverview, String> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || build_my_data_overview(&st))
        .await
        .map_err(|e| format!("my-data overview worker error: {e}"))
}

#[tauri::command]
pub async fn query_my_data_timeline(
    state: State<'_, AppState>,
    filter: Option<String>,
    query: Option<String>,
    limit: Option<usize>,
) -> Result<Vec<MyDataTimelineItem>, String> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        query_timeline_items(
            &st,
            filter.as_deref(),
            query.as_deref(),
            limit.unwrap_or(60),
        )
    })
    .await
    .map_err(|e| format!("my-data timeline worker error: {e}"))
}

#[tauri::command]
pub async fn clear_my_data_store(
    state: State<'_, AppState>,
    store_id: String,
) -> Result<MyDataOverview, String> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || -> Result<MyDataOverview, String> {
        let root = hud_data_root_dir();
        match store_id.as_str() {
            "activityLog" => {
                let p = root.join("activity-log.jsonl");
                if p.exists() {
                    std::fs::write(&p, b"")
                        .map_err(|e| format!("failed to clear activity log: {e}"))?;
                }
            }
            "dashcam" => {
                st.store.clear_all_unpinned();
                let _ = crate::dashcam::emit_dashcam_status(&st);
            }
            "voiceDataset" => {
                st.voice_dataset
                    .clear_dataset()
                    .map_err(|e| format!("failed to clear voice dataset: {e}"))?;
            }
            "learnedVocab" => {
                st.voice_dataset
                    .clear_learned_profile()
                    .map_err(|e| format!("failed to clear learned profile: {e}"))?;
            }
            "dictationTraces" => {
                let p = root.join("dictation-traces.jsonl");
                if p.exists() {
                    std::fs::write(&p, b"")
                        .map_err(|e| format!("failed to clear dictation traces: {e}"))?;
                }
            }
            "devRecorder" => {
                let dir = crate::dashcam::dev_recorder::dev_recorder_dir();
                crate::dashcam::dev_recorder::clear_fifo_clips(&dir)
                    .map_err(|e| format!("failed to clear dev-recorder clips: {e}"))?;
            }
            "dictationRepros" => {
                let dir = crate::tools::dictation_trace::dictation_repros_dir();
                if dir.exists() {
                    if let Ok(entries) = std::fs::read_dir(&dir) {
                        for entry in entries.flatten() {
                            let ep = entry.path();
                            if ep.is_dir() {
                                let _ = std::fs::remove_dir_all(&ep);
                            } else {
                                let _ = std::fs::remove_file(&ep);
                            }
                        }
                    }
                }
            }
            other => {
                return Err(format!("unknown data store: {other}"));
            }
        }
        Ok(build_my_data_overview(&st))
    })
    .await
    .map_err(|e| format!("clear data store worker error: {e}"))?
}

#[tauri::command]
pub async fn open_my_data_path(path: String) -> Result<(), String> {
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let root = hud_data_root_dir();
        let _ = std::fs::create_dir_all(&root);
        let mut allowed = vec![root];
        if let Some(docs) = dirs::document_dir() {
            allowed.push(docs.join("Computer HUD"));
        }
        let validated = validate_path_inside_hud_roots(&path, &allowed)?;
        if !validated.exists() {
            if let Some(parent) = validated.parent() {
                return open_or_reveal_path_blocking(parent, false);
            }
        }
        let reveal = validated.is_file();
        open_or_reveal_path_blocking(&validated, reveal)
    })
    .await
    .map_err(|e| format!("open my-data path worker error: {e}"))?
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

        let search_whisper = filter_timeline_items(parsed, Some("all"), Some("WHISPER"), 50);
        assert_eq!(search_whisper.len(), 1);
        assert_eq!(search_whisper[0].id, "2");
    }

    #[test]
    fn path_validation_blocks_paths_outside_hud_data_root() {
        let dir = std::env::temp_dir().join(format!(
            "hud-mydata-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let inside = dir.join("activity-log.jsonl");
        std::fs::write(&inside, b"").unwrap();

        assert!(validate_path_inside_hud_roots(
            inside.to_str().unwrap(),
            std::slice::from_ref(&dir),
        )
        .is_ok());

        assert!(validate_path_inside_hud_roots("/etc/passwd", std::slice::from_ref(&dir)).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
