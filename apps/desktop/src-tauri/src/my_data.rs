//! User-facing "My Data" transparency, activity explorer, and local model personalization hub.
//!
//! Exposes a unified local view over every on-device Computer HUD store:
//! - Dashcam SQLite memory + keyframes (`dashcam/`)
//! - Activity Log (`activity-log.jsonl`)
//! - Personal Voice Training Dataset & Learned Vocabulary (`voice-dataset/`)
//! - Dictation Repro & Correction Bundles (`dictation-repros/`)
//! - Dictation Latency Traces (`dictation-traces.jsonl`)
//! - Dev Flight Recorder (`dev-recorder/`)

use desktop_core::my_data::{
    count_dir_entries, count_non_empty_lines, dir_size_bytes, filter_timeline_items,
    hud_data_root_dir, read_activity_log_tail, validate_path_inside_hud_roots,
};
use shared_types::{
    DataStoreSummary, LearnedCorrectionSummary, MyDataOverview, MyDataTimelineItem,
    PersonalizationProfileSummary, VoiceDataCollectionMode,
};
use tauri::State;

use crate::{open_or_reveal_path_blocking, AppState};

pub fn build_my_data_overview(state: &AppState) -> MyDataOverview {
    let root = hud_data_root_dir();
    let dashcam_dir = state
        .store
        .frames_dir()
        .parent()
        .map(std::path::Path::to_path_buf)
        .unwrap_or_else(|| {
            dirs::data_local_dir()
                .or_else(dirs::config_dir)
                .unwrap_or_else(std::env::temp_dir)
                .join(shared_types::brand::APP_SLUG)
                .join("dashcam")
        });
    let activity_path = root.join("activity-log.jsonl");
    let activity_rotated_path = root.join("activity-log.jsonl.1");
    let traces_path = root.join("dictation-traces.jsonl");
    let traces_rotated_path = root.join("dictation-traces.jsonl.1");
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
    let activity_bytes = dir_size_bytes(&activity_path) + dir_size_bytes(&activity_rotated_path);
    let activity_count =
        count_non_empty_lines(&activity_path) + count_non_empty_lines(&activity_rotated_path);
    let voice_bytes = dir_size_bytes(&voice_dir);
    let repros_bytes = dir_size_bytes(&repros_dir);
    let repros_count = count_dir_entries(&repros_dir);
    let traces_bytes = dir_size_bytes(&traces_path) + dir_size_bytes(&traces_rotated_path);
    let traces_count =
        count_non_empty_lines(&traces_path) + count_non_empty_lines(&traces_rotated_path);
    let dev_rec_bytes = dir_size_bytes(&dev_rec_dir);
    let dev_rec_clips = count_dir_entries(&dev_rec_dir.join("clips"));
    let dev_rec_flags = count_dir_entries(&dev_rec_dir.join("flags"));

    let stores = vec![
        DataStoreSummary {
            id: "voiceDataset".to_string(),
            label: "Voice Training Dataset & Personal Vocabulary".to_string(),
            description: "Saved voice clips, learned terms, and your manual corrections used to personalize local speech recognition.".to_string(),
            item_count: voice_stats.clip_count + voice_stats.learned_vocab_count,
            size_bytes: voice_bytes,
            path: voice_dir.to_string_lossy().to_string(),
            used_for_local_training: true,
            retention_note: format!("Capped at {} MB", stt_cfg.data_collection.max_storage_mb),
        },
        DataStoreSummary {
            id: "dashcam".to_string(),
            label: "Dashcam Screen & Transcript Memory".to_string(),
            description: "Local searchable index of screen text, snapshots, and call transcripts.".to_string(),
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
            retention_note: "Local history (20 MB cap)".to_string(),
        },
        DataStoreSummary {
            id: "dictationRepros".to_string(),
            label: "Transcript Corrections & Flags".to_string(),
            description: "Audio and edit history from dictation cards you flagged or corrected — used to improve local speech recognition.".to_string(),
            item_count: repros_count,
            size_bytes: repros_bytes,
            path: repros_dir.to_string_lossy().to_string(),
            used_for_local_training: true,
            retention_note: "Saved until cleared".to_string(),
        },
        DataStoreSummary {
            id: "dictationTraces".to_string(),
            label: "Dictation Diagnostics".to_string(),
            description: "Per-pass speech latency, rollover, and Smart Turn diagnostics (no raw audio).".to_string(),
            item_count: traces_count,
            size_bytes: traces_bytes,
            path: traces_path.to_string_lossy().to_string(),
            used_for_local_training: false,
            retention_note: "Local log".to_string(),
        },
        DataStoreSummary {
            id: "devRecorder".to_string(),
            label: "Dev Flight Recorder".to_string(),
            description: "Rolling raw & cleaned audio clips and issue flag bundles for debugging recognition drops.".to_string(),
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
    let mut combined: Vec<MyDataTimelineItem> =
        read_activity_log_tail(&activity_path, 512 * 1024, 400);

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
                let rotated = root.join("activity-log.jsonl.1");
                if rotated.exists() {
                    let _ = std::fs::remove_file(&rotated);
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
                let rotated = root.join("dictation-traces.jsonl.1");
                if rotated.exists() {
                    let _ = std::fs::remove_file(&rotated);
                }
            }
            "devRecorder" => {
                let dir = crate::dashcam::dev_recorder::dev_recorder_dir();
                crate::dashcam::dev_recorder::clear_fifo_clips_and_timelines(&dir)
                    .map_err(|e| format!("failed to clear dev-recorder data: {e}"))?;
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
        if let Some(local_data) = dirs::data_local_dir() {
            let local_hud = local_data.join(shared_types::brand::APP_SLUG);
            if !allowed.contains(&local_hud) {
                allowed.push(local_hud);
            }
        }
        if let Some(docs) = dirs::document_dir() {
            allowed.push(docs.join(shared_types::brand::CLIPS_FOLDER_NAME));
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
