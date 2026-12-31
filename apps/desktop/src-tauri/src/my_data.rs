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
    count_dir_entries, count_non_empty_lines, dir_size_and_latest_mtime, filter_timeline_items,
    hud_data_root_dir, read_activity_log_tail, system_time_to_rfc3339,
    validate_path_inside_hud_roots,
};
use shared_types::{
    AdaptiveUserProfile, DataStoreSummary, LearnedCorrectionSummary, MyDataOverview,
    MyDataTimelineItem, PersonalizationProfileSummary, UserProfileOverrides,
    VoiceDataCollectionMode,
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

    let (dashcam_bytes, dashcam_mtime) = dir_size_and_latest_mtime(&dashcam_dir);
    let (transcript_session_count, transcript_session_bytes) = state.store.transcript_sessions_stats();
    let memory_db_path = dashcam_dir.join("memory.db");
    let (_, memory_db_mtime) = dir_size_and_latest_mtime(&memory_db_path);
    let (activity_cur_bytes, activity_cur_mtime) = dir_size_and_latest_mtime(&activity_path);
    let (activity_rot_bytes, activity_rot_mtime) = dir_size_and_latest_mtime(&activity_rotated_path);
    let activity_bytes = activity_cur_bytes.saturating_add(activity_rot_bytes);
    let activity_mtime = activity_cur_mtime.max(activity_rot_mtime);
    let activity_count =
        count_non_empty_lines(&activity_path) + count_non_empty_lines(&activity_rotated_path);
    let (voice_bytes, voice_mtime) = dir_size_and_latest_mtime(&voice_dir);
    let (repros_bytes, repros_mtime) = dir_size_and_latest_mtime(&repros_dir);
    let repros_count = count_dir_entries(&repros_dir);
    let (traces_cur_bytes, traces_cur_mtime) = dir_size_and_latest_mtime(&traces_path);
    let (traces_rot_bytes, traces_rot_mtime) = dir_size_and_latest_mtime(&traces_rotated_path);
    let traces_bytes = traces_cur_bytes.saturating_add(traces_rot_bytes);
    let traces_mtime = traces_cur_mtime.max(traces_rot_mtime);
    let traces_count =
        count_non_empty_lines(&traces_path) + count_non_empty_lines(&traces_rotated_path);
    let (dev_rec_bytes, dev_rec_mtime) = dir_size_and_latest_mtime(&dev_rec_dir);
    let dev_rec_clips = count_dir_entries(&dev_rec_dir.join("clips"));
    let dev_rec_signals = count_dir_entries(&dev_rec_dir.join("signals"));
    let dev_rec_flags = count_dir_entries(&dev_rec_dir.join("flags"));
    let dev_rec_crashes = count_dir_entries(&dev_rec_dir.join("crashes"));
    let voiceprints_path = root.join("voiceprints.json");
    let (voiceprints_bytes, voiceprints_mtime) = dir_size_and_latest_mtime(&voiceprints_path);
    let voiceprints_count = usize::from(state.owner_voiceprint.read().is_some());
    let user_profile_path = state.user_profile.profile_path();
    let (user_profile_bytes, user_profile_mtime) = dir_size_and_latest_mtime(&user_profile_path);
    let user_profile_count = usize::from(user_profile_path.exists());
    let personal_lora_dir = desktop_core::personal_lora::default_work_dir();
    let (personal_lora_bytes, personal_lora_mtime) = dir_size_and_latest_mtime(&personal_lora_dir);
    let personal_lora_count = count_dir_entries(&personal_lora_dir);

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
            last_updated_at: system_time_to_rfc3339(voice_mtime),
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
                "{}h frames · {}d text / {} MB cap",
                dashcam_cfg.retention_hours,
                dashcam_cfg.text_retention_days,
                dashcam_cfg.max_disk_mb
            ),
            last_updated_at: system_time_to_rfc3339(dashcam_mtime),
        },
        DataStoreSummary {
            id: "transcriptSessions".to_string(),
            label: "Saved Transcript History".to_string(),
            description: "Auto-saved meeting, video, and recording transcripts stored in Bugle's app database (text-only on disk; Markdown exports happen only on demand).".to_string(),
            item_count: transcript_session_count,
            size_bytes: transcript_session_bytes,
            path: memory_db_path.to_string_lossy().to_string(),
            used_for_local_training: false,
            retention_note: format!(
                "{}d · up to {} sessions / {} MB cap",
                context_engine::DEFAULT_TRANSCRIPT_SESSIONS_RETENTION_DAYS,
                context_engine::DEFAULT_TRANSCRIPT_SESSIONS_MAX_COUNT,
                context_engine::DEFAULT_TRANSCRIPT_SESSIONS_MAX_BYTES / (1024 * 1024)
            ),
            last_updated_at: system_time_to_rfc3339(memory_db_mtime),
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
            last_updated_at: system_time_to_rfc3339(activity_mtime),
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
            last_updated_at: system_time_to_rfc3339(repros_mtime),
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
            last_updated_at: system_time_to_rfc3339(traces_mtime),
        },
        DataStoreSummary {
            id: "devRecorder".to_string(),
            label: "Dev Flight Recorder".to_string(),
            description: "Local audio, crash, and log bundles: rolling clips, friction signals, manual flags, and permanent crash reports.".to_string(),
            item_count: dev_rec_clips + dev_rec_signals + dev_rec_flags + dev_rec_crashes,
            size_bytes: dev_rec_bytes,
            path: dev_rec_dir.to_string_lossy().to_string(),
            used_for_local_training: false,
            retention_note: format!(
                "Clips {}m · Signals 7d · Flags & Crashes permanent",
                dev_rec_cfg.clip_retention_mins
            ),
            last_updated_at: system_time_to_rfc3339(dev_rec_mtime),
        },
        DataStoreSummary {
            id: "voiceprints".to_string(),
            label: "Owner Voiceprint (Local Biometric)".to_string(),
            description: "192-D neural speaker embedding stored strictly on-device for Owner Voice Lock. Remote call speaker embeddings remain RAM-only and are never saved to disk.".to_string(),
            item_count: voiceprints_count,
            size_bytes: voiceprints_bytes,
            path: voiceprints_path.to_string_lossy().to_string(),
            used_for_local_training: false,
            retention_note: "Opt-in · kept until cleared".to_string(),
            last_updated_at: system_time_to_rfc3339(voiceprints_mtime),
        },
        DataStoreSummary {
            id: "userProfile".to_string(),
            label: "Adaptive User Profile".to_string(),
            description: "Locally inferred domains, workspace jargon, and speech cadence preferences derived from your local logs.".to_string(),
            item_count: user_profile_count,
            size_bytes: user_profile_bytes,
            path: user_profile_path.to_string_lossy().to_string(),
            used_for_local_training: true,
            retention_note: "Local JSON · regenerates on demand".to_string(),
            last_updated_at: system_time_to_rfc3339(user_profile_mtime),
        },
        DataStoreSummary {
            id: "personalLora".to_string(),
            label: "Personal Voice Models & Checkpoints".to_string(),
            description: "On-device LoRA training runs, cached encoder features, and personal model checkpoints trained locally.".to_string(),
            item_count: personal_lora_count,
            size_bytes: personal_lora_bytes,
            path: personal_lora_dir.to_string_lossy().to_string(),
            used_for_local_training: true,
            retention_note: "Opt-in local cache".to_string(),
            last_updated_at: system_time_to_rfc3339(personal_lora_mtime),
        },
    ];

    // `transcriptSessions` lives inside `dashcam/memory.db`, which is already included in `dashcam_bytes`.
    let total_bytes = stores
        .iter()
        .filter(|s| s.id != "transcriptSessions")
        .map(|s| s.size_bytes)
        .sum();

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

    let adaptive_profile = if state.user_profile.is_stale(3_600) {
        state.user_profile.refresh_from_disk()
    } else {
        state.user_profile.profile()
    };

    MyDataOverview {
        data_root_dir: root.to_string_lossy().to_string(),
        total_bytes,
        stores,
        personalization,
        adaptive_profile: Some(adaptive_profile),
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

    // Include recent Dashcam screen snapshots and transcripts for matching timeline filters.
    let filter_norm = filter.unwrap_or("all").trim().to_ascii_lowercase();
    let load_snapshots = matches!(filter_norm.as_str(), "" | "all" | "screen");
    let load_transcripts = matches!(
        filter_norm.as_str(),
        "" | "all" | "screen" | "voice" | "call"
    );
    if load_snapshots {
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
    }
    if load_transcripts {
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
            "transcriptSessions" => {
                st.store.clear_all_transcript_sessions();
                let _ = st.events_tx.send(shared_types::HudEvent::TranscriptSessionChanged {
                    kind: shared_types::TranscriptSessionChangeKind::Deleted,
                    active_session: None,
                    sealed_session: None,
                    live_segments: Some(Vec::new()),
                    resume_markers_ms: Some(Vec::new()),
                });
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
                st.user_profile.refresh_from_disk();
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
            "voiceprints" => {
                st.voiceprints
                    .clear_owner()
                    .map_err(|e| format!("failed to clear owner voiceprint: {e}"))?;
                *st.owner_voiceprint.write() = None;
                st.clear_owner_verified();
                let updated_settings = {
                    let mut s = st.settings.write();
                    if s.stt.owner_voice_lock_enabled {
                        s.stt.owner_voice_lock_enabled = false;
                        Some(s.clone())
                    } else {
                        None
                    }
                };
                if let Some(next_settings) = updated_settings {
                    let _ = crate::settings_io::save_latest_settings(&st.settings);
                    let _ = st
                        .events_tx
                        .send(shared_types::HudEvent::SettingsUpdated(Box::new(next_settings)));
                }
            }
            "userProfile" => {
                let p = st.user_profile.profile_path();
                if p.exists() {
                    let _ = std::fs::remove_file(&p);
                }
                st.user_profile.refresh_from_disk();
            }
            "personalLora" => {
                let dir = desktop_core::personal_lora::default_work_dir();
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
pub async fn open_my_data_path(
    state: State<'_, AppState>,
    path: String,
) -> Result<(), String> {
    let configured_clips_dir = state.settings.read().dashcam.clips_dir.clone();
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
        let custom_clips_dir =
            context_engine::default_clips_dir(configured_clips_dir.as_deref());
        if !allowed.contains(&custom_clips_dir) {
            allowed.push(custom_clips_dir);
        }
        let lora_dir = desktop_core::personal_lora::default_work_dir();
        if !allowed.contains(&lora_dir) {
            allowed.push(lora_dir);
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

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MyDataTelemetryAnalytics {
    pub db_path: String,
    pub table_counts: context_engine::MemoryDbTableCounts,
    pub analytics: context_engine::DevFrictionAnalyticsSummary,
    pub shortcut_usage: context_engine::ShortcutUsageAnalyticsSummary,
    pub crash_analytics: context_engine::DevCrashAnalyticsSummary,
}

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MyDataTableRow {
    pub id: String,
    pub ts_ms: i64,
    pub primary_label: String,
    pub badge: String,
    pub status: Option<String>,
    pub summary: String,
    pub meta: Vec<String>,
    pub artifact_path: Option<String>,
    pub raw_json: serde_json::Value,
}

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MyDataTablePage {
    pub table: String,
    pub total_count: usize,
    pub rows: Vec<MyDataTableRow>,
}

fn memory_db_path_for(state: &AppState) -> std::path::PathBuf {
    state
        .store
        .frames_dir()
        .parent()
        .map(|p| p.join("memory.db"))
        .unwrap_or_else(|| {
            dirs::data_local_dir()
                .or_else(dirs::config_dir)
                .unwrap_or_else(std::env::temp_dir)
                .join(shared_types::brand::APP_SLUG)
                .join("dashcam")
                .join("memory.db")
        })
}

fn resolve_dev_recorder_artifact_path(rel_or_abs: Option<&str>) -> Option<String> {
    let raw = rel_or_abs.map(str::trim).filter(|s| !s.is_empty())?;
    let p = std::path::Path::new(raw);
    if p.is_absolute() {
        Some(raw.to_string())
    } else {
        Some(
            crate::dashcam::dev_recorder::dev_recorder_dir()
                .join(p)
                .to_string_lossy()
                .to_string(),
        )
    }
}

fn text_matches_query(haystack: &[&str], query: Option<&str>) -> bool {
    let Some(q) = query.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    let needle = q.to_ascii_lowercase();
    haystack
        .iter()
        .any(|s| s.to_ascii_lowercase().contains(&needle))
}

#[tauri::command]
pub async fn get_my_data_friction_analytics(
    state: State<'_, AppState>,
    since_days: Option<u32>,
    recent_limit: Option<usize>,
) -> Result<MyDataTelemetryAnalytics, String> {
    let st = state.inner().clone();
    let days = since_days.unwrap_or(30).clamp(1, 365);
    let recent = recent_limit.unwrap_or(20).clamp(0, 100);
    tokio::task::spawn_blocking(move || -> Result<MyDataTelemetryAnalytics, String> {
        let table_counts = st.store.memory_db_table_counts();
        let analytics = st
            .store
            .query_dev_friction_analytics(days, recent)
            .map_err(|e| format!("failed to query friction analytics: {e}"))?;
        let shortcut_usage = st
            .store
            .query_shortcut_usage_analytics(days, 25)
            .unwrap_or_default();
        let crash_analytics = st
            .store
            .query_dev_crash_analytics(days, recent)
            .unwrap_or_default();
        Ok(MyDataTelemetryAnalytics {
            db_path: memory_db_path_for(&st).to_string_lossy().to_string(),
            table_counts,
            analytics,
            shortcut_usage,
            crash_analytics,
        })
    })
    .await
    .map_err(|e| format!("friction analytics worker error: {e}"))?
}

/// Non-blocking local shortcut usage telemetry writer (zero user text / window titles — only
/// action id, trigger kind, shortcut binding, key count, and app name).
pub(crate) fn record_shortcut_usage_event_bg(
    state: &AppState,
    action_id: &str,
    trigger_kind: &str,
    shortcut: &str,
) {
    let action_id = action_id.trim();
    let shortcut = shortcut.trim();
    if action_id.is_empty() || shortcut.is_empty() {
        return;
    }
    let normalized_kind = match trigger_kind.trim() {
        "global_hotkey" => "global_hotkey",
        "leader_key" => "leader_key",
        "hud_local" => "hud_local",
        _ => "global_hotkey",
    };
    let app_name = state
        .focused_window
        .read()
        .as_ref()
        .map(|w| w.app_name.trim().to_string())
        .filter(|s| !s.is_empty());
    let row = context_engine::ShortcutUsageEventRow {
        id: uuid::Uuid::new_v4().to_string(),
        ts_ms: chrono::Utc::now().timestamp_millis(),
        action_id: action_id.to_string(),
        trigger_kind: normalized_kind.to_string(),
        shortcut: shortcut.to_string(),
        key_count: context_engine::count_shortcut_keys(shortcut),
        app_name,
    };
    let store = state.store.clone();
    tauri::async_runtime::spawn_blocking(move || {
        if let Err(err) = store.insert_shortcut_usage_event(&row) {
            tracing::debug!(%err, "failed to insert shortcut_usage_events row");
        }
    });
}

#[tauri::command]
pub async fn record_shortcut_usage(
    state: State<'_, AppState>,
    action_id: String,
    trigger_kind: String,
    shortcut: String,
) -> Result<(), String> {
    record_shortcut_usage_event_bg(state.inner(), &action_id, &trigger_kind, &shortcut);
    Ok(())
}

#[tauri::command]
pub async fn query_my_data_db_table(
    state: State<'_, AppState>,
    table: String,
    query: Option<String>,
    status: Option<String>,
    limit: Option<usize>,
) -> Result<MyDataTablePage, String> {
    let st = state.inner().clone();
    let limit = limit.unwrap_or(50).clamp(1, 200);
    tokio::task::spawn_blocking(move || -> Result<MyDataTablePage, String> {
        let counts = st.store.memory_db_table_counts();
        let q = query.as_deref();
        let status_opt = status.as_deref();

        let (total_count, rows): (usize, Vec<MyDataTableRow>) = match table.as_str() {
            "dev_friction_signals" => {
                let items = st
                    .store
                    .list_dev_friction_signals(status_opt, q, limit)
                    .map_err(|e| format!("failed to query dev_friction_signals: {e}"))?;
                let rows = items
                    .into_iter()
                    .map(|row| {
                        let mut meta = Vec::new();
                        meta.push(format!("{:.1}s delay", row.delay_ms as f64 / 1000.0));
                        if row.backspaces > 0 {
                            meta.push(format!("{} bs", row.backspaces));
                        }
                        if row.word_deletes > 0 {
                            meta.push(format!("{} word-del", row.word_deletes));
                        }
                        if row.undos > 0 {
                            meta.push(format!("{} undo", row.undos));
                        }
                        if let Some(rms) = row.raw_rms {
                            meta.push(format!("rms {rms:.3}"));
                        }
                        if let Some(ref gh) = row.git_head {
                            meta.push(format!("@{gh}"));
                        }
                        let artifact_path =
                            resolve_dev_recorder_artifact_path(row.signal_dir.as_deref());
                        let raw_json = serde_json::to_value(&row).unwrap_or(serde_json::Value::Null);
                        MyDataTableRow {
                            id: row.id,
                            ts_ms: row.ts_ms,
                            primary_label: row.app_name,
                            badge: row.trigger,
                            status: Some(row.status),
                            summary: row.typed_text,
                            meta,
                            artifact_path,
                            raw_json,
                        }
                    })
                    .collect();
                (counts.dev_friction_signals, rows)
            }
            "dev_utterances" => {
                let items = st
                    .store
                    .list_dev_utterances(q, limit)
                    .map_err(|e| format!("failed to query dev_utterances: {e}"))?;
                let rows = items
                    .into_iter()
                    .map(|row| {
                        let mut meta = vec![row.model.clone(), format!("{:.1}s", row.audio_secs)];
                        if let Some(rms) = row.raw_rms {
                            meta.push(format!("rms {rms:.3}"));
                        }
                        if !row.dropped_words.is_empty() {
                            meta.push(format!("{} dropped", row.dropped_words.len()));
                        }
                        if let Some(ref gh) = row.git_head {
                            meta.push(format!("@{gh}"));
                        }
                        let artifact_path =
                            resolve_dev_recorder_artifact_path(row.clip_dir.as_deref());
                        let summary = row
                            .typed_text
                            .as_deref()
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or(&row.final_text)
                            .to_string();
                        let raw_json = serde_json::to_value(&row).unwrap_or(serde_json::Value::Null);
                        MyDataTableRow {
                            id: row.id,
                            ts_ms: row.ts_ms,
                            primary_label: row.app_name,
                            badge: row.source,
                            status: None,
                            summary,
                            meta,
                            artifact_path,
                            raw_json,
                        }
                    })
                    .collect();
                (counts.dev_utterances, rows)
            }
            "dev_flags" => {
                let items = st
                    .store
                    .list_dev_flags(q, limit)
                    .map_err(|e| format!("failed to query dev_flags: {e}"))?;
                let rows = items
                    .into_iter()
                    .map(|row| {
                        let mut meta = vec![row.stt_model.clone(), format!("{:.1}s", row.audio_secs)];
                        if let Some(ref gh) = row.git_head {
                            meta.push(format!("@{gh}"));
                        }
                        let artifact_path = resolve_dev_recorder_artifact_path(Some(&row.flag_dir));
                        let summary = row
                            .note
                            .clone()
                            .or_else(|| row.typed_text.clone())
                            .unwrap_or_else(|| "(no note)".to_string());
                        let primary_label = row
                            .app_name
                            .clone()
                            .unwrap_or_else(|| "Unknown App".to_string());
                        let raw_json = serde_json::to_value(&row).unwrap_or(serde_json::Value::Null);
                        MyDataTableRow {
                            id: row.id,
                            ts_ms: row.ts_ms,
                            primary_label,
                            badge: row.trigger,
                            status: Some(row.status),
                            summary,
                            meta,
                            artifact_path,
                            raw_json,
                        }
                    })
                    .collect();
                (counts.dev_flags, rows)
            }
            "dev_crashes" => {
                let items = st
                    .store
                    .list_dev_crashes(status_opt, q, limit)
                    .map_err(|e| format!("failed to query dev_crashes: {e}"))?;
                let rows = items
                    .into_iter()
                    .map(|row| {
                        let mut meta = vec![format!("v{}", row.app_version), row.os.clone()];
                        if let Some(ref loc) = row.location {
                            meta.push(loc.clone());
                        }
                        if let Some(ref gh) = row.git_head {
                            meta.push(format!("@{gh}"));
                        }
                        if row.os_crash_path.is_some() {
                            meta.push(".ips attached".to_string());
                        }
                        let artifact_path =
                            resolve_dev_recorder_artifact_path(Some(&row.bundle_dir));
                        let raw_json = serde_json::to_value(&row).unwrap_or(serde_json::Value::Null);
                        MyDataTableRow {
                            id: row.id,
                            ts_ms: row.ts_ms,
                            primary_label: row.signature,
                            badge: row.kind,
                            status: Some(row.status),
                            summary: row.message,
                            meta,
                            artifact_path,
                            raw_json,
                        }
                    })
                    .collect();
                (counts.dev_crashes, rows)
            }
            "shortcut_usage_events" => {
                let items = st
                    .store
                    .list_shortcut_usage_events(q, limit)
                    .map_err(|e| format!("failed to query shortcut_usage_events: {e}"))?;
                let rows = items
                    .into_iter()
                    .map(|row| {
                        let mut meta = vec![
                            row.shortcut.clone(),
                            format!(
                                "{} {}",
                                row.key_count,
                                if row.key_count == 1 { "key" } else { "keys" }
                            ),
                        ];
                        if let Some(ref app) = row.app_name {
                            meta.push(app.clone());
                        }
                        let raw_json = serde_json::to_value(&row).unwrap_or(serde_json::Value::Null);
                        MyDataTableRow {
                            id: row.id,
                            ts_ms: row.ts_ms,
                            primary_label: row.action_id.clone(),
                            badge: row.trigger_kind.clone(),
                            status: None,
                            summary: format!("{} ({})", row.shortcut, row.action_id),
                            meta,
                            artifact_path: None,
                            raw_json,
                        }
                    })
                    .collect();
                (counts.shortcut_usage_events, rows)
            }
            "mcp_tool_events" => {
                let items = st
                    .store
                    .list_mcp_tool_events(q, limit)
                    .map_err(|e| format!("failed to query mcp_tool_events: {e}"))?;
                let rows = items
                    .into_iter()
                    .map(|row| {
                        let mut meta = vec![
                            format!("{:.1} ms", row.duration_ms),
                            format!("{} B", row.payload_bytes),
                        ];
                        if let Some(ref client) = row.client_name {
                            meta.push(client.clone());
                        }
                        if let Some(code) = row.error_code {
                            meta.push(format!("err {code}"));
                        }
                        let raw_json = serde_json::to_value(&row).unwrap_or(serde_json::Value::Null);
                        MyDataTableRow {
                            id: row.id,
                            ts_ms: row.ts_ms,
                            primary_label: row.tool_name.clone(),
                            badge: if row.ok { "ok".to_string() } else { "error".to_string() },
                            status: None,
                            summary: format!(
                                "{} ({:.1} ms, {} B)",
                                row.tool_name, row.duration_ms, row.payload_bytes
                            ),
                            meta,
                            artifact_path: None,
                            raw_json,
                        }
                    })
                    .collect();
                (counts.mcp_tool_events, rows)
            }
            "snapshots" => {
                let items = st.store.list_snapshots(limit.max(80));
                let rows = items
                    .into_iter()
                    .filter(|s| !s.redacted)
                    .filter(|s| {
                        text_matches_query(
                            &[
                                &s.window.app_name,
                                &s.window.window_title,
                                s.window.context_label.as_deref().unwrap_or(""),
                                &s.combined_text,
                            ],
                            q,
                        )
                    })
                    .take(limit)
                    .map(|snap| {
                        let snippet: String = snap
                            .combined_text
                            .lines()
                            .map(str::trim)
                            .filter(|l| !l.is_empty())
                            .take(2)
                            .collect::<Vec<_>>()
                            .join(" · ");
                        let summary = if snippet.chars().count() > 180 {
                            format!("{}…", snippet.chars().take(180).collect::<String>())
                        } else if snippet.is_empty() {
                            snap.window.window_title.clone()
                        } else {
                            snippet
                        };
                        let mut meta = Vec::new();
                        if !snap.window.window_title.trim().is_empty() {
                            meta.push(snap.window.window_title.clone());
                        }
                        if let Some(ref ctx) = snap.window.context_label {
                            meta.push(ctx.clone());
                        }
                        let artifact_path = snap.screenshot_path.clone();
                        let raw_json = serde_json::json!({
                            "id": snap.id,
                            "timestamp": snap.timestamp.to_rfc3339(),
                            "appName": snap.window.app_name,
                            "windowTitle": snap.window.window_title,
                            "url": snap.window.url,
                            "contextLabel": snap.window.context_label,
                            "screenshotPath": snap.screenshot_path,
                            "combinedTextChars": snap.combined_text.chars().count(),
                            "combinedTextPreview": summary,
                        });
                        MyDataTableRow {
                            id: snap.id.to_string(),
                            ts_ms: snap.timestamp.timestamp_millis(),
                            primary_label: snap.window.app_name,
                            badge: "snapshot".to_string(),
                            status: None,
                            summary,
                            meta,
                            artifact_path,
                            raw_json,
                        }
                    })
                    .collect();
                (counts.snapshots, rows)
            }
            "transcripts" => {
                let items = st.store.recent_transcripts(limit.max(80));
                let rows = items
                    .into_iter()
                    .filter(|t| {
                        text_matches_query(
                            &[t.speaker_label.as_deref().unwrap_or(""), &t.text],
                            q,
                        )
                    })
                    .take(limit)
                    .map(|tr| {
                        let speaker = tr
                            .speaker_label
                            .clone()
                            .unwrap_or_else(|| format!("{:?}", tr.speaker));
                        let source = format!("{:?}", tr.source);
                        let raw_json = serde_json::to_value(&tr).unwrap_or(serde_json::Value::Null);
                        MyDataTableRow {
                            id: tr.id.to_string(),
                            ts_ms: tr.timestamp.timestamp_millis(),
                            primary_label: speaker,
                            badge: source,
                            status: None,
                            summary: tr.text.trim().to_string(),
                            meta: Vec::new(),
                            artifact_path: None,
                            raw_json,
                        }
                    })
                    .collect();
                (counts.transcripts, rows)
            }
            "clips" => {
                let items = st.store.list_saved_clips(limit.max(80));
                let rows = items
                    .into_iter()
                    .filter(|c| text_matches_query(&[&c.title, &c.kind, &c.folder_path], q))
                    .take(limit)
                    .map(|clip| {
                        let meta = vec![
                            format!("{} snaps", clip.snapshot_count),
                            format!("{} transcripts", clip.transcript_count),
                        ];
                        let artifact_path = Some(clip.folder_path.clone());
                        let raw_json = serde_json::to_value(&clip).unwrap_or(serde_json::Value::Null);
                        MyDataTableRow {
                            id: clip.id,
                            ts_ms: clip.ended_at.timestamp_millis(),
                            primary_label: clip.title.clone(),
                            badge: clip.kind,
                            status: None,
                            summary: clip.folder_path,
                            meta,
                            artifact_path,
                            raw_json,
                        }
                    })
                    .collect();
                (counts.clips, rows)
            }
            "transcript_sessions" => {
                let q_opt = q.map(str::trim).filter(|s| !s.is_empty());
                let items = st.store.list_transcript_sessions(limit, q_opt);
                let rows = items
                    .into_iter()
                    .map(|sess| {
                        let mut meta = vec![
                            format!("{}w", sess.word_count),
                            format!("{} segs", sess.segment_count),
                        ];
                        if sess.duration_secs >= 60 {
                            meta.push(format!(
                                "{}m {}s",
                                sess.duration_secs / 60,
                                sess.duration_secs % 60
                            ));
                        } else if sess.duration_secs > 0 {
                            meta.push(format!("{}s", sess.duration_secs));
                        }
                        if sess.resumed_count > 0 {
                            meta.push(format!("resumed ×{}", sess.resumed_count));
                        }
                        if !sess.speakers.is_empty() {
                            meta.push(sess.speakers.join(", "));
                        }
                        let summary_text = if sess.preview_text.is_empty() {
                            sess.title.clone()
                        } else {
                            sess.preview_text.clone()
                        };
                        let raw_json =
                            serde_json::to_value(&sess).unwrap_or(serde_json::Value::Null);
                        MyDataTableRow {
                            id: sess.id,
                            ts_ms: sess.ended_at_ms,
                            primary_label: sess.title,
                            badge: sess.source_kind.as_str().to_string(),
                            status: Some(if sess.is_active {
                                "active".to_string()
                            } else {
                                sess.cutoff_reason.as_str().to_string()
                            }),
                            summary: summary_text,
                            meta,
                            artifact_path: sess.markdown_path,
                            raw_json,
                        }
                    })
                    .collect();
                (counts.transcript_sessions, rows)
            }
            "work_episodes" => {
                let share_filter = status
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && *s != "all");
                let q_opt = q.map(str::trim).filter(|s| !s.is_empty());
                let items = st
                    .store
                    .list_work_episodes(share_filter, q_opt, limit)
                    .map_err(|e| format!("failed to query work_episodes: {e}"))?;
                let rows = items
                    .into_iter()
                    .map(|ep| {
                        let duration_secs =
                            ((ep.ended_at_ms - ep.started_at_ms).max(0) / 1_000) as u64;
                        let mut meta = Vec::new();
                        if let Some(ref proj) = ep.workspace_project {
                            meta.push(proj.clone());
                        }
                        meta.push(format!("{} events", ep.event_count));
                        if ep.dictation_count > 0 {
                            meta.push(format!("{} dict", ep.dictation_count));
                        }
                        if ep.ask_count > 0 {
                            meta.push(format!("{} ask", ep.ask_count));
                        }
                        if ep.friction_count > 0 {
                            meta.push(format!("{} friction", ep.friction_count));
                        }
                        if ep.flag_count > 0 {
                            meta.push(format!("{} flag", ep.flag_count));
                        }
                        if duration_secs >= 60 {
                            meta.push(format!("{}m {}s", duration_secs / 60, duration_secs % 60));
                        } else if duration_secs > 0 {
                            meta.push(format!("{duration_secs}s"));
                        }
                        let raw_json = serde_json::to_value(&ep).unwrap_or(serde_json::Value::Null);
                        MyDataTableRow {
                            id: ep.id,
                            ts_ms: ep.ended_at_ms,
                            primary_label: ep.primary_app,
                            badge: ep.apps.join(" → "),
                            status: Some(ep.share_state),
                            summary: ep.title,
                            meta,
                            artifact_path: None,
                            raw_json,
                        }
                    })
                    .collect();
                (counts.work_episodes, rows)
            }
            "work_events" => {
                let q_opt = q.map(str::trim).filter(|s| !s.is_empty());
                let items = st
                    .store
                    .list_work_events(q_opt, limit)
                    .map_err(|e| format!("failed to query work_events: {e}"))?;
                let rows = items
                    .into_iter()
                    .map(|ev| {
                        let mut meta = vec![format!("#{}", ev.seq)];
                        if let Some(ref ctx) = ev.context_label {
                            meta.push(ctx.clone());
                        }
                        if let Some(ref dom) = ev.url_domain {
                            meta.push(dom.clone());
                        }
                        if let Some(ref act) = ev.trigger_action {
                            meta.push(act.clone());
                        }
                        let raw_json = serde_json::to_value(&ev).unwrap_or(serde_json::Value::Null);
                        MyDataTableRow {
                            id: ev.id,
                            ts_ms: ev.ts_ms,
                            primary_label: ev.app_name,
                            badge: ev.kind,
                            status: None,
                            summary: ev.summary,
                            meta,
                            artifact_path: None,
                            raw_json,
                        }
                    })
                    .collect();
                (counts.work_events, rows)
            }
            other => {
                return Err(format!("unknown memory.db table: {other}"));
            }
        };

        Ok(MyDataTablePage {
            table,
            total_count,
            rows,
        })
    })
    .await
    .map_err(|e| format!("db table query worker error: {e}"))?
}

#[tauri::command]
pub async fn set_friction_signal_status(
    state: State<'_, AppState>,
    id: String,
    status: String,
) -> Result<bool, String> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        st.store
            .update_dev_friction_signal_status(&id, &status)
            .map_err(|e| format!("failed to update friction signal status: {e}"))
    })
    .await
    .map_err(|e| format!("friction signal status worker error: {e}"))?
}

#[tauri::command]
pub async fn set_crash_status(
    state: State<'_, AppState>,
    id: String,
    status: String,
) -> Result<bool, String> {
    let normalized = match status.trim().to_ascii_lowercase().as_str() {
        "open" => "open",
        "resolved" => "resolved",
        "ignored" => "ignored",
        other => return Err(format!("invalid crash status: {other}")),
    };
    let st = state.inner().clone();
    let status_owned = normalized.to_string();
    tokio::task::spawn_blocking(move || {
        st.store
            .update_dev_crash_status(&id, &status_owned)
            .map_err(|e| format!("failed to update crash status: {e}"))
    })
    .await
    .map_err(|e| format!("crash status worker error: {e}"))?
}

#[tauri::command]
pub async fn list_my_data_work_episodes(
    state: State<'_, AppState>,
    share_state: Option<String>,
    query: Option<String>,
    limit: Option<usize>,
) -> Result<Vec<context_engine::WorkEpisodeRow>, String> {
    let st = state.inner().clone();
    let limit = limit.unwrap_or(40).clamp(1, 200);
    tokio::task::spawn_blocking(move || {
        let share_filter = share_state
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "all");
        let q = query.as_deref().map(str::trim).filter(|s| !s.is_empty());
        st.store
            .list_work_episodes(share_filter, q, limit)
            .map_err(|e| format!("failed to list work episodes: {e}"))
    })
    .await
    .map_err(|e| format!("work episodes worker error: {e}"))?
}

#[tauri::command]
pub async fn get_my_data_work_episode(
    state: State<'_, AppState>,
    episode_id: String,
) -> Result<Option<context_engine::WorkEpisodeDetail>, String> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        st.store
            .get_work_episode_detail(&episode_id)
            .map_err(|e| format!("failed to load work episode detail: {e}"))
    })
    .await
    .map_err(|e| format!("work episode detail worker error: {e}"))?
}

#[tauri::command]
pub async fn set_work_episode_share_state(
    state: State<'_, AppState>,
    episode_id: String,
    share_state: String,
) -> Result<bool, String> {
    let st = state.inner().clone();
    let user_id = st.settings.read().connected_user_id().map(str::to_string);
    tokio::task::spawn_blocking(move || {
        st.store
            .update_work_episode_share_state(&episode_id, &share_state, user_id.as_deref())
            .map_err(|e| format!("failed to update work episode share_state: {e}"))
    })
    .await
    .map_err(|e| format!("work episode share_state worker error: {e}"))?
}

#[tauri::command]
pub async fn connect_trace_account(
    state: State<'_, AppState>,
    provider: Option<String>,
    email: Option<String>,
    display_name: Option<String>,
    user_id: Option<String>,
) -> Result<shared_types::AppSettings, String> {
    let auth_provider = match provider
        .as_deref()
        .map(str::trim)
        .unwrap_or("google")
        .to_ascii_lowercase()
        .as_str()
    {
        "google" => shared_types::AccountAuthProvider::Google,
        "github" => shared_types::AccountAuthProvider::Github,
        "custom" => shared_types::AccountAuthProvider::Custom,
        other => return Err(format!("unsupported account auth provider: {other}")),
    };

    let clean_email = email
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if let Some(ref em) = clean_email {
        if !em.contains('@') || em.len() < 5 {
            return Err("Please enter a valid account email address.".to_string());
        }
    }

    let explicit_uid = user_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let resolved_uid = match (explicit_uid, clean_email.as_deref()) {
        (Some(uid), _) => uid,
        (None, Some(em)) => shared_types::derive_opaque_user_id(&auth_provider, em),
        (None, None) => {
            return Err("Provide an account email or userId to connect your account.".to_string());
        }
    };

    let clean_display_name = display_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let profile = shared_types::AccountProfile {
        user_id: resolved_uid,
        provider: auth_provider,
        email: clean_email,
        display_name: clean_display_name,
        connected_at_ms: chrono::Utc::now().timestamp_millis(),
    };

    let st = state.inner().clone();
    let updated = {
        let mut guard = st.settings.write();
        guard.account = Some(profile);
        guard.clone()
    };
    let settings_lock = st.settings.clone();
    tokio::task::spawn_blocking(move || crate::settings_io::save_latest_settings(&settings_lock))
        .await
        .map_err(|e| format!("save account worker error: {e}"))?
        .map_err(|e| format!("failed to persist connected account: {e}"))?;

    Ok(updated)
}

#[tauri::command]
pub async fn disconnect_trace_account(
    state: State<'_, AppState>,
) -> Result<shared_types::AppSettings, String> {
    let st = state.inner().clone();
    let updated = {
        let mut guard = st.settings.write();
        guard.account = None;
        // All granular cloud consent purposes are strictly tied to a connected account userId.
        guard.trace_sharing.revoke_all();
        guard.clone()
    };
    let settings_lock = st.settings.clone();
    tokio::task::spawn_blocking(move || crate::settings_io::save_latest_settings(&settings_lock))
        .await
        .map_err(|e| format!("disconnect account worker error: {e}"))?
        .map_err(|e| format!("failed to persist account sign-out: {e}"))?;

    Ok(updated)
}

#[tauri::command]
pub async fn set_trace_sharing_config(
    state: State<'_, AppState>,
    config: shared_types::TraceSharingConfig,
) -> Result<shared_types::AppSettings, String> {
    let st = state.inner().clone();
    let updated = {
        let mut guard = st.settings.write();
        let any_purpose = config.has_any_consented_purpose();
        if (any_purpose || config.opt_in_enabled) && guard.connected_user_id().is_none() {
            return Err(
                "Connect an account (userId) before enabling any cloud consent purpose."
                    .to_string(),
            );
        }
        if config.opt_in_enabled && !any_purpose {
            return Err(
                "Select at least one explicit consent purpose (Cloud Sync, Product Analytics, or Model Training)."
                    .to_string(),
            );
        }

        let prev = &guard.trace_sharing;
        let prev_last_export = prev.last_exported_at_ms;
        let current_policy = shared_types::CLOUD_CONSENT_POLICY_VERSION;
        let same_purposes_and_policy = prev.cloud_sync == config.cloud_sync
            && prev.product_analytics == config.product_analytics
            && prev.model_training == config.model_training
            && prev.policy_version.as_deref() == Some(current_policy)
            && prev
                .consented_at
                .as_deref()
                .map(str::trim)
                .is_some_and(|s| !s.is_empty());

        let (policy_version, consented_at, consented_at_ms) = if !any_purpose {
            (None, None, None)
        } else if same_purposes_and_policy {
            (
                prev.policy_version.clone(),
                prev.consented_at.clone(),
                prev.consented_at_ms,
            )
        } else {
            let now = chrono::Utc::now();
            (
                Some(current_policy.to_string()),
                Some(now.to_rfc3339()),
                Some(now.timestamp_millis()),
            )
        };

        guard.trace_sharing = shared_types::TraceSharingConfig {
            opt_in_enabled: any_purpose,
            cloud_sync: config.cloud_sync,
            product_analytics: config.product_analytics,
            model_training: config.model_training,
            policy_version,
            consented_at,
            consented_at_ms,
            include_dictation_text: config.include_dictation_text,
            scrub_pii_and_paths: config.scrub_pii_and_paths,
            last_exported_at_ms: config.last_exported_at_ms.or(prev_last_export),
        };
        guard.clone()
    };
    let settings_lock = st.settings.clone();
    tokio::task::spawn_blocking(move || crate::settings_io::save_latest_settings(&settings_lock))
        .await
        .map_err(|e| format!("trace sharing config worker error: {e}"))?
        .map_err(|e| format!("failed to persist trace sharing config: {e}"))?;

    Ok(updated)
}

#[tauri::command]
pub async fn preview_my_data_trace_export(
    state: State<'_, AppState>,
) -> Result<context_engine::TraceExportPreview, String> {
    let st = state.inner().clone();
    let (user_id, opt_in_enabled, opts) = {
        let guard = st.settings.read();
        (
            guard.connected_user_id().map(str::to_string),
            guard.trace_sharing_effectively_enabled(),
            context_engine::TraceExportOptions {
                include_dictation_text: guard.trace_sharing.include_dictation_text,
                scrub_pii_and_paths: guard.trace_sharing.scrub_pii_and_paths,
                consent: guard.trace_sharing_consent_stamp(),
            },
        )
    };
    tokio::task::spawn_blocking(move || {
        st.store
            .preview_approved_trace_export(user_id.as_deref(), opt_in_enabled, &opts)
            .map_err(|e| format!("failed to build trace export preview: {e}"))
    })
    .await
    .map_err(|e| format!("trace export preview worker error: {e}"))?
}

#[tauri::command]
pub async fn export_my_data_work_traces(
    state: State<'_, AppState>,
) -> Result<context_engine::TraceExportResult, String> {
    let st = state.inner().clone();
    let (user_id, auth_provider, opts) = {
        let guard = st.settings.read();
        let Some(acct) = guard.account.as_ref() else {
            return Err("Connect an account before exporting opt-in work traces.".to_string());
        };
        let uid = acct.user_id.trim();
        if uid.is_empty() {
            return Err("Connected account is missing a valid userId.".to_string());
        }
        if !guard.trace_sharing_effectively_enabled() {
            return Err(
                "Enable at least one explicit consent purpose (Cloud Sync, Product Analytics, or Model Training) before exporting your approved work traces."
                    .to_string(),
            );
        }
        let mut consent = guard.trace_sharing_consent_stamp();
        if consent
            .consented_at
            .as_deref()
            .map(str::trim)
            .is_none_or(str::is_empty)
        {
            consent.consented_at = Some(chrono::Utc::now().to_rfc3339());
        }
        (
            uid.to_string(),
            acct.provider.as_str().to_string(),
            context_engine::TraceExportOptions {
                include_dictation_text: guard.trace_sharing.include_dictation_text,
                scrub_pii_and_paths: guard.trace_sharing.scrub_pii_and_paths,
                consent,
            },
        )
    };

    let exports_root = hud_data_root_dir().join("trace-exports");
    let store = st.store.clone();
    let result = tokio::task::spawn_blocking(move || {
        store
            .export_approved_work_traces(&exports_root, &user_id, &auth_provider, &opts)
            .map_err(|e| format!("{e}"))
    })
    .await
    .map_err(|e| format!("trace export worker error: {e}"))??;

    {
        let mut guard = st.settings.write();
        guard.trace_sharing.last_exported_at_ms = Some(result.manifest.exported_at_ms);
    }
    let settings_lock = st.settings.clone();
    let _ = tokio::task::spawn_blocking(move || {
        crate::settings_io::save_latest_settings(&settings_lock)
    })
    .await;

    Ok(result)
}

#[tauri::command]
pub async fn refresh_adaptive_profile(
    state: State<'_, AppState>,
) -> Result<AdaptiveUserProfile, String> {
    let store = state.user_profile.clone();
    tokio::task::spawn_blocking(move || store.refresh_from_disk())
        .await
        .map_err(|e| format!("adaptive profile refresh worker error: {e}"))
}

#[tauri::command]
pub async fn update_adaptive_profile_overrides(
    state: State<'_, AppState>,
    overrides: UserProfileOverrides,
) -> Result<AdaptiveUserProfile, String> {
    let store = state.user_profile.clone();
    tokio::task::spawn_blocking(move || store.update_overrides(overrides))
        .await
        .map_err(|e| format!("adaptive profile update worker error: {e}"))
}

#[tauri::command]
pub async fn reset_adaptive_profile(
    state: State<'_, AppState>,
) -> Result<AdaptiveUserProfile, String> {
    let store = state.user_profile.clone();
    tokio::task::spawn_blocking(move || store.reset())
        .await
        .map_err(|e| format!("adaptive profile reset worker error: {e}"))
}
