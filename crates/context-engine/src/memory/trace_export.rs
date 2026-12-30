//! Scrubbed opt-in export bundles & live redaction preview for curated `work_episodes`.
//!
//! Exports ONLY episodes explicitly marked `share_state = 'approved'` in `memory.db`, keyed by
//! the connected account's opaque `user_id` (never raw email), with deterministic secret, email,
//! IP, and local home-path scrubbing.

use std::borrow::Cow;
use std::path::Path;
use std::sync::OnceLock;

use chrono::Utc;
use regex::Regex;
use serde::{Deserialize, Serialize};
use shared_types::redact::redact_secrets_and_pii;
use shared_types::{
    is_local_only_biometric_artifact, sha256_hex, ConsentStamp, LOCAL_ONLY_BIOMETRIC_FILENAMES,
};

use super::work_traces::{WorkEpisodeDetail, WorkEpisodeRow, WorkEventRow};

const MAX_REDACTION_SAMPLES: usize = 6;
const MAX_SAMPLE_CHARS: usize = 160;
pub const TRACE_EXPORT_SCHEMA_VERSION: u32 = 2;

/// Returns `true` if `path` is eligible for future cloud sync or trace export.
/// Strictly rejects local-only biometric stores (such as `voiceprints.json`) regardless of
/// which cloud consent purpose flags are enabled.
pub fn is_cloud_sync_eligible_path(path: &Path) -> bool {
    !is_local_only_biometric_artifact(&path.to_string_lossy())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TraceExportOptions {
    pub include_dictation_text: bool,
    pub scrub_pii_and_paths: bool,
    #[serde(default)]
    pub consent: ConsentStamp,
}

impl Default for TraceExportOptions {
    fn default() -> Self {
        Self {
            include_dictation_text: true,
            scrub_pii_and_paths: true,
            consent: ConsentStamp::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TraceRedactionSample {
    pub episode_id: String,
    pub event_seq: Option<usize>,
    pub field: String,
    pub before: String,
    pub after: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkEpisodeExportRecord {
    pub schema_version: u32,
    pub user_id: String,
    pub consent: ConsentStamp,
    pub episode: WorkEpisodeRow,
    pub events: Vec<WorkEventRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TraceExportPreview {
    pub user_id: Option<String>,
    pub opt_in_enabled: bool,
    pub consent: ConsentStamp,
    pub approved_episode_count: usize,
    pub total_event_count: usize,
    pub redaction_count: usize,
    pub redaction_samples: Vec<TraceRedactionSample>,
    pub sample_jsonl_line: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TraceExportManifest {
    pub schema_version: u32,
    pub exported_at_ms: i64,
    pub user_id: String,
    pub auth_provider: String,
    pub consent: ConsentStamp,
    /// Always `true` — biometric voiceprints (`voiceprints.json`) remain strictly on-device
    /// even when cloud sync or trace export is enabled.
    pub biometric_voiceprints_excluded: bool,
    pub excluded_local_only_files: Vec<String>,
    pub episode_count: usize,
    pub event_count: usize,
    pub redaction_count: usize,
    pub include_dictation_text: bool,
    pub scrub_pii_and_paths: bool,
    pub episodes_jsonl_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TraceExportResult {
    pub export_dir: String,
    pub manifest_path: String,
    pub jsonl_path: String,
    pub manifest: TraceExportManifest,
}

fn email_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b").expect("valid email regex")
    })
}

fn unix_home_path_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"/(?:Users|home)/[^/\s"'`<>:)]+"#).expect("valid unix home path regex")
    })
}

fn windows_home_path_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"[A-Za-z]:\\Users\\[^\\\s"'`<>:)]+"#).expect("valid windows home path regex")
    })
}

fn ipv4_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b").expect("valid ipv4 regex")
    })
}

fn clip_preview(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= MAX_SAMPLE_CHARS {
        trimmed.to_string()
    } else {
        let mut out: String = trimmed.chars().take(MAX_SAMPLE_CHARS).collect();
        out.push('…');
        out
    }
}

/// Scrubs secrets, API keys, JWTs, emails, local home-directory paths, and non-loopback IPv4
/// addresses from trace text. Returns `(scrubbed_text, redaction_count)`.
pub fn scrub_trace_text(input: &str) -> (String, usize) {
    if input.is_empty() {
        return (String::new(), 0);
    }

    let mut hits = 0usize;
    let first = redact_secrets_and_pii(input);
    if first != input {
        hits += 1;
    }

    let mut text: Cow<'_, str> = Cow::Owned(first);

    if text.contains('@') {
        let count = email_re().find_iter(&text).count();
        if count > 0 {
            hits += count;
            text = Cow::Owned(email_re().replace_all(&text, "[REDACTED_EMAIL]").into_owned());
        }
    }

    if text.contains("/Users/") || text.contains("/home/") {
        let count = unix_home_path_re().find_iter(&text).count();
        if count > 0 {
            hits += count;
            text = Cow::Owned(unix_home_path_re().replace_all(&text, "~").into_owned());
        }
    }

    if text.contains("\\Users\\") {
        let count = windows_home_path_re().find_iter(&text).count();
        if count > 0 {
            hits += count;
            text = Cow::Owned(windows_home_path_re().replace_all(&text, "~").into_owned());
        }
    }

    if text.contains('.') {
        let mut ip_hits = 0usize;
        let replaced = ipv4_re().replace_all(&text, |caps: &regex::Captures<'_>| {
            let octets = (
                caps[1].parse::<u16>().ok(),
                caps[2].parse::<u16>().ok(),
                caps[3].parse::<u16>().ok(),
                caps[4].parse::<u16>().ok(),
            );
            match octets {
                (Some(a), Some(b), Some(c), Some(d)) if a <= 255 && b <= 255 && c <= 255 && d <= 255 => {
                    if (a == 127 && b == 0 && c == 0 && d == 1)
                        || (a == 0 && b == 0 && c == 0 && d == 0)
                    {
                        caps[0].to_string()
                    } else {
                        ip_hits += 1;
                        "[REDACTED_IP]".to_string()
                    }
                }
                _ => caps[0].to_string(),
            }
        });
        if ip_hits > 0 {
            hits += ip_hits;
            text = Cow::Owned(replaced.into_owned());
        }
    }

    (text.into_owned(), hits)
}

/// Unconditionally removes any biometric voiceprint / speaker-embedding keys or `voiceprints.json`
/// references from JSON metadata before export or cloud sync — even when `scrub_pii_and_paths` is off.
fn strip_biometric_json_fields(val: &mut serde_json::Value) -> usize {
    match val {
        serde_json::Value::String(s) => {
            if is_local_only_biometric_artifact(s) {
                *s = "[EXCLUDED_LOCAL_ONLY_BIOMETRIC]".to_string();
                1
            } else {
                0
            }
        }
        serde_json::Value::Array(items) => items.iter_mut().map(strip_biometric_json_fields).sum(),
        serde_json::Value::Object(map) => {
            let mut removed = 0usize;
            map.retain(|k, _| {
                if is_local_only_biometric_artifact(k) {
                    removed += 1;
                    false
                } else {
                    true
                }
            });
            for v in map.values_mut() {
                removed += strip_biometric_json_fields(v);
            }
            removed
        }
        _ => 0,
    }
}

fn scrub_json_value(val: &mut serde_json::Value) -> usize {
    match val {
        serde_json::Value::String(s) => {
            let (clean, hits) = scrub_trace_text(s);
            if hits > 0 {
                *s = clean;
            }
            hits
        }
        serde_json::Value::Array(items) => items.iter_mut().map(scrub_json_value).sum(),
        serde_json::Value::Object(map) => map.values_mut().map(scrub_json_value).sum(),
        _ => 0,
    }
}

fn build_scrubbed_records_from_details(
    details: Vec<WorkEpisodeDetail>,
    user_id: &str,
    options: &TraceExportOptions,
) -> (Vec<WorkEpisodeExportRecord>, usize, Vec<TraceRedactionSample>) {
    let mut records = Vec::with_capacity(details.len());
    let mut total_redactions = 0usize;
    let mut samples: Vec<TraceRedactionSample> = Vec::new();

    for mut detail in details {
        // Always stamp the connected account's opaque userId on the exported episode.
        detail.episode.user_id = Some(user_id.to_string());

        if options.scrub_pii_and_paths {
            let (clean_title, hits) = scrub_trace_text(&detail.episode.title);
            if hits > 0 {
                total_redactions += hits;
                if samples.len() < MAX_REDACTION_SAMPLES {
                    samples.push(TraceRedactionSample {
                        episode_id: detail.episode.id.clone(),
                        event_seq: None,
                        field: "episode.title".to_string(),
                        before: clip_preview(&detail.episode.title),
                        after: clip_preview(&clean_title),
                    });
                }
                detail.episode.title = clean_title;
            }
            if let Some(ref proj) = detail.episode.workspace_project {
                let (clean_proj, proj_hits) = scrub_trace_text(proj);
                if proj_hits > 0 {
                    total_redactions += proj_hits;
                    if samples.len() < MAX_REDACTION_SAMPLES {
                        samples.push(TraceRedactionSample {
                            episode_id: detail.episode.id.clone(),
                            event_seq: None,
                            field: "episode.workspaceProject".to_string(),
                            before: clip_preview(proj),
                            after: clip_preview(&clean_proj),
                        });
                    }
                    detail.episode.workspace_project = Some(clean_proj);
                }
            }
        }

        for ev in &mut detail.events {
            let is_text_event = matches!(
                ev.kind.as_str(),
                "dictation" | "ask" | "anchor_qa" | "call" | "friction" | "flag"
            );
            if !options.include_dictation_text && is_text_event {
                if !ev.summary.is_empty() {
                    ev.summary = "[TEXT_OMITTED]".to_string();
                }
            } else if options.scrub_pii_and_paths {
                let (clean_summary, hits) = scrub_trace_text(&ev.summary);
                if hits > 0 {
                    total_redactions += hits;
                    if samples.len() < MAX_REDACTION_SAMPLES {
                        samples.push(TraceRedactionSample {
                            episode_id: detail.episode.id.clone(),
                            event_seq: Some(ev.seq),
                            field: "event.summary".to_string(),
                            before: clip_preview(&ev.summary),
                            after: clip_preview(&clean_summary),
                        });
                    }
                    ev.summary = clean_summary;
                }
            }

            if options.scrub_pii_and_paths {
                if let Some(ref title) = ev.window_title {
                    let (clean, hits) = scrub_trace_text(title);
                    if hits > 0 {
                        total_redactions += hits;
                        if samples.len() < MAX_REDACTION_SAMPLES {
                            samples.push(TraceRedactionSample {
                                episode_id: detail.episode.id.clone(),
                                event_seq: Some(ev.seq),
                                field: "event.windowTitle".to_string(),
                                before: clip_preview(title),
                                after: clip_preview(&clean),
                            });
                        }
                        ev.window_title = Some(clean);
                    }
                }
                if let Some(ref ctx) = ev.context_label {
                    let (clean, hits) = scrub_trace_text(ctx);
                    if hits > 0 {
                        total_redactions += hits;
                        if samples.len() < MAX_REDACTION_SAMPLES {
                            samples.push(TraceRedactionSample {
                                episode_id: detail.episode.id.clone(),
                                event_seq: Some(ev.seq),
                                field: "event.contextLabel".to_string(),
                                before: clip_preview(ctx),
                                after: clip_preview(&clean),
                            });
                        }
                        ev.context_label = Some(clean);
                    }
                }
                if let Some(ref url_domain) = ev.url_domain {
                    let (clean, hits) = scrub_trace_text(url_domain);
                    if hits > 0 {
                        total_redactions += hits;
                        if samples.len() < MAX_REDACTION_SAMPLES {
                            samples.push(TraceRedactionSample {
                                episode_id: detail.episode.id.clone(),
                                event_seq: Some(ev.seq),
                                field: "event.urlDomain".to_string(),
                                before: clip_preview(url_domain),
                                after: clip_preview(&clean),
                            });
                        }
                        ev.url_domain = Some(clean);
                    }
                }
                if let Some(ref url_path) = ev.url_path {
                    let (clean, hits) = scrub_trace_text(url_path);
                    if hits > 0 {
                        total_redactions += hits;
                        if samples.len() < MAX_REDACTION_SAMPLES {
                            samples.push(TraceRedactionSample {
                                episode_id: detail.episode.id.clone(),
                                event_seq: Some(ev.seq),
                                field: "event.urlPath".to_string(),
                                before: clip_preview(url_path),
                                after: clip_preview(&clean),
                            });
                        }
                        ev.url_path = Some(clean);
                    }
                }
                total_redactions += scrub_json_value(&mut ev.metadata);
            }
            // Biometric voiceprint embeddings / `voiceprints.json` references are ALWAYS excluded,
            // regardless of PII scrubbing toggle or cloud consent purposes.
            total_redactions += strip_biometric_json_fields(&mut ev.metadata);
        }

        records.push(WorkEpisodeExportRecord {
            schema_version: TRACE_EXPORT_SCHEMA_VERSION,
            user_id: user_id.to_string(),
            consent: options.consent.clone(),
            episode: detail.episode,
            events: detail.events,
        });
    }

    (records, total_redactions, samples)
}

/// Builds a read-only preview of what an opt-in export of `'approved'` episodes would contain,
/// including exact redaction counts, versioned consent stamp, and before/after samples
/// (runs without holding `self.db`).
pub(crate) fn preview_approved_trace_export_from_details(
    details: Vec<WorkEpisodeDetail>,
    user_id: Option<&str>,
    opt_in_enabled: bool,
    options: &TraceExportOptions,
) -> anyhow::Result<TraceExportPreview> {
    let clean_uid = user_id.map(str::trim).filter(|s| !s.is_empty());
    let preview_uid = clean_uid.unwrap_or("usr_preview_unlinked");
    let effective_opt_in =
        opt_in_enabled && clean_uid.is_some() && !options.consent.consented_purposes.is_empty();
    let effective_consent = if effective_opt_in {
        options.consent.clone()
    } else {
        ConsentStamp {
            policy_version: options.consent.policy_version.clone(),
            consented_purposes: Vec::new(),
            consented_at: None,
        }
    };
    let preview_opts = TraceExportOptions {
        include_dictation_text: options.include_dictation_text,
        scrub_pii_and_paths: options.scrub_pii_and_paths,
        consent: effective_consent.clone(),
    };
    let (records, redaction_count, redaction_samples) =
        build_scrubbed_records_from_details(details, preview_uid, &preview_opts);

    let approved_episode_count = records.len();
    let total_event_count: usize = records.iter().map(|r| r.events.len()).sum();
    let sample_jsonl_line = records
        .first()
        .and_then(|r| serde_json::to_string(r).ok());

    Ok(TraceExportPreview {
        user_id: clean_uid.map(str::to_string),
        opt_in_enabled: effective_opt_in,
        consent: effective_consent,
        approved_episode_count,
        total_event_count,
        redaction_count,
        redaction_samples,
        sample_jsonl_line,
    })
}

fn sanitize_dir_segment(s: &str) -> String {
    let cleaned: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(36)
        .collect();
    if cleaned.is_empty() {
        "user".to_string()
    } else {
        cleaned
    }
}

/// Exports all `'approved'` work episodes into a scrubbed JSONL bundle directory
/// (`<exports_root>/<timestamp>-<user_id>/{manifest.json,episodes.jsonl}`).
///
/// Runs entirely without holding `ContextStore`'s SQLite mutex.
pub(crate) fn export_approved_work_traces_from_details(
    details: Vec<WorkEpisodeDetail>,
    exports_root: &Path,
    user_id: &str,
    auth_provider: &str,
    options: &TraceExportOptions,
) -> anyhow::Result<TraceExportResult> {
    let clean_uid = user_id.trim();
    if clean_uid.is_empty() {
        anyhow::bail!("A connected account userId is required before exporting opt-in work traces.");
    }
    if !options.consent.is_valid_for_export() {
        anyhow::bail!(
            "A versioned consent stamp (policyVersion, at least one consentedPurpose, and consentedAt) is required before exporting work traces."
        );
    }

    let (records, redaction_count, _samples) =
        build_scrubbed_records_from_details(details, clean_uid, options);
    if records.is_empty() {
        anyhow::bail!(
            "No approved work episodes to export. Mark at least one episode as Approved first."
        );
    }

    let event_count: usize = records.iter().map(|r| r.events.len()).sum();
    let mut jsonl_buf = String::new();
    for rec in &records {
        let line = serde_json::to_string(rec)?;
        jsonl_buf.push_str(&line);
        jsonl_buf.push('\n');
    }

    let now = Utc::now();
    let exported_at_ms = now.timestamp_millis();
    let folder_name = format!(
        "{}-{}",
        now.format("%Y%m%d-%H%M%S"),
        sanitize_dir_segment(clean_uid)
    );
    let export_dir = exports_root.join(folder_name);
    create_private_dir_all(&export_dir)?;

    let jsonl_path = export_dir.join("episodes.jsonl");
    write_private_bytes(&jsonl_path, jsonl_buf.as_bytes())?;

    let manifest = TraceExportManifest {
        schema_version: TRACE_EXPORT_SCHEMA_VERSION,
        exported_at_ms,
        user_id: clean_uid.to_string(),
        auth_provider: auth_provider.trim().to_string(),
        consent: options.consent.clone(),
        biometric_voiceprints_excluded: true,
        excluded_local_only_files: LOCAL_ONLY_BIOMETRIC_FILENAMES
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        episode_count: records.len(),
        event_count,
        redaction_count,
        include_dictation_text: options.include_dictation_text,
        scrub_pii_and_paths: options.scrub_pii_and_paths,
        episodes_jsonl_sha256: sha256_hex(jsonl_buf.as_bytes()),
    };

    let manifest_path = export_dir.join("manifest.json");
    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    write_private_bytes(&manifest_path, manifest_json.as_bytes())?;

    Ok(TraceExportResult {
        export_dir: export_dir.to_string_lossy().to_string(),
        manifest_path: manifest_path.to_string_lossy().to_string(),
        jsonl_path: jsonl_path.to_string_lossy().to_string(),
        manifest,
    })
}

fn create_private_dir_all(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

fn write_private_bytes(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(path)?;
    file.write_all(bytes)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use shared_types::{CloudConsentPurpose, CLOUD_CONSENT_POLICY_VERSION};

    #[test]
    fn biometric_voiceprints_are_excluded_from_cloud_sync_and_trace_exports_even_with_all_purposes()
    {
        // Cloud sync path filter always rejects voiceprints.json and accepts non-biometric files.
        assert!(!is_cloud_sync_eligible_path(Path::new(
            "/Users/dev/Library/Application Support/bugle/voiceprints.json"
        )));
        assert!(!is_cloud_sync_eligible_path(Path::new("voiceprints.json")));
        assert!(is_cloud_sync_eligible_path(Path::new(
            "/Users/dev/Library/Application Support/bugle/settings.json"
        )));
        assert!(is_cloud_sync_eligible_path(Path::new("episodes.jsonl")));

        let detail = WorkEpisodeDetail {
            schema_version: TRACE_EXPORT_SCHEMA_VERSION,
            episode: WorkEpisodeRow {
                id: "ep-bio".to_string(),
                user_id: None,
                title: "Voice Lock check".to_string(),
                workspace_project: Some("bugle".to_string()),
                primary_app: "Cursor".to_string(),
                started_at_ms: 1_767_117_900_000,
                ended_at_ms: 1_767_117_960_000,
                event_count: 1,
                dictation_count: 1,
                ask_count: 0,
                friction_count: 0,
                flag_count: 0,
                share_state: "approved".to_string(),
                apps: vec!["Cursor".to_string()],
            },
            events: vec![WorkEventRow {
                id: "ev-1".to_string(),
                episode_id: "ep-bio".to_string(),
                seq: 1,
                ts_ms: 1_767_117_905_000,
                kind: "dictation".to_string(),
                source: "live-dictation".to_string(),
                app_name: "Cursor".to_string(),
                window_title: Some("editor.rs".to_string()),
                context_label: None,
                url_domain: None,
                url_path: None,
                trigger_action: None,
                summary: "Run unit tests".to_string(),
                ref_table: None,
                ref_id: None,
                metadata: serde_json::json!({
                    "owner_voiceprint": [0.11, -0.22, 0.33],
                    "speaker_embedding": [0.44, 0.55],
                    "store_file": "/Users/dev/Library/Application Support/bugle/voiceprints.json",
                    "safe_key": "keep_me"
                }),
            }],
        };

        let dir = std::env::temp_dir().join(format!(
            "bugle-biometric-guard-{}",
            uuid::Uuid::new_v4()
        ));
        let all_purposes_consent = ConsentStamp {
            policy_version: CLOUD_CONSENT_POLICY_VERSION.to_string(),
            consented_purposes: CloudConsentPurpose::ALL.to_vec(),
            consented_at: Some("2026-12-30T18:10:00Z".to_string()),
        };

        // Even with ALL 3 cloud purposes enabled AND scrub_pii_and_paths=false,
        // biometric fields/paths MUST still be stripped unconditionally.
        let result = export_approved_work_traces_from_details(
            vec![detail],
            &dir,
            "usr_a1b2c3d4e5f60718",
            "google",
            &TraceExportOptions {
                include_dictation_text: true,
                scrub_pii_and_paths: false,
                consent: all_purposes_consent.clone(),
            },
        )
        .expect("export with all purposes");

        assert!(result.manifest.biometric_voiceprints_excluded);
        assert_eq!(result.manifest.consent, all_purposes_consent);
        let jsonl = std::fs::read_to_string(&result.jsonl_path).expect("read jsonl");
        assert!(!jsonl.contains("owner_voiceprint"));
        assert!(!jsonl.contains("speaker_embedding"));
        assert!(!jsonl.contains("voiceprints.json"));
        assert!(jsonl.contains("[EXCLUDED_LOCAL_ONLY_BIOMETRIC]"));
        assert!(jsonl.contains("\"safe_key\":\"keep_me\""));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
