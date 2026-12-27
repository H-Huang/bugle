use serde::{Deserialize, Serialize};
use shared_types::ContextSnapshot;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SaveTranscriptSectionInput {
    pub speaker_label: String,
    #[serde(default)]
    pub timestamp: Option<String>,
    pub text: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SaveTranscriptFlagInput {
    pub speaker_label: String,
    pub text: String,
    #[serde(default)]
    pub is_phrase: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SaveTranscriptContextInput {
    #[serde(default)]
    pub app_name: String,
    #[serde(default)]
    pub window_title: String,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub captured_at: Option<String>,
    #[serde(default)]
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SavedTranscriptSummary {
    pub file_name: String,
    pub path: String,
    pub section_count: usize,
    pub flag_count: usize,
    pub page_context_count: usize,
}

const MAX_CONTEXT_SNAPSHOT_CHARS: usize = 2_500;
const MAX_SAVED_CONTEXT_SNAPSHOTS: usize = 24;

pub fn truncate_context_text(raw: &str, max_chars: usize) -> String {
    let normalized = raw.replace("\r\n", "\n").trim().to_string();
    if normalized.chars().count() <= max_chars {
        return normalized;
    }
    let truncated: String = normalized.chars().take(max_chars).collect();
    format!("{}…", truncated.trim_end())
}

pub fn context_from_snapshot(snap: &ContextSnapshot) -> Option<SaveTranscriptContextInput> {
    if snap.redacted {
        return None;
    }
    let app_name = snap.window.app_name.trim().to_string();
    let window_title = snap.window.window_title.trim().to_string();
    let url = snap
        .window
        .url
        .as_deref()
        .map(str::trim)
        .filter(|u| !u.is_empty())
        .map(str::to_string);
    let text = truncate_context_text(&snap.combined_text, MAX_CONTEXT_SNAPSHOT_CHARS);
    if app_name.is_empty() && window_title.is_empty() && url.is_none() && text.is_empty() {
        return None;
    }
    Some(SaveTranscriptContextInput {
        app_name,
        window_title,
        url,
        captured_at: Some(snap.timestamp.to_rfc3339()),
        text,
    })
}

fn normalized_context_fingerprint(text: &str) -> String {
    text.split_whitespace()
        .take(40)
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

pub fn dedup_page_contexts(
    contexts: &[SaveTranscriptContextInput],
) -> Vec<SaveTranscriptContextInput> {
    let mut out: Vec<SaveTranscriptContextInput> = Vec::new();
    for item in contexts {
        let app_name = item.app_name.trim().to_string();
        let window_title = item.window_title.trim().to_string();
        let url = item
            .url
            .as_deref()
            .map(str::trim)
            .filter(|u| !u.is_empty())
            .map(str::to_string);
        let text = truncate_context_text(&item.text, MAX_CONTEXT_SNAPSHOT_CHARS);
        if app_name.is_empty() && window_title.is_empty() && url.is_none() && text.is_empty() {
            continue;
        }
        let next = SaveTranscriptContextInput {
            app_name,
            window_title,
            url,
            captured_at: item.captured_at.clone(),
            text,
        };
        if let Some(prev) = out.last() {
            let same_meta = prev.app_name.eq_ignore_ascii_case(&next.app_name)
                && prev.window_title == next.window_title
                && prev.url == next.url;
            let same_text = normalized_context_fingerprint(&prev.text)
                == normalized_context_fingerprint(&next.text);
            if same_meta && same_text {
                continue;
            }
        }
        out.push(next);
        if out.len() >= MAX_SAVED_CONTEXT_SNAPSHOTS {
            break;
        }
    }
    out
}

pub fn format_duration_label(secs: u64) -> String {
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        let m = secs / 60;
        let s = secs % 60;
        format!("{m}m {s:02}s")
    } else {
        let h = secs / 3600;
        let m = (secs % 3600) / 60;
        let s = secs % 60;
        format!("{h}h {m:02}m {s:02}s")
    }
}

pub fn saved_transcripts_dir() -> PathBuf {
    dirs::document_dir()
        .or_else(dirs::home_dir)
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::CLIPS_FOLDER_NAME)
        .join("Transcripts")
}

pub fn sanitize_transcript_slug(raw: &str) -> String {
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !slug.is_empty() && !prev_dash {
            slug.push('-');
            prev_dash = true;
        }
        if slug.len() >= 48 {
            break;
        }
    }
    let trimmed = slug.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "recording".to_string()
    } else {
        trimmed
    }
}

pub fn validate_saved_transcript_filename(file_name: &str) -> Result<&str, String> {
    let trimmed = file_name.trim();
    if trimmed.is_empty()
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains(':')
        || trimmed.contains("..")
        || trimmed.contains('\0')
        || !trimmed.ends_with(".md")
    {
        return Err("Invalid transcript filename".to_string());
    }
    let mut comps = std::path::Path::new(trimmed).components();
    match (comps.next(), comps.next()) {
        (Some(std::path::Component::Normal(_)), None) => Ok(trimmed),
        _ => Err("Invalid transcript filename".to_string()),
    }
}

fn format_short_clock(ts: Option<&str>) -> Option<String> {
    let raw = ts?.trim();
    if raw.is_empty() {
        return None;
    }
    chrono::DateTime::parse_from_rfc3339(raw)
        .ok()
        .map(|dt| dt.with_timezone(&chrono::Local).format("%H:%M").to_string())
}

pub fn format_saved_transcript_markdown(
    title: &str,
    context: Option<&str>,
    sections: &[SaveTranscriptSectionInput],
    flagged: &[SaveTranscriptFlagInput],
    page_contexts: &[SaveTranscriptContextInput],
    duration_secs: Option<u64>,
    saved_at: chrono::DateTime<chrono::Local>,
) -> String {
    let mut out = String::new();
    let clean_title = title.trim();
    let heading = if clean_title.is_empty() {
        "Recording Transcript"
    } else {
        clean_title
    };
    out.push_str("# ");
    out.push_str(heading);
    out.push_str("\n\n");

    out.push_str(&format!("- **Date:** {}\n", saved_at.format("%Y-%m-%d %H:%M")));
    if let Some(secs) = duration_secs.filter(|&s| s > 0) {
        out.push_str(&format!("- **Duration:** {}\n", format_duration_label(secs)));
    }
    if let Some(ctx) = context.map(str::trim).filter(|c| !c.is_empty()) {
        out.push_str(&format!("- **Context:** {ctx}\n"));
    }
    if let Some(primary_url) = page_contexts
        .iter()
        .find_map(|c| c.url.as_deref())
        .filter(|u| !u.is_empty())
    {
        out.push_str(&format!("- **URL:** {primary_url}\n"));
    }

    let mut speakers: Vec<String> = Vec::new();
    for sec in sections {
        let label = sec.speaker_label.trim();
        let display = if label.is_empty() { "Speaker" } else { label };
        if !speakers.iter().any(|s| s == display) {
            speakers.push(display.to_string());
        }
    }
    if !speakers.is_empty() {
        out.push_str(&format!("- **Speakers:** {}\n", speakers.join(", ")));
    }
    out.push_str(&format!("- **Sections:** {}\n", sections.len()));
    if !page_contexts.is_empty() {
        out.push_str(&format!("- **Page Snapshots:** {}\n", page_contexts.len()));
    }

    if !page_contexts.is_empty() {
        out.push_str("\n## Page Context\n\n");
        for (idx, ctx) in page_contexts.iter().enumerate() {
            if idx > 0 {
                out.push('\n');
            }
            let label = match (ctx.app_name.is_empty(), ctx.window_title.is_empty()) {
                (false, false) => format!("{} — {}", ctx.app_name, ctx.window_title),
                (false, true) => ctx.app_name.clone(),
                (true, false) => ctx.window_title.clone(),
                (true, true) => "Active Page".to_string(),
            };
            if let Some(clock) = format_short_clock(ctx.captured_at.as_deref()) {
                out.push_str(&format!("### {clock} · {label}\n\n"));
            } else {
                out.push_str(&format!("### {label}\n\n"));
            }
            if let Some(url) = ctx.url.as_deref().filter(|u| !u.is_empty()) {
                out.push_str(&format!("- **URL:** {url}\n\n"));
            }
            if !ctx.text.trim().is_empty() {
                let safe_text = ctx.text.replace("```", "~~~");
                out.push_str("```text\n");
                out.push_str(safe_text.trim());
                out.push_str("\n```\n");
            }
        }
    }

    if !flagged.is_empty() {
        out.push_str("\n## Flagged Moments\n\n");
        for item in flagged {
            let text = item.text.trim();
            if text.is_empty() {
                continue;
            }
            let speaker = item.speaker_label.trim();
            let speaker = if speaker.is_empty() { "Speaker" } else { speaker };
            if item.is_phrase {
                out.push_str(&format!("- **{speaker}** *(phrase)*: \"{text}\"\n"));
            } else {
                out.push_str(&format!("- **{speaker}:** {text}\n"));
            }
        }
    }

    if !sections.is_empty() {
        out.push_str("\n## Transcript\n\n");
        for (idx, sec) in sections.iter().enumerate() {
            let text = sec.text.trim();
            if text.is_empty() {
                continue;
            }
            let speaker = sec.speaker_label.trim();
            let speaker = if speaker.is_empty() { "Speaker" } else { speaker };
            if idx > 0 {
                out.push('\n');
            }
            if let Some(clock) = format_short_clock(sec.timestamp.as_deref()) {
                out.push_str(&format!("### {speaker} · {clock}\n\n"));
            } else {
                out.push_str(&format!("### {speaker}\n\n"));
            }
            out.push_str(text);
            out.push('\n');
        }
    }

    out
}

#[allow(clippy::too_many_arguments)]
pub fn write_saved_transcript_to_dir(
    dir: &Path,
    title: Option<&str>,
    context: Option<&str>,
    sections: &[SaveTranscriptSectionInput],
    flagged: &[SaveTranscriptFlagInput],
    page_contexts: &[SaveTranscriptContextInput],
    duration_secs: Option<u64>,
    existing_file_name: Option<&str>,
    saved_at: chrono::DateTime<chrono::Local>,
) -> Result<SavedTranscriptSummary, String> {
    let clean_sections: Vec<SaveTranscriptSectionInput> = sections
        .iter()
        .filter(|s| !s.text.trim().is_empty())
        .cloned()
        .collect();
    let clean_contexts = dedup_page_contexts(page_contexts);
    if clean_sections.is_empty() && clean_contexts.is_empty() {
        return Err("No transcript or page context to save yet".to_string());
    }
    let clean_flags: Vec<SaveTranscriptFlagInput> = flagged
        .iter()
        .filter(|f| !f.text.trim().is_empty())
        .cloned()
        .collect();

    std::fs::create_dir_all(dir)
        .map_err(|e| format!("failed to create transcripts folder: {e}"))?;

    let derived_title = title
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .or_else(|| context.map(str::trim).filter(|c| !c.is_empty()))
        .or_else(|| {
            clean_contexts
                .first()
                .map(|c| {
                    if !c.window_title.is_empty() {
                        c.window_title.as_str()
                    } else {
                        c.app_name.as_str()
                    }
                })
                .filter(|s| !s.is_empty())
        })
        .unwrap_or("Recording Transcript");

    let file_name = if let Some(existing) = existing_file_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        validate_saved_transcript_filename(existing)?.to_string()
    } else {
        let slug = sanitize_transcript_slug(derived_title);
        let stamp = saved_at.format("%Y-%m-%d_%H-%M-%S");
        let base_name = format!("{stamp}_{slug}.md");
        if !dir.join(&base_name).exists() {
            base_name
        } else {
            let short_id = &uuid::Uuid::new_v4().simple().to_string()[..6];
            format!("{stamp}_{slug}_{short_id}.md")
        }
    };

    let markdown = format_saved_transcript_markdown(
        derived_title,
        context,
        &clean_sections,
        &clean_flags,
        &clean_contexts,
        duration_secs,
        saved_at,
    );

    let target_path = dir.join(&file_name);
    let tmp_path = dir.join(format!(".{file_name}.tmp-{}", uuid::Uuid::new_v4()));
    let write_res = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp_path)?;
        f.write_all(markdown.as_bytes())?;
        std::fs::rename(&tmp_path, &target_path)?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("failed to write transcript file: {err}"));
    }

    Ok(SavedTranscriptSummary {
        file_name,
        path: target_path.to_string_lossy().to_string(),
        section_count: clean_sections.len(),
        flag_count: clean_flags.len(),
        page_context_count: clean_contexts.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_saved_transcript_filename_rejects_drive_relative_and_traversal() {
        assert_eq!(
            validate_saved_transcript_filename("meeting-notes.md").as_deref(),
            Ok("meeting-notes.md")
        );
        assert!(validate_saved_transcript_filename("C:evil.md").is_err());
        assert!(validate_saved_transcript_filename("foo:bar.md").is_err());
        assert!(validate_saved_transcript_filename("../secret.md").is_err());
        assert!(validate_saved_transcript_filename("sub/file.md").is_err());
        assert!(validate_saved_transcript_filename("notes.txt").is_err());
    }
}
