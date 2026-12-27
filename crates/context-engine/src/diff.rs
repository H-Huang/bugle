use perception::hamming_distance;
use shared_types::ContextSnapshot;
use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct ChangeDetector {
    pub image_hash_threshold: u32,
    pub text_change_threshold: f32,
}

impl Default for ChangeDetector {
    fn default() -> Self {
        Self {
            image_hash_threshold: 6,
            text_change_threshold: 0.15,
        }
    }
}

impl ChangeDetector {
    /// Returns true if `current` meaningfully differs from `previous`.
    pub fn has_changed(&self, previous: Option<&ContextSnapshot>, current: &ContextSnapshot) -> bool {
        let Some(prev) = previous else {
            return true;
        };

        if prev.redacted != current.redacted {
            return true;
        }
        if prev.redacted && current.redacted {
            return prev.window.app_name != current.window.app_name
                || prev.redaction_reason != current.redaction_reason;
        }

        if prev.window.app_name != current.window.app_name
            || prev.window.window_title != current.window.window_title
            || prev.window.url != current.window.url
        {
            return true;
        }

        match (prev.image_hash, current.image_hash) {
            (Some(h1), Some(h2)) if hamming_distance(h1, h2) >= self.image_hash_threshold => {
                return true;
            }
            (None, Some(_)) => {
                // Visual frame became available where previous snapshot had none.
                return true;
            }
            _ => {}
        }

        // Compare comparable text fields: when `current` is a pre-OCR snapshot
        // (`combined_text` not yet merged), compare raw `ax_text` against `prev.ax_text`
        // rather than against `prev.combined_text` (which includes headers and OCR text).
        let (prev_text, curr_text) = if current.ocr_text.is_none() && current.combined_text.is_empty()
        {
            (
                prev.ax_text.as_deref().unwrap_or(""),
                current.ax_text.as_deref().unwrap_or(""),
            )
        } else {
            (prev.combined_text.as_str(), current.combined_text.as_str())
        };
        let text_diff = token_change_ratio(prev_text, curr_text);
        text_diff >= self.text_change_threshold
    }
}

/// Computes symmetric token difference ratio (0.0 = identical, 1.0 = completely different).
pub fn token_change_ratio(a: &str, b: &str) -> f32 {
    if a == b {
        return 0.0;
    }
    if a.trim().is_empty() {
        return if b.trim().is_empty() { 0.0 } else { 1.0 };
    }
    if b.trim().is_empty() {
        return 1.0;
    }
    let set_a: HashSet<&str> = a.split_whitespace().collect();
    let set_b: HashSet<&str> = b.split_whitespace().collect();
    if set_a.is_empty() && set_b.is_empty() {
        return 0.0;
    }
    let intersection = set_a.intersection(&set_b).count();
    let union = set_a.len() + set_b.len() - intersection;
    1.0 - (intersection as f32 / union as f32)
}

/// Extracts only the newly appeared non-boilerplate lines in `curr_text` that were not present
/// in `prev_text`. Ideal for surfacing transient UI like error toasts, popovers, dropdowns, or
/// newly printed console lines without repeating thousands of chars of unchanged page chrome.
pub fn compute_added_lines(prev_text: &str, curr_text: &str, max_chars: usize) -> String {
    if max_chars == 0 || curr_text.trim().is_empty() {
        return String::new();
    }
    let is_boilerplate = |line: &str| -> bool {
        let lower = line.to_ascii_lowercase();
        lower.starts_with("active app:")
            || lower.starts_with("window:")
            || lower.starts_with("url:")
            || lower == "--- accessibility text ---"
            || lower == "--- ocr text ---"
            || lower == "--- selected text ---"
    };
    let normalize = |line: &str| -> String {
        line.split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase()
    };

    let prev_lines: HashSet<String> = prev_text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !is_boilerplate(l))
        .map(normalize)
        .collect();

    let mut seen_new = HashSet::<String>::new();
    let mut added: Vec<String> = Vec::new();
    let mut used_chars = 0usize;

    for raw in curr_text.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || is_boilerplate(trimmed) {
            continue;
        }
        let norm = normalize(trimmed);
        if norm.is_empty() || prev_lines.contains(&norm) || !seen_new.insert(norm) {
            continue;
        }
        let collapsed = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
        let sep_len = if added.is_empty() { 0 } else { 1 };
        if used_chars + sep_len >= max_chars {
            break;
        }
        let remaining = max_chars.saturating_sub(used_chars + sep_len);
        let mut chars = collapsed.chars();
        let taken: String = chars.by_ref().take(remaining).collect();
        if chars.next().is_some() {
            let trimmed_taken = taken.trim_end();
            if !trimmed_taken.is_empty() {
                added.push(format!("{trimmed_taken}…"));
            }
            break;
        }
        used_chars += sep_len + taken.chars().count();
        added.push(taken);
    }

    added.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use shared_types::ActiveWindowInfo;
    use uuid::Uuid;

    fn sample_snap(title: &str, text: &str, hash: u64) -> ContextSnapshot {
        ContextSnapshot {
            id: Uuid::new_v4(),
            timestamp: Utc::now(),
            window: ActiveWindowInfo {
                app_name: "Chrome".to_string(),
                window_title: title.to_string(),
                ..Default::default()
            },
            ax_text: Some(text.to_string()),
            ocr_text: None,
            combined_text: text.to_string(),
            image_hash: Some(hash),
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
    fn skips_identical_snapshots() {
        let detector = ChangeDetector::default();
        let s1 = sample_snap("Docs", "hello world rust tauri", 0b10101010);
        let s2 = sample_snap("Docs", "hello world rust tauri", 0b10101011);
        assert!(!detector.has_changed(Some(&s1), &s2));
    }

    #[test]
    fn detects_visual_hash_jump() {
        let detector = ChangeDetector::default();
        let s1 = sample_snap("Docs", "hello world", 0x0000_0000_0000_0000);
        let s2 = sample_snap("Docs", "hello world", 0x0000_0000_0000_FFFF);
        assert!(detector.has_changed(Some(&s1), &s2));
    }

    #[test]
    fn detects_text_change() {
        let detector = ChangeDetector::default();
        let s1 = sample_snap("Docs", "two sum array problem", 42);
        let s2 = sample_snap("Docs", "design a distributed rate limiter", 42);
        assert!(detector.has_changed(Some(&s1), &s2));
    }

    #[test]
    fn pre_ocr_snapshot_matches_merged_prev_snapshot_on_static_screen() {
        let detector = ChangeDetector::default();
        let mut prev = sample_snap("Docs", "hello world rust tauri", 42);
        prev.ocr_text = Some("OCR text from previous pass".to_string());
        prev.combined_text =
            "Active App: Chrome — Docs\n\n--- Accessibility Text ---\nhello world rust tauri\n\n--- OCR Text ---\nOCR text from previous pass"
                .to_string();

        let mut curr = sample_snap("Docs", "hello world rust tauri", 42);
        curr.combined_text = String::new(); // pre-OCR snapshot
        assert!(!detector.has_changed(Some(&prev), &curr));
    }

    #[test]
    fn detects_new_visual_frame_when_previous_image_hash_was_none() {
        let detector = ChangeDetector::default();
        let mut prev = sample_snap("Docs", "hello world", 42);
        prev.image_hash = None;
        let curr = sample_snap("Docs", "hello world", 42);
        assert!(detector.has_changed(Some(&prev), &curr));
    }

    #[test]
    fn compute_added_lines_extracts_only_transient_new_lines() {
        let prev = "Active App: Chrome\n--- OCR Text ---\nSettings\nSave\nProfile\n";
        let curr = "Active App: Chrome\n--- OCR Text ---\nSettings\nSave\nProfile\nError 429: Rate limit exceeded\nRetry in 10s\n";
        let diff = compute_added_lines(prev, curr, 400);
        assert_eq!(diff, "Error 429: Rate limit exceeded\nRetry in 10s");
        assert_eq!(compute_added_lines(curr, curr, 400), "");
    }
}
