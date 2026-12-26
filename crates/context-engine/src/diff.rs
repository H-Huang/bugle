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
}
