//! Tier-1 in-RAM rolling UI Moment ring buffer (last ~3 minutes).
//!
//! Captures high-frequency, event-triggered keyframes (clicks, app/tab switches, visual jumps)
//! together with line-level `added_text` diffs so AI agents can effortlessly look up transient UI
//! (toasts, modals, dropdowns, error banners, fast scrolls) from 10–180 seconds ago without
//! continuous video encoding or disk wear.

use chrono::{DateTime, Utc};
use perception::hamming_distance;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::Arc;

/// Default retention window for the in-RAM hot UI moment ring (3 minutes).
pub const MAX_HOT_MOMENT_AGE_SECS: i64 = 180;
/// Hard cap on the number of frames kept in the in-RAM hot ring.
pub const MAX_HOT_MOMENTS: usize = 180;
/// Hard cap on total encoded JPEG bytes kept in RAM (24 MB).
pub const MAX_HOT_MOMENT_BYTES: u64 = 24 * 1024 * 1024;
/// Suppress back-to-back near-identical frames within this short window when no new text appeared.
const DEDUP_WINDOW_MS: i64 = 450;

/// Metadata about what caused a UI moment or snapshot capture.
#[derive(Debug, Clone, Default)]
pub struct CaptureTrigger {
    /// `"poll"`, `"click"`, `"app_switch"`, `"shortcut"`, `"visual_change"`, or `"manual"`.
    pub kind: String,
    /// Optional human-readable label (e.g. clicked AX button `"Save Settings"`).
    pub label: Option<String>,
    /// When true, bypass the passive 20s OCR cooldown (used for explicit Ask captures,
    /// app switches, and programmatic jumps). Identical-hash frames still reuse cached OCR
    /// on non-forced background triggers so racing bursts never re-OCR the same pixels.
    pub force_ocr: bool,
}

impl CaptureTrigger {
    pub fn poll() -> Self {
        Self {
            kind: "poll".to_string(),
            label: None,
            force_ocr: false,
        }
    }

    pub fn manual() -> Self {
        Self {
            kind: "manual".to_string(),
            label: None,
            force_ocr: true,
        }
    }

    /// User mouse click trigger: captures a fast Tier-1 `HotUiMoment` frame immediately,
    /// and wakes Vision OCR immediately on window-identity changes or major visual jumps
    /// (`>= VISUAL_OCR_WAKEUP_HAMMING`) while respecting the 20s OCR cooldown on minor motion.
    pub fn click(label: Option<String>) -> Self {
        Self {
            kind: "click".to_string(),
            label,
            force_ocr: false,
        }
    }

    pub fn app_switch() -> Self {
        Self {
            kind: "app_switch".to_string(),
            label: None,
            force_ocr: true,
        }
    }

    /// Keyboard shortcut / Return trigger: captures a fast Tier-1 `HotUiMoment` frame
    /// and wakes Vision OCR on window-identity changes or major visual jumps without
    /// bypassing the 20s OCR cooldown on minor same-window motion.
    pub fn shortcut() -> Self {
        Self {
            kind: "shortcut".to_string(),
            label: None,
            force_ocr: false,
        }
    }

    pub fn programmatic(kind: &str, label: Option<String>) -> Self {
        Self {
            kind: kind.to_string(),
            label,
            force_ocr: true,
        }
    }
}

/// Full in-RAM UI moment including encoded JPEG bytes for instant MCP vision / contact-sheet use.
#[derive(Debug, Clone)]
pub struct HotUiMoment {
    pub id: String,
    pub timestamp: DateTime<Utc>,
    pub trigger: String,
    pub trigger_label: Option<String>,
    pub app_name: String,
    pub window_title: String,
    pub url: Option<String>,
    pub context_label: Option<String>,
    /// Newly appeared non-boilerplate lines compared to the previous moment/snapshot.
    pub added_text: String,
    /// Concise screen text excerpt (redacted).
    pub excerpt: String,
    pub image_hash: Option<u64>,
    pub image_mime: String,
    pub width: u32,
    pub height: u32,
    pub image_bytes: Arc<Vec<u8>>,
}

/// Compact JSON-serializable summary of a `HotUiMoment` returned by `get_recent_moments`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HotUiMomentSummary {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<usize>,
    pub id: String,
    pub timestamp: DateTime<Utc>,
    pub seconds_ago: i64,
    pub trigger: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger_label: Option<String>,
    pub app_name: String,
    pub window_title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_label: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub added_text: String,
    pub excerpt: String,
    pub width: u32,
    pub height: u32,
    pub has_image: bool,
}

impl HotUiMoment {
    pub fn to_summary(&self, now: DateTime<Utc>, slot: Option<usize>) -> HotUiMomentSummary {
        let seconds_ago = now
            .signed_duration_since(self.timestamp)
            .num_seconds()
            .max(0);
        HotUiMomentSummary {
            slot,
            id: self.id.clone(),
            timestamp: self.timestamp,
            seconds_ago,
            trigger: self.trigger.clone(),
            trigger_label: self.trigger_label.clone(),
            app_name: self.app_name.clone(),
            window_title: self.window_title.clone(),
            url: self.url.clone(),
            context_label: self.context_label.clone(),
            added_text: self.added_text.clone(),
            excerpt: self.excerpt.clone(),
            width: self.width,
            height: self.height,
            has_image: !self.image_bytes.is_empty(),
        }
    }
}

pub(crate) struct HotMomentRing {
    items: VecDeque<HotUiMoment>,
    total_bytes: u64,
    max_age_secs: i64,
    max_items: usize,
    max_bytes: u64,
}

impl Default for HotMomentRing {
    fn default() -> Self {
        Self::new(MAX_HOT_MOMENT_AGE_SECS, MAX_HOT_MOMENTS, MAX_HOT_MOMENT_BYTES)
    }
}

impl HotMomentRing {
    pub(crate) fn new(max_age_secs: i64, max_items: usize, max_bytes: u64) -> Self {
        Self {
            items: VecDeque::with_capacity(max_items.min(256)),
            total_bytes: 0,
            max_age_secs: max_age_secs.max(10),
            max_items: max_items.max(1),
            max_bytes: max_bytes.max(1024 * 1024),
        }
    }

    pub(crate) fn push(&mut self, moment: HotUiMoment) {
        self.evict_expired(moment.timestamp);

        // Avoid cluttering the ring with back-to-back near-identical static frames.
        if let Some(last) = self.items.back() {
            let dt_ms = moment
                .timestamp
                .signed_duration_since(last.timestamp)
                .num_milliseconds()
                .abs();
            let same_visual = match (last.image_hash, moment.image_hash) {
                (Some(h1), Some(h2)) => hamming_distance(h1, h2) <= 2,
                _ => false,
            };
            if dt_ms <= DEDUP_WINDOW_MS
                && same_visual
                && last.app_name == moment.app_name
                && last.window_title == moment.window_title
                && moment.added_text.is_empty()
                && moment.trigger == last.trigger
            {
                return;
            }
        }

        let item_bytes = moment.image_bytes.len() as u64;
        self.total_bytes = self.total_bytes.saturating_add(item_bytes);
        self.items.push_back(moment);

        while self.items.len() > self.max_items
            || (self.total_bytes > self.max_bytes && self.items.len() > 1)
        {
            if let Some(evicted) = self.items.pop_front() {
                self.total_bytes = self
                    .total_bytes
                    .saturating_sub(evicted.image_bytes.len() as u64);
            } else {
                break;
            }
        }
    }

    pub(crate) fn evict_expired(&mut self, now: DateTime<Utc>) {
        let cutoff = now - chrono::Duration::seconds(self.max_age_secs);
        while let Some(front) = self.items.front() {
            if front.timestamp < cutoff {
                if let Some(evicted) = self.items.pop_front() {
                    self.total_bytes = self
                        .total_bytes
                        .saturating_sub(evicted.image_bytes.len() as u64);
                }
            } else {
                break;
            }
        }
    }

    pub(crate) fn query(
        &self,
        start_ms: i64,
        end_ms: i64,
        app_name: Option<&str>,
        only_with_changes: bool,
        limit: usize,
    ) -> Vec<HotUiMoment> {
        let limit = limit.clamp(1, MAX_HOT_MOMENTS);
        let app_filter = app_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());

        let mut matched: Vec<HotUiMoment> = self
            .items
            .iter()
            .filter(|m| {
                let ts = m.timestamp.timestamp_millis();
                if ts < start_ms || ts > end_ms {
                    return false;
                }
                if let Some(ref af) = app_filter {
                    if !m.app_name.to_ascii_lowercase().contains(af)
                        && !m.window_title.to_ascii_lowercase().contains(af)
                    {
                        return false;
                    }
                }
                !(only_with_changes
                    && m.added_text.is_empty()
                    && !matches!(m.trigger.as_str(), "click" | "app_switch" | "shortcut"))
            })
            .cloned()
            .collect();

        // Keep chronological order; if more than `limit`, evenly downsample across the window
        // while always keeping the first and last moments so the entire arc stays visible!
        if matched.len() > limit {
            if limit == 1 {
                matched = vec![matched.pop().unwrap()];
            } else {
                let total = matched.len();
                let mut sampled = Vec::with_capacity(limit);
                for i in 0..limit {
                    let idx = (i * (total - 1)) / (limit - 1);
                    sampled.push(matched[idx].clone());
                }
                matched = sampled;
            }
        }
        matched
    }

    pub(crate) fn get_by_id(&self, id: &str) -> Option<HotUiMoment> {
        self.items.iter().rev().find(|m| m.id == id).cloned()
    }

    pub(crate) fn clear(&mut self) {
        self.items.clear();
        self.total_bytes = 0;
    }

    pub(crate) fn stats(&self) -> (usize, u64) {
        (self.items.len(), self.total_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_moment(
        id: &str,
        secs_ago: i64,
        app: &str,
        trigger: &str,
        added: &str,
        hash: u64,
        byte_len: usize,
    ) -> HotUiMoment {
        HotUiMoment {
            id: id.to_string(),
            timestamp: Utc::now() - chrono::Duration::seconds(secs_ago),
            trigger: trigger.to_string(),
            trigger_label: None,
            app_name: app.to_string(),
            window_title: "Main".to_string(),
            url: None,
            context_label: None,
            added_text: added.to_string(),
            excerpt: "Main window".to_string(),
            image_hash: Some(hash),
            image_mime: "image/jpeg".to_string(),
            width: 1440,
            height: 900,
            image_bytes: Arc::new(vec![0u8; byte_len]),
        }
    }

    #[test]
    fn enforces_byte_budget_and_age_eviction() {
        let mut ring = HotMomentRing::new(60, 10, 2 * 1024 * 1024);
        // Expired item (> 60s ago)
        ring.push(mk_moment("old", 120, "Chrome", "poll", "", 1, 100_000));
        // Push 3 items of 1MB each -> oldest evicted to stay <= 2MB
        ring.push(mk_moment("m1", 30, "Chrome", "click", "Toast 1", 10, 1_000_000));
        ring.push(mk_moment("m2", 20, "Chrome", "click", "Toast 2", 200, 1_000_000));
        ring.push(mk_moment("m3", 10, "Chrome", "click", "Toast 3", 500, 1_000_000));

        assert!(ring.get_by_id("old").is_none());
        assert!(ring.get_by_id("m1").is_none());
        assert!(ring.get_by_id("m2").is_some());
        assert!(ring.get_by_id("m3").is_some());
        let (count, bytes) = ring.stats();
        assert_eq!(count, 2);
        assert_eq!(bytes, 2_000_000);
    }

    #[test]
    fn filters_by_time_window_app_and_evenly_samples() {
        let mut ring = HotMomentRing::default();
        for i in 0..10 {
            let secs_ago = 100 - i * 10;
            ring.push(mk_moment(
                &format!("m{i}"),
                secs_ago,
                if i % 2 == 0 { "Chrome" } else { "Orca" },
                "poll",
                if i == 5 { "Error banner" } else { "" },
                (i as u64 + 1) * 1000,
                1024,
            ));
        }

        let now_ms = Utc::now().timestamp_millis();
        let chrome = ring.query(now_ms - 120_000, now_ms, Some("chrome"), false, 3);
        assert_eq!(chrome.len(), 3);
        assert_eq!(chrome.first().unwrap().id, "m0");
        assert_eq!(chrome.last().unwrap().id, "m8");

        let changed = ring.query(now_ms - 120_000, now_ms, None, true, 10);
        assert_eq!(changed.len(), 1);
        assert_eq!(changed[0].id, "m5");
    }
}
