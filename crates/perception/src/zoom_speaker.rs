//! Zoom active-speaker detection (macOS Accessibility first, per-window visual border + OCR
//! fallback) and conservative consensus auto-labeling for diarized remote speakers.
//!
//! Because macOS system audio delivers a single mixed stream for all remote Zoom participants,
//! we correlate each diarized voice cluster (`spk-1`, `spk-2`, ...) with the participant Zoom
//! currently marks as speaking:
//! 1. **Tier 1 — Accessibility (`AXUIElement`):** Walks Zoom's meeting windows (even in the
//!    background) looking for Zoom's native `"Talking: <Name>"` (`LN_Accessibility_Active_Speaker_Name`)
//!    and `"<Name> is talking ..."` elements.
//! 2. **Tier 2 — Per-window Visual + Vision OCR:** Captures just the Zoom meeting window via
//!    `ScreenCaptureKit` (`desktopIndependentWindow`), detects Zoom's bright green active-speaker
//!    tile border, crops the bottom-left participant name pill, and runs Apple Vision OCR.
//! 3. **Consensus Auto-Labeler (`MeetingSpeakerAutoLabeler`):** Only auto-fills generic
//!    `"Speaker N"` labels (never overwriting manual renames or saved voiceprint matches), skips
//!    multi-speaker overlaps and self-names, and prevents duplicate name collisions across clusters.

use std::collections::{HashMap, HashSet};
use std::io::Cursor;

use image::{imageops, ImageBuffer, Rgb};
use serde::Deserialize;

/// Metadata for an OS window returned by `macos_list_app_windows`.
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ZoomWindowInfo {
    pub window_id: u32,
    pub pid: i32,
    pub owner_name: String,
    pub title: String,
    pub layer: i32,
    pub onscreen: bool,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// Extracted accessibility strings from one window of a target app.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct AxWindowTexts {
    pub title: String,
    pub texts: Vec<String>,
}

/// Detection tier that identified the active speaker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveSpeakerSource {
    ZoomAccessibility,
    ZoomVisualBorderOcr,
    ZoomVisualFloatingOcr,
}

/// A single active-speaker observation from Zoom UI.
#[derive(Debug, Clone, PartialEq)]
pub struct DetectedActiveSpeaker {
    pub name: String,
    pub source: ActiveSpeakerSource,
    pub confidence: f32,
}

/// Pixel bounding box of a highlighted video tile inside a captured Zoom frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Returns `true` when a Zoom window title represents an active meeting or floating video strip
/// (as opposed to the Zoom Workplace lobby, Settings, healthcheck, or toast windows).
pub fn is_zoom_meeting_window_title(title: &str) -> bool {
    let lower = title.trim().to_lowercase();
    if lower.is_empty() {
        return false;
    }
    if lower == "zoom workplace"
        || lower == "zoom"
        || lower == "settings"
        || lower.contains("healthcheck")
        || lower.contains("zm_hud_toast")
        || lower.contains("recap of your meeting")
        || lower.contains("add image or video")
        || lower.contains("sign in")
        || lower.contains("join a meeting")
    {
        return false;
    }
    lower.contains("zoom meeting")
        || lower.contains("zoom webinar")
        || lower.contains("zoom floating video")
        || lower.contains("zoom participant")
        || lower.contains("active speaker")
}

/// Returns `true` for Zoom's compact floating active-speaker mini-window shown while the user
/// works in another app.
pub fn is_zoom_floating_window_title(title: &str) -> bool {
    title.to_lowercase().contains("zoom floating video")
}

/// Picks the best Zoom meeting windows to probe, prioritizing onscreen meeting / floating windows.
pub fn select_zoom_meeting_windows(windows: &[ZoomWindowInfo]) -> Vec<&ZoomWindowInfo> {
    let mut matches: Vec<&ZoomWindowInfo> = windows
        .iter()
        .filter(|w| {
            let owner = w.owner_name.to_lowercase();
            (owner.contains("zoom") || owner.is_empty())
                && w.width >= 120.0
                && w.height >= 45.0
                && is_zoom_meeting_window_title(&w.title)
        })
        .collect();

    matches.sort_by_key(|w| {
        let is_floating = is_zoom_floating_window_title(&w.title);
        let is_main_meeting = w.title.to_lowercase().contains("zoom meeting")
            || w.title.to_lowercase().contains("zoom webinar");
        let rank = match (w.onscreen, is_main_meeting, is_floating) {
            (true, true, _) => 0,
            (true, _, true) => 1,
            (true, false, false) => 2,
            (false, true, _) => 3,
            (false, _, true) => 4,
            (false, false, false) => 5,
        };
        (rank, -(w.width as i64 * w.height as i64))
    });
    matches
}

/// Zoom UI chrome / status labels that must never be mistaken for a human participant's name.
const UI_CHROME_DENYLIST: &[&str] = &[
    "mute",
    "unmute",
    "audio",
    "video",
    "stop video",
    "start video",
    "participants",
    "participant",
    "chat",
    "share",
    "share screen",
    "new share",
    "pause share",
    "stop share",
    "record",
    "reactions",
    "apps",
    "more",
    "view",
    "gallery",
    "speaker",
    "speaker view",
    "gallery view",
    "immersive",
    "security",
    "captions",
    "show captions",
    "hide captions",
    "live transcript",
    "leave",
    "end",
    "end meeting",
    "talking",
    "speaking",
    "active speaker",
    "videos of active speaker",
    "zoom",
    "zoom meeting",
    "zoom workplace",
    "zoom webinar",
    "computer audio muted",
    "computer audio unmuted",
    "audio muted",
    "audio unmuted",
    "video on",
    "video off",
    "video started",
    "video stopped",
    "you",
    "me",
    "host",
    "co-host",
    "guest",
    "connecting",
    "reconnecting",
    "recording",
    "ai companion",
    "notes",
    "whiteboards",
    "breakout rooms",
    "polls",
];

/// Strips Zoom status prefixes/suffixes (e.g. `"Talking: "`, `"(Host)"`, `", Audio unmuted"`)
/// and rejects self-names, UI chrome, and malformed OCR noise.
pub fn clean_speaker_name(raw: &str, local_user_name: Option<&str>) -> Option<String> {
    let mut s = raw.trim().to_string();
    if s.is_empty() {
        return None;
    }

    // Strip leading "Talking:" / "Speaking:" prefixes (case-insensitive).
    for prefix in ["talking:", "speaking:", "active speaker:"] {
        if let Some(rest) = strip_ascii_prefix_ci(&s, prefix) {
            s = rest.trim().to_string();
        }
    }

    // Iteratively strip trailing "is talking ..." / "is speaking ..." and AX status clauses
    // (", Audio unmuted", ", Video on", etc.) regardless of the order Zoom stacks them.
    loop {
        let mut stripped = false;
        for suffix in [
            "is talking...",
            "is talking ...",
            "is talking",
            "is speaking...",
            "is speaking ...",
            "is speaking",
            ", computer audio unmuted",
            ", computer audio muted",
            ", audio unmuted",
            ", audio muted",
            ", video on",
            ", video off",
            ", video started",
            ", video stopped",
        ] {
            if let Some(head) = strip_ascii_suffix_ci(&s, suffix) {
                s = head.trim().to_string();
                stripped = true;
                break;
            }
        }
        if !stripped {
            break;
        }
    }

    // Detect explicit self markers before stripping parenthetical role suffixes.
    let lower_before_parens = s.to_lowercase();
    if lower_before_parens.contains("(me)")
        || lower_before_parens.contains(", me)")
        || lower_before_parens.contains("(me,")
    {
        return None;
    }

    // Strip trailing parenthetical Zoom role annotations like "(Host)", "(Co-host)", "(Guest)".
    loop {
        let trimmed = s.trim_end();
        let Some(open_idx) = trimmed.rfind('(') else {
            break;
        };
        if !trimmed.ends_with(')') {
            break;
        }
        let inside = trimmed[open_idx + 1..trimmed.len() - 1]
            .trim()
            .to_lowercase();
        let is_role = matches!(
            inside.as_str(),
            "host"
                | "co-host"
                | "cohost"
                | "guest"
                | "unverified"
                | "external"
                | "panelist"
                | "interpreter"
                | "notetaker"
        );
        if is_role {
            s = trimmed[..open_idx].trim().to_string();
        } else {
            break;
        }
    }

    // Trim leading/trailing punctuation/icons that OCR occasionally picks up from the mic badge.
    s = s
        .trim_matches(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    '|' | '/' | '\\' | '[' | ']' | '{' | '}' | ':' | ';' | ',' | '·' | '•' | '-' | '_' | '*' | '#'
                )
        })
        .to_string();

    // Collapse internal whitespace.
    let collapsed: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let char_len = collapsed.chars().count();
    if !(2..=40).contains(&char_len) {
        return None;
    }

    // Must contain at least two alphabetic characters and not look like a URL/timestamp/pure symbol.
    let alpha_count = collapsed.chars().filter(|c| c.is_alphabetic()).count();
    if alpha_count < 2 {
        return None;
    }
    if collapsed.contains("://") || collapsed.contains('@') {
        return None;
    }

    let lower = collapsed.to_lowercase();
    if UI_CHROME_DENYLIST.contains(&lower.as_str()) {
        return None;
    }
    if is_generic_speaker_label(&collapsed) {
        return None;
    }
    if let Some(local) = local_user_name.map(str::trim).filter(|v| !v.is_empty()) {
        if lower == local.to_lowercase() {
            return None;
        }
    }

    Some(collapsed)
}

/// Returns `true` if `label` is an auto-generated placeholder like `"Speaker 1"` or `"Them"`.
pub fn is_generic_speaker_label(label: &str) -> bool {
    let trimmed = label.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("them")
        || trimmed.eq_ignore_ascii_case("remote")
        || trimmed.eq_ignore_ascii_case("unknown")
    {
        return true;
    }
    if let Some(rest) = strip_ascii_prefix_ci(trimmed, "speaker ") {
        let num = rest.trim();
        return !num.is_empty() && num.chars().all(|c| c.is_ascii_digit());
    }
    false
}

/// Tier 1: Extracts an unambiguous active remote speaker from Zoom's macOS Accessibility windows.
///
/// Recognizes Zoom's native accessibility labels:
/// - `"Talking: <Name>"` (`LN_Accessibility_Active_Speaker_Name_69648`)
/// - `"<Name> is talking ..."`
/// - `"Speaking: <Name>"`
///
/// Returns `None` if no active speaker is reported or if multiple different remote speakers are
/// simultaneously marked as talking.
pub fn extract_active_speaker_from_ax(
    windows: &[AxWindowTexts],
    local_user_name: Option<&str>,
) -> Option<DetectedActiveSpeaker> {
    let mut found_names: Vec<String> = Vec::new();
    let mut seen_lower: HashSet<String> = HashSet::new();

    for win in windows {
        if !win.title.trim().is_empty() && !is_zoom_meeting_window_title(&win.title) {
            continue;
        }
        for raw in &win.texts {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let lower = trimmed.to_lowercase();
            let explicit_talking = lower.starts_with("talking:")
                || lower.starts_with("speaking:")
                || lower.ends_with("is talking")
                || lower.ends_with("is talking...")
                || lower.ends_with("is talking ...")
                || lower.ends_with("is speaking")
                || lower.ends_with("is speaking...")
                || lower.ends_with("is speaking ...");
            if !explicit_talking {
                continue;
            }
            if let Some(name) = clean_speaker_name(trimmed, local_user_name) {
                let key = name.to_lowercase();
                if seen_lower.insert(key) {
                    found_names.push(name);
                }
            }
        }
    }

    if found_names.len() == 1 {
        Some(DetectedActiveSpeaker {
            name: found_names.remove(0),
            source: ActiveSpeakerSource::ZoomAccessibility,
            confidence: 0.95,
        })
    } else {
        None
    }
}

/// Returns `true` if `(r, g, b)` matches Zoom's bright green / yellow-green active-speaker border.
#[inline]
pub fn is_zoom_active_green(r: u8, g: u8, b: u8) -> bool {
    // Fast-path rejection: both classic and lime active-speaker green require g >= 145 and b <= 155.
    if g < 145 || b > 155 {
        return false;
    }
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    if max_c.saturating_sub(min_c) < 60 {
        return false;
    }
    // Standard Zoom green (#4CD964, #5AD427, #2FD158, #66E041)
    let classic_green = g >= r.saturating_add(20) && g >= b.saturating_add(45);
    // Zoom lime / yellow-green active-speaker outline (#92D050, #A4E040, #B5E61D, #C8E64C)
    let lime_green = g >= 170
        && r >= 100
        && g.saturating_add(12) >= r
        && b <= 115
        && g.saturating_sub(b) >= 75;
    classic_green || lime_green
}

#[derive(Debug, Clone, Copy)]
struct HRun {
    y: u32,
    x0: u32,
    x1: u32,
}

/// Tier 2 (geometry): Detects video tiles outlined by Zoom's green active-speaker border.
///
/// Scans for horizontal green border runs and validates matching top/bottom/left/right border
/// coverage so tiny green UI icons (like the encryption shield or mic icon) are ignored, while
/// rounded corners or a name pill overlapping the bottom-left border are tolerated.
pub fn detect_zoom_green_speaker_tiles(rgb: &[u8], width: u32, height: u32) -> Vec<TileRect> {
    detect_zoom_green_speaker_tiles_strided(
        rgb,
        width,
        height,
        3,
        (width as usize).saturating_mul(3),
        false,
    )
}

/// Single-pass strided variant of `detect_zoom_green_speaker_tiles` operating directly on
/// packed RGB (`bpp=3`) or strided BGRA/RGBA (`bpp=4`) buffers with zero full-frame RGB copy
/// and zero intermediate green-mask allocation.
pub fn detect_zoom_green_speaker_tiles_strided(
    pixels: &[u8],
    width: u32,
    height: u32,
    bpp: usize,
    row_stride: usize,
    is_bgra: bool,
) -> Vec<TileRect> {
    let w = width as usize;
    let h = height as usize;
    if (bpp != 3 && bpp != 4) || w < 100 || h < 50 {
        return Vec::new();
    }
    let Some(min_row) = w.checked_mul(bpp) else {
        return Vec::new();
    };
    if row_stride < min_row {
        return Vec::new();
    }
    let Some(required) = (h - 1).checked_mul(row_stride).and_then(|v| v.checked_add(min_row)) else {
        return Vec::new();
    };
    if pixels.len() < required {
        return Vec::new();
    }

    let (r_off, g_off, b_off) = if is_bgra { (2, 1, 0) } else { (0, 1, 2) };
    let min_tile_w = (width / 10).max(90);
    let min_tile_h = (height / 10).max(50);

    #[inline(always)]
    fn pixel_is_green(row: &[u8], x: usize, bpp: usize, r_off: usize, g_off: usize, b_off: usize) -> bool {
        let off = x * bpp;
        is_zoom_active_green(row[off + r_off], row[off + g_off], row[off + b_off])
    }

    // 1. Find horizontal green runs directly from strided pixels (allowing small 3px gaps
    //    for anti-aliasing / rounded corners).
    //    Because both classic and lime Zoom green require `g >= 145` (byte index 1 for both BGRA
    //    and RGBA/RGB), checking 16 pixels' max green channel skips non-green spans via SIMD.
    let mut raw_runs: Vec<HRun> = Vec::new();
    if bpp == 4 {
        for y in 0..height {
            let row_start = (y as usize) * row_stride;
            let px_row = pixels[row_start..row_start + min_row].as_chunks::<4>().0;
            let mut x = 0usize;
            while x < w {
                // Skip 16-pixel (64-byte cache line) blocks with no pixel reaching g >= 145.
                while x + 16 <= w {
                    let blk = &px_row[x..x + 16];
                    let mut max_g = 0u8;
                    for p in blk {
                        max_g = max_g.max(p[1]);
                    }
                    if max_g < 145 {
                        x += 16;
                    } else {
                        break;
                    }
                }
                if x >= w {
                    break;
                }
                let p = px_row[x];
                if !is_zoom_active_green(p[r_off], p[1], p[b_off]) {
                    x += 1;
                    continue;
                }
                let start = x as u32;
                let mut last_green = start;
                let mut gap = 0u32;
                while x < w {
                    let p = px_row[x];
                    if is_zoom_active_green(p[r_off], p[1], p[b_off]) {
                        last_green = x as u32;
                        gap = 0;
                    } else {
                        gap += 1;
                        if gap > 3 {
                            break;
                        }
                    }
                    x += 1;
                }
                let run_w = last_green.saturating_sub(start) + 1;
                if run_w >= min_tile_w {
                    raw_runs.push(HRun {
                        y,
                        x0: start,
                        x1: last_green,
                    });
                }
            }
        }
    } else {
        for y in 0..height {
            let row_start = (y as usize) * row_stride;
            let px_row = pixels[row_start..row_start + min_row].as_chunks::<3>().0;
            let mut x = 0usize;
            while x < w {
                while x + 16 <= w {
                    let blk = &px_row[x..x + 16];
                    let mut max_g = 0u8;
                    for p in blk {
                        max_g = max_g.max(p[1]);
                    }
                    if max_g < 145 {
                        x += 16;
                    } else {
                        break;
                    }
                }
                if x >= w {
                    break;
                }
                let p = px_row[x];
                if !is_zoom_active_green(p[r_off], p[1], p[b_off]) {
                    x += 1;
                    continue;
                }
                let start = x as u32;
                let mut last_green = start;
                let mut gap = 0u32;
                while x < w {
                    let p = px_row[x];
                    if is_zoom_active_green(p[r_off], p[1], p[b_off]) {
                        last_green = x as u32;
                        gap = 0;
                    } else {
                        gap += 1;
                        if gap > 3 {
                            break;
                        }
                    }
                    x += 1;
                }
                let run_w = last_green.saturating_sub(start) + 1;
                if run_w >= min_tile_w {
                    raw_runs.push(HRun {
                        y,
                        x0: start,
                        x1: last_green,
                    });
                }
            }
        }
    }

    if raw_runs.is_empty() {
        return Vec::new();
    }

    // 2. Collapse vertically adjacent thick border lines (e.g. a 4px-thick green stroke) into one
    //    representative horizontal edge (keeping the widest span).
    let mut edges: Vec<HRun> = Vec::new();
    for run in raw_runs {
        if let Some(prev) = edges.iter_mut().rev().take(8).find(|e| {
            run.y.saturating_sub(e.y) <= 8
                && e.x0.abs_diff(run.x0) <= 18
                && e.x1.abs_diff(run.x1) <= 18
        }) {
            prev.x0 = prev.x0.min(run.x0);
            prev.x1 = prev.x1.max(run.x1);
        } else {
            edges.push(run);
        }
    }

    // Lazy per-x_center prefix sums of rows having a green pixel in [x_center-6..=x_center+6].
    // Eliminates O(H^3) rescanning on green charts/slides while producing bit-identical coverage.
    let mut vert_prefix_cache: std::collections::HashMap<u32, Vec<u32>> =
        std::collections::HashMap::new();
    let mut vert_coverage = |x_center: u32, y0: u32, y1: u32| -> f32 {
        let total = y1.saturating_sub(y0) + 1;
        if total == 0 {
            return 0.0;
        }
        let prefix = vert_prefix_cache.entry(x_center).or_insert_with(|| {
            let x_lo = x_center.saturating_sub(6) as usize;
            let x_hi = (x_center + 6).min(width - 1) as usize;
            let mut p = Vec::with_capacity(h + 1);
            p.push(0u32);
            let mut acc = 0u32;
            for y in 0..h {
                let row_start = y * row_stride;
                let row = &pixels[row_start..row_start + min_row];
                if (x_lo..=x_hi).any(|xx| pixel_is_green(row, xx, bpp, r_off, g_off, b_off)) {
                    acc += 1;
                }
                p.push(acc);
            }
            p
        });
        let hits = prefix[y1 as usize + 1] - prefix[y0 as usize];
        hits as f32 / total as f32
    };

    // 3. Pair top and bottom horizontal edges that share left & right green vertical borders.
    let mut candidates: Vec<TileRect> = Vec::new();
    for i in 0..edges.len() {
        let top = edges[i];
        for bot in edges.iter().skip(i + 1) {
            let tile_h = bot.y.saturating_sub(top.y) + 1;
            if tile_h < min_tile_h {
                continue;
            }
            if top.x0.abs_diff(bot.x0) > 28 || top.x1.abs_diff(bot.x1) > 28 {
                continue;
            }
            let x0 = top.x0.min(bot.x0);
            let x1 = top.x1.max(bot.x1);
            let tile_w = x1.saturating_sub(x0) + 1;
            if tile_w < min_tile_w {
                continue;
            }
            // Check left and right vertical edges inset by a few pixels to ignore rounded corners.
            let y_inner0 = (top.y + 4).min(bot.y);
            let y_inner1 = bot.y.saturating_sub(4).max(y_inner0);
            let left_cov = vert_coverage(x0, y_inner0, y_inner1);
            if left_cov < 0.70 {
                continue;
            }
            let right_cov = vert_coverage(x1, y_inner0, y_inner1);
            if right_cov >= 0.70 {
                candidates.push(TileRect {
                    x: x0,
                    y: top.y,
                    width: tile_w,
                    height: tile_h,
                });
            }
        }
    }

    // 4. Deduplicate nested/overlapping border rings (prefer larger outer rectangle).
    candidates.sort_by_key(|r| std::cmp::Reverse(r.width as u64 * r.height as u64));
    let mut unique: Vec<TileRect> = Vec::new();
    for cand in candidates {
        let overlaps_existing = unique.iter().any(|u| iou(cand, *u) >= 0.60);
        if !overlaps_existing {
            unique.push(cand);
        }
    }
    unique
}

fn iou(a: TileRect, b: TileRect) -> f32 {
    let ax2 = a.x.saturating_add(a.width);
    let ay2 = a.y.saturating_add(a.height);
    let bx2 = b.x.saturating_add(b.width);
    let by2 = b.y.saturating_add(b.height);
    let ix1 = a.x.max(b.x);
    let iy1 = a.y.max(b.y);
    let ix2 = ax2.min(bx2);
    let iy2 = ay2.min(by2);
    if ix2 <= ix1 || iy2 <= iy1 {
        return 0.0;
    }
    let inter = (ix2 - ix1) as f32 * (iy2 - iy1) as f32;
    let union = (a.width as f32 * a.height as f32) + (b.width as f32 * b.height as f32) - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Crops the bottom-left participant name-pill region from a Zoom active-speaker tile and
/// upscales small crops so Vision OCR reads tiny 10–12pt overlays accurately.
pub fn crop_name_pill_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    tile: TileRect,
) -> Option<(Vec<u8>, u32, u32)> {
    crop_name_pill_strided(
        rgb,
        width,
        height,
        3,
        (width as usize).checked_mul(3)?,
        false,
        tile,
    )
}

/// Crops the bottom-left participant name-pill region directly from a strided RGB/BGRA/RGBA frame
/// into an upscaled RGB24 buffer without converting the full window frame to RGB.
pub fn crop_name_pill_strided(
    pixels: &[u8],
    width: u32,
    height: u32,
    bpp: usize,
    row_stride: usize,
    is_bgra: bool,
    tile: TileRect,
) -> Option<(Vec<u8>, u32, u32)> {
    let w = width as usize;
    let h = height as usize;
    if (bpp != 3 && bpp != 4) || w == 0 || h == 0 {
        return None;
    }
    let min_row = w.checked_mul(bpp)?;
    let required = (h - 1).checked_mul(row_stride)?.checked_add(min_row)?;
    if row_stride < min_row || pixels.len() < required {
        return None;
    }
    // Inset slightly past the green border stroke; take bottom 22% (clamped 28..96px) and left 72%.
    let inset_x = (tile.width / 80).clamp(3, 10);
    let inset_y = (tile.height / 80).clamp(3, 10);
    let pill_h = ((tile.height as f32 * 0.22).round() as u32)
        .clamp(28, 96)
        .min(tile.height.saturating_sub(inset_y * 2).max(1));
    let pill_w = ((tile.width as f32 * 0.72).round() as u32)
        .clamp(80, tile.width)
        .min(tile.width.saturating_sub(inset_x * 2).max(1));

    let x0 = tile.x.saturating_add(inset_x).min(width.saturating_sub(1));
    let y1 = tile
        .y
        .saturating_add(tile.height)
        .saturating_sub(inset_y)
        .min(height);
    let y0 = y1.saturating_sub(pill_h).max(tile.y);
    let x1 = x0.saturating_add(pill_w).min(width);
    let cw = x1.saturating_sub(x0);
    let ch = y1.saturating_sub(y0);
    if cw < 16 || ch < 12 {
        return None;
    }

    let (r_off, g_off, b_off) = if is_bgra { (2, 1, 0) } else { (0, 1, 2) };
    let mut raw_crop = vec![0u8; (cw as usize) * (ch as usize) * 3];
    for cy in 0..ch as usize {
        let src_row_start = ((y0 as usize) + cy) * row_stride + (x0 as usize) * bpp;
        let dst_row = &mut raw_crop[cy * (cw as usize) * 3..(cy + 1) * (cw as usize) * 3];
        for cx in 0..cw as usize {
            let s = src_row_start + cx * bpp;
            let d = cx * 3;
            dst_row[d] = pixels[s + r_off];
            dst_row[d + 1] = pixels[s + g_off];
            dst_row[d + 2] = pixels[s + b_off];
        }
    }

    // Upscale compact crops so small white-on-dark Zoom name tags OCR crisply.
    if ch < 56 {
        let crop = ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(cw, ch, raw_crop)?;
        let scale = if ch < 32 { 3 } else { 2 };
        let resized = imageops::resize(
            &crop,
            cw.saturating_mul(scale),
            ch.saturating_mul(scale),
            imageops::FilterType::Triangle,
        );
        let rw = resized.width();
        let rh = resized.height();
        return Some((resized.into_raw(), rw, rh));
    }

    Some((raw_crop, cw, ch))
}

/// Encodes an RGB buffer as PNG bytes for Apple Vision OCR (`vision_ocr` / `DefaultOcrEngine`).
pub fn encode_rgb_png(rgb: &[u8], width: u32, height: u32) -> Option<Vec<u8>> {
    let img = ImageBuffer::<Rgb<u8>, _>::from_raw(width, height, rgb.to_vec())?;
    let mut out = Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Png).ok()?;
    Some(out.into_inner())
}

/// Tier 2 (end-to-end visual): Detects the active speaker from a captured Zoom RGB frame using
/// green border localization + bottom-left name-pill OCR (or floating-strip `"Talking:"` OCR).
pub fn extract_speaker_from_visual_frame<F>(
    rgb: &[u8],
    width: u32,
    height: u32,
    is_floating_window: bool,
    local_user_name: Option<&str>,
    ocr_fn: F,
) -> Option<DetectedActiveSpeaker>
where
    F: Fn(&[u8]) -> Option<String>,
{
    extract_speaker_from_strided_frame(
        rgb,
        width,
        height,
        3,
        (width as usize).checked_mul(3)?,
        false,
        is_floating_window,
        local_user_name,
        ocr_fn,
    )
}

/// Strided BGRA/RGBA/RGB version of `extract_speaker_from_visual_frame` that scans green borders
/// and crops the tiny name pill directly without converting the full window frame to RGB.
#[allow(clippy::too_many_arguments)]
pub fn extract_speaker_from_strided_frame<F>(
    pixels: &[u8],
    width: u32,
    height: u32,
    bpp: usize,
    row_stride: usize,
    is_bgra: bool,
    is_floating_window: bool,
    local_user_name: Option<&str>,
    ocr_fn: F,
) -> Option<DetectedActiveSpeaker>
where
    F: Fn(&[u8]) -> Option<String>,
{
    let tiles =
        detect_zoom_green_speaker_tiles_strided(pixels, width, height, bpp, row_stride, is_bgra);
    if tiles.len() == 1 {
        let (pill_rgb, pw, ph) =
            crop_name_pill_strided(pixels, width, height, bpp, row_stride, is_bgra, tiles[0])?;
        let png = encode_rgb_png(&pill_rgb, pw, ph)?;
        let ocr_text = ocr_fn(&png)?;
        // Pick the cleanest non-chrome OCR line inside the bottom-left pill.
        let mut candidates = Vec::new();
        for line in ocr_text.lines() {
            if let Some(name) = clean_speaker_name(line, local_user_name) {
                candidates.push(name);
            }
        }
        // Prefer the last valid line (name pill sits at the very bottom of the tile).
        let name = candidates.pop()?;
        return Some(DetectedActiveSpeaker {
            name,
            source: ActiveSpeakerSource::ZoomVisualBorderOcr,
            confidence: 0.85,
        });
    }

    // Multiple tiles highlighted simultaneously => overlapping speech; skip rather than guess.
    if tiles.len() > 1 {
        return None;
    }

    // Compact audio-only floating strip ("zoom floating video window") showing "Talking: <Name>".
    if is_floating_window && height <= 140 && width >= 120 {
        let (rgb, rw, rh) = crate::capture::downsample_strided_pixels_to_rgb(
            pixels, width, height, bpp, row_stride, is_bgra, 0,
        );
        let png = encode_rgb_png(&rgb, rw, rh)?;
        let ocr_text = ocr_fn(&png)?;
        for line in ocr_text.lines() {
            let lower = line.trim().to_lowercase();
            if lower.contains("talking:") || lower.contains("is talking") {
                if let Some(name) = clean_speaker_name(line, local_user_name) {
                    return Some(DetectedActiveSpeaker {
                        name,
                        source: ActiveSpeakerSource::ZoomVisualFloatingOcr,
                        confidence: 0.82,
                    });
                }
            }
        }
    }

    None
}

/// Conservative per-session consensus engine that binds Zoom active-speaker detections to
/// anonymous diarizer clusters (`Speaker 1`, `Speaker 2`, ...) without ever overwriting manual
/// renames or colliding two clusters onto the same person's name.
#[derive(Debug, Default)]
pub struct MeetingSpeakerAutoLabeler {
    votes: HashMap<String, HashMap<String, (String, u32)>>,
    locked_speakers: HashSet<String>,
}

impl MeetingSpeakerAutoLabeler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all per-call votes and locks (call on Record Mode reset / new call).
    pub fn reset(&mut self) {
        self.votes.clear();
        self.locked_speakers.clear();
    }

    /// Marks a speaker as manually renamed so auto-labeling will never touch it.
    pub fn mark_locked(&mut self, speaker_id: &str) {
        self.locked_speakers.insert(speaker_id.to_string());
        self.votes.remove(speaker_id);
    }

    /// Records an active-speaker observation for `speaker_id` and returns `Some(label)` once
    /// consensus is reached and safe to apply.
    pub fn observe(
        &mut self,
        speaker_id: &str,
        current_label: &str,
        other_speaker_labels: &[String],
        detected: &DetectedActiveSpeaker,
        turn_dur_secs: f32,
    ) -> Option<String> {
        if self.locked_speakers.contains(speaker_id) || !is_generic_speaker_label(current_label) {
            self.locked_speakers.insert(speaker_id.to_string());
            return None;
        }

        let name = clean_speaker_name(&detected.name, None)?;
        let norm_key = name.to_lowercase();

        // Never assign a name already held by another speaker cluster in the same session.
        if other_speaker_labels
            .iter()
            .any(|other| other.trim().to_lowercase() == norm_key)
        {
            return None;
        }

        let per_speaker = self.votes.entry(speaker_id.to_string()).or_default();
        let entry = per_speaker
            .entry(norm_key.clone())
            .or_insert_with(|| (name.clone(), 0));
        entry.1 = entry.1.saturating_add(1);
        // Prefer the latest casing/spelling (e.g. if second OCR read is cleaner).
        if name.len() >= entry.0.len() {
            entry.0 = name;
        }
        let count = entry.1;
        let chosen = entry.0.clone();

        // Check whether a rival name also has votes on this cluster (ambiguous handoff).
        let rival_votes: u32 = per_speaker
            .iter()
            .filter(|(k, _)| k.as_str() != norm_key.as_str())
            .map(|(_, (_, c))| *c)
            .max()
            .unwrap_or(0);

        let ready = match detected.source {
            ActiveSpeakerSource::ZoomAccessibility => {
                (count >= 1 && rival_votes == 0 && turn_dur_secs >= 1.0)
                    || count >= rival_votes.saturating_add(2)
            }
            ActiveSpeakerSource::ZoomVisualBorderOcr
            | ActiveSpeakerSource::ZoomVisualFloatingOcr => {
                (count >= 2 && count > rival_votes)
                    || (count == 1
                        && rival_votes == 0
                        && turn_dur_secs >= 2.5
                        && chosen.contains(' '))
            }
        };

        if ready {
            self.locked_speakers.insert(speaker_id.to_string());
            self.votes.remove(speaker_id);
            Some(chosen)
        } else {
            None
        }
    }
}

/// Probes any active Zoom meeting window on macOS (AX first, per-window visual border + Vision OCR
/// fallback). Returns `None` immediately when no Zoom meeting window is open.
#[cfg(target_os = "macos")]
pub fn probe_zoom_active_speaker(local_user_name: Option<&str>) -> Option<DetectedActiveSpeaker> {
    let json = crate::macos_ffi::macos_list_app_windows(Some("zoom"))?;
    let all_windows: Vec<ZoomWindowInfo> = serde_json::from_str(&json).ok()?;
    let meeting_windows = select_zoom_meeting_windows(&all_windows);
    let primary = *meeting_windows.first()?;

    // Tier 1: Accessibility tree (fast, works behind windows, zero GPU).
    if let Some(ax_json) = crate::macos_ffi::ax_extract_app_windows(primary.pid, 160, 4000) {
        if let Ok(ax_windows) = serde_json::from_str::<Vec<AxWindowTexts>>(&ax_json) {
            if let Some(speaker) = extract_active_speaker_from_ax(&ax_windows, local_user_name) {
                return Some(speaker);
            }
        }
    }

    // Tier 2: Per-window ScreenCaptureKit capture + direct strided green border + Apple Vision OCR.
    for win in meeting_windows.into_iter().take(2) {
        let Some(frame) = crate::macos_ffi::macos_capture_window_bgra(win.window_id, 1280) else {
            continue;
        };
        let is_floating = is_zoom_floating_window_title(&win.title);
        if let Some(speaker) = extract_speaker_from_strided_frame(
            frame.as_bytes(),
            frame.width(),
            frame.height(),
            4,
            frame.bytes_per_row(),
            frame.is_bgra(),
            is_floating,
            local_user_name,
            crate::macos_ffi::vision_ocr,
        ) {
            return Some(speaker);
        }
    }

    None
}

/// Probes a specific window matching `owner_substring` (e.g. a Chrome tab displaying a mock Zoom
/// UI) through the exact same `ScreenCaptureKit` -> green border -> Apple Vision OCR pipeline.
#[cfg(target_os = "macos")]
pub fn probe_window_visual_speaker(
    owner_substring: &str,
    title_substring: Option<&str>,
    local_user_name: Option<&str>,
) -> Option<(ZoomWindowInfo, DetectedActiveSpeaker)> {
    let json = crate::macos_ffi::macos_list_app_windows(Some(owner_substring))?;
    let windows: Vec<ZoomWindowInfo> = serde_json::from_str(&json).ok()?;
    let needle = title_substring.map(|s| s.to_lowercase());
    let mut candidates: Vec<ZoomWindowInfo> = windows
        .into_iter()
        .filter(|w| {
            w.width >= 160.0
                && w.height >= 80.0
                && needle
                    .as_ref()
                    .map(|n| w.title.to_lowercase().contains(n))
                    .unwrap_or(true)
        })
        .collect();
    candidates.sort_by_key(|w| (!w.onscreen, -(w.width as i64 * w.height as i64)));

    for win in candidates.into_iter().take(3) {
        let Some(frame) = crate::macos_ffi::macos_capture_window_bgra(win.window_id, 1280) else {
            continue;
        };
        let is_floating = is_zoom_floating_window_title(&win.title);
        if let Some(speaker) = extract_speaker_from_strided_frame(
            frame.as_bytes(),
            frame.width(),
            frame.height(),
            4,
            frame.bytes_per_row(),
            frame.is_bgra(),
            is_floating,
            local_user_name,
            crate::macos_ffi::vision_ocr,
        ) {
            return Some((win, speaker));
        }
    }
    None
}

#[cfg(not(target_os = "macos"))]
pub fn probe_zoom_active_speaker(_local_user_name: Option<&str>) -> Option<DetectedActiveSpeaker> {
    None
}

fn strip_ascii_prefix_ci<'a>(s: &'a str, prefix_lower: &str) -> Option<&'a str> {
    let prefix_len = prefix_lower.len();
    if s.len() < prefix_len || !s.is_char_boundary(prefix_len) {
        return None;
    }
    if s[..prefix_len].eq_ignore_ascii_case(prefix_lower) {
        Some(&s[prefix_len..])
    } else {
        None
    }
}

fn strip_ascii_suffix_ci<'a>(s: &'a str, suffix_lower: &str) -> Option<&'a str> {
    let suffix_len = suffix_lower.len();
    if s.len() < suffix_len {
        return None;
    }
    let split = s.len() - suffix_len;
    if !s.is_char_boundary(split) {
        return None;
    }
    if s[split..].eq_ignore_ascii_case(suffix_lower) {
        Some(&s[..split])
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill_rect(rgb: &mut [u8], img_w: u32, x0: u32, y0: u32, w: u32, h: u32, color: [u8; 3]) {
        for y in y0..(y0 + h) {
            let row = (y as usize) * (img_w as usize);
            for x in x0..(x0 + w) {
                let idx = (row + x as usize) * 3;
                rgb[idx..idx + 3].copy_from_slice(&color);
            }
        }
    }

    fn stroke_rect(rgb: &mut [u8], img_w: u32, rect: TileRect, thickness: u32, color: [u8; 3]) {
        fill_rect(rgb, img_w, rect.x, rect.y, rect.width, thickness, color);
        fill_rect(
            rgb,
            img_w,
            rect.x,
            rect.y + rect.height - thickness,
            rect.width,
            thickness,
            color,
        );
        fill_rect(rgb, img_w, rect.x, rect.y, thickness, rect.height, color);
        fill_rect(
            rgb,
            img_w,
            rect.x + rect.width - thickness,
            rect.y,
            thickness,
            rect.height,
            color,
        );
    }

    /// Minimal crisp 5x7 uppercase/lowercase bitmap glyphs for rendering synthetic Zoom name pills
    /// in offline Apple Vision OCR tests without needing any external font files.
    fn glyph_5x7(ch: char) -> [u8; 7] {
        match ch.to_ascii_uppercase() {
            'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
            'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
            'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
            'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
            'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
            'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
            'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
            'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
            'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
            'M' => [0b10001, 0b11011, 0b10101, 0b10001, 0b10001, 0b10001, 0b10001],
            'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
            'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
            'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
            'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
            'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
            'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b01010, 0b00100],
            _ => [0; 7],
        }
    }

    fn draw_bitmap_text(
        rgb: &mut [u8],
        img_w: u32,
        x0: u32,
        y0: u32,
        scale: u32,
        text: &str,
        color: [u8; 3],
    ) {
        let mut cursor_x = x0;
        for ch in text.chars() {
            if ch == ' ' {
                cursor_x += scale * 4;
                continue;
            }
            let rows = glyph_5x7(ch);
            for (ry, bits) in rows.iter().enumerate() {
                for rx in 0..5u32 {
                    if (bits >> (4 - rx)) & 1 == 1 {
                        fill_rect(
                            rgb,
                            img_w,
                            cursor_x + rx * scale,
                            y0 + (ry as u32) * scale,
                            scale,
                            scale,
                            color,
                        );
                    }
                }
            }
            cursor_x += scale * 6;
        }
    }

    fn make_synthetic_zoom_gallery(active_tiles: &[usize]) -> (Vec<u8>, u32, u32) {
        let w = 1280u32;
        let h = 720u32;
        let mut rgb = vec![18u8; (w * h * 3) as usize]; // Zoom dark window backdrop

        // 2x2 Gallery View tiles with bottom-left dark name pills.
        let tiles = [
            (24u32, 36u32, 600u32, 300u32, "ALICE CHEN"),
            (656u32, 36u32, 600u32, 300u32, "BOB SMITH"),
            (24u32, 364u32, 600u32, 300u32, "CAROL LEE"),
            (656u32, 364u32, 600u32, 300u32, "DAVID KIM"),
        ];

        for (idx, &(tx, ty, tw, th, name)) in tiles.iter().enumerate() {
            // Video tile body (neutral dark blue-gray)
            fill_rect(&mut rgb, w, tx, ty, tw, th, [42, 46, 56]);
            // Bottom-left dark translucent Zoom name pill
            let pill_x = tx + 10;
            let pill_y = ty + th - 46;
            fill_rect(&mut rgb, w, pill_x, pill_y, 260, 36, [12, 14, 18]);
            draw_bitmap_text(&mut rgb, w, pill_x + 12, pill_y + 8, 3, name, [248, 248, 248]);
            // Tiny green encryption shield icon in top-left of window (must NOT trigger detector!)
            fill_rect(&mut rgb, w, 12, 10, 14, 14, [76, 217, 100]);

            if active_tiles.contains(&idx) {
                // Zoom's bright green active-speaker border (4px thick)
                stroke_rect(
                    &mut rgb,
                    w,
                    TileRect {
                        x: tx,
                        y: ty,
                        width: tw,
                        height: th,
                    },
                    4,
                    [76, 217, 100],
                );
            }
        }

        (rgb, w, h)
    }

    #[test]
    fn clean_speaker_name_strips_zoom_annotations_and_rejects_self_or_chrome() {
        assert_eq!(
            clean_speaker_name("Talking: Alice Chen (Host)", None).as_deref(),
            Some("Alice Chen")
        );
        assert_eq!(
            clean_speaker_name("Bob Smith is talking ...", None).as_deref(),
            Some("Bob Smith")
        );
        assert_eq!(
            clean_speaker_name("Carol Lee (Co-host), Computer audio unmuted", None).as_deref(),
            Some("Carol Lee")
        );
        assert_eq!(clean_speaker_name("Talking: Howard (Me)", None), None);
        assert_eq!(
            clean_speaker_name("Talking: Howard Huang", Some("Howard Huang")),
            None
        );
        assert_eq!(clean_speaker_name("Share Screen", None), None);
        assert_eq!(clean_speaker_name("Mute", None), None);
        assert_eq!(clean_speaker_name("Talking: ", None), None);
        assert_eq!(clean_speaker_name("Speaker 1", None), None);
    }

    #[test]
    fn ax_parser_extracts_single_active_speaker_and_rejects_overlap_or_lobby() {
        let windows = vec![
            AxWindowTexts {
                title: "Zoom Workplace".into(),
                texts: vec!["Talking: Ghost Name".into()],
            },
            AxWindowTexts {
                title: "Zoom Meeting".into(),
                texts: vec![
                    "Mute".into(),
                    "Participants".into(),
                    "Talking: Alice Chen (Host)".into(),
                ],
            },
        ];
        let detected = extract_active_speaker_from_ax(&windows, Some("Howard")).unwrap();
        assert_eq!(detected.name, "Alice Chen");
        assert_eq!(detected.source, ActiveSpeakerSource::ZoomAccessibility);

        // Two people marked talking simultaneously => ambiguous => None.
        let overlap = vec![AxWindowTexts {
            title: "zoom floating video window".into(),
            texts: vec![
                "Talking: Alice Chen".into(),
                "Bob Smith is talking ...".into(),
            ],
        }];
        assert_eq!(extract_active_speaker_from_ax(&overlap, None), None);
    }

    #[test]
    fn visual_detector_finds_exact_active_green_tile_and_rejects_overlap() {
        let (rgb, w, h) = make_synthetic_zoom_gallery(&[2]);
        let tiles = detect_zoom_green_speaker_tiles(&rgb, w, h);
        assert_eq!(tiles.len(), 1, "expected exactly 1 highlighted tile: {tiles:?}");
        let tile = tiles[0];
        assert!(tile.x.abs_diff(24) <= 6);
        assert!(tile.y.abs_diff(364) <= 6);
        assert!(tile.width.abs_diff(600) <= 12);
        assert!(tile.height.abs_diff(300) <= 12);

        // End-to-end visual extraction with mock OCR verifies name-pill crop & cleanup.
        let speaker = extract_speaker_from_visual_frame(&rgb, w, h, false, None, |png| {
            assert!(!png.is_empty());
            Some("Carol Lee (Host)".into())
        })
        .unwrap();
        assert_eq!(speaker.name, "Carol Lee");
        assert_eq!(speaker.source, ActiveSpeakerSource::ZoomVisualBorderOcr);

        // Zero active tiles => None.
        let (quiet_rgb, qw, qh) = make_synthetic_zoom_gallery(&[]);
        assert!(detect_zoom_green_speaker_tiles(&quiet_rgb, qw, qh).is_empty());

        // Two active tiles (overlap) => visual extractor returns None.
        let (overlap_rgb, ow, oh) = make_synthetic_zoom_gallery(&[0, 3]);
        assert_eq!(detect_zoom_green_speaker_tiles(&overlap_rgb, ow, oh).len(), 2);
        assert_eq!(
            extract_speaker_from_visual_frame(&overlap_rgb, ow, oh, false, None, |_| {
                Some("Alice Chen".into())
            }),
            None
        );
    }

    #[test]
    fn auto_labeler_locks_consensus_protects_manual_rename_and_avoids_collisions() {
        let mut labeler = MeetingSpeakerAutoLabeler::new();
        let visual_alice = DetectedActiveSpeaker {
            name: "Alice Chen".into(),
            source: ActiveSpeakerSource::ZoomVisualBorderOcr,
            confidence: 0.85,
        };
        let ax_bob = DetectedActiveSpeaker {
            name: "Bob Smith".into(),
            source: ActiveSpeakerSource::ZoomAccessibility,
            confidence: 0.95,
        };

        // Short visual turn requires 2 consistent hits before auto-labeling.
        assert_eq!(
            labeler.observe("spk-1", "Speaker 1", &[], &visual_alice, 1.4),
            None
        );
        assert_eq!(
            labeler
                .observe("spk-1", "Speaker 1", &[], &visual_alice, 1.2)
                .as_deref(),
            Some("Alice Chen")
        );

        // Collision protection: another cluster cannot steal "Alice Chen".
        assert_eq!(
            labeler.observe(
                "spk-2",
                "Speaker 2",
                &["Alice Chen".to_string()],
                &visual_alice,
                3.0
            ),
            None
        );

        // High-confidence AX locks in on a single clean >= 1.0s turn.
        assert_eq!(
            labeler
                .observe(
                    "spk-2",
                    "Speaker 2",
                    &["Alice Chen".to_string()],
                    &ax_bob,
                    1.5
                )
                .as_deref(),
            Some("Bob Smith")
        );

        // Already manually named speaker is never overwritten.
        assert_eq!(
            labeler.observe("spk-3", "Dr. Patel", &[], &ax_bob, 2.0),
            None
        );
    }

    #[test]
    #[ignore = "cold-boots macOS Vision framework (~4s); run via cargo test -p perception -- --ignored"]
    fn synthetic_zoom_gallery_reads_active_speaker_with_real_vision_ocr() {
        let (rgb, w, h) = make_synthetic_zoom_gallery(&[2]);
        let engine = crate::ocr::DefaultOcrEngine;
        let detected = extract_speaker_from_visual_frame(&rgb, w, h, false, None, |png| {
            crate::ocr::OcrEngine::extract_text(&engine, png)
                .ok()
                .flatten()
        })
        .expect("real Apple Vision OCR should read synthetic Zoom active speaker tile");
        assert_eq!(detected.name.to_uppercase(), "CAROL LEE");
        assert_eq!(detected.source, ActiveSpeakerSource::ZoomVisualBorderOcr);
    }

    #[test]
    fn strided_bgra_zoom_tile_detection_and_pill_crop_match_rgb() {
        let (rgb, w, h) = make_synthetic_zoom_gallery(&[2]);
        let stride = (w as usize * 4) + 32;
        let mut bgra = vec![0u8; stride * h as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let s = (y * w as usize + x) * 3;
                let d = y * stride + x * 4;
                bgra[d] = rgb[s + 2];
                bgra[d + 1] = rgb[s + 1];
                bgra[d + 2] = rgb[s];
                bgra[d + 3] = 255;
            }
        }
        let tiles_rgb = detect_zoom_green_speaker_tiles(&rgb, w, h);
        let tiles_bgra = detect_zoom_green_speaker_tiles_strided(&bgra, w, h, 4, stride, true);
        assert_eq!(tiles_bgra, tiles_rgb);
        assert_eq!(tiles_bgra.len(), 1);
        let pill_rgb = crop_name_pill_rgb(&rgb, w, h, tiles_rgb[0]).unwrap();
        let pill_bgra = crop_name_pill_strided(&bgra, w, h, 4, stride, true, tiles_bgra[0]).unwrap();
        assert_eq!(pill_bgra, pill_rgb);
    }

    #[test]
    fn clean_speaker_name_strips_stacked_talking_and_ax_status_clauses() {
        assert_eq!(
            clean_speaker_name("Alice Chen is talking, Audio unmuted", None).as_deref(),
            Some("Alice Chen")
        );
        assert_eq!(
            clean_speaker_name("Alice Chen, Audio unmuted, Video on", None).as_deref(),
            Some("Alice Chen")
        );
        assert_eq!(
            clean_speaker_name(
                "Bob Smith is speaking..., Computer audio muted, Video off",
                None
            )
            .as_deref(),
            Some("Bob Smith")
        );
    }
}
