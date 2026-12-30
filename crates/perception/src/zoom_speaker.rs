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

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::Cursor;
use std::sync::OnceLock;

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
    /// Zoom Workplace Speaker View slot-0 + duplicated-thumbnail heuristic (can lag 1–3 s during
    /// speaker handoffs or hold a pinned participant, so auto-labeling requires stronger consensus).
    ZoomSpeakerViewAccessibility,
    ZoomVisualBorderOcr,
    ZoomVisualFloatingOcr,
    MeetingAccessibility,
    MeetingVisualBorderOcr,
    MeetingRosterElimination,
}

/// Meeting application family used to choose AX parsing rules and active-speaker highlight palette.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MeetingAppKind {
    Zoom,
    GoogleMeet,
    MicrosoftTeams,
    SlackHuddle,
    Discord,
    Webex,
    FaceTime,
    #[default]
    Other,
}

/// Active-speaker border color palette for visual tile-border localization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HighlightPalette {
    ZoomGreen,
    MeetBlue,
    TeamsPurple,
}

/// Snapshot of active-speaker & participant roster signals extracted from a meeting window.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MeetingUiSnapshot {
    pub app: MeetingAppKind,
    pub active_speaker: Option<DetectedActiveSpeaker>,
    pub roster: Vec<String>,
    pub declared_participant_count: Option<usize>,
    pub detected_self_name: Option<String>,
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

/// Classifies an OS window into a known meeting app if it looks like an active call/meeting.
pub fn classify_meeting_window(win: &ZoomWindowInfo) -> Option<MeetingAppKind> {
    if win.width < 120.0 || win.height < 45.0 {
        return None;
    }
    let owner = win.owner_name.trim().to_lowercase();
    let title = win.title.trim().to_lowercase();

    if owner.contains("zoom") {
        return is_zoom_meeting_window_title(&win.title).then_some(MeetingAppKind::Zoom);
    }
    if owner.contains("facetime") {
        return (!title.is_empty()).then_some(MeetingAppKind::FaceTime);
    }
    if owner.contains("teams") {
        if title.is_empty() || title == "microsoft teams" {
            return None;
        }
        return Some(MeetingAppKind::MicrosoftTeams);
    }
    if owner.contains("webex") || owner.contains("cisco") {
        if title.contains("meeting") || title.contains("webex") || title.contains("call") {
            return Some(MeetingAppKind::Webex);
        }
        return None;
    }
    if owner.contains("slack") {
        if title.contains("huddle") || title.contains("slack call") {
            return Some(MeetingAppKind::SlackHuddle);
        }
        return None;
    }
    if owner.contains("discord") {
        return Some(MeetingAppKind::Discord);
    }

    let is_browser = owner.contains("chrome")
        || owner.contains("safari")
        || owner.contains("arc")
        || owner.contains("brave")
        || owner.contains("edge")
        || owner.contains("firefox")
        || owner.contains("dia")
        || owner.contains("zen")
        || owner.contains("opera");
    if is_browser {
        if title.contains("meet - ")
            || title.contains("google meet")
            || title.contains("meet.google.com")
        {
            return Some(MeetingAppKind::GoogleMeet);
        }
        if title.contains("microsoft teams") || title.ends_with("| teams") {
            return Some(MeetingAppKind::MicrosoftTeams);
        }
        if title.contains("slack huddle") {
            return Some(MeetingAppKind::SlackHuddle);
        }
        if title.contains("webex") && title.contains("meeting") {
            return Some(MeetingAppKind::Webex);
        }
        if title.contains("whereby") || title.contains("gather") || title.contains("around") {
            return Some(MeetingAppKind::Other);
        }
    }

    if title.contains("zoom meeting") || title.contains("zoom webinar") {
        return Some(MeetingAppKind::Zoom);
    }
    if title.contains("huddle") || owner.contains("tuple") || owner.contains("gather") {
        return Some(MeetingAppKind::Other);
    }
    None
}

/// Selects and ranks active meeting windows across all supported meeting apps.
pub fn select_meeting_windows<'a>(
    windows: &'a [ZoomWindowInfo],
    preferred_app_hint: Option<&str>,
) -> Vec<(MeetingAppKind, &'a ZoomWindowInfo)> {
    let hint_low = preferred_app_hint
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_lowercase());

    let mut matches: Vec<(MeetingAppKind, &ZoomWindowInfo)> = windows
        .iter()
        .filter_map(|w| classify_meeting_window(w).map(|kind| (kind, w)))
        .collect();

    matches.sort_by_key(|(kind, w)| {
        let hint_boost = hint_low
            .as_deref()
            .map(|h| {
                let owner = w.owner_name.to_lowercase();
                let title = w.title.to_lowercase();
                if owner.contains(h) || title.contains(h) {
                    0i32
                } else {
                    1i32
                }
            })
            .unwrap_or(0);
        let is_floating = *kind == MeetingAppKind::Zoom && is_zoom_floating_window_title(&w.title);
        let is_main_meeting = *kind != MeetingAppKind::Other && !is_floating;
        let rank = match (w.onscreen, is_main_meeting, is_floating) {
            (true, true, _) => 0,
            (true, _, true) => 1,
            (true, false, false) => 2,
            (false, true, _) => 3,
            (false, _, true) => 4,
            (false, false, false) => 5,
        };
        (hint_boost, rank, -(w.width as i64 * w.height as i64))
    });
    matches
}

/// Cached local OS user full name (e.g. `"Sam Taylor"`) used to exclude self-names from
/// remote speaker attribution across all meeting apps.
pub fn detect_local_os_user_full_name() -> Option<&'static str> {
    static CACHED: OnceLock<Option<String>> = OnceLock::new();
    CACHED
        .get_or_init(|| {
            #[cfg(unix)]
            {
                if let Ok(out) = std::process::Command::new("id").arg("-F").output() {
                    if out.status.success() {
                        let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
                        if let Some(cleaned) = clean_speaker_name(&raw, None) {
                            return Some(cleaned);
                        }
                    }
                }
            }
            None
        })
        .as_deref()
}

/// Extracts the local user's display name from meeting AX strings when exposed
/// (e.g. `"Zoom, Sam Taylor, In a calendar event..."` or `"Sam Taylor (You)"`).
pub fn extract_local_user_name_from_ax(windows: &[AxWindowTexts]) -> Option<String> {
    for win in windows {
        for raw in &win.texts {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            // Zoom Workplace header: "Zoom, Sam Taylor, In a calendar event, Pro account"
            if let Some(rest) = strip_ascii_prefix_ci(trimmed, "zoom,") {
                if let Some(first_part) = rest.split(',').next() {
                    if let Some(name) = clean_speaker_name(first_part, None) {
                        return Some(name);
                    }
                }
            }
            // Google Meet / Teams / Slack / Zoom self badges: "Sam Taylor (You)" / "Sam Taylor (Me)".
            // Use ASCII lowercasing so byte indices match `trimmed` even for Unicode chars whose
            // full lowercase expansion changes UTF-8 byte length (e.g. Turkish 'İ' -> "i\u{0307}").
            let lower = trimmed.to_ascii_lowercase();
            for marker in [" (you)", " (me)", "(you)", "(me)"] {
                if let Some(idx) = lower.find(marker) {
                    let candidate = trimmed[..idx].trim();
                    if let Some(name) = clean_speaker_name(candidate, None) {
                        return Some(name);
                    }
                }
            }
        }
    }
    None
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
    // (", Audio unmuted", ", Video on", ", microphone on", etc.) regardless of order.
    loop {
        let mut stripped = false;
        for suffix in [
            "is currently speaking",
            "is talking...",
            "is talking ...",
            "is talking",
            "is speaking...",
            "is speaking ...",
            "is speaking",
            "(speaking)",
            ", currently speaking",
            ", speaking",
            ", talking",
            ", computer audio unmuted",
            ", computer audio muted",
            ", audio unmuted",
            ", audio muted",
            ", microphone on",
            ", microphone off",
            ", mic on",
            ", mic off",
            ", unmuted",
            ", muted",
            ", audio on",
            ", audio off",
            ", video on",
            ", video off",
            ", video started",
            ", video stopped",
            ", camera on",
            ", camera off",
            ", in huddle",
            ", in call",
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
        || lower_before_parens.contains("(you)")
        || lower_before_parens.contains(", you)")
        || lower_before_parens.contains("(you,")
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
    if !(2..=64).contains(&char_len) {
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

/// Returns `true` when a meeting participant tile name looks like a shared conference room,
/// Zoom Room, or room AV hardware endpoint rather than an individual person's name.
///
/// Used as an immediate prior so even the first voice from an obvious conference room is labeled
/// `<Room> · Speaker 1` (while non-obvious room names like `"Yosemite"` are still detected
/// automatically via multi-voice acoustic clustering in [`MeetingSpeakerAutoLabeler`]).
pub fn is_likely_conference_room_name(name: &str) -> bool {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_lowercase();
    let collapsed: String = lower.split_whitespace().collect::<Vec<_>>().join(" ");

    const ROOM_PHRASES: &[&str] = &[
        "zoom room",
        "conference room",
        "conf room",
        "conf. room",
        "meeting room",
        "board room",
        "boardroom",
        "huddle room",
        "war room",
        "training room",
        "briefing room",
        "focus room",
        "phone booth",
        "auditorium",
        "all hands",
        "all-hands",
        "town hall",
        "av room",
        "telepresence",
        "polycom",
        "neat bar",
        "neat board",
        "neat pad",
        "logitech rally",
        "crestron",
        "cisco room",
        "webex room",
        "yealink",
        "lifesize",
        "meeting owl",
        "owl labs",
    ];
    if ROOM_PHRASES.iter().any(|p| collapsed.contains(p)) {
        return true;
    }

    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();

    const ROOM_EXACT_TOKENS: &[&str] = &[
        "room",
        "conf",
        "conference",
        "boardroom",
        "dten",
        "polycom",
        "crestron",
        "bldg",
        "building",
    ];
    if tokens.iter().any(|t| ROOM_EXACT_TOKENS.contains(t)) {
        return true;
    }

    // "Rm 4B" / "Rm 301" (require a digit-bearing sibling token so initials like "RM Smith" never match).
    if tokens.contains(&"rm")
        && tokens
            .iter()
            .any(|t| *t != "rm" && t.chars().any(|c| c.is_ascii_digit()))
    {
        return true;
    }

    // Corporate office/floor room-code prefix: e.g. "HQ-12-Cedar", "HQ 4F Redwood", "HQ-3-Acadia".
    if tokens.len() >= 3 {
        let t0 = tokens[0];
        let t1 = tokens[1];
        let first_is_site_code =
            (2..=4).contains(&t0.len()) && t0.chars().all(|c| c.is_ascii_alphabetic());
        let second_is_floor_or_num = t1.chars().next().is_some_and(|c| c.is_ascii_digit())
            && t1.len() <= 4
            && t1.chars().all(|c| c.is_ascii_alphanumeric());
        if first_is_site_code && second_is_floor_or_num {
            return true;
        }
    }

    // Trailing room seat-capacity badge such as "Yosemite (8)", "Cedar (12p)", or "Sequoia [10]".
    for (open, close) in [('(', ')'), ('[', ']')] {
        if let Some(open_idx) = trimmed.rfind(open) {
            if trimmed.ends_with(close) && open_idx > 0 {
                let inside = trimmed[open_idx + 1..trimmed.len() - 1]
                    .trim()
                    .to_ascii_lowercase();
                let num_part = inside
                    .strip_suffix(" seats")
                    .or_else(|| inside.strip_suffix("ppl"))
                    .or_else(|| inside.strip_suffix('p'))
                    .unwrap_or(&inside)
                    .trim();
                if let Ok(cap) = num_part.parse::<u32>() {
                    if (2..=500).contains(&cap) {
                        return true;
                    }
                }
            }
        }
    }

    false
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

fn parse_declared_participant_count(text: &str) -> Option<usize> {
    let lower = text.to_lowercase();
    for marker in [
        "participants",
        "participant",
        "people",
        "in call",
        "in this huddle",
        "in huddle",
    ] {
        for (idx, _) in lower.match_indices(marker) {
            let before = lower[..idx].trim_end();
            let num_token = before
                .rsplit(|c: char| !c.is_ascii_digit())
                .next()
                .unwrap_or("");
            if let Ok(n) = num_token.parse::<usize>() {
                if (1..=500).contains(&n) {
                    return Some(n);
                }
            }
        }
    }
    None
}

fn is_explicit_talking_ax_line(lower: &str) -> bool {
    lower.starts_with("talking:")
        || lower.starts_with("speaking:")
        || lower.starts_with("active speaker:")
        || lower.ends_with("is talking")
        || lower.ends_with("is talking...")
        || lower.ends_with("is talking ...")
        || lower.ends_with("is speaking")
        || lower.ends_with("is speaking...")
        || lower.ends_with("is speaking ...")
        || lower.ends_with("is currently speaking")
        || lower.ends_with("(speaking)")
        || lower.ends_with(", speaking")
        || lower.ends_with(", currently speaking")
        || lower.contains(" is talking,")
        || lower.contains(" is speaking,")
}

fn is_participant_status_ax_line(lower: &str) -> bool {
    lower.contains(", computer audio unmuted")
        || lower.contains(", computer audio muted")
        || lower.contains(", audio unmuted")
        || lower.contains(", audio muted")
        || lower.ends_with(", microphone on")
        || lower.ends_with(", microphone off")
        || lower.ends_with(", unmuted")
        || lower.ends_with(", muted")
        || lower.ends_with(", audio on")
        || lower.ends_with(", audio off")
        || lower.ends_with(", in huddle")
        || lower.ends_with(", in call")
}

/// Cross-app Tier 1: Extracts active speaker, remote participant roster, participant count, and
/// self-name from any meeting app's macOS Accessibility tree (Zoom, Google Meet, Microsoft Teams,
/// Slack Huddles, Discord, Webex, FaceTime).
///
/// Recognizes:
/// 1. Explicit active-speaker labels across all apps (`"Talking: <Name>"`, `"<Name> is speaking"`,
///    `"<Name>, speaking"`, `"<Name> (speaking)"`).
/// 2. Modern **Zoom Workplace Speaker View** (`"View options, Speaker"` or slot-0 unmuted
///    participant duplicated in the thumbnail strip).
/// 3. **1:1 Roster Elimination** when we have positive proof there are only 2 total participants
///    (self + 1 remote person), working even when no active-speaker badge is exposed.
pub fn extract_meeting_snapshot_from_ax(
    app: MeetingAppKind,
    windows: &[AxWindowTexts],
    explicit_local_user_name: Option<&str>,
) -> MeetingUiSnapshot {
    let detected_self_name = extract_local_user_name_from_ax(windows);
    let effective_local = explicit_local_user_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(detected_self_name.as_deref());

    let mut explicit_names: Vec<String> = Vec::new();
    let mut explicit_seen: HashSet<String> = HashSet::new();
    let mut roster: Vec<String> = Vec::new();
    let mut roster_seen: HashSet<String> = HashSet::new();
    let mut declared_participant_count: Option<usize> = None;
    let mut zoom_speaker_view_active_candidate: Option<String> = None;
    let mut saw_self_in_participants = false;

    for win in windows {
        if app == MeetingAppKind::Zoom
            && !win.title.trim().is_empty()
            && !is_zoom_meeting_window_title(&win.title)
        {
            continue;
        }

        let has_zoom_speaker_view_marker = win
            .texts
            .iter()
            .any(|t| t.trim().eq_ignore_ascii_case("view options, speaker"));
        // Track (cleaned_name, is_unmuted, has_video_clause) for Zoom participant lines in window order.
        let mut zoom_status_lines: Vec<(String, bool, bool)> = Vec::new();

        for raw in &win.texts {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let lower = trimmed.to_lowercase();

            if declared_participant_count.is_none() {
                if let Some(count) = parse_declared_participant_count(trimmed) {
                    declared_participant_count = Some(count);
                }
            }

            if is_explicit_talking_ax_line(&lower) {
                if let Some(name) = clean_speaker_name(trimmed, effective_local) {
                    let key = name.to_lowercase();
                    if explicit_seen.insert(key) {
                        explicit_names.push(name);
                    }
                }
                continue;
            }

            if is_participant_status_ax_line(&lower) {
                let is_muted = lower.contains("audio muted")
                    || lower.ends_with(", muted")
                    || lower.ends_with(", microphone off")
                    || lower.ends_with(", audio off");
                let has_video_clause =
                    lower.contains(", video on") || lower.contains(", video off");

                if let Some(raw_name) = clean_speaker_name(trimmed, None) {
                    let is_self = effective_local
                        .map(|loc| raw_name.eq_ignore_ascii_case(loc))
                        .unwrap_or(false);
                    if is_self {
                        saw_self_in_participants = true;
                    } else {
                        let key = raw_name.to_lowercase();
                        if roster_seen.insert(key) {
                            roster.push(raw_name.clone());
                        }
                    }
                    if app == MeetingAppKind::Zoom {
                        zoom_status_lines.push((raw_name, !is_muted, has_video_clause));
                    }
                }
            }
        }

        // Modern Zoom Workplace Speaker View puts the active speaker FIRST in AX order
        // ("<Name>, Computer audio unmuted", without ", Video on") and repeats them inside the
        // thumbnail strip ("<Name>, Computer audio unmuted, Video on").
        if app == MeetingAppKind::Zoom
            && zoom_speaker_view_active_candidate.is_none()
            && zoom_status_lines.len() >= 2
        {
            let (first_name, first_unmuted, first_has_video) = &zoom_status_lines[0];
            let duplicated_in_strip = zoom_status_lines[1..]
                .iter()
                .any(|(n, _, _)| n.eq_ignore_ascii_case(first_name));
            let is_speaker_view_stage =
                duplicated_in_strip && (has_zoom_speaker_view_marker || !*first_has_video);
            if *first_unmuted && is_speaker_view_stage {
                let is_self = effective_local
                    .map(|loc| first_name.eq_ignore_ascii_case(loc))
                    .unwrap_or(false);
                if !is_self {
                    zoom_speaker_view_active_candidate = Some(first_name.clone());
                }
            }
        }
    }

    let ax_source = if app == MeetingAppKind::Zoom {
        ActiveSpeakerSource::ZoomAccessibility
    } else {
        ActiveSpeakerSource::MeetingAccessibility
    };

    let active_speaker = if explicit_names.len() == 1 {
        Some(DetectedActiveSpeaker {
            name: explicit_names.remove(0),
            source: ax_source,
            confidence: 0.95,
        })
    } else if explicit_names.len() > 1 {
        // Multiple participants explicitly marked talking simultaneously => ambiguous overlap.
        None
    } else if let Some(name) = zoom_speaker_view_active_candidate {
        Some(DetectedActiveSpeaker {
            name,
            source: ActiveSpeakerSource::ZoomSpeakerViewAccessibility,
            confidence: 0.85,
        })
    } else if roster.len() == 1
        && (declared_participant_count == Some(2)
            || (saw_self_in_participants && declared_participant_count.is_none()))
    {
        // Verified 1:1 call (self + 1 remote participant) => unambiguous without active-speaker UI.
        Some(DetectedActiveSpeaker {
            name: roster[0].clone(),
            source: ActiveSpeakerSource::MeetingRosterElimination,
            confidence: 0.88,
        })
    } else {
        None
    };

    MeetingUiSnapshot {
        app,
        active_speaker,
        roster,
        declared_participant_count,
        detected_self_name,
    }
}

/// Tier 1: Extracts an unambiguous active remote speaker from Zoom's macOS Accessibility windows.
///
/// Recognizes both Zoom's native `"Talking: <Name>"` / `"<Name> is talking ..."` elements and
/// Zoom Workplace's Speaker View slot-0 + duplicated-tile layout.
///
/// Returns `None` if no active speaker is reported or if multiple different remote speakers are
/// simultaneously marked as talking.
pub fn extract_active_speaker_from_ax(
    windows: &[AxWindowTexts],
    local_user_name: Option<&str>,
) -> Option<DetectedActiveSpeaker> {
    extract_meeting_snapshot_from_ax(MeetingAppKind::Zoom, windows, local_user_name).active_speaker
}

/// Returns `true` if `(r, g, b)` matches Zoom's bright green / yellow-green active-speaker border.
#[inline]
pub fn is_zoom_active_green(r: u8, g: u8, b: u8) -> bool {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    if max_c.saturating_sub(min_c) < 60 {
        return false;
    }
    // Standard Zoom green (#4CD964, #5AD427, #2FD158, #66E041)
    let classic_green = g >= 145
        && g >= r.saturating_add(20)
        && g >= b.saturating_add(45)
        && b <= 155;
    // Zoom lime / yellow-green active-speaker outline (#92D050, #A4E040, #B5E61D, #C8E64C)
    let lime_green = g >= 170
        && r >= 100
        && g.saturating_add(12) >= r
        && b <= 115
        && g.saturating_sub(b) >= 75;
    classic_green || lime_green
}

/// Returns `true` if `(r, g, b)` matches Google Meet's bright blue active-speaker tile border
/// (`#669DF6`, `#8AB4F8`, `#4285F4`, `#1A73E8`).
#[inline]
pub fn is_meet_active_blue(r: u8, g: u8, b: u8) -> bool {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    if max_c.saturating_sub(min_c) < 55 {
        return false;
    }
    b >= 195 && b >= r.saturating_add(40) && b >= g.saturating_add(15) && r <= 165
}

/// Returns `true` if `(r, g, b)` matches Microsoft Teams' purple/indigo active-speaker tile border
/// (`#6264A7`, `#7B83EB`, `#5B5FC7`, `#7F85F5`).
#[inline]
pub fn is_teams_active_purple(r: u8, g: u8, b: u8) -> bool {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    if max_c.saturating_sub(min_c) < 45 {
        return false;
    }
    b >= 150
        && r >= 80
        && b >= g.saturating_add(25)
        && b >= r.saturating_add(15)
        && b.saturating_sub(r) <= 125
}

#[inline]
fn pixel_matches_palette(palette: HighlightPalette, r: u8, g: u8, b: u8) -> bool {
    match palette {
        HighlightPalette::ZoomGreen => is_zoom_active_green(r, g, b),
        HighlightPalette::MeetBlue => is_meet_active_blue(r, g, b),
        HighlightPalette::TeamsPurple => is_teams_active_purple(r, g, b),
    }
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
    detect_meeting_highlight_tiles_strided(
        rgb,
        width,
        height,
        3,
        (width as usize).saturating_mul(3),
        false,
        HighlightPalette::ZoomGreen,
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
    detect_meeting_highlight_tiles_strided(
        pixels,
        width,
        height,
        bpp,
        row_stride,
        is_bgra,
        HighlightPalette::ZoomGreen,
    )
}

/// Cross-app strided active-speaker border detector supporting Zoom green, Google Meet blue,
/// and Microsoft Teams purple borders (including compact Speaker-View top-strip thumbnails).
pub fn detect_meeting_highlight_tiles_strided(
    pixels: &[u8],
    width: u32,
    height: u32,
    bpp: usize,
    row_stride: usize,
    is_bgra: bool,
    palette: HighlightPalette,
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
    // Sized to catch compact top-strip Speaker View thumbnails (~120x68px on a 1280x800 frame)
    // while still rejecting small status badges and encryption shield icons.
    let min_tile_w = (width / 14).max(80);
    let min_tile_h = (height / 18).max(40);

    #[inline(always)]
    fn pixel_is_highlight(
        row: &[u8],
        x: usize,
        bpp: usize,
        r_off: usize,
        g_off: usize,
        b_off: usize,
        palette: HighlightPalette,
    ) -> bool {
        let off = x * bpp;
        pixel_matches_palette(palette, row[off + r_off], row[off + g_off], row[off + b_off])
    }

    // 1. Find horizontal highlight runs directly from strided pixels (allowing small 3px gaps
    //    for anti-aliasing / rounded corners).
    let mut raw_runs: Vec<HRun> = Vec::new();
    for y in 0..height {
        let row_start = (y as usize) * row_stride;
        let row = &pixels[row_start..row_start + min_row];
        let mut x = 0u32;
        while x < width {
            if !pixel_is_highlight(row, x as usize, bpp, r_off, g_off, b_off, palette) {
                x += 1;
                continue;
            }
            let start = x;
            let mut last_hit = x;
            let mut gap = 0u32;
            while x < width {
                if pixel_is_highlight(row, x as usize, bpp, r_off, g_off, b_off, palette) {
                    last_hit = x;
                    gap = 0;
                } else {
                    gap += 1;
                    if gap > 3 {
                        break;
                    }
                }
                x += 1;
            }
            let run_w = last_hit.saturating_sub(start) + 1;
            if run_w >= min_tile_w {
                raw_runs.push(HRun {
                    y,
                    x0: start,
                    x1: last_hit,
                });
            }
        }
    }

    if raw_runs.is_empty() {
        return Vec::new();
    }

    // 2. Collapse vertically adjacent thick border lines (e.g. a 4px-thick stroke) into one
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

    // Helper: fraction of rows in [y0..=y1] that have a highlight pixel within [x-band .. x+band].
    let vert_coverage = |x_center: u32, y0: u32, y1: u32| -> f32 {
        let total = y1.saturating_sub(y0) + 1;
        if total == 0 {
            return 0.0;
        }
        let x_lo = x_center.saturating_sub(6) as usize;
        let x_hi = (x_center + 6).min(width - 1) as usize;
        let mut hits = 0u32;
        for y in y0..=y1 {
            let row_start = (y as usize) * row_stride;
            let row = &pixels[row_start..row_start + min_row];
            if (x_lo..=x_hi)
                .any(|xx| pixel_is_highlight(row, xx, bpp, r_off, g_off, b_off, palette))
            {
                hits += 1;
            }
        }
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
            let right_cov = vert_coverage(x1, y_inner0, y_inner1);
            if left_cov >= 0.70 && right_cov >= 0.70 {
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
    extract_meeting_speaker_from_strided_frame(
        pixels,
        width,
        height,
        bpp,
        row_stride,
        is_bgra,
        MeetingAppKind::Zoom,
        is_floating_window,
        local_user_name,
        ocr_fn,
    )
}

/// Cross-app strided visual active-speaker extractor using app-appropriate highlight border colors
/// (Zoom green, Google Meet blue, Microsoft Teams purple) + bottom-left name-pill OCR.
#[allow(clippy::too_many_arguments)]
pub fn extract_meeting_speaker_from_strided_frame<F>(
    pixels: &[u8],
    width: u32,
    height: u32,
    bpp: usize,
    row_stride: usize,
    is_bgra: bool,
    app: MeetingAppKind,
    is_floating_window: bool,
    local_user_name: Option<&str>,
    ocr_fn: F,
) -> Option<DetectedActiveSpeaker>
where
    F: Fn(&[u8]) -> Option<String>,
{
    let palette = match app {
        MeetingAppKind::GoogleMeet => HighlightPalette::MeetBlue,
        MeetingAppKind::MicrosoftTeams => HighlightPalette::TeamsPurple,
        _ => HighlightPalette::ZoomGreen,
    };
    let tiles = detect_meeting_highlight_tiles_strided(
        pixels, width, height, bpp, row_stride, is_bgra, palette,
    );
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
        let source = if app == MeetingAppKind::Zoom {
            ActiveSpeakerSource::ZoomVisualBorderOcr
        } else {
            ActiveSpeakerSource::MeetingVisualBorderOcr
        };
        return Some(DetectedActiveSpeaker {
            name,
            source,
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

/// A single speaker-label assignment emitted by [`MeetingSpeakerAutoLabeler::observe_updates`].
///
/// Usually contains one update for the currently observed cluster, or two updates when a second
/// distinct voice speaking under the same meeting tile retroactively promotes that tile to a
/// shared conference room (e.g. `spk-1` -> `"Yosemite · Speaker 1"`, `spk-2` -> `"Yosemite · Speaker 2"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeakerLabelUpdate {
    pub speaker_id: String,
    pub label: String,
}

#[derive(Debug, Clone)]
struct SharedRoomState {
    display_name: String,
    members: Vec<String>,
}

/// Conservative per-session consensus engine that binds meeting active-speaker detections to
/// anonymous diarizer clusters (`Speaker 1`, `Speaker 2`, ...) without ever overwriting manual
/// renames, while automatically handling multi-person conference rooms (`<Room> · Speaker N`).
#[derive(Debug, Default)]
pub struct MeetingSpeakerAutoLabeler {
    votes: HashMap<String, HashMap<String, (String, u32)>>,
    /// Separate per-speaker vote counter for already-owned tiles (`norm_tile_key -> (display, count)`),
    /// kept out of `votes` so a single handoff frame from an already-owned participant never blocks
    /// a newly arriving speaker from locking onto their own unowned tile name.
    room_promotion_votes: HashMap<String, HashMap<String, (String, u32)>>,
    /// Speakers manually renamed by the user (or already non-generic outside auto-labeling).
    manually_locked: HashSet<String>,
    /// Auto-labeled speakers mapped to their normalized meeting tile key.
    auto_assigned: HashMap<String, String>,
    /// Single-speaker auto-labeled tiles: `norm_tile_key -> (speaker_id, display_name)`.
    tile_owner: HashMap<String, (String, String)>,
    /// Multi-speaker / conference-room tiles: `norm_tile_key -> room state`.
    shared_rooms: HashMap<String, SharedRoomState>,
}

impl MeetingSpeakerAutoLabeler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all per-call votes, locks, and room assignments (call on session boundary / new call).
    pub fn reset(&mut self) {
        self.votes.clear();
        self.room_promotion_votes.clear();
        self.manually_locked.clear();
        self.auto_assigned.clear();
        self.tile_owner.clear();
        self.shared_rooms.clear();
    }

    /// Marks a speaker as manually renamed so auto-labeling (and retroactive room promotion)
    /// will never touch it.
    pub fn mark_locked(&mut self, speaker_id: &str) {
        self.manually_locked.insert(speaker_id.to_string());
        self.votes.remove(speaker_id);
        self.room_promotion_votes.remove(speaker_id);
        if let Some(prev_tile) = self.auto_assigned.remove(speaker_id) {
            if self
                .tile_owner
                .get(&prev_tile)
                .is_some_and(|(owner, _)| owner == speaker_id)
            {
                self.tile_owner.remove(&prev_tile);
            }
        }
    }

    /// Cleans up state for a merged-away `source_id` cluster.
    pub fn on_speaker_merged(&mut self, source_id: &str, _target_id: &str) {
        self.votes.remove(source_id);
        self.room_promotion_votes.remove(source_id);
        self.manually_locked.remove(source_id);
        if let Some(tile_key) = self.auto_assigned.remove(source_id) {
            if self
                .tile_owner
                .get(&tile_key)
                .is_some_and(|(owner, _)| owner == source_id)
            {
                self.tile_owner.remove(&tile_key);
            }
            if let Some(room) = self.shared_rooms.get_mut(&tile_key) {
                room.members.retain(|m| m != source_id);
            }
        }
    }

    fn format_room_speaker_label(room_display: &str, slot_one_based: usize) -> String {
        format!("{room_display} · Speaker {slot_one_based}")
    }

    fn consensus_ready(
        source: ActiveSpeakerSource,
        count: u32,
        rival_votes: u32,
        turn_dur_secs: f32,
        chosen: &str,
    ) -> bool {
        match source {
            ActiveSpeakerSource::ZoomAccessibility | ActiveSpeakerSource::MeetingAccessibility => {
                (count >= 1 && rival_votes == 0 && turn_dur_secs >= 1.5)
                    || count >= rival_votes.saturating_add(2)
            }
            ActiveSpeakerSource::ZoomSpeakerViewAccessibility => {
                (count >= 2 && count > rival_votes)
                    || (count == 1 && rival_votes == 0 && turn_dur_secs >= 3.5)
            }
            ActiveSpeakerSource::MeetingRosterElimination => {
                count >= 1 && rival_votes == 0 && turn_dur_secs >= 0.8
            }
            ActiveSpeakerSource::ZoomVisualBorderOcr
            | ActiveSpeakerSource::ZoomVisualFloatingOcr
            | ActiveSpeakerSource::MeetingVisualBorderOcr => {
                (count >= 2 && count > rival_votes)
                    || (count == 1
                        && rival_votes == 0
                        && turn_dur_secs >= 2.5
                        && chosen.contains(' '))
            }
        }
    }

    /// Records an active-speaker observation for `speaker_id` and returns any resulting session
    /// label updates (including retroactive `<Room> · Speaker 1` relabeling when a second distinct
    /// voice proves a tile is a shared conference room).
    pub fn observe_updates(
        &mut self,
        speaker_id: &str,
        current_label: &str,
        other_speaker_labels: &[String],
        detected: &DetectedActiveSpeaker,
        turn_dur_secs: f32,
    ) -> Vec<SpeakerLabelUpdate> {
        if self.manually_locked.contains(speaker_id) || self.auto_assigned.contains_key(speaker_id)
        {
            return Vec::new();
        }
        if !is_generic_speaker_label(current_label) {
            self.manually_locked.insert(speaker_id.to_string());
            self.votes.remove(speaker_id);
            return Vec::new();
        }

        let Some(name) = clean_speaker_name(&detected.name, None) else {
            return Vec::new();
        };
        let norm_key = name.to_lowercase();

        // Check whether this tile is already known to be a shared conference room (either by prior
        // multi-voice detection or by room/hardware naming pattern).
        let is_known_or_pattern_room =
            self.shared_rooms.contains_key(&norm_key) || is_likely_conference_room_name(&name);

        // If another speaker holds this exact label *without* being an auto-assigned tile owner
        // (e.g. the user manually renamed another speaker to this name), never collide on it.
        let held_by_auto_owner = self
            .tile_owner
            .get(&norm_key)
            .filter(|(owner_id, _)| {
                owner_id != speaker_id && !self.manually_locked.contains(owner_id)
            })
            .cloned();
        let held_externally = !is_known_or_pattern_room
            && held_by_auto_owner.is_none()
            && other_speaker_labels
                .iter()
                .any(|other| other.trim().to_lowercase() == norm_key);
        if held_externally {
            return Vec::new();
        }

        // Case 2: Another auto-labeled voice cluster already owns this non-obvious tile name
        // (e.g., a room named "Yosemite"). Track votes in `room_promotion_votes` (separate from
        // `votes`) so a single handoff frame from an already-owned tile never blocks this speaker
        // from locking onto their own unowned tile name, while >= 2 consistent observations under
        // the same owned tile (beating any unowned rival votes) cleanly promote it to a room.
        if !is_known_or_pattern_room {
            if let Some((owner_id, owner_display)) = held_by_auto_owner {
                let promo_per_speaker = self
                    .room_promotion_votes
                    .entry(speaker_id.to_string())
                    .or_default();
                let promo_entry = promo_per_speaker
                    .entry(norm_key.clone())
                    .or_insert_with(|| (name.clone(), 0));
                promo_entry.1 = promo_entry.1.saturating_add(1);
                if name.len() >= promo_entry.0.len() {
                    promo_entry.0 = name;
                }
                let promo_count = promo_entry.1;
                let promo_chosen = promo_entry.0.clone();

                let unowned_rival_votes: u32 = self
                    .votes
                    .get(speaker_id)
                    .map(|m| m.values().map(|(_, c)| *c).max().unwrap_or(0))
                    .unwrap_or(0);
                if !(promo_count >= 2 && promo_count > unowned_rival_votes) {
                    return Vec::new();
                }

                self.tile_owner.remove(&norm_key);
                let display = if promo_chosen.len() > owner_display.len() {
                    promo_chosen
                } else {
                    owner_display
                };
                let room = SharedRoomState {
                    display_name: display.clone(),
                    members: vec![owner_id.clone(), speaker_id.to_string()],
                };
                self.shared_rooms.insert(norm_key.clone(), room);
                self.auto_assigned.insert(speaker_id.to_string(), norm_key);
                self.votes.remove(speaker_id);
                self.room_promotion_votes.remove(speaker_id);
                return vec![
                    SpeakerLabelUpdate {
                        speaker_id: owner_id,
                        label: Self::format_room_speaker_label(&display, 1),
                    },
                    SpeakerLabelUpdate {
                        speaker_id: speaker_id.to_string(),
                        label: Self::format_room_speaker_label(&display, 2),
                    },
                ];
            }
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

        // Case 1: Tile is already a shared conference room or matches room naming patterns.
        if is_known_or_pattern_room {
            if !Self::consensus_ready(detected.source, count, rival_votes, turn_dur_secs, &chosen) {
                return Vec::new();
            }
            let room = self
                .shared_rooms
                .entry(norm_key.clone())
                .or_insert_with(|| SharedRoomState {
                    display_name: chosen.clone(),
                    members: Vec::new(),
                });
            if chosen.len() > room.display_name.len() {
                room.display_name = chosen;
            }
            room.members.push(speaker_id.to_string());
            let slot = room.members.len();
            let label = Self::format_room_speaker_label(&room.display_name, slot);
            self.auto_assigned.insert(speaker_id.to_string(), norm_key);
            self.votes.remove(speaker_id);
            self.room_promotion_votes.remove(speaker_id);
            return vec![SpeakerLabelUpdate {
                speaker_id: speaker_id.to_string(),
                label,
            }];
        }

        // Case 3: Normal individual participant tile.
        if Self::consensus_ready(detected.source, count, rival_votes, turn_dur_secs, &chosen) {
            self.auto_assigned
                .insert(speaker_id.to_string(), norm_key.clone());
            self.tile_owner
                .insert(norm_key, (speaker_id.to_string(), chosen.clone()));
            self.votes.remove(speaker_id);
            self.room_promotion_votes.remove(speaker_id);
            vec![SpeakerLabelUpdate {
                speaker_id: speaker_id.to_string(),
                label: chosen,
            }]
        } else {
            Vec::new()
        }
    }

    /// Convenience wrapper around [`Self::observe_updates`] returning the new label assigned to
    /// `speaker_id`, if any.
    pub fn observe(
        &mut self,
        speaker_id: &str,
        current_label: &str,
        other_speaker_labels: &[String],
        detected: &DetectedActiveSpeaker,
        turn_dur_secs: f32,
    ) -> Option<String> {
        self.observe_updates(
            speaker_id,
            current_label,
            other_speaker_labels,
            detected,
            turn_dur_secs,
        )
        .into_iter()
        .find(|u| u.speaker_id == speaker_id)
        .map(|u| u.label)
    }
}

#[derive(Debug, Clone)]
struct TimelineSample {
    ts_ms: u64,
    speaker: Option<DetectedActiveSpeaker>,
}

const MAX_TIMELINE_SAMPLES: usize = 64;

/// Bounded timestamped ring of background active-speaker observations (~4 KB RAM, <5 µs lookup)
/// so finalized diarized turns correlate against who was actually speaking *during* `[start_ms, end_ms]`
/// rather than probing once after the trailing silence boundary.
#[derive(Debug, Default)]
pub struct MeetingSpeakerTimeline {
    samples: VecDeque<TimelineSample>,
    last_self_name: Option<String>,
}

impl MeetingSpeakerTimeline {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.samples.clear();
        self.last_self_name = None;
    }

    pub fn cached_self_name(&self) -> Option<&str> {
        self.last_self_name.as_deref()
    }

    pub fn record(&mut self, ts_ms: u64, snapshot: MeetingUiSnapshot) {
        if let Some(self_name) = snapshot.detected_self_name {
            self.last_self_name = Some(self_name);
        }
        self.samples.push_back(TimelineSample {
            ts_ms,
            speaker: snapshot.active_speaker,
        });
        while self.samples.len() > MAX_TIMELINE_SAMPLES {
            self.samples.pop_front();
        }
    }

    /// Resolves the dominant active speaker across `[start_ms, end_ms]` (monotonic ms).
    /// Returns `None` if there is no clear majority (>= 60% weighted score) or no recent samples.
    pub fn dominant_speaker_for_window(
        &self,
        start_ms: u64,
        end_ms: u64,
    ) -> Option<DetectedActiveSpeaker> {
        let win_lo = start_ms.saturating_sub(600);
        let win_hi = end_ms.saturating_add(300);
        let mid = start_ms.saturating_add(end_ms) / 2;

        // key -> (total_weight, best_sample_distance, best_detected)
        let mut tallies: HashMap<String, (f32, u64, DetectedActiveSpeaker)> = HashMap::new();
        let mut total_weight = 0.0f32;

        for s in &self.samples {
            if s.ts_ms < win_lo || s.ts_ms > win_hi {
                continue;
            }
            let Some(ref det) = s.speaker else {
                continue;
            };
            let key = det.name.to_lowercase();
            let dist = s.ts_ms.abs_diff(mid);
            // Slightly weight samples closer to the middle of the spoken turn higher.
            let proximity = 1.0 / (1.0 + (dist as f32 / 3000.0));
            let w = det.confidence.max(0.5) * proximity;
            total_weight += w;
            let entry = tallies
                .entry(key)
                .or_insert_with(|| (0.0, dist, det.clone()));
            entry.0 += w;
            if dist < entry.1 || det.confidence > entry.2.confidence {
                entry.1 = dist;
                entry.2 = det.clone();
            }
        }

        if total_weight > 0.0 {
            let mut best: Option<(f32, DetectedActiveSpeaker)> = None;
            for (_, (w, _, det)) in tallies {
                if best.as_ref().map(|(bw, _)| w > *bw).unwrap_or(true) {
                    best = Some((w, det));
                }
            }
            if let Some((best_w, det)) = best {
                if best_w / total_weight >= 0.60 {
                    return Some(det);
                }
            }
            return None;
        }

        // Fallback for very brief turns between polls: check the single nearest sample within ±1.5s.
        self.samples
            .iter()
            .filter_map(|s| {
                let det = s.speaker.as_ref()?;
                let dist = s.ts_ms.abs_diff(mid);
                (dist <= 1500).then_some((dist, det))
            })
            .min_by_key(|(dist, _)| *dist)
            .map(|(_, det)| det.clone())
    }
}

/// Probes the active meeting window across Zoom, Google Meet, Microsoft Teams, Slack Huddles,
/// Discord, Webex, and FaceTime.
///
/// Runs fast AX extraction first (~1–3 ms, zero GPU, works behind other windows). Only runs
/// per-window ScreenCaptureKit + Vision OCR fallback when `allow_visual_fallback` is `true`
/// and AX did not yield an active speaker.
#[cfg(target_os = "macos")]
pub fn probe_meeting_ui_snapshot(
    preferred_app_hint: Option<&str>,
    local_user_name: Option<&str>,
    allow_visual_fallback: bool,
) -> Option<MeetingUiSnapshot> {
    let json = crate::macos_ffi::macos_list_app_windows(None)?;
    let all_windows: Vec<ZoomWindowInfo> = serde_json::from_str(&json).ok()?;
    let meeting_windows = select_meeting_windows(&all_windows, preferred_app_hint);
    let (primary_kind, primary_win) = *meeting_windows.first()?;

    let effective_local = local_user_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| detect_local_os_user_full_name());

    // Tier 1: Accessibility tree (~1-3 ms, zero GPU, works even when window is behind others).
    let mut snapshot = MeetingUiSnapshot {
        app: primary_kind,
        ..Default::default()
    };
    if let Some(ax_json) = crate::macos_ffi::ax_extract_app_windows(primary_win.pid, 160, 4000) {
        if let Ok(ax_windows) = serde_json::from_str::<Vec<AxWindowTexts>>(&ax_json) {
            snapshot = extract_meeting_snapshot_from_ax(primary_kind, &ax_windows, effective_local);
            if snapshot.active_speaker.is_some() || !allow_visual_fallback {
                return Some(snapshot);
            }
        }
    }

    if !allow_visual_fallback {
        return Some(snapshot);
    }

    // Tier 2: Per-window ScreenCaptureKit + app-specific highlight border + Vision OCR.
    let self_for_ocr = effective_local.or(snapshot.detected_self_name.as_deref());
    for (kind, win) in meeting_windows.into_iter().take(2) {
        let Some(frame) = crate::macos_ffi::macos_capture_window_bgra(win.window_id, 1280) else {
            continue;
        };
        let is_floating = kind == MeetingAppKind::Zoom && is_zoom_floating_window_title(&win.title);
        if let Some(speaker) = extract_meeting_speaker_from_strided_frame(
            frame.as_bytes(),
            frame.width(),
            frame.height(),
            4,
            frame.bytes_per_row(),
            frame.is_bgra(),
            kind,
            is_floating,
            self_for_ocr,
            crate::macos_ffi::vision_ocr,
        ) {
            snapshot.app = kind;
            snapshot.active_speaker = Some(speaker);
            return Some(snapshot);
        }
    }

    Some(snapshot)
}

#[cfg(not(target_os = "macos"))]
pub fn probe_meeting_ui_snapshot(
    _preferred_app_hint: Option<&str>,
    _local_user_name: Option<&str>,
    _allow_visual_fallback: bool,
) -> Option<MeetingUiSnapshot> {
    None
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
        assert_eq!(clean_speaker_name("Talking: Sam (Me)", None), None);
        assert_eq!(
            clean_speaker_name("Talking: Sam Taylor", Some("Sam Taylor")),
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
        let detected = extract_active_speaker_from_ax(&windows, Some("Sam")).unwrap();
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

    #[test]
    fn zoom_workplace_speaker_view_ax_extracts_active_speaker_and_ignores_muted_or_self() {
        let active_alex = vec![AxWindowTexts {
            title: "Zoom Meeting".into(),
            texts: vec![
                "Zoom Meeting".into(),
                "Alex Rivera, Computer audio unmuted".into(),
                "Alex Rivera".into(),
                "Maya Chen, Computer audio unmuted, Video on".into(),
                "Maya Chen".into(),
                "Jordan Marie Taylor, Computer audio unmuted, Video on".into(),
                "Jordan Marie Taylor".into(),
                "Sam Taylor, Computer audio unmuted, Video on".into(),
                "Sam Taylor".into(),
                "Alex Rivera, Computer audio unmuted, Video on".into(),
                "Open participants panel, closed, 4 participants".into(),
                "View options, Speaker".into(),
            ],
        }];
        let snap =
            extract_meeting_snapshot_from_ax(MeetingAppKind::Zoom, &active_alex, Some("Sam Taylor"));
        assert_eq!(
            snap.active_speaker.as_ref().map(|s| s.name.as_str()),
            Some("Alex Rivera")
        );
        assert_eq!(snap.declared_participant_count, Some(4));
        assert_eq!(snap.roster.len(), 3);
        assert!(!snap.roster.iter().any(|n| n.eq_ignore_ascii_case("Sam Taylor")));

        // Muted slot-0 speaker must NOT be reported as actively talking.
        let muted_alex = vec![AxWindowTexts {
            title: "Zoom Meeting".into(),
            texts: vec![
                "Zoom Meeting".into(),
                "Alex Rivera, Computer audio muted".into(),
                "Alex Rivera, Computer audio muted, Video on".into(),
                "Sam Taylor, Computer audio unmuted, Video on".into(),
                "Open participants panel, closed, 4 participants".into(),
                "View options, Speaker".into(),
            ],
        }];
        let muted_snap =
            extract_meeting_snapshot_from_ax(MeetingAppKind::Zoom, &muted_alex, Some("Sam Taylor"));
        assert!(muted_snap.active_speaker.is_none());
    }

    #[test]
    fn cross_app_ax_handles_google_meet_teams_and_one_on_one_roster_elimination() {
        let meet = vec![AxWindowTexts {
            title: "Meet - abc-defg-hij".into(),
            texts: vec![
                "Sam Taylor (You)".into(),
                "Priya Patel is speaking".into(),
                "3 people".into(),
            ],
        }];
        let snap = extract_meeting_snapshot_from_ax(MeetingAppKind::GoogleMeet, &meet, None);
        assert_eq!(snap.detected_self_name.as_deref(), Some("Sam Taylor"));
        assert_eq!(
            snap.active_speaker.as_ref().map(|s| s.name.as_str()),
            Some("Priya Patel")
        );
        assert_eq!(
            snap.active_speaker.as_ref().map(|s| s.source),
            Some(ActiveSpeakerSource::MeetingAccessibility)
        );

        // 1:1 call without explicit "is speaking" badge resolves via roster elimination.
        let one_on_one = vec![AxWindowTexts {
            title: "Zoom Meeting".into(),
            texts: vec![
                "Sam Taylor, Computer audio unmuted, Video on".into(),
                "Sarah Lin, Computer audio unmuted, Video on".into(),
                "Open participants panel, closed, 2 participants".into(),
            ],
        }];
        let elim = extract_meeting_snapshot_from_ax(
            MeetingAppKind::Zoom,
            &one_on_one,
            Some("Sam Taylor"),
        );
        assert_eq!(
            elim.active_speaker.as_ref().map(|s| s.name.as_str()),
            Some("Sarah Lin")
        );
        assert_eq!(
            elim.active_speaker.as_ref().map(|s| s.source),
            Some(ActiveSpeakerSource::MeetingRosterElimination)
        );
    }

    #[test]
    fn visual_detector_catches_compact_speaker_view_thumbnail_and_meet_blue_border() {
        // 1280x800 frame with a compact 134x72 top-strip thumbnail (Speaker View layout).
        let (w, h) = (1280u32, 800u32);
        let mut rgb = vec![16u8; (w * h * 3) as usize];
        let thumb = TileRect {
            x: 500,
            y: 44,
            width: 134,
            height: 72,
        };
        fill_rect(&mut rgb, w, thumb.x, thumb.y, thumb.width, thumb.height, [42, 46, 56]);
        stroke_rect(&mut rgb, w, thumb, 3, [76, 217, 100]);
        let tiles = detect_zoom_green_speaker_tiles(&rgb, w, h);
        assert_eq!(tiles.len(), 1, "must detect compact top-strip Speaker View tile");

        // Google Meet blue border on a standard tile.
        let mut meet_rgb = vec![20u8; (w * h * 3) as usize];
        let tile = TileRect {
            x: 80,
            y: 100,
            width: 520,
            height: 300,
        };
        fill_rect(&mut meet_rgb, w, tile.x, tile.y, tile.width, tile.height, [36, 38, 44]);
        stroke_rect(&mut meet_rgb, w, tile, 4, [102, 157, 246]);
        let meet_tiles = detect_meeting_highlight_tiles_strided(
            &meet_rgb,
            w,
            h,
            3,
            (w * 3) as usize,
            false,
            HighlightPalette::MeetBlue,
        );
        assert_eq!(meet_tiles.len(), 1, "must detect Google Meet blue border");
    }

    #[test]
    fn meeting_speaker_timeline_resolves_per_turn_windows_and_rejects_ties() {
        let mut timeline = MeetingSpeakerTimeline::new();
        let make_snap = |name: &str| MeetingUiSnapshot {
            app: MeetingAppKind::Zoom,
            active_speaker: Some(DetectedActiveSpeaker {
                name: name.into(),
                source: ActiveSpeakerSource::ZoomAccessibility,
                confidence: 0.90,
            }),
            ..Default::default()
        };
        timeline.record(10_000, make_snap("Jordan Marie Taylor"));
        timeline.record(11_200, make_snap("Jordan Marie Taylor"));
        timeline.record(12_400, make_snap("Alex Rivera"));
        timeline.record(13_600, make_snap("Alex Rivera"));
        timeline.record(14_800, make_snap("Alex Rivera"));

        let turn1 = timeline.dominant_speaker_for_window(9_800, 11_500).unwrap();
        assert_eq!(turn1.name, "Jordan Marie Taylor");

        let turn2 = timeline.dominant_speaker_for_window(12_500, 15_000).unwrap();
        assert_eq!(turn2.name, "Alex Rivera");

        // Equal 50/50 split across a handoff window must return None rather than guess.
        assert!(timeline.dominant_speaker_for_window(11_100, 12_500).is_none());
    }

    #[test]
    fn conference_room_name_detector_matches_rooms_and_never_flags_human_names() {
        // Explicit room / hardware / corporate office-floor codes / capacity badges -> true
        for room in [
            "HQ-12-Cedar",
            "HQ 4F Redwood",
            "WEST-8-Pine",
            "Zoom Room B",
            "Conf Room 4B",
            "Conference Room Alpha",
            "Boardroom",
            "Rm 301",
            "Yosemite (8)",
            "Cedar [12p]",
            "Neat Bar - 5th Floor",
            "Polycom Studio",
        ] {
            assert!(
                is_likely_conference_room_name(room),
                "expected room name to match: {room}"
            );
        }

        // Normal human names (including substrings like Broom/Armstrong/initials/dept tags) -> false
        for person in [
            "Taylor Brooks",
            "Alice Chen",
            "Jordan Marie Taylor",
            "Ben Broom",
            "Neil Armstrong",
            "RM Smith",
            "Dr. Patel",
            "Sarah Lin (Engineering)",
            "John Smith (1)",
        ] {
            assert!(
                !is_likely_conference_room_name(person),
                "human name must not be classified as a conference room: {person}"
            );
        }
    }

    #[test]
    fn auto_labeler_handles_obvious_and_non_obvious_conference_rooms_and_speaker_view_consensus() {
        let mut labeler = MeetingSpeakerAutoLabeler::new();

        // 1. Zoom Speaker View slot-0 heuristic must NOT lock on a single short 1.2s handoff turn.
        let slot0_alex = DetectedActiveSpeaker {
            name: "Alex Rivera".into(),
            source: ActiveSpeakerSource::ZoomSpeakerViewAccessibility,
            confidence: 0.85,
        };
        assert!(labeler
            .observe_updates("spk-1", "Speaker 1", &[], &slot0_alex, 1.2)
            .is_empty());
        assert_eq!(
            labeler.observe_updates("spk-1", "Speaker 1", &[], &slot0_alex, 1.3),
            vec![SpeakerLabelUpdate {
                speaker_id: "spk-1".into(),
                label: "Alex Rivera".into(),
            }]
        );

        // 2. Obvious conference room name immediately labels from the very first speaker.
        let hq_room = DetectedActiveSpeaker {
            name: "HQ-12-Cedar".into(),
            source: ActiveSpeakerSource::ZoomAccessibility,
            confidence: 0.95,
        };
        assert_eq!(
            labeler.observe_updates("spk-2", "Speaker 2", &["Alex Rivera".into()], &hq_room, 1.8),
            vec![SpeakerLabelUpdate {
                speaker_id: "spk-2".into(),
                label: "HQ-12-Cedar · Speaker 1".into(),
            }]
        );
        assert_eq!(
            labeler.observe_updates(
                "spk-3",
                "Speaker 3",
                &["Alex Rivera".into(), "HQ-12-Cedar · Speaker 1".into()],
                &hq_room,
                1.8
            ),
            vec![SpeakerLabelUpdate {
                speaker_id: "spk-3".into(),
                label: "HQ-12-Cedar · Speaker 2".into(),
            }]
        );

        // 3. Non-obvious conference room name ("Yosemite"):
        //    - First speaker starts as "Yosemite"
        //    - A single stray handoff on spk-5 does NOT promote it yet
        //    - Once spk-5 has 2 consistent observations under "Yosemite", BOTH spk-4 and spk-5
        //      retroactively promote to "Yosemite · Speaker 1" and "Yosemite · Speaker 2"!
        let yosemite = DetectedActiveSpeaker {
            name: "Yosemite".into(),
            source: ActiveSpeakerSource::ZoomAccessibility,
            confidence: 0.95,
        };
        assert_eq!(
            labeler.observe_updates("spk-4", "Speaker 4", &[], &yosemite, 2.0),
            vec![SpeakerLabelUpdate {
                speaker_id: "spk-4".into(),
                label: "Yosemite".into(),
            }]
        );
        assert!(labeler
            .observe_updates("spk-5", "Speaker 5", &["Yosemite".into()], &yosemite, 1.8)
            .is_empty());
        assert_eq!(
            labeler.observe_updates("spk-5", "Speaker 5", &["Yosemite".into()], &yosemite, 1.8),
            vec![
                SpeakerLabelUpdate {
                    speaker_id: "spk-4".into(),
                    label: "Yosemite · Speaker 1".into(),
                },
                SpeakerLabelUpdate {
                    speaker_id: "spk-5".into(),
                    label: "Yosemite · Speaker 2".into(),
                },
            ]
        );
        // 3rd voice in Yosemite immediately becomes Speaker 3 upon consensus.
        assert_eq!(
            labeler.observe_updates(
                "spk-6",
                "Speaker 6",
                &[
                    "Yosemite · Speaker 1".into(),
                    "Yosemite · Speaker 2".into()
                ],
                &yosemite,
                2.0
            ),
            vec![SpeakerLabelUpdate {
                speaker_id: "spk-6".into(),
                label: "Yosemite · Speaker 3".into(),
            }]
        );
    }

    #[test]
    fn extract_local_user_name_from_ax_handles_case_expanding_unicode_without_panicking() {
        // Turkish capital dotted I ('İ', 2 UTF-8 bytes) expands to 3 bytes under `to_lowercase()`
        // ("i\u{0307}"), which previously shifted byte indices and panicked or corrupted slicing.
        let win_turkish_you = vec![AxWindowTexts {
            title: "Zoom Meeting".into(),
            texts: vec!["İrem Kaya (You)".into()],
        }];
        assert_eq!(
            extract_local_user_name_from_ax(&win_turkish_you).as_deref(),
            Some("İrem Kaya")
        );

        let win_turkish_me = vec![AxWindowTexts {
            title: "Meet".into(),
            texts: vec!["İstanbul İpek (ME)".into()],
        }];
        assert_eq!(
            extract_local_user_name_from_ax(&win_turkish_me).as_deref(),
            Some("İstanbul İpek")
        );

        let win_ascii = vec![AxWindowTexts {
            title: "Meet".into(),
            texts: vec!["Sam Taylor (You)".into()],
        }];
        assert_eq!(
            extract_local_user_name_from_ax(&win_ascii).as_deref(),
            Some("Sam Taylor")
        );
    }
}
