use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

fn default_trajectory_retention_days() -> u32 {
    14
}

fn default_trajectory_max_storage_mb() -> u32 {
    200
}

pub const TRAJECTORY_SCHEMA_VERSION: u32 = 1;

pub fn default_ghost_cursor_allowed_apps() -> Vec<String> {
    vec![
        "Orca".to_string(),
        "Visual Studio Code".to_string(),
        "Terminal".to_string(),
    ]
}

/// Coupled glide + pre-click anticipation pacing presets for Ghost Cursor.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum GhostCursorPacing {
    Cautious,
    #[default]
    Balanced,
    Fast,
}

impl GhostCursorPacing {
    /// Returns `(glide_ms, anticipation_ms)` for this pacing preset.
    pub const fn timings_ms(self) -> (u64, u64) {
        match self {
            Self::Cautious => (450, 750),
            Self::Balanced => (220, 380),
            Self::Fast => (120, 150),
        }
    }

    pub const fn glide_ms(self) -> u64 {
        self.timings_ms().0
    }

    pub const fn anticipation_ms(self) -> u64 {
        self.timings_ms().1
    }
}

/// Local trajectory recording settings nested under [`GhostCursorSettings`].
/// Completely inert whenever `GhostCursorSettings::enabled` is `false`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TrajectoryRecordingSettings {
    /// Master toggle for writing local v1 trajectory bundles (strictly `false` by default).
    #[serde(default)]
    pub enabled: bool,
    /// When `true` (default), persist structured AX trees and diffs only (omit PNG crops).
    #[serde(default = "default_true")]
    pub ax_only: bool,
    /// Retention TTL in days before older episodes are pruned (default 14).
    #[serde(default = "default_trajectory_retention_days")]
    pub retention_days: u32,
    /// Maximum on-disk footprint in MB for `trajectories/` before FIFO pruning (default 200).
    #[serde(default = "default_trajectory_max_storage_mb")]
    pub max_storage_mb: u32,
}

impl Default for TrajectoryRecordingSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            ax_only: true,
            retention_days: default_trajectory_retention_days(),
            max_storage_mb: default_trajectory_max_storage_mb(),
        }
    }
}

/// Feature-gated settings for Ghost Cursor visual actions and sidecar lifecycle.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct GhostCursorSettings {
    /// Master feature flag (strictly `false` by default). When `false`, the sidecar never spawns.
    #[serde(default)]
    pub enabled: bool,
    /// Coupled glide duration + pre-click anticipation beat preset.
    #[serde(default)]
    pub pacing: GhostCursorPacing,
    /// When `true`, Ghost Cursor glides and highlights targets without ever dispatching `AXPress`.
    #[serde(default)]
    pub preview_only: bool,
    /// When `true`, actions are restricted strictly to `allowed_apps`.
    #[serde(default = "default_true")]
    pub allowlist_only: bool,
    /// Explicitly allowlisted application names when `allowlist_only` is enabled.
    #[serde(default = "default_ghost_cursor_allowed_apps")]
    pub allowed_apps: Vec<String>,
    /// Local privacy-gated trajectory recording settings (always inert when `enabled == false`).
    #[serde(default)]
    pub trajectory: TrajectoryRecordingSettings,
}

impl Default for GhostCursorSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            pacing: GhostCursorPacing::Balanced,
            preview_only: false,
            allowlist_only: true,
            allowed_apps: default_ghost_cursor_allowed_apps(),
            trajectory: TrajectoryRecordingSettings::default(),
        }
    }
}

/// Visual tone for Ghost Cursor overlay panels.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum GhostTone {
    #[default]
    Emerald,
    Amber,
    Sky,
    Rose,
}

/// 4-tier safety classification for a desktop UI control/surface.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum GhostControlRiskTier {
    /// Highlight/preview only.
    Tier0Inspect,
    /// Reversible UI interaction (tabs, toggles, navigation).
    Tier1Reversible,
    /// Destructive or externally side-effecting control requiring explicit confirmation.
    Tier2MutatingConfirm,
    /// Hard-blocked security/credential surface (never overridable).
    Tier3Forbidden,
}

/// Quartz top-left logical screen rectangle shared across sidecar NDJSON and AX diffs.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct GhostRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl GhostRect {
    pub fn center(self) -> (f64, f64) {
        (self.x + self.width * 0.5, self.y + self.height * 0.5)
    }
}

/// Structured Accessibility control snapshot emitted by the sidecar.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GhostAxControl {
    pub id: String,
    pub role: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    pub bounds: GhostRect,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub supports_press: bool,
    #[serde(default)]
    pub risky: bool,
    #[serde(default)]
    pub secure: bool,
}

/// Structured Accessibility window metadata for multi-window / duplicate-app disambiguation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GhostAxWindow {
    pub window_id: u32,
    pub pid: i32,
    pub app_name: String,
    pub window_title: String,
    pub bounds: GhostRect,
    #[serde(default)]
    pub display_index: u32,
    #[serde(default)]
    pub is_focused: bool,
    #[serde(default)]
    pub is_minimized: bool,
}

/// Structured Accessibility window snapshot emitted by `snapshot_ax`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GhostAxSnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_id: Option<u32>,
    pub pid: i32,
    pub app_name: String,
    pub window_title: String,
    pub window_bounds: GhostRect,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focused_control: Option<GhostAxControl>,
    #[serde(default)]
    pub controls: Vec<GhostAxControl>,
    #[serde(default)]
    pub captured_at_ms: u64,
}

/// Observed value transition on an interactive AX control between pre- and post-snapshots.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct GhostAxValueChange {
    pub control_id: String,
    pub role: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
}

/// Pure-Rust structural diff between two `GhostAxSnapshot` captures.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct GhostAxDiff {
    #[serde(default)]
    pub nodes_added: Vec<GhostAxControl>,
    #[serde(default)]
    pub nodes_removed: Vec<GhostAxControl>,
    #[serde(default)]
    pub focus_changed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_focus_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_focus_id: Option<String>,
    #[serde(default)]
    pub title_changed: bool,
    #[serde(default)]
    pub previous_title: String,
    #[serde(default)]
    pub current_title: String,
    #[serde(default)]
    pub value_changed: Vec<GhostAxValueChange>,
}

impl GhostAxDiff {
    /// Returns `true` when any observable UI state transition occurred.
    pub fn is_meaningful_change(&self) -> bool {
        !self.nodes_added.is_empty()
            || !self.nodes_removed.is_empty()
            || self.focus_changed
            || self.title_changed
            || !self.value_changed.is_empty()
    }
}

/// Structured abort reason reported by the sidecar when a preview or action is cancelled.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GhostAbortReason {
    EscPressed,
    KeyPressed,
    UserClicked,
    UserScrolled,
    MouseMoved,
    ExplicitAbort,
    TargetDrifted,
}

/// Outcome returned by the Ghost Cursor sidecar for every NDJSON request.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GhostActionOutcome {
    Ok,
    Previewed,
    PreviewOnly,
    Executed,
    HumanAbort,
    Aborted,
    Hidden,
    BlockedRisky,
    BlockedForbidden,
    TargetMissing,
    AmbiguousTarget,
    TargetDrifted,
    AxError,
    InvalidRequest,
}

/// Execution timing breakdown reported by the sidecar.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub struct GhostExecutionTiming {
    #[serde(default)]
    pub elapsed_ms: u64,
    #[serde(default)]
    pub glide_ms: u64,
    #[serde(default)]
    pub anticipation_ms: u64,
}

/// Bidirectional NDJSON command payload sent to the Ghost Cursor sidecar.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum GhostSidecarCommand {
    #[serde(rename_all = "camelCase")]
    ListWindows {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        app_name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_title: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pid: Option<i32>,
    },
    #[serde(rename_all = "camelCase")]
    ListControls {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        app_name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_id: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_title: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pid: Option<i32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_nodes: Option<u32>,
    },
    #[serde(rename_all = "camelCase")]
    SnapshotAx {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        app_name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_id: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_title: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pid: Option<i32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_nodes: Option<u32>,
    },
    #[serde(rename_all = "camelCase")]
    Preview {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        app_name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_id: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_title: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pid: Option<i32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        control_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        intent: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tone: Option<GhostTone>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration_ms: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hold_ms: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ttl_seconds: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        show_border: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        keep_visible: Option<bool>,
    },
    #[serde(rename_all = "camelCase")]
    Act {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        app_name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_id: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_title: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pid: Option<i32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        control_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        intent: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration_ms: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        anticipation_ms: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        preview_only: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        allow_risky: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        allow_cg_fallback: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        show_border: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ttl_seconds: Option<f64>,
    },
    #[serde(rename_all = "camelCase")]
    Abort {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    Hide,
    Quit,
}

/// Top-level NDJSON request envelope sent on sidecar `stdin`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GhostSidecarRequest {
    pub id: String,
    #[serde(flatten)]
    pub command: GhostSidecarCommand,
}

/// Top-level NDJSON response envelope received on sidecar `stdout`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GhostSidecarResponse {
    pub id: String,
    pub cmd: String,
    pub ok: bool,
    pub outcome: GhostActionOutcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abort_reason: Option<GhostAbortReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispatch_method: Option<String>,
    #[serde(default)]
    pub timing: GhostExecutionTiming,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<GhostAxWindow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub windows: Option<Vec<GhostAxWindow>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<GhostAxSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controls: Option<Vec<GhostAxControl>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control: Option<GhostAxControl>,
}

/// Provenance source for a recorded v1 trajectory episode.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TrajectorySource {
    GhostCursorVoice,
    GhostCursorMcp,
    PassiveHuman,
}

/// Terminal outcome classification for a recorded v1 trajectory episode.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TrajectoryOutcome {
    ConfirmedSuccess,
    NoOp,
    HumanAbort,
    HumanCorrection,
    TargetMissing,
    AxError,
}

/// Action primitive executed or attempted during a trajectory step.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TrajectoryActionPrimitive {
    AxPress,
    FocusWindow,
    TypeText,
    PressKey,
    Guide,
}

/// Optional adapter-provided workspace/thread provenance attached to a trajectory episode.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub struct TrajectoryAdapterContext {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread_id: Option<String>,
}

/// Scrubbed, window-relative AX control persisted inside `step-XX-{pre,post}-ax.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct TrajectoryAxControl {
    pub id: String,
    pub role: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    pub relative_bounds: GhostRect,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub supports_press: bool,
    #[serde(default)]
    pub risky: bool,
}

/// Scrubbed, pruned interactive AX snapshot written to `step-XX-{pre,post}-ax.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct TrajectoryAxSnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_id: Option<u32>,
    pub app_name: String,
    pub window_title: String,
    pub window_bounds: GhostRect,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focused_control: Option<TrajectoryAxControl>,
    #[serde(default)]
    pub controls: Vec<TrajectoryAxControl>,
    #[serde(default)]
    pub captured_at_ms: u64,
}

/// Action metadata captured for one step inside `episode.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TrajectoryStepAction {
    pub primitive: TrajectoryActionPrimitive,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_control_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_label: Option<String>,
    pub risk_tier: GhostControlRiskTier,
    pub pacing: GhostCursorPacing,
    #[serde(default)]
    pub glide_ms: u64,
    #[serde(default)]
    pub anticipation_ms: u64,
    #[serde(default)]
    pub elapsed_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abort_reason: Option<GhostAbortReason>,
}

/// One aligned `(s_t, a_t, s_{t+1})` transition record inside `episode.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct TrajectoryStepRecord {
    pub step_index: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_ax_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_ax_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_image_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_image_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_image_hash: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_image_hash: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_hash_delta: Option<u32>,
    #[serde(default)]
    pub settle_ms: u64,
    pub action: TrajectoryStepAction,
    pub diff: GhostAxDiff,
}

/// Top-level v1 trajectory bundle manifest persisted to `trajectories/<YYYY-MM-DD>/<episode-id>/episode.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct TrajectoryEpisode {
    pub schema_version: u32,
    pub episode_id: String,
    pub ts: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_head: Option<String>,
    pub source: TrajectorySource,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intent: Option<String>,
    pub app: String,
    pub window_title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_context: Option<TrajectoryAdapterContext>,
    #[serde(default = "default_true")]
    pub ax_only: bool,
    #[serde(default)]
    pub steps: Vec<TrajectoryStepRecord>,
    pub outcome: TrajectoryOutcome,
}

/// Per-outcome episode counts surfaced in My Data.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub struct TrajectoryOutcomeCounts {
    pub confirmed_success: u64,
    pub no_op: u64,
    pub human_abort: u64,
    pub human_correction: u64,
    pub target_missing: u64,
    pub ax_error: u64,
}

/// Concise audit row for a recorded trajectory episode shown in My Data.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TrajectoryEpisodeSummary {
    pub episode_id: String,
    pub ts: String,
    pub date_dir: String,
    pub source: TrajectorySource,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intent: Option<String>,
    pub app: String,
    pub window_title: String,
    pub outcome: TrajectoryOutcome,
    pub step_count: usize,
    pub has_screenshots: bool,
    pub size_bytes: u64,
    pub bundle_dir: String,
}

/// Aggregated local trajectory storage & audit summary returned to My Data.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub struct TrajectoryRecorderStats {
    pub storage_dir: String,
    pub enabled: bool,
    pub ax_only: bool,
    pub retention_days: u32,
    pub max_storage_mb: u32,
    pub episode_count: u64,
    pub total_bytes: u64,
    pub screenshot_count: u64,
    pub outcomes: TrajectoryOutcomeCounts,
    #[serde(default)]
    pub recent_episodes: Vec<TrajectoryEpisodeSummary>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AppSettings;

    #[test]
    fn ghost_cursor_settings_defaults_off_and_roundtrips() {
        let settings = AppSettings::default();
        assert!(!settings.ghost_cursor.enabled);
        assert_eq!(settings.ghost_cursor.pacing, GhostCursorPacing::Balanced);
        assert!(!settings.ghost_cursor.preview_only);
        assert!(settings.ghost_cursor.allowlist_only);
        assert!(!settings.ghost_cursor.trajectory.enabled);
        assert!(settings.ghost_cursor.trajectory.ax_only);
        assert_eq!(settings.ghost_cursor.trajectory.retention_days, 14);
        assert_eq!(settings.ghost_cursor.trajectory.max_storage_mb, 200);
        assert!(settings
            .ghost_cursor
            .allowed_apps
            .iter()
            .any(|a| a == "Orca"));

        let json = serde_json::to_value(&settings).unwrap();
        assert_eq!(json["ghostCursor"]["enabled"], false);
        assert_eq!(json["ghostCursor"]["pacing"], "balanced");
        assert_eq!(json["ghostCursor"]["previewOnly"], false);
        assert_eq!(json["ghostCursor"]["allowlistOnly"], true);
        assert_eq!(json["ghostCursor"]["trajectory"]["enabled"], false);
        assert_eq!(json["ghostCursor"]["trajectory"]["axOnly"], true);
        assert_eq!(json["ghostCursor"]["trajectory"]["retentionDays"], 14);
        assert_eq!(json["ghostCursor"]["trajectory"]["maxStorageMb"], 200);

        // Legacy settings JSON without `ghostCursor` deserializes safely with `enabled: false`.
        let mut legacy = json.as_object().unwrap().clone();
        legacy.remove("ghostCursor");
        let parsed: AppSettings =
            serde_json::from_value(serde_json::Value::Object(legacy)).unwrap();
        assert!(!parsed.ghost_cursor.enabled);
        assert_eq!(parsed.ghost_cursor.pacing, GhostCursorPacing::Balanced);
    }

    #[test]
    fn pacing_presets_match_documented_timings() {
        assert_eq!(GhostCursorPacing::Cautious.timings_ms(), (450, 750));
        assert_eq!(GhostCursorPacing::Balanced.timings_ms(), (220, 380));
        assert_eq!(GhostCursorPacing::Fast.timings_ms(), (120, 150));
    }

    #[test]
    fn sidecar_request_and_response_ndjson_roundtrip() {
        let req = GhostSidecarRequest {
            id: "req-1".to_string(),
            command: GhostSidecarCommand::Act {
                app_name: Some("Orca".to_string()),
                window_id: Some(4182),
                window_title: None,
                pid: None,
                target: Some("Toggle sidebar".to_string()),
                control_id: None,
                intent: Some("Toggle sidebar".to_string()),
                duration_ms: Some(220),
                anticipation_ms: Some(380),
                preview_only: Some(true),
                allow_risky: Some(false),
                allow_cg_fallback: Some(false),
                show_border: Some(true),
                ttl_seconds: Some(4.0),
            },
        };
        let val = serde_json::to_value(&req).unwrap();
        assert_eq!(val["id"], "req-1");
        assert_eq!(val["cmd"], "act");
        assert_eq!(val["appName"], "Orca");
        assert_eq!(val["durationMs"], 220);
        assert_eq!(val["anticipationMs"], 380);
        assert_eq!(val["previewOnly"], true);
        let decoded: GhostSidecarRequest = serde_json::from_value(val).unwrap();
        assert_eq!(decoded, req);

        let resp_json = serde_json::json!({
            "id": "req-1",
            "cmd": "act",
            "ok": false,
            "outcome": "human_abort",
            "abortReason": "mouse_moved",
            "error": "Mouse moved",
            "timing": { "elapsedMs": 140, "glideMs": 220, "anticipationMs": 380 },
            "control": {
                "id": "AXButton|toggle sidebar|16,16",
                "role": "AXButton",
                "label": "Toggle sidebar",
                "bounds": { "x": 116.0, "y": 66.0, "width": 28.0, "height": 28.0 },
                "enabled": true,
                "supportsPress": true,
                "risky": false,
                "secure": false
            }
        });
        let resp: GhostSidecarResponse = serde_json::from_value(resp_json).unwrap();
        assert_eq!(resp.outcome, GhostActionOutcome::HumanAbort);
        assert_eq!(resp.abort_reason, Some(GhostAbortReason::MouseMoved));
        assert_eq!(resp.timing.elapsed_ms, 140);
        assert_eq!(resp.control.as_ref().unwrap().label, "Toggle sidebar");

        let ambig_json = serde_json::json!({
            "id": "req-2",
            "cmd": "act",
            "ok": false,
            "outcome": "ambiguous_target",
            "error": "Matched 2 windows",
            "timing": { "elapsedMs": 10 },
            "windows": [{
                "windowId": 4182,
                "pid": 1001,
                "appName": "Antigravity",
                "windowTitle": "computer-hud",
                "bounds": { "x": 0.0, "y": 25.0, "width": 1440.0, "height": 875.0 },
                "displayIndex": 1,
                "isFocused": false,
                "isMinimized": false
            }]
        });
        let ambig: GhostSidecarResponse = serde_json::from_value(ambig_json).unwrap();
        assert_eq!(ambig.outcome, GhostActionOutcome::AmbiguousTarget);
        assert_eq!(ambig.windows.as_ref().unwrap()[0].window_id, 4182);
    }
}
