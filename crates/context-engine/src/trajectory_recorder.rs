//! Privacy-gated local Ghost Cursor trajectory recorder (v1 schema).
//!
//! Writes self-contained local episode bundles under:
//! `trajectories/<YYYY-MM-DD>/<episode-id>/`
//!   ├── `episode.json`
//!   ├── `step-01-pre-ax.json`
//!   ├── `step-01-post-ax.json`
//!   ├── `step-01-pre.png`  (omitted in AX-only mode)
//!   └── `step-01-post.png` (omitted in AX-only mode)
//!
//! Safety guarantees:
//! - Completely inert (zero disk/CPU/RAM cost) when `GhostCursorSettings::enabled == false`
//!   or `GhostCursorSettings::trajectory.enabled == false`.
//! - Evaluates `PrivacyGuard`, Stealth mode, allowlist, and forbidden system security surfaces
//!   BEFORE reading AX trees or writing anything.
//! - Hard-blocks `AXSecureTextField` / `secure` controls, hashes free-text values in
//!   `AXTextField` / `AXTextArea`, and runs `shared_types::redact::redact_secrets_and_pii`
//!   before persisting any JSON to disk.

use crate::privacy::PrivacyGuard;
use chrono::{DateTime, Duration as ChronoDuration, NaiveDate, Utc};
use perception::ghost_cursor::{
    diff_ax_snapshots, is_app_allowed_by_settings, is_forbidden_ghost_window,
};
use sha2::{Digest, Sha256};
use shared_types::redact::redact_secrets_and_pii;
use shared_types::{
    ActiveWindowInfo, GhostAxControl, GhostAxDiff, GhostAxSnapshot, GhostAxValueChange,
    GhostControlRiskTier, GhostCursorSettings, GhostRect, PrivacyConfig, TrajectoryAdapterContext,
    TrajectoryAxControl, TrajectoryAxSnapshot, TrajectoryEpisode, TrajectoryEpisodeSummary,
    TrajectoryOutcome, TrajectoryRecorderStats, TrajectorySource, TrajectoryStepAction,
    TrajectoryStepRecord, TRAJECTORY_SCHEMA_VERSION,
};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use uuid::Uuid;

const MIN_RETENTION_DAYS: u32 = 1;
const MAX_RETENTION_DAYS: u32 = 90;
const MIN_STORAGE_MB: u32 = 20;
const MAX_STORAGE_MB: u32 = 2048;
const MIN_NOOP_ELAPSED_MS: u64 = 25;

static GIT_HEAD_CACHE: OnceLock<Option<String>> = OnceLock::new();

pub fn trajectories_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join("trajectories")
}

fn current_git_head() -> Option<String> {
    GIT_HEAD_CACHE
        .get_or_init(|| {
            let output = std::process::Command::new("git")
                .args(["rev-parse", "--short", "HEAD"])
                .output()
                .ok()?;
            if !output.status.success() {
                return None;
            }
            let sha = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if sha.is_empty() {
                None
            } else {
                Some(sha)
            }
        })
        .clone()
}

fn short_id() -> String {
    let raw = Uuid::new_v4().simple().to_string();
    raw[..8].to_string()
}

fn write_private_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(path)?;
    file.write_all(bytes)
}

fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.file_type().is_symlink() {
        return 0;
    }
    if meta.is_file() {
        return meta.len();
    }
    let mut total = 0u64;
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            total = total.saturating_add(dir_size_bytes(&entry.path()));
        }
    }
    total
}

/// Reasons why a trajectory capture was skipped or blocked before any disk write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrajectoryCaptureBlock {
    GhostCursorDisabled,
    TrajectoryRecordingDisabled,
    PassiveCaptureDisabled,
    StealthActive,
    ForbiddenSurface(String),
    AppNotAllowlisted(String),
    PrivacyGuard(String),
    SecureTargetBlocked,
    FilteredNoisyEpisode(String),
}

/// Returned when a trajectory bundle was successfully persisted to disk.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordedTrajectoryBundle {
    pub episode_id: String,
    pub bundle_dir: PathBuf,
    pub episode: TrajectoryEpisode,
    pub size_bytes: u64,
}

/// Outcome of attempting to record a trajectory episode.
#[derive(Debug, Clone, PartialEq)]
pub enum TrajectoryRecordResult {
    Recorded(Box<RecordedTrajectoryBundle>),
    Skipped(TrajectoryCaptureBlock),
}

/// Caller-supplied step data for one Ghost Cursor transition.
#[derive(Debug, Clone)]
pub struct TrajectoryStepInput<'a> {
    pub pre_ax: Option<&'a GhostAxSnapshot>,
    pub post_ax: Option<&'a GhostAxSnapshot>,
    pub pre_png: Option<&'a [u8]>,
    pub post_png: Option<&'a [u8]>,
    pub pre_image_hash: Option<u64>,
    pub post_image_hash: Option<u64>,
    pub settle_ms: u64,
    pub action: TrajectoryStepAction,
    pub diff: Option<GhostAxDiff>,
}

/// Caller-supplied episode data for one Ghost Cursor action sequence.
#[derive(Debug, Clone)]
pub struct TrajectoryEpisodeInput<'a> {
    pub episode_id: Option<String>,
    pub ts: Option<DateTime<Utc>>,
    pub git_head: Option<String>,
    pub source: TrajectorySource,
    pub intent: Option<String>,
    pub window: &'a ActiveWindowInfo,
    pub adapter_context: Option<TrajectoryAdapterContext>,
    pub steps: Vec<TrajectoryStepInput<'a>>,
    pub outcome: TrajectoryOutcome,
}

fn is_secure_role(role: &str) -> bool {
    role.eq_ignore_ascii_case("AXSecureTextField")
}

fn is_free_text_role(role: &str) -> bool {
    matches!(
        role,
        "AXTextField" | "AXTextArea" | "AXSearchField" | "AXComboBox" | "AXWebArea"
    )
}

fn hash_free_text(value: &str) -> String {
    if value.is_empty() {
        return String::new();
    }
    let digest = Sha256::digest(value.as_bytes());
    let mut hex = String::with_capacity(12);
    for b in &digest[..6] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    format!("[TEXT_HASH:sha256:{hex};len={}]", value.chars().count())
}

fn scrub_control_value(role: &str, secure: bool, value: Option<&str>) -> Option<String> {
    if secure || is_secure_role(role) {
        return None;
    }
    let raw = value?;
    if is_free_text_role(role) {
        Some(hash_free_text(raw))
    } else {
        Some(redact_secrets_and_pii(raw))
    }
}

fn sanitize_episode_id(raw: Option<String>, now: DateTime<Utc>) -> String {
    if let Some(candidate) = raw {
        let cleaned: String = candidate
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
            .take(64)
            .collect();
        if !cleaned.is_empty() {
            return cleaned;
        }
    }
    format!("ep-{}-{}", now.format("%H%M%S%3f"), short_id())
}

fn scrub_control_fields(ctrl: &GhostAxControl) -> (bool, String, String, Option<String>) {
    let is_secure = ctrl.secure || is_secure_role(&ctrl.role);
    let id = if is_secure {
        format!("{}|[SECURE_FIELD]", ctrl.role)
    } else {
        redact_secrets_and_pii(&ctrl.id)
    };
    let label = if is_secure {
        "[SECURE_FIELD]".to_string()
    } else {
        redact_secrets_and_pii(&ctrl.label)
    };
    let value = scrub_control_value(&ctrl.role, is_secure, ctrl.value.as_deref());
    (is_secure, id, label, value)
}

fn scrub_ax_control(ctrl: &GhostAxControl, window_bounds: &GhostRect) -> TrajectoryAxControl {
    let (is_secure, id, label, value) = scrub_control_fields(ctrl);
    TrajectoryAxControl {
        id,
        role: ctrl.role.clone(),
        label,
        value,
        relative_bounds: GhostRect {
            x: ctrl.bounds.x - window_bounds.x,
            y: ctrl.bounds.y - window_bounds.y,
            width: ctrl.bounds.width,
            height: ctrl.bounds.height,
        },
        enabled: ctrl.enabled,
        supports_press: ctrl.supports_press,
        risky: ctrl.risky || is_secure,
    }
}

fn scrub_ghost_control_in_place(ctrl: &GhostAxControl) -> GhostAxControl {
    let (is_secure, id, label, value) = scrub_control_fields(ctrl);
    GhostAxControl {
        id,
        role: ctrl.role.clone(),
        label,
        value,
        bounds: ctrl.bounds,
        enabled: ctrl.enabled,
        supports_press: ctrl.supports_press,
        risky: ctrl.risky || is_secure,
        secure: is_secure,
    }
}

pub fn scrub_ax_snapshot(snap: &GhostAxSnapshot) -> TrajectoryAxSnapshot {
    TrajectoryAxSnapshot {
        window_id: snap.window_id,
        app_name: redact_secrets_and_pii(&snap.app_name),
        window_title: redact_secrets_and_pii(&snap.window_title),
        window_bounds: snap.window_bounds,
        focused_control: snap
            .focused_control
            .as_ref()
            .map(|c| scrub_ax_control(c, &snap.window_bounds)),
        controls: snap
            .controls
            .iter()
            .map(|c| scrub_ax_control(c, &snap.window_bounds))
            .collect(),
        captured_at_ms: snap.captured_at_ms,
    }
}

pub fn scrub_ax_diff(diff: GhostAxDiff) -> GhostAxDiff {
    GhostAxDiff {
        nodes_added: diff
            .nodes_added
            .iter()
            .map(scrub_ghost_control_in_place)
            .collect(),
        nodes_removed: diff
            .nodes_removed
            .iter()
            .map(scrub_ghost_control_in_place)
            .collect(),
        focus_changed: diff.focus_changed,
        previous_focus_id: diff.previous_focus_id.map(|s| redact_secrets_and_pii(&s)),
        current_focus_id: diff.current_focus_id.map(|s| redact_secrets_and_pii(&s)),
        title_changed: diff.title_changed,
        previous_title: redact_secrets_and_pii(&diff.previous_title),
        current_title: redact_secrets_and_pii(&diff.current_title),
        value_changed: diff
            .value_changed
            .into_iter()
            .filter(|vc| !is_secure_role(&vc.role))
            .map(|vc| GhostAxValueChange {
                control_id: redact_secrets_and_pii(&vc.control_id),
                role: vc.role.clone(),
                label: redact_secrets_and_pii(&vc.label),
                before: scrub_control_value(&vc.role, false, vc.before.as_deref()),
                after: scrub_control_value(&vc.role, false, vc.after.as_deref()),
            })
            .collect(),
    }
}

fn scrub_adapter_context(ctx: TrajectoryAdapterContext) -> TrajectoryAdapterContext {
    TrajectoryAdapterContext {
        workspace: ctx.workspace.map(|s| redact_secrets_and_pii(&s)),
        worktree: ctx.worktree.map(|s| redact_secrets_and_pii(&s)),
        thread_id: ctx.thread_id.map(|s| redact_secrets_and_pii(&s)),
    }
}

fn scrub_step_action(action: TrajectoryStepAction) -> TrajectoryStepAction {
    TrajectoryStepAction {
        primitive: action.primitive,
        target_control_id: action
            .target_control_id
            .map(|s| redact_secrets_and_pii(&s)),
        target_role: action.target_role,
        target_label: action.target_label.map(|s| redact_secrets_and_pii(&s)),
        risk_tier: action.risk_tier,
        pacing: action.pacing,
        glide_ms: action.glide_ms,
        anticipation_ms: action.anticipation_ms,
        elapsed_ms: action.elapsed_ms,
        abort_reason: action.abort_reason,
    }
}

fn filter_noisy_episode(
    input: &TrajectoryEpisodeInput<'_>,
    computed_diffs: &[GhostAxDiff],
) -> Option<String> {
    if input.window.app_name.trim().is_empty() {
        return Some("missing target app name".to_string());
    }
    if input.steps.is_empty() {
        return Some("episode contains zero steps".to_string());
    }
    if input.outcome == TrajectoryOutcome::NoOp {
        let blank_intent = input
            .intent
            .as_deref()
            .map(|s| s.trim().is_empty())
            .unwrap_or(true);
        let any_meaningful_diff = computed_diffs.iter().any(GhostAxDiff::is_meaningful_change);
        let max_elapsed = input
            .steps
            .iter()
            .map(|s| s.action.elapsed_ms)
            .max()
            .unwrap_or(0);
        let any_hash_delta = input.steps.iter().any(|s| {
            matches!(
                (s.pre_image_hash, s.post_image_hash),
                (Some(a), Some(b)) if (a ^ b).count_ones() > 0
            )
        });
        if blank_intent && !any_meaningful_diff && !any_hash_delta && max_elapsed < MIN_NOOP_ELAPSED_MS
        {
            return Some("degenerate zero-signal no_op glitch".to_string());
        }
    }
    None
}

/// Privacy-gated local trajectory bundle recorder with deterministic FIFO retention.
#[derive(Debug, Clone)]
pub struct TrajectoryRecorder {
    base_dir: PathBuf,
}

impl Default for TrajectoryRecorder {
    fn default() -> Self {
        Self::new(trajectories_dir())
    }
}

impl TrajectoryRecorder {
    pub fn new(base_dir: PathBuf) -> Self {
        Self { base_dir }
    }

    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    /// Evaluates all feature, privacy, stealth, allowlist, and hard-block gates.
    /// Callers MUST invoke this BEFORE reading AX trees or capturing screenshots.
    pub fn check_capture_gate(
        &self,
        ghost_cfg: &GhostCursorSettings,
        privacy_cfg: &PrivacyConfig,
        stealth_active: bool,
        source: TrajectorySource,
        window: &ActiveWindowInfo,
    ) -> Result<(), TrajectoryCaptureBlock> {
        if !ghost_cfg.enabled {
            return Err(TrajectoryCaptureBlock::GhostCursorDisabled);
        }
        if !ghost_cfg.trajectory.enabled {
            return Err(TrajectoryCaptureBlock::TrajectoryRecordingDisabled);
        }
        if source == TrajectorySource::PassiveHuman {
            return Err(TrajectoryCaptureBlock::PassiveCaptureDisabled);
        }
        if stealth_active {
            return Err(TrajectoryCaptureBlock::StealthActive);
        }
        if is_forbidden_ghost_window(&window.app_name, &window.window_title) {
            return Err(TrajectoryCaptureBlock::ForbiddenSurface(format!(
                "{} / {}",
                window.app_name, window.window_title
            )));
        }
        if !is_app_allowed_by_settings(ghost_cfg, &window.app_name) {
            return Err(TrajectoryCaptureBlock::AppNotAllowlisted(
                window.app_name.clone(),
            ));
        }
        if let Some(reason) = PrivacyGuard::check(window, privacy_cfg) {
            return Err(TrajectoryCaptureBlock::PrivacyGuard(reason));
        }
        if window
            .focused_element_role
            .as_deref()
            .is_some_and(is_secure_role)
        {
            return Err(TrajectoryCaptureBlock::SecureTargetBlocked);
        }
        Ok(())
    }

    /// Records a single Ghost Cursor trajectory episode bundle under
    /// `<base_dir>/<YYYY-MM-DD>/<episode-id>/` if all privacy & quality gates pass.
    pub fn record_episode(
        &self,
        ghost_cfg: &GhostCursorSettings,
        privacy_cfg: &PrivacyConfig,
        stealth_active: bool,
        input: TrajectoryEpisodeInput<'_>,
    ) -> std::io::Result<TrajectoryRecordResult> {
        if let Err(block) = self.check_capture_gate(
            ghost_cfg,
            privacy_cfg,
            stealth_active,
            input.source,
            input.window,
        ) {
            return Ok(TrajectoryRecordResult::Skipped(block));
        }

        for step in &input.steps {
            if step.action.risk_tier == GhostControlRiskTier::Tier3Forbidden
                || step
                    .action
                    .target_role
                    .as_deref()
                    .is_some_and(is_secure_role)
            {
                return Ok(TrajectoryRecordResult::Skipped(
                    TrajectoryCaptureBlock::SecureTargetBlocked,
                ));
            }
            if let Some(target_id) = step.action.target_control_id.as_deref() {
                let targets_secure = [step.pre_ax, step.post_ax]
                    .into_iter()
                    .flatten()
                    .flat_map(|snap| snap.controls.iter().chain(snap.focused_control.iter()))
                    .any(|ctrl| ctrl.id == target_id && (ctrl.secure || is_secure_role(&ctrl.role)));
                if targets_secure {
                    return Ok(TrajectoryRecordResult::Skipped(
                        TrajectoryCaptureBlock::SecureTargetBlocked,
                    ));
                }
            }
            if let Some(pre) = step.pre_ax {
                if is_forbidden_ghost_window(&pre.app_name, &pre.window_title) {
                    return Ok(TrajectoryRecordResult::Skipped(
                        TrajectoryCaptureBlock::ForbiddenSurface(pre.app_name.clone()),
                    ));
                }
            }
            if let Some(post) = step.post_ax {
                if is_forbidden_ghost_window(&post.app_name, &post.window_title) {
                    return Ok(TrajectoryRecordResult::Skipped(
                        TrajectoryCaptureBlock::ForbiddenSurface(post.app_name.clone()),
                    ));
                }
            }
        }

        let computed_diffs: Vec<GhostAxDiff> = input
            .steps
            .iter()
            .map(|step| {
                let raw_diff = match (&step.diff, step.pre_ax, step.post_ax) {
                    (Some(d), _, _) => d.clone(),
                    (None, Some(pre), Some(post)) => diff_ax_snapshots(pre, post),
                    _ => GhostAxDiff::default(),
                };
                scrub_ax_diff(raw_diff)
            })
            .collect();

        if let Some(reason) = filter_noisy_episode(&input, &computed_diffs) {
            return Ok(TrajectoryRecordResult::Skipped(
                TrajectoryCaptureBlock::FilteredNoisyEpisode(reason),
            ));
        }

        let now = input.ts.unwrap_or_else(Utc::now);
        let date_dir = now.format("%Y-%m-%d").to_string();
        let episode_id = sanitize_episode_id(input.episode_id, now);
        let bundle_dir = self.base_dir.join(&date_dir).join(&episode_id);
        let ax_only = ghost_cfg.trajectory.ax_only;

        let mut step_records = Vec::with_capacity(input.steps.len());
        for (idx, (step, diff)) in input
            .steps
            .into_iter()
            .zip(computed_diffs)
            .enumerate()
        {
            let step_num = (idx + 1) as u32;
            let pre_ax_file = if let Some(pre_ax) = step.pre_ax {
                let name = format!("step-{step_num:02}-pre-ax.json");
                let scrubbed = scrub_ax_snapshot(pre_ax);
                let json = serde_json::to_vec_pretty(&scrubbed)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
                write_private_file(&bundle_dir.join(&name), &json)?;
                Some(name)
            } else {
                None
            };

            let post_ax_file = if let Some(post_ax) = step.post_ax {
                let name = format!("step-{step_num:02}-post-ax.json");
                let scrubbed = scrub_ax_snapshot(post_ax);
                let json = serde_json::to_vec_pretty(&scrubbed)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
                write_private_file(&bundle_dir.join(&name), &json)?;
                Some(name)
            } else {
                None
            };

            let (pre_image_file, post_image_file) = if ax_only {
                (None, None)
            } else {
                let pre_img = match step.pre_png {
                    Some(bytes) if !bytes.is_empty() => {
                        let name = format!("step-{step_num:02}-pre.png");
                        write_private_file(&bundle_dir.join(&name), bytes)?;
                        Some(name)
                    }
                    _ => None,
                };
                let post_img = match step.post_png {
                    Some(bytes) if !bytes.is_empty() => {
                        let name = format!("step-{step_num:02}-post.png");
                        write_private_file(&bundle_dir.join(&name), bytes)?;
                        Some(name)
                    }
                    _ => None,
                };
                (pre_img, post_img)
            };

            let image_hash_delta = match (step.pre_image_hash, step.post_image_hash) {
                (Some(a), Some(b)) => Some((a ^ b).count_ones()),
                _ => None,
            };

            step_records.push(TrajectoryStepRecord {
                step_index: step_num,
                pre_ax_file,
                post_ax_file,
                pre_image_file,
                post_image_file,
                pre_image_hash: if ax_only { None } else { step.pre_image_hash },
                post_image_hash: if ax_only { None } else { step.post_image_hash },
                image_hash_delta: if ax_only { None } else { image_hash_delta },
                settle_ms: step.settle_ms,
                action: scrub_step_action(step.action),
                diff,
            });
        }

        let episode = TrajectoryEpisode {
            schema_version: TRAJECTORY_SCHEMA_VERSION,
            episode_id: episode_id.clone(),
            ts: now.to_rfc3339(),
            git_head: input.git_head.or_else(current_git_head),
            source: input.source,
            intent: input.intent.map(|s| redact_secrets_and_pii(&s)),
            app: redact_secrets_and_pii(&input.window.app_name),
            window_title: redact_secrets_and_pii(&input.window.window_title),
            adapter_context: input.adapter_context.map(scrub_adapter_context),
            ax_only,
            steps: step_records,
            outcome: input.outcome,
        };

        let episode_json = serde_json::to_vec_pretty(&episode)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        write_private_file(&bundle_dir.join("episode.json"), &episode_json)?;

        let size_bytes = dir_size_bytes(&bundle_dir);
        let _ = self.prune(
            ghost_cfg.trajectory.retention_days,
            ghost_cfg.trajectory.max_storage_mb,
            now,
        );

        Ok(TrajectoryRecordResult::Recorded(Box::new(
            RecordedTrajectoryBundle {
                episode_id,
                bundle_dir,
                episode,
                size_bytes,
            },
        )))
    }

    pub fn read_episode(bundle_dir: &Path) -> std::io::Result<TrajectoryEpisode> {
        let raw = std::fs::read(bundle_dir.join("episode.json"))?;
        serde_json::from_slice(&raw)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }

    pub fn read_ax_snapshot(path: &Path) -> std::io::Result<TrajectoryAxSnapshot> {
        let raw = std::fs::read(path)?;
        serde_json::from_slice(&raw)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }

    /// Prunes expired episodes older than `retention_days` and enforces `max_storage_mb`
    /// via deterministic oldest-first FIFO eviction.
    pub fn prune(
        &self,
        retention_days: u32,
        max_storage_mb: u32,
        now: DateTime<Utc>,
    ) -> std::io::Result<usize> {
        let clamped_days = retention_days.clamp(MIN_RETENTION_DAYS, MAX_RETENTION_DAYS);
        let clamped_mb = u64::from(max_storage_mb.clamp(MIN_STORAGE_MB, MAX_STORAGE_MB));
        self.prune_with_byte_cap(clamped_days, clamped_mb * 1024 * 1024, now)
    }

    /// Deterministic FIFO pruning with an explicit byte ceiling (also used by unit tests).
    pub fn prune_with_byte_cap(
        &self,
        retention_days: u32,
        max_bytes: u64,
        now: DateTime<Utc>,
    ) -> std::io::Result<usize> {
        if !self.base_dir.exists() {
            return Ok(0);
        }
        let cutoff = now - ChronoDuration::days(i64::from(retention_days.max(1)));
        let cutoff_date = cutoff.date_naive();

        let mut removed = 0usize;
        let mut surviving: Vec<(String, String, PathBuf, u64)> = Vec::new();

        for date_entry in std::fs::read_dir(&self.base_dir)?.flatten() {
            let date_path = date_entry.path();
            if !date_path.is_dir() {
                continue;
            }
            let date_name = date_entry.file_name().to_string_lossy().to_string();
            let parsed_date = NaiveDate::parse_from_str(&date_name, "%Y-%m-%d").ok();

            if let Some(d) = parsed_date {
                if d < cutoff_date {
                    let count = std::fs::read_dir(&date_path)
                        .map(|rd| rd.flatten().filter(|e| e.path().is_dir()).count())
                        .unwrap_or(0);
                    let _ = std::fs::remove_dir_all(&date_path);
                    removed += count.max(1);
                    continue;
                }
            }

            let Ok(ep_entries) = std::fs::read_dir(&date_path) else {
                continue;
            };
            for ep_entry in ep_entries.flatten() {
                let ep_path = ep_entry.path();
                if !ep_path.is_dir() {
                    continue;
                }
                let ep_ts = Self::read_episode(&ep_path)
                    .ok()
                    .and_then(|ep| DateTime::parse_from_rfc3339(&ep.ts).ok())
                    .map(|dt| dt.with_timezone(&Utc));

                if let Some(ts) = ep_ts {
                    if ts < cutoff {
                        let _ = std::fs::remove_dir_all(&ep_path);
                        removed += 1;
                        continue;
                    }
                }

                let sort_key = ep_ts
                    .map(|dt| dt.to_rfc3339())
                    .unwrap_or_else(|| format!("{date_name}/{}", ep_entry.file_name().to_string_lossy()));
                let sz = dir_size_bytes(&ep_path);
                surviving.push((sort_key, date_name.clone(), ep_path, sz));
            }

            // Clean up empty date folder if all episodes inside expired.
            if std::fs::read_dir(&date_path)
                .map(|mut rd| rd.next().is_none())
                .unwrap_or(false)
            {
                let _ = std::fs::remove_dir(&date_path);
            }
        }

        // Oldest first for deterministic FIFO eviction.
        surviving.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
        let mut total_bytes: u64 = surviving.iter().map(|e| e.3).sum();
        for (_sort_key, _date_name, ep_path, sz) in surviving {
            if total_bytes <= max_bytes {
                break;
            }
            if std::fs::remove_dir_all(&ep_path).is_ok() {
                total_bytes = total_bytes.saturating_sub(sz);
                removed += 1;
                if let Some(parent) = ep_path.parent() {
                    if std::fs::read_dir(parent)
                        .map(|mut rd| rd.next().is_none())
                        .unwrap_or(false)
                    {
                        let _ = std::fs::remove_dir(parent);
                    }
                }
            }
        }

        Ok(removed)
    }

    /// Computes storage statistics and a newest-first audit list for My Data.
    pub fn compute_stats(
        &self,
        ghost_cfg: &GhostCursorSettings,
        recent_limit: usize,
    ) -> TrajectoryRecorderStats {
        let mut stats = TrajectoryRecorderStats {
            storage_dir: self.base_dir.to_string_lossy().to_string(),
            enabled: ghost_cfg.enabled && ghost_cfg.trajectory.enabled,
            ax_only: ghost_cfg.trajectory.ax_only,
            retention_days: ghost_cfg.trajectory.retention_days,
            max_storage_mb: ghost_cfg.trajectory.max_storage_mb,
            ..Default::default()
        };

        if !self.base_dir.exists() {
            return stats;
        }

        let mut episodes: Vec<TrajectoryEpisodeSummary> = Vec::new();
        let Ok(date_entries) = std::fs::read_dir(&self.base_dir) else {
            return stats;
        };

        for date_entry in date_entries.flatten() {
            let date_path = date_entry.path();
            if !date_path.is_dir() {
                continue;
            }
            let date_dir = date_entry.file_name().to_string_lossy().to_string();
            let Ok(ep_entries) = std::fs::read_dir(&date_path) else {
                continue;
            };
            for ep_entry in ep_entries.flatten() {
                let ep_path = ep_entry.path();
                if !ep_path.is_dir() {
                    continue;
                }
                let size_bytes = dir_size_bytes(&ep_path);
                stats.total_bytes = stats.total_bytes.saturating_add(size_bytes);

                let Ok(ep) = Self::read_episode(&ep_path) else {
                    continue;
                };
                stats.episode_count += 1;
                match ep.outcome {
                    TrajectoryOutcome::ConfirmedSuccess => stats.outcomes.confirmed_success += 1,
                    TrajectoryOutcome::NoOp => stats.outcomes.no_op += 1,
                    TrajectoryOutcome::HumanAbort => stats.outcomes.human_abort += 1,
                    TrajectoryOutcome::HumanCorrection => stats.outcomes.human_correction += 1,
                    TrajectoryOutcome::TargetMissing => stats.outcomes.target_missing += 1,
                    TrajectoryOutcome::AxError => stats.outcomes.ax_error += 1,
                }

                let mut ep_screenshots = 0u64;
                for s in &ep.steps {
                    if s.pre_image_file.is_some() {
                        ep_screenshots += 1;
                    }
                    if s.post_image_file.is_some() {
                        ep_screenshots += 1;
                    }
                }
                stats.screenshot_count += ep_screenshots;

                if recent_limit > 0 {
                    episodes.push(TrajectoryEpisodeSummary {
                        episode_id: ep.episode_id,
                        ts: ep.ts,
                        date_dir: date_dir.clone(),
                        source: ep.source,
                        intent: ep.intent,
                        app: ep.app,
                        window_title: ep.window_title,
                        outcome: ep.outcome,
                        step_count: ep.steps.len(),
                        has_screenshots: ep_screenshots > 0,
                        size_bytes,
                        bundle_dir: ep_path.to_string_lossy().to_string(),
                    });
                }
            }
        }

        if recent_limit > 0 {
            episodes.sort_by(|a, b| b.ts.cmp(&a.ts).then_with(|| b.episode_id.cmp(&a.episode_id)));
            episodes.truncate(recent_limit);
            stats.recent_episodes = episodes;
        }
        stats
    }

    /// One-click wipe: removes every recorded trajectory bundle under `base_dir`.
    pub fn clear_all(&self) -> std::io::Result<u64> {
        if !self.base_dir.exists() {
            return Ok(0);
        }
        let mut removed = 0u64;
        for entry in std::fs::read_dir(&self.base_dir)?.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if let Ok(sub) = std::fs::read_dir(&p) {
                    removed += sub.flatten().filter(|e| e.path().is_dir()).count() as u64;
                }
                std::fs::remove_dir_all(&p)?;
            } else {
                std::fs::remove_file(&p)?;
            }
        }
        Ok(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shared_types::{
        GhostAbortReason, GhostCursorPacing, TrajectoryActionPrimitive,
        TrajectoryRecordingSettings,
    };

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "bugle-traj-test-{name}-{}",
            Uuid::new_v4().simple()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn enabled_settings(ax_only: bool) -> GhostCursorSettings {
        GhostCursorSettings {
            enabled: true,
            pacing: GhostCursorPacing::Balanced,
            preview_only: false,
            allowlist_only: true,
            allowed_apps: vec![
                "Orca".to_string(),
                "Visual Studio Code".to_string(),
                "Terminal".to_string(),
            ],
            trajectory: TrajectoryRecordingSettings {
                enabled: true,
                ax_only,
                retention_days: 14,
                max_storage_mb: 200,
            },
        }
    }

    fn sample_window(app: &str, title: &str) -> ActiveWindowInfo {
        ActiveWindowInfo {
            app_name: app.to_string(),
            window_title: title.to_string(),
            ..Default::default()
        }
    }

    fn sample_ax_snapshot(
        app: &str,
        title: &str,
        text_val: &str,
        include_secret_field: bool,
    ) -> GhostAxSnapshot {
        let mut controls = vec![
            GhostAxControl {
                id: "AXButton|toggle sidebar|16,16".to_string(),
                role: "AXButton".to_string(),
                label: "Toggle sidebar".to_string(),
                value: None,
                bounds: GhostRect {
                    x: 116.0,
                    y: 66.0,
                    width: 28.0,
                    height: 28.0,
                },
                enabled: true,
                supports_press: true,
                risky: false,
                secure: false,
            },
            GhostAxControl {
                id: "AXTextField|search|40,80".to_string(),
                role: "AXTextField".to_string(),
                label: "Search notes".to_string(),
                value: Some(text_val.to_string()),
                bounds: GhostRect {
                    x: 140.0,
                    y: 130.0,
                    width: 220.0,
                    height: 24.0,
                },
                enabled: true,
                supports_press: false,
                risky: false,
                secure: false,
            },
        ];
        if include_secret_field {
            controls.push(GhostAxControl {
                id: "AXSecureTextField|password|40,120".to_string(),
                role: "AXSecureTextField".to_string(),
                label: "Master Password".to_string(),
                value: Some("hunter2-super-secret".to_string()),
                bounds: GhostRect {
                    x: 140.0,
                    y: 170.0,
                    width: 220.0,
                    height: 24.0,
                },
                enabled: true,
                supports_press: false,
                risky: true,
                secure: true,
            });
        }

        GhostAxSnapshot {
            window_id: Some(101),
            pid: 4242,
            app_name: app.to_string(),
            window_title: title.to_string(),
            window_bounds: GhostRect {
                x: 100.0,
                y: 50.0,
                width: 1200.0,
                height: 800.0,
            },
            focused_control: Some(controls[0].clone()),
            controls,
            captured_at_ms: 1_700_000_000_000,
        }
    }

    fn sample_action() -> TrajectoryStepAction {
        TrajectoryStepAction {
            primitive: TrajectoryActionPrimitive::AxPress,
            target_control_id: Some("AXButton|toggle sidebar|16,16".to_string()),
            target_role: Some("AXButton".to_string()),
            target_label: Some("Toggle sidebar".to_string()),
            risk_tier: GhostControlRiskTier::Tier1Reversible,
            pacing: GhostCursorPacing::Balanced,
            glide_ms: 220,
            anticipation_ms: 380,
            elapsed_ms: 610,
            abort_reason: None,
        }
    }

    #[test]
    fn disabled_by_default_zero_write_gate() {
        let dir = temp_dir("disabled");
        let recorder = TrajectoryRecorder::new(dir.clone());
        let win = sample_window("Orca", "Workspace");
        let pre = sample_ax_snapshot("Orca", "Workspace", "hello", false);
        let post = sample_ax_snapshot("Orca", "Workspace", "world", false);

        // Default GhostCursorSettings has enabled = false -> completely inert.
        let default_cfg = GhostCursorSettings::default();
        let res = recorder
            .record_episode(
                &default_cfg,
                &PrivacyConfig::default(),
                false,
                TrajectoryEpisodeInput {
                    episode_id: None,
                    ts: None,
                    git_head: Some("abc1234".to_string()),
                    source: TrajectorySource::GhostCursorVoice,
                    intent: Some("Toggle sidebar".to_string()),
                    window: &win,
                    adapter_context: None,
                    steps: vec![TrajectoryStepInput {
                        pre_ax: Some(&pre),
                        post_ax: Some(&post),
                        pre_png: Some(b"png-bytes"),
                        post_png: Some(b"png-bytes"),
                        pre_image_hash: Some(1),
                        post_image_hash: Some(2),
                        settle_ms: 120,
                        action: sample_action(),
                        diff: None,
                    }],
                    outcome: TrajectoryOutcome::ConfirmedSuccess,
                },
            )
            .unwrap();

        assert_eq!(
            res,
            TrajectoryRecordResult::Skipped(TrajectoryCaptureBlock::GhostCursorDisabled)
        );
        assert!(!dir.exists(), "must not create directory when disabled");

        // GhostCursor enabled, but trajectory.enabled = false -> still zero writes.
        let mut traj_off = enabled_settings(true);
        traj_off.trajectory.enabled = false;
        let res2 = recorder
            .record_episode(
                &traj_off,
                &PrivacyConfig::default(),
                false,
                TrajectoryEpisodeInput {
                    episode_id: None,
                    ts: None,
                    git_head: None,
                    source: TrajectorySource::GhostCursorVoice,
                    intent: Some("Toggle sidebar".to_string()),
                    window: &win,
                    adapter_context: None,
                    steps: vec![],
                    outcome: TrajectoryOutcome::ConfirmedSuccess,
                },
            )
            .unwrap();
        assert_eq!(
            res2,
            TrajectoryRecordResult::Skipped(TrajectoryCaptureBlock::TrajectoryRecordingDisabled)
        );
        assert!(!dir.exists());
    }

    #[test]
    fn v1_bundle_write_read_roundtrip_and_ax_only_omits_pngs() {
        let dir = temp_dir("roundtrip");
        let recorder = TrajectoryRecorder::new(dir.clone());
        let cfg = enabled_settings(true); // AX-only default
        let win = sample_window("Orca", "main — computer-hud");
        let pre = sample_ax_snapshot("Orca", "main — computer-hud", "initial query", false);
        let post = sample_ax_snapshot("Orca", "main — computer-hud", "updated query", false);
        let ts = DateTime::parse_from_rfc3339("2026-12-28T18:00:00Z")
            .unwrap()
            .with_timezone(&Utc);

        let res = recorder
            .record_episode(
                &cfg,
                &PrivacyConfig::default(),
                false,
                TrajectoryEpisodeInput {
                    episode_id: Some("ep-test-01".to_string()),
                    ts: Some(ts),
                    git_head: Some("5910779".to_string()),
                    source: TrajectorySource::GhostCursorVoice,
                    intent: Some("Toggle sidebar".to_string()),
                    window: &win,
                    adapter_context: Some(TrajectoryAdapterContext {
                        workspace: Some("computer-hud".to_string()),
                        worktree: Some("feat/trajectory-recorder".to_string()),
                        thread_id: Some("thr-42".to_string()),
                    }),
                    steps: vec![TrajectoryStepInput {
                        pre_ax: Some(&pre),
                        post_ax: Some(&post),
                        pre_png: Some(b"\x89PNG\r\n\x1a\npre"),
                        post_png: Some(b"\x89PNG\r\n\x1a\npost"),
                        pre_image_hash: Some(0xAA),
                        post_image_hash: Some(0xFF),
                        settle_ms: 140,
                        action: sample_action(),
                        diff: None,
                    }],
                    outcome: TrajectoryOutcome::ConfirmedSuccess,
                },
            )
            .unwrap();

        let recorded = match res {
            TrajectoryRecordResult::Recorded(b) => b,
            other => panic!("expected recorded bundle, got {other:?}"),
        };

        assert_eq!(
            recorded.bundle_dir,
            dir.join("2026-12-28").join("ep-test-01")
        );
        assert!(recorded.bundle_dir.join("episode.json").exists());
        assert!(recorded.bundle_dir.join("step-01-pre-ax.json").exists());
        assert!(recorded.bundle_dir.join("step-01-post-ax.json").exists());
        // AX-only mode MUST omit PNG files.
        assert!(!recorded.bundle_dir.join("step-01-pre.png").exists());
        assert!(!recorded.bundle_dir.join("step-01-post.png").exists());

        let loaded = TrajectoryRecorder::read_episode(&recorded.bundle_dir).unwrap();
        assert_eq!(loaded.schema_version, TRAJECTORY_SCHEMA_VERSION);
        assert_eq!(loaded.episode_id, "ep-test-01");
        assert_eq!(loaded.source, TrajectorySource::GhostCursorVoice);
        assert_eq!(loaded.outcome, TrajectoryOutcome::ConfirmedSuccess);
        assert!(loaded.ax_only);
        assert_eq!(loaded.steps.len(), 1);
        assert_eq!(
            loaded.steps[0].pre_ax_file.as_deref(),
            Some("step-01-pre-ax.json")
        );
        assert!(loaded.steps[0].pre_image_file.is_none());
        assert!(loaded.steps[0].post_image_file.is_none());

        // Verify relative bounds in persisted AX snapshot.
        let loaded_pre =
            TrajectoryRecorder::read_ax_snapshot(&recorded.bundle_dir.join("step-01-pre-ax.json"))
                .unwrap();
        assert_eq!(loaded_pre.controls[0].relative_bounds.x, 16.0);
        assert_eq!(loaded_pre.controls[0].relative_bounds.y, 16.0);

        // Now record with ax_only = false and verify PNGs are persisted.
        let cfg_with_png = enabled_settings(false);
        let res_png = recorder
            .record_episode(
                &cfg_with_png,
                &PrivacyConfig::default(),
                false,
                TrajectoryEpisodeInput {
                    episode_id: Some("ep-test-02".to_string()),
                    ts: Some(ts),
                    git_head: Some("5910779".to_string()),
                    source: TrajectorySource::GhostCursorMcp,
                    intent: Some("Toggle sidebar".to_string()),
                    window: &win,
                    adapter_context: None,
                    steps: vec![TrajectoryStepInput {
                        pre_ax: Some(&pre),
                        post_ax: Some(&post),
                        pre_png: Some(b"\x89PNG\r\n\x1a\npre"),
                        post_png: Some(b"\x89PNG\r\n\x1a\npost"),
                        pre_image_hash: Some(0b1010),
                        post_image_hash: Some(0b1100),
                        settle_ms: 140,
                        action: sample_action(),
                        diff: None,
                    }],
                    outcome: TrajectoryOutcome::ConfirmedSuccess,
                },
            )
            .unwrap();
        let rec_png = match res_png {
            TrajectoryRecordResult::Recorded(b) => b,
            other => panic!("expected recorded bundle, got {other:?}"),
        };
        assert!(rec_png.bundle_dir.join("step-01-pre.png").exists());
        assert!(rec_png.bundle_dir.join("step-01-post.png").exists());
        assert_eq!(rec_png.episode.steps[0].image_hash_delta, Some(2));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn privacy_guard_stealth_forbidden_and_passive_reject_without_writing() {
        let dir = temp_dir("privacy");
        let recorder = TrajectoryRecorder::new(dir.clone());
        let mut cfg = enabled_settings(true);
        cfg.allowlist_only = false; // exercise PrivacyGuard & forbidden surfaces even when allowlist is open
        let privacy = PrivacyConfig::default();

        // 1. Password manager blocked by forbidden surface / PrivacyGuard.
        let pw_win = sample_window("1Password", "Vault");
        assert!(matches!(
            recorder.check_capture_gate(
                &cfg,
                &privacy,
                false,
                TrajectorySource::GhostCursorVoice,
                &pw_win
            ),
            Err(TrajectoryCaptureBlock::ForbiddenSurface(_))
        ));

        // 2. System Settings / Keychain / Touch ID hard-blocked.
        let sys_win = sample_window("System Settings", "Privacy & Security");
        assert!(matches!(
            recorder.check_capture_gate(
                &cfg,
                &privacy,
                false,
                TrajectorySource::GhostCursorVoice,
                &sys_win
            ),
            Err(TrajectoryCaptureBlock::ForbiddenSurface(_))
        ));

        // 3. Incognito tab rejected by PrivacyGuard.
        let incog_win = ActiveWindowInfo {
            app_name: "Google Chrome".to_string(),
            window_title: "Docs - Incognito".to_string(),
            is_private: true,
            ..Default::default()
        };
        assert!(matches!(
            recorder.check_capture_gate(
                &cfg,
                &privacy,
                false,
                TrajectorySource::GhostCursorVoice,
                &incog_win
            ),
            Err(TrajectoryCaptureBlock::PrivacyGuard(_))
        ));

        // 4. Stealth mode active rejects immediately.
        let ok_win = sample_window("Orca", "main");
        assert_eq!(
            recorder.check_capture_gate(
                &cfg,
                &privacy,
                true,
                TrajectorySource::GhostCursorVoice,
                &ok_win
            ),
            Err(TrajectoryCaptureBlock::StealthActive)
        );

        // 5. PassiveHuman source is gated off in PR 2.
        assert_eq!(
            recorder.check_capture_gate(
                &cfg,
                &privacy,
                false,
                TrajectorySource::PassiveHuman,
                &ok_win
            ),
            Err(TrajectoryCaptureBlock::PassiveCaptureDisabled)
        );

        assert!(!dir.exists(), "no directory should be written on blocked checks");
    }

    #[test]
    fn scrubs_secure_fields_hashes_free_text_and_redacts_secrets() {
        let dir = temp_dir("scrub");
        let recorder = TrajectoryRecorder::new(dir.clone());
        let cfg = enabled_settings(true);
        let win = sample_window(
            "Orca",
            "Auth debug Authorization: Bearer super_secret_token_987654",
        );
        let pre = sample_ax_snapshot(
            "Orca",
            "Auth debug Authorization: Bearer super_secret_token_987654",
            "my private draft note with sk-proj-abcdefghijklmnopqrstuvwxyz123456",
            true,
        );
        let post = sample_ax_snapshot(
            "Orca",
            "Auth debug",
            "another private draft note",
            true,
        );

        // Targeting AXSecureTextField directly must abort recording completely.
        let mut secure_action = sample_action();
        secure_action.target_role = Some("AXSecureTextField".to_string());
        let blocked = recorder
            .record_episode(
                &cfg,
                &PrivacyConfig::default(),
                false,
                TrajectoryEpisodeInput {
                    episode_id: Some("ep-sec-blocked".to_string()),
                    ts: None,
                    git_head: None,
                    source: TrajectorySource::GhostCursorVoice,
                    intent: Some("Type password".to_string()),
                    window: &win,
                    adapter_context: None,
                    steps: vec![TrajectoryStepInput {
                        pre_ax: Some(&pre),
                        post_ax: Some(&post),
                        pre_png: None,
                        post_png: None,
                        pre_image_hash: None,
                        post_image_hash: None,
                        settle_ms: 50,
                        action: secure_action,
                        diff: None,
                    }],
                    outcome: TrajectoryOutcome::ConfirmedSuccess,
                },
            )
            .unwrap();
        assert_eq!(
            blocked,
            TrajectoryRecordResult::Skipped(TrajectoryCaptureBlock::SecureTargetBlocked)
        );

        // Normal button action on a window that also contains an AXSecureTextField & AXTextField:
        // secure field values are stripped, free-text values are hashed, and tokens are redacted.
        let res = recorder
            .record_episode(
                &cfg,
                &PrivacyConfig::default(),
                false,
                TrajectoryEpisodeInput {
                    episode_id: Some("ep-scrubbed".to_string()),
                    ts: None,
                    git_head: None,
                    source: TrajectorySource::GhostCursorVoice,
                    intent: Some(
                        "Click button with token ghp_abcdefghijklmnopqrstuvwxyz1234567890"
                            .to_string(),
                    ),
                    window: &win,
                    adapter_context: None,
                    steps: vec![TrajectoryStepInput {
                        pre_ax: Some(&pre),
                        post_ax: Some(&post),
                        pre_png: None,
                        post_png: None,
                        pre_image_hash: None,
                        post_image_hash: None,
                        settle_ms: 80,
                        action: sample_action(),
                        diff: None,
                    }],
                    outcome: TrajectoryOutcome::ConfirmedSuccess,
                },
            )
            .unwrap();

        let recorded = match res {
            TrajectoryRecordResult::Recorded(b) => b,
            other => panic!("expected recorded bundle, got {other:?}"),
        };

        let ep_raw = std::fs::read_to_string(recorded.bundle_dir.join("episode.json")).unwrap();
        let pre_raw =
            std::fs::read_to_string(recorded.bundle_dir.join("step-01-pre-ax.json")).unwrap();
        let post_raw =
            std::fs::read_to_string(recorded.bundle_dir.join("step-01-post-ax.json")).unwrap();

        for blob in [&ep_raw, &pre_raw, &post_raw] {
            assert!(!blob.contains("hunter2-super-secret"));
            assert!(!blob.contains("Master Password"));
            assert!(!blob.contains("super_secret_token_987654"));
            assert!(!blob.contains("ghp_abcdefghijklmnopqrstuvwxyz1234567890"));
            assert!(!blob.contains("my private draft note"));
            assert!(!blob.contains("another private draft note"));
            assert!(!blob.contains("sk-proj-abcdefghijklmnopqrstuvwxyz123456"));
        }
        assert!(ep_raw.contains("[REDACTED]"));
        assert!(ep_raw.contains("[REDACTED_API_KEY]"));
        assert!(pre_raw.contains("[TEXT_HASH:sha256:"));
        assert!(pre_raw.contains("[SECURE_FIELD]"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fifo_pruning_by_ttl_and_byte_cap_and_one_click_wipe() {
        let dir = temp_dir("fifo");
        let recorder = TrajectoryRecorder::new(dir.clone());
        let cfg = enabled_settings(true);
        let win = sample_window("Orca", "main");
        let pre = sample_ax_snapshot("Orca", "main", "a", false);
        let post = sample_ax_snapshot("Orca", "main", "b", false);

        let t_old = DateTime::parse_from_rfc3339("2026-11-01T10:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let t_mid = DateTime::parse_from_rfc3339("2026-12-27T10:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let t_new = DateTime::parse_from_rfc3339("2026-12-28T10:00:00Z")
            .unwrap()
            .with_timezone(&Utc);

        for (id, ts, outcome) in [
            ("ep-old", t_old, TrajectoryOutcome::ConfirmedSuccess),
            ("ep-mid", t_mid, TrajectoryOutcome::HumanAbort),
            ("ep-new", t_new, TrajectoryOutcome::ConfirmedSuccess),
        ] {
            let mut action = sample_action();
            if outcome == TrajectoryOutcome::HumanAbort {
                action.abort_reason = Some(GhostAbortReason::MouseMoved);
            }
            recorder
                .record_episode(
                    &cfg,
                    &PrivacyConfig::default(),
                    false,
                    TrajectoryEpisodeInput {
                        episode_id: Some(id.to_string()),
                        ts: Some(ts),
                        git_head: Some("5910779".to_string()),
                        source: TrajectorySource::GhostCursorVoice,
                        intent: Some(format!("Action {id}")),
                        window: &win,
                        adapter_context: None,
                        steps: vec![TrajectoryStepInput {
                            pre_ax: Some(&pre),
                            post_ax: Some(&post),
                            pre_png: None,
                            post_png: None,
                            pre_image_hash: None,
                            post_image_hash: None,
                            settle_ms: 100,
                            action,
                            diff: None,
                        }],
                        outcome,
                    },
                )
                .unwrap();
        }

        // Recording `ep-new` at 2026-12-28 with 14d TTL should already prune `ep-old` (2026-11-01).
        assert!(!dir.join("2026-11-01").exists());
        assert!(dir.join("2026-12-27").join("ep-mid").exists());
        assert!(dir.join("2026-12-28").join("ep-new").exists());

        let stats = recorder.compute_stats(&cfg, 10);
        assert_eq!(stats.episode_count, 2);
        assert_eq!(stats.outcomes.confirmed_success, 1);
        assert_eq!(stats.outcomes.human_abort, 1);
        assert_eq!(stats.recent_episodes[0].episode_id, "ep-new");
        assert_eq!(stats.recent_episodes[1].episode_id, "ep-mid");

        // Enforce a tight byte cap that only fits 1 bundle -> oldest (`ep-mid`) evicted first.
        let one_bundle_size = dir_size_bytes(&dir.join("2026-12-28").join("ep-new"));
        let evicted = recorder
            .prune_with_byte_cap(14, one_bundle_size + 64, t_new)
            .unwrap();
        assert_eq!(evicted, 1);
        assert!(!dir.join("2026-12-27").join("ep-mid").exists());
        assert!(dir.join("2026-12-28").join("ep-new").exists());

        // One-click wipe clears everything.
        let wiped = recorder.clear_all().unwrap();
        assert_eq!(wiped, 1);
        let stats_after = recorder.compute_stats(&cfg, 10);
        assert_eq!(stats_after.episode_count, 0);
        assert_eq!(stats_after.total_bytes, 0);
        assert!(stats_after.recent_episodes.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn filters_degenerate_zero_signal_noop_episodes() {
        let dir = temp_dir("noisy");
        let recorder = TrajectoryRecorder::new(dir.clone());
        let cfg = enabled_settings(true);
        let win = sample_window("Orca", "main");
        let snap = sample_ax_snapshot("Orca", "main", "same", false);

        let mut fast_noop_action = sample_action();
        fast_noop_action.elapsed_ms = 5;

        let res = recorder
            .record_episode(
                &cfg,
                &PrivacyConfig::default(),
                false,
                TrajectoryEpisodeInput {
                    episode_id: Some("ep-glitch".to_string()),
                    ts: None,
                    git_head: None,
                    source: TrajectorySource::GhostCursorVoice,
                    intent: None,
                    window: &win,
                    adapter_context: None,
                    steps: vec![TrajectoryStepInput {
                        pre_ax: Some(&snap),
                        post_ax: Some(&snap),
                        pre_png: None,
                        post_png: None,
                        pre_image_hash: None,
                        post_image_hash: None,
                        settle_ms: 0,
                        action: fast_noop_action,
                        diff: None,
                    }],
                    outcome: TrajectoryOutcome::NoOp,
                },
            )
            .unwrap();
        assert!(matches!(
            res,
            TrajectoryRecordResult::Skipped(TrajectoryCaptureBlock::FilteredNoisyEpisode(_))
        ));
        assert!(!dir.exists());
    }

    #[test]
    fn sanitizes_episode_id_blocks_secure_target_by_id_and_respects_zero_recent_limit() {
        let dir = temp_dir("guards");
        let recorder = TrajectoryRecorder::new(dir.clone());
        let cfg = enabled_settings(true);
        let win = sample_window("Orca", "main");
        let pre = sample_ax_snapshot("Orca", "main", "a", true);
        let post = sample_ax_snapshot("Orca", "main", "b", true);

        // Omitting target_role while targeting a secure control by control_id must still block.
        let mut by_id_action = sample_action();
        by_id_action.target_role = None;
        by_id_action.target_control_id = Some("AXSecureTextField|password|40,120".to_string());
        let blocked = recorder
            .record_episode(
                &cfg,
                &PrivacyConfig::default(),
                false,
                TrajectoryEpisodeInput {
                    episode_id: Some("ep-sec-id".to_string()),
                    ts: None,
                    git_head: None,
                    source: TrajectorySource::GhostCursorVoice,
                    intent: Some("Focus field".to_string()),
                    window: &win,
                    adapter_context: None,
                    steps: vec![TrajectoryStepInput {
                        pre_ax: Some(&pre),
                        post_ax: Some(&post),
                        pre_png: None,
                        post_png: None,
                        pre_image_hash: None,
                        post_image_hash: None,
                        settle_ms: 50,
                        action: by_id_action,
                        diff: None,
                    }],
                    outcome: TrajectoryOutcome::ConfirmedSuccess,
                },
            )
            .unwrap();
        assert_eq!(
            blocked,
            TrajectoryRecordResult::Skipped(TrajectoryCaptureBlock::SecureTargetBlocked)
        );

        // Path traversal characters in episode_id must be stripped so bundle stays inside base_dir.
        let res = recorder
            .record_episode(
                &cfg,
                &PrivacyConfig::default(),
                false,
                TrajectoryEpisodeInput {
                    episode_id: Some("../../escape-attempt".to_string()),
                    ts: None,
                    git_head: None,
                    source: TrajectorySource::GhostCursorVoice,
                    intent: Some("Toggle sidebar".to_string()),
                    window: &win,
                    adapter_context: None,
                    steps: vec![TrajectoryStepInput {
                        pre_ax: Some(&pre),
                        post_ax: Some(&post),
                        pre_png: None,
                        post_png: None,
                        pre_image_hash: None,
                        post_image_hash: None,
                        settle_ms: 50,
                        action: sample_action(),
                        diff: None,
                    }],
                    outcome: TrajectoryOutcome::ConfirmedSuccess,
                },
            )
            .unwrap();
        let rec = match res {
            TrajectoryRecordResult::Recorded(b) => b,
            other => panic!("expected recorded bundle, got {other:?}"),
        };
        assert!(rec.bundle_dir.starts_with(&dir));
        assert_eq!(rec.episode_id, "escape-attempt");

        // compute_stats with recent_limit = 0 must skip returning recent_episodes while counting totals.
        let summary_only = recorder.compute_stats(&cfg, 0);
        assert_eq!(summary_only.episode_count, 1);
        assert!(summary_only.total_bytes > 0);
        assert!(summary_only.recent_episodes.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
