//! Thin subprocess + JSON bridge to the standalone `tools/whisper-lora` trainer.
//!
//! Keeps Python/PyTorch completely out of the Rust/Tauri workspace while letting
//! users inspect readiness, trigger manual low-memory training, cancel a running
//! job, promote/revert the resulting GGML `.bin`, or explicitly opt into the
//! `launchd` background schedule.

use parking_lot::Mutex;
use shared_types::VoiceDatasetStats;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PersonalEvalBucket {
    pub count: usize,
    pub base_wer: Option<f64>,
    pub personal_wer: Option<f64>,
    pub wer_delta: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PersonalEvalReport {
    pub evaluated_at: String,
    pub model: String,
    pub has_personal_model: bool,
    pub elapsed_secs: f64,
    pub gold: PersonalEvalBucket,
    pub clean: PersonalEvalBucket,
    pub canary: PersonalEvalBucket,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PersonalLoraStatus {
    pub tool_available: bool,
    pub tool_source: Option<String>,
    pub running: bool,
    pub schedule_installed: bool,
    pub work_dir: String,
    pub tier: String,
    pub trainable: bool,
    pub tier_reason: String,
    pub clip_count: usize,
    pub gold_count: usize,
    pub total_duration_secs: f64,
    pub last_trained_at: Option<String>,
    pub last_status: Option<String>,
    pub last_message: Option<String>,
    pub promoted_model_path: Option<String>,
    pub promoted_base_model: Option<String>,
    pub promoted_at: Option<String>,
    pub personal_base_wer: Option<f64>,
    pub personal_lora_wer: Option<f64>,
    pub using_personal_model: bool,
    pub backend_kind: String,
    pub active_job: Option<String>,
    pub progress_percent: Option<u8>,
    pub progress_phase: Option<String>,
    pub progress_message: Option<String>,
    pub eval_report: Option<PersonalEvalReport>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrainerCommand {
    UvProject { uv_bin: PathBuf, project_dir: PathBuf },
    DirectBinary { bin: PathBuf },
}

impl TrainerCommand {
    pub fn describe(&self) -> String {
        match self {
            TrainerCommand::UvProject { project_dir, .. } => {
                format!("uv ({})", project_dir.display())
            }
            TrainerCommand::DirectBinary { bin } => bin.display().to_string(),
        }
    }

    pub fn build_command(&self, extra_args: &[String]) -> Command {
        match self {
            TrainerCommand::UvProject {
                uv_bin,
                project_dir,
            } => {
                let mut cmd = Command::new(uv_bin);
                cmd.arg("run")
                    .arg("--project")
                    .arg(project_dir)
                    .arg("whisper-lora")
                    .args(extra_args)
                    .current_dir(project_dir);
                cmd
            }
            TrainerCommand::DirectBinary { bin } => {
                let mut cmd = Command::new(bin);
                cmd.args(extra_args);
                cmd
            }
        }
    }
}

#[derive(Default)]
struct InnerState {
    active_pid: Option<u32>,
    active_job: Option<String>,
    launching: bool,
    progress_percent: Option<u8>,
    progress_phase: Option<String>,
    progress_message: Option<String>,
    last_status: Option<String>,
    last_message: Option<String>,
}

/// RAII reservation returned by `PersonalLoraManager::try_begin_launch`.
/// Automatically clears the `launching` flag on drop if `commit_pid` was never called.
pub struct PersonalLoraLaunchGuard {
    inner: Arc<Mutex<InnerState>>,
    committed: bool,
}

impl PersonalLoraLaunchGuard {
    pub fn commit_pid(self, pid: u32) {
        self.commit_pid_with_job(pid, "train", "Training in low-memory mode…");
    }

    pub fn commit_pid_with_job(mut self, pid: u32, job: &str, initial_message: &str) {
        let mut g = self.inner.lock();
        g.launching = false;
        g.active_pid = Some(pid);
        g.active_job = Some(job.to_string());
        g.progress_percent = Some(1);
        g.progress_phase = Some(if job == "eval" {
            "Starting benchmark".to_string()
        } else {
            "Starting training".to_string()
        });
        g.progress_message = Some(initial_message.to_string());
        g.last_status = Some("running".to_string());
        g.last_message = Some(initial_message.to_string());
        self.committed = true;
    }
}

impl Drop for PersonalLoraLaunchGuard {
    fn drop(&mut self) {
        if !self.committed {
            self.inner.lock().launching = false;
        }
    }
}

#[derive(Clone, Default)]
pub struct PersonalLoraManager {
    inner: Arc<Mutex<InnerState>>,
}

impl PersonalLoraManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_running(&self) -> bool {
        let g = self.inner.lock();
        g.launching || g.active_pid.is_some()
    }

    /// Atomically reserves the single training slot before spawning the child process so
    /// concurrent `start_personal_lora_training` calls cannot spawn duplicate trainers.
    pub fn try_begin_launch(&self) -> Option<PersonalLoraLaunchGuard> {
        let mut g = self.inner.lock();
        if g.launching || g.active_pid.is_some() {
            return None;
        }
        g.launching = true;
        Some(PersonalLoraLaunchGuard {
            inner: self.inner.clone(),
            committed: false,
        })
    }

    pub fn set_active_pid(&self, pid: u32) {
        let mut g = self.inner.lock();
        g.active_pid = Some(pid);
        g.last_status = Some("running".to_string());
        g.last_message = Some("Training in low-memory mode…".to_string());
    }

    pub fn update_progress(
        &self,
        pid: u32,
        percent: u8,
        phase: String,
        message: String,
    ) -> bool {
        let mut g = self.inner.lock();
        if g.active_pid != Some(pid) {
            return false;
        }
        let clamped = percent.min(100);
        let changed = g.progress_percent != Some(clamped)
            || g.progress_phase.as_deref() != Some(phase.as_str())
            || g.progress_message.as_deref() != Some(message.as_str());
        g.progress_percent = Some(clamped);
        g.progress_phase = Some(phase);
        g.progress_message = Some(message.clone());
        g.last_message = Some(message);
        changed
    }

    pub fn finish_run(&self, pid: u32, status: String, message: Option<String>) {
        let mut g = self.inner.lock();
        if g.active_pid == Some(pid) {
            g.active_pid = None;
            g.active_job = None;
            g.progress_percent = None;
            g.progress_phase = None;
            g.progress_message = None;
        }
        g.last_status = Some(status);
        g.last_message = message;
    }

    pub fn cancel_active(&self) -> bool {
        let pid = {
            let mut g = self.inner.lock();
            let p = g.active_pid.take();
            if p.is_some() {
                let job = g.active_job.take().unwrap_or_else(|| "train".to_string());
                g.progress_percent = None;
                g.progress_phase = None;
                g.progress_message = None;
                g.last_status = Some("cancelled".to_string());
                g.last_message = Some(if job == "eval" {
                    "Benchmark cancelled by user.".to_string()
                } else {
                    "Training cancelled by user.".to_string()
                });
            }
            p
        };
        if let Some(pid) = pid {
            terminate_pid(pid);
            true
        } else {
            false
        }
    }

    pub fn snapshot_status(
        &self,
        stats: &VoiceDatasetStats,
        active_whisper_model_path: Option<&str>,
    ) -> PersonalLoraStatus {
        self.snapshot_status_for_backend(stats, active_whisper_model_path, false, None, false)
    }

    pub fn snapshot_status_for_backend(
        &self,
        stats: &VoiceDatasetStats,
        active_whisper_model_path: Option<&str>,
        is_parakeet: bool,
        parakeet_personal_path: Option<&Path>,
        parakeet_has_personal: bool,
    ) -> PersonalLoraStatus {
        let work_dir = default_work_dir();
        let trainer = discover_trainer_command();
        let schedule_installed = launchd_plist_path().map(|p| p.exists()).unwrap_or(false);
        let (tier, trainable, tier_reason) = if is_parakeet {
            compute_parakeet_tier(stats)
        } else {
            compute_tier(stats)
        };

        let eval_report: Option<PersonalEvalReport> =
            read_json_file(&work_dir.join("parakeet-eval.json"))
                .and_then(|v| serde_json::from_value(v).ok());

        let (
            last_trained_at,
            promoted_model_path,
            promoted_base_model,
            promoted_at,
            personal_base_wer,
            personal_lora_wer,
            using_personal_model,
            disk_status,
            disk_message,
        ) = if is_parakeet {
            let pk_latest = read_json_file(&work_dir.join("parakeet-latest.json"));
            let installed_path = parakeet_personal_path
                .filter(|p| p.is_file())
                .map(|p| p.to_string_lossy().to_string());
            let updated_at = pk_latest
                .as_ref()
                .and_then(|v| v.get("updated_at"))
                .and_then(Value::as_str)
                .map(str::to_string);
            let base_wer = pk_latest
                .as_ref()
                .and_then(|v| v.get("personal_base_wer"))
                .and_then(Value::as_f64);
            let pers_wer = pk_latest
                .as_ref()
                .and_then(|v| v.get("personal_lora_wer"))
                .and_then(Value::as_f64);
            let (ds, dm) = match pk_latest.as_ref() {
                Some(v) if v.get("promoted").and_then(Value::as_bool) == Some(true) => (
                    Some("promoted".to_string()),
                    v.get("promotion_reason")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                ),
                Some(v) => (
                    Some("trained_not_promoted".to_string()),
                    v.get("promotion_reason")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                ),
                None => (None, None),
            };
            (
                updated_at.clone(),
                installed_path,
                Some("parakeet-tdt-0.6b-v2".to_string()),
                updated_at,
                base_wer,
                pers_wer,
                parakeet_has_personal,
                ds,
                dm,
            )
        } else {
            let state_json = read_json_file(&work_dir.join("state.json"));
            let latest_json = read_json_file(&work_dir.join("latest.json"));

            let last_trained_at = state_json
                .as_ref()
                .and_then(|v| v.get("last_trained_at"))
                .and_then(Value::as_str)
                .map(str::to_string);

            let promoted_model_path = latest_json
                .as_ref()
                .and_then(|v| v.get("model_path"))
                .and_then(Value::as_str)
                .map(PathBuf::from)
                .filter(|p| p.exists())
                .map(|p| p.to_string_lossy().to_string());

            let promoted_base_model = latest_json
                .as_ref()
                .and_then(|v| v.get("base_model"))
                .and_then(Value::as_str)
                .map(str::to_string);

            let promoted_at = latest_json
                .as_ref()
                .and_then(|v| v.get("promoted_at"))
                .and_then(Value::as_str)
                .map(str::to_string);

            let gate = latest_json.as_ref().and_then(|v| v.get("eval_gate"));
            let personal_base_wer = gate
                .and_then(|g| g.get("personal_base_wer"))
                .and_then(Value::as_f64);
            let personal_lora_wer = gate
                .and_then(|g| g.get("personal_lora_wer"))
                .and_then(Value::as_f64);

            let using_personal_model =
                match (active_whisper_model_path, promoted_model_path.as_deref()) {
                    (Some(active), Some(promoted)) => active.trim() == promoted.trim(),
                    _ => false,
                };

            let (ds, dm) = if let Some(attempt) =
                state_json.as_ref().and_then(|v| v.get("last_attempt"))
            {
                (
                    attempt
                        .get("status")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    attempt
                        .get("reason")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                )
            } else if let Some(promoted) = state_json
                .as_ref()
                .and_then(|v| v.get("last_promoted"))
                .and_then(Value::as_bool)
            {
                if promoted {
                    (
                        Some("promoted".to_string()),
                        gate.and_then(|g| g.get("reason"))
                            .and_then(Value::as_str)
                            .map(str::to_string),
                    )
                } else {
                    (
                        Some("trained_not_promoted".to_string()),
                        Some("Last run did not improve accuracy over the default model; kept previous model.".to_string()),
                    )
                }
            } else {
                (None, None)
            };

            (
                last_trained_at,
                promoted_model_path,
                promoted_base_model,
                promoted_at,
                personal_base_wer,
                personal_lora_wer,
                using_personal_model,
                ds,
                dm,
            )
        };

        let (running, active_job, progress_percent, progress_phase, progress_message, mem_status, mem_message) = {
            let g = self.inner.lock();
            (
                g.active_pid.is_some(),
                g.active_job.clone(),
                g.progress_percent,
                g.progress_phase.clone(),
                g.progress_message.clone(),
                g.last_status.clone(),
                g.last_message.clone(),
            )
        };

        let (last_status, last_message) = if mem_status.is_some() {
            (mem_status, mem_message)
        } else {
            (disk_status, disk_message)
        };

        PersonalLoraStatus {
            tool_available: trainer.is_some(),
            tool_source: trainer.map(|t| t.describe()),
            running,
            schedule_installed,
            work_dir: work_dir.to_string_lossy().to_string(),
            tier,
            trainable,
            tier_reason,
            clip_count: stats.clip_count,
            gold_count: stats.gold_count,
            total_duration_secs: stats.total_duration_secs,
            last_trained_at,
            last_status,
            last_message,
            promoted_model_path,
            promoted_base_model,
            promoted_at,
            personal_base_wer,
            personal_lora_wer,
            using_personal_model,
            backend_kind: if is_parakeet {
                "parakeet".to_string()
            } else {
                "whisper".to_string()
            },
            active_job,
            progress_percent,
            progress_phase,
            progress_message,
            eval_report,
        }
    }
}

pub fn default_work_dir() -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = dirs::home_dir() {
            return home
                .join("Library")
                .join("Caches")
                .join(shared_types::brand::APP_SLUG)
                .join("whisper-lora");
        }
    }
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join("whisper-lora")
}

pub fn launchd_plist_path() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        dirs::home_dir().map(|h| {
            h.join("Library")
                .join("LaunchAgents")
                .join(format!("com.{}.whisper-lora.plist", shared_types::brand::APP_SLUG))
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Mirrors `tools/whisper-lora/whisper_lora/tiering.py` without spawning Python.
pub fn compute_tier(stats: &VoiceDatasetStats) -> (String, bool, String) {
    let total = stats.clip_count;
    let gold = stats.gold_count;
    let mins = stats.total_duration_secs / 60.0;

    if total >= 300 && mins >= 30.0 && gold >= 30 {
        return (
            "full_personal".to_string(),
            true,
            format!("Full personal model ready ({total} clips, {mins:.1} min, {gold} fixes)."),
        );
    }
    if (total >= 150 && mins >= 15.0) || (gold >= 25 && total >= 100) {
        return (
            "small_standard".to_string(),
            true,
            format!("Standard personal model ready ({total} clips, {mins:.1} min, {gold} fixes)."),
        );
    }
    if total >= 50 || (gold >= 15 && total >= 30) {
        return (
            "small_conservative".to_string(),
            true,
            format!("Starter personal model ready ({total} clips, {gold} fixes)."),
        );
    }
    let need_clips = 50usize.saturating_sub(total);
    let need_gold = 15usize.saturating_sub(gold);
    (
        "vocab_only".to_string(),
        false,
        format!(
            "Collect {need_clips} more clips (or {need_gold} more fixes with >=30 clips) to unlock personal model training."
        ),
    )
}

/// Parakeet TDT Stage 2 `decoder_joint` LoRA tiering (~73K params — unlocks at 15 clips & 3 fixes).
pub fn compute_parakeet_tier(stats: &VoiceDatasetStats) -> (String, bool, String) {
    let total = stats.clip_count;
    let gold = stats.gold_count;
    let mins = stats.total_duration_secs / 60.0;

    if total >= 15 && gold >= 3 {
        let tier = if total >= 100 && gold >= 15 {
            "full_personal"
        } else if total >= 40 && gold >= 8 {
            "small_standard"
        } else {
            "small_conservative"
        };
        return (
            tier.to_string(),
            true,
            format!(
                "Ready for Parakeet personal LoRA ({total} clips, {gold} fixes, {mins:.1} min)."
            ),
        );
    }

    let need_clips = 15usize.saturating_sub(total);
    let need_gold = 3usize.saturating_sub(gold);
    let reason = if need_clips > 0 && need_gold > 0 {
        format!("Collect {need_clips} more clips and {need_gold} more fixes to unlock Parakeet personalization.")
    } else if need_clips > 0 {
        format!("Collect {need_clips} more clips to unlock Parakeet personalization ({total}/15).")
    } else {
        format!("Save {need_gold} more voice fixes to unlock Parakeet personalization ({gold}/3).")
    };
    ("vocab_only".to_string(), false, reason)
}

/// Parses a single `{"event":"progress", ...}` stderr JSON line emitted by `whisper-lora --progress-jsonl`.
pub fn parse_progress_jsonl_line(line: &str) -> Option<(u8, String, String)> {
    let trimmed = line.trim();
    if !trimmed.starts_with('{') {
        return None;
    }
    let val: Value = serde_json::from_str(trimmed).ok()?;
    if val.get("event").and_then(Value::as_str) != Some("progress") {
        return None;
    }
    let pct = val
        .get("percent")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .min(100) as u8;
    let phase = val
        .get("phase")
        .and_then(Value::as_str)
        .unwrap_or("Working")
        .to_string();
    let msg = val
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or(&phase)
        .to_string();
    Some((pct, phase, msg))
}

/// Parses the JSON output of `whisper-lora parakeet train`.
pub fn parse_parakeet_train_output(
    stdout: &str,
    stderr: &str,
    exit_ok: bool,
) -> (String, String, bool) {
    if let Some(val) = extract_last_json_object(stdout) {
        let installed = val
            .get("installed_personal_decoder_path")
            .and_then(Value::as_str)
            .is_some();
        let eval = val.get("evaluation");
        let reason = eval
            .and_then(|e| e.get("promotion_reason"))
            .and_then(Value::as_str)
            .unwrap_or(if installed {
                "Promoted personalized Parakeet decoder."
            } else {
                "Training finished without promoting a new model."
            })
            .to_string();
        if installed {
            return ("promoted".to_string(), reason, true);
        }
        return ("trained_not_promoted".to_string(), reason, false);
    }
    let (st, msg) = parse_background_run_output(stdout, stderr, exit_ok);
    (st, msg, false)
}

/// Parses the JSON output of `whisper-lora parakeet eval`.
pub fn parse_parakeet_eval_output(stdout: &str, stderr: &str, exit_ok: bool) -> (String, String) {
    if let Some(val) = extract_last_json_object(stdout) {
        let has_personal = val
            .get("hasPersonalModel")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let gold_base = val
            .get("gold")
            .and_then(|g| g.get("baseWer"))
            .and_then(Value::as_f64);
        let gold_pers = val
            .get("gold")
            .and_then(|g| g.get("personalWer"))
            .and_then(Value::as_f64);
        let canary_base = val
            .get("canary")
            .and_then(|c| c.get("baseWer"))
            .and_then(Value::as_f64);
        let summary = match (has_personal, gold_base, gold_pers) {
            (true, Some(b), Some(p)) => format!(
                "Eval complete · Personal fixes WER {:.1}% → {:.1}%",
                b * 100.0,
                p * 100.0
            ),
            (_, Some(b), _) => format!(
                "Baseline eval complete · Fixes WER {:.1}% · Canary WER {:.1}%",
                b * 100.0,
                canary_base.unwrap_or(0.0) * 100.0
            ),
            _ => "Eval benchmark complete.".to_string(),
        };
        return ("evaluated".to_string(), summary);
    }
    parse_background_run_output(stdout, stderr, exit_ok)
}

fn find_executable_in_paths(name: &str, extra_dirs: &[PathBuf]) -> Option<PathBuf> {
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    for dir in extra_dirs {
        let cand = dir.join(name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn find_uv_binary() -> Option<PathBuf> {
    let mut extra = vec![
        PathBuf::from("/opt/homebrew/bin"),
        PathBuf::from("/usr/local/bin"),
    ];
    if let Some(home) = dirs::home_dir() {
        extra.push(home.join(".local").join("bin"));
        extra.push(home.join(".cargo").join("bin"));
    }
    #[cfg(target_os = "windows")]
    let name = "uv.exe";
    #[cfg(not(target_os = "windows"))]
    let name = "uv";
    find_executable_in_paths(name, &extra)
}

fn looks_like_whisper_lora_project(dir: &Path) -> bool {
    dir.join("pyproject.toml").is_file()
        && dir.join("whisper_lora").join("cli.py").is_file()
}

pub fn discover_trainer_command() -> Option<TrainerCommand> {
    if let Ok(override_dir) = std::env::var("COMPUTER_HUD_WHISPER_LORA_DIR") {
        let p = PathBuf::from(override_dir);
        if looks_like_whisper_lora_project(&p) {
            if let Some(uv_bin) = find_uv_binary() {
                return Some(TrainerCommand::UvProject {
                    uv_bin,
                    project_dir: p,
                });
            }
        }
    }

    let mut search_roots: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        search_roots.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            search_roots.push(parent.to_path_buf());
        }
    }
    if let Some(manifest_dir) = option_env!("CARGO_MANIFEST_DIR") {
        search_roots.push(PathBuf::from(manifest_dir));
    }

    if let Some(uv_bin) = find_uv_binary() {
        for root in search_roots {
            let mut cur = Some(root.as_path());
            for _ in 0..7 {
                let Some(dir) = cur else { break };
                let candidate = dir.join("tools").join("whisper-lora");
                if looks_like_whisper_lora_project(&candidate) {
                    return Some(TrainerCommand::UvProject {
                        uv_bin,
                        project_dir: candidate,
                    });
                }
                cur = dir.parent();
            }
        }
    }

    #[cfg(target_os = "windows")]
    let bin_name = "whisper-lora.exe";
    #[cfg(not(target_os = "windows"))]
    let bin_name = "whisper-lora";
    let mut extra = vec![
        PathBuf::from("/opt/homebrew/bin"),
        PathBuf::from("/usr/local/bin"),
    ];
    if let Some(home) = dirs::home_dir() {
        extra.push(home.join(".local").join("bin"));
    }
    find_executable_in_paths(bin_name, &extra).map(|bin| TrainerCommand::DirectBinary { bin })
}

fn extract_last_json_object(text: &str) -> Option<Value> {
    let trimmed = text.trim();
    if trimmed.starts_with('{') {
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            if val.is_object() {
                return Some(val);
            }
        }
    }
    // Scan top-level JSON objects left-to-right, jumping past each valid object's byte span so
    // nested child objects (e.g. `"gold": {...}` or `"evaluation": {...}`) are never returned
    // instead of their enclosing top-level document, while still tolerating noisy leading logs
    // like `"Loading {config}..."` and trailing non-JSON notices.
    let mut last_status_obj: Option<Value> = None;
    let mut last_obj: Option<Value> = None;
    let mut skip_until = 0usize;
    for (idx, _) in text.match_indices('{') {
        if idx < skip_until {
            continue;
        }
        let mut de = serde_json::Deserializer::from_str(&text[idx..]).into_iter::<Value>();
        if let Some(Ok(val)) = de.next() {
            if val.is_object() {
                skip_until = idx.saturating_add(de.byte_offset());
                if val.get("status").is_some() {
                    last_status_obj = Some(val);
                } else {
                    last_obj = Some(val);
                }
            }
        }
    }
    last_status_obj.or(last_obj)
}

pub fn parse_background_run_output(stdout: &str, stderr: &str, success: bool) -> (String, String) {
    // `whisper-lora background run` emits a JSON document on stdout.
    let trimmed = stdout.trim();
    if let Some(val) = extract_last_json_object(trimmed) {
        let status = val
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or(if success { "completed" } else { "failed" })
            .to_string();
        let reason = val
            .get("reason")
            .and_then(Value::as_str)
            .or_else(|| {
                val.get("readiness")
                    .and_then(|r| r.get("reason"))
                    .and_then(Value::as_str)
            })
            .or_else(|| {
                val.get("eval")
                    .and_then(|e| e.get("gate"))
                    .and_then(|g| g.get("reason"))
                    .and_then(Value::as_str)
            })
            .map(str::to_string)
            .unwrap_or_else(|| format!("Background run finished with status: {status}"));
        return (status, reason);
    }

    if success {
        (
            "completed".to_string(),
            "Personal voice model training finished.".to_string(),
        )
    } else {
        let err_tail = stderr
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("Trainer exited with an error.")
            .trim()
            .to_string();
        ("failed".to_string(), err_tail)
    }
}

pub fn run_schedule_command(enabled: bool, include_dev_recorder: bool) -> Result<String, String> {
    let trainer = discover_trainer_command()
        .ok_or_else(|| "tools/whisper-lora trainer not found on this machine.".to_string())?;
    let mut args: Vec<String> = vec!["background".to_string()];
    if enabled {
        args.push("install-schedule".to_string());
        if include_dev_recorder {
            args.push("--include-dev-recorder".to_string());
        }
    } else {
        args.push("uninstall-schedule".to_string());
    }
    let output = trainer
        .build_command(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("failed to run whisper-lora schedule command: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("schedule command failed: {}", stderr.trim()));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn read_json_file(path: &Path) -> Option<Value> {
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn terminate_pid(pid: u32) {
    #[cfg(unix)]
    {
        let _ = Command::new("kill")
            .arg("-TERM")
            .arg(pid.to_string())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_thresholds_match_python_policy() {
        let mut stats = VoiceDatasetStats {
            clip_count: 8,
            gold_count: 2,
            ..Default::default()
        };
        assert_eq!(compute_tier(&stats).0, "vocab_only");
        assert!(!compute_tier(&stats).1);

        stats.clip_count = 50;
        stats.gold_count = 0;
        assert_eq!(compute_tier(&stats).0, "small_conservative");
        assert!(compute_tier(&stats).1);

        stats.clip_count = 32;
        stats.gold_count = 15;
        assert_eq!(compute_tier(&stats).0, "small_conservative");

        stats.clip_count = 160;
        stats.total_duration_secs = 16.0 * 60.0;
        assert_eq!(compute_tier(&stats).0, "small_standard");

        stats.clip_count = 310;
        stats.gold_count = 35;
        stats.total_duration_secs = 32.0 * 60.0;
        assert_eq!(compute_tier(&stats).0, "full_personal");
    }

    #[test]
    fn parses_background_run_json_and_error_fallbacks() {
        let skipped = r#"{"status":"skipped","readiness":{"reason":"Dataset below threshold"}}"#;
        assert_eq!(
            parse_background_run_output(skipped, "", true),
            ("skipped".to_string(), "Dataset below threshold".to_string())
        );

        let promoted =
            r#"{"status":"promoted","eval":{"gate":{"reason":"Personal WER improved by 3.2%"}}}"#;
        assert_eq!(
            parse_background_run_output(promoted, "", true),
            (
                "promoted".to_string(),
                "Personal WER improved by 3.2%".to_string()
            )
        );

        assert_eq!(
            parse_background_run_output("", "traceback...\nMemoryError: low RAM\n", false),
            ("failed".to_string(), "MemoryError: low RAM".to_string())
        );

        let noisy = "Loading {config}...\n{\"status\":\"skipped\",\"reason\":\"Need 12 more clips\"}\nDone cleaning up.\n";
        assert_eq!(
            parse_background_run_output(noisy, "", true),
            ("skipped".to_string(), "Need 12 more clips".to_string())
        );
    }

    #[test]
    fn launch_reservation_blocks_concurrent_starts_and_releases_on_drop() {
        let mgr = PersonalLoraManager::new();
        assert!(!mgr.is_running());

        // Dropping an uncommitted guard releases the slot immediately (e.g. spawn failure).
        {
            let guard = mgr.try_begin_launch().expect("first launch acquires slot");
            assert!(mgr.is_running());
            assert!(
                mgr.try_begin_launch().is_none(),
                "concurrent launch must be rejected while first is launching"
            );
            drop(guard);
        }
        assert!(!mgr.is_running());

        // Committing transitions slot from `launching` to `active_pid`.
        let guard = mgr.try_begin_launch().expect("reacquire after failed launch");
        guard.commit_pid(42_424);
        assert!(mgr.is_running());
        assert!(mgr.try_begin_launch().is_none());

        mgr.finish_run(42_424, "promoted".to_string(), None);
        assert!(!mgr.is_running());
    }

    #[test]
    fn parakeet_tier_progress_jsonl_and_output_parsers() {
        let mut stats = VoiceDatasetStats {
            clip_count: 14,
            gold_count: 3,
            ..Default::default()
        };
        assert!(!compute_parakeet_tier(&stats).1);
        stats.clip_count = 15;
        assert!(compute_parakeet_tier(&stats).1);

        let line = r#"{"event":"progress","kind":"train","percent":62,"phase":"Training epoch 3/6","message":"Epoch 3/6 · TDT 1.42"}"#;
        assert_eq!(
            parse_progress_jsonl_line(line),
            Some((
                62,
                "Training epoch 3/6".to_string(),
                "Epoch 3/6 · TDT 1.42".to_string()
            ))
        );
        assert!(parse_progress_jsonl_line("plain log warning").is_none());

        let eval_out = "Loading {ort}...\n{\"hasPersonalModel\":true,\"gold\":{\"count\":10,\"baseWer\":0.30,\"personalWer\":0.12},\"canary\":{\"count\":10,\"baseWer\":0.01,\"personalWer\":0.01}}\nDone.";
        let (st, msg) = parse_parakeet_eval_output(eval_out, "", true);
        assert_eq!(st, "evaluated");
        assert!(msg.contains("30.0%") && msg.contains("12.0%"));

        let train_out = r#"{"installed_personal_decoder_path":"/tmp/decoder_joint-personal.int8.onnx","evaluation":{"promotion_reason":"Promoted (fixes WER 48% -> 22%)"}}"#;
        let (tst, tmsg, promoted) = parse_parakeet_train_output(train_out, "", true);
        assert_eq!(tst, "promoted");
        assert!(promoted);
        assert!(tmsg.contains("Promoted"));
    }
}
