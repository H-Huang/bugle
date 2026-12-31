//! Local Adaptive User Profile engine (`user-profile.json`).
//!
//! Analyzes on-device interaction logs (`activity-log.jsonl`), Dev Flight Recorder timelines
//! (`dev-recorder/*.jsonl`), and personal vocabulary history (`voice-dataset/learned-vocab.json`)
//! to infer:
//! 1. Active **Domain Profiles** (Software Engineering, ML / AI Research, Product & Writing,
//!    Data & Analytics) with transparent evidence and user pin/mute overrides.
//! 2. Per-**Workspace / Project Profiles** with scoped technical terms so project jargon stays
//!    local to the workspace where it belongs.
//! 3. **App Workflow Habits** and **Speech Cadence & Friction** metrics that conservatively tune
//!    Smart Turn countdown timing to the speaker's natural rhythm.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use dictation_core::text_pipeline::{is_safe_auto_pipeline_term, is_structural_tech_identifier};
use parking_lot::Mutex;
use serde_json::Value;
use shared_types::{
    AdaptiveUserProfile, AppWorkflowProfile, DomainPackId, InferredDomainProfile,
    SpeechCadenceProfile, UserProfileOverrides, WorkspaceProjectProfile,
};
use uuid::Uuid;

pub const ADAPTIVE_PROFILE_SCHEMA_VERSION: u32 = 1;
pub const MIN_CADENCE_SAMPLES: usize = 15;
pub const MIN_COUNTDOWN_BIAS_MS: i64 = -250;
pub const MAX_COUNTDOWN_BIAS_MS: i64 = 450;

const MAX_ACTIVITY_SCAN_BYTES: u64 = 12 * 1024 * 1024;
const MAX_DEV_RECORDER_DAYS: usize = 30;
const MAX_PROJECTS_IN_PROFILE: usize = 8;
const MAX_TERMS_PER_PROJECT: usize = 16;
const MAX_APPS_IN_PROFILE: usize = 8;

/// Curated non-common technical terms belonging to a domain pack.
///
/// Every entry is validated through [`is_safe_auto_pipeline_term`] so activating a domain pack
/// never forces mid-sentence capitalization on ordinary English prose.
pub fn domain_pack_vocabulary(id: DomainPackId) -> &'static [&'static str] {
    match id {
        DomainPackId::SoftwareEngineering => &[
            "AGENTS.md",
            "API",
            "APIs",
            "CI",
            "CLI",
            "FastAPI",
            "GitHub",
            "GitLab",
            "GraphQL",
            "HUD",
            "iOS",
            "JavaScript",
            "Kubernetes",
            "macOS",
            "MCP",
            "Next.js",
            "Node.js",
            "OAuth",
            "Orca",
            "PostgreSQL",
            "PR",
            "PRs",
            "pytest",
            "SQLite",
            "Tauri",
            "TypeScript",
            "VSCode",
            "WebSocket",
            "worktree",
            "Xcode",
        ],
        DomainPackId::MlAiResearch => &[
            "ablation",
            "ablations",
            "alphaXiv",
            "Anthropic",
            "Antigravity",
            "ChatGPT",
            "Claude",
            "Codex",
            "CoreML",
            "CUDA",
            "Datadog",
            "GPU",
            "GPUs",
            "LLM",
            "LLMs",
            "LoRA",
            "NumPy",
            "ONNX",
            "OpenAI",
            "PyTorch",
            "quantization",
            "Qwen",
            "SciPy",
            "TorchTitan",
            "voiceprint",
        ],
        DomainPackId::ProductWriting => &[
            "Confluence",
            "Figma",
            "Jira",
            "KPI",
            "KPIs",
            "Linear",
            "Notion",
            "OKR",
            "OKRs",
            "PRD",
            "PRDs",
            "roadmap",
        ],
        DomainPackId::DataAnalytics => &[
            "BigQuery",
            "Databricks",
            "dbt",
            "ETL",
            "Looker",
            "Pandas",
            "Parquet",
            "Snowflake",
            "SQL",
            "Tableau",
        ],
        DomainPackId::General => &[],
    }
}

pub fn domain_pack_label(id: DomainPackId) -> &'static str {
    match id {
        DomainPackId::SoftwareEngineering => "Software Engineering",
        DomainPackId::MlAiResearch => "ML & AI Research",
        DomainPackId::ProductWriting => "Product & Writing",
        DomainPackId::DataAnalytics => "Data & Analytics",
        DomainPackId::General => "General",
    }
}

const ALL_SPECIALIZED_DOMAINS: &[DomainPackId] = &[
    DomainPackId::SoftwareEngineering,
    DomainPackId::MlAiResearch,
    DomainPackId::ProductWriting,
    DomainPackId::DataAnalytics,
];

#[derive(Default)]
struct DomainAccumulator {
    score: f64,
    evidence: HashMap<String, f64>,
}

impl DomainAccumulator {
    fn add(&mut self, weight: f64, label: &str) {
        if weight <= 0.0 {
            return;
        }
        self.score += weight;
        *self.evidence.entry(label.to_string()).or_insert(0.0) += weight;
    }

    fn top_evidence(&self, limit: usize) -> Vec<String> {
        let mut items: Vec<(&String, &f64)> = self.evidence.iter().collect();
        items.sort_by(|a, b| {
            b.1.partial_cmp(a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(b.0))
        });
        items
            .into_iter()
            .take(limit)
            .map(|(k, _)| k.clone())
            .collect()
    }
}

#[derive(Default)]
struct ProjectAccumulator {
    app_name: String,
    utterance_count: usize,
    activity_count: usize,
    last_seen: String,
    /// `lower -> (weighted_score, best_cased_form, best_cased_upper_count)`
    term_scores: HashMap<String, (f64, String, usize)>,
}

impl ProjectAccumulator {
    fn touch(&mut self, app: &str, ts: &str) {
        if self.app_name.is_empty() && !app.is_empty() {
            self.app_name = app.to_string();
        }
        if ts > self.last_seen.as_str() {
            self.last_seen = ts.to_string();
        }
    }

    fn record_term(&mut self, raw: &str, weight: f64) {
        let trimmed = raw.trim().trim_matches(|c: char| {
            matches!(
                c,
                '.' | ',' | '!' | '?' | ';' | ':' | '"' | '\'' | '(' | ')' | '[' | ']' | '`'
            )
        });
        if trimmed.len() < 2 || trimmed.len() > 36 || !is_safe_auto_pipeline_term(trimmed) {
            return;
        }
        if is_profile_noise_token(trimmed) {
            return;
        }
        let lower = trimmed.to_ascii_lowercase();
        let upper_count = trimmed.chars().filter(|c| c.is_ascii_uppercase()).count();
        let entry = self
            .term_scores
            .entry(lower)
            .or_insert_with(|| (0.0, trimmed.to_string(), upper_count));
        entry.0 += weight;
        // Prefer richer capitalization (e.g. `"Bugle"` over `"bugle"`, `"GitLab"` over `"Gitlab"`),
        // or structural punctuation when uppercase counts tie.
        if upper_count > entry.2
            || (upper_count == entry.2
                && is_structural_tech_identifier(trimmed)
                && !is_structural_tech_identifier(&entry.1))
        {
            entry.1 = trimmed.to_string();
            entry.2 = upper_count;
        }
    }
}

#[derive(Default)]
struct AppAccumulator {
    event_count: usize,
    utterance_count: usize,
    call_utterances: usize,
    dictation_utterances: usize,
}

fn is_profile_noise_token(tok: &str) -> bool {
    let lower = tok.to_ascii_lowercase();
    if lower.starts_with("http")
        || lower.starts_with("www.")
        || lower.ends_with(".com")
        || lower.ends_with(".org")
        || lower.ends_with(".net")
        || lower.ends_with(".io")
        || lower.contains("...")
        || lower.chars().all(|c| c.is_ascii_digit() || c == '-' || c == '.' || c == ':')
    {
        return true;
    }
    matches!(
        lower.as_str(),
        "mm-hmm"
            | "uh-huh"
            | "uh-uh"
            | "um-hmm"
            | "yeah"
            | "okay"
            | "alright"
            | "gonna"
            | "wanna"
            | "kinda"
            | "sorta"
            | "doesn't"
            | "don't"
            | "didn't"
            | "isn't"
            | "aren't"
            | "can't"
            | "won't"
            | "wouldn't"
            | "shouldn't"
            | "couldn't"
            | "that's"
            | "there's"
            | "what's"
            | "let's"
            | "i'm"
            | "we're"
            | "you're"
            | "they're"
            | "it's"
            | "i've"
            | "we've"
            | "you've"
            | "i'll"
            | "we'll"
            | "main"
            | "master"
            | "untitled"
            | "new"
            | "tab"
            | "window"
            | "activity"
            | "channel"
            | "calendar"
            | "youtube"
            | "google"
            | "messenger"
            | "linkedin"
            | "reddit"
            | "amazon"
            | "gmail"
            | "chrome"
            | "zoom"
            | "slack"
            | "safari"
            | "finder"
            | "settings"
    )
}

fn recency_weight(ts_str: &str, now: DateTime<Utc>) -> f64 {
    let Ok(parsed) = DateTime::parse_from_rfc3339(ts_str) else {
        return 1.0;
    };
    let age_days = (now - parsed.with_timezone(&Utc)).num_hours().max(0) as f64 / 24.0;
    // Smooth 30-day half-life decay so recent work naturally leads while finished projects fade.
    0.5_f64.powf(age_days / 30.0)
}

/// Extracts a normalized workspace/project slug from an app context label or URL:
/// - `"computer-hud / main · Debugging"` -> `Some("computer-hud")`
/// - `"decision-models-research / periodic_ci"` -> `Some("decision-models-research")`
/// - `"https://github.com/H-Huang/computer-hud/pulls"` -> `Some("computer-hud")`
pub fn extract_project_key(context_label: Option<&str>, url: Option<&str>) -> Option<String> {
    if let Some(ctx) = context_label.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some((left, _)) = ctx.split_once(" / ") {
            let candidate = left.trim();
            if is_valid_project_slug(candidate) {
                return Some(candidate.to_string());
            }
        }
        // Fallback for `owner/repo` in titles without spaces around `/`
        if let Some(repo) = extract_github_like_repo(ctx) {
            return Some(repo);
        }
    }
    if let Some(u) = url.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(repo) = extract_url_repo(u) {
            return Some(repo);
        }
    }
    None
}

fn is_valid_project_slug(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.len() < 2 || trimmed.len() > 64 {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "new tab"
            | "untitled"
            | "google"
            | "chrome"
            | "slack"
            | "zoom"
            | "orca"
            | "finder"
            | "system settings"
            | "settings"
            | "activity"
            | "bots"
            | "home"
            | "inbox"
    ) {
        return false;
    }
    trimmed.chars().any(|c| c.is_ascii_alphabetic())
}

fn extract_url_repo(url: &str) -> Option<String> {
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))?;
    let mut parts = rest.split('/');
    let host = parts.next()?.to_ascii_lowercase();
    if !matches!(host.as_str(), "github.com" | "gitlab.com" | "bitbucket.org") {
        return None;
    }
    let _owner = parts.next()?;
    let repo = parts
        .next()?
        .split(['?', '#'])
        .next()?
        .trim_end_matches(".git");
    if is_valid_project_slug(repo) {
        Some(repo.to_string())
    } else {
        None
    }
}

fn extract_github_like_repo(text: &str) -> Option<String> {
    for tok in text.split_whitespace() {
        let cleaned = tok.trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | ',' | '.'));
        let Some((owner, repo)) = cleaned.split_once('/') else {
            continue;
        };
        if owner.len() >= 2
            && repo.len() >= 2
            && !owner.contains(':')
            && !repo.contains('/')
            && owner
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
            && repo
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
            && is_valid_project_slug(repo)
        {
            return Some(repo.to_string());
        }
    }
    None
}

fn extract_url_host(url: &str) -> Option<String> {
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))?;
    let host = rest.split('/').next()?.split(':').next()?;
    let lower = host.trim_start_matches("www.").to_ascii_lowercase();
    if lower.is_empty() {
        None
    } else {
        Some(lower)
    }
}

fn score_app_and_context_domains(
    domains: &mut HashMap<DomainPackId, DomainAccumulator>,
    app: &str,
    title: &str,
    url: &str,
    weight: f64,
) {
    let app_l = app.to_ascii_lowercase();
    let title_l = title.to_ascii_lowercase();

    if matches!(
        app_l.as_str(),
        "orca"
            | "cursor"
            | "code"
            | "visual studio code"
            | "vscode"
            | "windsurf"
            | "zed"
            | "xcode"
            | "terminal"
            | "iterm2"
            | "warp"
            | "ghostty"
            | "alacritty"
            | "antigravity"
            | "claude"
            | "wmux"
    ) {
        domains
            .entry(DomainPackId::SoftwareEngineering)
            .or_default()
            .add(weight * 1.4, app);
    }

    if matches!(
        app_l.as_str(),
        "figma" | "notion" | "linear" | "obsidian" | "pages" | "microsoft word"
    ) {
        domains
            .entry(DomainPackId::ProductWriting)
            .or_default()
            .add(weight * 1.4, app);
    }

    if let Some(host) = extract_url_host(url) {
        if matches!(
            host.as_str(),
            "github.com"
                | "gitlab.com"
                | "stackoverflow.com"
                | "docs.rs"
                | "crates.io"
                | "npmjs.com"
                | "vercel.com"
                | "localhost"
                | "127.0.0.1"
        ) {
            domains
                .entry(DomainPackId::SoftwareEngineering)
                .or_default()
                .add(weight * 2.0, &host);
        }
        if matches!(
            host.as_str(),
            "alphaxiv.org"
                | "arxiv.org"
                | "huggingface.co"
                | "wandb.ai"
                | "pytorch.org"
                | "openai.com"
                | "anthropic.com"
                | "claude.ai"
                | "chatgpt.com"
        ) {
            domains
                .entry(DomainPackId::MlAiResearch)
                .or_default()
                .add(weight * 2.4, &host);
        }
        if matches!(
            host.as_str(),
            "linear.app" | "figma.com" | "notion.so" | "docs.google.com" | "atlassian.net"
        ) {
            domains
                .entry(DomainPackId::ProductWriting)
                .or_default()
                .add(weight * 2.0, &host);
        }
        if matches!(
            host.as_str(),
            "looker.com"
                | "tableau.com"
                | "app.snowflake.com"
                | "console.cloud.google.com"
                | "hex.tech"
        ) {
            domains
                .entry(DomainPackId::DataAnalytics)
                .or_default()
                .add(weight * 2.2, &host);
        }
    }

    // High-signal title / branch indicators
    for &(needle, domain, label) in &[
        ("pytorch", DomainPackId::MlAiResearch, "PyTorch"),
        ("torchtitan", DomainPackId::MlAiResearch, "TorchTitan"),
        ("ablation", DomainPackId::MlAiResearch, "ablations"),
        ("alphaxiv", DomainPackId::MlAiResearch, "alphaXiv"),
        ("weight-space", DomainPackId::MlAiResearch, "ML research"),
        ("reinforcement", DomainPackId::MlAiResearch, "RL training"),
        ("decision-models", DomainPackId::MlAiResearch, "decision-models"),
        ("fine-tuning", DomainPackId::MlAiResearch, "fine-tuning"),
        ("lora", DomainPackId::MlAiResearch, "LoRA"),
        ("gpu", DomainPackId::MlAiResearch, "GPUs"),
        ("pull request", DomainPackId::SoftwareEngineering, "pull requests"),
        ("wolf-prs", DomainPackId::SoftwareEngineering, "PR reviews"),
        ("codebase", DomainPackId::SoftwareEngineering, "codebase"),
        ("periodic_ci", DomainPackId::SoftwareEngineering, "CI"),
        ("worktree", DomainPackId::SoftwareEngineering, "worktree"),
        ("roadmap", DomainPackId::ProductWriting, "roadmap"),
        ("figma", DomainPackId::ProductWriting, "Figma"),
        ("bigquery", DomainPackId::DataAnalytics, "BigQuery"),
        ("snowflake", DomainPackId::DataAnalytics, "Snowflake"),
        ("looker", DomainPackId::DataAnalytics, "Looker"),
        ("dashboard", DomainPackId::DataAnalytics, "dashboards"),
    ] {
        if title_l.contains(needle) {
            domains
                .entry(domain)
                .or_default()
                .add(weight * 1.8, label);
        }
    }
}

fn score_spoken_domains(
    domains: &mut HashMap<DomainPackId, DomainAccumulator>,
    text: &str,
    weight: f64,
) {
    let mut seen_this_utt: HashSet<(DomainPackId, &'static str)> = HashSet::new();
    for raw in text.split_whitespace() {
        let lower = raw
            .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '.')
            .to_ascii_lowercase();
        if lower.len() < 2 {
            continue;
        }
        let hit: Option<(DomainPackId, &'static str)> = match lower.as_str() {
            "commit" | "commits" | "push" | "merge" | "branch" | "repo" | "worktree"
            | "worktrees" | "pr" | "prs" | "ci" | "mcp" | "api" | "apis" | "ui" | "rust"
            | "typescript" | "clippy" | "refactor" | "debug" | "debugging" | "codebase"
            | "agents.md" | "github" | "gitlab" => {
                Some((DomainPackId::SoftwareEngineering, "code & git speech"))
            }
            "gpu" | "gpus" | "pytorch" | "ablation" | "ablations" | "lora" | "fine-tuning"
            | "quantization" | "onnx" | "coreml" | "llm" | "llms" | "model" | "models"
            | "qwen" | "claude" | "openai" | "anthropic" | "antigravity" | "voiceprint"
            | "inference" | "pre-training" => {
                Some((DomainPackId::MlAiResearch, "ML & model speech"))
            }
            "prd" | "okr" | "okrs" | "kpi" | "kpis" | "roadmap" | "milestone" | "stakeholder"
            | "figma" | "notion" | "linear" => {
                Some((DomainPackId::ProductWriting, "product & docs speech"))
            }
            "sql" | "bigquery" | "snowflake" | "databricks" | "looker" | "tableau" | "dbt"
            | "parquet" | "warehouse" | "funnel" | "cohort" => {
                Some((DomainPackId::DataAnalytics, "analytics speech"))
            }
            _ => None,
        };
        if let Some((domain, label)) = hit {
            if seen_this_utt.insert((domain, label)) {
                domains
                    .entry(domain)
                    .or_default()
                    .add(weight * 1.2, label);
            }
        }
    }
}

fn classify_app_primary_mode(app_name: &str, acc: &AppAccumulator) -> String {
    let lower = app_name.to_ascii_lowercase();
    if acc.call_utterances > acc.dictation_utterances && acc.call_utterances >= 3 {
        return "Calls & Meetings".to_string();
    }
    if matches!(
        lower.as_str(),
        "zoom" | "zoom.us" | "facetime" | "microsoft teams" | "webex"
    ) {
        return "Calls & Meetings".to_string();
    }
    if matches!(
        lower.as_str(),
        "orca"
            | "cursor"
            | "code"
            | "visual studio code"
            | "vscode"
            | "windsurf"
            | "zed"
            | "xcode"
            | "terminal"
            | "iterm2"
            | "warp"
            | "antigravity"
            | "claude"
            | "wmux"
    ) {
        return "AI & Coding".to_string();
    }
    if matches!(
        lower.as_str(),
        "slack" | "discord" | "messages" | "whatsapp" | "telegram" | "signal"
    ) {
        return "Messaging".to_string();
    }
    if matches!(
        lower.as_str(),
        "google chrome" | "safari" | "arc" | "firefox" | "brave browser" | "edge"
    ) {
        return "Browsing & Research".to_string();
    }
    if acc.dictation_utterances >= 5 {
        return "Voice Dictation".to_string();
    }
    "General".to_string()
}

fn read_tail_lines(path: &Path, max_bytes: u64) -> Vec<String> {
    let Ok(mut file) = File::open(path) else {
        return Vec::new();
    };
    let Ok(meta) = file.metadata() else {
        return Vec::new();
    };
    let len = meta.len();
    let skip_first_partial = len > max_bytes;
    if skip_first_partial {
        let _ = file.seek(SeekFrom::Start(len - max_bytes));
    }
    let mut raw = Vec::new();
    if file.read_to_end(&mut raw).is_err() {
        return Vec::new();
    }
    let slice = if skip_first_partial {
        match raw.iter().position(|&b| b == b'\n') {
            Some(pos) => &raw[pos + 1..],
            None => return Vec::new(),
        }
    } else {
        &raw[..]
    };
    let text = String::from_utf8_lossy(slice);
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(ToString::to_string)
        .collect()
}

fn list_recent_dev_recorder_jsonl(dev_recorder_dir: &Path, max_files: usize) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dev_recorder_dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension().and_then(|e| e.to_str()) == Some("jsonl")
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.len() >= 10 && n.as_bytes()[0].is_ascii_digit())
        })
        .collect();
    paths.sort();
    if paths.len() > max_files {
        paths.drain(0..(paths.len() - max_files));
    }
    paths
}

fn extract_candidate_terms_from_text(text: &str) -> Vec<&str> {
    text.split(|c: char| {
        c.is_whitespace() || matches!(c, '/' | ',' | ';' | ':' | '(' | ')' | '[' | ']' | '"' | '|')
    })
    .filter(|t| t.len() >= 2 && t.len() <= 36)
    .collect()
}

/// Computes an [`AdaptiveUserProfile`] purely from local Bugle data files under `data_root`,
/// preserving any existing user `overrides`.
pub fn compute_adaptive_profile(
    data_root: &Path,
    overrides: UserProfileOverrides,
    now: DateTime<Utc>,
) -> AdaptiveUserProfile {
    let mut domain_acc: HashMap<DomainPackId, DomainAccumulator> = HashMap::new();
    let mut project_acc: HashMap<String, ProjectAccumulator> = HashMap::new();
    let mut app_acc: HashMap<String, AppAccumulator> = HashMap::new();

    let mut analyzed_activities: usize = 0;
    let mut analyzed_utterances: usize = 0;
    let mut analyzed_flags: usize = 0;

    // 1. Scan `activity-log.jsonl` tail for app mix, URL domains, window titles, and active projects.
    let activity_path = data_root.join("activity-log.jsonl");
    for line in read_tail_lines(&activity_path, MAX_ACTIVITY_SCAN_BYTES) {
        let Ok(val) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        analyzed_activities += 1;
        let ts = val.get("timestamp").and_then(Value::as_str).unwrap_or("");
        let w = recency_weight(ts, now);

        let app = val
            .get("appName")
            .or_else(|| val.get("app"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let title = val
            .get("windowTitle")
            .or_else(|| val.get("title"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let context_label = val
            .get("contextLabel")
            .or_else(|| val.get("subtitle"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let url = val.get("url").and_then(Value::as_str).unwrap_or("");

        if !app.is_empty() {
            app_acc.entry(app.to_string()).or_default().event_count += 1;
        }

        let combined_title = if context_label.is_empty() {
            title.to_string()
        } else {
            format!("{title} {context_label}")
        };
        score_app_and_context_domains(&mut domain_acc, app, &combined_title, url, w);

        if let Some(proj) = extract_project_key(
            if context_label.is_empty() {
                Some(title)
            } else {
                Some(context_label)
            },
            if url.is_empty() { None } else { Some(url) },
        ) {
            let p = project_acc.entry(proj).or_default();
            p.activity_count += 1;
            p.touch(app, ts);
            // Mine structural identifiers from window/branch context (e.g. `torchtitan_bump`,
            // `b300-opt-ablations`, `Auto-Submission`) at lower weight than spoken words.
            for tok in extract_candidate_terms_from_text(&combined_title) {
                if is_structural_tech_identifier(tok) {
                    p.record_term(tok, w * 0.35);
                }
            }
        }
    }

    // 2. Scan recent `dev-recorder/YYYY-MM-DD.jsonl` files for spoken utterances, cadence, and flags.
    let mut dictation_samples: usize = 0;
    let mut total_words: usize = 0;
    let mut total_audio_secs: f64 = 0.0;
    let mut wpm_words: usize = 0;
    let mut wpm_audio_secs: f64 = 0.0;
    let mut auto_submit_count: usize = 0;
    let mut idle_standby_count: usize = 0;
    let mut too_fast_flags: usize = 0;
    let mut missed_submit_flags: usize = 0;

    let dev_recorder_dir = data_root.join("dev-recorder");
    for path in list_recent_dev_recorder_jsonl(&dev_recorder_dir, MAX_DEV_RECORDER_DAYS) {
        let Ok(file) = File::open(&path) else {
            continue;
        };
        for line in BufReader::new(file).lines().map_while(Result::ok) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            let kind = val.get("kind").and_then(Value::as_str).unwrap_or("");
            let ts = val.get("ts").and_then(Value::as_str).unwrap_or("");
            let w = recency_weight(ts, now);

            if kind == "utterance" {
                analyzed_utterances += 1;
                let source = val.get("source").and_then(Value::as_str).unwrap_or("");
                let app_full = val.get("app").and_then(Value::as_str).unwrap_or("");
                let (app_name, ctx_opt) = match app_full.split_once(" · ") {
                    Some((a, c)) => (a.trim(), Some(c.trim())),
                    None => (app_full.trim(), None),
                };
                let text = val
                    .get("finalText")
                    .or_else(|| val.get("typedText"))
                    .or_else(|| val.get("rawTranscript"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let audio_secs = val
                    .get("audioSecs")
                    .and_then(Value::as_f64)
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .unwrap_or(0.0);

                if !app_name.is_empty() {
                    let entry = app_acc.entry(app_name.to_string()).or_default();
                    entry.utterance_count += 1;
                    if source.starts_with("call_") {
                        entry.call_utterances += 1;
                    } else {
                        entry.dictation_utterances += 1;
                    }
                }

                score_app_and_context_domains(
                    &mut domain_acc,
                    app_name,
                    ctx_opt.unwrap_or(""),
                    "",
                    w * 1.5,
                );
                score_spoken_domains(&mut domain_acc, text, w);

                if let Some(proj) = extract_project_key(ctx_opt, None) {
                    let p = project_acc.entry(proj).or_default();
                    p.utterance_count += 1;
                    p.touch(app_name, ts);
                    for tok in extract_candidate_terms_from_text(text) {
                        let weight_tok = if is_structural_tech_identifier(tok) {
                            w * 2.2
                        } else {
                            w * 1.0
                        };
                        p.record_term(tok, weight_tok);
                    }
                }

                // Cadence metrics strictly track personal dictation (never Zoom/call VAD).
                let is_personal_dictation = source.starts_with("live_dictation")
                    || source == "always_on_idle_standby"
                    || source == "push_to_talk"
                    || source == "prompt_bar_dictation";
                if is_personal_dictation {
                    let wc = text.split_whitespace().count();
                    if wc > 0 {
                        dictation_samples += 1;
                        total_words += wc;
                        total_audio_secs += audio_secs;
                        if (1.0..=60.0).contains(&audio_secs) {
                            wpm_words += wc;
                            wpm_audio_secs += audio_secs;
                        }
                        if source == "live_dictation_auto_submit"
                            || source == "live_dictation_switch"
                        {
                            auto_submit_count += 1;
                        } else if source == "always_on_idle_standby" {
                            idle_standby_count += 1;
                        }
                    }
                }
            } else if kind == "flag" {
                analyzed_flags += 1;
                let note = val
                    .get("note")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if is_too_fast_flag_note(&note) {
                    too_fast_flags += 1;
                }
                if is_missed_submit_flag_note(&note) {
                    missed_submit_flags += 1;
                }
            }
        }
    }

    // 3. Finalize inferred domains with normalized confidence and user pin/mute overrides.
    let total_domain_score: f64 = domain_acc.values().map(|d| d.score).sum();
    let max_domain_score: f64 = domain_acc
        .values()
        .map(|d| d.score)
        .fold(0.0_f64, f64::max);

    let mut domains: Vec<InferredDomainProfile> = ALL_SPECIALIZED_DOMAINS
        .iter()
        .map(|&id| {
            let acc = domain_acc.get(&id);
            let raw_score = acc.map(|a| a.score).unwrap_or(0.0);
            let confidence = if max_domain_score > 0.0 && total_domain_score >= 5.0 {
                // Blend share-of-max (lets dual-domain users like SWE + ML both score high)
                // with absolute evidence saturation so 1-2 stray events never trigger a pack.
                let relative = (raw_score / max_domain_score).clamp(0.0, 1.0);
                let saturation = (raw_score / 25.0).clamp(0.0, 1.0);
                ((relative * 0.75 + saturation * 0.25) * saturation.sqrt()).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            let muted = overrides.muted_domains.contains(&id);
            let pinned = overrides.pinned_domains.contains(&id);
            let active = pinned || (!muted && confidence >= 0.25);
            InferredDomainProfile {
                id,
                label: domain_pack_label(id).to_string(),
                confidence: (confidence * 100.0).round() / 100.0,
                evidence: acc.map(|a| a.top_evidence(4)).unwrap_or_default(),
                active,
                muted,
                pinned,
            }
        })
        .collect();
    domains.sort_by(|a, b| {
        b.active
            .cmp(&a.active)
            .then_with(|| {
                b.confidence
                    .partial_cmp(&a.confidence)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.label.cmp(&b.label))
    });

    // 4. Finalize per-project profiles (top projects with scoped, non-common vocabulary).
    let mut projects: Vec<WorkspaceProjectProfile> = project_acc
        .into_iter()
        .filter(|(_, acc)| acc.utterance_count > 0 || acc.activity_count >= 5)
        .map(|(project, acc)| {
            let mut ranked_terms: Vec<(f64, String)> = acc
                .term_scores
                .into_values()
                .filter(|(score, term, _)| {
                    *score >= 1.8 || (is_structural_tech_identifier(term) && *score >= 1.0)
                })
                .map(|(score, term, _)| (score, term))
                .collect();
            ranked_terms.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.1.cmp(&b.1))
            });
            let top_terms: Vec<String> = ranked_terms
                .into_iter()
                .take(MAX_TERMS_PER_PROJECT)
                .map(|(_, t)| t)
                .collect();
            WorkspaceProjectProfile {
                project,
                app_name: acc.app_name,
                utterance_count: acc.utterance_count,
                activity_count: acc.activity_count,
                top_terms,
                last_seen: acc.last_seen,
            }
        })
        .collect();
    projects.sort_by(|a, b| {
        (b.utterance_count * 10 + b.activity_count)
            .cmp(&(a.utterance_count * 10 + a.activity_count))
            .then_with(|| a.project.cmp(&b.project))
    });
    projects.truncate(MAX_PROJECTS_IN_PROFILE);

    // 5. Finalize app workflow habits.
    let mut apps: Vec<AppWorkflowProfile> = app_acc
        .into_iter()
        .filter(|(name, acc)| {
            !name.is_empty()
                && !name.to_ascii_lowercase().contains("computer hud")
                && !name.eq_ignore_ascii_case("bugle")
                && (acc.event_count >= 5 || acc.utterance_count >= 2)
        })
        .map(|(app_name, acc)| {
            let primary_mode = classify_app_primary_mode(&app_name, &acc);
            AppWorkflowProfile {
                app_name,
                event_count: acc.event_count,
                utterance_count: acc.utterance_count,
                primary_mode,
            }
        })
        .collect();
    apps.sort_by(|a, b| {
        (b.utterance_count * 5 + b.event_count)
            .cmp(&(a.utterance_count * 5 + a.event_count))
            .then_with(|| a.app_name.cmp(&b.app_name))
    });
    apps.truncate(MAX_APPS_IN_PROFILE);

    // 6. Finalize speech cadence & conservative Smart Turn timing bias.
    let cadence = compute_speech_cadence(
        dictation_samples,
        total_words,
        total_audio_secs,
        wpm_words,
        wpm_audio_secs,
        auto_submit_count,
        idle_standby_count,
        analyzed_flags,
        too_fast_flags,
        missed_submit_flags,
    );

    AdaptiveUserProfile {
        version: ADAPTIVE_PROFILE_SCHEMA_VERSION,
        generated_at: now.to_rfc3339(),
        analyzed_utterances,
        analyzed_activities,
        analyzed_flags,
        domains,
        projects,
        apps,
        cadence,
        overrides,
    }
}

/// Returns `true` when `note_lower` starts with a `[tag1, tag2]` prefix produced by
/// `format_feedback_note` containing `expected`.
fn flag_note_has_tag(note_lower: &str, expected: &str) -> bool {
    let Some(rest) = note_lower.trim_start().strip_prefix('[') else {
        return false;
    };
    let Some(end) = rest.find(']') else {
        return false;
    };
    rest[..end].split(',').any(|tag| tag.trim() == expected)
}

fn is_too_fast_flag_note(note_lower: &str) -> bool {
    flag_note_has_tag(note_lower, "too_fast")
        || note_lower.contains("too fast")
        || note_lower.contains("cut off")
}

fn is_missed_submit_flag_note(note_lower: &str) -> bool {
    flag_note_has_tag(note_lower, "didnt_submit")
        || flag_note_has_tag(note_lower, "didnt_send")
        || flag_note_has_tag(note_lower, "slow_submit")
        || note_lower.contains("didnt send")
        || note_lower.contains("didn't send")
        || note_lower.contains("did not send")
        || note_lower.contains("did not auto send")
        || note_lower.contains("didn't auto send")
        || note_lower.contains("smart turn")
}

#[allow(clippy::too_many_arguments)]
fn compute_speech_cadence(
    sample_count: usize,
    total_words: usize,
    total_audio_secs: f64,
    wpm_words: usize,
    wpm_audio_secs: f64,
    auto_submit_count: usize,
    idle_standby_count: usize,
    analyzed_flags: usize,
    too_fast_flags: usize,
    missed_submit_flags: usize,
) -> SpeechCadenceProfile {
    if sample_count == 0 {
        return SpeechCadenceProfile::default();
    }
    let samples_f = sample_count as f64;
    let avg_words = (total_words as f64 / samples_f) as f32;
    let avg_audio = (total_audio_secs / samples_f) as f32;
    let estimated_wpm = if wpm_audio_secs >= 5.0 {
        ((wpm_words as f64 / wpm_audio_secs) * 60.0).clamp(40.0, 260.0) as f32
    } else {
        0.0
    };
    let auto_submit_rate = (auto_submit_count as f64 / samples_f).clamp(0.0, 1.0) as f32;
    let idle_standby_rate = (idle_standby_count as f64 / samples_f).clamp(0.0, 1.0) as f32;
    let flag_rate = (analyzed_flags as f64 / samples_f).clamp(0.0, 1.0) as f32;

    if sample_count < MIN_CADENCE_SAMPLES {
        return SpeechCadenceProfile {
            sample_count,
            avg_words_per_utterance: (avg_words * 10.0).round() / 10.0,
            avg_audio_secs: (avg_audio * 10.0).round() / 10.0,
            estimated_wpm: estimated_wpm.round(),
            auto_submit_rate: (auto_submit_rate * 1000.0).round() / 1000.0,
            idle_standby_rate: (idle_standby_rate * 1000.0).round() / 1000.0,
            flag_rate: (flag_rate * 1000.0).round() / 1000.0,
            style_label: "Calibrating".to_string(),
            countdown_bias_ms: 0,
        };
    }

    let mut bias: i64 = 0;
    if avg_audio >= 9.0 || avg_words >= 24.0 {
        bias += 150;
    } else if avg_audio <= 4.5 && avg_words <= 10.0 {
        bias -= 100;
    }
    if too_fast_flags > missed_submit_flags {
        bias += 200;
    } else if missed_submit_flags >= too_fast_flags.saturating_add(2)
        || (idle_standby_rate >= 0.16 && too_fast_flags == 0)
    {
        bias -= 100;
    }
    bias = bias.clamp(MIN_COUNTDOWN_BIAS_MS, MAX_COUNTDOWN_BIAS_MS);

    let style_label = if bias >= 150 {
        "Thoughtful"
    } else if bias <= -100 {
        "Brisk"
    } else {
        "Balanced"
    };

    SpeechCadenceProfile {
        sample_count,
        avg_words_per_utterance: (avg_words * 10.0).round() / 10.0,
        avg_audio_secs: (avg_audio * 10.0).round() / 10.0,
        estimated_wpm: estimated_wpm.round(),
        auto_submit_rate: (auto_submit_rate * 1000.0).round() / 1000.0,
        idle_standby_rate: (idle_standby_rate * 1000.0).round() / 1000.0,
        flag_rate: (flag_rate * 1000.0).round() / 1000.0,
        style_label: style_label.to_string(),
        countdown_bias_ms: bias,
    }
}

/// Computes the active adaptive vocabulary terms for the current focused window/workspace:
/// 1. Active workspace/project scoped terms (matching `context_label` or `url`)
/// 2. Terms from all active (unmuted / pinned) inferred domain packs
///
/// Filtered against `overrides.muted_terms` and deduplicated case-insensitively.
pub fn resolve_active_profile_vocabulary(
    profile: &AdaptiveUserProfile,
    _app_name: Option<&str>,
    context_label: Option<&str>,
    url: Option<&str>,
) -> Vec<String> {
    if !profile.overrides.enabled {
        return Vec::new();
    }
    let muted: HashSet<String> = profile
        .overrides
        .muted_terms
        .iter()
        .map(|t| t.trim().to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();

    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push_term = |term: &str| {
        let trimmed = term.trim();
        if trimmed.len() < 2 || !is_safe_auto_pipeline_term(trimmed) {
            return;
        }
        let lower = trimmed.to_ascii_lowercase();
        if muted.contains(&lower) || !seen.insert(lower) {
            return;
        }
        out.push(trimmed.to_string());
    };

    // 1. Project-scoped vocabulary matching the currently focused repo/workspace.
    if let Some(active_proj) = extract_project_key(context_label, url) {
        if let Some(proj) = profile
            .projects
            .iter()
            .find(|p| p.project.eq_ignore_ascii_case(&active_proj))
        {
            for term in &proj.top_terms {
                push_term(term);
            }
        }
    }

    // 2. Active inferred/pinned domain pack terms.
    for domain in &profile.domains {
        if !domain.active || domain.muted {
            continue;
        }
        for &term in domain_pack_vocabulary(domain.id) {
            push_term(term);
        }
    }

    out
}

fn write_atomic_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_file_name(format!(
        ".{}.tmp-{}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("profile"),
        Uuid::new_v4()
    ));
    let res = (|| -> std::io::Result<()> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        #[cfg(windows)]
        if path.exists() {
            let _ = fs::remove_file(path);
        }
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

/// Thread-safe local store for `<data_root>/user-profile.json`.
pub struct UserProfileStore {
    data_root: PathBuf,
    io_lock: Mutex<()>,
    cache: Mutex<AdaptiveUserProfile>,
}

impl UserProfileStore {
    pub fn new(data_root: PathBuf) -> Self {
        let path = data_root.join("user-profile.json");
        let loaded = fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str::<AdaptiveUserProfile>(&s).ok())
            .unwrap_or_default();
        Self {
            data_root,
            io_lock: Mutex::new(()),
            cache: Mutex::new(loaded),
        }
    }

    pub fn profile_path(&self) -> PathBuf {
        self.data_root.join("user-profile.json")
    }

    pub fn profile(&self) -> AdaptiveUserProfile {
        self.cache.lock().clone()
    }

    /// Returns `true` when no profile has been generated yet or the cached snapshot is older than
    /// `max_age_secs`.
    pub fn is_stale(&self, max_age_secs: i64) -> bool {
        let guard = self.cache.lock();
        if guard.generated_at.is_empty() {
            return true;
        }
        let Ok(ts) = DateTime::parse_from_rfc3339(&guard.generated_at) else {
            return true;
        };
        (Utc::now() - ts.with_timezone(&Utc)).num_seconds() >= max_age_secs
    }

    /// Recomputes the profile from local logs while preserving user overrides, and persists it
    /// atomically to `user-profile.json`.
    pub fn refresh_from_disk(&self) -> AdaptiveUserProfile {
        let _io = self.io_lock.lock();
        let overrides = self.cache.lock().overrides.clone();
        let next = compute_adaptive_profile(&self.data_root, overrides, Utc::now());
        if let Ok(bytes) = serde_json::to_vec_pretty(&next) {
            let _ = write_atomic_private(&self.profile_path(), &bytes);
        }
        *self.cache.lock() = next.clone();
        next
    }

    /// Applies updated user overrides (enabled toggle, domain pins/mutes, muted terms) immediately
    /// without re-scanning logs, and persists `user-profile.json`.
    pub fn update_overrides(&self, overrides: UserProfileOverrides) -> AdaptiveUserProfile {
        let _io = self.io_lock.lock();
        let mut guard = self.cache.lock();
        guard.overrides = overrides.clone();
        for d in &mut guard.domains {
            d.muted = overrides.muted_domains.contains(&d.id);
            d.pinned = overrides.pinned_domains.contains(&d.id);
            d.active = d.pinned || (!d.muted && d.confidence >= 0.25);
        }
        guard.domains.sort_by(|a, b| {
            b.active
                .cmp(&a.active)
                .then_with(|| {
                    b.confidence
                        .partial_cmp(&a.confidence)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.label.cmp(&b.label))
        });
        let updated = guard.clone();
        drop(guard);
        if let Ok(bytes) = serde_json::to_vec_pretty(&updated) {
            let _ = write_atomic_private(&self.profile_path(), &bytes);
        }
        updated
    }

    /// Clears user overrides and recomputes the profile fresh from disk.
    pub fn reset(&self) -> AdaptiveUserProfile {
        let _io = self.io_lock.lock();
        let next =
            compute_adaptive_profile(&self.data_root, UserProfileOverrides::default(), Utc::now());
        if let Ok(bytes) = serde_json::to_vec_pretty(&next) {
            let _ = write_atomic_private(&self.profile_path(), &bytes);
        }
        *self.cache.lock() = next.clone();
        next
    }

    pub fn active_vocabulary_for_context(
        &self,
        app_name: Option<&str>,
        context_label: Option<&str>,
        url: Option<&str>,
    ) -> Vec<String> {
        let guard = self.cache.lock();
        resolve_active_profile_vocabulary(&guard, app_name, context_label, url)
    }

    pub fn countdown_bias_ms(&self) -> i64 {
        let guard = self.cache.lock();
        if !guard.overrides.enabled {
            return 0;
        }
        guard
            .cadence
            .countdown_bias_ms
            .clamp(MIN_COUNTDOWN_BIAS_MS, MAX_COUNTDOWN_BIAS_MS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    fn temp_data_dir() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("bugle-profile-test-{}", Uuid::new_v4()));
        fs::create_dir_all(dir.join("dev-recorder")).unwrap();
        dir
    }

    #[test]
    fn infers_domains_projects_scoped_vocab_and_cadence_from_local_logs() {
        let dir = temp_data_dir();
        let now = Utc.with_ymd_and_hms(2026, 12, 28, 20, 0, 0).unwrap();

        // Write synthetic activity-log.jsonl covering two distinct repos & domains
        let mut act_lines = Vec::new();
        for i in 0..25 {
            act_lines.push(serde_json::json!({
                "timestamp": "2026-12-28T18:00:00Z",
                "appName": "Orca",
                "windowTitle": "● Orca",
                "contextLabel": format!("computer-hud / main · Auto-Submission #{i}"),
                "url": ""
            }));
        }
        for _ in 0..15 {
            act_lines.push(serde_json::json!({
                "timestamp": "2026-12-28T18:30:00Z",
                "appName": "Google Chrome",
                "windowTitle": "PyTorch Looped Weight-Space Reasoning | alphaXiv",
                "contextLabel": "",
                "url": "https://www.alphaxiv.org/abs/2601.12345"
            }));
            act_lines.push(serde_json::json!({
                "timestamp": "2026-12-28T18:45:00Z",
                "appName": "Orca",
                "windowTitle": "● Orca",
                "contextLabel": "decision-models-research / torchtitan_bump · ablations",
                "url": ""
            }));
        }
        let act_body = act_lines
            .into_iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(dir.join("activity-log.jsonl"), act_body).unwrap();

        // Write synthetic dev-recorder daily log (20 personal dictation utterances + 3 Zoom calls)
        let mut rec_lines = Vec::new();
        for i in 0..14 {
            rec_lines.push(serde_json::json!({
                "ts": "2026-12-28T19:00:00Z",
                "kind": "utterance",
                "source": "live_dictation_auto_submit",
                "app": "Orca · computer-hud / main · Debugging",
                "finalText": if i % 2 == 0 {
                    "Can we commit and push this Bugle worktree auto-next fix to GitHub?"
                } else {
                    "Check bugle auto-next and MCP server tests right now."
                },
                "audioSecs": 4.0
            }));
        }
        for _ in 0..6 {
            rec_lines.push(serde_json::json!({
                "ts": "2026-12-28T19:15:00Z",
                "kind": "utterance",
                "source": "always_on_idle_standby",
                "app": "Orca · decision-models-research / b300-opt-ablations",
                "finalText": "Check PyTorch GPUs and ablations on GitLab CI for this PR.",
                "audioSecs": 4.2
            }));
        }
        for _ in 0..3 {
            rec_lines.push(serde_json::json!({
                "ts": "2026-12-28T19:20:00Z",
                "kind": "utterance",
                "source": "call_mic_vad",
                "app": "Zoom",
                "finalText": "Let's discuss the model metrics with the team.",
                "audioSecs": 12.0
            }));
        }
        let rec_body = rec_lines
            .into_iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(dir.join("dev-recorder/2026-12-28.jsonl"), rec_body).unwrap();

        let profile = compute_adaptive_profile(&dir, UserProfileOverrides::default(), now);
        assert_eq!(profile.analyzed_activities, 55);
        assert_eq!(profile.analyzed_utterances, 23);

        // Both SoftwareEngineering and MlAiResearch should activate; ProductWriting should stay inactive.
        let swe = profile
            .domains
            .iter()
            .find(|d| d.id == DomainPackId::SoftwareEngineering)
            .unwrap();
        let ml = profile
            .domains
            .iter()
            .find(|d| d.id == DomainPackId::MlAiResearch)
            .unwrap();
        let prod = profile
            .domains
            .iter()
            .find(|d| d.id == DomainPackId::ProductWriting)
            .unwrap();
        assert!(swe.active, "expected SWE domain active: {swe:?}");
        assert!(ml.active, "expected ML domain active: {ml:?}");
        assert!(!prod.active, "ProductWriting must remain inactive: {prod:?}");

        // Projects should separate scoped terms cleanly (and promote capitalized `Bugle`).
        let hud_proj = profile
            .projects
            .iter()
            .find(|p| p.project == "computer-hud")
            .unwrap();
        assert!(
            hud_proj.top_terms.iter().any(|t| t == "Bugle"),
            "expected Bugle in computer-hud terms: {:?}",
            hud_proj.top_terms
        );
        assert!(
            hud_proj.top_terms.iter().any(|t| t == "auto-next"),
            "expected auto-next in computer-hud terms: {:?}",
            hud_proj.top_terms
        );

        let ml_proj = profile
            .projects
            .iter()
            .find(|p| p.project == "decision-models-research")
            .unwrap();
        assert!(
            ml_proj.top_terms.iter().any(|t| t == "torchtitan_bump" || t == "ablations"),
            "expected ML repo terms in decision-models-research: {:?}",
            ml_proj.top_terms
        );

        // Context-scoped vocabulary must boost `computer-hud` terms in `computer-hud`,
        // without leaking `torchtitan_bump` from `decision-models-research`.
        let hud_vocab = resolve_active_profile_vocabulary(
            &profile,
            Some("Orca"),
            Some("computer-hud / main · Debugging"),
            None,
        );
        assert!(hud_vocab.iter().any(|t| t == "Bugle"));
        assert!(hud_vocab.iter().any(|t| t == "auto-next"));
        assert!(!hud_vocab.iter().any(|t| t == "torchtitan_bump"));

        // Cadence: 20 personal dictation samples (Zoom excluded!), 30% idle_standby_rate -> Brisk (< 0ms bias)
        assert_eq!(profile.cadence.sample_count, 20);
        assert_eq!(profile.cadence.style_label, "Brisk");
        assert!(profile.cadence.countdown_bias_ms < 0);

        // Store persistence + mute override check
        let store = UserProfileStore::new(dir.clone());
        let saved = store.refresh_from_disk();
        assert!(dir.join("user-profile.json").exists());
        assert_eq!(saved.analyzed_utterances, 23);

        let updated = store.update_overrides(UserProfileOverrides {
            enabled: true,
            muted_domains: vec![DomainPackId::MlAiResearch],
            pinned_domains: Vec::new(),
            muted_terms: vec!["Bugle".to_string()],
        });
        assert!(!updated
            .domains
            .iter()
            .find(|d| d.id == DomainPackId::MlAiResearch)
            .unwrap()
            .active);
        let vocab_after_mute = store.active_vocabulary_for_context(
            Some("Orca"),
            Some("computer-hud / main"),
            None,
        );
        assert!(!vocab_after_mute.iter().any(|t| t == "Bugle"));
        assert!(!vocab_after_mute.iter().any(|t| t == "PyTorch"));

        // Disabling adaptive profile turns off both vocab injection and countdown bias.
        store.update_overrides(UserProfileOverrides {
            enabled: false,
            ..Default::default()
        });
        assert!(store
            .active_vocabulary_for_context(Some("Orca"), Some("computer-hud / main"), None)
            .is_empty());
        assert_eq!(store.countdown_bias_ms(), 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn non_technical_user_does_not_activate_software_or_ml_domain_packs() {
        let dir = temp_data_dir();
        let now = Utc.with_ymd_and_hms(2026, 12, 28, 20, 0, 0).unwrap();

        let mut act_lines = Vec::new();
        for _ in 0..30 {
            act_lines.push(serde_json::json!({
                "timestamp": "2026-12-28T18:00:00Z",
                "appName": "Notion",
                "windowTitle": "Q1 Product Roadmap & OKRs",
                "contextLabel": "",
                "url": "https://www.notion.so/roadmap"
            }));
            act_lines.push(serde_json::json!({
                "timestamp": "2026-12-28T18:10:00Z",
                "appName": "Figma",
                "windowTitle": "Landing Page Concepts",
                "contextLabel": "",
                "url": "https://www.figma.com/file/abc"
            }));
        }
        fs::write(
            dir.join("activity-log.jsonl"),
            act_lines
                .into_iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .unwrap();

        let profile = compute_adaptive_profile(&dir, UserProfileOverrides::default(), now);
        assert!(
            profile
                .domains
                .iter()
                .find(|d| d.id == DomainPackId::ProductWriting)
                .unwrap()
                .active
        );
        assert!(
            !profile
                .domains
                .iter()
                .find(|d| d.id == DomainPackId::SoftwareEngineering)
                .unwrap()
                .active
        );
        assert!(
            !profile
                .domains
                .iter()
                .find(|d| d.id == DomainPackId::MlAiResearch)
                .unwrap()
                .active
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_tail_lines_survives_seek_landing_mid_multibyte_utf8_character() {
        let dir = temp_data_dir();
        let path = dir.join("activity-log.jsonl");
        // Leading line contains multi-byte UTF-8 glyphs (`·` = 2 bytes, `●` = 3 bytes, `🚀` = 4 bytes)
        // followed by valid ASCII/UTF-8 tail lines.
        let line1 = "prefix ● 🚀 · multi-byte header line\n";
        let line2 = "{\"app\":\"Orca\",\"title\":\"Second line\"}\n";
        let line3 = "{\"app\":\"Chrome\",\"title\":\"Third line · OK\"}\n";
        let content = format!("{line1}{line2}{line3}");
        fs::write(&path, &content).unwrap();

        // Seek to every single byte offset inside line1 (guaranteed to split multi-byte UTF-8 sequences).
        let tail_len = (line2.len() + line3.len()) as u64;
        for extra in 2..(line1.len() as u64) {
            let max_bytes = tail_len + extra;
            let lines = read_tail_lines(&path, max_bytes);
            assert_eq!(
                lines,
                vec![line2.trim().to_string(), line3.trim().to_string()],
                "failed for max_bytes={max_bytes}"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn flag_note_tag_classification_handles_single_and_multi_tag_notes() {
        assert!(is_too_fast_flag_note("[too_fast]"));
        assert!(is_too_fast_flag_note("[too_fast, wrong_words] cut off mid-sentence"));
        assert!(!is_too_fast_flag_note("[didnt_submit, wrong_words]"));

        assert!(is_missed_submit_flag_note("[didnt_submit]"));
        assert!(is_missed_submit_flag_note("[didnt_submit, wrong_words]"));
        assert!(is_missed_submit_flag_note("[didnt_send]"));
        assert!(is_missed_submit_flag_note("[slow_submit, didnt_hear]"));
        assert!(is_missed_submit_flag_note("it did not send in the terminal"));
        assert!(!is_missed_submit_flag_note("[wrong_words] typo in command"));
    }
}
