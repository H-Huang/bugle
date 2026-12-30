//! In-app signed updater, release channel switcher (Stable / Beta / Nightly),
//! and GitHub Releases version picker / rollback support powered by `tauri-plugin-updater`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use parking_lot::RwLock;
use serde::Deserialize;
use shared_types::brand;
use shared_types::{
    AppReleaseInfo, UpdateChannel, UpdateCheckResult, UpdateProgressEvent, UpdaterSettings,
    UpdaterStatus,
};
use tauri::{AppHandle, Emitter, State, Url};
use tauri_plugin_updater::UpdaterExt;

use crate::{shutdown_cleanup, AppState};

pub const APP_UPDATE_PROGRESS_EVENT: &str = "app-update-progress";
pub const APP_UPDATE_AVAILABLE_EVENT: &str = "app-update-available";

const MAX_RELEASE_LIST: usize = 20;

#[derive(Default)]
pub struct UpdaterRuntime {
    pub installing: AtomicBool,
    pub restart_required: AtomicBool,
    pub pending_version: RwLock<Option<String>>,
    pub last_check: RwLock<Option<UpdateCheckResult>>,
}

impl UpdaterRuntime {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Extracts `"owner/repo"` from a GitHub repository URL like `https://github.com/H-Huang/bugle`.
pub fn extract_github_repo_slug(repo_url: &str) -> Option<String> {
    let trimmed = repo_url.trim().trim_end_matches('/').trim_end_matches(".git");
    let rest = trimmed
        .strip_prefix("https://github.com/")
        .or_else(|| trimmed.strip_prefix("http://github.com/"))?;
    let mut parts = rest.split('/');
    let owner = parts.next()?.trim();
    let repo = parts.next()?.trim();
    if owner.is_empty() || repo.is_empty() || parts.next().is_some() {
        return None;
    }
    Some(format!("{owner}/{repo}"))
}

pub fn default_repo_slug() -> String {
    extract_github_repo_slug(brand::REPO_URL)
        .unwrap_or_else(|| "H-Huang/bugle".to_string())
}

/// Validates a custom updater endpoint override. Release builds strictly require `https://`;
/// debug builds additionally permit `http://127.0.0.1` / `http://localhost` for local testing.
pub fn validate_custom_endpoint(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let parsed = Url::parse(trimmed).ok()?;
    match parsed.scheme() {
        "https" => Some(parsed.to_string()),
        #[cfg(debug_assertions)]
        "http" => {
            let host = parsed.host_str().unwrap_or("");
            if host == "127.0.0.1" || host == "localhost" {
                Some(parsed.to_string())
            } else {
                None
            }
        }
        _ => None,
    }
}

fn sanitize_https_url(raw: &str) -> Option<String> {
    let parsed = Url::parse(raw.trim()).ok()?;
    if parsed.scheme() == "https" {
        Some(parsed.to_string())
    } else {
        None
    }
}

/// Resolves the `latest.json` manifest URL for the selected release channel.
pub fn channel_manifest_url(
    repo_slug: &str,
    channel: UpdateChannel,
    custom_endpoint: Option<&str>,
) -> String {
    if let Some(valid) = custom_endpoint.and_then(validate_custom_endpoint) {
        return valid;
    }
    match channel {
        UpdateChannel::Stable => {
            format!("https://github.com/{repo_slug}/releases/latest/download/latest.json")
        }
        UpdateChannel::Beta => {
            format!("https://github.com/{repo_slug}/releases/download/beta/latest.json")
        }
        UpdateChannel::Nightly => {
            format!("https://github.com/{repo_slug}/releases/download/nightly/latest.json")
        }
    }
}

/// Validates a git release tag (preventing URL path traversal) and returns its `latest.json` URL.
pub fn release_tag_manifest_url(repo_slug: &str, tag: &str) -> Result<String, String> {
    let trimmed = tag.trim();
    if trimmed.is_empty()
        || trimmed.len() > 128
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains('?')
        || trimmed.contains('#')
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | '+'))
    {
        return Err(format!("invalid release tag: '{trimmed}'"));
    }
    Ok(format!(
        "https://github.com/{repo_slug}/releases/download/{trimmed}/latest.json"
    ))
}

/// Strips a leading `v`/`V` prefix from a release tag to obtain a normalized version string.
pub fn normalize_version(raw: &str) -> String {
    raw.trim()
        .strip_prefix('v')
        .or_else(|| raw.trim().strip_prefix('V'))
        .unwrap_or(raw.trim())
        .to_string()
}

/// Ensures that when a user explicitly selects a specific release tag (e.g. `v0.2.0`),
/// the manifest's announced version matches that requested tag (which `requireSignedVersion`
/// then cryptographically binds to the Ed25519 signature).
pub fn verify_requested_tag_matches_version(
    requested_tag: &str,
    announced_version: &str,
) -> Result<(), String> {
    let expected = normalize_version(requested_tag);
    let actual = normalize_version(announced_version);
    if expected.is_empty() || expected != actual {
        return Err(format!(
            "release manifest version mismatch: requested tag '{requested_tag}' (v{expected}) but manifest announced v{actual}"
        ));
    }
    Ok(())
}

/// Classifies a release tag + GitHub `prerelease` flag into `Stable`, `Beta`, or `Nightly`.
pub fn classify_release_channel(tag: &str, prerelease: bool) -> UpdateChannel {
    let lower = tag.trim().to_ascii_lowercase();
    if lower == "nightly" || lower.contains("nightly") || lower.contains("canary") {
        UpdateChannel::Nightly
    } else if prerelease || lower == "beta" || lower.contains("beta") || lower.contains("alpha") || lower.contains("rc") {
        UpdateChannel::Beta
    } else {
        UpdateChannel::Stable
    }
}

/// Compares SemVer 2.0 versions (stripping optional `v` prefix and `+build` metadata, and
/// comparing prerelease identifiers per SemVer precedence) to detect downgrades.
pub fn is_version_downgrade(current: &str, target: &str) -> bool {
    #[derive(PartialEq, Eq, PartialOrd, Ord)]
    enum PreIdent<'a> {
        Num(u64),
        Alpha(&'a str),
    }
    fn parse_semver(v: &str) -> ((u64, u64, u64), bool, Vec<PreIdent<'_>>) {
        let trimmed = v.trim();
        let trimmed = trimmed
            .strip_prefix('v')
            .or_else(|| trimmed.strip_prefix('V'))
            .unwrap_or(trimmed);
        let without_build = trimmed.split_once('+').map(|(c, _)| c).unwrap_or(trimmed);
        let (core, pre_str) = match without_build.split_once('-') {
            Some((c, p)) => (c, Some(p)),
            None => (without_build, None),
        };
        let mut nums = core.split('.').map(|s| s.parse::<u64>().unwrap_or(0));
        let major = nums.next().unwrap_or(0);
        let minor = nums.next().unwrap_or(0);
        let patch = nums.next().unwrap_or(0);
        let pre = match pre_str {
            Some(p) if !p.is_empty() => p
                .split('.')
                .map(|ident| match ident.parse::<u64>() {
                    Ok(n) => PreIdent::Num(n),
                    Err(_) => PreIdent::Alpha(ident),
                })
                .collect(),
            _ => Vec::new(),
        };
        // Per SemVer 2.0: a release without prerelease (`true`) has higher precedence than one with (`false`).
        let is_stable = pre.is_empty();
        ((major, minor, patch), is_stable, pre)
    }
    parse_semver(target) < parse_semver(current)
}

/// Reads the configured Tauri updater Ed25519 minisign public key from `tauri.conf.json`
/// (`plugins.updater.pubkey`). In debug builds only, `BUGLE_UPDATER_PUBKEY` (or legacy
/// `COMPUTER_HUD_UPDATER_PUBKEY`) may override it for local testing; release binaries strictly
/// trust only the compiled-in public key.
pub fn configured_updater_pubkey(app: &AppHandle) -> Option<String> {
    #[cfg(debug_assertions)]
    if let Ok(env_key) = std::env::var("BUGLE_UPDATER_PUBKEY")
        .or_else(|_| std::env::var("COMPUTER_HUD_UPDATER_PUBKEY"))
    {
        let trimmed = env_key.trim();
        if is_valid_pubkey_shape(trimmed) {
            return Some(trimmed.to_string());
        }
    }
    let from_cfg = app
        .config()
        .plugins
        .0
        .get("updater")
        .and_then(|v| v.get("pubkey"))
        .and_then(|v| v.as_str())
        .map(str::trim)?;
    if is_valid_pubkey_shape(from_cfg) {
        Some(from_cfg.to_string())
    } else {
        None
    }
}

pub fn is_valid_pubkey_shape(key: &str) -> bool {
    let trimmed = key.trim();
    !trimmed.is_empty()
        && !trimmed.starts_with("REPLACE_")
        && !trimmed.contains("YOUR_PUBLIC_KEY")
        && trimmed.len() >= 32
}

pub fn current_app_version(app: &AppHandle) -> String {
    app.package_info().version.to_string()
}

fn emit_progress(app: &AppHandle, event: UpdateProgressEvent) {
    let _ = app.emit(APP_UPDATE_PROGRESS_EVENT, event);
}

#[derive(Debug, Deserialize)]
struct GithubReleaseAsset {
    name: String,
    browser_download_url: String,
}

#[derive(Debug, Deserialize)]
struct GithubReleasePayload {
    tag_name: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    published_at: Option<String>,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    assets: Vec<GithubReleaseAsset>,
}

fn is_rolling_channel_mirror_tag(tag: &str) -> bool {
    matches!(tag.trim().to_ascii_lowercase().as_str(), "beta" | "nightly")
}

/// Returns true when checking or installing for a different release channel than the currently
/// running build (e.g. switching from `0.3.0-beta.1` back to `Stable` `0.2.0`), where the updater
/// must accept any signed version `!= current` rather than only strictly newer versions.
fn should_allow_cross_channel_switch(current_version: &str, target_channel: UpdateChannel) -> bool {
    let current_norm = normalize_version(current_version);
    let current_channel = classify_release_channel(&current_norm, current_norm.contains('-'));
    current_channel != target_channel
}

/// Parses GitHub `/repos/<slug>/releases` JSON into UI-ready `AppReleaseInfo` records.
pub fn parse_github_releases_json(
    raw_json: &str,
    current_version: &str,
    include_prereleases: bool,
) -> Result<Vec<AppReleaseInfo>, String> {
    let payloads: Vec<GithubReleasePayload> =
        serde_json::from_str(raw_json).map_err(|e| format!("failed to parse GitHub releases: {e}"))?;
    let current_norm = normalize_version(current_version);
    let mut out = Vec::new();
    for rel in payloads {
        if rel.draft || is_rolling_channel_mirror_tag(&rel.tag_name) {
            continue;
        }
        if !include_prereleases && rel.prerelease {
            continue;
        }
        let manifest_asset = rel
            .assets
            .iter()
            .find(|a| a.name.eq_ignore_ascii_case("latest.json"));
        let manifest_url = manifest_asset
            .and_then(|a| sanitize_https_url(&a.browser_download_url));
        let html_url = sanitize_https_url(&rel.html_url).unwrap_or_default();
        let version = normalize_version(&rel.tag_name);
        let channel = classify_release_channel(&rel.tag_name, rel.prerelease);
        let is_current = !version.is_empty() && version == current_norm;
        out.push(AppReleaseInfo {
            tag: rel.tag_name.clone(),
            version,
            name: rel
                .name
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&rel.tag_name)
                .to_string(),
            notes: rel.body.unwrap_or_default().trim().to_string(),
            published_at: rel.published_at,
            prerelease: rel.prerelease,
            is_current,
            channel,
            has_updater_manifest: manifest_url.is_some(),
            manifest_url,
            html_url,
        });
    }
    Ok(out)
}

async fn fetch_github_releases(
    repo_slug: &str,
    current_version: &str,
    include_prereleases: bool,
) -> Result<Vec<AppReleaseInfo>, String> {
    let api_url = format!(
        "https://api.github.com/repos/{repo_slug}/releases?per_page={MAX_RELEASE_LIST}"
    );
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(12))
        .user_agent(brand::USER_AGENT)
        .build()
        .map_err(|e| format!("failed to build HTTP client: {e}"))?;

    let resp = client
        .get(&api_url)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .map_err(|e| format!("failed to contact GitHub Releases: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!(
            "GitHub Releases API returned HTTP {}",
            resp.status().as_u16()
        ));
    }

    let body = resp
        .text()
        .await
        .map_err(|e| format!("failed to read GitHub Releases response: {e}"))?;
    parse_github_releases_json(&body, current_version, include_prereleases)
}

pub(crate) async fn run_update_check(
    app: &AppHandle,
    state: &AppState,
    channel_override: Option<UpdateChannel>,
) -> Result<UpdateCheckResult, String> {
    let updater_cfg: UpdaterSettings = state.settings.read().updater.clone();
    let channel = channel_override.unwrap_or(updater_cfg.channel);
    let current_version = current_app_version(app);
    let repo_slug = default_repo_slug();
    let manifest_url = channel_manifest_url(
        &repo_slug,
        channel,
        updater_cfg.custom_endpoint.as_deref(),
    );
    let checked_at = Utc::now().to_rfc3339();

    let Some(pubkey) = configured_updater_pubkey(app) else {
        // Signing public key not yet configured in tauri.conf.json. Still surface
        // clean status so Settings UI guides setup without failing startup.
        let result = UpdateCheckResult {
            current_version,
            channel,
            configured: false,
            update_available: false,
            latest_version: None,
            release_notes: None,
            published_at: None,
            target_tag: None,
            manifest_url,
            is_downgrade: false,
            checked_at,
            status_message: Some(
                "Update signing public key not configured yet. Run `pnpm updater:keygen` to enable signed in-app updates."
                    .to_string(),
            ),
        };
        *state.updater.last_check.write() = Some(result.clone());
        return Ok(result);
    };

    let parsed_url = Url::parse(&manifest_url)
        .map_err(|e| format!("invalid updater manifest URL '{manifest_url}': {e}"))?;

    let mut builder = app
        .updater_builder()
        .pubkey(pubkey)
        .endpoints(vec![parsed_url])
        .map_err(|e| format!("failed to configure updater endpoint: {e}"))?
        .timeout(Duration::from_secs(15));
    if should_allow_cross_channel_switch(&current_version, channel) {
        builder = builder.version_comparator(|current, remote| remote.version != current);
    }
    let updater = builder
        .build()
        .map_err(|e| format!("failed to initialize updater: {e}"))?;

    let update_opt = updater
        .check()
        .await
        .map_err(|e| format!("update check failed for {manifest_url}: {e}"))?;

    let result = match update_opt {
        Some(update) => {
            let latest = update.version.clone();
            let published_at = update.date.map(|d| d.to_string());
            let target_tag = format!("v{}", normalize_version(&latest));
            let is_downgrade = is_version_downgrade(&current_version, &latest);
            UpdateCheckResult {
                current_version,
                channel,
                configured: true,
                update_available: true,
                latest_version: Some(latest),
                release_notes: update.body.clone(),
                published_at,
                target_tag: Some(target_tag),
                manifest_url,
                is_downgrade,
                checked_at,
                status_message: None,
            }
        }
        None => UpdateCheckResult {
            current_version,
            channel,
            configured: true,
            update_available: false,
            latest_version: None,
            release_notes: None,
            published_at: None,
            target_tag: None,
            manifest_url,
            is_downgrade: false,
            checked_at,
            status_message: Some("You are on the latest version for this channel.".to_string()),
        },
    };

    *state.updater.last_check.write() = Some(result.clone());
    if result.update_available {
        let _ = app.emit(APP_UPDATE_AVAILABLE_EVENT, &result);
    }
    Ok(result)
}

/// Spawns a quiet periodic background update checker (delayed 45s after boot)
/// that notifies the HUD UI when a signed update is available without interrupting active sessions.
pub(crate) fn spawn_background_update_checker(app: AppHandle, state: AppState) {
    tauri::async_runtime::spawn(async move {
        // Defer first check so startup stays instant and never blocks permissions/models.
        tokio::time::sleep(Duration::from_secs(45)).await;

        loop {
            let cfg = state.settings.read().updater.clone();
            let interval_hours = cfg.check_interval_hours.clamp(1, 168);
            if cfg.auto_check && configured_updater_pubkey(&app).is_some() {
                match run_update_check(&app, &state, None).await {
                    Ok(res) if res.update_available => {
                        tracing::info!(
                            current = %res.current_version,
                            latest = ?res.latest_version,
                            channel = res.channel.as_str(),
                            "background updater found new release"
                        );
                    }
                    Ok(_) => {}
                    Err(err) => {
                        tracing::debug!(%err, "background update check skipped/failed");
                    }
                }
            }
            tokio::time::sleep(Duration::from_secs(u64::from(interval_hours) * 3600)).await;
        }
    });
}

#[tauri::command]
pub(crate) fn get_updater_status(app: AppHandle, state: State<'_, AppState>) -> UpdaterStatus {
    let cfg = state.settings.read().updater.clone();
    let repo_slug = default_repo_slug();
    let manifest_url = channel_manifest_url(
        &repo_slug,
        cfg.channel,
        cfg.custom_endpoint.as_deref(),
    );
    UpdaterStatus {
        current_version: current_app_version(&app),
        channel: cfg.channel,
        configured: configured_updater_pubkey(&app).is_some(),
        auto_check: cfg.auto_check,
        manifest_url,
        repo_url: brand::REPO_URL.to_string(),
        installing: state.updater.installing.load(Ordering::Relaxed),
        restart_required: state.updater.restart_required.load(Ordering::Relaxed),
        pending_version: state.updater.pending_version.read().clone(),
        last_check: state.updater.last_check.read().clone(),
    }
}

#[tauri::command]
pub(crate) async fn check_for_updates(
    app: AppHandle,
    state: State<'_, AppState>,
    channel: Option<UpdateChannel>,
) -> Result<UpdateCheckResult, String> {
    emit_progress(
        &app,
        UpdateProgressEvent {
            phase: "checking".to_string(),
            target_version: None,
            downloaded_bytes: 0,
            total_bytes: None,
            message: Some("Checking for signed updates…".to_string()),
        },
    );
    match run_update_check(&app, state.inner(), channel).await {
        Ok(res) => Ok(res),
        Err(err) => {
            emit_progress(
                &app,
                UpdateProgressEvent {
                    phase: "error".to_string(),
                    target_version: None,
                    downloaded_bytes: 0,
                    total_bytes: None,
                    message: Some(err.clone()),
                },
            );
            Err(err)
        }
    }
}

#[tauri::command]
pub(crate) async fn list_available_releases(
    app: AppHandle,
    include_prereleases: Option<bool>,
) -> Result<Vec<AppReleaseInfo>, String> {
    let current_version = current_app_version(&app);
    let repo_slug = default_repo_slug();
    fetch_github_releases(
        &repo_slug,
        &current_version,
        include_prereleases.unwrap_or(true),
    )
    .await
}

/// Downloads, cryptographically verifies (Ed25519 minisign), and installs either:
/// - the latest signed update for `channel` (when `target_tag` is `None`), OR
/// - a specific signed release tag (upgrade OR rollback/downgrade when `target_tag` is `Some(...)`).
#[tauri::command]
pub(crate) async fn install_update(
    app: AppHandle,
    state: State<'_, AppState>,
    target_tag: Option<String>,
    channel: Option<UpdateChannel>,
    restart_after: Option<bool>,
) -> Result<UpdaterStatus, String> {
    let Some(pubkey) = configured_updater_pubkey(&app) else {
        return Err(
            "Update signing public key is not configured yet. Run `pnpm updater:keygen` to generate keys and configure `tauri.conf.json`."
                .to_string(),
        );
    };

    if state
        .updater
        .installing
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err("An update installation is already in progress.".to_string());
    }

    struct InstallGuard(Arc<UpdaterRuntime>);
    impl Drop for InstallGuard {
        fn drop(&mut self) {
            self.0.installing.store(false, Ordering::SeqCst);
        }
    }
    let _guard = InstallGuard(state.updater.clone());

    let updater_cfg = state.settings.read().updater.clone();
    let effective_channel = channel.unwrap_or(updater_cfg.channel);
    let repo_slug = default_repo_slug();
    let explicit_tag = target_tag
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let manifest_url = if let Some(tag) = &explicit_tag {
        release_tag_manifest_url(&repo_slug, tag)?
    } else {
        channel_manifest_url(
            &repo_slug,
            effective_channel,
            updater_cfg.custom_endpoint.as_deref(),
        )
    };

    let parsed_url = Url::parse(&manifest_url)
        .map_err(|e| format!("invalid updater manifest URL '{manifest_url}': {e}"))?;

    let current_version = app.package_info().version.to_string();
    let mut builder = app
        .updater_builder()
        .pubkey(pubkey)
        .endpoints(vec![parsed_url])
        .map_err(|e| format!("failed to configure updater endpoint: {e}"))?
        .timeout(Duration::from_secs(30));

    // Allow installing any signed version != current when the user explicitly picks a release tag
    // OR switches channels (e.g., returning from Beta/Nightly back to Stable).
    if explicit_tag.is_some()
        || should_allow_cross_channel_switch(&current_version, effective_channel)
    {
        builder = builder.version_comparator(|current, remote| remote.version != current);
    }

    let updater = builder
        .build()
        .map_err(|e| format!("failed to initialize updater: {e}"))?;

    emit_progress(
        &app,
        UpdateProgressEvent {
            phase: "checking".to_string(),
            target_version: explicit_tag.clone(),
            downloaded_bytes: 0,
            total_bytes: None,
            message: Some("Fetching signed release manifest…".to_string()),
        },
    );

    let mut update = match updater.check().await {
        Ok(Some(u)) => u,
        Ok(None) => {
            return Err(match explicit_tag {
                Some(tag) => format!("Already running release {tag}."),
                None => "Already on the latest version for this channel.".to_string(),
            });
        }
        Err(e) => {
            let msg = format!("Failed to fetch signed release manifest: {e}");
            emit_progress(
                &app,
                UpdateProgressEvent {
                    phase: "error".to_string(),
                    target_version: explicit_tag,
                    downloaded_bytes: 0,
                    total_bytes: None,
                    message: Some(msg.clone()),
                },
            );
            return Err(msg);
        }
    };
    // Keep the manifest check fast (30s above), but allow up to 10 minutes for large (60-150 MB)
    // signed installer downloads on slower connections.
    update.timeout = Some(Duration::from_secs(600));

    let target_version = update.version.clone();
    if let Some(tag) = &explicit_tag {
        if let Err(msg) = verify_requested_tag_matches_version(tag, &target_version) {
            emit_progress(
                &app,
                UpdateProgressEvent {
                    phase: "error".to_string(),
                    target_version: Some(target_version),
                    downloaded_bytes: 0,
                    total_bytes: None,
                    message: Some(msg.clone()),
                },
            );
            return Err(msg);
        }
    }
    let app_for_chunk = app.clone();
    let ver_for_chunk = target_version.clone();
    let app_for_done = app.clone();
    let ver_for_done = target_version.clone();
    let mut downloaded: u64 = 0;
    let mut last_emitted_bytes: u64 = 0;
    let mut last_emit_at = std::time::Instant::now()
        .checked_sub(Duration::from_secs(1))
        .unwrap_or_else(std::time::Instant::now);

    if let Err(err) = update
        .download_and_install(
            move |chunk_len, content_len| {
                downloaded = downloaded.saturating_add(chunk_len as u64);
                let finished = content_len.is_some_and(|total| downloaded >= total);
                if finished
                    || last_emit_at.elapsed() >= Duration::from_millis(100)
                    || downloaded.saturating_sub(last_emitted_bytes) >= 256 * 1024
                {
                    last_emit_at = std::time::Instant::now();
                    last_emitted_bytes = downloaded;
                    emit_progress(
                        &app_for_chunk,
                        UpdateProgressEvent {
                            phase: "downloading".to_string(),
                            target_version: Some(ver_for_chunk.clone()),
                            downloaded_bytes: downloaded,
                            total_bytes: content_len,
                            message: None,
                        },
                    );
                }
            },
            move || {
                emit_progress(
                    &app_for_done,
                    UpdateProgressEvent {
                        phase: "installing".to_string(),
                        target_version: Some(ver_for_done.clone()),
                        downloaded_bytes: 0,
                        total_bytes: None,
                        message: Some("Verified signature. Installing update…".to_string()),
                    },
                );
            },
        )
        .await
    {
        let msg = format!("Failed to download/verify update v{target_version}: {err}");
        emit_progress(
            &app,
            UpdateProgressEvent {
                phase: "error".to_string(),
                target_version: Some(target_version),
                downloaded_bytes: 0,
                total_bytes: None,
                message: Some(msg.clone()),
            },
        );
        return Err(msg);
    }

    state.updater.restart_required.store(true, Ordering::SeqCst);
    *state.updater.pending_version.write() = Some(target_version.clone());

    emit_progress(
        &app,
        UpdateProgressEvent {
            phase: "ready".to_string(),
            target_version: Some(target_version.clone()),
            downloaded_bytes: 0,
            total_bytes: None,
            message: Some(format!("Installed v{target_version}. Restart to apply.")),
        },
    );

    // Release `installing` flag BEFORE capturing returned status so callers with
    // `restart_after: Some(false)` observe `installing: false` immediately.
    drop(_guard);
    let status = get_updater_status(app.clone(), state.clone());
    if restart_after.unwrap_or(true) {
        shutdown_cleanup(state.inner());
        app.restart();
    }
    Ok(status)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_github_repo_slug_cleanly() {
        assert_eq!(
            extract_github_repo_slug("https://github.com/H-Huang/bugle"),
            Some("H-Huang/bugle".to_string())
        );
        assert_eq!(
            extract_github_repo_slug("https://github.com/H-Huang/bugle.git/"),
            Some("H-Huang/bugle".to_string())
        );
        assert_eq!(extract_github_repo_slug("https://example.com/a/b"), None);
        assert_eq!(extract_github_repo_slug("https://github.com/only-owner"), None);
    }

    #[test]
    fn resolves_channel_manifest_urls_and_validates_custom_endpoints() {
        assert_eq!(
            channel_manifest_url("H-Huang/bugle", UpdateChannel::Stable, None),
            "https://github.com/H-Huang/bugle/releases/latest/download/latest.json"
        );
        assert_eq!(
            channel_manifest_url("H-Huang/bugle", UpdateChannel::Beta, None),
            "https://github.com/H-Huang/bugle/releases/download/beta/latest.json"
        );
        assert_eq!(
            channel_manifest_url("H-Huang/bugle", UpdateChannel::Nightly, None),
            "https://github.com/H-Huang/bugle/releases/download/nightly/latest.json"
        );
        // Custom HTTPS endpoint overrides channel URL
        assert_eq!(
            channel_manifest_url(
                "H-Huang/bugle",
                UpdateChannel::Stable,
                Some("https://updates.example.com/hud/latest.json")
            ),
            "https://updates.example.com/hud/latest.json"
        );
        // Localhost HTTP allowed for local testing, remote plaintext HTTP rejected
        assert_eq!(
            validate_custom_endpoint("http://127.0.0.1:9000/latest.json"),
            Some("http://127.0.0.1:9000/latest.json".to_string())
        );
        assert_eq!(
            validate_custom_endpoint("http://evil.example.com/latest.json"),
            None
        );
    }

    #[test]
    fn sanitizes_release_tag_manifest_urls() {
        assert_eq!(
            release_tag_manifest_url("H-Huang/bugle", "v0.2.1-beta.1").unwrap(),
            "https://github.com/H-Huang/bugle/releases/download/v0.2.1-beta.1/latest.json"
        );
        assert!(release_tag_manifest_url("H-Huang/bugle", "../etc/passwd").is_err());
        assert!(release_tag_manifest_url("H-Huang/bugle", "v0.1.0?foo=bar").is_err());
        assert!(release_tag_manifest_url("H-Huang/bugle", "").is_err());
    }

    #[test]
    fn classifies_channels_and_detects_downgrades() {
        assert_eq!(classify_release_channel("v0.2.0", false), UpdateChannel::Stable);
        assert_eq!(classify_release_channel("v0.2.0-beta.1", true), UpdateChannel::Beta);
        assert_eq!(classify_release_channel("nightly", true), UpdateChannel::Nightly);
        assert_eq!(classify_release_channel("v0.3.0-nightly.20261226", true), UpdateChannel::Nightly);

        assert!(is_version_downgrade("0.2.0", "0.1.9"));
        assert!(is_version_downgrade("0.2.0", "0.2.0-beta.1"));
        assert!(!is_version_downgrade("0.1.9", "0.2.0"));
        assert!(!is_version_downgrade("0.2.0", "0.2.0"));
    }

    #[test]
    fn parses_github_releases_json_filtering_drafts_and_detecting_manifests() {
        let sample = r#"[
          {
            "tag_name": "v0.3.0-beta.1",
            "name": "Beta 0.3.0",
            "body": "New voice features",
            "draft": false,
            "prerelease": true,
            "published_at": "2026-12-26T10:00:00Z",
            "html_url": "https://github.com/H-Huang/bugle/releases/tag/v0.3.0-beta.1",
            "assets": [
              { "name": "latest.json", "browser_download_url": "https://example.com/beta/latest.json" }
            ]
          },
          {
            "tag_name": "v0.2.0",
            "name": "v0.2.0",
            "body": "Stable release",
            "draft": false,
            "prerelease": false,
            "published_at": "2026-12-20T10:00:00Z",
            "html_url": "https://github.com/H-Huang/bugle/releases/tag/v0.2.0",
            "assets": []
          },
          {
            "tag_name": "v0.4.0-draft",
            "name": "Draft",
            "body": "WIP",
            "draft": true,
            "prerelease": false,
            "html_url": "https://github.com/H-Huang/bugle/releases/tag/v0.4.0-draft",
            "assets": []
          }
        ]"#;

        let all = parse_github_releases_json(sample, "0.2.0", true).unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].channel, UpdateChannel::Beta);
        assert!(all[0].has_updater_manifest);
        assert!(!all[0].is_current);
        assert_eq!(all[1].version, "0.2.0");
        assert!(all[1].is_current);
        assert!(!all[1].has_updater_manifest);

        let stable_only = parse_github_releases_json(sample, "0.2.0", false).unwrap();
        assert_eq!(stable_only.len(), 1);
        assert_eq!(stable_only[0].tag, "v0.2.0");
    }

    #[test]
    fn validates_pubkey_shape() {
        assert!(!is_valid_pubkey_shape(""));
        assert!(!is_valid_pubkey_shape("REPLACE_WITH_TAURI_SIGNER_PUBKEY"));
        assert!(!is_valid_pubkey_shape("short"));
        assert!(is_valid_pubkey_shape(
            "dW50cnVzdGVkIGNvbW1lbnQ6IG1pbmlzaWduIHB1YmxpYyBrZXk6IDEyMzQ1Njc4OTBBQkNERUYK"
        ));
    }

    #[test]
    fn verifies_explicit_tag_matches_manifest_version() {
        assert!(verify_requested_tag_matches_version("v0.2.1", "0.2.1").is_ok());
        assert!(verify_requested_tag_matches_version("v0.2.1-beta.1", "0.2.1-beta.1").is_ok());
        assert!(verify_requested_tag_matches_version("v0.1.9", "0.9.9").is_err());
        assert!(verify_requested_tag_matches_version("", "0.1.9").is_err());
    }

    #[test]
    fn strips_non_https_urls_from_github_releases() {
        let hostile = r#"[
          {
            "tag_name": "v0.9.9",
            "name": "Hostile",
            "body": "Test",
            "draft": false,
            "prerelease": false,
            "html_url": "javascript:alert(1)",
            "assets": [
              { "name": "latest.json", "browser_download_url": "http://evil.example.com/latest.json" }
            ]
          }
        ]"#;
        let parsed = parse_github_releases_json(hostile, "0.1.0", true).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].html_url, "");
        assert!(!parsed[0].has_updater_manifest);
        assert_eq!(parsed[0].manifest_url, None);
    }

    #[test]
    fn is_version_downgrade_handles_semver_prerelease_and_build_metadata() {
        assert!(is_version_downgrade("0.2.0", "0.2.0-beta.2"));
        assert!(!is_version_downgrade("0.2.0-beta.2", "0.2.0"));
        assert!(is_version_downgrade("0.2.0-beta.10", "0.2.0-beta.2"));
        assert!(!is_version_downgrade("0.2.0-beta.2", "0.2.0-beta.10"));
        assert!(is_version_downgrade("0.2.0-rc.1", "0.2.0-beta.9"));
        assert!(!is_version_downgrade("0.2.0+build.1", "0.2.0+build.2"));
        assert!(!is_version_downgrade("0.2.0+build.9", "0.2.0+build.1"));
        assert!(is_version_downgrade("0.2.1+meta", "0.2.0+meta"));
    }

    #[test]
    fn filters_rolling_channel_mirror_tags_from_version_picker() {
        let sample = r#"[
          {
            "tag_name": "beta",
            "name": "Beta Channel Latest",
            "body": "Rolling mirror",
            "draft": false,
            "prerelease": true,
            "html_url": "https://github.com/H-Huang/bugle/releases/tag/beta",
            "assets": [
              { "name": "latest.json", "browser_download_url": "https://github.com/H-Huang/bugle/releases/download/beta/latest.json" }
            ]
          },
          {
            "tag_name": "nightly",
            "name": "Nightly Channel Latest",
            "body": "Rolling mirror",
            "draft": false,
            "prerelease": true,
            "html_url": "https://github.com/H-Huang/bugle/releases/tag/nightly",
            "assets": [
              { "name": "latest.json", "browser_download_url": "https://github.com/H-Huang/bugle/releases/download/nightly/latest.json" }
            ]
          },
          {
            "tag_name": "v0.2.0-beta.1",
            "name": "v0.2.0-beta.1",
            "body": "Real beta release",
            "draft": false,
            "prerelease": true,
            "html_url": "https://github.com/H-Huang/bugle/releases/tag/v0.2.0-beta.1",
            "assets": [
              { "name": "latest.json", "browser_download_url": "https://github.com/H-Huang/bugle/releases/download/v0.2.0-beta.1/latest.json" }
            ]
          }
        ]"#;
        let parsed = parse_github_releases_json(sample, "0.2.0", true).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].tag, "v0.2.0-beta.1");
    }

    #[test]
    fn allows_cross_channel_switch_comparator_when_returning_to_stable() {
        assert!(should_allow_cross_channel_switch(
            "0.3.0-beta.1",
            UpdateChannel::Stable
        ));
        assert!(should_allow_cross_channel_switch(
            "0.3.0-nightly.20261227",
            UpdateChannel::Stable
        ));
        assert!(should_allow_cross_channel_switch(
            "0.2.0",
            UpdateChannel::Beta
        ));
        assert!(!should_allow_cross_channel_switch(
            "0.2.0",
            UpdateChannel::Stable
        ));
        assert!(!should_allow_cross_channel_switch(
            "0.3.0-beta.1",
            UpdateChannel::Beta
        ));
    }
}
