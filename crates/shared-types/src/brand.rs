//! Central product branding constants and path helpers generated from the root `brand.json`.
//!
//! To rename the product, update `brand.json` (and run `pnpm brand:sync` for static Tauri/plist/HTML
//! files). Legacy names/slugs remain recognized for self-window matching, MCP cleanup, and one-time
//! data-directory migration so existing installs keep all settings, models, and clips.

use std::path::{Path, PathBuf};

include!(concat!(env!("OUT_DIR"), "/brand_generated.rs"));

/// Platform-appropriate executable filename for the standalone stdio MCP proxy binary.
pub fn mcp_binary_filename() -> String {
    if cfg!(windows) {
        format!("{MCP_BINARY_NAME}.exe")
    } else {
        MCP_BINARY_NAME.to_string()
    }
}

/// Primary app config directory (`<config_dir>/<APP_SLUG>`, falling back to `.` if unavailable).
pub fn app_config_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(APP_SLUG)
}

/// Primary local data directory (`<data_local_dir>/<APP_SLUG>`, falling back to `.` if unavailable).
pub fn app_data_local_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(APP_SLUG)
}

/// Primary OS cache directory (`<cache_dir>/<APP_SLUG>`), if available.
pub fn app_cache_dir() -> Option<PathBuf> {
    dirs::cache_dir().map(|d| d.join(APP_SLUG))
}

/// Cross-platform dot-cache directory (`~/.cache/<APP_SLUG>`), if a home directory is available.
pub fn app_dot_cache_dir() -> Option<PathBuf> {
    dirs::home_dir().map(|h| h.join(".cache").join(APP_SLUG))
}

/// Default saved Dashcam clips directory (`~/Documents/<CLIPS_FOLDER_NAME>/Clips`).
pub fn app_clips_dir() -> PathBuf {
    dirs::document_dir()
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."))
        .join(CLIPS_FOLDER_NAME)
        .join("Clips")
}

/// Temp directory namespaced under `<APP_SLUG>`.
pub fn app_temp_dir() -> PathBuf {
    std::env::temp_dir().join(APP_SLUG)
}

/// All recognized product display names (current `APP_NAME` + any distinct `LEGACY_NAMES`).
pub fn all_known_names() -> Vec<&'static str> {
    let mut out = vec![APP_NAME];
    for name in LEGACY_NAMES {
        if !out.iter().any(|existing| existing.eq_ignore_ascii_case(name)) {
            out.push(name);
        }
    }
    out
}

/// All recognized product slugs (current `APP_SLUG` + any distinct `LEGACY_SLUGS`).
pub fn all_known_slugs() -> Vec<&'static str> {
    let mut out = vec![APP_SLUG];
    for slug in LEGACY_SLUGS {
        if !out.iter().any(|existing| existing.eq_ignore_ascii_case(slug)) {
            out.push(slug);
        }
    }
    out
}

/// Compact alphanumeric lowercase normalizer (e.g., `"Computer HUD"` -> `"computerhud"`).
pub fn compact_alnum_lower(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Returns `true` when `app_name` refers to this desktop application itself (exact or desktop binary
/// suffix match against the current brand name/slug or any legacy brand name/slug).
pub fn is_self_app_name(app_name: &str) -> bool {
    let trimmed = app_name.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    for name in all_known_names() {
        let name_lower = name.to_ascii_lowercase();
        if lower == name_lower
            || lower == format!("{name_lower} debug")
            || lower == format!("{name_lower} dev")
        {
            return true;
        }
    }
    for slug in all_known_slugs() {
        let slug_lower = slug.to_ascii_lowercase();
        if lower == slug_lower
            || lower == format!("{slug_lower}-desktop")
            || lower == format!("{slug_lower}_desktop")
            || lower == format!("{slug_lower}-debug")
            || lower == format!("{slug_lower}-dev")
        {
            return true;
        }
    }
    false
}

/// Returns `true` when `text` contains any known brand name or slug (case-insensitive substring).
pub fn contains_self_app_name(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    all_known_names()
        .iter()
        .any(|name| lower.contains(&name.to_ascii_lowercase()))
        || all_known_slugs()
            .iter()
            .any(|slug| lower.contains(&slug.to_ascii_lowercase()))
}

/// Returns `true` when a workspace/project name (e.g., `"computer-hud"`, `"bugle"`) matches this
/// app's own brand name or slug (or any legacy brand name/slug) for self-app dogfooding.
pub fn is_self_workspace_name(project: &str) -> bool {
    let norm = compact_alnum_lower(project);
    if norm.is_empty() {
        return false;
    }
    all_known_names()
        .iter()
        .any(|name| compact_alnum_lower(name) == norm)
        || all_known_slugs()
            .iter()
            .any(|slug| compact_alnum_lower(slug) == norm)
}

/// One-time migration helper for moving an existing legacy data/config/cache folder under `parent`
/// to `parent/<APP_SLUG>` when `APP_SLUG` has changed after a rename.
///
/// Safe no-op if the target directory already exists or if `APP_SLUG` matches the legacy slug.
pub fn migrate_legacy_dir_under(parent: &Path) -> bool {
    let target = parent.join(APP_SLUG);
    if target.exists() {
        return false;
    }
    for legacy in LEGACY_SLUGS {
        if legacy.eq_ignore_ascii_case(APP_SLUG) {
            continue;
        }
        let legacy_path = parent.join(legacy);
        if legacy_path.exists() && std::fs::rename(&legacy_path, &target).is_ok() {
            return true;
        }
    }
    false
}

/// One-time migration helper for moving an existing legacy clips folder under `~/Documents`
/// (e.g. `~/Documents/Computer HUD` -> `~/Documents/Bugle`) when `CLIPS_FOLDER_NAME` changes.
pub fn migrate_legacy_clips_dir_under(parent: &Path) -> bool {
    let target = parent.join(CLIPS_FOLDER_NAME);
    if target.exists() {
        return false;
    }
    for legacy in LEGACY_NAMES {
        if legacy.eq_ignore_ascii_case(CLIPS_FOLDER_NAME) {
            continue;
        }
        let legacy_path = parent.join(legacy);
        if legacy_path.exists() && std::fs::rename(&legacy_path, &target).is_ok() {
            return true;
        }
    }
    false
}

/// Runs one-time legacy directory migration across config, local data, OS cache, `~/.cache`,
/// and `~/Documents/<CLIPS_FOLDER_NAME>`.
pub fn migrate_legacy_app_dirs() {
    if let Some(cfg) = dirs::config_dir() {
        let _ = migrate_legacy_dir_under(&cfg);
    }
    if let Some(data) = dirs::data_local_dir() {
        let _ = migrate_legacy_dir_under(&data);
    }
    if let Some(cache) = dirs::cache_dir() {
        let _ = migrate_legacy_dir_under(&cache);
    }
    if let Some(home) = dirs::home_dir() {
        let dot_cache = home.join(".cache");
        if dot_cache.exists() {
            let _ = migrate_legacy_dir_under(&dot_cache);
        }
    }
    if let Some(docs) = dirs::document_dir() {
        let _ = migrate_legacy_clips_dir_under(&docs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brand_constants_are_non_empty() {
        assert!(!APP_NAME.is_empty());
        assert!(!APP_SLUG.is_empty());
        assert!(!APP_IDENTIFIER.is_empty());
        assert!(!MCP_SERVER_NAME.is_empty());
        assert!(!MCP_BINARY_NAME.is_empty());
        assert!(!SELF_WINDOW_KEY.is_empty());
    }

    #[test]
    fn self_app_name_matches_current_and_legacy_variants() {
        assert!(is_self_app_name(APP_NAME));
        assert!(is_self_app_name(&format!("{APP_NAME} Debug")));
        assert!(is_self_app_name(&format!("{APP_NAME} Dev")));
        assert!(is_self_app_name(&APP_NAME.to_lowercase()));
        assert!(is_self_app_name(APP_SLUG));
        assert!(is_self_app_name(&format!("{APP_SLUG}-desktop")));
        assert!(is_self_app_name(&format!("{APP_SLUG}-debug")));
        assert!(is_self_app_name("Computer HUD"));
        assert!(is_self_app_name("computer-hud-desktop"));
        assert!(!is_self_app_name("Google Chrome"));
        assert!(!is_self_app_name(""));
    }

    #[test]
    fn self_workspace_name_normalizes_punctuation_and_case() {
        assert!(is_self_workspace_name(APP_SLUG));
        assert!(is_self_workspace_name(APP_NAME));
        assert!(is_self_workspace_name("computer-hud"));
        assert!(is_self_workspace_name("Computer_HUD"));
        assert!(!is_self_workspace_name("other-project"));
    }

    #[test]
    fn migrate_legacy_dir_is_safe_noop_when_target_exists() {
        let dir = std::env::temp_dir().join(format!("brand-migrate-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(dir.join(APP_SLUG)).unwrap();
        assert!(!migrate_legacy_dir_under(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
