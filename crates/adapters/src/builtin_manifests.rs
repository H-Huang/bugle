//! Bundled built-in `AdapterManifest` definitions — single source of truth for per-app policies.
//!
//! Each built-in adapter lives as a standard JSON manifest under `crates/adapters/manifests/*.json`
//! using the exact same schema as user-supplied `<config>/bugle/adapters/*/adapter.json` files.
//! Contributing support for a new desktop app or web surface only requires adding a JSON file
//! there and registering its `include_str!` entry in [`BUILTIN_MANIFEST_JSONS`] below.
//!
//! Key distinction:
//! - **Natural-language agent surfaces** (`orca`, `antigravity`, `terminal-agent`, `ai-chat-agent`)
//!   use `speechMode: "naturalLanguage"` and allow Smart Auto-Submit.
//! - **Raw shell terminals** (`terminal`: Ghostty, iTerm2, Warp, Terminal, etc. when not running
//!   an interactive agent) use `speechMode: "commandTranslate"` and route voice to Ask HUD
//!   by default so spoken English is never dumped raw into bash/zsh.
//! - **Code editors** (`code-editor`: VS Code, Xcode, Zed, JetBrains) allow natural-language
//!   dictation when focused in chat/inputs, with `submitMode: "disabled"` so code never auto-submits.
//!
//! Users can override any built-in by placing an `adapter.json` with the same `id` in
//! `<config>/bugle/adapters/`, or add brand-new adapters for any third-party app.

use hud_sdk::AdapterManifest;

/// Ordered built-in adapter manifests embedded at compile time from `crates/adapters/manifests/`.
const BUILTIN_MANIFEST_JSONS: &[(&str, &str)] = &[
    ("orca", include_str!("../manifests/orca.json")),
    ("antigravity", include_str!("../manifests/antigravity.json")),
    (
        "terminal-agent",
        include_str!("../manifests/terminal-agent.json"),
    ),
    ("meeting", include_str!("../manifests/meeting.json")),
    ("slack", include_str!("../manifests/slack.json")),
    (
        "video-learning",
        include_str!("../manifests/video-learning.json"),
    ),
    (
        "code-editor-chat",
        include_str!("../manifests/code-editor-chat.json"),
    ),
    (
        "ai-chat-agent",
        include_str!("../manifests/ai-chat-agent.json"),
    ),
    ("code-editor", include_str!("../manifests/code-editor.json")),
    ("terminal", include_str!("../manifests/terminal.json")),
    ("code-review", include_str!("../manifests/code-review.json")),
    ("messaging", include_str!("../manifests/messaging.json")),
    (
        "system-utility",
        include_str!("../manifests/system-utility.json"),
    ),
    ("browser", include_str!("../manifests/browser.json")),
    ("generic", include_str!("../manifests/generic.json")),
];

/// Returns the ordered set of built-in adapter manifests registered at startup.
pub fn builtin_adapter_manifests() -> Vec<AdapterManifest> {
    BUILTIN_MANIFEST_JSONS
        .iter()
        .map(|(expected_id, raw)| {
            let manifest: AdapterManifest = serde_json::from_str(raw)
                .unwrap_or_else(|e| panic!("invalid built-in adapter manifest `{expected_id}`: {e}"));
            debug_assert_eq!(manifest.id, *expected_id);
            manifest
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn all_builtin_json_manifests_are_registered_valid_and_unique() {
        let manifests = builtin_adapter_manifests();
        assert_eq!(manifests.len(), BUILTIN_MANIFEST_JSONS.len());

        let mut registered_files = BTreeSet::new();
        for ((expected_id, _), manifest) in BUILTIN_MANIFEST_JSONS.iter().zip(manifests.iter()) {
            assert_eq!(
                manifest.id, *expected_id,
                "manifest id must match filename `{expected_id}.json`"
            );
            manifest
                .validate()
                .unwrap_or_else(|e| panic!("manifest `{expected_id}` failed validation: {e}"));
            assert!(
                registered_files.insert(format!("{expected_id}.json")),
                "duplicate built-in manifest `{expected_id}`"
            );
        }

        // Guard against dropping a new JSON file into `crates/adapters/manifests/` without
        // registering it in `BUILTIN_MANIFEST_JSONS`.
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("manifests");
        let mut disk_files = BTreeSet::new();
        for entry in std::fs::read_dir(&dir).expect("read crates/adapters/manifests") {
            let path = entry.expect("dir entry").path();
            if path.extension().and_then(|s| s.to_str()) == Some("json") {
                disk_files.insert(path.file_name().unwrap().to_string_lossy().to_string());
            }
        }
        assert_eq!(
            disk_files, registered_files,
            "every JSON file in crates/adapters/manifests/ must be listed in BUILTIN_MANIFEST_JSONS"
        );
    }
}
