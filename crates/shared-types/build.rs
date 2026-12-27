use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let brand_path = manifest_dir.join("../../brand.json");
    println!("cargo:rerun-if-changed={}", brand_path.display());

    let raw = fs::read_to_string(&brand_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", brand_path.display()));
    let val: serde_json::Value = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", brand_path.display()));

    let get_str = |key: &str| -> String {
        val.get(key)
            .and_then(|v| v.as_str())
            .unwrap_or_else(|| panic!("brand.json missing string field `{key}`"))
            .to_string()
    };

    let get_str_slice = |key: &str| -> Vec<String> {
        val.get(key)
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| item.as_str().map(ToString::to_string))
                    .collect()
            })
            .unwrap_or_default()
    };

    let format_slice = |items: &[String]| -> String {
        let joined = items
            .iter()
            .map(|s| format!("{s:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!("&[{joined}]")
    };

    let app_name = get_str("name");
    let app_slug = get_str("slug");
    let app_identifier = get_str("identifier");
    let anchor_window_title = get_str("anchorWindowTitle");
    let clips_folder_name = get_str("clipsFolderName");
    let mcp_server_name = get_str("mcpServerName");
    let mcp_binary_name = get_str("mcpBinaryName");
    let self_window_key = get_str("selfWindowKey");
    let user_agent = get_str("userAgent");
    let repo_url = get_str("repoUrl");
    let homepage_url = get_str("homepageUrl");
    let docs_base_path = get_str("docsBasePath");
    let legacy_names = get_str_slice("legacyNames");
    let legacy_slugs = get_str_slice("legacySlugs");

    let generated = format!(
        r#"// @generated from brand.json by crates/shared-types/build.rs — do not edit manually.
pub const APP_NAME: &str = {app_name:?};
pub const APP_SLUG: &str = {app_slug:?};
pub const APP_IDENTIFIER: &str = {app_identifier:?};
pub const ANCHOR_WINDOW_TITLE: &str = {anchor_window_title:?};
pub const CLIPS_FOLDER_NAME: &str = {clips_folder_name:?};
pub const MCP_SERVER_NAME: &str = {mcp_server_name:?};
pub const MCP_BINARY_NAME: &str = {mcp_binary_name:?};
pub const SELF_WINDOW_KEY: &str = {self_window_key:?};
pub const USER_AGENT: &str = {user_agent:?};
pub const REPO_URL: &str = {repo_url:?};
pub const HOMEPAGE_URL: &str = {homepage_url:?};
pub const DOCS_BASE_PATH: &str = {docs_base_path:?};
pub const LEGACY_NAMES: &[&str] = {legacy_names};
pub const LEGACY_SLUGS: &[&str] = {legacy_slugs};
"#,
        legacy_names = format_slice(&legacy_names),
        legacy_slugs = format_slice(&legacy_slugs),
    );

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    fs::write(out_dir.join("brand_generated.rs"), generated)
        .expect("failed to write brand_generated.rs");
}
