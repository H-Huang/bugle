//! Canonical MCP toolset definitions shared between `agent-bus` (server-side catalog
//! filtering + fingerprinting) and `bugle-mcp` (CLI `--toolsets` / `BUGLE_MCP_TOOLSETS`
//! validation and header forwarding).

/// HTTP header forwarded by `bugle-mcp` (or direct HTTP MCP clients) to select a subset
/// of Bugle MCP toolsets (e.g. `screen,memory`).
pub const MCP_TOOLSETS_HEADER: &str = "x-bugle-toolsets";

/// Logical capability groups for Bugle's MCP tool catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum McpToolset {
    /// Live screen, visible windows, browser tabs, localhost browser diagnostics, context history.
    Screen = 1 << 0,
    /// Dashcam FTS5 memory search, recent moments, timeline, transcripts, keyframes, episodes, clips.
    Memory = 1 << 1,
    /// Floating HUD overlay cards (`list/push/update/dismiss_hud_card`).
    Hud = 1 << 2,
    /// Universal Attention Queue (`push/list/resolve_attention_item`).
    Attention = 1 << 3,
    /// Internal Bugle runtime & voice diagnostics (hidden by default unless Dev Flight Recorder
    /// is active or the `dev` / `all` toolset is explicitly requested).
    Dev = 1 << 4,
}

impl McpToolset {
    pub const ALL: [McpToolset; 5] = [
        McpToolset::Screen,
        McpToolset::Memory,
        McpToolset::Hud,
        McpToolset::Attention,
        McpToolset::Dev,
    ];

    pub const fn bit(self) -> u8 {
        self as u8
    }

    pub const fn name(self) -> &'static str {
        match self {
            McpToolset::Screen => "screen",
            McpToolset::Memory => "memory",
            McpToolset::Hud => "hud",
            McpToolset::Attention => "attention",
            McpToolset::Dev => "dev",
        }
    }
}

/// 5-bit mask of enabled [`McpToolset`] groups (values `0..=31`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct McpToolsetMask(u8);

impl McpToolsetMask {
    pub const STANDARD_BITS: u8 = McpToolset::Screen.bit()
        | McpToolset::Memory.bit()
        | McpToolset::Hud.bit()
        | McpToolset::Attention.bit();

    pub const ALL_BITS: u8 = Self::STANDARD_BITS | McpToolset::Dev.bit();

    /// Standard user-facing catalog (24 tools), optionally including `dev` (28 tools).
    pub const fn default_for(include_dev_tools: bool) -> Self {
        if include_dev_tools {
            Self(Self::ALL_BITS)
        } else {
            Self(Self::STANDARD_BITS)
        }
    }

    pub const fn bits(self) -> u8 {
        self.0
    }

    pub const fn contains(self, toolset: McpToolset) -> bool {
        (self.0 & toolset.bit()) != 0
    }

    pub fn includes_tool(self, tool_name: &str) -> bool {
        match mcp_tool_toolset(tool_name) {
            Some(ts) => self.contains(ts),
            // Future-proof fallback: unknown standard tools remain visible if Screen is enabled.
            None => self.contains(McpToolset::Screen),
        }
    }

    /// Parses a comma-separated toolset specification such as `"screen,memory"`, `"core"`,
    /// `"default"`, or `"all"`.
    pub fn parse(spec: &str, include_dev_by_default: bool) -> Result<Self, String> {
        let mut bits: u8 = 0;
        let mut any_token = false;
        let mut unknown: Vec<String> = Vec::new();

        for raw in spec.split(',') {
            let tok = raw.trim().to_ascii_lowercase();
            if tok.is_empty() {
                continue;
            }
            any_token = true;
            match tok.as_str() {
                "screen" | "context" | "live" => bits |= McpToolset::Screen.bit(),
                "memory" | "dashcam" => bits |= McpToolset::Memory.bit(),
                "hud" | "cards" => bits |= McpToolset::Hud.bit(),
                "attention" | "queue" => bits |= McpToolset::Attention.bit(),
                "dev" | "diagnostics" => bits |= McpToolset::Dev.bit(),
                "core" | "minimal" => bits |= McpToolset::Screen.bit() | McpToolset::Memory.bit(),
                "default" => bits |= Self::default_for(include_dev_by_default).bits(),
                "all" => bits |= Self::ALL_BITS,
                other => unknown.push(other.to_string()),
            }
        }

        if !unknown.is_empty() {
            return Err(format!(
                "unknown MCP toolset(s): {}. Valid values: screen, memory, hud, attention, dev, core, default, all",
                unknown.join(", ")
            ));
        }
        if !any_token || bits == 0 {
            return Err(
                "MCP toolset list is empty. Valid values: screen, memory, hud, attention, dev, core, default, all"
                    .to_string(),
            );
        }

        Ok(Self(bits))
    }
}

/// Validates and normalizes a toolset specification for forwarding in [`MCP_TOOLSETS_HEADER`].
/// Preserves `"default"` verbatim so dynamic server-side Dev Flight Recorder gating continues
/// to apply when the user explicitly configures `--toolsets=default`.
pub fn normalize_mcp_toolsets_spec(spec: &str) -> Result<String, String> {
    // Validate first (using false for default dev flag — we only care about token validity).
    let _ = McpToolsetMask::parse(spec, false)?;
    let mut normalized: Vec<String> = Vec::new();
    for raw in spec.split(',') {
        let tok = raw.trim().to_ascii_lowercase();
        if tok.is_empty() {
            continue;
        }
        if !normalized.contains(&tok) {
            normalized.push(tok);
        }
    }
    Ok(normalized.join(","))
}

/// Maps every Bugle MCP tool name to its owning [`McpToolset`].
pub fn mcp_tool_toolset(tool_name: &str) -> Option<McpToolset> {
    match tool_name {
        "get_current_context"
        | "list_visible_windows"
        | "list_browser_tabs"
        | "get_browser_diagnostics"
        | "capture_screen"
        | "list_context_history" => Some(McpToolset::Screen),

        "search_memory"
        | "get_recent_moments"
        | "get_timeline"
        | "get_transcript_window"
        | "get_snapshot_frame"
        | "get_dashcam_status"
        | "list_work_episodes"
        | "get_work_episode"
        | "save_clip"
        | "list_clips"
        | "read_clip" => Some(McpToolset::Memory),

        "list_hud_cards" | "push_hud_card" | "update_hud_card" | "dismiss_hud_card" => {
            Some(McpToolset::Hud)
        }

        "push_attention_item" | "list_attention_items" | "resolve_attention_item" => {
            Some(McpToolset::Attention)
        }

        "get_runtime_status"
        | "get_recent_voice_events"
        | "inspect_voice_bundle"
        | "get_recent_runtime_logs" => Some(McpToolset::Dev),

        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_individual_aliases_and_meta_toolsets() {
        let screen_mem = McpToolsetMask::parse("screen, memory", false).unwrap();
        assert!(screen_mem.contains(McpToolset::Screen));
        assert!(screen_mem.contains(McpToolset::Memory));
        assert!(!screen_mem.contains(McpToolset::Hud));
        assert!(!screen_mem.contains(McpToolset::Attention));
        assert!(!screen_mem.contains(McpToolset::Dev));

        assert_eq!(
            McpToolsetMask::parse("core", false).unwrap(),
            screen_mem
        );
        assert_eq!(
            McpToolsetMask::parse("context,dashcam", false).unwrap(),
            screen_mem
        );

        let def_off = McpToolsetMask::parse("default", false).unwrap();
        assert!(!def_off.contains(McpToolset::Dev));
        let def_on = McpToolsetMask::parse("default", true).unwrap();
        assert!(def_on.contains(McpToolset::Dev));

        let all = McpToolsetMask::parse("all", false).unwrap();
        assert_eq!(all.bits(), McpToolsetMask::ALL_BITS);
    }

    #[test]
    fn rejects_unknown_and_empty_toolsets() {
        assert!(McpToolsetMask::parse("", false).is_err());
        assert!(McpToolsetMask::parse(" , ", false).is_err());
        let err = McpToolsetMask::parse("screen,unknown_group", false).unwrap_err();
        assert!(err.contains("unknown_group"));
    }

    #[test]
    fn normalizes_and_deduplicates_spec() {
        assert_eq!(
            normalize_mcp_toolsets_spec(" Screen , memory, screen ").unwrap(),
            "screen,memory"
        );
        assert_eq!(
            normalize_mcp_toolsets_spec("DEFAULT").unwrap(),
            "default"
        );
    }
}
