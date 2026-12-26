use crate::ToolCapability;
use parking_lot::RwLock;
use std::collections::{HashMap, HashSet};

/// Authenticated identity for a request arriving on `agent-bus`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolPrincipal {
    /// Master local MCP/host token (full access).
    Master,
    /// Ephemeral per-tool token restricted to declared capabilities.
    ScopedTool {
        tool_id: String,
        capabilities: HashSet<ToolCapability>,
    },
}

impl ToolPrincipal {
    pub fn tool_id(&self) -> &str {
        match self {
            Self::Master => "master",
            Self::ScopedTool { tool_id, .. } => tool_id.as_str(),
        }
    }

    pub fn has_capability(&self, cap: ToolCapability) -> bool {
        match self {
            Self::Master => true,
            Self::ScopedTool { capabilities, .. } => capabilities.contains(&cap),
        }
    }
}

#[derive(Debug, Clone)]
struct StoredToolToken {
    token: String,
    tool_id: String,
    capabilities: HashSet<ToolCapability>,
}

/// Thread-safe registry of ephemeral per-tool scoped bearer tokens.
#[derive(Debug, Default)]
pub struct ToolTokenStore {
    by_tool: RwLock<HashMap<String, StoredToolToken>>,
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn generate_random_token() -> String {
    let mut bytes = [0u8; 32];
    rand::fill(&mut bytes);
    let mut out = String::with_capacity(68);
    out.push_str("hudt_");
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

impl ToolTokenStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Issues (or rotates) a scoped token for `tool_id` with the approved `capabilities`.
    pub fn issue(&self, tool_id: impl Into<String>, capabilities: &[ToolCapability]) -> String {
        let tool_id = tool_id.into();
        let token = generate_random_token();
        let entry = StoredToolToken {
            token: token.clone(),
            tool_id: tool_id.clone(),
            capabilities: capabilities.iter().copied().collect(),
        };
        self.by_tool.write().insert(tool_id, entry);
        token
    }

    /// Revokes any active token for `tool_id`.
    pub fn revoke(&self, tool_id: &str) -> bool {
        self.by_tool.write().remove(tool_id).is_some()
    }

    /// Returns true if `tool_id` currently holds an active (unrevoked) scoped token.
    pub fn is_active(&self, tool_id: &str) -> bool {
        self.by_tool.read().contains_key(tool_id)
    }

    /// Returns true if `presented_token` matches the *exact* currently active token for `tool_id`.
    /// Rejects both revoked tokens and stale pre-rotation tokens.
    pub fn matches_active_token(&self, tool_id: &str, presented_token: &str) -> bool {
        let trimmed = presented_token.trim();
        if trimmed.is_empty() {
            return false;
        }
        self.by_tool
            .read()
            .get(tool_id)
            .is_some_and(|entry| constant_time_eq(trimmed.as_bytes(), entry.token.as_bytes()))
    }

    /// Authenticates `presented_token` against either `master_token` or a scoped tool token.
    pub fn authenticate(&self, presented_token: &str, master_token: &str) -> Option<ToolPrincipal> {
        let trimmed = presented_token.trim();
        if trimmed.is_empty() {
            return None;
        }
        if !master_token.is_empty() && constant_time_eq(trimmed.as_bytes(), master_token.as_bytes())
        {
            return Some(ToolPrincipal::Master);
        }
        let guard = self.by_tool.read();
        for entry in guard.values() {
            if constant_time_eq(trimmed.as_bytes(), entry.token.as_bytes()) {
                return Some(ToolPrincipal::ScopedTool {
                    tool_id: entry.tool_id.clone(),
                    capabilities: entry.capabilities.clone(),
                });
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_scoped_capabilities_and_revocation() {
        let store = ToolTokenStore::new();
        let master = "master-secret-token-123456";
        let tool_tok = store.issue(
            "community.watcher",
            &[ToolCapability::TranscriptRead, ToolCapability::UiCards],
        );

        let p_master = store.authenticate(master, master).expect("master auth");
        assert!(p_master.has_capability(ToolCapability::InputType));

        let p_tool = store.authenticate(&tool_tok, master).expect("tool auth");
        assert_eq!(p_tool.tool_id(), "community.watcher");
        assert!(p_tool.has_capability(ToolCapability::TranscriptRead));
        assert!(p_tool.has_capability(ToolCapability::UiCards));
        assert!(!p_tool.has_capability(ToolCapability::ScreenCapture));
        assert!(!p_tool.has_capability(ToolCapability::InputType));

        assert!(store.revoke("community.watcher"));
        assert!(store.authenticate(&tool_tok, master).is_none());
    }
}
