import type { ActiveWindowInfo, McpClientStatus } from "../types";

const CODING_HOST_TOKENS = [
  "orca",
  "antigravity",
  "cursor",
  "claude",
  "visual studio code",
  "code",
  "windsurf",
  "zed",
  "terminal",
  "iterm",
  "ghostty",
  "warp",
  "wezterm",
  "alacritty",
  "kitty",
];

const NON_CODING_APP_TOKENS = [
  "chrome",
  "safari",
  "firefox",
  "arc",
  "brave",
  "edge",
  "slack",
  "zoom",
  "discord",
  "mail",
];

export const MCP_AWARENESS_DISMISS_KEY = "__mcp_awareness__";

export type McpAwarenessSuggestion =
  | {
      kind: "setup";
      dismissKey: typeof MCP_AWARENESS_DISMISS_KEY;
      detectedClients: McpClientStatus[];
    }
  | {
      kind: "update";
      dismissKey: string;
      client: McpClientStatus;
    };

/**
 * Returns a harness-agnostic MCP awareness prompt when the user is working in a
 * coding environment (Orca, IDE, terminal) and hasn't connected any coding agent
 * yet, or an update notice if an *already-configured* agent's MCP entry drifted.
 *
 * Intentionally never guesses a specific unwired harness (e.g. Codex vs Claude
 * Code vs Antigravity) inside multi-agent hosts like Orca or terminals.
 */
export function getMcpAwarenessSuggestion(
  win: ActiveWindowInfo | null | undefined,
  clients: McpClientStatus[],
  dismissedIds: Set<string>
): McpAwarenessSuggestion | null {
  if (!win || clients.length === 0) return null;

  const app = (win.appName || "").trim().toLowerCase();
  const bundle = (win.bundleId || "").trim().toLowerCase();
  const appBundle = `${app} ${bundle}`;

  if (!app) return null;

  // Never prompt on browsers or chat/meeting apps
  if (NON_CODING_APP_TOKENS.some((tok) => appBundle.includes(tok))) {
    return null;
  }

  const isCodingHost = CODING_HOST_TOKENS.some((tok) =>
    tok === "code"
      ? app === "code" ||
        bundle.includes("vscode") ||
        app.includes("visual studio code")
      : appBundle.includes(tok)
  );
  if (!isCodingHost) return null;

  // 1. Only flag a specific agent if the user *already* wired it and its binary/port drifted.
  const outdatedConfigured = clients.find(
    (c) => c.configured && c.needsUpdate && !dismissedIds.has(c.id)
  );
  if (outdatedConfigured) {
    return {
      kind: "update",
      dismissKey: outdatedConfigured.id,
      client: outdatedConfigured,
    };
  }

  // 2. If at least one coding agent is already connected, stay quiet — never nag for other harnesses.
  const hasAnyConnected = clients.some((c) => c.configured);
  if (hasAnyConnected) return null;

  // 3. Otherwise show a single calm, harness-agnostic awareness prompt pointing to Settings -> Agents & MCP.
  if (dismissedIds.has(MCP_AWARENESS_DISMISS_KEY)) return null;

  const detectedClients = clients.filter((c) => c.detected);
  if (detectedClients.length === 0) return null;

  return {
    kind: "setup",
    dismissKey: MCP_AWARENESS_DISMISS_KEY,
    detectedClients,
  };
}
