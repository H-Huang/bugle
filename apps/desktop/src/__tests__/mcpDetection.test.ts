// @vitest-environment node
import { describe, expect, it } from "vitest";
import {
  getMcpAwarenessSuggestion,
  MCP_AWARENESS_DISMISS_KEY,
} from "../lib/mcpDetection";
import type { ActiveWindowInfo, McpClientStatus } from "../types";

function win(
  partial: Pick<ActiveWindowInfo, "appName" | "windowTitle"> &
    Partial<ActiveWindowInfo>
): ActiveWindowInfo {
  return {
    x: 0,
    y: 0,
    width: 1440,
    height: 900,
    ...partial,
  };
}

const BASE_CLIENTS: McpClientStatus[] = [
  {
    id: "antigravity",
    name: "Antigravity",
    configPath: "/Users/test/.gemini/config/mcp_config.json",
    detected: true,
    configured: false,
    needsUpdate: false,
    rulePath: "/Users/test/.gemini/config/rules/computer-hud.md",
    ruleInstalled: false,
    binaryPath: "/usr/local/bin/computer-hud-mcp",
    binaryAvailable: true,
    restartHint: "Reload Antigravity MCP",
  },
  {
    id: "claude-code",
    name: "Claude Code",
    configPath: "/Users/test/.claude.json",
    detected: true,
    configured: false,
    needsUpdate: false,
    rulePath: "/Users/test/.claude/CLAUDE.md",
    ruleInstalled: false,
    binaryPath: "/usr/local/bin/computer-hud-mcp",
    binaryAvailable: true,
    restartHint: "Restart Claude Code",
  },
  {
    id: "codex",
    name: "Codex",
    configPath: "/Users/test/.codex/config.toml",
    detected: true,
    configured: false,
    needsUpdate: false,
    rulePath: "/Users/test/.codex/AGENTS.md",
    ruleInstalled: false,
    binaryPath: "/usr/local/bin/computer-hud-mcp",
    binaryAvailable: true,
    restartHint: "Restart Codex",
  },
  {
    id: "cursor",
    name: "Cursor",
    configPath: "/Users/test/.cursor/mcp.json",
    detected: true,
    configured: false,
    needsUpdate: false,
    rulePath: "/Users/test/.cursor/rules/computer-hud.mdc",
    ruleInstalled: false,
    binaryPath: "/usr/local/bin/computer-hud-mcp",
    binaryAvailable: true,
    restartHint: "Reload Cursor MCP",
  },
];

describe("getMcpAwarenessSuggestion", () => {
  it("shows a harness-agnostic setup prompt in Orca/IDEs when zero agents are connected yet", () => {
    const suggestion = getMcpAwarenessSuggestion(
      win({
        appName: "Orca",
        windowTitle: "computer-hud",
        contextLabel: "computer-hud / main · Screen-Aware Floating Agent Widget",
      }),
      BASE_CLIENTS,
      new Set()
    );
    expect(suggestion?.kind).toBe("setup");
    if (suggestion?.kind === "setup") {
      expect(suggestion.dismissKey).toBe(MCP_AWARENESS_DISMISS_KEY);
      expect(suggestion.detectedClients.map((c) => c.id)).toEqual([
        "antigravity",
        "claude-code",
        "codex",
        "cursor",
      ]);
    }
  });

  it("never nags for Codex or other harnesses in Orca once any agent (e.g. Antigravity) is already connected", () => {
    const withAntigravityConnected = BASE_CLIENTS.map((c) =>
      c.id === "antigravity" ? { ...c, configured: true } : c
    );
    const suggestion = getMcpAwarenessSuggestion(
      win({
        appName: "Orca",
        windowTitle: "computer-hud",
        contextLabel: "computer-hud / main · Screen-Aware Floating Agent Widget",
      }),
      withAntigravityConnected,
      new Set()
    );
    expect(suggestion).toBeNull();
  });

  it("flags an update ONLY when an already-configured agent drifted", () => {
    const drifted = BASE_CLIENTS.map((c) =>
      c.id === "antigravity"
        ? { ...c, configured: true, needsUpdate: true }
        : c
    );
    const suggestion = getMcpAwarenessSuggestion(
      win({ appName: "Orca", windowTitle: "computer-hud" }),
      drifted,
      new Set()
    );
    expect(suggestion).toEqual({
      kind: "update",
      dismissKey: "antigravity",
      client: drifted[0],
    });
  });

  it("never prompts in browsers, chat, or meeting apps", () => {
    expect(
      getMcpAwarenessSuggestion(
        win({ appName: "Google Chrome", windowTitle: "GitHub — Antigravity" }),
        BASE_CLIENTS,
        new Set()
      )
    ).toBeNull();
    expect(
      getMcpAwarenessSuggestion(
        win({ appName: "Slack", windowTitle: "#engineering" }),
        BASE_CLIENTS,
        new Set()
      )
    ).toBeNull();
  });

  it("respects dismissing the awareness banner", () => {
    expect(
      getMcpAwarenessSuggestion(
        win({ appName: "Cursor", windowTitle: "lib.rs — computer-hud" }),
        BASE_CLIENTS,
        new Set([MCP_AWARENESS_DISMISS_KEY])
      )
    ).toBeNull();
  });
});
