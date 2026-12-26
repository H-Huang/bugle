import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { AppSettings, McpClientStatus } from "../types";

const mockApi = vi.hoisted(() => ({
  getRecentWindows: vi.fn(),
  getMcpConfigSnippet: vi.fn(),
  getMcpClientsStatus: vi.fn(),
  installMcpClient: vi.fn(),
  uninstallMcpClient: vi.fn(),
  setMcpRuleEnabled: vi.fn(),
  listWhisperModels: vi.fn(),
  listAudioInputDevices: vi.fn(),
  getVoiceDatasetStats: vi.fn(),
  getDevRecorderStats: vi.fn(),
  onHudEvent: vi.fn(),
  pickLocalPath: vi.fn(),
  revealLocalPath: vi.fn(),
  setSettingsWindowExpanded: vi.fn(),
  copyToClipboard: vi.fn(),
  verifyStealth: vi.fn(),
  listInstalledTools: vi.fn(),
  reloadInstalledTools: vi.fn(),
  setToolEnabled: vi.fn(),
  openToolsFolder: vi.fn(),
  createStarterTool: vi.fn(),
}));

vi.mock("../lib/ipc", () => ({
  api: mockApi,
}));

import { SettingsDrawer } from "../settings/SettingsDrawer";

function createSettings(): AppSettings {
  return {
    primaryModel: {
      provider: "openAi",
      model: "gpt-4o",
      baseUrl: null,
      temperature: 0.2,
      maxTokens: 2048,
    },
    watcherModel: {
      provider: "ollama",
      model: "qwen2.5vl:7b",
      baseUrl: "http://127.0.0.1:11434",
      temperature: 0.1,
      maxTokens: 512,
    },
    useWatcherModel: false,
    stt: {
      provider: "localWhisper",
      model: "base.en",
      language: "en",
      enableVad: false,
      vadThreshold: 0.028,
      customVocabulary: ["Tauri = Tory"],
    },
    hotkeys: {
      captureAndAsk: "CommandOrControl+Shift+A",
      toggleHud: "CommandOrControl+Shift+Space",
      toggleWatching: "CommandOrControl+Shift+W",
      toggleClickThrough: "CommandOrControl+Alt+Shift+T",
      pushToTalk: "Alt+Space",
      pasteScreenshot: "Alt+S",
      modeInput: "Alt+1",
      modeAsk: "Alt+2",
      modeCall: "Alt+3",
      toggleShortcutHints: "CommandOrControl+Shift+/",
      flagIssue: "CommandOrControl+Alt+Shift+F",
      toggleStealth: "CommandOrControl+Alt+Shift+G",
    },
    activeTarget: {
      kind: "focusedAppPaste",
      includeScreenshotPath: false,
      autoSubmit: false,
    },
    activePresetId: "default",
    inputContextMode: "codingApps",
    presets: [],
    triggerRules: [],
    privacy: {
      blockedApps: ["1Password"],
      blockedUrlPatterns: [],
      pauseOnIncognito: true,
    },
    dashcam: {
      enabled: true,
      paused: false,
      autoSystemAudio: true,
      retentionHours: 4,
      maxDiskMb: 500,
      ignoredAudioApps: ["Spotify", "Music"],
      clipsDir: null,
      saveRawAudioInClips: false,
    },
    watchingEnabled: true,
    clickThrough: false,
    excludeFromCapture: false,
    enableOcr: true,
    watchIntervalMs: 3000,
    mcpPort: 38421,
    mcpEnabled: true,
  };
}

const ANTIGRAVITY_CLIENT: McpClientStatus = {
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
};

describe("SettingsDrawer (Orca-style UI)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockApi.getRecentWindows.mockResolvedValue([
      {
        id: "w-1",
        key: "vlc",
        label: "VLC — Lecture.mp4",
        window: {
          appName: "VLC",
          windowTitle: "Lecture.mp4",
          x: 0,
          y: 0,
          width: 1440,
          height: 900,
        },
        lastSeenMs: Date.now(),
      },
    ]);
    mockApi.getMcpConfigSnippet.mockResolvedValue('{"mcpServers":{}}');
    mockApi.getMcpClientsStatus.mockResolvedValue([ANTIGRAVITY_CLIENT]);
    mockApi.installMcpClient.mockResolvedValue({
      client: { ...ANTIGRAVITY_CLIENT, configured: true, ruleInstalled: true },
      message: "Configured Antigravity MCP + rule",
    });
    mockApi.uninstallMcpClient.mockResolvedValue({
      client: { ...ANTIGRAVITY_CLIENT, configured: false, ruleInstalled: false },
      message: "Removed Antigravity MCP",
    });
    mockApi.setMcpRuleEnabled.mockResolvedValue({
      client: { ...ANTIGRAVITY_CLIENT, ruleInstalled: true },
      message: "Enabled Antigravity rule",
    });
    mockApi.listWhisperModels.mockResolvedValue([]);
    mockApi.listAudioInputDevices.mockResolvedValue([]);
    mockApi.getVoiceDatasetStats.mockResolvedValue({
      clipCount: 0,
      goldCount: 0,
      totalDurationSecs: 0,
      totalBytes: 0,
      learnedVocabCount: 0,
      correctionExampleCount: 0,
      datasetDir: "/tmp/dataset",
    });
    mockApi.getDevRecorderStats.mockResolvedValue({
      enabled: false,
      privacyPaused: false,
      ringActive: false,
      ringSeconds: 0,
      clipCount: 0,
      flagCount: 0,
      totalClipBytes: 0,
      totalFlagBytes: 0,
      recorderDir: "/tmp/dev-rec",
    });
    mockApi.onHudEvent.mockResolvedValue(() => {});
    mockApi.pickLocalPath.mockResolvedValue("/Users/test/Clips");
    mockApi.revealLocalPath.mockResolvedValue(undefined);
    mockApi.setSettingsWindowExpanded.mockResolvedValue(undefined);
  });

  it("renders removable chips for Ignored Audio Apps with quick-add suggestions and auto-saves immediately", async () => {
    const user = userEvent.setup({ delay: null });
    const onSaveSettings = vi.fn().mockResolvedValue(undefined);

    render(
      <SettingsDrawer
        settings={createSettings()}
        permissions={{
          screenRecording: true,
          microphone: true,
          accessibility: true,
          platform: "macos",
        }}
        secretStatus={{
          openai: true,
          anthropic: false,
          gemini: false,
          deepgram: false,
          openaiCompatible: false,
        }}
        sessions={[]}
        mcpEndpoint="http://127.0.0.1:38421"
        mcpTokenPath="/tmp/token"
        systemAudioBackend="ScreenCaptureKit"
        onSaveSettings={onSaveSettings}
        onSaveSecret={vi.fn().mockResolvedValue(undefined)}
        onRefreshSessions={vi.fn().mockResolvedValue(undefined)}
        onRequestPermission={vi.fn().mockResolvedValue(undefined)}
        onClose={vi.fn()}
      />
    );

    // Existing chips render with X buttons
    expect(
      screen.getByRole("button", { name: "Remove Spotify" })
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Remove Music" })
    ).toBeInTheDocument();

    // Remove a chip via X -> auto-saves immediately without closing drawer
    await user.click(screen.getByRole("button", { name: "Remove Music" }));
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          dashcam: expect.objectContaining({
            ignoredAudioApps: ["Spotify"],
          }),
        }),
        { close: false, silent: true }
      );
    });

    // Click a quick-add suggestion pill (+ Podcasts)
    await user.click(screen.getByRole("button", { name: /Podcasts/i }));
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          dashcam: expect.objectContaining({
            ignoredAudioApps: ["Spotify", "Podcasts"],
          }),
        }),
        { close: false, silent: true }
      );
    });
  });

  it("supports global settings search jumping across tabs and structured Personal Dictionary chips", async () => {
    const user = userEvent.setup({ delay: null });
    const onSaveSettings = vi.fn().mockResolvedValue(undefined);

    render(
      <SettingsDrawer
        settings={createSettings()}
        permissions={{
          screenRecording: true,
          microphone: true,
          accessibility: true,
          platform: "macos",
        }}
        secretStatus={{
          openai: false,
          anthropic: false,
          gemini: false,
          deepgram: false,
          openaiCompatible: false,
        }}
        sessions={[]}
        mcpEndpoint="http://127.0.0.1:38421"
        mcpTokenPath="/tmp/token"
        systemAudioBackend="ScreenCaptureKit"
        onSaveSettings={onSaveSettings}
        onSaveSecret={vi.fn().mockResolvedValue(undefined)}
        onRefreshSessions={vi.fn().mockResolvedValue(undefined)}
        onRequestPermission={vi.fn().mockResolvedValue(undefined)}
        onClose={vi.fn()}
      />
    );

    // Search for "dictionary" -> click result -> lands on Voice tab
    const searchBox = screen.getByLabelText("Search settings");
    await user.type(searchBox, "dictionary");
    await user.click(
      await screen.findByText(/Personal dictionary & accent accuracy/i)
    );

    // Existing chip renders parsed term + alias
    expect(
      await screen.findByRole("button", {
        name: "Remove dictionary entry Tauri",
      })
    ).toBeInTheDocument();

    // Add a structured term + alias entry
    await user.type(screen.getByLabelText("Dictionary term"), "Antigravity");
    await user.type(
      screen.getByLabelText("Heard as aliases (optional)"),
      "anti gravity"
    );
    await user.click(screen.getByRole("button", { name: /^Add$/ }));

    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          stt: expect.objectContaining({
            customVocabulary: ["Tauri = Tory", "Antigravity = anti gravity"],
          }),
        }),
        { close: false, silent: true }
      );
    });
  });

  it("records a global shortcut via keycap recorder and wires per-agent MCP switches", async () => {
    const user = userEvent.setup({ delay: null });
    const onSaveSettings = vi.fn().mockResolvedValue(undefined);

    render(
      <SettingsDrawer
        settings={createSettings()}
        permissions={{
          screenRecording: true,
          microphone: true,
          accessibility: true,
          platform: "macos",
        }}
        secretStatus={{
          openai: false,
          anthropic: false,
          gemini: false,
          deepgram: false,
          openaiCompatible: false,
        }}
        sessions={[]}
        mcpEndpoint="http://127.0.0.1:38421"
        mcpTokenPath="/tmp/token"
        systemAudioBackend="ScreenCaptureKit"
        onSaveSettings={onSaveSettings}
        onSaveSecret={vi.fn().mockResolvedValue(undefined)}
        onRefreshSessions={vi.fn().mockResolvedValue(undefined)}
        onRequestPermission={vi.fn().mockResolvedValue(undefined)}
        onClose={vi.fn()}
      />
    );

    // Switch to Shortcuts tab and record a new shortcut for Attach Context
    await user.click(screen.getByRole("button", { name: "Shortcuts" }));
    const recorderBtn = await screen.findByRole("button", {
      name: "Record shortcut for Attach Context",
    });
    await user.click(recorderBtn);
    expect(recorderBtn).toHaveTextContent("Press keys…");

    window.dispatchEvent(
      new KeyboardEvent("keydown", {
        key: "k",
        code: "KeyK",
        altKey: true,
        shiftKey: true,
        bubbles: true,
      })
    );

    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          hotkeys: expect.objectContaining({
            pasteScreenshot: "Alt+Shift+K",
          }),
        }),
        { close: false, silent: true }
      );
    });

    // Switch to Agents tab and toggle Antigravity MCP switch ON
    await user.click(screen.getByRole("button", { name: "Agents" }));
    const mcpSwitch = await screen.findByRole("switch", {
      name: "Toggle MCP for Antigravity",
    });
    await user.click(mcpSwitch);

    await waitFor(() => {
      expect(mockApi.installMcpClient).toHaveBeenCalledWith("antigravity", true);
    });
  });

  it("configures Ask mode voice send keyword via search, presets, and toggle", async () => {
    const user = userEvent.setup({ delay: null });
    const onSaveSettings = vi.fn().mockResolvedValue(undefined);

    render(
      <SettingsDrawer
        settings={createSettings()}
        permissions={{
          screenRecording: true,
          microphone: true,
          accessibility: true,
          platform: "macos",
        }}
        secretStatus={{
          openai: false,
          anthropic: false,
          gemini: false,
          deepgram: false,
          openaiCompatible: false,
        }}
        sessions={[]}
        mcpEndpoint="http://127.0.0.1:38421"
        mcpTokenPath="/tmp/token"
        systemAudioBackend="ScreenCaptureKit"
        onSaveSettings={onSaveSettings}
        onSaveSecret={vi.fn().mockResolvedValue(undefined)}
        onRefreshSessions={vi.fn().mockResolvedValue(undefined)}
        onRequestPermission={vi.fn().mockResolvedValue(undefined)}
        onClose={vi.fn()}
      />
    );

    const searchBox = screen.getByLabelText("Search settings");
    await user.type(searchBox, "keyword");
    await user.click(await screen.findByText(/Ask mode voice send keyword/i));

    const kwInput = await screen.findByLabelText("Ask send keyword");
    expect(kwInput).toHaveValue("submit, send it");

    // Click a 1-click preset ("over") -> auto-saves immediately
    await user.click(screen.getByRole("button", { name: /^[“"]over[”"]$/i }));
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          stt: expect.objectContaining({
            askSendKeyword: "over",
          }),
        }),
        { close: false, silent: true }
      );
    });

    // Toggle off -> auto-saves disabled state
    await user.click(
      screen.getByRole("switch", { name: "Voice Submit Keyword" })
    );
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          stt: expect.objectContaining({
            askSendKeywordEnabled: false,
          }),
        }),
        { close: false, silent: true }
      );
    });

    // Toggle Smart Auto-Send (Ask Mode) off -> auto-saves immediately
    const smartAutoSendSwitch = screen.getByRole("switch", {
      name: "Smart Auto-Send (Ask Mode)",
    });
    expect(smartAutoSendSwitch).toHaveAttribute("aria-checked", "true");
    await user.click(smartAutoSendSwitch);
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          stt: expect.objectContaining({
            askAutoSendEnabled: false,
          }),
        }),
        { close: false, silent: true }
      );
    });
  });

  it("manages custom tools in Settings -> Tools (create starter tool, inspect capabilities, toggle enable)", async () => {
    const starterTool = {
      manifest: {
        schemaVersion: 1,
        id: "starter.action-items",
        name: "Action Items",
        version: "1.0.0",
        description: "Extract owners, decisions, and next steps.",
        capabilities: ["transcript_read", "screen_ocr", "llm_stream", "ui_cards"] as const,
        slots: [
          {
            type: "transcriptAction" as const,
            id: "extract",
            label: "Action items",
          },
        ],
        runtime: { type: "declarative" as const },
      },
      enabled: true,
      running: false,
    };
    mockApi.listInstalledTools.mockResolvedValue([]);
    mockApi.createStarterTool.mockResolvedValue([starterTool]);
    mockApi.setToolEnabled.mockResolvedValue([{ ...starterTool, enabled: false }]);

    const user = userEvent.setup({ delay: null });
    render(
      <SettingsDrawer
        settings={createSettings()}
        initialTab="tools"
        permissions={null}
        secretStatus={{
          openai: true,
          anthropic: false,
          gemini: false,
          deepgram: false,
          openaiCompatible: false,
        }}
        sessions={[]}
        mcpEndpoint="http://127.0.0.1:38421/mcp"
        mcpTokenPath="/tmp/mcp-token"
        systemAudioBackend="ScreenCaptureKit"
        onSaveSettings={vi.fn().mockResolvedValue(undefined)}
        onSaveSecret={vi.fn().mockResolvedValue(undefined)}
        onRefreshSessions={vi.fn().mockResolvedValue(undefined)}
        onRequestPermission={vi.fn().mockResolvedValue(undefined)}
        onClose={vi.fn()}
      />
    );

    expect(
      await screen.findByText(/No custom tools installed yet/i)
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Starter Tool/i }));
    expect(mockApi.createStarterTool).toHaveBeenCalledTimes(1);
    expect(await screen.findByText("Action Items")).toBeInTheDocument();
    expect(screen.getByText("transcript_read")).toBeInTheDocument();

    await user.click(screen.getByRole("switch", { name: "Enable Action Items" }));
    expect(mockApi.setToolEnabled).toHaveBeenCalledWith(
      "starter.action-items",
      false
    );
  });

  it("exposes Focus-Armed Always-On Voice Type controls (toggle, mute, scope, idle standby) in Voice tab", async () => {
    const user = userEvent.setup({ delay: null });
    const onSaveSettings = vi.fn().mockResolvedValue(undefined);
    const onToggleAlwaysOnMute = vi.fn();

    render(
      <SettingsDrawer
        initialTab="voice"
        settings={createSettings()}
        alwaysOnVoice={{
          enabled: true,
          muted: false,
          armed: true,
          active: false,
          reason: "Armed · Orca",
        }}
        permissions={null}
        secretStatus={{
          openai: true,
          anthropic: false,
          gemini: false,
          deepgram: false,
          openaiCompatible: false,
        }}
        sessions={[]}
        mcpEndpoint="http://127.0.0.1:38421"
        mcpTokenPath="/tmp/token"
        systemAudioBackend="ScreenCaptureKit"
        onToggleAlwaysOnMute={onToggleAlwaysOnMute}
        onSaveSettings={onSaveSettings}
        onSaveSecret={vi.fn().mockResolvedValue(undefined)}
        onRefreshSessions={vi.fn().mockResolvedValue(undefined)}
        onRequestPermission={vi.fn().mockResolvedValue(undefined)}
        onClose={vi.fn()}
      />
    );

    const alwaysOnSwitch = await screen.findByRole("switch", {
      name: "Focus-Armed Always-On Voice Type",
    });
    expect(alwaysOnSwitch).toHaveAttribute("aria-checked", "true");

    // 1-click Mute Dictation button inside Always-On Voice Type settings
    const muteBtn = screen.getByTestId("settings-always-on-mute-btn");
    expect(muteBtn).toHaveTextContent("Mute Dictation");
    await user.click(muteBtn);
    expect(onToggleAlwaysOnMute).toHaveBeenCalledTimes(1);

    // Switch scope to AI & coding apps only
    await user.click(
      screen.getByRole("button", { name: /AI & coding apps only/i })
    );
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          stt: expect.objectContaining({
            alwaysOnVoiceScope: "aiAndCodingAppsOnly",
          }),
        }),
        { close: false, silent: true }
      );
    });

    // Change idle standby return window to 8s
    await user.click(screen.getByRole("button", { name: "8s" }));
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          stt: expect.objectContaining({
            alwaysOnIdleStandbySecs: 8,
          }),
        }),
        { close: false, silent: true }
      );
    });

    // Toggle Always-On OFF -> persists false
    await user.click(alwaysOnSwitch);
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          stt: expect.objectContaining({
            alwaysOnVoiceType: false,
          }),
        }),
        { close: false, silent: true }
      );
    });
  });

  it("renders Linux Voice & Input Diagnostics in Privacy tab when platform is linux", async () => {
    const user = userEvent.setup({ delay: null });
    const onRequestPermission = vi.fn().mockResolvedValue(undefined);

    render(
      <SettingsDrawer
        settings={createSettings()}
        permissions={{
          screenRecording: true,
          microphone: true,
          accessibility: false,
          platform: "linux",
          details:
            "Wayland · typing: missing (install wtype or ydotool) · clipboard: wl-copy · AT-SPI2: ready",
        }}
        secretStatus={{
          openai: false,
          anthropic: false,
          gemini: false,
          deepgram: false,
          openaiCompatible: false,
        }}
        sessions={[]}
        mcpEndpoint="http://127.0.0.1:38421"
        mcpTokenPath="/tmp/token"
        systemAudioBackend="PipeWire"
        onSaveSettings={vi.fn().mockResolvedValue(undefined)}
        onSaveSecret={vi.fn().mockResolvedValue(undefined)}
        onRefreshSessions={vi.fn().mockResolvedValue(undefined)}
        onRequestPermission={onRequestPermission}
        onClose={vi.fn()}
      />
    );

    await user.click(screen.getByRole("button", { name: /^Privacy$/i }));
    expect(
      await screen.findByText("Linux Voice & Input Diagnostics")
    ).toBeInTheDocument();
    expect(screen.getByText("Missing Tool")).toBeInTheDocument();
    expect(
      screen.getByText(/Wayland · typing: missing \(install wtype or ydotool\)/)
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Re-check Tools" }));
    expect(onRequestPermission).toHaveBeenCalledWith("accessibility");
  });
});
