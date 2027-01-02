/// <reference types="vite/client" />
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { DevPreviewStrip } from "../components/DevPreviewTriggers";
import type { AppSettings, McpClientStatus } from "../types";

const mockApi = vi.hoisted(() => ({
  getRecentWindows: vi.fn(),
  getMcpConfigSnippet: vi.fn(),
  getMcpClientsStatus: vi.fn(),
  getMcpUsageStats: vi.fn(),
  getPipelinePerfStats: vi.fn(),
  resetPipelinePerfStats: vi.fn(),
  getAppResourceUsage: vi.fn(),
  unloadLocalAiWorker: vi.fn(),
  installMcpClient: vi.fn(),
  uninstallMcpClient: vi.fn(),
  setMcpRuleEnabled: vi.fn(),
  listWhisperModels: vi.fn(),
  deleteWhisperModel: vi.fn(),
  listAudioInputDevices: vi.fn(),
  getVoiceDatasetStats: vi.fn(),
  getPersonalLoraStatus: vi.fn(),
  startPersonalLoraTraining: vi.fn(),
  runPersonalLoraEval: vi.fn(),
  revertPersonalParakeetModel: vi.fn(),
  cancelPersonalLoraTraining: vi.fn(),
  setPersonalLoraSchedule: vi.fn(),
  onPersonalLoraStatus: vi.fn(),
  getDevRecorderStats: vi.fn(),
  onHudEvent: vi.fn(),
  pickLocalPath: vi.fn(),
  revealLocalPath: vi.fn(),
  setSettingsWindowExpanded: vi.fn(),
  applyHudWindowSizePreset: vi.fn(),
  copyToClipboard: vi.fn(),
  verifyStealth: vi.fn(),
  listInstalledTools: vi.fn(),
  reloadInstalledTools: vi.fn(),
  setToolEnabled: vi.fn(),
  openToolsFolder: vi.fn(),
  createStarterTool: vi.fn(),
  listInstalledAdapters: vi.fn(),
  resolveActiveAdapter: vi.fn(),
  reloadInstalledAdapters: vi.fn(),
  setAdapterEnabled: vi.fn(),
  openAdaptersFolder: vi.fn(),
  createStarterAdapter: vi.fn(),
  previewDictationStyle: vi.fn(),
  startOwnerVoiceCapture: vi.fn(),
  cancelOwnerVoiceCapture: vi.fn(),
  pollStylePlaygroundVoiceCapture: vi.fn(),
  finishStylePlaygroundVoiceCapture: vi.fn(),
  triggerDevPreview: vi.fn(),
  clearDevPreviews: vi.fn(),
}));

vi.mock("../lib/ipc", () => ({
  api: mockApi,
}));

import { SettingsDrawer } from "../settings/SettingsDrawer";
import myDataTabSource from "../settings/MyDataTab.tsx?raw";
import settingsDrawerSource from "../settings/SettingsDrawer.tsx?raw";
import { SETTINGS_SEARCH_INDEX } from "../settings/settingsIndex";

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
      model: "qwen3.5:4b",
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
      pasteScreenshot: "",
      modeInput: "Alt+1",
      modeAsk: "Alt+2",
      modeCall: "Alt+3",
      toggleShortcutHints: "Alt+S",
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
  rulePath: "/Users/test/.gemini/config/skills/computer-hud/SKILL.md",
  ruleInstalled: false,
  ruleNeedsUpdate: false,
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
    mockApi.getMcpUsageStats.mockResolvedValue({
      totalCalls: 3,
      lastCalledAt: "2026-12-27T05:30:00Z",
      lastTool: "list_visible_windows",
      toolCounts: { list_visible_windows: 2, capture_screen: 1 },
      connectedClients: ["antigravity"],
      slowCalls: 0,
      toolLatencies: {
        list_visible_windows: {
          calls: 2,
          avgMs: 3.2,
          p95Ms: 4.1,
          maxMs: 4.1,
          lastMs: 2.3,
          lastPayloadBytes: 1200,
          slowCalls: 0,
        },
      },
      recentSlowCalls: [],
    });
    mockApi.getPipelinePerfStats.mockResolvedValue({
      contextPipeline: {
        totalTicks: 24,
        unchangedSkips: 20,
        changedSnapshots: 4,
        redactedTicks: 0,
        ocrRuns: 2,
        ocrReused: 1,
        slowTicks: 0,
        dictationYields: 3,
        windowSize: 24,
        stages: {
          total: { avgMs: 22.4, p95Ms: 65.0, maxMs: 92.1, lastMs: 14.2, samples: 24 },
          inspect: { avgMs: 4.5, p95Ms: 9.0, maxMs: 12.0, lastMs: 3.8, samples: 24 },
          excludeWindows: { avgMs: 2.1, p95Ms: 3.5, maxMs: 4.2, lastMs: 1.9, samples: 24 },
          capture: { avgMs: 14.0, p95Ms: 35.0, maxMs: 48.0, lastMs: 8.5, samples: 24 },
          ocr: { avgMs: 180.0, p95Ms: 210.0, maxMs: 210.0, lastMs: 150.0, samples: 2 },
          redact: { avgMs: 0.4, p95Ms: 0.8, maxMs: 0.8, lastMs: 0.4, samples: 4 },
          store: { avgMs: 3.2, p95Ms: 5.1, maxMs: 5.1, lastMs: 2.9, samples: 4 },
        },
        lastTick: null,
        recentSlowTicks: [],
      },
      mcp: {
        totalCalls: 3,
        lastCalledAt: "2026-12-27T05:30:00Z",
        lastTool: "list_visible_windows",
        toolCounts: { list_visible_windows: 2, capture_screen: 1 },
        connectedClients: ["antigravity"],
        slowCalls: 0,
        toolLatencies: {
          list_visible_windows: {
            calls: 2,
            avgMs: 3.2,
            p95Ms: 4.1,
            maxMs: 4.1,
            lastMs: 2.3,
            lastPayloadBytes: 1200,
            slowCalls: 0,
          },
        },
        recentSlowCalls: [],
      },
    });
    mockApi.resetPipelinePerfStats.mockResolvedValue(undefined);
    mockApi.startOwnerVoiceCapture.mockResolvedValue(undefined);
    mockApi.cancelOwnerVoiceCapture.mockResolvedValue(undefined);
    mockApi.pollStylePlaygroundVoiceCapture.mockResolvedValue({
      recording: true,
      totalSamples: 19_200,
      durationSecs: 1.2,
      level: 0.55,
      rawText: "Open cargo dot toml",
      decodeMs: 95,
      liveStreaming: true,
    });
    mockApi.finishStylePlaygroundVoiceCapture.mockResolvedValue({
      rawText: "Open cargo dot toml and main dot rs.",
      durationSecs: 1.8,
      decodeMs: 112,
    });
    mockApi.triggerDevPreview.mockResolvedValue(
      "Triggered live Dictation + Smart Turn countdown preview."
    );
    mockApi.clearDevPreviews.mockResolvedValue(2);
    mockApi.previewDictationStyle.mockImplementation(
      async (req: {
        appName: string;
        text: string;
        defaultStyle?: string;
        appStyles?: Record<string, string>;
      }) => {
        const appLower = req.appName.trim().toLowerCase();
        const overrideEntry = Object.entries(req.appStyles ?? {}).find(
          ([k, v]) => v && v !== "auto" && appLower === k.trim().toLowerCase()
        );
        let resolvedStyle = "structured";
        let resolutionSource: "appOverride" | "defaultStyle" | "autoDetected" =
          "autoDetected";
        if (overrideEntry) {
          resolvedStyle = overrideEntry[1];
          resolutionSource = "appOverride";
        } else if (req.defaultStyle && req.defaultStyle !== "auto") {
          resolvedStyle = req.defaultStyle;
          resolutionSource = "defaultStyle";
        } else if (["slack", "messages", "discord"].some((k) => appLower.includes(k))) {
          resolvedStyle = "casual";
        } else if (
          ["orca", "vs code", "code", "cursor", "terminal"].some((k) =>
            appLower.includes(k)
          )
        ) {
          resolvedStyle = "codeLiteral";
        }
        const baseline = req.text.trim();
        const casual = baseline.replace(/\.$/, "");
        const codeLiteral = baseline
          .replace(/\bcargo dot toml\b/gi, "Cargo.toml")
          .replace(/\bmain dot rs\b/gi, "main.rs")
          .replace(/\bdot env\b/gi, ".env");
        const structured = baseline
          .replace(/\bnew paragraph\b\s*/gi, "\n\n")
          .replace(/^First\s+([^.]+)\.\s+Second\s+([^.]+)\.?/i, "1. $1.\n2. $2.");
        const allStyles = {
          off: baseline,
          casual,
          structured,
          codeLiteral,
        };
        const finalOutput =
          resolvedStyle === "off"
            ? baseline
            : resolvedStyle === "casual"
              ? casual
              : resolvedStyle === "codeLiteral"
                ? codeLiteral
                : structured;
        return {
          appName: req.appName,
          resolvedStyle,
          resolutionSource,
          baselineOutput: baseline,
          streamingOutput: finalOutput,
          finalOutput,
          styleChanged: finalOutput !== baseline,
          allStyles,
        };
      }
    );
    mockApi.getAppResourceUsage.mockResolvedValue({
      mainPid: 1001,
      mainCpuPercent: 2.4,
      mainRssBytes: 420 * 1024 * 1024,
      llmWorkerRunning: true,
      llmWorkerPid: 2002,
      llmLoadedModel: "qwen3.5-2b-q4",
      llmCpuPercent: 0.6,
      llmRssBytes: 1200 * 1024 * 1024,
      llmIdleSecs: 45,
      loadedWhisperModels: ["small.en-q5_1"],
      hotMomentCount: 3,
      hotMomentBytes: 128 * 1024,
      totalCpuPercent: 3.0,
      totalRssBytes: 1620 * 1024 * 1024,
    });
    mockApi.unloadLocalAiWorker.mockResolvedValue({
      mainPid: 1001,
      mainCpuPercent: 2.1,
      mainRssBytes: 420 * 1024 * 1024,
      llmWorkerRunning: false,
      llmWorkerPid: null,
      llmLoadedModel: null,
      llmCpuPercent: 0,
      llmRssBytes: 0,
      llmIdleSecs: null,
      loadedWhisperModels: ["small.en-q5_1"],
      hotMomentCount: 3,
      hotMomentBytes: 128 * 1024,
      totalCpuPercent: 2.1,
      totalRssBytes: 420 * 1024 * 1024,
    });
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
    mockApi.getPersonalLoraStatus.mockResolvedValue({
      toolAvailable: true,
      toolSource: "uv (tools/voice-lora)",
      running: false,
      scheduleInstalled: false,
      workDir: "/tmp/voice-lora",
      tier: "vocab_only",
      trainable: false,
      tierReason: "Collect 50 more clips to unlock Tier 1.",
      clipCount: 0,
      goldCount: 0,
      totalDurationSecs: 0,
      usingPersonalModel: false,
    });
    mockApi.onPersonalLoraStatus.mockResolvedValue(() => {});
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

    // Switch to Shortcuts tab: Attach Context is retired and Toggle HUD records cleanly
    await user.click(screen.getByRole("button", { name: "Shortcuts" }));
    expect(
      screen.queryByRole("button", { name: "Record shortcut for Attach Context" })
    ).toBeNull();
    const recorderBtn = await screen.findByRole("button", {
      name: "Record shortcut for Toggle HUD",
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
            toggleHud: "Alt+Shift+K",
          }),
        }),
        { close: false, silent: true }
      );
    });

    // Switch to Agents tab and toggle Antigravity MCP switch ON
    await user.click(screen.getByRole("button", { name: "Agents & MCP" }));
    expect(await screen.findByText(/3 calls/)).toBeInTheDocument();
    expect(screen.getByText("list_visible_windows")).toBeInTheDocument();
    const mcpSwitch = await screen.findByRole("switch", {
      name: "Toggle MCP for Antigravity",
    });
    await user.click(mcpSwitch);

    await waitFor(() => {
      expect(mockApi.installMcpClient).toHaveBeenCalledWith("antigravity", true);
    });

    // Switch to Developer tab and verify Pipeline Profiler & Latency table renders
    await user.click(screen.getByRole("button", { name: /^(Dev|Developer)$/ }));
    expect(
      await screen.findByText("Pipeline Profiler & Latency")
    ).toBeInTheDocument();
    expect(await screen.findByText("Privacy scan")).toBeInTheDocument();
    expect(screen.getByText("2.1ms")).toBeInTheDocument();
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
    expect(kwInput).toHaveValue("submit, send, send it");

    // Verify Ask HUD Wake Word defaults to "bugle", supports 1-click preset & toggle
    const wakeInput = screen.getByLabelText("Ask HUD wake word");
    expect(wakeInput).toHaveValue("bugle");
    await user.click(screen.getByRole("button", { name: /^[“"]jarvis[”"]$/i }));
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          stt: expect.objectContaining({
            wakeWord: "jarvis",
          }),
        }),
        { close: false, silent: true }
      );
    });
    await user.click(
      screen.getByRole("switch", { name: "Ask HUD Wake Word" })
    );
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          stt: expect.objectContaining({
            wakeWordEnabled: false,
          }),
        }),
        { close: false, silent: true }
      );
    });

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

  it("renders App Adapters, creates starter adapter, and toggles enablement", async () => {
    const starterAdapter = {
      manifest: {
        schemaVersion: 1,
        id: "starter.linear",
        name: "Linear Issues",
        version: "0.1.0",
        description: "Extracts Linear issue key context and disables auto-submit.",
        category: "messaging" as const,
        capabilities: ["context_enrich" as const],
        runtime: { type: "declarative" as const },
        match: {
          bundleIds: ["com.linear"],
          appNames: ["Linear"],
          urlPatterns: ["linear.app/*"],
          titleRegex: null,
          priority: 10,
        },
        context: {
          titleRegex: null,
          contextKeyTemplate: null,
          contextLabelTemplate: null,
          preferOcrOverAx: false,
          ignoreAudioCapture: false,
        },
        voice: {
          defaultRoute: "type" as const,
          alwaysOnEligible: false,
          promptStyle: "default" as const,
        },
        submit: {
          autoSubmitAllowed: false,
          submitKey: "enter" as const,
          accelerateOnSwitch: false,
        },
        hud: {
          ambientSuggestions: true,
          preferCollapsed: false,
          briefFormat: "richText" as const,
        },
        actions: [],
      },
      enabled: true,
      source: "disk" as const,
    };
    mockApi.listInstalledTools.mockResolvedValue([]);
    mockApi.listInstalledAdapters.mockResolvedValue([]);
    mockApi.resolveActiveAdapter.mockResolvedValue({
      adapterId: "orca",
      adapterName: "Orca",
      category: "codingAgent",
      score: 140,
      runtime: { type: "builtin" },
      capabilities: ["context_enrich"],
      context: { preferOcrOverAx: false, ignoreAudioCapture: false },
      voice: { defaultRoute: "auto", alwaysOnEligible: true, promptStyle: "codeTechnical" },
      submit: { autoSubmitAllowed: true, submitKey: "adapterCustom", accelerateOnSwitch: true },
      hud: { ambientSuggestions: false, preferCollapsed: false, briefFormat: "pointerSlim" },
      actions: [],
      matchedContextLabel: "computer-hud / main",
    });
    mockApi.createStarterAdapter.mockResolvedValue([starterAdapter]);
    mockApi.setAdapterEnabled.mockResolvedValue([{ ...starterAdapter, enabled: false }]);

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

    expect(await screen.findByText("Orca")).toBeInTheDocument();
    expect(screen.getByText("computer-hud / main")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Starter Adapter/i }));
    expect(mockApi.createStarterAdapter).toHaveBeenCalledTimes(1);
    expect(await screen.findByText("Linear Issues")).toBeInTheDocument();

    await user.click(
      screen.getByRole("switch", { name: "Enable Linear Issues adapter" })
    );
    expect(mockApi.setAdapterEnabled).toHaveBeenCalledWith("starter.linear", false);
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

  it("exposes manual-first Personal Voice Model (LoRA) controls and opt-in schedule in Developer tab", async () => {
    const user = userEvent.setup({ delay: null });
    const onSaveSettings = vi.fn().mockResolvedValue(undefined);
    const readyStatus = {
      toolAvailable: true,
      toolSource: "uv (tools/voice-lora)",
      running: false,
      scheduleInstalled: false,
      workDir: "/tmp/voice-lora",
      tier: "small_conservative" as const,
      trainable: true,
      tierReason: "Tier 1 ready (62 clips, 8 fixes) — conservative small.en LoRA.",
      clipCount: 62,
      goldCount: 8,
      totalDurationSecs: 410,
      promotedModelPath: "/tmp/voice-lora/models/ggml-personal-whisper.bin",
      promotedBaseModel: "openai/whisper-small.en",
      personalBaseWer: 0.142,
      personalLoraWer: 0.089,
      usingPersonalModel: false,
    };
    mockApi.getPersonalLoraStatus.mockResolvedValue(readyStatus);
    mockApi.startPersonalLoraTraining.mockResolvedValue({
      ...readyStatus,
      running: true,
      lastStatus: "running",
      lastMessage: "Training in low-memory mode…",
    });
    mockApi.setPersonalLoraSchedule.mockResolvedValue({
      ...readyStatus,
      scheduleInstalled: true,
    });

    render(
      <SettingsDrawer
        settings={createSettings()}
        permissions={{
          screenRecording: true,
          microphone: true,
          accessibility: true,
          platform: "macos",
          details: "",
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

    await user.click(screen.getByRole("button", { name: /^Developer$/i }));
    expect(
      await screen.findByText("Personal Voice Model")
    ).toBeInTheDocument();
    expect(await screen.findByText("Starter Ready")).toBeInTheDocument();
    expect(screen.getByText(/Error rate 14\.2% → 8\.9%/)).toBeInTheDocument();

    // Activate promoted personal model -> updates stt.whisperModelPath
    await user.click(screen.getByRole("button", { name: /Use Personal Model/i }));
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenCalledWith(
        expect.objectContaining({
          stt: expect.objectContaining({
            whisperModelPath:
              "/tmp/voice-lora/models/ggml-personal-whisper.bin",
          }),
        }),
        { close: false, silent: true }
      );
    });

    // Opt-in schedule toggle (off by default) calls setPersonalLoraSchedule(true, false)
    const scheduleSwitch = screen.getByRole("switch", {
      name: /Auto-retrain personal voice model while idle/i,
    });
    expect(scheduleSwitch).toHaveAttribute("aria-checked", "false");
    await user.click(scheduleSwitch);
    await waitFor(() => {
      expect(mockApi.setPersonalLoraSchedule).toHaveBeenCalledWith(true, false);
    });

    // Manual training button calls startPersonalLoraTraining
    await user.click(
      screen.getByRole("button", { name: /Train Personal Model/i })
    );
    await waitFor(() => {
      expect(mockApi.startPersonalLoraTraining).toHaveBeenCalledWith({
        allowBattery: true,
        force: false,
      });
    });
  });

  it("renders live Personal Voice Model progress bar, Run Eval button, and 3-bucket benchmark scorecard", async () => {
    const user = userEvent.setup({ delay: null });
    let onStatusCb: ((status: any) => void) | null = null;
    mockApi.onPersonalLoraStatus.mockImplementation(async (cb: (status: any) => void) => {
      onStatusCb = cb;
      return () => {};
    });

    const baseStatus = {
      toolAvailable: true,
      toolSource: "uv project (/tmp/tools/voice-lora)",
      running: false,
      scheduleInstalled: false,
      workDir: "/tmp/voice-lora",
      tier: "vocab_only" as const,
      trainable: false,
      tierReason: "Collect 5 more clips to unlock Parakeet personalization (10/15).",
      clipCount: 10,
      goldCount: 3,
      totalDurationSecs: 45,
      usingPersonalModel: false,
      backendKind: "parakeet" as const,
      evalReport: {
        evaluatedAt: "2026-12-29T20:00:00Z",
        modelId: "parakeet-tdt-0.6b-v2",
        hasPersonalModel: true,
        elapsedSecs: 8.4,
        gold: { count: 14, baseWer: 0.48, personalWer: 0.22, deltaWer: -0.26 },
        clean: { count: 15, baseWer: 0.042, personalWer: 0.040, deltaWer: -0.002 },
        canary: { count: 10, baseWer: 0.009, personalWer: 0.009, deltaWer: 0.0 },
      },
    };
    mockApi.getPersonalLoraStatus.mockResolvedValue(baseStatus);
    mockApi.runPersonalLoraEval.mockResolvedValue({
      ...baseStatus,
      running: true,
      activeJob: "eval" as const,
      progressPercent: 45,
      progressPhase: "Scoring personal fixes",
      progressMessage: "Personal fixes 6/14",
    });

    render(
      <SettingsDrawer
        settings={createSettings()}
        permissions={{
          screenRecording: true,
          microphone: true,
          accessibility: true,
          platform: "macos",
          details: "",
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
        onSaveSettings={vi.fn().mockResolvedValue(undefined)}
        onSaveSecret={vi.fn().mockResolvedValue(undefined)}
        onRefreshSessions={vi.fn().mockResolvedValue(undefined)}
        onRequestPermission={vi.fn().mockResolvedValue(undefined)}
        onClose={vi.fn()}
      />
    );

    await user.click(screen.getByRole("button", { name: /^Developer$/i }));

    // Parakeet denominator & 3-bucket eval scorecard visible even before training unlocks
    expect(await screen.findByText(/10\/15 clips/i)).toBeInTheDocument();
    const report = screen.getByTestId("personal-lora-eval-report");
    expect(report).toHaveTextContent("Personal Fixes");
    expect(report).toHaveTextContent("48.0% → 22.0%");
    expect(report).toHaveTextContent("Clean Speech");
    expect(report).toHaveTextContent("General Canary");

    // Run Eval is enabled even while vocab_only so users can benchmark their baseline anytime
    const evalBtn = screen.getByRole("button", { name: /Run Eval/i });
    expect(evalBtn).toBeEnabled();
    await user.click(evalBtn);

    await waitFor(() => {
      expect(mockApi.runPersonalLoraEval).toHaveBeenCalledTimes(1);
    });

    // Live animated progress bar & Cancel Eval button render immediately
    const bar = await screen.findByRole("progressbar", {
      name: /Voice benchmark progress/i,
    });
    expect(bar).toHaveAttribute("aria-valuenow", "45");
    expect(screen.getByText("Scoring personal fixes")).toBeInTheDocument();
    expect(screen.getByText("45%")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /Cancel Eval/i })
    ).toBeInTheDocument();

    // Streaming progress update over Tauri event advances the bar smoothly
    expect(onStatusCb).toBeTruthy();
    await waitFor(() => {
      onStatusCb?.({
        ...baseStatus,
        running: true,
        activeJob: "train",
        progressPercent: 78,
        progressPhase: "Training epoch 5/6",
        progressMessage: "Epoch 5/6 · TDT 0.91 · KL 0.04",
      });
    });
    expect(
      await screen.findByRole("progressbar", {
        name: /Personal model update progress/i,
      })
    ).toHaveAttribute("aria-valuenow", "78");
    expect(screen.getByText("78%")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /Cancel Training/i })
    ).toBeInTheDocument();
  });

  it("preserves backend-mutated adapter and tool flags when saving unrelated settings", async () => {
    const user = userEvent.setup({ delay: null });
    const onSaveSettings = vi.fn().mockResolvedValue(undefined);
    const initial = {
      ...createSettings(),
      mcpEnabled: true,
      enabledTools: ["tool-a"],
      enabledAdapters: ["adapter-a"],
      disabledAdapters: [],
      voiceAppRouting: {
        mode: "codingApps" as const,
        typeApps: [],
        askApps: [],
      },
      anchorPill: {
        enabled: true,
        highlightToAsk: true,
        ambientPill: true,
        dwellMs: 1400,
        preAnswer: true,
      },
    };

    const commonProps = {
      permissions: {
        screenRecording: true,
        microphone: true,
        accessibility: true,
        platform: "macos" as const,
        details: "",
      },
      secretStatus: {
        openai: false,
        anthropic: false,
        gemini: false,
        deepgram: false,
        openaiCompatible: false,
      },
      sessions: [],
      mcpEndpoint: "http://127.0.0.1:38421",
      mcpTokenPath: "/tmp/token",
      systemAudioBackend: "CoreAudio",
      onSaveSettings,
      onSaveSecret: vi.fn().mockResolvedValue(undefined),
      onRefreshSessions: vi.fn().mockResolvedValue(undefined),
      onRequestPermission: vi.fn().mockResolvedValue(undefined),
      onClose: vi.fn(),
    };

    const { rerender } = render(
      <SettingsDrawer settings={initial} {...commonProps} />
    );

    // Simulate backend toggling a tool/adapter/MCP/voiceAppRouting/anchorPill externally while open.
    rerender(
      <SettingsDrawer
        settings={{
          ...initial,
          mcpEnabled: false,
          enabledTools: ["tool-a", "tool-b"],
          enabledAdapters: ["adapter-a", "adapter-b"],
          disabledAdapters: ["adapter-c"],
          voiceAppRouting: {
            ...initial.voiceAppRouting,
            askApps: ["Slack"],
          },
          anchorPill: {
            ...initial.anchorPill,
            enabled: false,
          },
        }}
        {...commonProps}
      />
    );

    // Save an unrelated setting in Voice tab — must NOT revert any externally-toggled flags.
    await user.click(screen.getByRole("button", { name: /^Voice$/i }));
    const alwaysOnSwitch = screen.getByRole("switch", {
      name: /Always-On Voice Type/i,
    });
    await user.click(alwaysOnSwitch);

    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenCalledWith(
        expect.objectContaining({
          mcpEnabled: false,
          enabledTools: ["tool-a", "tool-b"],
          enabledAdapters: ["adapter-a", "adapter-b"],
          disabledAdapters: ["adapter-c"],
          voiceAppRouting: expect.objectContaining({
            askApps: ["Slack"],
          }),
          anchorPill: expect.objectContaining({
            enabled: false,
          }),
        }),
        { close: false, silent: true }
      );
    });
  });

  it("preserves external voiceAppRouting/anchorPill updates even while an unrelated save is in flight and serializes rapid local toggles", async () => {
    const user = userEvent.setup({ delay: null });
    const pendingSave: { resolve: (() => void) | null } = { resolve: null };
    const savedPayloads: AppSettings[] = [];
    const onSaveSettings = vi.fn().mockImplementation((payload: AppSettings) => {
      savedPayloads.push(payload);
      if (savedPayloads.length === 1) {
        return new Promise<void>((resolve) => {
          pendingSave.resolve = resolve;
        });
      }
      return Promise.resolve();
    });

    const initial = {
      ...createSettings(),
      voiceAppRouting: {
        mode: "codingApps" as const,
        typeApps: [] as string[],
        askApps: [] as string[],
      },
      anchorPill: {
        enabled: true,
        highlightToAsk: true,
        ambientPill: true,
        dwellMs: 1400,
        preAnswer: true,
      },
    };

    const commonProps = {
      permissions: {
        screenRecording: true,
        microphone: true,
        accessibility: true,
        platform: "macos" as const,
        details: "",
      },
      secretStatus: {
        openai: false,
        anthropic: false,
        gemini: false,
        deepgram: false,
        openaiCompatible: false,
      },
      sessions: [],
      mcpEndpoint: "http://127.0.0.1:38421",
      mcpTokenPath: "/tmp/token",
      systemAudioBackend: "CoreAudio",
      onSaveSettings,
      onSaveSecret: vi.fn().mockResolvedValue(undefined),
      onRefreshSessions: vi.fn().mockResolvedValue(undefined),
      onRequestPermission: vi.fn().mockResolvedValue(undefined),
      onClose: vi.fn(),
    };

    const { rerender } = render(
      <SettingsDrawer settings={initial} {...commonProps} />
    );

    // Trigger an unrelated immediate save that stays in flight.
    await user.click(screen.getByRole("button", { name: /^Voice$/i }));
    const alwaysOnSwitch = screen.getByRole("switch", {
      name: /Always-On Voice Type/i,
    });
    await user.click(alwaysOnSwitch);
    expect(onSaveSettings).toHaveBeenCalledTimes(1);

    // While the first save is still in flight, external voiceAppRouting + anchorPill.enabled change
    // AND the user clicks the same switch a second time (queued single-flight save).
    rerender(
      <SettingsDrawer
        settings={{
          ...initial,
          voiceAppRouting: {
            ...initial.voiceAppRouting,
            askApps: ["Discord"],
          },
          anchorPill: {
            ...initial.anchorPill,
            enabled: false,
          },
        }}
        {...commonProps}
      />
    );
    await user.click(alwaysOnSwitch);

    // Second save must NOT overlap the first (single-flight).
    expect(onSaveSettings).toHaveBeenCalledTimes(1);

    // Resolve the first save -> queued second save must fire with the latest external flags preserved.
    pendingSave.resolve?.();
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenCalledTimes(2);
    });
    expect(savedPayloads[1].voiceAppRouting?.askApps).toEqual(["Discord"]);
    expect(savedPayloads[1].anchorPill?.enabled).toBe(false);
  });

  it("does not revert a locally toggled excludeFromCapture when a queued unrelated save drains before React re-renders", async () => {
    const user = userEvent.setup({ delay: null });
    const pendingSave: { resolve: (() => void) | null } = { resolve: null };
    const savedPayloads: AppSettings[] = [];
    // Simulate App.tsx NOT re-rendering SettingsDrawer synchronously before onSaveSettings resolves.
    const onSaveSettings = vi.fn().mockImplementation((payload: AppSettings) => {
      savedPayloads.push(payload);
      if (savedPayloads.length === 1) {
        return new Promise<void>((resolve) => {
          pendingSave.resolve = resolve;
        });
      }
      return Promise.resolve();
    });

    const initial = {
      ...createSettings(),
      anchorPill: {
        enabled: true,
        highlightToAsk: true,
        ambientPill: true,
        dwellMs: 1400,
        preAnswer: true,
      },
    };

    render(
      <SettingsDrawer
        settings={initial}
        permissions={{
          screenRecording: true,
          microphone: true,
          accessibility: true,
          platform: "macos" as const,
          details: "",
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
        systemAudioBackend="CoreAudio"
        onSaveSettings={onSaveSettings}
        onSaveSecret={vi.fn().mockResolvedValue(undefined)}
        onRefreshSessions={vi.fn().mockResolvedValue(undefined)}
        onRequestPermission={vi.fn().mockResolvedValue(undefined)}
        onClose={vi.fn()}
      />
    );

    // Toggle Stealth (excludeFromCapture) ON (Save #1 starts and stays in flight).
    await user.click(screen.getByRole("button", { name: /^Privacy$/i }));
    const stealthSwitch = screen.getByRole("switch", {
      name: /Stealth Mode/i,
    });
    await user.click(stealthSwitch);
    expect(onSaveSettings).toHaveBeenCalledTimes(1);
    expect(savedPayloads[0].excludeFromCapture).toBe(true);

    // While Save #1 is in flight, toggle an unrelated switch (queues Save #2).
    const incognitoSwitch = screen.getByRole("switch", {
      name: /Pause on Incognito/i,
    });
    await user.click(incognitoSwitch);
    expect(onSaveSettings).toHaveBeenCalledTimes(1);

    // Resolve Save #1 without re-rendering props — Save #2 must preserve excludeFromCapture: true!
    pendingSave.resolve?.();
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenCalledTimes(2);
    });
    expect(savedPayloads[1].excludeFromCapture).toBe(true);
    expect(savedPayloads[1].privacy.pauseOnIncognito).toBe(false);
  });

  it("persists and immediately applies the selected HUD Window Size preset", async () => {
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
        systemAudioBackend="CoreAudio"
        onSaveSettings={onSaveSettings}
        onSaveSecret={vi.fn().mockResolvedValue(undefined)}
        onRefreshSessions={vi.fn().mockResolvedValue(undefined)}
        onRequestPermission={vi.fn().mockResolvedValue(undefined)}
        onClose={vi.fn()}
      />
    );

    const standardRadio = screen.getByTestId("hud-window-size-standard");
    const largeRadio = screen.getByTestId("hud-window-size-large");
    expect(standardRadio).toHaveAttribute("aria-checked", "true");
    expect(largeRadio).toHaveAttribute("aria-checked", "false");

    await user.click(largeRadio);

    expect(largeRadio).toHaveAttribute("aria-checked", "true");
    expect(mockApi.applyHudWindowSizePreset).toHaveBeenCalledWith("large");
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenCalled();
    });
    const lastSaved = onSaveSettings.mock.calls.at(-1)?.[0] as AppSettings;
    expect(lastSaved.hudWindowSize).toBe("large");
  });

  it("deep-links to and highlights the target setting when initialSettingId is passed", async () => {
    const { container } = render(
      <SettingsDrawer
        settings={createSettings()}
        initialTab="voice"
        initialSettingId="voice-dictation-auto-submit"
        initialSettingNonce={1}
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
        systemAudioBackend="CoreAudio"
        onSaveSettings={vi.fn().mockResolvedValue(undefined)}
        onSaveSecret={vi.fn().mockResolvedValue(undefined)}
        onRefreshSessions={vi.fn().mockResolvedValue(undefined)}
        onRequestPermission={vi.fn().mockResolvedValue(undefined)}
        onClose={vi.fn()}
      />
    );

    await waitFor(() => {
      const target = container.querySelector(
        '[data-setting-id="voice-dictation-auto-submit"]'
      );
      expect(target).not.toBeNull();
      expect(target?.className).toContain("ring-sky-400");
    });
  });

  it("displays live Memory & CPU Usage and lets the user unload or turn off the built-in local AI assistant", async () => {
    const user = userEvent.setup();
    const onSaveSettings = vi.fn().mockResolvedValue(undefined);

    render(
      <SettingsDrawer
        initialTab="models"
        settings={createSettings()}
        permissions={{
          microphone: true,
          screenRecording: true,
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
        systemAudioBackend="CoreAudio"
        onSaveSettings={onSaveSettings}
        onSaveSecret={vi.fn().mockResolvedValue(undefined)}
        onRefreshSessions={vi.fn().mockResolvedValue(undefined)}
        onRequestPermission={vi.fn().mockResolvedValue(undefined)}
        onClose={vi.fn()}
      />
    );

    await waitFor(() => {
      expect(screen.getByTestId("resource-total-ram")).toHaveTextContent(
        "1.58 GB"
      );
      expect(screen.getByTestId("resource-total-cpu")).toHaveTextContent("3.0%");
    });

    // Clicking "Unload" invokes unloadLocalAiWorker and frees worker RAM immediately
    await user.click(screen.getByRole("button", { name: "Unload" }));
    await waitFor(() => {
      expect(mockApi.unloadLocalAiWorker).toHaveBeenCalledTimes(1);
      expect(screen.getByTestId("resource-total-ram")).toHaveTextContent(
        "420 MB"
      );
    });

    // Clicking "Pause" pauses the Built-in Local AI Assistant (localChatbotEnabled: false) and shows "Resume"
    await user.click(screen.getByRole("button", { name: "Pause" }));
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenCalled();
      const saved = onSaveSettings.mock.calls.at(-1)?.[0] as AppSettings;
      expect(saved.localChatbotEnabled).toBe(false);
      expect(screen.getByRole("button", { name: "Resume" })).toBeInTheDocument();
    });

    // Clicking "Resume" re-enables it cleanly
    await user.click(screen.getByRole("button", { name: "Resume" }));
    await waitFor(() => {
      const saved = onSaveSettings.mock.calls.at(-1)?.[0] as AppSettings;
      expect(saved.localChatbotEnabled).toBe(true);
    });
  });

  it("lets users pick Default Language presets or Auto-detect in Voice settings", async () => {
    const user = userEvent.setup({ delay: null });
    const onSaveSettings = vi.fn().mockResolvedValue(undefined);
    const initial = createSettings();
    initial.stt.language = "en-US";

    render(
      <SettingsDrawer
        settings={initial}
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
    await user.type(searchBox, "default language");
    await user.click(
      await screen.findByText(/Speech-to-Text provider, language/i)
    );

    // Existing "en-US" setting normalizes cleanly to English ("en") in the selector
    const langSelect = (await screen.findByLabelText(
      "Default dictation language"
    )) as HTMLSelectElement;
    expect(langSelect.value).toBe("en");

    // Switching to Auto-detect saves stt.language = "auto" immediately
    await user.selectOptions(langSelect, "auto");
    await waitFor(() => {
      const saved = onSaveSettings.mock.calls.at(-1)?.[0] as AppSettings;
      expect(saved.stt.language).toBe("auto");
    });

    // Switching back to English saves stt.language = "en"
    await user.selectOptions(langSelect, "en");
    await waitFor(() => {
      const saved = onSaveSettings.mock.calls.at(-1)?.[0] as AppSettings;
      expect(saved.stt.language).toBe("en");
    });
  });

  it("toggles between Whisper and Parakeet TDT local speech engines and restores prior Whisper model", async () => {
    const user = userEvent.setup({ delay: null });
    const onSaveSettings = vi.fn().mockResolvedValue(undefined);
    mockApi.listWhisperModels.mockResolvedValue([
      {
        id: "large-v3-turbo-q8_0",
        label: "Large v3 Turbo Q8_0",
        filename: "ggml-large-v3-turbo-q8_0.bin",
        sizeMb: 874,
        downloaded: true,
        recommended: true,
      },
      {
        id: "parakeet-tdt-0.6b-v2",
        label: "Parakeet TDT 0.6B v2 (Fast CPU · English)",
        filename: "parakeet-tdt-0.6b-v2-int8",
        sizeMb: 616,
        downloaded: true,
        recommended: false,
      },
    ]);

    const settings = createSettings();
    settings.stt.provider = "localWhisper";
    settings.stt.model = "large-v3-turbo-q8_0";
    settings.stt.streamingModel = "small.en-q5_1";

    render(
      <SettingsDrawer
        settings={settings}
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

    const searchBox = screen.getByLabelText("Search settings");
    await user.type(searchBox, "speech-to-text");
    await user.click(
      await screen.findByText(/Speech-to-Text provider, language/i)
    );

    const parakeetRadio = await screen.findByRole("radio", {
      name: "Parakeet TDT",
    });
    await user.click(parakeetRadio);

    await waitFor(() => {
      const saved = onSaveSettings.mock.calls.at(-1)?.[0] as AppSettings;
      expect(saved.stt.model).toBe("parakeet-tdt-0.6b-v2");
      expect(saved.stt.streamingModel).toBe("same");
    });

    // While on Parakeet with a downloaded Whisper model on disk, Settings offers 1-click cleanup.
    expect(
      screen.getByText(/1 unused Whisper model on disk/i)
    ).toBeInTheDocument();

    // Flipping back to Whisper restores the prior Whisper primary & streaming model.
    const whisperRadio = screen.getByRole("radio", { name: "Whisper" });
    await user.click(whisperRadio);

    await waitFor(() => {
      const saved = onSaveSettings.mock.calls.at(-1)?.[0] as AppSettings;
      expect(saved.stt.model).toBe("large-v3-turbo-q8_0");
      expect(saved.stt.streamingModel).toBe("small.en-q5_1");
    });
  });

  it("removes unused downloaded Whisper models in one click when using Parakeet", async () => {
    const user = userEvent.setup({ delay: null });
    const parakeetOnly = [
      {
        id: "parakeet-tdt-0.6b-v2",
        label: "Parakeet TDT 0.6B v2 (English) — Recommended (~616 MB)",
        filename: "parakeet-tdt-0.6b-v2-int8",
        sizeMb: 616,
        downloaded: true,
        recommended: true,
      },
      {
        id: "small.en-q5_1",
        label: "Small Compact",
        filename: "ggml-small.en-q5_1.bin",
        sizeMb: 181,
        downloaded: false,
        recommended: false,
      },
      {
        id: "large-v3-turbo-q8_0",
        label: "Large v3 Turbo Q8_0",
        filename: "ggml-large-v3-turbo-q8_0.bin",
        sizeMb: 834,
        downloaded: false,
        recommended: true,
      },
    ];
    mockApi.listWhisperModels.mockResolvedValue([
      parakeetOnly[0],
      { ...parakeetOnly[1], downloaded: true },
      { ...parakeetOnly[2], downloaded: true },
    ]);
    mockApi.deleteWhisperModel.mockResolvedValue(parakeetOnly);

    const settings = createSettings();
    settings.stt.provider = "localWhisper";
    settings.stt.model = "parakeet-tdt-0.6b-v2";
    settings.stt.streamingModel = null;

    render(
      <SettingsDrawer
        settings={settings}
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
        onSaveSettings={vi.fn().mockResolvedValue(undefined)}
        onSaveSecret={vi.fn().mockResolvedValue(undefined)}
        onRefreshSessions={vi.fn().mockResolvedValue(undefined)}
        onRequestPermission={vi.fn().mockResolvedValue(undefined)}
        onClose={vi.fn()}
      />
    );

    const searchBox = screen.getByLabelText("Search settings");
    await user.type(searchBox, "speech-to-text");
    await user.click(
      await screen.findByText(/Speech-to-Text provider, language/i)
    );

    expect(
      await screen.findByText(/2 unused Whisper models on disk/i)
    ).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Remove unused/i }));

    await waitFor(() => {
      expect(mockApi.deleteWhisperModel).toHaveBeenCalledWith("small.en-q5_1");
      expect(mockApi.deleteWhisperModel).toHaveBeenCalledWith(
        "large-v3-turbo-q8_0"
      );
    });
  });

  it("gates Auto System Audio behind Call Recording Consent modal and exposes Legal & License controls in Privacy tab", async () => {
    const user = userEvent.setup({ delay: null });
    const onSaveSettings = vi.fn().mockResolvedValue(undefined);
    const base = createSettings();
    const initial = {
      ...base,
      dashcam: {
        ...base.dashcam!,
        autoSystemAudio: false,
        recordingConsentAcknowledged: false,
        recordingConsentAcknowledgedAt: null,
      },
    };

    render(
      <SettingsDrawer
        settings={initial}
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

    // Toggling Auto System Audio ON without consent opens the responsibility gate.
    const autoAudioToggle = screen.getByRole("switch", {
      name: "Auto-capture system audio when speech plays",
    });
    await user.click(autoAudioToggle);

    expect(screen.getByTestId("recording-consent-modal")).toBeInTheDocument();
    const confirmBtn = screen.getByTestId("recording-consent-confirm");
    expect(confirmBtn).toBeDisabled();
    expect(onSaveSettings).not.toHaveBeenCalled();

    // Cancel leaves Auto System Audio disabled and unacknowledged.
    await user.click(screen.getByTestId("recording-consent-cancel"));
    expect(
      screen.queryByTestId("recording-consent-modal")
    ).not.toBeInTheDocument();
    expect(onSaveSettings).not.toHaveBeenCalled();

    // Re-open, check responsibility box, and confirm -> persists both flags atomically.
    await user.click(autoAudioToggle);
    await user.click(screen.getByTestId("recording-consent-checkbox"));
    expect(screen.getByTestId("recording-consent-confirm")).not.toBeDisabled();
    await user.click(screen.getByTestId("recording-consent-confirm"));

    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          dashcam: expect.objectContaining({
            autoSystemAudio: true,
            recordingConsentAcknowledged: true,
          }),
        }),
        { close: false, silent: true }
      );
    });

    // Privacy tab exposes Legal links and Revoke button (which also turns off autoSystemAudio).
    await user.click(screen.getByRole("button", { name: /^Privacy$/i }));
    const legalLinks = await screen.findByTestId("legal-docs-links");
    expect(legalLinks).toHaveTextContent("Privacy Policy");
    expect(legalLinks).toHaveTextContent("Terms of Use");
    expect(legalLinks).toHaveTextContent("Third-Party Notices");
    expect(legalLinks).toHaveTextContent("MIT License");

    await user.click(screen.getByTestId("revoke-recording-consent-btn"));
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          dashcam: expect.objectContaining({
            autoSystemAudio: false,
            recordingConsentAcknowledged: false,
          }),
        }),
        { close: false, silent: true }
      );
    });
  });

  it("configures default dictation style preset and per-app style overrides in Voice tab", async () => {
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

    // Switch to Voice tab
    await user.click(screen.getByRole("button", { name: /^Voice$/i }));

    // Change default dictation style from Auto -> Code-Literal
    await user.click(screen.getByRole("radio", { name: /^Code-Literal$/i }));
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          voiceAppRouting: expect.objectContaining({
            defaultStyle: "codeLiteral",
          }),
        }),
        { close: false, silent: true }
      );
    });

    // Add a per-app style override: Slack -> Casual
    await user.type(
      screen.getByLabelText("App name for style override"),
      "Slack"
    );
    await user.selectOptions(
      screen.getByLabelText("Style preset for app override"),
      "casual"
    );
    await user.click(screen.getByRole("button", { name: "Add style override" }));

    expect(screen.getByTestId("app-style-chip-Slack")).toHaveTextContent(
      "Slack"
    );
    expect(screen.getByTestId("app-style-chip-Slack")).toHaveTextContent(
      "Casual"
    );
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          voiceAppRouting: expect.objectContaining({
            defaultStyle: "codeLiteral",
            appStyles: { Slack: "casual" },
          }),
        }),
        { close: false, silent: true }
      );
    });

    // Remove the override chip
    await user.click(
      screen.getByRole("button", { name: "Remove style override for Slack" })
    );
    expect(screen.queryByTestId("app-style-chip-Slack")).not.toBeInTheDocument();
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          voiceAppRouting: expect.objectContaining({
            appStyles: {},
          }),
        }),
        { close: false, silent: true }
      );
    });
  });

  it("previews dictation styles in the playground, supports Speak to test, and lets users turn styles Off for pure dictation", async () => {
    const user = userEvent.setup();
    const onSaveSettings = vi.fn().mockResolvedValue(undefined);
    render(
      <SettingsDrawer
        settings={createSettings()}
        permissions={{
          platform: "macos",
          accessibility: true,
          screenRecording: true,
          microphone: true,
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

    await user.click(screen.getByRole("button", { name: /^Voice$/i }));

    // Initial preview renders Code-Literal formatting for Orca and all 4 comparison cards
    await waitFor(() => {
      expect(screen.getByTestId("style-playground-output")).toHaveTextContent(
        "Open Cargo.toml and main.rs and check .env."
      );
    });
    expect(
      screen.getByTestId("style-playground-resolved-badge")
    ).toHaveTextContent("Code-Literal");
    expect(screen.getByTestId("style-compare-off")).toHaveTextContent(
      "Open cargo dot toml and main dot rs and check dot env."
    );
    expect(screen.getByTestId("style-compare-codeLiteral")).toHaveTextContent(
      "Open Cargo.toml and main.rs and check .env."
    );

    // Clicking "Chat sample" simulates Slack (Casual) and strips trailing period
    await user.click(screen.getByRole("button", { name: "Chat sample" }));
    await waitFor(() => {
      expect(
        screen.getByTestId("style-playground-resolved-badge")
      ).toHaveTextContent("Casual");
      expect(screen.getByTestId("style-playground-output")).toHaveTextContent(
        "Um, sounds good"
      );
    });

    // Clicking Speak to test streams live words + meter while recording, then finalizes on Stop
    await user.click(
      screen.getByRole("button", { name: "Speak sample into style playground" })
    );
    expect(mockApi.startOwnerVoiceCapture).toHaveBeenCalledTimes(1);
    await waitFor(() => {
      expect(
        screen.getByTestId("style-playground-live-meter")
      ).toBeInTheDocument();
      expect(screen.getByLabelText("Test dictation input")).toHaveValue(
        "Open cargo dot toml"
      );
    });
    await user.click(
      screen.getByRole("button", { name: "Stop and test spoken sample" })
    );
    await waitFor(() => {
      expect(mockApi.finishStylePlaygroundVoiceCapture).toHaveBeenCalledTimes(1);
      expect(screen.getByLabelText("Test dictation input")).toHaveValue(
        "Open cargo dot toml and main dot rs."
      );
    });

    // Clicking "Turn off for pure dictation" sets defaultStyle = "off" and disables reformatting
    await user.click(
      screen.getByRole("button", { name: "Turn off for pure dictation" })
    );
    await waitFor(() => {
      expect(onSaveSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          voiceAppRouting: expect.objectContaining({
            defaultStyle: "off",
          }),
        }),
        { close: false, silent: true }
      );
      expect(
        screen.getByTestId("style-playground-resolved-badge")
      ).toHaveTextContent("Off (Pure)");
      expect(screen.getByTestId("style-playground-output")).toHaveTextContent(
        "Open cargo dot toml and main dot rs."
      );
    });
  });

  it("exposes one-click Visual Preview Triggers and Clear previews in Developer tab", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    render(
      <SettingsDrawer
        settings={createSettings()}
        permissions={{
          platform: "macos",
          accessibility: true,
          screenRecording: true,
          microphone: true,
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
        onSaveSettings={vi.fn().mockResolvedValue(undefined)}
        onSaveSecret={vi.fn().mockResolvedValue(undefined)}
        onRefreshSessions={vi.fn().mockResolvedValue(undefined)}
        onRequestPermission={vi.fn().mockResolvedValue(undefined)}
        onClose={onClose}
      />
    );

    await user.click(screen.getByRole("button", { name: /^Developer$/i }));
    expect(screen.getByTestId("dev-preview-triggers")).toBeInTheDocument();

    // Uncheck auto-close so we can trigger and clear while staying in Developer tab
    await user.click(
      screen.getByRole("checkbox", {
        name: /Close Settings on trigger/i,
      })
    );
    await user.click(screen.getByTestId("dev-preview-btn-attention_queue"));
    expect(mockApi.triggerDevPreview).toHaveBeenCalledWith("attention_queue");
    expect(onClose).not.toHaveBeenCalled();

    // Re-enable auto-close and trigger Dictation + Smart Turn
    await user.click(
      screen.getByRole("checkbox", {
        name: /Close Settings on trigger/i,
      })
    );
    await user.click(screen.getByTestId("dev-preview-btn-dictation_smart_turn"));
    await waitFor(() => {
      expect(mockApi.triggerDevPreview).toHaveBeenCalledWith(
        "dictation_smart_turn"
      );
      expect(onClose).toHaveBeenCalledTimes(1);
    });

    // Clear previews
    await user.click(screen.getByTestId("dev-preview-clear-btn"));
    await waitFor(() => {
      expect(mockApi.clearDevPreviews).toHaveBeenCalledTimes(1);
      expect(screen.getByText("Cleared 2 preview items.")).toBeInTheDocument();
    });
  });

  it("lets developers switch preview scenarios, jump back to Developer Settings, and clear from DevPreviewStrip", async () => {
    const user = userEvent.setup();
    const onSelectScenario = vi.fn().mockResolvedValue(undefined);
    const onBackToSettings = vi.fn();
    const onClearAndExit = vi.fn().mockResolvedValue(undefined);

    render(
      <DevPreviewStrip
        activeScenario="dictation_smart_turn"
        onSelectScenario={onSelectScenario}
        onBackToSettings={onBackToSettings}
        onClearAndExit={onClearAndExit}
      />
    );

    expect(screen.getByTestId("dev-preview-strip")).toBeInTheDocument();

    await user.click(screen.getByTestId("dev-preview-chip-call_transcript"));
    expect(onSelectScenario).toHaveBeenCalledWith("call_transcript");

    await user.click(screen.getByTestId("dev-preview-back-to-settings"));
    expect(onBackToSettings).toHaveBeenCalledTimes(1);

    await user.click(screen.getByTestId("dev-preview-strip-clear"));
    expect(onClearAndExit).toHaveBeenCalledTimes(1);
  });
});

describe("Settings user-facing copy guardrails", () => {
  const BANNED_UI_JARGON =
    /\b(Smart Turn v\d+|FTS5|SQLite|Ring Buffer|GGUF|GGML|ONNX|BSD-2-Clause|Tier\s*[1-3]|LoRA|WER|VLM|AX Tree|LaunchAgent|nice 19|pre-DSP|post-DSP|JSONL|ANE|FP16|Q[3458]|Silero|prosody|beam search|trajectory ring|Local TTS|STT|OCR|VAD)\b/i;

  it("keeps SETTINGS_SEARCH_INDEX visible titles and descriptions free of internal jargon", () => {
    const violations: string[] = [];
    for (const entry of SETTINGS_SEARCH_INDEX) {
      for (const field of ["title", "description"] as const) {
        const match = entry[field].match(BANNED_UI_JARGON);
        if (match) {
          violations.push(`${entry.id}.${field}: matched "${match[0]}" in "${entry[field]}"`);
        }
      }
    }
    expect(violations).toEqual([]);
  });

  it("keeps SettingsDrawer and MyDataTab title/description props free of internal jargon", () => {
    const sources: Array<[string, string]> = [
      ["SettingsDrawer.tsx", settingsDrawerSource],
      ["MyDataTab.tsx", myDataTabSource],
    ];
    const violations: string[] = [];
    for (const [filename, src] of sources) {
      for (const m of src.matchAll(/\b(title|description)="([^"]+)"/g)) {
        const [, prop, value] = m;
        const match = value.match(BANNED_UI_JARGON);
        if (match) {
          violations.push(`${filename} ${prop}="${value}" (matched "${match[0]}")`);
        }
      }
    }
    expect(violations).toEqual([]);
  });
});
