import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type {
  AppSettings,
  BootstrapState,
  HudCard,
  HudEvent,
  TranscriptSegment,
} from "../types";

// ---------------------------------------------------------------------------
// In-memory mock Tauri IPC bridge so the real <App /> runs end-to-end in jsdom
// ---------------------------------------------------------------------------

type HudEventListener = (evt: HudEvent) => void;

const listeners = new Set<HudEventListener>();

function emitHudEvent(evt: HudEvent) {
  act(() => {
    for (const cb of listeners) {
      cb(evt);
    }
  });
}

function createDefaultSettings(): AppSettings {
  return {
    primaryModel: {
      provider: "openAi",
      model: "gpt-4.1-mini",
      temperature: 0.3,
      maxTokens: 1024,
    },
    watcherModel: {
      provider: "openAi",
      model: "gpt-4.1-nano",
      temperature: 0.1,
      maxTokens: 256,
    },
    useWatcherModel: false,
    stt: {
      provider: "localWhisper",
      model: "large-v3-turbo",
      streamingModel: "small.en-q5_1",
      language: "en",
      enableVad: false,
      vadThreshold: 0.025,
    },
    privacy: {
      blockedApps: [],
      blockedUrlPatterns: [],
      pauseOnIncognito: true,
    },
    activeTarget: {
      kind: "focusedAppPaste",
      includeScreenshotPath: false,
      autoSubmit: false,
    },
    hotkeys: {
      toggleHud: "CommandOrControl+Shift+Space",
      captureAndAsk: "Alt+A",
      pushToTalk: "Alt+Space",
      pasteScreenshot: "",
      modeInput: "Alt+1",
      modeAsk: "Alt+2",
      modeCall: "Alt+3",
      toggleShortcutHints: "Alt+S",
      toggleClickThrough: "Alt+T",
      toggleWatching: "Alt+W",
    },
    presets: [
      {
        id: "default",
        name: "Default",
        systemPrompt: "Be helpful",
        defaultUserPrompt: "Explain screen",
      },
    ],
    activePresetId: "default",
    triggerRules: [],
    watchIntervalMs: 4000,
    watchingEnabled: false,
    enableOcr: false,
    excludeFromCapture: false,
    clickThrough: false,
    mcpPort: 38491,
    mcpEnabled: true,
  };
}

function createBootstrap(overrides: Partial<BootstrapState> = {}): BootstrapState {
  return {
    settings: createDefaultSettings(),
    permissions: {
      screenRecording: true,
      accessibility: true,
      microphone: true,
      platform: "macos",
    },
    secretStatus: {
      openai: true,
      anthropic: false,
      gemini: false,
      deepgram: false,
      openaiCompatible: false,
    },
    cards: [],
    latestSnapshot: null,
    focusedWindow: {
      appName: "Zoom",
      windowTitle: "Weekly Architecture Sync",
      x: 0,
      y: 0,
      width: 1440,
      height: 900,
    },
    recentTranscripts: [],
    callActive: true,
    callMicActive: false,
    callAutoAnswer: false,
    mcpEndpoint: "http://127.0.0.1:38491/mcp",
    mcpTokenPath: "/tmp/token",
    systemAudioBackend: "ScreenCaptureKit",
    systemAudioSupported: true,
    ...overrides,
  };
}

const mockApi = vi.hoisted(() => ({
  getBootstrapState: vi.fn(),
  updateSettings: vi.fn(),
  setSecretKey: vi.fn(),
  listAudioInputDevices: vi.fn(),
  listWhisperModels: vi.fn(),
  downloadWhisperModel: vi.fn(),
  deleteWhisperModel: vi.fn(),
  getVoiceDatasetStats: vi.fn(),
  openVoiceDatasetFolder: vi.fn(),
  clearVoiceDataset: vi.fn(),
  clearLearnedVocabulary: vi.fn(),
  submitVoiceCorrection: vi.fn(),
  flagDictationDrop: vi.fn(),
  flagRecordMishear: vi.fn(),
  flagRecordWordCorrection: vi.fn(),
  openDictationReprosFolder: vi.fn(),
  flagDevIssue: vi.fn(),
  toggleVoiceFlag: vi.fn(),
  finishVoiceFlag: vi.fn(),
  cancelVoiceFlag: vi.fn(),
  getDevRecorderStats: vi.fn(),
  openDevRecorderFolder: vi.fn(),
  clearDevRecorderClips: vi.fn(),
  getPermissions: vi.fn(),
  requestPermission: vi.fn(),
  restartApp: vi.fn(),
  toggleStealth: vi.fn(),
  verifyStealth: vi.fn(),
  getDashcamStatus: vi.fn(),
  setDashcamPaused: vi.fn(),
  saveDashcamClip: vi.fn(),
  startDashcamSession: vi.fn(),
  stopDashcamSession: vi.fn(),
  openDashcamClip: vi.fn(),
  getToolRouteState: vi.fn(),
  setToolOverrides: vi.fn(),
  listInstalledTools: vi.fn(),
  reloadInstalledTools: vi.fn(),
  setToolEnabled: vi.fn(),
  invokeCustomToolAction: vi.fn(),
  openToolsFolder: vi.fn(),
  createStarterTool: vi.fn(),
  setCallMode: vi.fn(),
  toggleCallMic: vi.fn(),
  setCallAutoAnswer: vi.fn(),
  askCallCopilot: vi.fn(),
  inspectCallTranscript: vi.fn(),
  cancelCallInspect: vi.fn(),
  captureRecordingContextSnapshot: vi.fn(),
  saveCallTranscript: vi.fn(),
  openSavedTranscript: vi.fn(),
  clearTranscripts: vi.fn(),
  renameCallSpeaker: vi.fn(),
  mergeCallSpeakers: vi.fn(),
  discoverSessions: vi.fn(),
  captureFastPreview: vi.fn(),
  capturePreviewNow: vi.fn(),
  captureAndAsk: vi.fn(),
  executeFastActionClick: vi.fn(),
  getRecentWindows: vi.fn(),
  copyAgentBrief: vi.fn(),
  pasteContextToApp: vi.fn(),
  startVoiceRecording: vi.fn(),
  stopVoiceAndSubmit: vi.fn(),
  cancelActiveStream: vi.fn(),
  dismissCard: vi.fn(),
  clearCards: vi.fn(),
  triggerCardAction: vi.fn(),
  getMcpConfigSnippet: vi.fn(),
  getMcpClientsStatus: vi.fn(),
  installMcpClient: vi.fn(),
  uninstallMcpClient: vi.fn(),
  setMcpRuleEnabled: vi.fn(),
  pickLocalPath: vi.fn(),
  revealLocalPath: vi.fn(),
  copyToClipboard: vi.fn(),
  setCompactMode: vi.fn(),
  setSettingsWindowExpanded: vi.fn(),
  getAlwaysOnVoiceStatus: vi.fn(),
  setAlwaysOnVoiceMuted: vi.fn(),
  toggleAlwaysOnVoiceMute: vi.fn(),
  getAnchorPillState: vi.fn(),
  anchorPillSetExpanded: vi.fn(),
  anchorPillAsk: vi.fn(),
  anchorPillDismiss: vi.fn(),
  anchorPillSendToHud: vi.fn(),
  onAnchorPillState: vi.fn(),
  onAnchorPillDelta: vi.fn(),
  onHudEvent: vi.fn(),
}));

vi.mock("../lib/ipc", () => ({
  api: mockApi,
}));

// Import App after mocking ../lib/ipc
import App from "../App";

let baseTimeMs = Date.now() - 4_000;
const isoAt = (offsetMs: number) => new Date(baseTimeMs + offsetMs).toISOString();

function seg(
  id: string,
  offsetMs: number,
  text: string,
  overrides: Partial<TranscriptSegment> = {}
): TranscriptSegment {
  return {
    id,
    timestamp: isoAt(offsetMs),
    speaker: "system",
    source: "systemAudio",
    text,
    speakerId: "spk-1",
    speakerLabel: "Speaker 1",
    speakerColor: 0,
    ...overrides,
  };
}

describe("Record Mode End-to-End UI Workflows", () => {
  beforeEach(() => {
    baseTimeMs = Date.now() - 4_000;
    listeners.clear();
    vi.clearAllMocks();

    mockApi.listInstalledTools.mockResolvedValue([]);
    mockApi.invokeCustomToolAction.mockResolvedValue(undefined);
    mockApi.executeFastActionClick.mockResolvedValue(undefined);
    mockApi.getAnchorPillState.mockResolvedValue(null);
    mockApi.anchorPillSetExpanded.mockResolvedValue(null);
    mockApi.anchorPillAsk.mockResolvedValue(null);
    mockApi.anchorPillDismiss.mockResolvedValue(undefined);
    mockApi.anchorPillSendToHud.mockResolvedValue(undefined);
    mockApi.onAnchorPillState.mockResolvedValue(() => {});
    mockApi.onAnchorPillDelta.mockResolvedValue(() => {});
    mockApi.getBootstrapState.mockResolvedValue(createBootstrap());
    mockApi.discoverSessions.mockResolvedValue([]);
    mockApi.getPermissions.mockResolvedValue({
      screenRecording: true,
      accessibility: true,
      microphone: true,
    });
    mockApi.updateSettings.mockImplementation(async (s: AppSettings) => s);
    mockApi.getDashcamStatus.mockResolvedValue({
      enabled: true,
      paused: false,
      autoSystemAudio: true,
      systemAudioActive: true,
      activeSessionId: null,
      activeSessionTitle: null,
      activeSessionStartedAt: null,
      snapshotCount: 12,
      transcriptCount: 4,
      oldestTs: isoAt(-10_000),
      newestTs: isoAt(0),
      diskBytes: 2_500_000,
      retentionHours: 4,
      maxDiskMb: 500,
    });
    mockApi.setDashcamPaused.mockImplementation(async (paused: boolean) => ({
      enabled: true,
      paused,
      autoSystemAudio: true,
      systemAudioActive: !paused,
      activeSessionId: null,
      activeSessionTitle: null,
      activeSessionStartedAt: null,
      snapshotCount: 12,
      transcriptCount: 4,
      oldestTs: isoAt(-10_000),
      newestTs: isoAt(0),
      diskBytes: 2_500_000,
      retentionHours: 4,
      maxDiskMb: 500,
    }));
    mockApi.saveDashcamClip.mockImplementation(
      async (args: { lastMinutes: number; title?: string | null }) => ({
        id: "clip-1",
        title: args.title || `Dashcam Clip (last ${args.lastMinutes}m)`,
        kind: "retroactive",
        startedAt: isoAt(-args.lastMinutes * 60_000),
        endedAt: isoAt(0),
        folderPath: "/Users/test/Documents/Computer HUD/Clips/2026-12-25_clip-1",
        markdownPath:
          "/Users/test/Documents/Computer HUD/Clips/2026-12-25_clip-1/timeline.md",
        snapshotCount: 8,
        transcriptCount: 3,
        frameCount: 5,
      })
    );
    mockApi.startDashcamSession.mockImplementation(async (title?: string | null) => ({
      enabled: true,
      paused: false,
      autoSystemAudio: true,
      systemAudioActive: true,
      activeSessionId: "sess-1",
      activeSessionTitle: title || "Pinned Session",
      activeSessionStartedAt: new Date().toISOString(),
      snapshotCount: 12,
      transcriptCount: 4,
      oldestTs: isoAt(-10_000),
      newestTs: isoAt(0),
      diskBytes: 2_500_000,
      retentionHours: 4,
      maxDiskMb: 500,
    }));
    mockApi.stopDashcamSession.mockResolvedValue({
      id: "sess-1",
      title: "Zoom — Weekly Architecture Sync",
      kind: "session",
      startedAt: isoAt(-60_000),
      endedAt: isoAt(0),
      folderPath: "/Users/test/Documents/Computer HUD/Clips/2026-12-25_sess-1",
      markdownPath:
        "/Users/test/Documents/Computer HUD/Clips/2026-12-25_sess-1/timeline.md",
      snapshotCount: 14,
      transcriptCount: 6,
      frameCount: 9,
    });
    mockApi.openDashcamClip.mockResolvedValue(undefined);
    mockApi.getToolRouteState.mockResolvedValue(null);
    mockApi.setToolOverrides.mockResolvedValue(null);
    mockApi.toggleCallMic.mockResolvedValue(true);
    mockApi.setCallAutoAnswer.mockImplementation(async (enabled: boolean) => enabled);
    mockApi.askCallCopilot.mockResolvedValue(undefined);
    mockApi.captureAndAsk.mockResolvedValue(undefined);
    mockApi.getRecentWindows.mockResolvedValue([]);
    mockApi.pickLocalPath.mockResolvedValue(null);
    mockApi.revealLocalPath.mockResolvedValue(undefined);
    mockApi.setSettingsWindowExpanded.mockResolvedValue(undefined);
    mockApi.copyAgentBrief.mockResolvedValue({
      brief: "Prompt\n\n[HUD Context | App: Computer HUD]",
      decision: {
        window: { kind: "hud" },
        windowLabel: "Computer HUD",
        attachPageHeader: true,
        attachScreenshot: true,
        attachContextJson: false,
        transcript: "none",
        confidence: 0.95,
        ambiguous: false,
        reason: "Prompt explicitly references Computer HUD",
        source: "localRules",
      },
      screenshotPath: "/tmp/hud-snap.png",
    });
    mockApi.pasteContextToApp.mockResolvedValue(undefined);
    mockApi.getMcpClientsStatus.mockResolvedValue([]);
    mockApi.installMcpClient.mockResolvedValue({
      client: {
        id: "antigravity",
        name: "Antigravity",
        configPath: "/Users/test/.gemini/config/mcp_config.json",
        detected: true,
        configured: true,
        needsUpdate: false,
        rulePath: "/Users/test/.gemini/config/rules/computer-hud.md",
        ruleInstalled: true,
        binaryPath: "/usr/local/bin/computer-hud-mcp",
        binaryAvailable: true,
        restartHint: "Start a new chat or reload MCP servers in Antigravity to activate.",
      },
      message:
        "Enabled Computer HUD MCP + auto-context rule for Antigravity. Start a new chat or reload MCP servers in Antigravity to activate.",
    });
    mockApi.getMcpConfigSnippet.mockResolvedValue('{"mcpServers":{}}');
    mockApi.uninstallMcpClient.mockResolvedValue({
      client: {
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
        restartHint: "Start a new chat or reload MCP servers in Antigravity to activate.",
      },
      message: "Removed Computer HUD MCP from Antigravity.",
    });
    mockApi.setMcpRuleEnabled.mockResolvedValue({
      client: {
        id: "antigravity",
        name: "Antigravity",
        configPath: "/Users/test/.gemini/config/mcp_config.json",
        detected: true,
        configured: true,
        needsUpdate: false,
        rulePath: "/Users/test/.gemini/config/rules/computer-hud.md",
        ruleInstalled: true,
        binaryPath: "/usr/local/bin/computer-hud-mcp",
        binaryAvailable: true,
        restartHint: "Start a new chat or reload MCP servers in Antigravity to activate.",
      },
      message: "Enabled always-on auto-context rule for Antigravity.",
    });
    mockApi.clearTranscripts.mockResolvedValue(undefined);
    mockApi.captureRecordingContextSnapshot.mockResolvedValue({
      appName: "Zoom",
      windowTitle: "Weekly Architecture Sync",
      url: "https://docs.example.com/arch-sync",
      capturedAt: isoAt(1_000),
      text: "Redis cluster migration plan and p99 target.",
    });
    mockApi.saveCallTranscript.mockResolvedValue({
      fileName: "2026-12-25_11-40-00_zoom-weekly-architecture-sync.md",
      path: "/Users/test/Documents/Computer HUD/Transcripts/2026-12-25_11-40-00_zoom-weekly-architecture-sync.md",
      sectionCount: 1,
      flagCount: 0,
      pageContextCount: 1,
    });
    mockApi.openSavedTranscript.mockResolvedValue(undefined);
    mockApi.setCallMode.mockResolvedValue(false);
    mockApi.cancelCallInspect.mockResolvedValue(undefined);
    mockApi.copyToClipboard.mockResolvedValue(undefined);
    mockApi.setCompactMode.mockResolvedValue(undefined);
    mockApi.renameCallSpeaker.mockImplementation(
      async (_speakerId: string, label: string) => label
    );
    mockApi.mergeCallSpeakers.mockResolvedValue("Speaker 1");
    mockApi.flagRecordMishear.mockResolvedValue({
      id: "mishear-1",
      audioSeconds: 18.4,
    });
    mockApi.inspectCallTranscript.mockImplementation(
      async (args: { segmentId: string; lens: string }) => {
        const cardId = `inspect-${args.segmentId}-${args.lens}`;
        const card: HudCard = {
          id: cardId,
          title: `Transcript · ${args.lens}`,
          markdown: `### Deep Dive (${args.lens})\n- Explained clearly.`,
          source: `call-inspect:${args.segmentId}:${args.lens}`,
          status: "done",
          createdAt: isoAt(5_000),
          updatedAt: isoAt(5_000),
          actions: [],
        };
        queueMicrotask(() => emitHudEvent({ type: "cardUpserted", data: card }));
        return cardId;
      }
    );
    mockApi.onHudEvent.mockImplementation(async (cb: HudEventListener) => {
      listeners.add(cb);
      return () => {
        listeners.delete(cb);
      };
    });
  });

  it("starts quiet with Auto OFF and merges same-speaker chunks + inline interim seamlessly", async () => {
    render(<App />);

    await screen.findByTestId("record-transcript-viewport");
    // In Transcript mode with no answer cards below, the transcript expands to fill the HUD body
    // instead of leaving an empty placeholder feed below it.
    expect(screen.queryByText("Recording transcript is live")).not.toBeInTheDocument();

    // Auto button exists and starts OFF (no automatic AI calls even when questions arrive)
    const autoBtn = screen.getByRole("button", {
      name: /Toggle automatic question answering/i,
    });
    expect(autoBtn.title).toMatch(/Auto-assist OFF/i);

    // Layout stability before speech arrives: flexible fill-height viewport (never clips PromptBar) +
    // stable scrollbar gutter, pre-mounted hint strip, and pre-mounted (disabled) Copy/Clear controls.
    const viewport = screen.getByTestId("record-transcript-viewport");
    expect(viewport.className).toContain("min-h-0");
    expect(viewport.className).toContain("flex-1");
    expect(viewport.className).toContain("hud-scroll-stable");
    expect(
      screen.getByText(/Click any line to ask, critique, or explain/i)
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Copy full transcript" })
    ).toBeDisabled();
    expect(
      screen.getByRole("button", { name: "Clear transcript" })
    ).toBeDisabled();

    // Emit two consecutive chunks from Speaker 1 within a continuous turn
    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("seg-1", 0, "Can we cut Redis p99 latency"),
    });
    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("seg-2", 3_500, "before the Friday release?"),
    });

    // Both chunks merge seamlessly into 1 section and header actions enable without shifting layout
    await screen.findByText(
      "Can we cut Redis p99 latency before the Friday release?"
    );
    expect(screen.getByText("1 section")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Copy full transcript" })
    ).toBeEnabled();
    expect(
      screen.getByRole("button", { name: "Clear transcript" })
    ).toBeEnabled();

    // Zero automatic Copilot calls were triggered
    expect(mockApi.askCallCopilot).not.toHaveBeenCalled();
    expect(mockApi.captureAndAsk).not.toHaveBeenCalled();

    // Live interim caption with rolling overlap appends inline without duplicating "Friday release"
    // and without flashing a highlight border/background on the row.
    emitHudEvent({
      type: "callTranscriptInterim",
      data: {
        speaker: "system",
        text: "Friday release and keep memory flat",
        latencyMs: 38,
      },
    });
    const inlineTail = await screen.findByText("and keep memory flat");
    expect(screen.getByText("38ms")).toBeInTheDocument();
    const liveRow = inlineTail.closest("[data-segment-id]") as HTMLElement;
    expect(liveRow.className).toContain("border-transparent");
    expect(liveRow.className).not.toContain("bg-emerald-500/");
    expect(inlineTail.className).not.toContain("italic");

    // Standalone user interim renders in the exact same unhighlighted chrome as confirmed rows
    emitHudEvent({
      type: "callTranscriptInterim",
      data: {
        speaker: "user",
        text: "Yes, I will benchmark",
        latencyMs: 41,
      },
    });
    const userDraft = await screen.findByText("Yes, I will benchmark");
    const userDraftRow = userDraft.closest("[data-segment-id]") as HTMLElement;
    expect(userDraftRow.className).toContain("border-transparent");
    expect(userDraftRow.className).not.toContain("bg-sky-500/");
    expect(userDraft.className).not.toContain("italic");

    // Different speaker ("You") confirms cleanly in place
    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("seg-3", 5_000, "Yes, I will benchmark pipelining today.", {
        speaker: "user",
        source: "vad",
        speakerId: null,
        speakerLabel: null,
        speakerColor: null,
      }),
    });
    await screen.findByText("Yes, I will benchmark pipelining today.");
    expect(screen.getByText("2 sections")).toBeInTheDocument();
  });

  it("supports flagging sections and phrases, filtering Flagged, and passing flags into Q&A", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("seg-1", 0, "We saw a 450ms spike on the checkout Redis shard."),
    });
    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("seg-2", 7_000, "Let us review the Q4 hiring budget next."),
    });

    await screen.findByText("We saw a 450ms spike on the checkout Redis shard.");
    await screen.findByText("Let us review the Q4 hiring budget next.");

    // 1. Flag the first section via its row flag button (zero AI calls)
    const flagButtons = screen.getAllByRole("button", { name: "Flag section" });
    await user.click(flagButtons[0]);

    expect(mockApi.askCallCopilot).not.toHaveBeenCalled();
    expect(mockApi.captureAndAsk).not.toHaveBeenCalled();

    // Filter pill, Flagged (1) action button, and PromptBar context banner all appear
    expect(
      screen.getAllByRole("button", { name: "Flagged (1)" })
    ).toHaveLength(2);
    expect(
      screen.getByText(/1 flagged excerpt attached to your next question/i)
    ).toBeInTheDocument();

    // 2. Highlight a specific phrase inside section 2 and click Flag
    const sec2Node = screen.getByText("Let us review the Q4 hiring budget next.");
    const textNode = sec2Node.firstChild!;
    const range = document.createRange();
    range.setStart(textNode, 18); // "Q4 hiring budget"
    range.setEnd(textNode, 34);
    const sel = window.getSelection()!;
    sel.removeAllRanges();
    sel.addRange(range);
    fireEvent.mouseUp(document);

    const phraseFlagBtn = await screen.findByTitle(
      /Bookmark this phrase \(no AI call yet\)/i
    );
    await user.click(phraseFlagBtn);

    // Inline amber <mark> highlights the flagged phrase inside the section
    const marks = document.querySelectorAll("mark");
    expect(marks).toHaveLength(1);
    expect(marks[0].textContent).toBe("Q4 hiring budget");

    // 3. Switch filter to Flagged (2) and verify Copy copies only flagged items
    const flagged2Btns = screen.getAllByRole("button", { name: "Flagged (2)" });
    expect(flagged2Btns).toHaveLength(2);
    const flaggedFilterPill = flagged2Btns.find((b) => !b.title)!;
    await user.click(flaggedFilterPill);
    const copyBtn = screen.getByRole("button", { name: "Copy flagged excerpts" });
    await user.click(copyBtn);
    expect(mockApi.copyToClipboard).toHaveBeenCalledWith(
      expect.stringContaining("Q4 hiring budget")
    );

    // 4. Ask a custom question via PromptBar -> sends both flagged excerpts!
    const input = screen.getByLabelText("Prompt input");
    await user.type(input, "Explain both flagged items{Enter}");
    await waitFor(() => {
      expect(mockApi.captureAndAsk).toHaveBeenCalledWith(
        "Explain both flagged items",
        [
          "Speaker 1: We saw a 450ms spike on the checkout Redis shard.",
          "Speaker 1: Q4 hiring budget",
        ]
      );
    });

    // 5. Click the on-demand Flagged (2) action button -> calls askCallCopilot("flagged", [...])
    const actionButtons = screen.getAllByRole("button", { name: /Flagged \(2\)/i });
    const explainFlaggedBtn = actionButtons.find((b) =>
      b.title.includes("Break down all flagged")
    )!;
    await user.click(explainFlaggedBtn);
    expect(mockApi.askCallCopilot).toHaveBeenCalledWith("flagged", [
      "Speaker 1: We saw a 450ms spike on the checkout Redis shard.",
      "Speaker 1: Q4 hiring budget",
    ]);

    // Simulate streamed Record Q&A card arriving and rendering in the feed
    emitHudEvent({
      type: "cardUpserted",
      data: {
        id: "card-qa-1",
        title: "Record · Flagged Breakdown (gpt-4.1-mini)",
        markdown: "### Flagged Moments Explained\n- Redis shard p99 spike.",
        source: "call:flagged",
        status: "done",
        createdAt: isoAt(9_000),
        updatedAt: isoAt(9_000),
        actions: [],
      },
    });
    await screen.findByText("Flagged Recap");
    await screen.findByText(/Redis shard p99 spike/i);
  });

  it("expands inline action tray on section click (no auto-AI), runs Critique or custom question, switches lenses, and closes on Esc", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("seg-10", 0, "Zero-copy ring buffers avoid GC pauses."),
    });
    const rowText = await screen.findByText(
      "Zero-copy ring buffers avoid GC pauses."
    );

    // 1. Click section -> expands inline action tray with zero AI calls yet
    await user.click(rowText);
    await screen.findByLabelText("Transcript text actions");
    expect(mockApi.inspectCallTranscript).not.toHaveBeenCalled();
    expect(screen.queryByText("Deep-Dive Reader")).not.toBeInTheDocument();

    // 2. Pick "Critique" -> opens Deep-Dive Reader directly on the critique lens
    await user.click(screen.getByRole("button", { name: "Critique" }));
    await screen.findByText("Deep-Dive Reader");
    expect(mockApi.inspectCallTranscript).toHaveBeenCalledWith(
      expect.objectContaining({
        segmentId: "seg-10",
        excerpt: "Zero-copy ring buffers avoid GC pauses.",
        lens: "critique",
      })
    );
    await screen.findByText(/Deep Dive \(critique\)/i);

    // 3. Switch lens to "Risks" inside the Deep-Dive Reader
    await user.click(screen.getByRole("button", { name: "Risks" }));
    expect(mockApi.inspectCallTranscript).toHaveBeenCalledWith(
      expect.objectContaining({
        segmentId: "seg-10",
        lens: "risks",
      })
    );

    // 4. Submit a custom follow-up question inside the Deep-Dive Reader
    const followUp = screen.getByPlaceholderText(
      /Ask more about this part of the recording/i
    );
    await user.type(followUp, "How does this compare to channels?{Enter}");
    await waitFor(() => {
      expect(mockApi.inspectCallTranscript).toHaveBeenCalledWith(
        expect.objectContaining({
          segmentId: "seg-10",
          lens: "custom",
          customQuestion: "How does this compare to channels?",
        })
      );
    });

    // 5. Pressing Escape closes the Deep-Dive Reader cleanly
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => {
      expect(screen.queryByText("Deep-Dive Reader")).not.toBeInTheDocument();
    });

    // 6. Click section again and ask a custom question directly from the inline tray
    await user.click(
      screen.getByText("Zero-copy ring buffers avoid GC pauses.")
    );
    const inlineInput = await screen.findByLabelText(
      "Ask or instruct about this excerpt"
    );
    await user.type(inlineInput, "What is the biggest flaw with this claim?{Enter}");
    await waitFor(() => {
      expect(mockApi.inspectCallTranscript).toHaveBeenCalledWith(
        expect.objectContaining({
          segmentId: "seg-10",
          excerpt: "Zero-copy ring buffers avoid GC pauses.",
          lens: "custom",
          customQuestion: "What is the biggest flaw with this claim?",
        })
      );
    });
    await screen.findByText("Deep-Dive Reader");
  });

  it("renames & merges diarized speakers and re-merges adjacent sections automatically", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("s1", 0, "First part of the thought", {
        speakerId: "spk-1",
        speakerLabel: "Speaker 1",
        speakerColor: 0,
      }),
    });
    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("s2", 2_000, "second part misclustered briefly", {
        speakerId: "spk-2",
        speakerLabel: "Speaker 2",
        speakerColor: 1,
      }),
    });

    await screen.findByText("2 sections");

    // Click Speaker 1 badge -> rename to "Alice"
    await user.click(screen.getByRole("button", { name: "Speaker 1" }));
    const nameInput = screen.getByPlaceholderText(/Name speaker/i);
    await user.clear(nameInput);
    await user.type(nameInput, "Alice");
    await user.click(screen.getByRole("button", { name: "Save" }));
    expect(mockApi.renameCallSpeaker).toHaveBeenCalledWith("spk-1", "Alice");

    emitHudEvent({
      type: "speakerRenamed",
      data: { speakerId: "spk-1", label: "Alice" },
    });
    await screen.findByRole("button", { name: "Alice" });

    // Click Speaker 2 badge -> merge into Alice -> backend emits speakersMerged -> sections collapse to 1!
    await user.click(screen.getByRole("button", { name: "Speaker 2" }));
    const mergeBtn = screen.getByTitle(/Combine Speaker 2 into Alice/i);
    await user.click(mergeBtn);
    expect(mockApi.mergeCallSpeakers).toHaveBeenCalledWith("spk-2", "spk-1");

    emitHudEvent({
      type: "speakersMerged",
      data: {
        sourceId: "spk-2",
        targetId: "spk-1",
        targetLabel: "Alice",
        targetColor: 0,
      },
    });
    await screen.findByText(
      "First part of the thought second part misclustered briefly"
    );
    expect(screen.getByText("1 section")).toBeInTheDocument();
  });

  it("supports reporting misheard audio and clearing transcripts + flags cleanly", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("s1", 0, "Deploy cargo clippy to prod"),
    });
    await screen.findByText("Deploy cargo clippy to prod");

    // Open mishear report composer and submit note
    const bugBtns = screen.getAllByRole("button", {
      name: "Report misheard audio to watcher",
    });
    await user.click(bugBtns[0]);
    const noteInput = screen.getByPlaceholderText(/What was actually said/i);
    await user.type(noteInput, "I said cargo check{Enter}");
    await waitFor(() => {
      expect(mockApi.flagRecordMishear).toHaveBeenCalledWith({
        expectedNote: "I said cargo check",
        excerpt: null,
      });
    });
    await screen.findByText(/Issue flagged \(18.4s\)/i);

    // Flag section then click Clear transcript -> clears both transcript and flags
    await user.click(screen.getByRole("button", { name: "Flag section" }));
    expect(
      screen.getAllByRole("button", { name: "Flagged (1)" })
    ).toHaveLength(2);

    await user.click(screen.getByRole("button", { name: "Clear transcript" }));
    expect(mockApi.clearTranscripts).toHaveBeenCalledTimes(1);
    await screen.findByText("Waiting for speech...");
    expect(
      screen.queryByRole("button", { name: /Flagged \(1\)/i })
    ).not.toBeInTheDocument();
  });

  it("copies slim agent briefs from PromptBar without rendering auto-context chip clutter", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    const input = screen.getByLabelText("Prompt input");
    expect(
      screen.queryByRole("button", { name: "Context attachment mode" })
    ).not.toBeInTheDocument();

    await user.type(input, "in the HUD, the recording is jittery");

    // 1-click Copy Brief invokes copyAgentBrief with the current draft and shows confirmation toast
    await user.click(screen.getByRole("button", { name: "Copy agent brief" }));
    await waitFor(() => {
      expect(mockApi.copyAgentBrief).toHaveBeenCalledWith({
        prompt: "in the HUD, the recording is jittery",
        flaggedExcerpts: [],
        contextOverride: null,
      });
    });
    await screen.findByText(/Copied agent brief \(Computer HUD · Snap\)/i);

    await user.type(input, "{Enter}");
    await waitFor(() => {
      expect(mockApi.captureAndAsk).toHaveBeenCalledWith(
        "in the HUD, the recording is jittery",
        []
      );
    });
  });

  it("saves the recording transcript to Markdown, updates the same file on re-save, and opens/reveals it", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    const saveBtn = screen.getByRole("button", { name: "Save transcript" });
    expect(saveBtn).toBeDisabled();

    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("s1", 0, "Let's migrate the cache cluster on Tuesday."),
    });
    await screen.findByText("Let's migrate the cache cluster on Tuesday.");
    expect(saveBtn).toBeEnabled();

    // Flag the section before saving
    await user.click(screen.getByRole("button", { name: "Flag section" }));

    // First save creates a new Markdown file with focused window context & flags
    await user.click(saveBtn);
    await waitFor(() => {
      expect(mockApi.saveCallTranscript).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Zoom — Weekly Architecture Sync",
          context: "Zoom — Weekly Architecture Sync",
          includePageContext: true,
          sections: [
            expect.objectContaining({
              speakerLabel: "Speaker 1",
              text: "Let's migrate the cache cluster on Tuesday.",
            }),
          ],
          flaggedExcerpts: [
            {
              speakerLabel: "Speaker 1",
              text: "Let's migrate the cache cluster on Tuesday.",
              isPhrase: false,
            },
          ],
          existingFileName: null,
        })
      );
    });

    await screen.findByText(
      /Saved 2026-12-25_11-40-00_zoom-weekly-architecture-sync\.md/i
    );

    // Open and Folder buttons invoke openSavedTranscript appropriately
    await user.click(screen.getByRole("button", { name: "Open" }));
    expect(mockApi.openSavedTranscript).toHaveBeenCalledWith({
      fileName: "2026-12-25_11-40-00_zoom-weekly-architecture-sync.md",
      reveal: false,
    });

    await user.click(screen.getByRole("button", { name: "Folder" }));
    expect(mockApi.openSavedTranscript).toHaveBeenCalledWith({
      fileName: "2026-12-25_11-40-00_zoom-weekly-architecture-sync.md",
      reveal: true,
    });

    // Adding more speech and saving again updates the same session file
    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("s2", 4_500, "Sounds good, I'll handle the runbook.", {
        speaker: "user",
        source: "vad",
        speakerId: "you",
        speakerLabel: "You",
        speakerColor: null,
      }),
    });
    await screen.findByText("Sounds good, I'll handle the runbook.");

    await user.click(saveBtn);
    await waitFor(() => {
      expect(mockApi.saveCallTranscript).toHaveBeenLastCalledWith(
        expect.objectContaining({
          existingFileName:
            "2026-12-25_11-40-00_zoom-weekly-architecture-sync.md",
          sections: [
            expect.objectContaining({ speakerLabel: "Speaker 1" }),
            expect.objectContaining({
              speakerLabel: "You",
              text: "Sounds good, I'll handle the runbook.",
            }),
          ],
        })
      );
    });
  });

  it("supports timed recording with page context capture and auto-saves + stops on Save & Stop", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    // Open Timer popover and start a 5m timed recording with Page context ON
    const timerBtn = screen.getByRole("button", {
      name: "Timed recording and page context capture",
    });
    await user.click(timerBtn);
    expect(screen.getByText(/Page context ON/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "5m" }));
    await waitFor(() => {
      expect(mockApi.captureRecordingContextSnapshot).toHaveBeenCalledTimes(1);
    });

    // Live transcript arrives during timed recording
    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("t1", 0, "Walk through the Redis cluster diagram on screen."),
    });
    await screen.findByText("Walk through the Redis cluster diagram on screen.");

    // Open timer controls and click Save & Stop -> saves transcript + page contexts and stops Record Mode
    await user.click(timerBtn);
    expect(screen.getByText(/1 page/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Save & Stop/i }));
    await waitFor(() => {
      expect(mockApi.saveCallTranscript).toHaveBeenCalledWith(
        expect.objectContaining({
          includePageContext: true,
          pageContexts: [
            expect.objectContaining({
              appName: "Zoom",
              url: "https://docs.example.com/arch-sync",
              text: "Redis cluster migration plan and p99 target.",
            }),
          ],
          sections: [
            expect.objectContaining({
              text: "Walk through the Redis cluster diagram on screen.",
            }),
          ],
        })
      );
    });
    expect(mockApi.setCallMode).toHaveBeenCalledWith(false);

    // Simulate backend emitting callStateChanged(active: false) -> post-stop banner remains visible!
    emitHudEvent({
      type: "callStateChanged",
      data: {
        active: false,
        micActive: false,
        autoAnswer: false,
        level: 0,
        message: null,
      },
    });
    await screen.findByText(
      /Saved 2026-12-25_11-40-00_zoom-weekly-architecture-sync\.md/i
    );
    await user.click(screen.getByRole("button", { name: "Open" }));
    expect(mockApi.openSavedTranscript).toHaveBeenCalledWith({
      fileName: "2026-12-25_11-40-00_zoom-weekly-architecture-sync.md",
      reveal: false,
    });
  });

  it("hides click/context-switch cards in Input Activity Log by default and shows them when enabled in settings", async () => {
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: false,
        cards: [
          {
            id: "dict-1",
            title: "Live Dictation",
            markdown: "Let's ship the release notes today.",
            source: "live-dictation",
            status: "done",
            createdAt: isoAt(0),
            updatedAt: isoAt(0),
            actions: [],
          },
          {
            id: "ctx-1",
            title: "Context Switch",
            subtitle: 'Clicked "Deployments"',
            markdown: "Switched to Chrome · GitHub",
            source: "context-switch",
            status: "done",
            createdAt: isoAt(1_000),
            updatedAt: isoAt(1_000),
            actions: [],
          },
        ],
      })
    );

    render(<App />);
    await screen.findByText("Let's ship the release notes today.");
    expect(screen.queryByText("Chrome · GitHub")).not.toBeInTheDocument();

    // Enabling showContextSwitchesInActivityLog immediately reveals context-switch entries
    emitHudEvent({
      type: "settingsUpdated",
      data: {
        ...createDefaultSettings(),
        showContextSwitchesInActivityLog: true,
      },
    });
    await screen.findByText("Chrome · GitHub");
  });

  it("keeps the HUD body uncluttered without redundant Listening or Attach Context action cards", async () => {
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: false,
      })
    );

    render(<App />);
    await screen.findByRole("toolbar", { name: "Dashcam tool dock" });

    // Voice Type lives in the left tool rail and context flows via MCP — no redundant body cards
    expect(
      screen.getByRole("button", { name: /Voice Type tool/i })
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /Attach Context/i })
    ).not.toBeInTheDocument();
    expect(screen.queryByTestId("attach-context-tray")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Prompt input")).toBeInTheDocument();
  });

  it("supports fast 3-bullet Define lookup on highlighted transcript terms and rich code blocks in cards", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.inspectCallTranscript.mockImplementation(
      async (args: { segmentId: string; excerpt: string; lens: string }) => {
        const cardId = `inspect-${args.segmentId}-${args.lens}`;
        const card: HudCard = {
          id: cardId,
          title: `Transcript · Quick Define (gpt-4.1-mini)`,
          markdown: [
            "1. **What it is:** Write amplification is when storage writes more physical bytes than the logical payload requested.",
            "2. **Why it matters here:** LSM-tree compaction spikes SSD wear and p99 tail latency under heavy writes.",
            '3. **Natural follow-up:** "Are we hitting compaction stalls on our write path right now?"',
            "",
            "```rust",
            "fn write_amp(physical: u64, logical: u64) -> f64 {",
            "    physical as f64 / logical.max(1) as f64",
            "}",
            "```",
          ].join("\n"),
          source: `call-inspect:${args.segmentId}:${args.lens}`,
          status: "done",
          createdAt: isoAt(6_000),
          updatedAt: isoAt(6_000),
          actions: [],
        };
        queueMicrotask(() => emitHudEvent({ type: "cardUpserted", data: card }));
        return cardId;
      }
    );

    render(<App />);
    await screen.findByTestId("record-transcript-viewport");

    emitHudEvent({
      type: "voiceTranscribed",
      data: seg("seg-term", 0, "Our LSM storage is suffering from write amplification."),
    });
    const row = await screen.findByText(
      "Our LSM storage is suffering from write amplification."
    );

    // Highlight "write amplification" in the live transcript
    const textNode = row.firstChild!;
    const range = document.createRange();
    range.setStart(textNode, 34);
    range.setEnd(textNode, 53);
    const sel = window.getSelection()!;
    sel.removeAllRanges();
    sel.addRange(range);
    fireEvent.mouseUp(document);

    // Click Define in the phrase popover
    const defineBtn = await screen.findByRole("button", { name: "Define" });
    await user.click(defineBtn);

    await waitFor(() => {
      expect(mockApi.inspectCallTranscript).toHaveBeenCalledWith(
        expect.objectContaining({
          excerpt: "write amplification",
          lens: "define",
        })
      );
    });

    // Verify 3-bullet card and rich Rust code block render + Copy button works
    await screen.findByText(/What it is:/i);
    expect(screen.getByText(/Why it matters here:/i)).toBeInTheDocument();
    expect(screen.getByText(/Natural follow-up:/i)).toBeInTheDocument();
    expect(await screen.findByText("Rust")).toBeInTheDocument();

    const copyCodeBtn = screen.getByRole("button", { name: "Copy Rust code" });
    await user.click(copyCodeBtn);
    expect(mockApi.copyToClipboard).toHaveBeenCalledWith(
      [
        "fn write_amp(physical: u64, logical: u64) -> f64 {",
        "    physical as f64 / logical.max(1) as f64",
        "}",
      ].join("\n")
    );
  });

  it("renders unified Dashcam HUD without legacy mode tabs, supports 1-click Pause/Resume, retroactive clip save, and pinned session", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: false,
        focusedWindow: {
          appName: "Orca",
          windowTitle: "computer-hud",
          x: 0,
          y: 0,
          width: 1440,
          height: 900,
        },
        dashcamStatus: {
          enabled: true,
          paused: false,
          autoSystemAudio: true,
          systemAudioActive: false,
          activeSessionId: null,
          activeSessionTitle: null,
          activeSessionStartedAt: null,
          snapshotCount: 15,
          transcriptCount: 2,
          oldestTs: isoAt(-120_000),
          newestTs: isoAt(0),
          diskBytes: 3_145_728,
          retentionHours: 4,
          maxDiskMb: 500,
        },
        toolRoute: {
          scenario: "coding",
          dictateReady: true,
          transcriptRecommended: false,
          meetingMicRecommended: false,
          briefReady: true,
          voiceHotkeyAction: "dictateApp",
          reason: "Coding/text workspace active",
        },
      })
    );

    render(<App />);

    // Zero legacy rigid mode tabs exist
    await screen.findByRole("toolbar", { name: "Dashcam tool dock" });
    expect(screen.queryByRole("button", { name: /Input HUD mode/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Ask AI mode/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Record mode/i })).not.toBeInTheDocument();

    // Context-aware Coding scenario badge + universal PromptBar available simultaneously (no Attach Context clutter)
    expect(screen.getByTestId("scenario-badge")).toHaveTextContent("coding");
    expect(screen.getByLabelText("Prompt input")).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /Attach Context/i })
    ).not.toBeInTheDocument();

    // Clicking the left-rail Voice Type box directly starts live voice typing (instead of disarming it)
    const voiceTypeToolBtn = screen.getByRole("button", { name: /Voice Type tool/i });
    await user.click(voiceTypeToolBtn);
    await waitFor(() => {
      expect(mockApi.startVoiceRecording).toHaveBeenCalledTimes(1);
    });

    // 1-click Pause Dashcam kill-switch
    const pauseBtn = screen.getByRole("button", { name: "Pause Dashcam" });
    await user.click(pauseBtn);
    expect(mockApi.setDashcamPaused).toHaveBeenCalledWith(true);
    await screen.findByRole("button", { name: "Resume Dashcam" });

    // Resume Dashcam
    await user.click(screen.getByRole("button", { name: "Resume Dashcam" }));
    expect(mockApi.setDashcamPaused).toHaveBeenLastCalledWith(false);
    await screen.findByRole("button", { name: "Pause Dashcam" });

    // Open Save popover -> Save last 5 min -> banner appears with Open Clip & Reveal
    const saveMenuBtn = screen.getByRole("button", {
      name: "Save Dashcam clip or session",
    });
    await user.click(saveMenuBtn);
    expect(screen.getByTestId("dashcam-save-popover")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Save last 5 min/i }));

    await waitFor(() => {
      expect(mockApi.saveDashcamClip).toHaveBeenCalledWith(
        expect.objectContaining({ lastMinutes: 5 })
      );
    });
    const banner = await screen.findByTestId("saved-dashcam-clip-banner");
    expect(banner).toHaveTextContent(/8 snaps · 3 lines/i);

    await user.click(screen.getByRole("button", { name: "Open Clip" }));
    expect(mockApi.openDashcamClip).toHaveBeenCalledWith(
      "/Users/test/Documents/Computer HUD/Clips/2026-12-25_clip-1/timeline.md",
      false
    );
    await user.click(screen.getByRole("button", { name: "Reveal" }));
    expect(mockApi.openDashcamClip).toHaveBeenCalledWith(
      "/Users/test/Documents/Computer HUD/Clips/2026-12-25_clip-1",
      true
    );

    // Start explicit pinned session -> Stop & Save Session
    await user.click(saveMenuBtn);
    await user.click(screen.getByRole("button", { name: /Start Session/i }));
    await waitFor(() => {
      expect(mockApi.startDashcamSession).toHaveBeenCalledTimes(1);
    });

    await user.click(saveMenuBtn);
    await user.click(
      screen.getByRole("button", { name: /Stop & Save Session/i })
    );
    await waitFor(() => {
      expect(mockApi.stopDashcamSession).toHaveBeenCalledTimes(1);
    });
    expect(
      await screen.findByTestId("saved-dashcam-clip-banner")
    ).toHaveTextContent(/14 snaps · 6 lines/i);
  });

  it("composes Transcript + Dictate simultaneously in Interview scenario and persists Dashcam Settings", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: true,
        focusedWindow: {
          appName: "Google Chrome",
          windowTitle: "CoderPad — Backend Interview",
          url: "https://coderpad.io/pad/123",
          x: 0,
          y: 0,
          width: 1440,
          height: 900,
        },
        toolRoute: {
          scenario: "interview",
          dictateReady: true,
          transcriptRecommended: true,
          meetingMicRecommended: true,
          briefReady: true,
          voiceHotkeyAction: "dictateApp",
          reason: "Interview: live call audio + coding workspace",
        },
      })
    );

    render(<App />);

    // Both Interview badge, live Transcript drawer, left-rail Voice Type tool, and PromptBar render together cleanly!
    await screen.findByTestId("record-transcript-viewport");
    expect(screen.getByTestId("scenario-badge")).toHaveTextContent("interview");
    expect(
      screen.getByRole("button", { name: /Voice Type tool/i })
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /Attach Context/i })
    ).not.toBeInTheDocument();
    expect(screen.getByLabelText("Prompt input")).toBeInTheDocument();

    // Open Settings -> Dashcam tab -> click 8h retention preset & edit Ignored Audio Apps chips (instant auto-save!)
    await user.click(screen.getByRole("button", { name: "Settings" }));
    const eightHourPreset = await screen.findByRole("button", { name: "8h" });
    await user.click(eightHourPreset);
    await user.click(screen.getByRole("button", { name: "Remove Music" }));
    await user.click(screen.getByRole("button", { name: "Remove Tidal" }));
    const ignoredInput = screen.getByLabelText(/Ignored audio apps/i);
    await user.type(ignoredInput, "Podcasts{Enter}");

    await waitFor(() => {
      expect(mockApi.updateSettings).toHaveBeenLastCalledWith(
        expect.objectContaining({
          dashcam: expect.objectContaining({
            retentionHours: 8,
            ignoredAudioApps: ["Spotify", "Apple Music", "Podcasts"],
          }),
        })
      );
    });
  });

  it("flags an MCP enable banner when using an unwired coding agent and wires it in 1 click", async () => {
    const user = userEvent.setup({ delay: null });
    window.localStorage.removeItem("computerHud.dismissedMcpBannerIds");

    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: false,
        focusedWindow: {
          appName: "Orca",
          windowTitle: "computer-hud",
          contextLabel: "computer-hud / main · Antigravity",
          x: 0,
          y: 0,
          width: 1440,
          height: 900,
        },
      })
    );
    mockApi.getMcpClientsStatus.mockResolvedValue([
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
        restartHint:
          "Start a new chat or reload MCP servers in Antigravity to activate.",
      },
    ]);

    render(<App />);

    const banner = await screen.findByTestId("mcp-setup-banner");
    expect(banner).toHaveTextContent(/Connect your coding agents via MCP/i);
    expect(banner).toHaveTextContent(/Detected: Antigravity/i);

    await user.click(
      screen.getByRole("button", { name: /Configure Agents/i })
    );

    // Opens Settings directly on the Agents & MCP tab where user toggles whichever agent(s) they use
    const mcpSwitch = await screen.findByRole("switch", {
      name: "Toggle MCP for Antigravity",
    });
    await user.click(mcpSwitch);

    await waitFor(() => {
      expect(mockApi.installMcpClient).toHaveBeenCalledWith("antigravity", true);
    });

    // Closing Settings refreshes client statuses and clears the awareness banner
    mockApi.getMcpClientsStatus.mockResolvedValue([
      {
        id: "antigravity",
        name: "Antigravity",
        configPath: "/Users/test/.gemini/config/mcp_config.json",
        detected: true,
        configured: true,
        needsUpdate: false,
        rulePath: "/Users/test/.gemini/config/rules/computer-hud.md",
        ruleInstalled: true,
        binaryPath: "/usr/local/bin/computer-hud-mcp",
        binaryAvailable: true,
        restartHint:
          "Start a new chat or reload MCP servers in Antigravity to activate.",
      },
    ]);
    await user.click(screen.getByRole("button", { name: "Close settings" }));

    await waitFor(() => {
      expect(screen.queryByTestId("mcp-setup-banner")).not.toBeInTheDocument();
    });
  });

  it("lets you click a transcript box, dial in on a phrase by clicking words, and click it to clarify", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: true,
        recentTranscripts: [
          {
            id: "seg-dial-1",
            speaker: "system",
            speakerId: "spk-1",
            speakerLabel: "Speaker 1",
            speakerColor: 0,
            source: "systemAudio",
            text: "We switched to Streamable HTTP with OAuth tokens for security.",
            timestamp: isoAt(-15_000),
          },
        ],
      })
    );

    render(<App />);

    // 1. Click the transcript box to expand it
    const rowText = await screen.findByText(/Streamable HTTP with OAuth tokens/i);
    await user.click(rowText);
    await screen.findByTestId("dial-in-text");

    // 2. Click "Streamable" then "HTTP" to dial in on the phrase "Streamable HTTP"
    await user.click(screen.getByText("Streamable"));
    await user.click(screen.getByText("HTTP"));
    const dialBar = await screen.findByTestId("dial-in-phrase-bar");
    expect(dialBar).toHaveTextContent("“Streamable HTTP”");
    expect(mockApi.inspectCallTranscript).not.toHaveBeenCalled();

    // 3. Click the highlighted dialed-in phrase to clarify the term immediately (Define lens)
    await user.click(screen.getByText("Streamable"));
    await waitFor(() => {
      expect(mockApi.inspectCallTranscript).toHaveBeenCalledWith(
        expect.objectContaining({
          excerpt: "Streamable HTTP",
          lens: "define",
        })
      );
    });
  });

  it("renders exact Rust DashcamStatus fields (activeSessionId, diskBytes) and passes folderPath on Reveal", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        dashcamStatus: {
          enabled: true,
          paused: false,
          autoSystemAudio: true,
          systemAudioActive: true,
          activeSessionId: "sess-live",
          activeSessionTitle: "Architecture Sync",
          activeSessionStartedAt: isoAt(-125_000),
          snapshotCount: 12,
          transcriptCount: 4,
          oldestTs: isoAt(-125_000),
          newestTs: isoAt(0),
          diskBytes: 2_516_582, // ~2.4 MB
          retentionHours: 4,
          maxDiskMb: 500,
        },
      })
    );

    render(<App />);

    const saveBtn = await screen.findByRole("button", {
      name: /Save Dashcam clip or session/i,
    });
    await user.click(saveBtn);

    const popover = await screen.findByTestId("dashcam-save-popover");
    await screen.findByText(/Stop & Save Session/i);
    expect(popover).toHaveTextContent(/2\.4 MB/);
    expect(popover).not.toHaveTextContent(/NaN/);

    await user.click(screen.getByRole("button", { name: /Save last 5 min/i }));
    const revealBtn = await screen.findByRole("button", { name: /^Reveal$/i });
    await user.click(revealBtn);

    await waitFor(() => {
      expect(mockApi.openDashcamClip).toHaveBeenCalledWith(
        "/Users/test/Documents/Computer HUD/Clips/2026-12-25_clip-1",
        true
      );
    });
  });

  it("closing the Transcript tool stops Call Mode and cancels an in-flight transcript inspect", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.inspectCallTranscript.mockResolvedValueOnce("inspect-streaming-1");
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: true,
        recentTranscripts: [
          {
            id: "seg-close-1",
            speaker: "system",
            speakerId: "spk-1",
            speakerLabel: "Speaker 1",
            speakerColor: 0,
            source: "systemAudio",
            text: "Let us double-check the deployment rollback procedure.",
            timestamp: isoAt(-10_000),
          },
        ],
      })
    );

    render(<App />);

    // Open an inspect card on the transcript row (still in-flight / streaming)
    const rowText = await screen.findByText(/deployment rollback procedure/i);
    await user.click(rowText);
    const explainBtn = await screen.findByRole("button", { name: /Explain/i });
    await user.click(explainBtn);
    await waitFor(() => {
      expect(mockApi.inspectCallTranscript).toHaveBeenCalledTimes(1);
    });

    // Toggle the Transcript tool off in the dock
    const transcriptBtn = screen.getByRole("button", {
      name: /Transcript tool/i,
    });
    await user.click(transcriptBtn);

    await waitFor(() => {
      expect(mockApi.setCallMode).toHaveBeenCalledWith(false);
      expect(mockApi.cancelCallInspect).toHaveBeenCalled();
    });
  });

  it("Escape dismisses the Dashcam Save popover without closing Settings underneath", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);

    // Open Settings drawer first
    const settingsBtn = await screen.findByRole("button", {
      name: /^Settings$/i,
    });
    await user.click(settingsBtn);
    await screen.findByRole("button", { name: "8h" });

    // Open the Dashcam Save popover on top of Settings
    await user.click(
      screen.getByRole("button", { name: /Save Dashcam clip or session/i })
    );
    await screen.findByTestId("dashcam-save-popover");

    // Pressing Escape should close only the popover and leave Settings open
    await user.keyboard("{Escape}");
    await waitFor(() => {
      expect(
        screen.queryByTestId("dashcam-save-popover")
      ).not.toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: "8h" })).toBeInTheDocument();
  });

  it("preserves submitted context pills on dictation cards across focus and snapshots while hiding duplicate badges on matching non-dictation cards", async () => {
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: false,
        focusedWindow: {
          appName: "Orca",
          windowTitle: "● Orca",
          pid: 9354,
          contextKey: "orca:computer-hud:antigravity",
          contextLabel: "computer-hud / main · Antigravity",
          x: 0,
          y: 0,
          width: 1440,
          height: 900,
        },
        cards: [
          {
            id: "card-dictation-same-ctx",
            title: "Dictation",
            subtitle: "Typed into Orca · 82ms",
            markdown: "Dictation submitted into the focused Orca tab.",
            source: "live-dictation",
            status: "done",
            createdAt: isoAt(-5_000),
            updatedAt: isoAt(-5_000),
            actions: [],
            metadata: {
              appName: "Orca",
              contextKey: "orca:computer-hud:antigravity",
              contextLabel: "computer-hud / main · Antigravity",
              targetMode: "focusedAppPaste",
            },
          },
          {
            id: "card-dictation-other-orca-tab",
            title: "Dictation",
            subtitle: "Typed into Orca · 75ms",
            markdown: "Dictation submitted into another Orca tab earlier.",
            source: "live-dictation",
            status: "done",
            createdAt: isoAt(-15_000),
            updatedAt: isoAt(-15_000),
            actions: [],
            metadata: {
              appName: "Orca",
              contextKey: "orca:computer-hud:audit-loop",
              contextLabel: "computer-hud / main · Audit Loop",
              targetMode: "focusedAppPaste",
            },
          },
          {
            id: "card-ask-same-ctx",
            title: "Ask HUD",
            subtitle: "Explain this tab",
            markdown: "Ask answer matching the focused Orca context.",
            source: "voice",
            status: "done",
            createdAt: isoAt(-20_000),
            updatedAt: isoAt(-20_000),
            actions: [],
            metadata: {
              appName: "Orca",
              contextKey: "orca:computer-hud:antigravity",
              contextLabel: "computer-hud / main · Antigravity",
              targetMode: "directVlm",
            },
          },
          {
            id: "card-other-ctx",
            title: "Ask HUD",
            subtitle: "Check traces",
            markdown: "This came from another app earlier.",
            source: "voice",
            status: "done",
            createdAt: isoAt(-30_000),
            updatedAt: isoAt(-30_000),
            actions: [],
            metadata: {
              appName: "Google Chrome",
              contextKey: "chrome:grafana",
              contextLabel: "Grafana Traces",
              targetMode: "directVlm",
            },
          },
        ],
      })
    );

    render(<App />);

    await screen.findByText("Dictation submitted into the focused Orca tab.");
    // Dictation cards ALWAYS preserve the context pill showing where they were submitted,
    // even while that exact Orca tab is focused, whereas the matching Ask HUD card omits
    // the duplicate badge (so exactly 1 "Orca · computer-hud / main · Antigravity" pill renders).
    expect(
      screen.getAllByText("Orca · computer-hud / main · Antigravity")
    ).toHaveLength(1);
    expect(
      screen.getByText("Orca · computer-hud / main · Audit Loop")
    ).toBeInTheDocument();
    expect(
      screen.getByText("Google Chrome · Grafana Traces")
    ).toBeInTheDocument();
    // Transcript drawer no longer renders the always-on "Recording" label
    expect(screen.queryByText("Recording")).not.toBeInTheDocument();

    // A periodic un-enriched contextChanged snapshot for the same Orca window must NOT
    // strip the context pill off any Orca dictation card or wipe the focused sub-context.
    act(() => {
      emitHudEvent({
        type: "contextChanged",
        data: {
          id: "snap-1",
          timestamp: isoAt(-1_000),
          window: {
            appName: "Orca",
            windowTitle: "● Orca",
            pid: 9354,
            contextKey: null,
            contextLabel: null,
            x: 0,
            y: 0,
            width: 1440,
            height: 900,
          },
          combinedText: "",
          recentTranscripts: [],
          redacted: false,
          redactionReason: null,
          axText: null,
          ocrText: null,
          screenshotPath: null,
        },
      });
    });

    expect(
      screen.getAllByText("Orca · computer-hud / main · Antigravity")
    ).toHaveLength(1);
    expect(
      screen.getByText("Orca · computer-hud / main · Audit Loop")
    ).toBeInTheDocument();
  });

  it("merges Flag and Edit on dictation cards into a single composer that saves transcript edits, diff, and note", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.flagDictationDrop.mockResolvedValue({
      jsonPath: "/tmp/drop-card-flag-1.json",
      wavPath: "/tmp/drop-card-flag-1.wav",
      audioSeconds: 4.2,
      passCount: 3,
      reprosDir: "/tmp",
      edited: true,
    });
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: false,
        cards: [
          {
            id: "card-flag-1",
            title: "Dictation",
            subtitle: "Typed into Orca · 78ms",
            markdown: "restart call lima for inter gravity",
            source: "live-dictation",
            status: "streaming",
            createdAt: isoAt(-5_000),
            updatedAt: isoAt(-5_000),
            actions: [],
            metadata: {
              appName: "Orca",
              targetMode: "focusedAppPaste",
            },
          },
        ],
      })
    );

    render(<App />);
    await screen.findByText("restart call lima for inter gravity");

    // Only one unified Flag button exists (no separate Fix/Pencil button)
    const flagBtn = screen.getByRole("button", {
      name: /Flag or edit dictation/i,
    });
    expect(
      screen.queryByRole("button", { name: /Fix transcript/i })
    ).not.toBeInTheDocument();

    await user.click(flagBtn);
    await screen.findByTestId("dictation-flag-composer");

    // Initially shows "Save Flag"; editing the transcript switches it to "Save Flag & Diff"
    expect(
      screen.getByRole("button", { name: /^Save Flag$/i })
    ).toBeInTheDocument();

    const transcriptBox = screen.getByLabelText("Edit transcript");
    expect(transcriptBox).toHaveValue("restart call lima for inter gravity");
    await user.clear(transcriptBox);
    await user.type(transcriptBox, "restart Colima for Antigravity");

    const noteInput = screen.getByLabelText("What went wrong");
    await user.type(noteInput, "misheard Colima and Antigravity");

    const saveBtn = screen.getByRole("button", { name: /Save Flag & Diff/i });
    await user.click(saveBtn);

    await waitFor(() => {
      expect(mockApi.flagDictationDrop).toHaveBeenCalledWith({
        cardId: "card-flag-1",
        expectedNote: "misheard Colima and Antigravity",
        correctedText: "restart Colima for Antigravity",
      });
    });
  });

  it("renders enabled custom tool transcriptAction chips in the inline excerpt tray and invokes them", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.listInstalledTools.mockResolvedValue([
      {
        manifest: {
          schemaVersion: 1,
          id: "starter.action-items",
          name: "Action Items",
          version: "1.0.0",
          description: "Extract owners and tasks",
          capabilities: ["transcript_read", "llm_stream", "ui_cards"],
          slots: [
            {
              type: "transcriptAction",
              id: "extract",
              label: "Action items",
              hint: "Extract tasks",
            },
          ],
          runtime: { type: "declarative" },
        },
        enabled: true,
        running: false,
      },
    ]);
    mockApi.invokeCustomToolAction.mockResolvedValue(undefined);
    mockApi.getBootstrapState.mockResolvedValue(
      createBootstrap({
        callActive: true,
        recentTranscripts: [
          {
            id: "seg-tool-1",
            timestamp: isoAt(-10_000),
            speaker: "system",
            source: "systemAudio",
            speakerId: "spk_1",
            speakerLabel: "Alex",
            text: "Let's ship the extensible tool SDK by Friday.",
          },
        ],
      })
    );

    render(<App />);
    const line = await screen.findByText(
      "Let's ship the extensible tool SDK by Friday."
    );
    await user.click(line);

    const customActionBtn = await screen.findByRole("button", {
      name: "Action items",
    });
    await user.click(customActionBtn);

    expect(mockApi.invokeCustomToolAction).toHaveBeenCalledWith({
      toolId: "starter.action-items",
      actionId: "extract",
      selectedText: "Let's ship the extensible tool SDK by Friday.",
    });
  });

  it("shows Focus-Armed Always-On Voice status on the left rail and compact bar without duplicating a header listening chip", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.getBootstrapState.mockResolvedValue(
      createBootstrap({
        callActive: false,
        alwaysOnVoice: {
          enabled: true,
          muted: false,
          armed: true,
          active: false,
          reason: "Armed · Orca",
        },
      })
    );
    mockApi.toggleAlwaysOnVoiceMute
      .mockResolvedValueOnce({
        enabled: true,
        muted: true,
        armed: false,
        active: false,
        reason: "Muted",
      })
      .mockResolvedValueOnce({
        enabled: true,
        muted: false,
        armed: true,
        active: false,
        reason: "Armed · Orca",
      })
      .mockResolvedValueOnce({
        enabled: true,
        muted: true,
        armed: false,
        active: false,
        reason: "Muted",
      });

    render(<App />);

    // 1. Expanded top header does NOT render the duplicate Always-On listening chip;
    //    the left-rail Voice Type tile owns simple Mic On / Muted / Live state & 1-click mute toggle.
    const railTile = await screen.findByTestId("rail-voice-type-btn");
    expect(screen.queryByTestId("always-on-voice-pill")).not.toBeInTheDocument();
    expect(railTile).toHaveTextContent("Mic On");
    expect(railTile).toHaveAttribute("data-mic-state", "unmuted");

    await user.click(railTile);
    expect(mockApi.toggleAlwaysOnVoiceMute).toHaveBeenCalledTimes(1);
    expect(mockApi.startVoiceRecording).not.toHaveBeenCalled();
    await waitFor(() => {
      const tile = screen.getByTestId("rail-voice-type-btn");
      expect(tile).toHaveTextContent("Muted");
      expect(tile).toHaveAttribute("data-mic-state", "muted");
    });

    // 2. Clicking the left-rail tile again unmutes Always-On Voice
    await user.click(screen.getByTestId("rail-voice-type-btn"));
    expect(mockApi.toggleAlwaysOnVoiceMute).toHaveBeenCalledTimes(2);
    expect(mockApi.startVoiceRecording).not.toHaveBeenCalled();
    await waitFor(() => {
      const tile = screen.getByTestId("rail-voice-type-btn");
      expect(tile).toHaveTextContent("Mic On");
      expect(tile).toHaveAttribute("data-mic-state", "unmuted");
    });

    // 3. Compact Mode still exposes 1-click Mute/Unmute button
    const collapseBtn = screen.getByRole("button", { name: /Collapse HUD/i });
    await user.click(collapseBtn);
    const compactMuteBtn = await screen.findByTestId("compact-always-on-mute-btn");
    expect(compactMuteBtn).toHaveAttribute("aria-label", "Mute Always-On Voice");
    await user.click(compactMuteBtn);
    expect(mockApi.toggleAlwaysOnVoiceMute).toHaveBeenCalledTimes(3);
    await waitFor(() => {
      expect(screen.getByTestId("compact-always-on-mute-btn")).toHaveAttribute(
        "aria-label",
        "Unmute Always-On Voice"
      );
    });

    // 4. Expand back and verify live backend events update the left-rail tile & tooltip reason
    await user.click(screen.getByRole("button", { name: /Expand HUD/i }));
    emitHudEvent({
      type: "alwaysOnVoiceStatusChanged",
      data: {
        enabled: true,
        muted: false,
        armed: false,
        active: false,
        reason: "Standby · Focus a text input",
      },
    });
    await waitFor(() => {
      const tile = screen.getByTestId("rail-voice-type-btn");
      expect(tile).toHaveTextContent("Mic On");
      expect(tile).not.toHaveTextContent("Standby");
      expect(tile).toHaveAttribute("data-mic-state", "unmuted");
      expect(tile).toHaveAttribute(
        "title",
        expect.stringContaining("Standby · Focus a text input")
      );
    });

    emitHudEvent({
      type: "alwaysOnVoiceStatusChanged",
      data: {
        enabled: true,
        muted: false,
        armed: false,
        active: false,
        reason: "Paused · Active meeting",
      },
    });
    await waitFor(() => {
      expect(screen.getByTestId("rail-voice-type-btn")).toHaveAttribute(
        "title",
        expect.stringContaining("Paused · Active meeting")
      );
    });

    emitHudEvent({
      type: "alwaysOnVoiceStatusChanged",
      data: {
        enabled: true,
        muted: false,
        armed: false,
        active: false,
        reason: "Paused · Transcript mic active",
      },
    });
    await waitFor(() => {
      const tile = screen.getByTestId("rail-voice-type-btn");
      expect(tile).toHaveAttribute(
        "title",
        expect.stringContaining("Paused · Transcript mic active")
      );
      expect(tile).toHaveAttribute("data-mic-state", "unmuted");
      expect(tile).toHaveTextContent("Mic On");
    });

    // 5. Actively listening shows unmistakable LIVE waveform state (never MicOff)
    emitHudEvent({
      type: "alwaysOnVoiceStatusChanged",
      data: {
        enabled: true,
        muted: false,
        armed: true,
        active: true,
        reason: "Listening · Orca",
      },
    });
    await waitFor(() => {
      const tile = screen.getByTestId("rail-voice-type-btn");
      expect(tile).toHaveAttribute("data-mic-state", "listening");
      expect(tile).toHaveTextContent("Listening");
      expect(tile).toHaveTextContent("Live");
      expect(tile.querySelector('[title="Live microphone input"]')).not.toBeNull();
    });
  });

  it("shows shortcut hints on every HUD action when toggled and fires Option-chord HUD shortcuts", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.getBootstrapState.mockResolvedValue(
      createBootstrap({
        callActive: false,
        alwaysOnVoice: {
          enabled: true,
          muted: false,
          armed: true,
          active: false,
          reason: "Armed · Orca",
        },
      })
    );

    render(<App />);
    await screen.findByTestId("rail-voice-type-btn");

    // Toggle shortcut hints via header Keyboard button
    await user.click(
      screen.getByRole("button", { name: /Toggle shortcut badges/i })
    );

    const legend = await screen.findByTestId("shortcut-legend-strip");
    expect(legend).toHaveTextContent("Keyboard Shortcuts");
    expect(legend).toHaveTextContent("Mute Always-On");
    expect(legend).toHaveTextContent("⌥Space");
    expect(legend).toHaveTextContent("Pause Dashcam");
    expect(legend).toHaveTextContent("⌥P");
    expect(legend).toHaveTextContent("Save Clip");
    expect(legend).toHaveTextContent("⌥B");
    expect(legend).toHaveTextContent("Ghost Mode");
    expect(legend).toHaveTextContent("⌘⌥⇧G");
    expect(legend).toHaveTextContent("Screen Preview");
    expect(legend).toHaveTextContent("⌥V");
    expect(legend).toHaveTextContent("Settings");
    expect(legend).toHaveTextContent("⌘,");
    expect(legend).toHaveTextContent("Collapse HUD");
    expect(legend).toHaveTextContent("⌥C");

    // Left rail tiles and PromptBar buttons show crisp inline <Keycap> hints without cluttering narrow top-bar icons
    expect(screen.getByTestId("rail-voice-type-btn")).toHaveTextContent("⌥Space");
    expect(
      screen.getByRole("button", { name: "Save Dashcam clip or session" })
    ).toHaveTextContent("⌥B");
    expect(
      screen.getByRole("button", { name: "Speak to HUD" })
    ).toHaveTextContent("⌥Space");
    expect(
      screen.getByRole("button", { name: "Copy agent brief" })
    ).toHaveTextContent("⌥L");
    expect(
      screen.getByRole("button", { name: "Send prompt with screen" })
    ).toHaveTextContent("⌥A");

    // HUD-local Option shortcuts trigger their corresponding actions using e.code
    fireEvent.keyDown(window, { altKey: true, code: "KeyP", key: "π" });
    await waitFor(() => {
      expect(mockApi.setDashcamPaused).toHaveBeenCalledWith(true);
    });

    fireEvent.keyDown(window, { altKey: true, code: "KeyB", key: "∫" });
    expect(await screen.findByTestId("dashcam-save-popover")).toBeInTheDocument();
  });

  it("expands from compact mode (or closes Settings) on global shortcutHintsToggled (Option+S) and restores compact on close", async () => {
    const user = userEvent.setup({ delay: null });
    render(<App />);
    await screen.findByRole("button", { name: /Collapse HUD/i });

    // Collapse to compact pill first
    await user.click(screen.getByRole("button", { name: /Collapse HUD/i }));
    await waitFor(() => {
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 44, 248);
    });
    mockApi.setCompactMode.mockClear();

    // Global ⌥S while compact expands HUD and reveals shortcut legend + badges
    act(() => {
      emitHudEvent({ type: "shortcutHintsToggled" });
    });
    await waitFor(() => {
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(false);
    });
    expect(await screen.findByTestId("shortcut-legend-strip")).toBeInTheDocument();

    // Pressing ⌥S again hides shortcuts and collapses back to compact pill
    mockApi.setCompactMode.mockClear();
    act(() => {
      emitHudEvent({ type: "shortcutHintsToggled" });
    });
    await waitFor(() => {
      expect(screen.queryByTestId("shortcut-legend-strip")).not.toBeInTheDocument();
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 44, 248);
    });

    // Expanding via ⌥S from compact and dismissing with Escape also restores compact mode
    mockApi.setCompactMode.mockClear();
    act(() => {
      emitHudEvent({ type: "shortcutHintsToggled" });
    });
    expect(await screen.findByTestId("shortcut-legend-strip")).toBeInTheDocument();
    mockApi.setCompactMode.mockClear();
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => {
      expect(screen.queryByTestId("shortcut-legend-strip")).not.toBeInTheDocument();
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 44, 248);
    });

    // Expand manually, open Settings, then press ⌥S -> closes Settings & shows shortcuts
    await user.click(screen.getByRole("button", { name: /Expand HUD/i }));
    await user.click(screen.getByRole("button", { name: "Settings" }));
    expect(screen.queryByTestId("shortcut-legend-strip")).not.toBeInTheDocument();
    act(() => {
      emitHudEvent({ type: "shortcutHintsToggled" });
    });
    expect(await screen.findByTestId("shortcut-legend-strip")).toBeInTheDocument();
  });

  it("renders the hybrid Voice Flag capture pill (speak or type override) and shows transcribed note in saved toast", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.finishVoiceFlag.mockResolvedValue(true);
    mockApi.cancelVoiceFlag.mockResolvedValue(true);

    render(<App />);
    await screen.findByLabelText("Transcript tool (⌥3)");

    // Backend emits listening state when user taps ⌘⌥⇧F
    emitHudEvent({
      type: "devFlagCaptureStateChanged",
      data: {
        active: true,
        phase: "listening",
        trigger: "hotkey",
        elapsedMs: 1400,
        speechDetected: true,
        frozenAudioSeconds: 60,
        excerpt: null,
      },
    });

    const flagPill = await screen.findByTestId("voice-flag-capture-pill");
    expect(flagPill).toHaveTextContent("Flag note · 1.4s");

    // User can optionally type a note override and submit with Enter
    const noteInput = screen.getByLabelText("Flag note override");
    await user.type(noteInput, "dropped kubectl{Enter}");
    expect(mockApi.finishVoiceFlag).toHaveBeenCalledWith("dropped kubectl");

    // Transcribing state shows spinner message
    emitHudEvent({
      type: "devFlagCaptureStateChanged",
      data: {
        active: true,
        phase: "transcribing",
        trigger: "hotkey",
        elapsedMs: 2100,
        speechDetected: true,
        frozenAudioSeconds: 60,
        excerpt: null,
      },
    });
    await waitFor(() => {
      expect(screen.getByTestId("voice-flag-capture-pill")).toHaveTextContent(
        "Transcribing flag note…"
      );
    });

    // Idle + DevFlagSaved clears pill and shows note preview in toast
    emitHudEvent({
      type: "devFlagCaptureStateChanged",
      data: {
        active: false,
        phase: "idle",
        trigger: null,
        elapsedMs: 0,
        speechDetected: false,
        frozenAudioSeconds: 0,
        excerpt: null,
      },
    });
    emitHudEvent({
      type: "devFlagSaved",
      data: {
        id: "flag-20261226-123000-abc123",
        flagDir: "/tmp/flags/flag-1",
        manifestPath: "/tmp/flags/flag-1/manifest.json",
        rawWavPath: "/tmp/flags/flag-1/raw.wav",
        processedWavPath: "/tmp/flags/flag-1/processed.wav",
        voiceNoteWavPath: "/tmp/flags/flag-1/voice_note.wav",
        note: "dropped kubectl",
        audioSeconds: 60,
        timelinePath: "/tmp/2026-12-26.jsonl",
      },
    });

    await waitFor(() => {
      expect(screen.queryByTestId("voice-flag-capture-pill")).toBeNull();
    });
    expect(
      await screen.findByText(/Flagged · “dropped kubectl” \(60s\)/)
    ).toBeInTheDocument();
  });

  it("collapses into a single-row mini pill (248x44) and restores expanded size cleanly", async () => {
    const user = userEvent.setup({ delay: null });

    render(<App />);
    const collapseBtn = await screen.findByRole("button", {
      name: "Collapse HUD",
    });

    await user.click(collapseBtn);

    await waitFor(() => {
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 44, 248);
    });
    expect(screen.getByTestId("compact-app-indicator")).toHaveTextContent(
      "Zoom"
    );
    expect(screen.queryByTestId("voice-app-action-toggle")).toBeNull();

    await user.click(screen.getByRole("button", { name: "Expand HUD" }));
    await waitFor(() => {
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(false);
    });
  });

  it("preserves expanded or collapsed HUD state across Chrome and workspace focus switches without auto-collapsing", async () => {
    const user = userEvent.setup({ delay: null });
    const chromeWindow = {
      appName: "Google Chrome",
      bundleId: "com.google.Chrome",
      windowTitle: "MDN Web Docs",
      url: "https://developer.mozilla.org/",
      x: 0,
      y: 0,
      width: 1440,
      height: 900,
    };
    const orcaWindow = {
      appName: "Orca",
      bundleId: "com.stablyai.orca",
      windowTitle: "Orca",
      url: null,
      x: 0,
      y: 0,
      width: 1440,
      height: 900,
    };

    const boot = createBootstrap({ focusedWindow: chromeWindow });
    boot.settings.anchorPill = {
      enabled: true,
      highlightToAsk: true,
      ambientPill: true,
      dwellMs: 1200,
      preAnswer: false,
      ...(boot.settings.anchorPill ?? {}),
    };
    mockApi.getBootstrapState.mockResolvedValue(boot);

    render(<App />);

    // Starts expanded on Chrome — must NOT auto-collapse.
    const collapseBtn = await screen.findByRole("button", {
      name: "Collapse HUD",
    });
    expect(mockApi.setCompactMode).not.toHaveBeenCalled();

    // Switching Orca -> Chrome while expanded stays expanded.
    act(() => {
      emitHudEvent({
        type: "focusedWindowChanged",
        data: { window: orcaWindow, redacted: false, redactionReason: null },
      });
      emitHudEvent({
        type: "focusedWindowChanged",
        data: { window: chromeWindow, redacted: false, redactionReason: null },
      });
    });
    expect(screen.getByRole("button", { name: "Collapse HUD" })).toBeInTheDocument();
    expect(mockApi.setCompactMode).not.toHaveBeenCalled();

    // Manually collapsing stays collapsed even when switching Chrome -> Orca -> Chrome.
    await user.click(collapseBtn);
    await waitFor(() => {
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 44, 248);
    });
    mockApi.setCompactMode.mockClear();

    act(() => {
      emitHudEvent({
        type: "focusedWindowChanged",
        data: { window: orcaWindow, redacted: false, redactionReason: null },
      });
      emitHudEvent({
        type: "focusedWindowChanged",
        data: { window: chromeWindow, redacted: false, redactionReason: null },
      });
    });

    expect(screen.getByRole("button", { name: "Expand HUD" })).toBeInTheDocument();
    expect(mockApi.setCompactMode).not.toHaveBeenCalledWith(false);
  });

  it("shows a 1-click 'What am I looking at on this page?' shortcut on Chrome (expanded & compact) and hides it on non-browser apps", async () => {
    const user = userEvent.setup({ delay: null });
    const chromeWindow = {
      appName: "Google Chrome",
      bundleId: "com.google.Chrome",
      windowTitle: "Stripe Billing Docs",
      url: "https://docs.stripe.com/billing",
      x: 0,
      y: 0,
      width: 1440,
      height: 900,
    };
    const orcaWindow = {
      appName: "Orca",
      bundleId: "com.stablyai.orca",
      windowTitle: "Orca",
      url: null,
      x: 0,
      y: 0,
      width: 1440,
      height: 900,
    };

    mockApi.getBootstrapState.mockResolvedValue(
      createBootstrap({ focusedWindow: chromeWindow, callActive: false })
    );

    render(<App />);

    // Expanded on Chrome shows the dedicated 1-click shortcut bar.
    const shortcutBtn = await screen.findByTestId("ask-page-shortcut-btn");
    expect(shortcutBtn).toHaveTextContent("What am I looking at on this page?");

    await user.click(shortcutBtn);
    expect(mockApi.captureAndAsk).toHaveBeenCalledWith(
      "What am I looking at on this page?",
      undefined
    );

    // Collapsing on Chrome still exposes the same page shortcut on the compact Camera button.
    mockApi.captureAndAsk.mockClear();
    await user.click(screen.getByRole("button", { name: "Collapse HUD" }));
    const compactPageBtn = await screen.findByRole("button", {
      name: "What am I looking at on this page?",
    });
    await user.click(compactPageBtn);
    expect(mockApi.captureAndAsk).toHaveBeenCalledWith(
      "What am I looking at on this page?",
      undefined
    );

    // Expanding and switching to Orca hides the browser page shortcut bar.
    await user.click(screen.getByRole("button", { name: "Expand HUD" }));
    act(() => {
      emitHudEvent({
        type: "focusedWindowChanged",
        data: { window: orcaWindow, redacted: false, redactionReason: null },
      });
    });
    await waitFor(() => {
      expect(screen.queryByTestId("browser-page-shortcut-bar")).toBeNull();
    });
  });

  it("does not reserve phantom height for idle voiceMessage in compact mode, and renders compact toast strip when a real toast fires", async () => {
    const user = userEvent.setup({ delay: null });

    render(<App />);
    await user.click(await screen.findByRole("button", { name: "Collapse HUD" }));
    await waitFor(() => {
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 44, 248);
    });

    mockApi.setCompactMode.mockClear();

    // Idle voice status message must NOT inflate the compact pill with an empty body
    act(() => {
      emitHudEvent({
        type: "voiceStateChanged",
        data: { state: "idle", level: 0, message: "Auto-submitted to Orca" },
      });
    });

    expect(screen.queryByTestId("compact-banner-strip")).toBeNull();
    expect(mockApi.setCompactMode).not.toHaveBeenCalled();

    // A real transient toast (e.g. devFlagSaved) renders inside compact-banner-strip with matching height
    act(() => {
      emitHudEvent({
        type: "devFlagSaved",
        data: {
          id: "flag-compact-1",
          flagDir: "/tmp/flags/flag-compact-1",
          manifestPath: "/tmp/flags/flag-compact-1/manifest.json",
          voiceNoteWavPath: null,
          note: "clipped pill",
          audioSeconds: 12,
          timelinePath: "/tmp/2026-12-26.jsonl",
        },
      });
    });

    expect(await screen.findByTestId("compact-banner-strip")).toHaveTextContent(
      /Flagged · “clipped pill” \(12s\)/
    );
    await waitFor(() => {
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 70, 300);
    });

    // Dismissing the compact toast shrinks cleanly back to the 248x44 mini pill
    await user.click(
      screen.getByRole("button", { name: "Clear status message" })
    );
    await waitFor(() => {
      expect(screen.queryByTestId("compact-banner-strip")).toBeNull();
      expect(mockApi.setCompactMode).toHaveBeenCalledWith(true, 44, 248);
    });
  });

  it("keeps the PromptBar mic button available on the YouTube Transcript page to ask questions by voice", async () => {
    const user = userEvent.setup({ delay: null });
    const youtubeWindow = {
      appName: "Google Chrome",
      windowTitle: "Rust Async Explained - YouTube",
      url: "https://www.youtube.com/watch?v=abc123",
      contextLabel: "YouTube · Rust Async Explained",
      contextKey: "chrome::youtube",
      x: 0,
      y: 0,
      width: 1440,
      height: 900,
    };

    mockApi.getBootstrapState.mockResolvedValue(
      createBootstrap({
        focusedWindow: youtubeWindow,
        callActive: true,
        callMicActive: false,
        toolRoute: {
          scenario: "general",
          dictateReady: false,
          transcriptRecommended: true,
          meetingMicRecommended: false,
          briefReady: false,
          voiceHotkeyAction: "dictateHud",
          reason: "YouTube transcript Q&A",
        },
        recentTranscripts: [
          seg("yt-1", -2000, "Tokio schedules async tasks across worker threads."),
        ],
      })
    );

    render(<App />);

    const speakBtn = await screen.findByRole("button", {
      name: "Speak to HUD",
    });
    expect(speakBtn).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Summary" })).toBeNull();
    expect(screen.queryByRole("button", { name: "What to Ask" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Quick Answer" })).toBeNull();

    await user.click(speakBtn);

    await waitFor(() => {
      expect(mockApi.startVoiceRecording).toHaveBeenCalledTimes(1);
    });
  });

  it("lets you highlight/click a misheard YouTube word to 1-click Flag Mishear or Fix inline and save training clip", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.flagRecordWordCorrection.mockResolvedValue({
      clipId: "clip-yt-1",
      audioSeconds: 5.4,
      corrected: true,
      learnedTerms: ["Tauri"],
      correctedSegmentText: "Today we build a Tauri app in Rust.",
      speakerId: "system_audio",
      datasetStats: {
        clipCount: 9,
        goldCount: 3,
        totalDurationSecs: 220,
        totalBytes: 250000,
        datasetDir: "/tmp/dataset",
        learnedVocabCount: 1,
        correctionExampleCount: 1,
      },
    });

    mockApi.getBootstrapState.mockResolvedValue(
      createBootstrap({
        callActive: true,
        callMicActive: false,
        focusedWindow: {
          appName: "Google Chrome",
          windowTitle: "Build Desktop Apps - YouTube",
          url: "https://www.youtube.com/watch?v=xyz",
          contextLabel: "YouTube · Build Desktop Apps",
          contextKey: "chrome::youtube",
          x: 0,
          y: 0,
          width: 1440,
          height: 900,
        },
        recentTranscripts: [
          seg("yt-seg-1", -1500, "Today we build a Tory app in Rust."),
        ],
      })
    );

    render(<App />);

    // Click the YouTube transcript line to expand word tokens, then click "Tory" to dial it in
    const line = await screen.findByText(/Today we build a Tory app in Rust\./);
    await user.click(line);
    const toryWord = await screen.findByText("Tory");
    // Word spans must not add horizontal padding on expand (keeps text layout rock-steady)
    expect(toryWord.className).not.toMatch(/\bpx-/);
    await user.click(toryWord);

    // Dial-in bar exposes both 1-click Flag Mishear and Fix buttons
    const dialBar = await screen.findByTestId("dial-in-phrase-bar");
    expect(dialBar).toHaveTextContent("Flag Mishear");
    await user.click(screen.getByRole("button", { name: /^Fix$/i }));

    // Inline word fix composer opens pre-filled with "Tory"
    const composer = await screen.findByTestId("record-word-fix-composer");
    expect(composer).toHaveTextContent("Heard: “Tory”");
    const input = screen.getByLabelText("Corrected word or phrase");
    expect(input).toHaveValue("Tory");

    await user.clear(input);
    await user.type(input, "Tauri{Enter}");

    await waitFor(() => {
      expect(mockApi.flagRecordWordCorrection).toHaveBeenCalledWith({
        segmentIds: ["yt-seg-1"],
        speaker: "system",
        excerpt: "Tory",
        fullSegmentText: "Today we build a Tory app in Rust.",
        correctedExcerpt: "Tauri",
        sourceContext: "Google Chrome — Build Desktop Apps - YouTube",
      });
    });

    // Transcript line updates immediately on screen to the corrected word
    expect(
      await screen.findByText(/Today we build a/)
    ).toBeInTheDocument();
    expect(await screen.findByText("Tauri")).toBeInTheDocument();
  });

  it("lets you type the misheard word and correction from both Flag Mishear and the header mishear reporter", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.flagRecordWordCorrection.mockResolvedValue({
      clipId: "clip-flag-1",
      audioSeconds: 3.2,
      corrected: true,
      learnedTerms: ["Colima"],
      correctedSegmentText: "Restart Colima before running Docker.",
      speakerId: "system_audio",
      datasetStats: {
        clipCount: 10,
        goldCount: 4,
        totalDurationSecs: 223,
        totalBytes: 255000,
        datasetDir: "/tmp/dataset",
        learnedVocabCount: 2,
        correctionExampleCount: 2,
      },
    });

    mockApi.getBootstrapState.mockResolvedValue(
      createBootstrap({
        callActive: true,
        callMicActive: false,
        recentTranscripts: [
          seg("seg-mishear-1", -1500, "Restart Lima before running Docker."),
        ],
      })
    );

    render(<App />);

    // 1. Clicking "Flag Mishear" on a word opens the inline composer so you can type what was actually said
    const line = await screen.findByText(/Restart Lima before running Docker\./);
    await user.click(line);
    await user.click(await screen.findByText("Lima"));
    const dialBar = await screen.findByTestId("dial-in-phrase-bar");
    await user.click(
      within(dialBar).getByRole("button", { name: /Flag Mishear/i })
    );

    const composer = await screen.findByTestId("record-word-fix-composer");
    expect(composer).toHaveTextContent("Heard: “Lima”");
    const corrInput = screen.getByLabelText("Corrected word or phrase");
    expect(corrInput).toHaveValue("");
    await user.type(corrInput, "Colima{Enter}");

    await waitFor(() => {
      expect(mockApi.flagRecordWordCorrection).toHaveBeenCalledWith({
        segmentIds: ["seg-mishear-1"],
        speaker: "system",
        excerpt: "Lima",
        fullSegmentText: "Restart Lima before running Docker.",
        correctedExcerpt: "Colima",
        sourceContext: "Zoom — Weekly Architecture Sync",
      });
    });

    // 2. Header mishear reporter lets you write the misheard word directly alongside what was actually said
    const bugBtns = screen.getAllByRole("button", {
      name: "Report misheard audio to watcher",
    });
    await user.click(bugBtns[0]);

    const mishearComposer = await screen.findByTestId("record-mishear-composer");
    expect(mishearComposer).toBeInTheDocument();
    const misheardWordInput = screen.getByLabelText("Misheard word or phrase");
    const actualWordInput = screen.getByLabelText("What was actually said");
    await user.type(misheardWordInput, "docker");
    await user.type(actualWordInput, "Podman{Enter}");

    await waitFor(() => {
      expect(mockApi.flagRecordMishear).toHaveBeenCalledWith({
        excerpt: "docker",
        expectedNote: "Podman",
      });
    });
  });

  it("latches interim caption placement per utterance so growing words never jump between inline and standalone cards", async () => {
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: true,
        recentTranscripts: [
          // Finalized 4.5s ago -> first short interim starts as a fresh standalone card
          seg("pause-seg-1", -4500, "First section finished cleanly."),
        ],
      })
    );

    render(<App />);
    await screen.findByText(/First section finished cleanly\./);

    // 1. Short interim starts after a >3s pause -> mounts as standalone "interim-system" card
    emitHudEvent({
      type: "callTranscriptInterim",
      data: { speaker: "system", text: "Next topic", latencyMs: 42 },
    });
    const firstDraft = await screen.findByText("Next topic");
    const firstRow = firstDraft.closest("[data-segment-id]") as HTMLElement;
    expect(firstRow.getAttribute("data-segment-id")).toBe("interim-system");
    // Standalone interim typography matches finalized cards 1:1 (no height jump on confirm)
    expect(firstDraft.className).toContain("text-[12.5px]");

    // 2. As the same utterance grows to 10 words (which would lower estimated silence below 3s),
    //    it MUST stay latched in the standalone card instead of teleporting back inline!
    emitHudEvent({
      type: "callTranscriptInterim",
      data: {
        speaker: "system",
        text: "Next topic we want to explore is how SPMD types work across ranks",
        latencyMs: 44,
      },
    });
    const grownDraft = await screen.findByText(
      /Next topic we want to explore is how SPMD types work across ranks/
    );
    const grownRow = grownDraft.closest("[data-segment-id]") as HTMLElement;
    expect(grownRow.getAttribute("data-segment-id")).toBe("interim-system");

    // 3. A sudden mid-utterance collapse glitch (12 words -> 2 words) is suppressed so the
    //    live transcript never shrinks and bounces paragraphs downward.
    emitHudEvent({
      type: "callTranscriptInterim",
      data: { speaker: "system", text: "across ranks", latencyMs: 45 },
    });
    expect(
      screen.getByText(
        /Next topic we want to explore is how SPMD types work across ranks/
      )
    ).toBeInTheDocument();
  });

  it("does not wipe live interim captions or latency badge on Dashcam audio-level callStateChanged ticks", async () => {
    // Reproduces the exact Dashcam always-on TranscriptDrawer state:
    // callActive is false, transcriptDrawer is open via toolRoute/override,
    // and the 100ms audio-level poller emits callStateChanged(active: false, level).
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: false,
        recentTranscripts: [
          seg("dashcam-seg-1", -1500, "So Flash Attention is important."),
        ],
        toolRoute: {
          scenario: "interview",
          dictateReady: true,
          transcriptRecommended: true,
          meetingMicRecommended: false,
          briefReady: true,
          voiceHotkeyAction: "dictateApp",
          reason: "Active video audio detected",
        },
      })
    );

    render(<App />);
    await screen.findByText(/So Flash Attention is important\./);

    // 1. Live interim caption + latency badge arrive from Dashcam system audio
    emitHudEvent({
      type: "callTranscriptInterim",
      data: {
        speaker: "system",
        text: "And you can optimize it in the same way you optimize forward code.",
        latencyMs: 282,
      },
    });
    expect(
      await screen.findByText(
        /And you can optimize it in the same way you optimize forward code\./
      )
    ).toBeInTheDocument();
    expect(screen.getByText("282ms")).toBeInTheDocument();

    // 2. Repeated 100ms audio-level ticks with active: false MUST NOT clear interim or latency!
    emitHudEvent({
      type: "callStateChanged",
      data: {
        active: false,
        micActive: false,
        autoAnswer: false,
        level: 0.24,
        message: null,
      },
    });
    emitHudEvent({
      type: "callStateChanged",
      data: {
        active: false,
        micActive: false,
        autoAnswer: false,
        level: 0.11,
        message: null,
      },
    });
    expect(
      screen.getByText(
        /And you can optimize it in the same way you optimize forward code\./
      )
    ).toBeInTheDocument();
    expect(screen.getByText("282ms")).toBeInTheDocument();

    // 3. Stopping Dashcam system audio while callActive is false DOES clear stale interim & latency.
    emitHudEvent({
      type: "dashcamStatusChanged",
      data: {
        enabled: true,
        paused: true,
        autoSystemAudio: true,
        systemAudioActive: false,
        snapshotCount: 0,
        transcriptCount: 1,
        diskBytes: 0,
        retentionHours: 24,
        maxDiskMb: 500,
      },
    });
    await waitFor(() => {
      expect(
        screen.queryByText(
          /And you can optimize it in the same way you optimize forward code\./
        )
      ).not.toBeInTheDocument();
      expect(screen.queryByText("282ms")).not.toBeInTheDocument();
    });
  });

  it("uses a single unified PromptBar without manual Ask/Act mode tabs and routes prompts seamlessly", async () => {
    const user = userEvent.setup({ delay: null });
    mockApi.getBootstrapState.mockResolvedValueOnce(
      createBootstrap({
        callActive: false,
        focusedWindow: {
          appName: "Orca",
          windowTitle: "computer-hud",
          x: 0,
          y: 0,
          width: 1440,
          height: 900,
        },
      })
    );

    render(<App />);
    const input = await screen.findByLabelText("Prompt input");

    // No manual Ask / Act mode tabs cluttering the composer
    expect(screen.queryByTestId("composer-mode-ask")).not.toBeInTheDocument();
    expect(screen.queryByTestId("composer-mode-act")).not.toBeInTheDocument();
    expect(screen.queryByTestId("act-dry-run-toggle")).not.toBeInTheDocument();

    // Unified submission routes through captureAndAsk (where Rust runs conservative auto-routing)
    await user.type(input, "Toggle sidebar{enter}");
    await waitFor(() => {
      expect(mockApi.captureAndAsk).toHaveBeenCalledWith("Toggle sidebar", undefined);
    });
  });
});
