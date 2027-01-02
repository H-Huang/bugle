import { act } from "@testing-library/react";
import { vi } from "vitest";
import type {
  AppSettings,
  BootstrapState,
  HudCard,
  HudEvent,
  TranscriptSegment,
} from "../types";

// ---------------------------------------------------------------------------
// Shared in-memory mock Tauri IPC bridge so the real <App /> runs E2E in jsdom
// across parallel test files without duplicating harness boilerplate.
// ---------------------------------------------------------------------------

export type HudEventListener = (evt: HudEvent) => void;

export const listeners = new Set<HudEventListener>();

export function emitHudEvent(evt: HudEvent) {
  act(() => {
    for (const cb of listeners) {
      cb(evt);
    }
  });
}

export function createDefaultSettings(): AppSettings {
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
      toggleQueue: "Alt+Q",
      focusHud: "Alt+H",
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
    dashcam: {
      enabled: true,
      paused: false,
      autoSystemAudio: false,
      recordingConsentAcknowledged: true,
      recordingConsentAcknowledgedAt: "2026-12-30T00:00:00.000Z",
      retentionHours: 8,
      textRetentionDays: 14,
      maxDiskMb: 2048,
      ignoredAudioApps: ["Spotify", "Music", "Apple Music", "Tidal"],
      clipsDir: null,
    },
  };
}

export function createBootstrap(overrides: Partial<BootstrapState> = {}): BootstrapState {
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
    callPaused: false,
    callMicActive: false,
    callAutoAnswer: false,
    mcpEndpoint: "http://127.0.0.1:38491/mcp",
    mcpTokenPath: "/tmp/token",
    systemAudioBackend: "ScreenCaptureKit",
    systemAudioSupported: true,
    attentionQueue: {
      items: [],
      totalCount: 0,
      snoozedCount: 0,
      activeWatches: 0,
    },
    ...overrides,
  };
}

export const mockApi = {
  getBootstrapState: vi.fn(),
  updateSettings: vi.fn(),
  setSecretKey: vi.fn(),
  listAudioInputDevices: vi.fn(),
  listWhisperModels: vi.fn(),
  downloadWhisperModel: vi.fn(),
  deleteWhisperModel: vi.fn(),
  getVoiceDatasetStats: vi.fn(),
  openVoiceDatasetFolder: vi.fn(),
  openLocalDataExplorer: vi.fn(),
  onDataExplorerSection: vi.fn(),
  openVoiceDatasetInspector: vi.fn(),
  getVoiceDatasetInspectorState: vi.fn(),
  runVoiceDatasetAudit: vi.fn(),
  readVoiceInspectorWav: vi.fn(),
  updateVoiceInspectorClip: vi.fn(),
  deleteVoiceInspectorClip: vi.fn(),
  bulkExcludeQuarantinedClips: vi.fn(),
  clearVoiceDataset: vi.fn(),
  clearLearnedVocabulary: vi.fn(),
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
  setCallPaused: vi.fn(),
  toggleCallMic: vi.fn(),
  setCallAutoAnswer: vi.fn(),
  askCallCopilot: vi.fn(),
  inspectCallTranscript: vi.fn(),
  cancelCallInspect: vi.fn(),
  captureRecordingContextSnapshot: vi.fn(),
  saveCallTranscript: vi.fn(),
  openSavedTranscript: vi.fn(),
  listTranscriptSessions: vi.fn(),
  getTranscriptSession: vi.fn(),
  renameTranscriptSession: vi.fn(),
  deleteTranscriptSession: vi.fn(),
  mergeTranscriptSessions: vi.fn(),
  exportTranscriptSessionMarkdown: vi.fn(),
  startNewTranscriptSession: vi.fn(),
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
  startVoiceRecording: vi.fn(),
  stopVoiceAndSubmit: vi.fn(),
  cancelActiveStream: vi.fn(),
  dismissCard: vi.fn(),
  clearCards: vi.fn(),
  triggerCardAction: vi.fn(),
  getMcpConfigSnippet: vi.fn(),
  rotateMcpToken: vi.fn(),
  getMcpClientsStatus: vi.fn(),
  getMcpUsageStats: vi.fn(),
  getMcpUsageAnalytics: vi.fn(),
  getPipelinePerfStats: vi.fn(),
  resetPipelinePerfStats: vi.fn(),
  getAppResourceUsage: vi.fn(),
  getHardwareTier: vi.fn(),
  applyHardwareTierDefaults: vi.fn(),
  unloadLocalAiWorker: vi.fn(),
  installMcpClient: vi.fn(),
  uninstallMcpClient: vi.fn(),
  setMcpRuleEnabled: vi.fn(),
  pickLocalPath: vi.fn(),
  revealLocalPath: vi.fn(),
  copyToClipboard: vi.fn(),
  setCompactMode: vi.fn(),
  setSettingsWindowExpanded: vi.fn(),
  toggleAlwaysOnVoiceMute: vi.fn(),
  getAnchorPillState: vi.fn(),
  anchorPillSetExpanded: vi.fn(),
  anchorPillAsk: vi.fn(),
  anchorPillDismiss: vi.fn(),
  anchorPillReopenCard: vi.fn(),
  anchorPillSendToHud: vi.fn(),
  onAnchorPillState: vi.fn(),
  onAnchorPillDelta: vi.fn(),
  getUpdaterStatus: vi.fn(),
  checkForUpdates: vi.fn(),
  listAvailableReleases: vi.fn(),
  installUpdate: vi.fn(),
  setAttentionFlowMode: vi.fn(),
  watchCurrentOrcaThread: vi.fn(),
  focusAttentionItem: vi.fn(),
  focusNextAttentionItem: vi.fn(),
  snoozeAttentionItem: vi.fn(),
  dismissAttentionItem: vi.fn(),
  returnFocusToPreviousApp: vi.fn(),
  onUpdateProgress: vi.fn(),
  onUpdateAvailable: vi.fn(),
  onOpenUpdatesSettings: vi.fn(),
  getOwnerVoiceprintStatus: vi.fn(),
  startOwnerVoiceCapture: vi.fn(),
  cancelOwnerVoiceCapture: vi.fn(),
  finishOwnerVoiceSample: vi.fn(),
  testOwnerVoiceMatch: vi.fn(),
  getOwnerVoiceEnrollmentClipWav: vi.fn(),
  deleteOwnerVoiceSample: vi.fn(),
  clearOwnerVoiceprint: vi.fn(),
  getPersonalLoraStatus: vi.fn(),
  startPersonalLoraTraining: vi.fn(),
  runPersonalLoraEval: vi.fn(),
  revertPersonalParakeetModel: vi.fn(),
  cancelPersonalLoraTraining: vi.fn(),
  setPersonalLoraSchedule: vi.fn(),
  onPersonalLoraStatus: vi.fn(),
  getMyDataOverview: vi.fn(),
  refreshAdaptiveProfile: vi.fn(),
  updateAdaptiveProfileOverrides: vi.fn(),
  resetAdaptiveProfile: vi.fn(),
  queryMyDataTimeline: vi.fn(),
  clearMyDataStore: vi.fn(),
  openMyDataPath: vi.fn(),
  getMyDataFrictionAnalytics: vi.fn(),
  recordShortcutUsage: vi.fn(),
  queryMyDataDbTable: vi.fn(),
  setFrictionSignalStatus: vi.fn(),
  setCrashStatus: vi.fn(),
  reportFrontendCrash: vi.fn(),
  listMyDataWorkEpisodes: vi.fn(),
  getMyDataWorkEpisode: vi.fn(),
  setWorkEpisodeShareState: vi.fn(),
  connectTraceAccount: vi.fn(),
  disconnectTraceAccount: vi.fn(),
  setTraceSharingConfig: vi.fn(),
  previewMyDataTraceExport: vi.fn(),
  exportMyDataWorkTraces: vi.fn(),
  setVoiceAppAction: vi.fn(),
  setVoiceAppStyle: vi.fn(),
  previewDictationStyle: vi.fn(),
  pollStylePlaygroundVoiceCapture: vi.fn(),
  finishStylePlaygroundVoiceCapture: vi.fn(),
  triggerDevPreview: vi.fn(),
  clearDevPreviews: vi.fn(),
  listInstalledAdapters: vi.fn(),
  resolveActiveAdapter: vi.fn(),
  reloadInstalledAdapters: vi.fn(),
  setAdapterEnabled: vi.fn(),
  openAdaptersFolder: vi.fn(),
  createStarterAdapter: vi.fn(),
  setPromptBarFocused: vi.fn(),
  cancelPromptBarDictation: vi.fn(),
  sendActiveAskVoice: vi.fn(),
  cancelActiveAutoSend: vi.fn(),
  getSmartTurnStatus: vi.fn(),
  stopTtsSpeech: vi.fn(),
  speakCardReply: vi.fn(),
  initWindowPositionPersistence: vi.fn(),
  applyHudWindowSizePreset: vi.fn(),
  probeAnchorLocalModel: vi.fn(),
  listEmbeddedLlmModels: vi.fn(),
  listProviderModels: vi.fn(),
  downloadEmbeddedLlmModel: vi.fn(),
  deleteEmbeddedLlmModel: vi.fn(),
  anchorPillSetInputFocused: vi.fn(),
  anchorPillToggleDictation: vi.fn(),
  anchorPillCancelDictation: vi.fn(),
  getWorkBrief: vi.fn(),
  refreshWorkBrief: vi.fn(),
  listThreadCatchupCards: vi.fn(),
  revertThreadAutoRename: vi.fn(),
  askSettingsAssistant: vi.fn(),
  onAnchorPillVoice: vi.fn(),
  onPromptBarVoice: vi.fn(),
  onOwnerVoiceLevel: vi.fn(),
  onHudEvent: vi.fn(),
};

let baseTimeMs = Date.now() - 4_000;

export function isoAt(offsetMs: number): string {
  return new Date(baseTimeMs + offsetMs).toISOString();
}

export function seg(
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

export function resetHudAppMocks() {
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
  mockApi.anchorPillReopenCard.mockResolvedValue(null);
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
  mockApi.setCallPaused.mockImplementation(async (paused: boolean) => paused);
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
  mockApi.getMcpClientsStatus.mockResolvedValue([]);
  mockApi.getMcpUsageStats.mockResolvedValue({
    totalCalls: 0,
    errorCalls: 0,
    lastCalledAt: null,
    lastTool: null,
    toolCounts: {},
    connectedClients: [],
    slowCalls: 0,
    toolLatencies: {},
    recentSlowCalls: [],
  });
  mockApi.getMcpUsageAnalytics.mockResolvedValue({
    sinceDays: 30,
    totalCalls: 0,
    errorCalls: 0,
    errorRate: 0,
    slowCalls: 0,
    totalPayloadBytes: 0,
    uniqueToolsUsed: 0,
    registeredToolCount: 26,
    byTool: [],
    unusedTools: [],
    byClient: [],
    byDay: [],
  });
  mockApi.getPipelinePerfStats.mockResolvedValue({
    contextPipeline: {
      totalTicks: 0,
      unchangedSkips: 0,
      changedSnapshots: 0,
      redactedTicks: 0,
      ocrRuns: 0,
      ocrReused: 0,
      slowTicks: 0,
      dictationYields: 0,
      windowSize: 0,
      stages: {
        total: { avgMs: 0, p95Ms: 0, maxMs: 0, lastMs: 0, samples: 0 },
        inspect: { avgMs: 0, p95Ms: 0, maxMs: 0, lastMs: 0, samples: 0 },
        excludeWindows: { avgMs: 0, p95Ms: 0, maxMs: 0, lastMs: 0, samples: 0 },
        capture: { avgMs: 0, p95Ms: 0, maxMs: 0, lastMs: 0, samples: 0 },
        ocr: { avgMs: 0, p95Ms: 0, maxMs: 0, lastMs: 0, samples: 0 },
        redact: { avgMs: 0, p95Ms: 0, maxMs: 0, lastMs: 0, samples: 0 },
        store: { avgMs: 0, p95Ms: 0, maxMs: 0, lastMs: 0, samples: 0 },
      },
      lastTick: null,
      recentSlowTicks: [],
    },
    mcp: {
      totalCalls: 0,
      lastCalledAt: null,
      lastTool: null,
      toolCounts: {},
      connectedClients: [],
      slowCalls: 0,
      toolLatencies: {},
      recentSlowCalls: [],
    },
  });
  mockApi.getAppResourceUsage.mockResolvedValue({
    mainPid: 1000,
    mainCpuPercent: 2.1,
    mainRssBytes: 420 * 1024 * 1024,
    llmWorkerRunning: false,
    llmWorkerPid: null,
    llmLoadedModel: null,
    llmCpuPercent: 0,
    llmRssBytes: 0,
    llmIdleSecs: null,
    loadedWhisperModels: ["small.en-q5_1"],
    hotMomentCount: 4,
    hotMomentBytes: 180 * 1024,
    totalCpuPercent: 2.1,
    totalRssBytes: 420 * 1024 * 1024,
  });
  mockApi.getHardwareTier.mockResolvedValue({
    tier: "balanced",
    tierNumber: 2,
    tierLabel: "Balanced",
    summary: "Tier 2 (Balanced) · 16 GB RAM · 10 cores · Apple Silicon · 120 GB free",
    profile: {
      os: "macos",
      arch: "aarch64",
      totalRamBytes: 16 * 1024 ** 3,
      totalRamGb: 16,
      logicalCores: 10,
      physicalCores: 10,
      gpuClass: "appleSiliconUnified",
      appleSilicon: true,
      freeDiskBytes: 120 * 1024 ** 3,
      freeDiskGb: 120,
      chipName: "Apple M3",
    },
    recommendation: {
      sttModelId: "parakeet-tdt-0.6b-v2",
      sttLabel: "Parakeet TDT 0.6B v2 (~616 MB)",
      sttStreamingModelId: "auto",
      localLlmDefaultEnabled: false,
      localLlmOptInSupported: true,
      recommendedLocalLlmId: "qwen3.5-2b-q4",
      localLlmGuidance:
        "Built-in local AI is off by default — frontier cloud models via API key give much stronger answers with 0 MB local RAM.",
      watchingDefaultEnabled: true,
      ocrDefaultEnabled: true,
      watchIntervalMs: 3000,
      dashcamMaxStorageMb: 2048,
      sttIdleEvictSecs: 600,
      voiceLoraSupported: true,
    },
    warnings: [],
  });
  mockApi.applyHardwareTierDefaults.mockImplementation(
    async () => createBootstrap().settings
  );
  mockApi.unloadLocalAiWorker.mockResolvedValue({
    mainPid: 1000,
    mainCpuPercent: 2.0,
    mainRssBytes: 420 * 1024 * 1024,
    llmWorkerRunning: false,
    llmWorkerPid: null,
    llmLoadedModel: null,
    llmCpuPercent: 0,
    llmRssBytes: 0,
    llmIdleSecs: null,
    loadedWhisperModels: ["small.en-q5_1"],
    hotMomentCount: 4,
    hotMomentBytes: 180 * 1024,
    totalCpuPercent: 2.0,
    totalRssBytes: 420 * 1024 * 1024,
  });
  mockApi.resetPipelinePerfStats.mockResolvedValue(undefined);
  mockApi.installMcpClient.mockResolvedValue({
    client: {
      id: "antigravity",
      name: "Antigravity",
      configPath: "/Users/test/.gemini/config/mcp_config.json",
      detected: true,
      configured: true,
      needsUpdate: false,
      rulePath: "/Users/test/.gemini/config/skills/computer-hud/SKILL.md",
      ruleInstalled: true,
      ruleNeedsUpdate: false,
      binaryPath: "/usr/local/bin/computer-hud-mcp",
      binaryAvailable: true,
      restartHint: "Start a new chat or reload MCP servers in Antigravity to activate.",
    },
    message:
      "Enabled Computer HUD MCP + auto-context rule for Antigravity. Start a new chat or reload MCP servers in Antigravity to activate.",
  });
  mockApi.getMcpConfigSnippet.mockResolvedValue('{"mcpServers":{}}');
  mockApi.rotateMcpToken.mockResolvedValue("/tmp/token");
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
  mockApi.listTranscriptSessions.mockResolvedValue([]);
  mockApi.getTranscriptSession.mockResolvedValue(null);
  mockApi.renameTranscriptSession.mockResolvedValue(null);
  mockApi.deleteTranscriptSession.mockResolvedValue(true);
  mockApi.mergeTranscriptSessions.mockResolvedValue(null);
  mockApi.exportTranscriptSessionMarkdown.mockResolvedValue({
    fileName: "2026-12-28_11-00-00_rust-async-deep-dive.md",
    path: "/Users/test/Documents/Bugle/Transcripts/2026-12-28_11-00-00_rust-async-deep-dive.md",
    sectionCount: 1,
    flagCount: 0,
    pageContextCount: 0,
  });
  mockApi.startNewTranscriptSession.mockResolvedValue(null);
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
  mockApi.getUpdaterStatus.mockResolvedValue({
    currentVersion: "0.1.0",
    channel: "stable",
    configured: true,
    autoCheck: true,
    manifestUrl:
      "https://github.com/H-Huang/bugle/releases/latest/download/latest.json",
    repoUrl: "https://github.com/H-Huang/bugle",
    installing: false,
    restartRequired: false,
    pendingVersion: null,
    lastCheck: null,
  });
  mockApi.checkForUpdates.mockResolvedValue({
    currentVersion: "0.1.0",
    channel: "stable",
    configured: true,
    updateAvailable: false,
    latestVersion: null,
    releaseNotes: null,
    publishedAt: null,
    targetTag: null,
    manifestUrl:
      "https://github.com/H-Huang/bugle/releases/latest/download/latest.json",
    isDowngrade: false,
    checkedAt: isoAt(0),
    statusMessage: "You are on the latest version for this channel.",
  });
  mockApi.listAvailableReleases.mockResolvedValue([]);
  mockApi.installUpdate.mockResolvedValue({
    currentVersion: "0.1.0",
    channel: "stable",
    configured: true,
    autoCheck: true,
    manifestUrl:
      "https://github.com/H-Huang/bugle/releases/latest/download/latest.json",
    repoUrl: "https://github.com/H-Huang/bugle",
    installing: false,
    restartRequired: true,
    pendingVersion: "0.2.0",
    lastCheck: null,
  });
  mockApi.onUpdateProgress.mockResolvedValue(() => {});
  mockApi.onUpdateAvailable.mockResolvedValue(() => {});
  mockApi.onOpenUpdatesSettings.mockResolvedValue(() => {});
  mockApi.setAttentionFlowMode.mockImplementation(
    async (enabled: boolean, appScope?: string | null) => ({
      items: [],
      totalCount: 0,
      snoozedCount: 0,
      activeWatches: 0,
      flowAutoAdvance: enabled,
      flowAutoAdvanceApp: appScope ?? null,
    })
  );
  mockApi.watchCurrentOrcaThread.mockResolvedValue({
    items: [],
    totalCount: 0,
    snoozedCount: 0,
    activeWatches: 1,
    flowAutoAdvance: true,
  });
  mockApi.focusAttentionItem.mockResolvedValue(true);
  mockApi.focusNextAttentionItem.mockResolvedValue(null);
  mockApi.snoozeAttentionItem.mockResolvedValue(true);
  mockApi.dismissAttentionItem.mockResolvedValue(true);
  mockApi.returnFocusToPreviousApp.mockResolvedValue(true);
  mockApi.getOwnerVoiceprintStatus.mockResolvedValue({
    enrolled: false,
    sampleCount: 0,
    backendId: "acoustic",
    activeBackendId: "acoustic",
    needsReEnroll: false,
    neuralAneReady: false,
    threshold: 0.62,
    enabled: false,
    strictManual: false,
    enrollmentClipsSaved: 0,
    datasetDir: "/tmp/voice-dataset",
    enrollmentClips: [],
  });
  mockApi.startOwnerVoiceCapture.mockResolvedValue(undefined);
  mockApi.cancelOwnerVoiceCapture.mockResolvedValue(undefined);
  mockApi.finishOwnerVoiceSample.mockResolvedValue(undefined);
  mockApi.testOwnerVoiceMatch.mockResolvedValue(undefined);
  mockApi.getOwnerVoiceEnrollmentClipWav.mockResolvedValue("");
  mockApi.deleteOwnerVoiceSample.mockResolvedValue(undefined);
  mockApi.clearOwnerVoiceprint.mockResolvedValue(undefined);
  mockApi.getPersonalLoraStatus.mockResolvedValue(null);
  mockApi.startPersonalLoraTraining.mockResolvedValue(null);
  mockApi.runPersonalLoraEval.mockResolvedValue(null);
  mockApi.revertPersonalParakeetModel.mockResolvedValue(null);
  mockApi.cancelPersonalLoraTraining.mockResolvedValue(null);
  mockApi.setPersonalLoraSchedule.mockResolvedValue(null);
  mockApi.onPersonalLoraStatus.mockResolvedValue(() => {});
  mockApi.getMyDataOverview.mockResolvedValue(null);
  mockApi.refreshAdaptiveProfile.mockResolvedValue(null);
  mockApi.updateAdaptiveProfileOverrides.mockResolvedValue(null);
  mockApi.resetAdaptiveProfile.mockResolvedValue(null);
  mockApi.queryMyDataTimeline.mockResolvedValue([]);
  mockApi.clearMyDataStore.mockResolvedValue(null);
  mockApi.openMyDataPath.mockResolvedValue(undefined);
  mockApi.getMyDataFrictionAnalytics.mockResolvedValue(null);
  mockApi.recordShortcutUsage.mockResolvedValue(undefined);
  mockApi.queryMyDataDbTable.mockResolvedValue(null);
  mockApi.setFrictionSignalStatus.mockResolvedValue(undefined);
  mockApi.setCrashStatus.mockResolvedValue(true);
  mockApi.reportFrontendCrash.mockResolvedValue(null);
  mockApi.listMyDataWorkEpisodes.mockResolvedValue([]);
  mockApi.getMyDataWorkEpisode.mockResolvedValue(null);
  mockApi.setWorkEpisodeShareState.mockResolvedValue(null);
  mockApi.connectTraceAccount.mockResolvedValue(null);
  mockApi.disconnectTraceAccount.mockResolvedValue(null);
  mockApi.setTraceSharingConfig.mockResolvedValue(null);
  mockApi.previewMyDataTraceExport.mockResolvedValue(null);
  mockApi.exportMyDataWorkTraces.mockResolvedValue(null);
  mockApi.setVoiceAppAction.mockResolvedValue(undefined);
  mockApi.setVoiceAppStyle.mockResolvedValue(undefined);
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
      let resolutionSource: "appOverride" | "defaultStyle" | "autoDetected" = "autoDetected";
      if (overrideEntry) {
        resolvedStyle = overrideEntry[1];
        resolutionSource = "appOverride";
      } else if (req.defaultStyle && req.defaultStyle !== "auto") {
        resolvedStyle = req.defaultStyle;
        resolutionSource = "defaultStyle";
      } else if (["slack", "messages", "discord"].some((k) => appLower.includes(k))) {
        resolvedStyle = "casual";
      } else if (["orca", "vs code", "code", "cursor", "terminal"].some((k) => appLower.includes(k))) {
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
  mockApi.pollStylePlaygroundVoiceCapture.mockResolvedValue({
    recording: true,
    totalSamples: 19_200,
    durationSecs: 1.2,
    level: 0.48,
    rawText: "Open cargo dot toml",
    decodeMs: 96,
    liveStreaming: true,
  });
  mockApi.finishStylePlaygroundVoiceCapture.mockResolvedValue({
    rawText: "Open cargo dot toml and main dot rs.",
    durationSecs: 1.8,
    decodeMs: 112,
  });
  mockApi.triggerDevPreview.mockResolvedValue("Triggered preview.");
  mockApi.clearDevPreviews.mockResolvedValue(2);
  mockApi.listInstalledAdapters.mockResolvedValue([]);
  mockApi.resolveActiveAdapter.mockResolvedValue(null);
  mockApi.reloadInstalledAdapters.mockResolvedValue([]);
  mockApi.setAdapterEnabled.mockResolvedValue([]);
  mockApi.openAdaptersFolder.mockResolvedValue(undefined);
  mockApi.createStarterAdapter.mockResolvedValue(undefined);
  mockApi.setPromptBarFocused.mockResolvedValue(undefined);
  mockApi.cancelPromptBarDictation.mockResolvedValue(undefined);
  mockApi.sendActiveAskVoice.mockResolvedValue(undefined);
  mockApi.cancelActiveAutoSend.mockResolvedValue(undefined);
  mockApi.getSmartTurnStatus.mockResolvedValue({
    available: false,
    downloading: false,
    loaded: false,
    modelPath: "",
    error: null,
  });
  mockApi.stopTtsSpeech.mockResolvedValue(undefined);
  mockApi.speakCardReply.mockResolvedValue(undefined);
  mockApi.initWindowPositionPersistence.mockReturnValue(() => {});
  mockApi.applyHudWindowSizePreset.mockResolvedValue(undefined);
  mockApi.probeAnchorLocalModel.mockResolvedValue(null);
  mockApi.listEmbeddedLlmModels.mockResolvedValue([]);
  mockApi.listProviderModels.mockResolvedValue([]);
  mockApi.downloadEmbeddedLlmModel.mockResolvedValue(undefined);
  mockApi.deleteEmbeddedLlmModel.mockResolvedValue(undefined);
  mockApi.anchorPillSetInputFocused.mockResolvedValue(undefined);
  mockApi.anchorPillToggleDictation.mockResolvedValue(undefined);
  mockApi.anchorPillCancelDictation.mockResolvedValue(undefined);
  mockApi.getWorkBrief.mockResolvedValue(null);
  mockApi.refreshWorkBrief.mockResolvedValue(null);
  mockApi.listThreadCatchupCards.mockResolvedValue([]);
  mockApi.revertThreadAutoRename.mockResolvedValue(false);
  mockApi.askSettingsAssistant.mockResolvedValue({
    llmUsed: false,
    modelLabel: null,
    supportStatus: "info",
    answer: "",
    proposedChanges: [],
    relatedSettingIds: [],
    followUpHint: null,
  });
  mockApi.onAnchorPillVoice.mockResolvedValue(() => {});
  mockApi.onPromptBarVoice.mockResolvedValue(() => {});
  mockApi.onOwnerVoiceLevel.mockResolvedValue(() => {});
}
