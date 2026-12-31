import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type {
  AppSettings,
  MyDataOverview,
  MyDataTimelineItem,
} from "../types";

const mockApi = vi.hoisted(() => ({
  getMyDataOverview: vi.fn(),
  refreshAdaptiveProfile: vi.fn(),
  updateAdaptiveProfileOverrides: vi.fn(),
  resetAdaptiveProfile: vi.fn(),
  queryMyDataTimeline: vi.fn(),
  clearMyDataStore: vi.fn(),
  openMyDataPath: vi.fn(),
  openLocalDataExplorer: vi.fn(),
  openVoiceDatasetInspector: vi.fn(),
  getMyDataFrictionAnalytics: vi.fn(),
  queryMyDataDbTable: vi.fn(),
  setFrictionSignalStatus: vi.fn(),
  setCrashStatus: vi.fn(),
  listMyDataWorkEpisodes: vi.fn(),
  getMyDataWorkEpisode: vi.fn(),
  setWorkEpisodeShareState: vi.fn(),
  connectTraceAccount: vi.fn(),
  disconnectTraceAccount: vi.fn(),
  setTraceSharingConfig: vi.fn(),
  previewMyDataTraceExport: vi.fn(),
  exportMyDataWorkTraces: vi.fn(),
}));

vi.mock("../lib/ipc", () => ({
  api: mockApi,
}));

import { MyDataTab } from "../settings/MyDataTab";

function makeSettings(): AppSettings {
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
      customVocabulary: [],
      autoLearnVocabulary: true,
      dataCollection: {
        mode: "off",
        maxStorageMb: 500,
        speakerId: "",
      },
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
      ignoredAudioApps: ["Spotify"],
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

const SAMPLE_OVERVIEW: MyDataOverview = {
  dataRootDir: "/Users/test/Library/Application Support/computer-hud",
  totalBytes: 589 * 1024 * 1024,
  stores: [
    {
      id: "voiceDataset",
      label: "Voice Training Dataset & Personal Vocabulary",
      description:
        "16 kHz WAV clips, manifest.jsonl, learned terms, and your manual corrections used to personalize local Whisper models.",
      itemCount: 42,
      sizeBytes: 12 * 1024 * 1024,
      path: "/Users/test/Library/Application Support/computer-hud/voice-dataset",
      usedForLocalTraining: true,
      retentionNote: "Capped at 500 MB",
      lastUpdatedAt: "2026-12-26T01:05:00Z",
    },
    {
      id: "dashcam",
      label: "Dashcam Screen & Transcript Memory",
      description:
        "Local SQLite FTS5 index of screen OCR/AX text, keyframes, and diarized call/audio transcripts.",
      itemCount: 2217,
      sizeBytes: 525 * 1024 * 1024,
      path: "/Users/test/Library/Application Support/computer-hud/dashcam",
      usedForLocalTraining: false,
      retentionNote: "Rolling 4h / 500 MB cap",
    },
    {
      id: "activityLog",
      label: "Interaction & Activity Timeline",
      description:
        "Chronological log of app/window switches, dictated text, Ask HUD prompts, and call interactions.",
      itemCount: 1306,
      sizeBytes: 1024 * 1024,
      path: "/Users/test/Library/Application Support/computer-hud/activity-log.jsonl",
      usedForLocalTraining: true,
      retentionNote: "Local JSONL (20 MB cap)",
    },
  ],
  personalization: {
    voiceCollectionEnabled: false,
    autoLearnVocabulary: true,
    clipCount: 18,
    goldCount: 5,
    totalDurationSecs: 390,
    totalBytes: 12 * 1024 * 1024,
    learnedVocabCount: 24,
    correctionCount: 5,
    topLearnedTerms: ["Antigravity", "Silero", "CoreML"],
    recentCorrections: [
      {
        heard: "sierra vad",
        intended: "Silero VAD",
        timestamp: "2026-12-26T01:00:00Z",
      },
    ],
    datasetDir:
      "/Users/test/Library/Application Support/computer-hud/voice-dataset",
  },
};

const SAMPLE_TIMELINE: MyDataTimelineItem[] = [
  {
    id: "act-1",
    timestamp: "2026-12-26T01:02:00Z",
    kind: "dictation",
    appName: "Orca · main",
    subtitle: "✓ Sent",
    text: "Fix the Whisper first-start race condition",
    source: "live-dictation",
    trainingEligible: true,
  },
  {
    id: "snap-2",
    timestamp: "2026-12-26T01:01:00Z",
    kind: "snapshot",
    appName: "Google Chrome",
    subtitle: "Pull Request #42",
    text: "Reviewing diff on main branch",
    source: "dashcam-snapshot",
    trainingEligible: false,
  },
];

describe("MyDataTab", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockApi.getMyDataOverview.mockResolvedValue(SAMPLE_OVERVIEW);
    mockApi.queryMyDataTimeline.mockResolvedValue(SAMPLE_TIMELINE);
    mockApi.clearMyDataStore.mockResolvedValue({
      ...SAMPLE_OVERVIEW,
      totalBytes: 64 * 1024 * 1024,
      stores: SAMPLE_OVERVIEW.stores.map((s) =>
        s.id === "dashcam" ? { ...s, itemCount: 0, sizeBytes: 0 } : s
      ),
    });
    mockApi.openMyDataPath.mockResolvedValue(undefined);
    mockApi.openLocalDataExplorer.mockResolvedValue(undefined);
    mockApi.openVoiceDatasetInspector.mockResolvedValue(undefined);
    mockApi.getMyDataFrictionAnalytics.mockResolvedValue({
      dbPath:
        "/Users/test/Library/Application Support/computer-hud/dashcam/memory.db",
      tableCounts: {
        snapshots: 12,
        transcripts: 8,
        clips: 1,
        devUtterances: 10,
        devFrictionSignals: 2,
        devFlags: 1,
        workEpisodes: 3,
        workEvents: 14,
      },
      analytics: {
        sinceDays: 30,
        totalUtterances: 10,
        totalSignals: 2,
        totalFlags: 1,
        overallFrictionRate: 0.2,
        byApp: [
          {
            key: "Cursor",
            utterances: 6,
            totalSignals: 2,
            heavyBackspaces: 1,
            missedSubmits: 1,
            frictionRate: 2 / 6,
          },
        ],
        byCommit: [
          {
            key: "abc1234",
            utterances: 10,
            totalSignals: 2,
            heavyBackspaces: 1,
            missedSubmits: 1,
            frictionRate: 0.2,
          },
        ],
        recentSignals: [],
      },
    });
    mockApi.queryMyDataDbTable.mockResolvedValue({
      table: "dev_friction_signals",
      totalCount: 2,
      rows: [
        {
          id: "sig-1",
          tsMs: Date.parse("2026-04-20T18:00:00.000Z"),
          primaryLabel: "Cursor",
          badge: "auto_missed_submit",
          status: "open",
          summary: "what files are in this repo",
          meta: ["2.4s delay", "rms 0.041", "@abc1234"],
          artifactPath:
            "/Users/test/Library/Application Support/computer-hud/dev-recorder/signals/sig-1",
          rawJson: {
            id: "sig-1",
            trigger: "auto_missed_submit",
            utteranceId: "utt-1",
            appName: "Cursor",
          },
        },
      ],
    });
    mockApi.setFrictionSignalStatus.mockResolvedValue(true);
    mockApi.listMyDataWorkEpisodes.mockResolvedValue([
      {
        id: "ep-1",
        startedAtMs: Date.parse("2026-04-20T18:00:00.000Z"),
        endedAtMs: Date.parse("2026-04-20T18:02:15.000Z"),
        workspaceProject: "computer-hud",
        primaryApp: "Cursor",
        apps: ["Cursor", "Google Chrome"],
        title: "Implement work_episodes table in memory.db",
        eventCount: 2,
        dictationCount: 1,
        askCount: 0,
        frictionCount: 0,
        flagCount: 0,
        shareState: "local",
      },
    ]);
    mockApi.getMyDataWorkEpisode.mockResolvedValue({
      schemaVersion: 1,
      episode: {
        id: "ep-1",
        startedAtMs: Date.parse("2026-04-20T18:00:00.000Z"),
        endedAtMs: Date.parse("2026-04-20T18:02:15.000Z"),
        workspaceProject: "computer-hud",
        primaryApp: "Cursor",
        apps: ["Cursor", "Google Chrome"],
        title: "Implement work_episodes table in memory.db",
        eventCount: 2,
        dictationCount: 1,
        askCount: 0,
        frictionCount: 0,
        flagCount: 0,
        shareState: "local",
      },
      events: [
        {
          id: "ev-1",
          episodeId: "ep-1",
          seq: 1,
          tsMs: Date.parse("2026-04-20T18:00:00.000Z"),
          kind: "app_switch",
          source: "active-window",
          appName: "Google Chrome",
          windowTitle: "SQLite WAL Mode",
          contextLabel: "SQLite WAL Mode",
          urlDomain: "sqlite.org",
          triggerAction: null,
          summary: "Switched to Google Chrome",
          refTable: null,
          refId: null,
          metadata: {},
        },
        {
          id: "ev-2",
          episodeId: "ep-1",
          seq: 2,
          tsMs: Date.parse("2026-04-20T18:02:15.000Z"),
          kind: "dictation",
          source: "live-dictation",
          appName: "Cursor",
          windowTitle: "computer-hud — store.rs",
          contextLabel: "✓ Sent",
          urlDomain: null,
          triggerAction: "live-dictation",
          summary: "Implement work_episodes table in memory.db",
          refTable: null,
          refId: "card-2",
          metadata: {},
        },
      ],
    });
    mockApi.setWorkEpisodeShareState.mockResolvedValue(true);
    mockApi.previewMyDataTraceExport.mockResolvedValue({
      userId: null,
      optInEnabled: false,
      consent: {
        policyVersion: "2026-12-30",
        consentedPurposes: [],
        consentedAt: null,
      },
      approvedEpisodeCount: 1,
      totalEventCount: 2,
      redactionCount: 2,
      redactionSamples: [
        {
          episodeId: "ep-1",
          eventSeq: 2,
          field: "event.summary",
          before: "Email bob@company.io at /Users/alice/repo",
          after: "Email [REDACTED_EMAIL] at ~/repo",
        },
      ],
      sampleJsonlLine:
        '{"schemaVersion":2,"userId":"usr_a1b2c3d4e5f60718","consent":{"policyVersion":"2026-12-30","consentedPurposes":["cloudSync"],"consentedAt":"2026-12-30T18:05:00Z"},"episode":{"id":"ep-1"},"events":[]}',
    });
    mockApi.connectTraceAccount.mockImplementation(async ({ provider, email, displayName }) => ({
      ...makeSettings(),
      account: {
        userId: "usr_a1b2c3d4e5f60718",
        provider: provider ?? "google",
        email: email ?? null,
        displayName: displayName ?? null,
        connectedAtMs: Date.parse("2026-04-20T18:05:00.000Z"),
      },
      traceSharing: {
        optInEnabled: false,
        cloudSync: false,
        productAnalytics: false,
        modelTraining: false,
        policyVersion: null,
        consentedAt: null,
        consentedAtMs: null,
        includeDictationText: true,
        scrubPiiAndPaths: true,
        lastExportedAtMs: null,
      },
    }));
    mockApi.disconnectTraceAccount.mockResolvedValue({
      ...makeSettings(),
      account: null,
      traceSharing: {
        optInEnabled: false,
        cloudSync: false,
        productAnalytics: false,
        modelTraining: false,
        policyVersion: null,
        consentedAt: null,
        consentedAtMs: null,
        includeDictationText: true,
        scrubPiiAndPaths: true,
        lastExportedAtMs: null,
      },
    });
    mockApi.setTraceSharingConfig.mockImplementation(async (config) => {
      const hasAnyPurpose = Boolean(
        config.cloudSync || config.productAnalytics || config.modelTraining
      );
      return {
        ...makeSettings(),
        account: {
          userId: "usr_a1b2c3d4e5f60718",
          provider: "google",
          email: "dev@gmail.com",
          displayName: "Dev",
          connectedAtMs: Date.parse("2026-04-20T18:05:00.000Z"),
        },
        traceSharing: {
          ...config,
          optInEnabled: hasAnyPurpose,
          policyVersion: hasAnyPurpose ? "2026-12-30" : null,
          consentedAt: hasAnyPurpose ? "2026-12-30T18:05:00Z" : null,
          consentedAtMs: hasAnyPurpose
            ? Date.parse("2026-12-30T18:05:00Z")
            : null,
        },
      };
    });
    mockApi.exportMyDataWorkTraces.mockResolvedValue({
      exportDir:
        "/Users/test/Library/Application Support/computer-hud/trace-exports/20260420-180500-usr_a1b2c3d4e5f60718",
      manifestPath:
        "/Users/test/Library/Application Support/computer-hud/trace-exports/20260420-180500-usr_a1b2c3d4e5f60718/manifest.json",
      jsonlPath:
        "/Users/test/Library/Application Support/computer-hud/trace-exports/20260420-180500-usr_a1b2c3d4e5f60718/episodes.jsonl",
      manifest: {
        schemaVersion: 2,
        exportedAtMs: Date.parse("2026-04-20T18:05:00.000Z"),
        userId: "usr_a1b2c3d4e5f60718",
        authProvider: "google",
        consent: {
          policyVersion: "2026-12-30",
          consentedPurposes: ["cloudSync"],
          consentedAt: "2026-12-30T18:05:00Z",
        },
        biometricVoiceprintsExcluded: true,
        excludedLocalOnlyFiles: ["voiceprints.json"],
        episodeCount: 1,
        eventCount: 2,
        redactionCount: 2,
        includeDictationText: true,
        scrubPiiAndPaths: true,
        episodesJsonlSha256: "deadbeef".repeat(8),
      },
    });
  });

  it("renders local footprint, stores, learned vocabulary, corrections, and timeline", async () => {
    render(
      <MyDataTab
        draft={makeSettings()}
        commitDraft={vi.fn()}
        highlightedSettingId={null}
      />
    );

    await waitFor(() => {
      expect(screen.getByTestId("mydata-total-footprint")).toHaveTextContent(
        "589.0 MB"
      );
    });

    expect(screen.getByTestId("mydata-clip-count")).toHaveTextContent("18");
    expect(screen.getByTestId("mydata-gold-count")).toHaveTextContent("5");
    expect(screen.getByTestId("mydata-vocab-count")).toHaveTextContent("24");
    expect(screen.getByText("Antigravity")).toBeInTheDocument();
    expect(screen.getByText("Silero")).toBeInTheDocument();
    expect(screen.getByText("sierra vad")).toBeInTheDocument();
    expect(screen.getByText("Silero VAD")).toBeInTheDocument();
    expect(screen.getByTestId("mydata-correction-time")).toHaveTextContent(
      /Dec 2[56]/i
    );

    const voiceStore = screen.getByTestId("mydata-store-voiceDataset");
    expect(within(voiceStore).getByText("Local Training")).toBeInTheDocument();
    expect(within(voiceStore).getByText("12.0 MB")).toBeInTheDocument();
    expect(
      within(voiceStore).getByTestId("mydata-store-updated-voiceDataset")
    ).toHaveTextContent(/Updated .*Dec 2[56]/i);

    expect(
      screen.getByText("Fix the Whisper first-start race condition")
    ).toBeInTheDocument();
    expect(screen.getByText("Reviewing diff on main branch")).toBeInTheDocument();
  });

  it("toggles local speech training collection and auto-learn vocabulary via commitDraft", async () => {
    const user = userEvent.setup({ delay: null });
    let current = makeSettings();
    const commitDraft = vi.fn((updater: (prev: AppSettings) => AppSettings) => {
      current = updater(current);
    });

    render(
      <MyDataTab
        draft={current}
        commitDraft={commitDraft}
        highlightedSettingId={null}
      />
    );

    await waitFor(() => {
      expect(mockApi.getMyDataOverview).toHaveBeenCalled();
    });

    await user.click(
      screen.getByRole("switch", { name: "Save local voice training clips" })
    );
    expect(commitDraft).toHaveBeenCalledTimes(1);
    expect(current.stt.dataCollection?.mode).toBe("localOnly");

    await user.click(
      screen.getByRole("switch", {
        name: "Auto-learn personal vocabulary and corrections",
      })
    );
    expect(commitDraft).toHaveBeenCalledTimes(2);
    expect(current.stt.autoLearnVocabulary).toBe(false);
  });

  it("defaults local voice dataset collection to ON when unset and allows turning it OFF", async () => {
    const user = userEvent.setup({ delay: null });
    const base = makeSettings();
    const { dataCollection: _omitted, ...sttWithoutCollection } = base.stt;
    let current: AppSettings = { ...base, stt: sttWithoutCollection };
    const commitDraft = vi.fn((updater: (prev: AppSettings) => AppSettings) => {
      current = updater(current);
    });

    render(
      <MyDataTab
        draft={current}
        commitDraft={commitDraft}
        highlightedSettingId={null}
      />
    );

    await waitFor(() => {
      expect(mockApi.getMyDataOverview).toHaveBeenCalled();
    });

    const toggle = screen.getByRole("switch", {
      name: "Save local voice training clips",
    });
    expect(toggle).toHaveAttribute("aria-checked", "true");

    await user.click(toggle);
    expect(commitDraft).toHaveBeenCalledTimes(1);
    expect(current.stt.dataCollection?.mode).toBe("off");
  });

  it("requires two-click confirmation before clearing a store and refreshes overview", async () => {
    const user = userEvent.setup({ delay: null });
    render(
      <MyDataTab
        draft={makeSettings()}
        commitDraft={vi.fn()}
        highlightedSettingId={null}
      />
    );

    await waitFor(() => {
      expect(screen.getByTestId("mydata-store-dashcam")).toBeInTheDocument();
    });

    const dashcamRow = screen.getByTestId("mydata-store-dashcam");
    const clearBtn = within(dashcamRow).getByRole("button", { name: /Clear/i });

    // First click arms confirmation without deleting yet
    await user.click(clearBtn);
    expect(mockApi.clearMyDataStore).not.toHaveBeenCalled();
    expect(within(dashcamRow).getByRole("button", { name: /Confirm\?/i })).toBeInTheDocument();

    // Second click executes clear and updates footprint
    await user.click(within(dashcamRow).getByRole("button", { name: /Confirm\?/i }));
    await waitFor(() => {
      expect(mockApi.clearMyDataStore).toHaveBeenCalledWith("dashcam");
    });
    expect(screen.getByTestId("mydata-total-footprint")).toHaveTextContent(
      "64.0 MB"
    );
  });

  it("filters timeline and opens local folders via IPC", async () => {
    const user = userEvent.setup({ delay: null });
    render(
      <MyDataTab
        draft={makeSettings()}
        commitDraft={vi.fn()}
        highlightedSettingId={null}
      />
    );

    await waitFor(() => {
      expect(mockApi.queryMyDataTimeline).toHaveBeenCalledWith({
        filter: "all",
        query: null,
        limit: 80,
      });
    });

    await user.click(screen.getByRole("button", { name: "Training-Ready" }));
    await waitFor(() => {
      expect(mockApi.queryMyDataTimeline).toHaveBeenCalledWith({
        filter: "training",
        query: null,
        limit: 80,
      });
    });

    await user.click(screen.getByRole("button", { name: /Open Data Explorer/i }));
    expect(mockApi.openLocalDataExplorer).toHaveBeenCalledWith("overview");
    expect(mockApi.openMyDataPath).not.toHaveBeenCalled();

    // Clicking a store's Inspect button opens the explorer on that store's section.
    const inspectButtons = screen.getAllByRole("button", { name: /^Inspect$/i });
    await user.click(inspectButtons[0]);
    expect(mockApi.openLocalDataExplorer).toHaveBeenCalledWith("voice");

    // Clicking the compact secondary folder icon still reveals the raw path on disk.
    await user.click(
      screen.getByRole("button", {
        name: /Reveal Voice Training Dataset.*folder/i,
      })
    );
    expect(mockApi.openMyDataPath).toHaveBeenCalledWith(
      SAMPLE_OVERVIEW.stores[0].path
    );
  });

  it("ignores stale out-of-order timeline responses when switching filters quickly", async () => {
    const user = userEvent.setup({ delay: null });
    let resolveFirst!: (items: typeof SAMPLE_TIMELINE) => void;
    let resolveSecond!: (items: typeof SAMPLE_TIMELINE) => void;

    mockApi.queryMyDataTimeline
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveFirst = resolve;
          })
      )
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveSecond = resolve;
          })
      );

    render(
      <MyDataTab
        draft={makeSettings()}
        commitDraft={vi.fn()}
        highlightedSettingId={null}
      />
    );

    await waitFor(() => {
      expect(mockApi.queryMyDataTimeline).toHaveBeenCalledTimes(1);
    });

    // Switch filter before the first request resolves.
    await user.click(screen.getByRole("button", { name: "Training-Ready" }));
    await waitFor(() => {
      expect(mockApi.queryMyDataTimeline).toHaveBeenCalledTimes(2);
    });

    // Newer ("training") response resolves FIRST, then stale ("all") response resolves LAST.
    resolveSecond([
      {
        ...SAMPLE_TIMELINE[0],
        id: "fresh-training-item",
        text: "Fresh training item only",
      },
    ]);
    await waitFor(() => {
      expect(screen.getByText("Fresh training item only")).toBeInTheDocument();
    });

    resolveFirst([
      {
        ...SAMPLE_TIMELINE[1],
        id: "stale-all-item",
        text: "Stale item that must be ignored",
      },
    ]);
    // Give microtasks a turn to settle and verify the stale payload did NOT overwrite state.
    await new Promise((r) => setTimeout(r, 0));
    expect(screen.getByText("Fresh training item only")).toBeInTheDocument();
    expect(
      screen.queryByText("Stale item that must be ignored")
    ).not.toBeInTheDocument();
  });

  it("renders memory.db friction analytics, switches tables, inspects JSON, and triages signals", async () => {
    const user = userEvent.setup({ delay: null });

    render(
      <MyDataTab
        draft={makeSettings()}
        commitDraft={vi.fn()}
        highlightedSettingId={null}
      />
    );

    await waitFor(() => {
      expect(screen.getByTestId("friction-overall-rate")).toHaveTextContent(
        "20.0%"
      );
    });
    expect(screen.getByTestId("friction-total-utterances")).toHaveTextContent(
      "10"
    );
    expect(screen.getByTestId("friction-total-signals")).toHaveTextContent("2");

    // Expand the friction signal row and promote it.
    const row = await screen.findByTestId("db-table-row");
    await user.click(within(row).getByRole("button"));
    const details = await screen.findByTestId("db-row-details");
    expect(details).toHaveTextContent("utt-1");

    await user.click(within(details).getByRole("button", { name: /Promote/i }));
    await waitFor(() => {
      expect(mockApi.setFrictionSignalStatus).toHaveBeenCalledWith(
        "sig-1",
        "promoted"
      );
    });

    // Switch to the Utterances table tab.
    await user.click(screen.getByTestId("db-tab-dev_utterances"));
    await waitFor(() => {
      expect(mockApi.queryMyDataDbTable).toHaveBeenCalledWith({
        table: "dev_utterances",
        query: null,
        status: null,
        limit: 60,
      });
    });
  });

  it("renders Work Traces episodes, expands ordered steps, and updates shareState", async () => {
    const user = userEvent.setup({ delay: null });

    render(
      <MyDataTab
        draft={makeSettings()}
        commitDraft={vi.fn()}
        highlightedSettingId={null}
      />
    );

    const episodeRow = await screen.findByTestId("work-episode-item");
    expect(episodeRow).toHaveTextContent(
      "Implement work_episodes table in memory.db"
    );
    expect(episodeRow).toHaveTextContent("Cursor → Google Chrome");
    expect(episodeRow).toHaveTextContent("computer-hud");

    // Expand episode to fetch and inspect ordered work_events.
    await user.click(within(episodeRow).getByRole("button"));
    const detail = await screen.findByTestId("work-episode-detail");
    expect(mockApi.getMyDataWorkEpisode).toHaveBeenCalledWith("ep-1");

    const steps = await within(detail).findAllByTestId("work-event-step");
    expect(steps).toHaveLength(2);
    expect(steps[0]).toHaveTextContent("#1");
    expect(steps[0]).toHaveTextContent("sqlite.org");
    expect(steps[1]).toHaveTextContent("#2");
    expect(steps[1]).toHaveTextContent("dictation");

    // Approve episode for future workflow/model training.
    const callsBeforeApprove = mockApi.listMyDataWorkEpisodes.mock.calls.length;
    await user.click(within(detail).getByRole("button", { name: /Approve/i }));
    await waitFor(() => {
      expect(mockApi.setWorkEpisodeShareState).toHaveBeenCalledWith(
        "ep-1",
        "approved"
      );
    });
    // Expanded episode detail must remain intact (not wiped to "No trace steps")
    // and listMyDataWorkEpisodes must refresh once rather than double-fetching.
    const stepsAfterApprove = await within(
      screen.getByTestId("work-episode-detail")
    ).findAllByTestId("work-event-step");
    expect(stepsAfterApprove).toHaveLength(2);
    expect(mockApi.listMyDataWorkEpisodes.mock.calls.length).toBe(
      callsBeforeApprove + 1
    );
  });

  it("gates trace opt-in and export behind a connected account userId", async () => {
    const user = userEvent.setup({ delay: null });
    let current = makeSettings();
    const { rerender } = render(
      <MyDataTab
        draft={current}
        commitDraft={(updater) => {
          current = updater(current);
        }}
        highlightedSettingId={null}
      />
    );

    const card = await screen.findByTestId("account-opt-in-card");
    const cloudSyncSwitch = within(card).getByRole("switch", {
      name: "Opt in to Cloud Sync",
    });
    const analyticsSwitch = within(card).getByRole("switch", {
      name: "Opt in to Product Analytics",
    });
    const trainingSwitch = within(card).getByRole("switch", {
      name: "Opt in to Model Training",
    });
    const exportBtn = within(card).getByRole("button", {
      name: /Export Scrubbed Bundle/i,
    });

    // While signed out, all three separate consent toggles and export are disabled,
    // and the local-only biometric guarantee is always visible.
    expect(cloudSyncSwitch).toBeDisabled();
    expect(analyticsSwitch).toBeDisabled();
    expect(trainingSwitch).toBeDisabled();
    expect(exportBtn).toBeDisabled();
    expect(screen.getByTestId("biometric-local-only-badge")).toHaveTextContent(
      "voiceprints.json"
    );

    // Connect a Google account to acquire a stable opaque userId.
    await user.type(
      within(card).getByLabelText("Account email"),
      "dev@gmail.com"
    );
    await user.type(within(card).getByLabelText("Account display name"), "Dev");
    await user.click(
      within(card).getByRole("button", { name: /Connect Google/i })
    );

    await waitFor(() => {
      expect(mockApi.connectTraceAccount).toHaveBeenCalledWith({
        provider: "google",
        email: "dev@gmail.com",
        displayName: "Dev",
      });
    });

    // Re-render with updated draft from commitDraft (as SettingsDrawer does).
    rerender(
      <MyDataTab
        draft={current}
        commitDraft={(updater) => {
          current = updater(current);
        }}
        highlightedSettingId={null}
      />
    );

    expect(screen.getByTestId("connected-user-id")).toHaveTextContent(
      "usr_a1b2c3d4e5f60718"
    );
    const unlockedCloudSync = within(card).getByRole("switch", {
      name: "Opt in to Cloud Sync",
    });
    expect(unlockedCloudSync).not.toBeDisabled();

    // Enable ONLY Cloud Sync — Product Analytics and Model Training MUST remain false.
    await user.click(unlockedCloudSync);
    await waitFor(() => {
      expect(mockApi.setTraceSharingConfig).toHaveBeenCalledWith(
        expect.objectContaining({
          optInEnabled: true,
          cloudSync: true,
          productAnalytics: false,
          modelTraining: false,
        })
      );
    });

    rerender(
      <MyDataTab
        draft={current}
        commitDraft={(updater) => {
          current = updater(current);
        }}
        highlightedSettingId={null}
      />
    );

    // Versioned consent stamp displays policy version, active purpose, and grant timestamp.
    const stampSummary = screen.getByTestId("consent-stamp-summary");
    expect(stampSummary).toHaveTextContent("2026-12-30");
    expect(stampSummary).toHaveTextContent("Cloud Sync");
    expect(stampSummary).not.toHaveTextContent("Model Training");

    // Preview redactions before exporting.
    await user.click(
      within(card).getByRole("button", { name: /Preview Redactions/i })
    );
    const previewBox = await screen.findByTestId("export-redaction-preview");
    expect(previewBox).toHaveTextContent("[REDACTED_EMAIL]");
    expect(previewBox).toHaveTextContent("consentedPurposes");

    // Export scrubbed bundle and verify Open Export button appears.
    await user.click(
      within(card).getByRole("button", { name: /Export Scrubbed Bundle/i })
    );
    await waitFor(() => {
      expect(mockApi.exportMyDataWorkTraces).toHaveBeenCalledTimes(1);
    });
    const banner = await screen.findByTestId("export-success-banner");
    expect(banner).toHaveTextContent("usr_a1b2c3d4e5f60718");
  });

  it("handles highlightedSettingId scroll-into-view safely in jsdom when scrollIntoView is absent", async () => {
    let current = makeSettings();
    render(
      <MyDataTab
        draft={current}
        commitDraft={(updater) => {
          current = updater(current);
        }}
        highlightedSettingId="data-storage"
      />
    );
    await screen.findByTestId("mydata-total-footprint");
    // Flush requestAnimationFrame callback to verify guarded scrollIntoView never throws.
    await new Promise((resolve) => window.requestAnimationFrame(() => resolve(undefined)));
    expect(
      document.querySelector('[data-setting-id="data-storage"]')
    ).not.toBeNull();
  });

  it("disables all Clear buttons while a store clear is in flight and refreshes child viewers afterward", async () => {
    const user = userEvent.setup();
    let resolveClear!: (v: unknown) => void;
    mockApi.clearMyDataStore.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveClear = resolve;
        })
    );

    let current = makeSettings();
    render(
      <MyDataTab
        draft={current}
        commitDraft={(updater) => {
          current = updater(current);
        }}
        highlightedSettingId={null}
      />
    );

    const dashcamRow = await screen.findByTestId("mydata-store-dashcam");
    const voiceRow = await screen.findByTestId("mydata-store-voiceDataset");
    const initialWorkEpisodeCalls =
      mockApi.listMyDataWorkEpisodes.mock.calls.length;

    const dashcamClear = within(dashcamRow).getByRole("button", {
      name: /^Clear$/i,
    });
    await user.click(dashcamClear);
    await user.click(
      within(dashcamRow).getByRole("button", { name: /Confirm\?/i })
    );

    // While dashcam is clearing, other store clear buttons must also be disabled.
    expect(
      within(voiceRow).getByRole("button", { name: /^Clear$/i })
    ).toBeDisabled();

    resolveClear({
      ...SAMPLE_OVERVIEW,
      totalBytes: 64 * 1024 * 1024,
      stores: SAMPLE_OVERVIEW.stores.map((s) =>
        s.id === "dashcam" ? { ...s, itemCount: 0, sizeBytes: 0 } : s
      ),
    });

    await waitFor(() => {
      expect(
        mockApi.listMyDataWorkEpisodes.mock.calls.length
      ).toBeGreaterThan(initialWorkEpisodeCalls);
    });
    expect(
      within(voiceRow).getByRole("button", { name: /^Clear$/i })
    ).not.toBeDisabled();
  });

  it("clears overviewLoading when a store clear supersedes an in-flight Refresh so Refresh never deadlocks", async () => {
    const user = userEvent.setup();
    let overviewCalls = 0;
    let resolveSecondOverview!: (v: unknown) => void;
    mockApi.getMyDataOverview.mockImplementation(() => {
      overviewCalls += 1;
      if (overviewCalls === 1) {
        return Promise.resolve(SAMPLE_OVERVIEW);
      }
      return new Promise((resolve) => {
        resolveSecondOverview = resolve;
      });
    });

    render(
      <MyDataTab
        draft={makeSettings()}
        commitDraft={vi.fn()}
        highlightedSettingId={null}
      />
    );

    const dashcamRow = await screen.findByTestId("mydata-store-dashcam");
    const refreshBtn = screen.getByRole("button", { name: /Refresh/i });

    // Start Refresh (overviewLoading = true), then clear a store while Refresh is still in flight.
    await user.click(refreshBtn);
    expect(refreshBtn).toBeDisabled();

    await user.click(within(dashcamRow).getByRole("button", { name: /^Clear$/i }));
    await user.click(
      within(dashcamRow).getByRole("button", { name: /Confirm\?/i })
    );

    // Store clear resolves with fresh overview -> Refresh must immediately re-enable.
    await waitFor(() => {
      expect(refreshBtn).not.toBeDisabled();
    });

    // Superseded Refresh resolving afterward must not break state or re-disable Refresh.
    resolveSecondOverview(SAMPLE_OVERVIEW);
    await new Promise((r) => setTimeout(r, 0));
    expect(refreshBtn).not.toBeDisabled();
  });

  it("re-scrolls to data-timeline after lazy sub-viewers above it resolve", async () => {
    const scrollSpy = vi.fn();
    const origScrollIntoView = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = scrollSpy;
    try {
      render(
        <MyDataTab
          draft={makeSettings()}
          commitDraft={vi.fn()}
          highlightedSettingId="data-timeline"
        />
      );
      await screen.findByTestId("account-opt-in-card");
      await screen.findByTestId("work-episode-item");
      await screen.findByTestId("friction-overall-rate");
      await waitFor(() => {
        expect(scrollSpy).toHaveBeenCalled();
      });
    } finally {
      Element.prototype.scrollIntoView = origScrollIntoView;
    }
  });

  it("renders Shortcut Usage frequency analytics and Shorten candidate badges in memory.db Inspector", async () => {
    mockApi.getMyDataFrictionAnalytics.mockResolvedValue({
      dbPath: "/Users/test/Library/Application Support/bugle/dashcam/memory.db",
      tableCounts: {
        snapshots: 0,
        transcripts: 0,
        transcriptSessions: 0,
        clips: 0,
        devUtterances: 0,
        devFrictionSignals: 0,
        devFlags: 0,
        shortcutUsageEvents: 14,
        workEpisodes: 0,
        workEvents: 0,
      },
      analytics: {
        sinceDays: 30,
        totalUtterances: 0,
        totalSignals: 0,
        totalFlags: 0,
        overallFrictionRate: 0,
        byApp: [],
        byCommit: [],
        recentSignals: [],
      },
      shortcutUsage: {
        sinceDays: 30,
        totalEvents: 14,
        byAction: [
          {
            actionId: "voice_mute_or_ptt",
            shortcut: "Alt+Space",
            triggerKind: "global_hotkey",
            keyCount: 2,
            count: 8,
            share: 8 / 14,
            lastUsedMs: Date.now(),
            highKeyCountCandidate: false,
          },
          {
            actionId: "toggle_auto_next",
            shortcut: "Alt+S -> A",
            triggerKind: "leader_key",
            keyCount: 3,
            count: 6,
            share: 6 / 14,
            lastUsedMs: Date.now(),
            highKeyCountCandidate: true,
          },
        ],
      },
    });

    render(
      <MyDataTab
        draft={makeSettings()}
        commitDraft={vi.fn()}
        highlightedSettingId={null}
      />
    );

    const panel = await screen.findByTestId("shortcut-usage-analytics");
    expect(panel).toHaveTextContent("14 triggers");
    expect(panel).toHaveTextContent("voice mute or ptt");
    expect(panel).toHaveTextContent("Alt+Space");
    expect(panel).toHaveTextContent("toggle auto next");
    expect(panel).toHaveTextContent("Alt+S -> A");
    expect(panel).toHaveTextContent("Shorten? (3 keys)");
  });

  it("renders Adaptive Profile domains, scoped projects, cadence, and supports mute/refresh", async () => {
    const user = userEvent.setup();
    const baseProfile = {
      schemaVersion: 1,
      generatedAt: "2026-12-28T16:00:00Z",
      analyzedActivities: 420,
      analyzedUtterances: 85,
      analyzedFlags: 3,
      domains: [
        {
          id: "softwareEngineering" as const,
          label: "Software Engineering",
          confidence: 0.92,
          active: true,
          muted: false,
          pinned: false,
          evidence: ["Orca", "github.com"],
          packTermCount: 30,
        },
        {
          id: "mlAiResearch" as const,
          label: "ML & AI Research",
          confidence: 0.48,
          active: true,
          muted: false,
          pinned: false,
          evidence: ["arXiv"],
          packTermCount: 25,
        },
      ],
      projects: [
        {
          project: "computer-hud",
          utteranceCount: 62,
          activityCount: 190,
          topTerms: ["Bugle", "auto-next", "worktree"],
          lastSeenAt: "2026-12-28T15:55:00Z",
        },
      ],
      apps: [
        {
          appName: "Orca",
          eventCount: 240,
          dictationUtterances: 58,
          callUtterances: 0,
          primaryMode: "AI & Coding",
        },
      ],
      cadence: {
        sampleCount: 60,
        avgWordsPerUtterance: 14.2,
        avgAudioSecs: 7.4,
        estimatedWpm: 115,
        shortUtteranceRatio: 0.25,
        longUtteranceRatio: 0.3,
        missedSubmitCount: 2,
        heavyBackspaceCount: 1,
        countdownBiasMs: 150,
        styleLabel: "Measured",
      },
      overrides: {
        enabled: true,
        pinnedDomains: [],
        mutedDomains: [],
        mutedTerms: [],
      },
    };

    mockApi.getMyDataOverview.mockResolvedValue({
      ...SAMPLE_OVERVIEW,
      adaptiveProfile: baseProfile,
    });
    mockApi.updateAdaptiveProfileOverrides.mockResolvedValue({
      ...baseProfile,
      domains: baseProfile.domains.map((d) =>
        d.id === "softwareEngineering" ? { ...d, active: false, muted: true } : d
      ),
      overrides: {
        ...baseProfile.overrides,
        mutedDomains: ["softwareEngineering"],
      },
    });
    mockApi.refreshAdaptiveProfile.mockResolvedValue({
      ...baseProfile,
      analyzedUtterances: 91,
    });

    render(
      <MyDataTab
        draft={makeSettings()}
        commitDraft={vi.fn()}
        highlightedSettingId={null}
      />
    );

    const panel = await screen.findByTestId("adaptive-profile-panel");
    expect(panel).toHaveTextContent("85 utterances");
    expect(panel).toHaveTextContent("Software Engineering");
    expect(panel).toHaveTextContent("computer-hud");
    expect(panel).toHaveTextContent("Bugle");
    expect(panel).toHaveTextContent("auto-next");
    expect(panel).toHaveTextContent("Measured");
    expect(panel).toHaveTextContent("115 WPM");
    expect(panel).toHaveTextContent("+150 ms extra pause room");
    expect(panel).toHaveTextContent("AI & Coding");

    await user.click(screen.getByTestId("adaptive-domain-softwareEngineering"));
    await waitFor(() => {
      expect(mockApi.updateAdaptiveProfileOverrides).toHaveBeenCalledWith({
        enabled: true,
        pinnedDomains: [],
        mutedDomains: ["softwareEngineering"],
        mutedTerms: [],
      });
    });

    await user.click(screen.getByRole("button", { name: /Re-analyze/i }));
    await waitFor(() => {
      expect(mockApi.refreshAdaptiveProfile).toHaveBeenCalledTimes(1);
      expect(screen.getByTestId("adaptive-profile-panel")).toHaveTextContent(
        "91 utterances"
      );
    });
  });

  it("displays Crash Flight Recorder analytics and triages dev_crashes rows", async () => {
    const user = userEvent.setup();
    mockApi.setCrashStatus.mockResolvedValue(undefined);
    mockApi.getMyDataFrictionAnalytics.mockResolvedValue({
      dbPath: "/Users/dev/Library/Application Support/bugle/dashcam/memory.db",
      tableCounts: {
        snapshots: 12,
        transcripts: 8,
        clips: 1,
        devUtterances: 10,
        devFrictionSignals: 0,
        devFlags: 0,
        devCrashes: 2,
        workEpisodes: 1,
        workEvents: 2,
      },
      analytics: {
        sinceDays: 30,
        totalUtterances: 10,
        totalSignals: 0,
        totalFlags: 0,
        overallFrictionRate: 0,
        byApp: [],
        byCommit: [],
        recentSignals: [],
      },
      crashAnalytics: {
        sinceDays: 30,
        totalSessions: 20,
        crashedSessions: 1,
        crashFreeSessionRate: 0.95,
        totalCrashes: 2,
        openCrashes: 1,
        bySignature: [
          {
            signature: "rust_panic:crates/dictation-core/src/engine.rs:42",
            kind: "rust_panic",
            count: 2,
            lastSeenMs: 1_760_000_000_000,
            sampleMessage: "index out of bounds: the len is 0 but the index is 1",
            sampleLocation: "crates/dictation-core/src/engine.rs:42",
          },
        ],
        byCommit: [
          {
            gitHead: "abc1234",
            crashes: 2,
            sessions: 5,
            crashFreeRate: 0.8,
          },
        ],
        recentCrashes: [],
      },
    });
    mockApi.queryMyDataDbTable.mockImplementation(async (args) => {
      if (args.table === "dev_crashes") {
        return {
          table: "dev_crashes",
          totalCount: 1,
          rows: [
            {
              id: "crash-1",
              tsMs: 1_760_000_000_000,
              badge: "rust_panic",
              primaryLabel: "rust_panic:crates/dictation-core/src/engine.rs:42",
              summary: "index out of bounds: the len is 0 but the index is 1",
              meta: ["@abc1234", "v0.1.0", "macos/aarch64"],
              status: "open",
              artifactPath:
                "/Users/dev/Library/Application Support/bugle/dev-recorder/crashes/20261231-rust_panic-crash-1",
              rawJson: { id: "crash-1", kind: "rust_panic" },
            },
          ],
        };
      }
      return { table: args.table, totalCount: 0, rows: [] };
    });

    render(
      <MyDataTab
        draft={makeSettings()}
        commitDraft={vi.fn()}
        highlightedSettingId={null}
      />
    );

    const crashCard = await screen.findByTestId(
      "crash-flight-recorder-analytics"
    );
    expect(crashCard).toHaveTextContent("95.0% crash-free");
    expect(crashCard).toHaveTextContent("2 crashes");
    expect(crashCard).toHaveTextContent("(1 open)");

    // Clicking the recurring crash signature switches to dev_crashes and filters it
    await user.click(
      within(crashCard).getByRole("button", {
        name: /rust_panic:crates\/dictation-core\/src\/engine\.rs:42/i,
      })
    );

    const row = await screen.findByTestId("db-table-row");
    await user.click(within(row).getByRole("button"));

    const resolveBtn = await screen.findByRole("button", { name: /^Resolve$/i });
    await user.click(resolveBtn);
    await waitFor(() => {
      expect(mockApi.setCrashStatus).toHaveBeenCalledWith(
        "crash-1",
        "resolved"
      );
    });
  });
});
