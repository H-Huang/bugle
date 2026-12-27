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
  queryMyDataTimeline: vi.fn(),
  clearMyDataStore: vi.fn(),
  openMyDataPath: vi.fn(),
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

    const voiceStore = screen.getByTestId("mydata-store-voiceDataset");
    expect(within(voiceStore).getByText("Local Training")).toBeInTheDocument();
    expect(within(voiceStore).getByText("12.0 MB")).toBeInTheDocument();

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

    await user.click(screen.getByRole("button", { name: /Open Data Folder/i }));
    expect(mockApi.openMyDataPath).toHaveBeenCalledWith(
      SAMPLE_OVERVIEW.dataRootDir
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
});
