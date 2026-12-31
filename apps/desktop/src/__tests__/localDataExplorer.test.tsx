import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type {
  MyDataOverview,
  MyDataTimelineItem,
  VoiceInspectorState,
} from "../types";

const mockApi = vi.hoisted(() => ({
  getMyDataOverview: vi.fn(),
  queryMyDataTimeline: vi.fn(),
  clearMyDataStore: vi.fn(),
  openMyDataPath: vi.fn(),
  onDataExplorerSection: vi.fn(),
  getVoiceDatasetInspectorState: vi.fn(),
  runVoiceDatasetAudit: vi.fn(),
  getVoiceInspectorAudio: vi.fn(),
  updateVoiceInspectorClip: vi.fn(),
  deleteVoiceInspectorClip: vi.fn(),
  getMyDataFrictionAnalytics: vi.fn(),
  queryMyDataDbTable: vi.fn(),
  setFrictionSignalStatus: vi.fn(),
  listMyDataWorkEpisodes: vi.fn(),
  getMyDataWorkEpisode: vi.fn(),
  setWorkEpisodeShareState: vi.fn(),
}));

vi.mock("../lib/ipc", () => ({
  api: mockApi,
}));

import LocalDataExplorerApp from "../settings/LocalDataExplorerApp";
import {
  normalizeExplorerSection,
  storeIdToExplorerSection,
} from "../settings/dataExplorerSections";

const SAMPLE_OVERVIEW: MyDataOverview = {
  dataRootDir: "/Users/test/Library/Application Support/bugle",
  totalBytes: 42 * 1024 * 1024,
  stores: [
    {
      id: "voiceDataset",
      label: "Voice Training Dataset & Personal Vocabulary",
      description: "Saved voice clips and personal corrections.",
      itemCount: 38,
      sizeBytes: 12 * 1024 * 1024,
      path: "/Users/test/Library/Application Support/bugle/voice-dataset",
      usedForLocalTraining: true,
      retentionNote: "Capped at 500 MB",
      lastUpdatedAt: "2026-12-29T18:05:00Z",
    },
    {
      id: "dashcam",
      label: "Dashcam Screen & Transcript Memory",
      description: "Local searchable SQLite index of snapshots and transcripts.",
      itemCount: 120,
      sizeBytes: 24 * 1024 * 1024,
      path: "/Users/test/Library/Application Support/bugle/dashcam",
      usedForLocalTraining: false,
      retentionNote: "24h frames · 7d text",
    },
    {
      id: "activityLog",
      label: "Interaction & Activity Timeline",
      description: "Chronological log of app switches and dictated text.",
      itemCount: 95,
      sizeBytes: 6 * 1024 * 1024,
      path: "/Users/test/Library/Application Support/bugle/activity-log.jsonl",
      usedForLocalTraining: true,
      retentionNote: "Local history (20 MB cap)",
    },
  ],
  personalization: {
    voiceCollectionEnabled: true,
    autoLearnVocabulary: true,
    clipCount: 38,
    goldCount: 9,
    totalDurationSecs: 420,
    totalBytes: 12 * 1024 * 1024,
    learnedVocabCount: 14,
    correctionCount: 6,
    topLearnedTerms: ["Qwen", "Parakeet", "Antigravity"],
    recentCorrections: [],
    datasetDir: "/Users/test/Library/Application Support/bugle/voice-dataset",
  },
};

const SAMPLE_TIMELINE: MyDataTimelineItem[] = [
  {
    id: "act-1",
    timestamp: "2026-12-29T18:05:00Z",
    kind: "dictation",
    appName: "Orca · main",
    subtitle: "Sent",
    text: "Audit the local Qwen training dataset before running LoRA.",
    source: "live-dictation",
    trainingEligible: true,
  },
  {
    id: "snap-2",
    timestamp: "2026-12-29T18:02:00Z",
    kind: "snapshot",
    appName: "Google Chrome",
    subtitle: "Local Personal Data",
    text: "Comparing Parakeet base predictions against corrected transcripts.",
    source: "dashcam-snapshot",
    trainingEligible: false,
  },
];

const SAMPLE_VOICE_STATE: VoiceInspectorState = {
  clips: [
    {
      clipId: "clip-qwen-1",
      source: "voice_dataset",
      audioPath: "/Users/test/Library/Application Support/bugle/voice-dataset/clip-qwen-1.wav",
      quality: "gold",
      status: "needs_review",
      duplicateOf: null,
      timestamp: "2026-12-29T18:05:00Z",
      appCategory: "terminal",
      durationSecs: 3.1,
      rawText: "Quinn is a local model",
      referenceText: "Qwen is a local model",
      baseHypothesis: "Quinn is a local model",
      wer: 0.2,
      cer: 0.1,
      excludedFromTraining: false,
      excludedFromPseudo: false,
      exclusionReason: null,
      reasons: [],
      warnings: ["high_wer"],
      hygiene: null,
    },
  ],
  counts: {
    total: 1,
    ready: 1,
    gold: 1,
    needsReview: 1,
    quarantined: 0,
    excluded: 0,
    duplicates: 0,
  },
  auditedAt: "2026-12-29T18:06:00Z",
  auditModel: "parakeet-tdt-0.6b-v2",
  includeDevRecorder: true,
  trainerAvailable: true,
};

describe("dataExplorerSections helpers", () => {
  it("maps every My Data store ID and alias to the expected section", () => {
    expect(storeIdToExplorerSection("voiceDataset")).toBe("voice");
    expect(storeIdToExplorerSection("dictationRepros")).toBe("voice");
    expect(storeIdToExplorerSection("personalLora")).toBe("voice");
    expect(storeIdToExplorerSection("dashcam")).toBe("database");
    expect(storeIdToExplorerSection("transcriptSessions")).toBe("database");
    expect(storeIdToExplorerSection("devRecorder")).toBe("database");
    expect(storeIdToExplorerSection("activityLog")).toBe("timeline");
    expect(storeIdToExplorerSection("dictationTraces")).toBe("timeline");
    expect(storeIdToExplorerSection("userProfile")).toBe("overview");
    expect(storeIdToExplorerSection("voiceprints")).toBe("overview");

    expect(normalizeExplorerSection("work_episodes")).toBe("episodes");
    expect(normalizeExplorerSection("db")).toBe("database");
    expect(normalizeExplorerSection("activity")).toBe("timeline");
    expect(normalizeExplorerSection(null)).toBe("overview");
    expect(normalizeExplorerSection("unknown-value")).toBe("overview");
  });
});

describe("LocalDataExplorerApp", () => {
  let sectionListener: ((section: string) => void) | null = null;

  beforeEach(() => {
    vi.clearAllMocks();
    sectionListener = null;
    mockApi.getMyDataOverview.mockResolvedValue(SAMPLE_OVERVIEW);
    mockApi.queryMyDataTimeline.mockResolvedValue(SAMPLE_TIMELINE);
    mockApi.clearMyDataStore.mockResolvedValue(SAMPLE_OVERVIEW);
    mockApi.openMyDataPath.mockResolvedValue(undefined);
    mockApi.onDataExplorerSection.mockImplementation(async (cb: (s: string) => void) => {
      sectionListener = cb;
      return () => {
        sectionListener = null;
      };
    });
    mockApi.getVoiceDatasetInspectorState.mockResolvedValue(SAMPLE_VOICE_STATE);
    mockApi.getVoiceInspectorAudio.mockResolvedValue({
      mimeType: "audio/wav",
      dataBase64: "UklGRg==",
    });
    mockApi.getMyDataFrictionAnalytics.mockResolvedValue({
      dbPath: "/Users/test/Library/Application Support/bugle/dashcam/memory.db",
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
        byKind: [],
        byApp: [],
        byGitHead: [],
        recentSignals: [],
      },
    });
    mockApi.queryMyDataDbTable.mockResolvedValue({
      table: "dev_utterances",
      totalCount: 0,
      columns: [],
      rows: [],
    });
    mockApi.listMyDataWorkEpisodes.mockResolvedValue([]);
  });

  it("renders Overview stores, jumps into embedded Voice Inspector on Inspect, and keeps raw folder reveal secondary", async () => {
    const user = userEvent.setup({ delay: null });

    render(<LocalDataExplorerApp initialSection="overview" />);

    await waitFor(() => {
      expect(
        screen.getByText("Voice Training Dataset & Personal Vocabulary")
      ).toBeInTheDocument();
    });
    expect(
      screen.getByTestId("explorer-store-updated-voiceDataset")
    ).toHaveTextContent(/Updated .*Dec 29/i);

    // Secondary Reveal Raw Folder in sidebar calls openMyDataPath with root dir.
    await user.click(screen.getByRole("button", { name: /Reveal Raw Folder/i }));
    expect(mockApi.openMyDataPath).toHaveBeenCalledWith(SAMPLE_OVERVIEW.dataRootDir);

    // Clicking Inspect on the Voice store transitions into the embedded Voice Training Inspector.
    const inspectButtons = screen.getAllByRole("button", { name: /^Inspect$/i });
    await user.click(inspectButtons[0]);

    await waitFor(() => {
      expect(mockApi.getVoiceDatasetInspectorState).toHaveBeenCalled();
      expect(screen.getByText("clip-qwen-1")).toBeInTheDocument();
      expect(screen.getByTestId("voice-clip-added-at")).toHaveTextContent(/Added .*Dec 29/i);
    });
  });

  it("supports two-pane Activity & Timeline browsing and responds to live section events", async () => {
    const user = userEvent.setup({ delay: null });

    render(<LocalDataExplorerApp initialSection="timeline" />);

    await waitFor(() => {
      expect(mockApi.queryMyDataTimeline).toHaveBeenCalledWith({
        filter: "all",
        query: undefined,
        limit: 150,
      });
    });

    // First item is selected by default in the detail pane.
    expect(
      screen.getAllByText(
        "Audit the local Qwen training dataset before running LoRA."
      ).length
    ).toBeGreaterThanOrEqual(2);

    // Select the second timeline item to view its detail pane.
    await user.click(screen.getByText("Google Chrome"));
    expect(screen.getByText("dashcam-snapshot")).toBeInTheDocument();

    // Switching sections via Tauri event updates the active view immediately.
    expect(sectionListener).not.toBeNull();
    await act(async () => {
      sectionListener?.("episodes");
    });

    await waitFor(() => {
      expect(mockApi.listMyDataWorkEpisodes).toHaveBeenCalled();
    });
  });
});
