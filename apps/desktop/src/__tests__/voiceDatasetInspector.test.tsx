import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import type { VoiceInspectorState } from "../types";

const mockApi = vi.hoisted(() => ({
  getVoiceDatasetInspectorState: vi.fn(),
  runVoiceDatasetAudit: vi.fn(),
  readVoiceInspectorWav: vi.fn(),
  updateVoiceInspectorClip: vi.fn(),
  deleteVoiceInspectorClip: vi.fn(),
  bulkExcludeQuarantinedClips: vi.fn(),
}));

vi.mock("../lib/ipc", () => ({
  api: mockApi,
}));

import VoiceDatasetInspectorApp, {
  computeWordDiff,
  filterInspectorClips,
} from "../settings/VoiceDatasetInspectorApp";
import {
  analyzeWavWaveform,
  extractWavWaveformPeaks,
} from "../lib/audioPlayback";

function makeSyntheticWavBase64(sampleCount = 480): string {
  const bytes = new Uint8Array(44 + sampleCount * 2);
  const view = new DataView(bytes.buffer);
  const writeStr = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) bytes[off + i] = s.charCodeAt(i);
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + sampleCount * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, 16000, true);
  view.setUint32(28, 32000, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, sampleCount * 2, true);
  for (let i = 0; i < sampleCount; i++) {
    // First half quiet, second half loud burst
    const amp = i < sampleCount / 2 ? 1000 : 20000;
    const val = Math.round(Math.sin((i / 8) * Math.PI) * amp);
    view.setInt16(44 + i * 2, val, true);
  }
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin);
}

function makeSampleState(): VoiceInspectorState {
  return {
    auditedAt: "2026-12-29T22:00:00Z",
    auditModel: "parakeet-tdt-0.6b-v2",
    trainerAvailable: true,
    includeDevRecorder: true,
    counts: {
      total: 3,
      ready: 2,
      gold: 1,
      needsReview: 1,
      quarantined: 1,
      excluded: 0,
      duplicates: 0,
    },
    clips: [
      {
        clipId: "clip-review",
        source: "voice_dataset",
        audioPath: "/tmp/voice-dataset/clips/clip-review.wav",
        quality: "gold_user_edit",
        status: "needs_review",
        timestamp: "2026-12-29T18:15:00Z",
        durationSecs: 4.5,
        referenceText: "Let's commitand push the changes.",
        baseHypothesis: "Let's commit and push the changes.",
        wer: 0.2,
        cer: 0.05,
        excludedFromTraining: false,
        excludedFromPseudo: false,
        reasons: [],
        warnings: ["whitespace_typo_suspect"],
        hygiene: {
          status: "needs_review",
          reasons: [],
          warnings: ["whitespace_typo_suspect"],
          rawDurationSecs: 4.5,
          trimmedDurationSecs: 3.0,
          speechRms: 0.042,
          peakRms: 0.12,
          wordCount: 5,
          wordsPerSec: 1.67,
        },
      },
      {
        clipId: "clip-quarantined",
        source: "dev_recorder_flag",
        audioPath: "/tmp/dev-recorder/flags/f1/processed.wav",
        quality: "gold_user_edit",
        status: "quarantined",
        timestamp: "2026-12-28T09:30:00Z",
        durationSecs: 60.0,
        referenceText: "Can we improve upon our local text model? Talking about Qwen.",
        baseHypothesis: "Text model? Talking about Quinn.",
        wer: 0.45,
        cer: 0.35,
        excludedFromTraining: false,
        excludedFromPseudo: false,
        reasons: ["unaligned_ring_buffer", "leading_audio_truncated"],
        warnings: [],
        hygiene: null,
      },
      {
        clipId: "clip-clean",
        source: "voice_dataset",
        audioPath: "/tmp/voice-dataset/clips/clip-clean.wav",
        quality: "pseudo_large_model",
        status: "clean",
        durationSecs: 5.2,
        referenceText: "Run the fast test suite before committing.",
        baseHypothesis: "Run the fast test suite before committing.",
        wer: 0.0,
        cer: 0.0,
        excludedFromTraining: false,
        excludedFromPseudo: false,
        reasons: [],
        warnings: [],
        hygiene: null,
      },
    ],
  };
}

describe("VoiceDatasetInspectorApp", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockApi.getVoiceDatasetInspectorState.mockResolvedValue(makeSampleState());
    mockApi.readVoiceInspectorWav.mockResolvedValue("UklGRg==");
  });

  it("computes word-level diff highlighting missing-space typos cleanly", () => {
    const { refTokens, hypTokens } = computeWordDiff(
      "Let's commitand push the changes.",
      "Let's commit and push the changes."
    );
    expect(refTokens.filter((t) => t.kind === "only_ref").map((t) => t.word)).toEqual([
      "commitand",
    ]);
    expect(hypTokens.filter((t) => t.kind === "only_hyp").map((t) => t.word)).toEqual([
      "commit",
      "and",
    ]);
  });

  it("filters clips by triage status tab and search query", () => {
    const clips = makeSampleState().clips;
    expect(filterInspectorClips(clips, "needs_review", "").map((c) => c.clipId)).toEqual([
      "clip-review",
    ]);
    expect(filterInspectorClips(clips, "quarantined", "").map((c) => c.clipId)).toEqual([
      "clip-quarantined",
    ]);
    expect(filterInspectorClips(clips, "all", "qwen").map((c) => c.clipId)).toEqual([
      "clip-quarantined",
    ]);
  });

  it("defaults to Needs Review, lets user save corrected Gold label, and bulk-exclude quarantined", async () => {
    const updatedState = makeSampleState();
    updatedState.clips[0].referenceText = "Let's commit and push the changes.";
    updatedState.clips[0].status = "clean";
    updatedState.counts.needsReview = 0;
    mockApi.updateVoiceInspectorClip.mockResolvedValue(updatedState);
    mockApi.bulkExcludeQuarantinedClips.mockResolvedValue({
      ...updatedState,
      counts: { ...updatedState.counts, quarantined: 0, excluded: 1 },
    });

    render(<VoiceDatasetInspectorApp />);

    // Defaults to Needs Review tab when needsReview > 0
    await waitFor(() => {
      expect(screen.getByText("clip-review")).toBeInTheDocument();
    });
    expect(screen.getByTestId("voice-clip-row-time")).toHaveTextContent(/Dec 29/i);
    expect(screen.getByTestId("voice-clip-added-at")).toHaveTextContent(/Added .*Dec 29/i);
    // Plain-English guide banner is visible by default and collapsible
    expect(screen.getByTestId("voice-inspector-guide")).toBeInTheDocument();
    expect(
      screen.getByText(/Possible missing-space typo in the label/i)
    ).toBeInTheDocument();

    // Edit transcript and click Save & Mark Accurate (draftText must already be synced on first render)
    const editor = screen.getByLabelText(/Spoken Transcript/i);
    expect(editor).toHaveValue("Let's commitand push the changes.");
    fireEvent.change(editor, {
      target: { value: "Let's commit and push the changes." },
    });
    fireEvent.click(screen.getByRole("button", { name: /Save & Mark Accurate/i }));

    await waitFor(() => {
      expect(mockApi.updateVoiceInspectorClip).toHaveBeenCalledWith(
        expect.objectContaining({
          clipId: "clip-review",
          source: "voice_dataset",
          correctedText: "Let's commit and push the changes.",
          excludedFromTraining: false,
        })
      );
    });

    // Bulk exclude skipped button calls IPC
    fireEvent.click(
      screen.getByRole("button", { name: /Exclude All Skipped/i })
    );
    await waitFor(() => {
      expect(mockApi.bulkExcludeQuarantinedClips).toHaveBeenCalledWith(true);
    });
  });

  it("allows verifying an accurate auto-saved clip while hinting no verification is needed", async () => {
    const promoted = makeSampleState();
    promoted.clips[2].quality = "gold_user_edit";
    promoted.counts.gold = 2;
    mockApi.updateVoiceInspectorClip.mockResolvedValue(promoted);

    render(<VoiceDatasetInspectorApp />);

    // Already-saved unchanged clip shows disabled "Marked Accurate"
    await waitFor(() => {
      expect(screen.getByText("clip-review")).toBeInTheDocument();
      expect(
        screen.getByRole("button", { name: /^Marked Accurate$/i })
      ).toBeDisabled();
    });

    // Switch to All tab and pick the AUTO-SAVED ("pseudo_large_model") clean clip
    fireEvent.click(screen.getByRole("tab", { name: /^All/i }));
    fireEvent.click(screen.getByText(/Run the fast test suite/i));

    // Shows plain-English hint that stock model already matches, while still allowing marking accurate
    expect(
      screen.getByText(/Stock model already matches this clip/i)
    ).toBeInTheDocument();
    const verifyBtn = screen.getByRole("button", { name: /^Mark Accurate$/i });
    expect(verifyBtn).toBeEnabled();
    fireEvent.click(verifyBtn);

    await waitFor(() => {
      expect(mockApi.updateVoiceInspectorClip).toHaveBeenCalledWith(
        expect.objectContaining({
          clipId: "clip-clean",
          source: "voice_dataset",
          correctedText: "Run the fast test suite before committing.",
          excludedFromTraining: false,
        })
      );
    });
  });

  it("extracts normalized waveform peaks from 16-bit PCM WAVs and ignores invalid inputs", () => {
    expect(extractWavWaveformPeaks("UklGRg==", 16)).toEqual([]);
    expect(extractWavWaveformPeaks("", 16)).toEqual([]);

    const peaks = extractWavWaveformPeaks(makeSyntheticWavBase64(480), 16);
    expect(peaks).toHaveLength(16);
    expect(peaks.every((p) => p >= 0.1 && p <= 1.0)).toBe(true);
    // Second half (loud burst) should be higher amplitude than first half (quiet)
    const firstHalfAvg = peaks.slice(0, 8).reduce((a, b) => a + b, 0) / 8;
    const secondHalfAvg = peaks.slice(8).reduce((a, b) => a + b, 0) / 8;
    expect(secondHalfAvg).toBeGreaterThan(firstHalfAvg * 2);

    // Speech window detection isolates a 2s speech burst inside a 6s clip with 4s trailing silence.
    const totalSamples = 16000 * 6;
    const bytes = new Uint8Array(44 + totalSamples * 2);
    const view = new DataView(bytes.buffer);
    const writeStr = (off: number, s: string) => {
      for (let i = 0; i < s.length; i++) bytes[off + i] = s.charCodeAt(i);
    };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + totalSamples * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, 16000, true);
    view.setUint32(28, 32000, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, totalSamples * 2, true);
    // Speech from 0.5s to 2.5s; dead silence from 2.5s to 6.0s
    for (let i = 8000; i < 40000; i++) {
      view.setInt16(44 + i * 2, Math.round(Math.sin((i / 8) * Math.PI) * 18000), true);
    }
    let bin = "";
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    const analysis = analyzeWavWaveform(btoa(bin), 48);
    expect(analysis).not.toBeNull();
    expect(analysis!.durationSecs).toBeCloseTo(6.0, 1);
    expect(analysis!.speechStartSecs).toBeLessThan(0.6);
    expect(analysis!.speechEndSecs).toBeGreaterThan(2.4);
    expect(analysis!.speechEndSecs).toBeLessThan(3.1);
  });

  it("shows live animated playing indicator and waveform scrubber during audio playback", async () => {
    const origAudio = globalThis.Audio;
    class FakeAudio {
      src: string;
      duration = 4.5;
      currentTime = 1.2;
      paused = false;
      ended = false;
      onended: (() => void) | null = null;
      onerror: (() => void) | null = null;
      onloadedmetadata: (() => void) | null = null;
      ontimeupdate: (() => void) | null = null;
      constructor(src: string) {
        this.src = src;
      }
      play() {
        this.paused = false;
        this.onloadedmetadata?.();
        return Promise.resolve();
      }
      pause() {
        this.paused = true;
      }
    }
    globalThis.Audio = FakeAudio as unknown as typeof Audio;
    mockApi.readVoiceInspectorWav.mockResolvedValue(makeSyntheticWavBase64(480));

    try {
      render(<VoiceDatasetInspectorApp />);
      await waitFor(() => {
        expect(screen.getByText("clip-review")).toBeInTheDocument();
      });

      expect(
        screen.queryByTestId("voice-playing-indicator")
      ).not.toBeInTheDocument();

      fireEvent.click(screen.getByRole("button", { name: /Play Clip/i }));

      await waitFor(() => {
        expect(screen.getByTestId("voice-playing-indicator")).toBeInTheDocument();
      });
      expect(screen.getByText("Playing")).toBeInTheDocument();
      expect(
        screen.getByRole("slider", { name: /Audio playback position/i })
      ).toBeInTheDocument();

      fireEvent.click(screen.getByRole("button", { name: /Stop Audio/i }));
      await waitFor(() => {
        expect(
          screen.queryByTestId("voice-playing-indicator")
        ).not.toBeInTheDocument();
      });
    } finally {
      globalThis.Audio = origAudio;
    }
  });
});
