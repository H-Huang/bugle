import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { render, screen, fireEvent, act } from "@testing-library/react";
import { OwnerVoiceEnrollment } from "../components/OwnerVoiceEnrollment";
import { EnrolledVoiceClipsList } from "../components/EnrolledVoiceClipsList";

const mocks = vi.hoisted(() => ({
  getOwnerVoiceprintStatus: vi.fn(),
  startOwnerVoiceCapture: vi.fn(),
  finishOwnerVoiceSample: vi.fn(),
  testOwnerVoiceMatch: vi.fn(),
  cancelOwnerVoiceCapture: vi.fn(),
  getOwnerVoiceEnrollmentClipWav: vi.fn(),
  deleteOwnerVoiceSample: vi.fn(),
}));

vi.mock("../lib/ipc", async () => {
  const actual = await vi.importActual<typeof import("../lib/ipc")>(
    "../lib/ipc"
  );
  return {
    ...actual,
    api: {
      ...actual.api,
      getOwnerVoiceprintStatus: mocks.getOwnerVoiceprintStatus,
      startOwnerVoiceCapture: mocks.startOwnerVoiceCapture,
      finishOwnerVoiceSample: mocks.finishOwnerVoiceSample,
      testOwnerVoiceMatch: mocks.testOwnerVoiceMatch,
      cancelOwnerVoiceCapture: mocks.cancelOwnerVoiceCapture,
      getOwnerVoiceEnrollmentClipWav: mocks.getOwnerVoiceEnrollmentClipWav,
      deleteOwnerVoiceSample: mocks.deleteOwnerVoiceSample,
    },
  };
});

describe("OwnerVoiceEnrollment", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.useFakeTimers();
    mocks.getOwnerVoiceprintStatus.mockResolvedValue({
      enrolled: true,
      sampleCount: 3,
      recommendedSamples: 3,
      speakerLabel: "You",
      threshold: 0.72,
      backend: "campplus",
      updatedAt: "2026-04-20T18:00:00.000Z",
      samples: [],
    });
    mocks.startOwnerVoiceCapture.mockResolvedValue(undefined);
    mocks.cancelOwnerVoiceCapture.mockResolvedValue(undefined);
    mocks.testOwnerVoiceMatch.mockResolvedValue({
      similarity: 0.91,
      threshold: 0.72,
      matched: true,
      durationSecs: 4.0,
      backend: "campplus",
      playbackWavBase64: null,
    });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("ticks the 4s Voice Match countdown to zero and auto-finishes without looping", async () => {
    render(<OwnerVoiceEnrollment micGranted={true} />);

    await act(async () => {
      await Promise.resolve();
    });

    const testBtn = screen.getByTestId("owner-voice-test-btn");
    await act(async () => {
      fireEvent.click(testBtn);
      await Promise.resolve();
    });

    expect(mocks.startOwnerVoiceCapture).toHaveBeenCalledTimes(1);

    // Advance 4 seconds one second at a time — previously each countdown tick
    // recreated wavPlayback and reset the interval back to 4s forever.
    for (let i = 0; i < 4; i++) {
      await act(async () => {
        vi.advanceTimersByTime(1000);
        await Promise.resolve();
      });
    }

    expect(mocks.testOwnerVoiceMatch).toHaveBeenCalledTimes(1);
  });

  it("cancels mic capture when unmounted while startOwnerVoiceCapture is still pending", async () => {
    let resolveStart: (() => void) | null = null;
    mocks.startOwnerVoiceCapture.mockImplementation(
      () =>
        new Promise<void>((resolve) => {
          resolveStart = resolve;
        })
    );

    const { unmount } = render(<OwnerVoiceEnrollment micGranted={true} />);
    await act(async () => {
      await Promise.resolve();
    });

    const testBtn = screen.getByTestId("owner-voice-test-btn");
    fireEvent.click(testBtn);
    // Double-click while starting must not invoke a second capture.
    fireEvent.click(testBtn);
    expect(mocks.startOwnerVoiceCapture).toHaveBeenCalledTimes(1);

    unmount();
    await act(async () => {
      resolveStart?.();
      await Promise.resolve();
    });

    expect(mocks.cancelOwnerVoiceCapture).toHaveBeenCalled();
  });

  it("ignores stale clip WAV fetches if EnrolledVoiceClipsList becomes disabled mid-flight", async () => {
    let resolveWav: ((wav: string) => void) | null = null;
    mocks.getOwnerVoiceEnrollmentClipWav.mockImplementation(
      () =>
        new Promise<string>((resolve) => {
          resolveWav = resolve;
        })
    );
    const playback = {
      playingKey: null,
      currentTime: 0,
      duration: 0,
      progress: 0,
      play: vi.fn(),
      toggle: vi.fn(),
      seek: vi.fn(),
      stop: vi.fn(),
    };
    const clips = [
      {
        id: "clip-1",
        promptText: "Sample one",
        durationSecs: 2.1,
        createdAt: "2026-04-20T18:00:00.000Z",
      },
    ];

    const { rerender } = render(
      <EnrolledVoiceClipsList clips={clips} playback={playback} disabled={false} />
    );

    expect(screen.getByTestId("enrolled-clip-time")).toHaveTextContent(/Apr 20/i);

    fireEvent.click(screen.getByTestId("enrolled-clip-play-clip-1"));
    expect(mocks.getOwnerVoiceEnrollmentClipWav).toHaveBeenCalledWith("clip-1");

    // Recording starts -> list becomes disabled before WAV fetch resolves.
    rerender(
      <EnrolledVoiceClipsList clips={clips} playback={playback} disabled={true} />
    );

    await act(async () => {
      resolveWav?.("UklGRg==");
      await Promise.resolve();
    });

    expect(playback.play).not.toHaveBeenCalled();
  });

  it("displays local biometric notice and honors opt-out of saving enrollment WAVs for training", async () => {
    mocks.getOwnerVoiceprintStatus.mockResolvedValue({
      enrolled: false,
      sampleCount: 0,
      hasCoremlEmbedder: true,
      hasAcousticFallback: true,
      voiceLockEnabled: false,
      clips: [],
    });
    mocks.finishOwnerVoiceSample.mockResolvedValue({
      status: {
        enrolled: true,
        sampleCount: 1,
        hasCoremlEmbedder: true,
        hasAcousticFallback: true,
        voiceLockEnabled: true,
        clips: [],
      },
      durationSecs: 2.4,
      playbackWavBase64: null,
      clipId: null,
    });

    render(<OwnerVoiceEnrollment micGranted={true} />);
    await act(async () => {
      await Promise.resolve();
    });

    const notice = screen.getByTestId("owner-voice-biometric-notice");
    expect(notice).toHaveTextContent("Local Biometric Notice");
    expect(notice).toHaveTextContent("voiceprints.json");

    const trainingCheckbox = screen.getByTestId(
      "owner-voice-save-training-checkbox"
    );
    expect(trainingCheckbox).toBeChecked();
    fireEvent.click(trainingCheckbox);
    expect(trainingCheckbox).not.toBeChecked();

    fireEvent.click(screen.getByTestId("owner-voice-record-btn"));
    await act(async () => {
      await Promise.resolve();
    });
    fireEvent.click(screen.getByTestId("owner-voice-stop-save"));
    await act(async () => {
      await Promise.resolve();
    });

    expect(mocks.finishOwnerVoiceSample).toHaveBeenCalledWith(
      expect.any(String),
      false
    );
  });

  it("removes an individual enrolled sample and updates status + callbacks", async () => {
    const onSampleSaved = vi.fn();
    const onCleared = vi.fn();
    const clip1 = {
      id: "clip-1",
      promptText: "First enrollment prompt.",
      durationSecs: 2.3,
      createdAt: "2026-04-20T18:00:00.000Z",
    };
    const clip2 = {
      id: "clip-2",
      promptText: "Second enrollment prompt.",
      durationSecs: 2.1,
      createdAt: "2026-04-20T18:01:00.000Z",
    };
    const initialStatus = {
      enrolled: true,
      sampleCount: 2,
      backendId: "coreml-campplus-v1",
      activeBackendId: "coreml-campplus-v1",
      needsReEnroll: false,
      neuralAneReady: true,
      threshold: 0.62,
      enabled: true,
      strictManual: false,
      enrollmentClipsSaved: 2,
      datasetDir: "/tmp/voice-dataset",
      enrollmentClips: [clip1, clip2],
    };

    mocks.deleteOwnerVoiceSample
      .mockResolvedValueOnce({
        ...initialStatus,
        sampleCount: 1,
        enrollmentClipsSaved: 1,
        enrollmentClips: [clip1],
      })
      .mockResolvedValueOnce({
        ...initialStatus,
        enrolled: false,
        enabled: false,
        sampleCount: 0,
        enrollmentClipsSaved: 0,
        enrollmentClips: [],
      });

    render(
      <OwnerVoiceEnrollment
        variant="settings"
        micGranted={true}
        initialStatus={initialStatus}
        onSampleSaved={onSampleSaved}
        onCleared={onCleared}
      />
    );

    await act(async () => {
      fireEvent.click(screen.getByTestId("enrolled-clip-delete-clip-2"));
      await Promise.resolve();
    });

    expect(mocks.deleteOwnerVoiceSample).toHaveBeenCalledWith("clip-2");
    expect(onSampleSaved).toHaveBeenCalledTimes(1);
    expect(screen.queryByTestId("enrolled-clip-row-clip-2")).toBeNull();
    expect(screen.getByText(/Sample #2 removed — voiceprint rebuilt from 1 sample/i)).toBeTruthy();

    // Removing the last remaining sample triggers onCleared cleanly.
    await act(async () => {
      fireEvent.click(screen.getByTestId("enrolled-clip-delete-clip-1"));
      await Promise.resolve();
    });

    expect(mocks.deleteOwnerVoiceSample).toHaveBeenCalledWith("clip-1");
    expect(onCleared).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/Sample #1 removed — voiceprint cleared/i)).toBeTruthy();
  });

  it("replaces an individual enrolled sample in place and supports cancelling cleanly", async () => {
    const clip1 = {
      id: "clip-1",
      promptText: "First enrollment prompt.",
      durationSecs: 2.3,
      createdAt: "2026-04-20T18:00:00.000Z",
    };
    const clip2 = {
      id: "clip-2",
      promptText: "Second enrollment prompt.",
      durationSecs: 2.1,
      createdAt: "2026-04-20T18:01:00.000Z",
    };
    const initialStatus = {
      enrolled: true,
      sampleCount: 2,
      backendId: "coreml-campplus-v1",
      activeBackendId: "coreml-campplus-v1",
      needsReEnroll: false,
      neuralAneReady: true,
      threshold: 0.62,
      enabled: true,
      strictManual: false,
      enrollmentClipsSaved: 2,
      datasetDir: "/tmp/voice-dataset",
      enrollmentClips: [clip1, clip2],
    };

    mocks.finishOwnerVoiceSample.mockResolvedValue({
      status: {
        ...initialStatus,
        enrollmentClips: [
          clip1,
          { ...clip2, id: "clip-2-new", durationSecs: 2.9 },
        ],
      },
      similarityToExisting: 0.89,
      durationSecs: 2.9,
      clipId: "clip-2-new",
      playbackWavBase64: "UklGRg==",
    });

    render(
      <OwnerVoiceEnrollment
        variant="settings"
        micGranted={true}
        initialStatus={initialStatus}
      />
    );

    // Clicking Replace starts capture for clip-2, then Cancel aborts without calling finish.
    await act(async () => {
      fireEvent.click(screen.getByTestId("enrolled-clip-replace-clip-2"));
      await Promise.resolve();
    });
    expect(screen.getByTestId("owner-voice-replacing-banner")).toHaveTextContent(
      /Replacing sample #2/i
    );
    expect(screen.getByTestId("owner-voice-stop-save")).toHaveTextContent(
      /Stop & Replace/i
    );

    await act(async () => {
      fireEvent.click(screen.getByTestId("owner-voice-cancel"));
      await Promise.resolve();
    });
    expect(mocks.cancelOwnerVoiceCapture).toHaveBeenCalledTimes(1);
    expect(mocks.finishOwnerVoiceSample).not.toHaveBeenCalled();
    expect(screen.queryByTestId("owner-voice-replacing-banner")).toBeNull();

    // Now complete replacement in place.
    await act(async () => {
      fireEvent.click(screen.getByTestId("enrolled-clip-replace-clip-2"));
      await Promise.resolve();
    });
    await act(async () => {
      fireEvent.click(screen.getByTestId("owner-voice-stop-save"));
      await Promise.resolve();
    });

    expect(mocks.finishOwnerVoiceSample).toHaveBeenCalledWith(
      "Second enrollment prompt.",
      true,
      "clip-2"
    );
    expect(screen.getByTestId("enrolled-clip-row-clip-2-new")).toBeTruthy();
    expect(screen.getByText(/Sample #2 replaced \(2\.9s/i)).toBeTruthy();
  });
});
