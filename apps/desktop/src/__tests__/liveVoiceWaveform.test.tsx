import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  LiveVoiceWaveform,
  normalizeVoiceWaveformLevel,
} from "../components/LiveVoiceWaveform";
import {
  OWNER_TEST_AUTO_STOP_SECS,
  OwnerVoiceEnrollment,
} from "../components/OwnerVoiceEnrollment";
import { api } from "../lib/ipc";
import type { OwnerVoiceprintStatus } from "../types";

describe("normalizeVoiceWaveformLevel", () => {
  it("keeps silence at baseline and expands speech levels smoothly", () => {
    const base = normalizeVoiceWaveformLevel(0);
    expect(base).toBeCloseTo(0.14, 3);
    expect(normalizeVoiceWaveformLevel(0.002)).toBeCloseTo(base, 3);
    expect(normalizeVoiceWaveformLevel(Number.NaN)).toBeCloseTo(base, 3);

    const quiet = normalizeVoiceWaveformLevel(0.015);
    const medium = normalizeVoiceWaveformLevel(0.05);
    const loud = normalizeVoiceWaveformLevel(0.15);

    expect(quiet).toBeGreaterThan(base + 0.1);
    expect(medium).toBeGreaterThan(quiet + 0.15);
    expect(loud).toBeCloseTo(1, 3);
  });
});

describe("LiveVoiceWaveform", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("fluctuates waveform bars and marks speech detected on live mic levels", async () => {
    let listener: ((level: number) => void) | null = null;
    const unlisten = vi.fn();
    vi.spyOn(api, "onOwnerVoiceLevel").mockImplementation(async (cb) => {
      listener = cb;
      return unlisten;
    });

    const { unmount } = render(
      <LiveVoiceWaveform
        tone="enroll"
        idleLabel="Recording… read the sentence above"
        activeLabel="Hearing your voice — keep reading"
      />
    );

    const meter = screen.getByTestId("live-voice-waveform");
    expect(meter).toHaveAttribute("data-hearing", "false");
    expect(
      screen.getByText("Recording… read the sentence above")
    ).toBeInTheDocument();

    // Wait for async subscription promise to settle
    await act(async () => {
      await Promise.resolve();
    });
    expect(listener).not.toBeNull();

    // Simulate incoming speech RMS samples
    act(() => {
      listener?.(0.002);
      listener?.(0.06);
      listener?.(0.12);
    });

    expect(meter).toHaveAttribute("data-hearing", "true");
    expect(
      screen.getByText("Hearing your voice — keep reading")
    ).toBeInTheDocument();

    const bars = meter.querySelectorAll('[aria-hidden="true"] > span');
    expect(bars).toHaveLength(22);
    const parseScaleY = (el: Element) => {
      const m = /scaleY\(([\d.]+)\)/.exec((el as HTMLElement).style.transform);
      return m ? Number(m[1]) : Number.NaN;
    };
    const lastBarScale = parseScaleY(bars[bars.length - 1]);
    const prevBarScale = parseScaleY(bars[bars.length - 2]);
    const quietBarScale = parseScaleY(bars[bars.length - 3]);
    expect(lastBarScale).toBeCloseTo(1, 2);
    expect(prevBarScale).toBeGreaterThan(0.5);
    expect(prevBarScale).toBeLessThan(lastBarScale);
    expect(quietBarScale).toBeCloseTo(0.14, 2);

    unmount();
    expect(unlisten).toHaveBeenCalledTimes(1);
  });
});

describe("OwnerVoiceEnrollment Zoom-style test playback", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("auto-stops after countdown, plays back recorded WAV, and exposes Replay button", async () => {
    vi.useFakeTimers();

    const playMock = vi.fn().mockResolvedValue(undefined);
    const pauseMock = vi.fn();
    const audioInstances: Array<{ src: string; play: typeof playMock; pause: typeof pauseMock }> = [];
    class MockAudio {
      src: string;
      currentTime = 0;
      onended: (() => void) | null = null;
      onerror: (() => void) | null = null;
      play = playMock;
      pause = pauseMock;
      constructor(src: string) {
        this.src = src;
        audioInstances.push(this);
      }
    }
    vi.stubGlobal("Audio", MockAudio);

    vi.spyOn(api, "onOwnerVoiceLevel").mockResolvedValue(() => {});
    vi.spyOn(api, "startOwnerVoiceCapture").mockResolvedValue(undefined);
    const testMatchSpy = vi.spyOn(api, "testOwnerVoiceMatch").mockResolvedValue({
      matched: true,
      similarity: 0.82,
      threshold: 0.38,
      durationSecs: 3.1,
      backendId: "coreml-campplus-v1",
      playbackWavBase64: "UklGRg==",
    });

    const enrolledStatus: OwnerVoiceprintStatus = {
      enrolled: true,
      enabled: true,
      sampleCount: 3,
      backendId: "coreml-campplus-v1",
      activeBackendId: "coreml-campplus-v1",
      needsReEnroll: false,
      neuralAneReady: true,
      enrollmentClipsSaved: 3,
      threshold: 0.38,
      strictManual: false,
      datasetDir: "/tmp/voice-dataset",
    };

    render(<OwnerVoiceEnrollment initialStatus={enrolledStatus} />);

    await act(async () => {
      fireEvent.click(screen.getByTestId("owner-voice-test-btn"));
      await Promise.resolve();
    });

    expect(
      screen.getByText(`Speak now… playing back in ${OWNER_TEST_AUTO_STOP_SECS}s`)
    ).toBeInTheDocument();

    // Advance the 4-second Zoom-style auto-stop countdown
    await act(async () => {
      await vi.advanceTimersByTimeAsync(OWNER_TEST_AUTO_STOP_SECS * 1000);
    });

    expect(testMatchSpy).toHaveBeenCalledTimes(1);
    expect(screen.getByText("Matched your voice")).toBeInTheDocument();
    expect(audioInstances).toHaveLength(1);
    expect(audioInstances[0].src).toBe("data:audio/wav;base64,UklGRg==");
    expect(playMock).toHaveBeenCalledTimes(1);

    // Replay button toggles to Stop while playing, then back to Replay
    const replayBtn = screen.getByTestId("owner-voice-replay-test");
    expect(replayBtn).toHaveTextContent("Stop");
    fireEvent.click(replayBtn);
    expect(pauseMock).toHaveBeenCalledTimes(1);
    expect(replayBtn).toHaveTextContent("Replay");
  });

  it("plays back previously enrolled voiceprint samples on demand and caches WAV", async () => {
    const playMock = vi.fn().mockResolvedValue(undefined);
    const pauseMock = vi.fn();
    const audioInstances: Array<{ src: string }> = [];
    class MockAudio {
      src: string;
      currentTime = 0;
      onended: (() => void) | null = null;
      onerror: (() => void) | null = null;
      play = playMock;
      pause = pauseMock;
      constructor(src: string) {
        this.src = src;
        audioInstances.push(this);
      }
    }
    vi.stubGlobal("Audio", MockAudio);

    const clipWavSpy = vi
      .spyOn(api, "getOwnerVoiceEnrollmentClipWav")
      .mockResolvedValue("UklGRh==");

    const enrolledStatus: OwnerVoiceprintStatus = {
      enrolled: true,
      enabled: true,
      sampleCount: 1,
      backendId: "coreml-campplus-v1",
      activeBackendId: "coreml-campplus-v1",
      needsReEnroll: false,
      neuralAneReady: true,
      enrollmentClipsSaved: 1,
      threshold: 0.38,
      strictManual: false,
      datasetDir: "/tmp/voice-dataset",
      enrollmentClips: [
        {
          id: "clip-1",
          promptText: "Deploy the quantized Whisper service.",
          durationSecs: 2.8,
          createdAt: "2026-12-26T18:00:00Z",
        },
      ],
    };

    render(<OwnerVoiceEnrollment initialStatus={enrolledStatus} />);

    expect(screen.getByTestId("enrolled-voice-clips-list")).toBeInTheDocument();
    const playBtn = screen.getByTestId("enrolled-clip-play-clip-1");
    expect(playBtn).toHaveTextContent("Play");

    await act(async () => {
      fireEvent.click(playBtn);
      await Promise.resolve();
    });

    expect(clipWavSpy).toHaveBeenCalledTimes(1);
    expect(clipWavSpy).toHaveBeenCalledWith("clip-1");
    expect(audioInstances).toHaveLength(1);
    expect(audioInstances[0].src).toBe("data:audio/wav;base64,UklGRh==");
    expect(playBtn).toHaveTextContent("Stop");

    // Stop, then play again — served from cache with no second IPC fetch
    fireEvent.click(playBtn);
    expect(pauseMock).toHaveBeenCalledTimes(1);
    expect(playBtn).toHaveTextContent("Play");

    await act(async () => {
      fireEvent.click(playBtn);
      await Promise.resolve();
    });
    expect(clipWavSpy).toHaveBeenCalledTimes(1);
    expect(playMock).toHaveBeenCalledTimes(2);
  });
});
