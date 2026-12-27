import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { render, screen, fireEvent, act } from "@testing-library/react";
import { OwnerVoiceEnrollment } from "../components/OwnerVoiceEnrollment";

const mocks = vi.hoisted(() => ({
  getOwnerVoiceprintStatus: vi.fn(),
  startOwnerVoiceCapture: vi.fn(),
  testOwnerVoiceMatch: vi.fn(),
  cancelOwnerVoiceCapture: vi.fn(),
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
      testOwnerVoiceMatch: mocks.testOwnerVoiceMatch,
      cancelOwnerVoiceCapture: mocks.cancelOwnerVoiceCapture,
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
});
