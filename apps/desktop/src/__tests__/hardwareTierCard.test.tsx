import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { HardwareTierCard } from "../settings/HardwareTierCard";
import type { HardwareTierReport } from "../types";

function makeTier2Report(warnings: string[] = []): HardwareTierReport {
  return {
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
    warnings,
  };
}

describe("HardwareTierCard", () => {
  it("renders detected tier badge, STT priority, API-key guidance, and invokes apply callback", async () => {
    const onApply = vi.fn().mockResolvedValue(undefined);
    render(
      <HardwareTierCard
        report={makeTier2Report(["Qwen3.5 4B uses ~4 GB active RAM."])}
        highlighted={false}
        applying={false}
        onApplyDefaults={onApply}
      />
    );

    expect(screen.getByTestId("hardware-tier-badge")).toHaveTextContent(
      "Tier 2 · Balanced"
    );
    expect(screen.getByText(/Parakeet TDT 0.6B v2/)).toBeInTheDocument();
    expect(
      screen.getByText(/Off by default — Frontier API key recommended/i)
    ).toBeInTheDocument();
    expect(screen.getByTestId("hardware-tier-warnings")).toHaveTextContent(
      /Qwen3.5 4B/
    );

    fireEvent.click(screen.getByTestId("hardware-tier-apply-btn"));
    await waitFor(() => {
      expect(onApply).toHaveBeenCalledTimes(1);
    });
  });
});
