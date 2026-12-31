import { memo, useState } from "react";
import { Check, Cpu, Sparkles } from "lucide-react";
import type { GpuAccelerationClass, HardwareTierReport } from "../types";
import { SettingCard, SettingRow } from "./controls";

interface HardwareTierCardProps {
  report: HardwareTierReport | null;
  highlighted: boolean;
  applying: boolean;
  onApplyDefaults: () => Promise<void>;
}

function formatGpuClass(gpuClass: GpuAccelerationClass): string {
  switch (gpuClass) {
    case "appleSiliconUnified":
      return "Apple Silicon";
    case "discreteGpu":
      return "Discrete GPU";
    case "cpuOnly":
      return "CPU-only";
  }
}

function tierBadgeClass(tierNumber: number): string {
  switch (tierNumber) {
    case 0:
      return "bg-amber-500/15 text-amber-300 border-amber-400/25";
    case 1:
      return "bg-sky-500/15 text-sky-300 border-sky-400/25";
    case 2:
      return "bg-indigo-500/15 text-indigo-300 border-indigo-400/25";
    default:
      return "bg-emerald-500/15 text-emerald-300 border-emerald-400/25";
  }
}

export const HardwareTierCard = memo(function HardwareTierCard({
  report,
  highlighted,
  applying,
  onApplyDefaults,
}: HardwareTierCardProps) {
  const [appliedRecently, setAppliedRecently] = useState(false);

  const handleApply = async () => {
    await onApplyDefaults();
    setAppliedRecently(true);
    window.setTimeout(() => setAppliedRecently(false), 2400);
  };

  return (
    <SettingCard
      title="System & Hardware Tier"
      description="Automatically sizes speech-to-text, local AI, and Dashcam defaults for your machine's memory and processor."
      icon={<Cpu className="h-3.5 w-3.5 text-sky-400" />}
    >
      <SettingRow
        settingId="models-hardware-tier"
        highlighted={highlighted}
        title="Detected Hardware Profile"
        description="Speech-to-Text is always supported on every tier. Built-in local AI stays off by default below Tier 3 so dictation stays fast — use a frontier API key (OpenAI, Anthropic, or Gemini) for Ask HUD."
        vertical
      >
        {!report ? (
          <div className="rounded-lg border border-white/[0.08] bg-white/[0.02] px-3 py-2 text-[11px] text-slate-400">
            Detecting hardware profile…
          </div>
        ) : (
          <div
            className="space-y-2.5"
            data-testid="hardware-tier-card"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/[0.08] bg-white/[0.03] px-3 py-2">
              <div className="space-y-0.5">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${tierBadgeClass(
                      report.tierNumber
                    )}`}
                    data-testid="hardware-tier-badge"
                  >
                    Tier {report.tierNumber} · {report.tierLabel}
                  </span>
                  {report.profile.chipName && (
                    <span className="text-[11px] font-medium text-slate-200">
                      {report.profile.chipName}
                    </span>
                  )}
                </div>
                <div className="font-mono text-[10.5px] text-slate-400">
                  {report.profile.totalRamGb} GB RAM ·{" "}
                  {Math.max(
                    report.profile.physicalCores,
                    report.profile.logicalCores
                  )}{" "}
                  cores · {formatGpuClass(report.profile.gpuClass)} ·{" "}
                  {report.profile.freeDiskGb} GB free disk
                </div>
              </div>
              <button
                type="button"
                data-testid="hardware-tier-apply-btn"
                disabled={applying}
                onClick={() => void handleApply()}
                className="inline-flex items-center gap-1.5 rounded-md border border-sky-400/30 bg-sky-500/10 px-2.5 py-1 text-[10.5px] font-medium text-sky-200 transition hover:bg-sky-500/20 disabled:opacity-50"
              >
                {appliedRecently ? (
                  <>
                    <Check className="h-3 w-3 text-emerald-300" />
                    Applied
                  </>
                ) : (
                  <>
                    <Sparkles className="h-3 w-3" />
                    {applying ? "Applying…" : "Apply Recommended"}
                  </>
                )}
              </button>
            </div>

            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <div className="rounded-lg border border-white/[0.08] bg-white/[0.02] p-2.5">
                <div className="text-[10px] uppercase tracking-wider text-slate-400">
                  Speech-to-Text (Always Supported)
                </div>
                <div className="mt-1 text-[11px] font-medium text-slate-100">
                  {report.recommendation.sttLabel}
                </div>
                <div className="mt-0.5 text-[10px] text-slate-400">
                  Idle unload after{" "}
                  {Math.round(report.recommendation.sttIdleEvictSecs / 60)} min
                </div>
              </div>

              <div className="rounded-lg border border-white/[0.08] bg-white/[0.02] p-2.5">
                <div className="text-[10px] uppercase tracking-wider text-slate-400">
                  Ask HUD / Local AI Default
                </div>
                <div className="mt-1 text-[11px] font-medium text-slate-100">
                  {report.recommendation.localLlmDefaultEnabled
                    ? `Enabled (${report.recommendation.recommendedLocalLlmId})`
                    : "Off by default — Frontier API key recommended"}
                </div>
                <div className="mt-0.5 text-[10px] text-slate-400">
                  {report.recommendation.localLlmGuidance}
                </div>
              </div>

              <div className="rounded-lg border border-white/[0.08] bg-white/[0.02] p-2.5">
                <div className="text-[10px] uppercase tracking-wider text-slate-400">
                  Dashcam &amp; Screen Context
                </div>
                <div className="mt-1 text-[11px] font-medium text-slate-100">
                  {report.recommendation.watchingDefaultEnabled
                    ? `Active (${(
                        report.recommendation.watchIntervalMs / 1000
                      ).toFixed(1)}s cadence)`
                    : "On-demand only (periodic OCR off)"}
                </div>
                <div className="mt-0.5 text-[10px] text-slate-400">
                  Recommended ring cap:{" "}
                  {report.recommendation.dashcamMaxStorageMb >= 1024
                    ? `${(
                        report.recommendation.dashcamMaxStorageMb / 1024
                      ).toFixed(report.recommendation.dashcamMaxStorageMb % 1024 === 0 ? 0 : 1)} GB`
                    : `${report.recommendation.dashcamMaxStorageMb} MB`}
                </div>
              </div>

              <div className="rounded-lg border border-white/[0.08] bg-white/[0.02] p-2.5">
                <div className="text-[10px] uppercase tracking-wider text-slate-400">
                  Voice Personalization (LoRA)
                </div>
                <div className="mt-1 text-[11px] font-medium text-slate-100">
                  {report.recommendation.voiceLoraSupported
                    ? "Supported on this machine"
                    : "Not recommended on this tier"}
                </div>
                <div className="mt-0.5 text-[10px] text-slate-400">
                  {report.recommendation.voiceLoraSupported
                    ? "Custom vocabulary & local Stage-2 fine-tuning available"
                    : "Zero-overhead vocabulary & phonetic biasing still active"}
                </div>
              </div>
            </div>

            {report.warnings.length > 0 && (
              <div
                className="space-y-1 rounded-lg border border-amber-400/25 bg-amber-500/10 px-3 py-2 text-[10.5px] text-amber-200"
                data-testid="hardware-tier-warnings"
              >
                {report.warnings.map((w, idx) => (
                  <div key={idx}>{w}</div>
                ))}
              </div>
            )}
          </div>
        )}
      </SettingRow>
    </SettingCard>
  );
});
