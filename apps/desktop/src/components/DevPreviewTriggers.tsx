import { useState } from "react";
import {
  ArrowLeft,
  Bell,
  Loader2,
  MessageSquare,
  Mic,
  Sparkles,
  Trash2,
  Users,
  Wand2,
  X,
} from "lucide-react";
import { api } from "../lib/ipc";
import type { DevPreviewScenario } from "../types";

export interface DevPreviewScenarioMeta {
  scenario: DevPreviewScenario;
  label: string;
  shortLabel: string;
  caption: string;
  icon: typeof Mic;
  tone: string;
}

export const DEV_PREVIEW_SCENARIOS: DevPreviewScenarioMeta[] = [
  {
    scenario: "dictation_smart_turn",
    label: "Dictation + Smart Turn",
    shortLabel: "Dictation",
    caption: "Live card, 2.8s countdown ring & switch-submit",
    icon: Mic,
    tone: "text-sky-300",
  },
  {
    scenario: "dictation_styles_compare",
    label: "Dictation Styles Card",
    shortLabel: "Styles",
    caption: "Off vs Casual vs Structured vs Code-Literal",
    icon: Wand2,
    tone: "text-emerald-300",
  },
  {
    scenario: "attention_queue",
    label: "Attention Queue",
    shortLabel: "Queue",
    caption: "2 waiting Orca & Claude items + open queue",
    icon: Bell,
    tone: "text-amber-300",
  },
  {
    scenario: "anchor_pill",
    label: "Anchor Pill Popover",
    shortLabel: "Anchor",
    caption: "Floating Highlight-to-Ask explain window",
    icon: Sparkles,
    tone: "text-violet-300",
  },
  {
    scenario: "call_transcript",
    label: "Call / Record Transcript",
    shortLabel: "Call",
    caption: "2-speaker turns + live interim line",
    icon: Users,
    tone: "text-cyan-300",
  },
  {
    scenario: "ask_hud_card",
    label: "Ask HUD Streaming",
    shortLabel: "Ask",
    caption: "Live markdown + syntax-highlighted code card",
    icon: MessageSquare,
    tone: "text-indigo-300",
  },
];

interface DevPreviewTriggersProps {
  onCloseSettings?: () => void;
  onTriggerScenario?: (
    scenario: DevPreviewScenario,
    closeSettings: boolean
  ) => Promise<string>;
  onClearPreviews?: () => Promise<number>;
}

export function DevPreviewTriggers({
  onCloseSettings,
  onTriggerScenario,
  onClearPreviews,
}: DevPreviewTriggersProps) {
  const [closeOnTrigger, setCloseOnTrigger] = useState(true);
  const [busyScenario, setBusyScenario] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleTrigger = async (scenario: DevPreviewScenario) => {
    setBusyScenario(scenario);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      if (onTriggerScenario) {
        const msg = await onTriggerScenario(scenario, closeOnTrigger);
        setStatusMsg(msg);
      } else {
        const msg = await api.triggerDevPreview(scenario);
        setStatusMsg(msg);
        if (closeOnTrigger && onCloseSettings) {
          onCloseSettings();
        }
      }
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setBusyScenario(null);
    }
  };

  const handleClear = async () => {
    setBusyScenario("clear");
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const count = onClearPreviews
        ? await onClearPreviews()
        : await api.clearDevPreviews();
      setStatusMsg(
        count > 0
          ? `Cleared ${count} preview ${count === 1 ? "item" : "items"}.`
          : "No active preview items to clear."
      );
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setBusyScenario(null);
    }
  };

  return (
    <div data-testid="dev-preview-triggers" className="space-y-2.5">
      <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
        {DEV_PREVIEW_SCENARIOS.map((item) => {
          const Icon = item.icon;
          const isBusy = busyScenario === item.scenario;
          return (
            <button
              key={item.scenario}
              type="button"
              data-testid={`dev-preview-btn-${item.scenario}`}
              disabled={busyScenario !== null}
              onClick={() => void handleTrigger(item.scenario)}
              className="flex items-start gap-2 rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-2 text-left transition hover:border-sky-400/40 hover:bg-white/[0.06] disabled:opacity-50"
            >
              <span className={`mt-0.5 shrink-0 ${item.tone}`}>
                {isBusy ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Icon className="h-3.5 w-3.5" />
                )}
              </span>
              <span className="min-w-0 flex-1">
                <span className="block text-[11px] font-medium text-slate-100">
                  {item.label}
                </span>
                <span className="block text-[10px] leading-snug text-slate-400">
                  {item.caption}
                </span>
              </span>
            </button>
          );
        })}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
        <label className="inline-flex cursor-pointer items-center gap-1.5 text-[10.5px] text-slate-300">
          <input
            type="checkbox"
            checked={closeOnTrigger}
            onChange={(e) => setCloseOnTrigger(e.target.checked)}
            className="h-3.5 w-3.5 rounded border-white/20 bg-white/5 accent-sky-400"
          />
          <span>Close Settings on trigger (shows quick switcher bar in HUD)</span>
        </label>

        <button
          type="button"
          data-testid="dev-preview-clear-btn"
          disabled={busyScenario !== null}
          onClick={() => void handleClear()}
          className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-[10.5px] font-medium text-slate-300 transition hover:border-rose-400/35 hover:bg-rose-500/15 hover:text-rose-200 disabled:opacity-50"
        >
          <Trash2 className="h-3 w-3" />
          Clear previews
        </button>
      </div>

      {(statusMsg || errorMsg) && (
        <div className="text-[10.5px]">
          {statusMsg && <span className="text-emerald-300/90">{statusMsg}</span>}
          {errorMsg && <span className="text-rose-300">{errorMsg}</span>}
        </div>
      )}
    </div>
  );
}

interface DevPreviewStripProps {
  activeScenario: DevPreviewScenario;
  onSelectScenario: (scenario: DevPreviewScenario) => Promise<void>;
  onBackToSettings: () => void;
  onClearAndExit: () => Promise<void>;
}

/**
 * Sticky dev-only quick-switcher bar shown at the top of the HUD while inspecting
 * visual previews so developers can click directly between scenarios or jump back
 * to Settings → Developer → Visual Preview Triggers in one click.
 */
export function DevPreviewStrip({
  activeScenario,
  onSelectScenario,
  onBackToSettings,
  onClearAndExit,
}: DevPreviewStripProps) {
  const [busyKey, setBusyKey] = useState<string | null>(null);

  const handleSelect = async (scenario: DevPreviewScenario) => {
    setBusyKey(scenario);
    try {
      await onSelectScenario(scenario);
    } finally {
      setBusyKey(null);
    }
  };

  const handleClear = async () => {
    setBusyKey("clear");
    try {
      await onClearAndExit();
    } finally {
      setBusyKey(null);
    }
  };

  return (
    <div
      data-testid="dev-preview-strip"
      className="shrink-0 space-y-1.5 border-b border-violet-400/25 bg-violet-500/[0.09] px-2.5 py-1.5 text-[10.5px]"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-1.5">
          <span className="shrink-0 rounded border border-violet-400/35 bg-violet-500/20 px-1.5 py-[1px] text-[9px] font-semibold uppercase tracking-wider text-violet-200">
            Preview
          </span>
          <button
            type="button"
            data-testid="dev-preview-back-to-settings"
            onMouseDown={(e) => e.preventDefault()}
            onClick={onBackToSettings}
            className="inline-flex items-center gap-1 rounded-md border border-white/12 bg-white/[0.05] px-1.5 py-0.5 text-[10px] font-medium text-slate-200 transition hover:border-sky-400/40 hover:bg-sky-500/15 hover:text-white"
            title="Return to Settings → Developer → Visual Preview Triggers"
          >
            <ArrowLeft className="h-3 w-3 shrink-0" />
            <span>Settings</span>
          </button>
        </div>

        <button
          type="button"
          data-testid="dev-preview-strip-clear"
          disabled={busyKey !== null}
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => void handleClear()}
          className="inline-flex shrink-0 items-center gap-1 rounded-md border border-white/12 bg-white/[0.04] px-1.5 py-0.5 text-[10px] font-medium text-slate-300 transition hover:border-rose-400/35 hover:bg-rose-500/15 hover:text-rose-200 disabled:opacity-50"
          title="Clear all preview items and exit Preview Mode"
        >
          {busyKey === "clear" ? (
            <Loader2 className="h-3 w-3 animate-spin" />
          ) : (
            <X className="h-3 w-3" />
          )}
          <span>Clear &amp; Exit</span>
        </button>
      </div>

      <div className="flex flex-wrap items-center gap-1">
        {DEV_PREVIEW_SCENARIOS.map((item) => {
          const Icon = item.icon;
          const isActive = activeScenario === item.scenario;
          const isBusy = busyKey === item.scenario;
          return (
            <button
              key={item.scenario}
              type="button"
              data-testid={`dev-preview-chip-${item.scenario}`}
              disabled={busyKey !== null}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => void handleSelect(item.scenario)}
              title={`${item.label} — ${item.caption}`}
              className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition disabled:opacity-50 ${
                isActive
                  ? "border-violet-300/50 bg-violet-500/25 text-white"
                  : "border-white/10 bg-white/[0.03] text-slate-300 hover:border-white/25 hover:bg-white/[0.08] hover:text-white"
              }`}
            >
              {isBusy ? (
                <Loader2 className="h-2.5 w-2.5 shrink-0 animate-spin" />
              ) : (
                <Icon className={`h-2.5 w-2.5 shrink-0 ${item.tone}`} />
              )}
              <span>{item.shortLabel}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
