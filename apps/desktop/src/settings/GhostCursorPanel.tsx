import { MousePointer2, Shield } from "lucide-react";
import { detectIsMac } from "../lib/platform";
import type { GhostCursorPacing, GhostCursorSettings } from "../types";
import {
  ChipInput,
  SegmentedControl,
  SettingCard,
  SettingRow,
  ToggleSwitch,
} from "./controls";

export const DEFAULT_GHOST_CURSOR_SETTINGS: GhostCursorSettings = {
  enabled: false,
  pacing: "balanced",
  previewOnly: false,
  allowlistOnly: true,
  allowedApps: ["Orca", "Visual Studio Code", "Terminal"],
};

const PACING_OPTIONS: Array<{
  value: GhostCursorPacing;
  label: string;
  title: string;
  summary: string;
}> = [
  {
    value: "cautious",
    label: "Cautious",
    title: "~450 ms glide + ~750 ms anticipation hold",
    summary: "~450 ms glide · ~750 ms pre-click hold",
  },
  {
    value: "balanced",
    label: "Balanced",
    title: "~220 ms glide + ~380 ms anticipation hold",
    summary: "~220 ms glide · ~380 ms pre-click hold",
  },
  {
    value: "fast",
    label: "Fast",
    title: "~120 ms glide + ~150 ms anticipation hold",
    summary: "~120 ms glide · ~150 ms pre-click hold",
  },
];

const APP_SUGGESTIONS = [
  "Orca",
  "Visual Studio Code",
  "Terminal",
  "Cursor",
  "Google Chrome",
  "Safari",
];

export function normalizeGhostCursorSettings(
  raw?: Partial<GhostCursorSettings> | null
): GhostCursorSettings {
  return {
    enabled: raw?.enabled ?? DEFAULT_GHOST_CURSOR_SETTINGS.enabled,
    pacing: raw?.pacing ?? DEFAULT_GHOST_CURSOR_SETTINGS.pacing,
    previewOnly: raw?.previewOnly ?? DEFAULT_GHOST_CURSOR_SETTINGS.previewOnly,
    allowlistOnly:
      raw?.allowlistOnly ?? DEFAULT_GHOST_CURSOR_SETTINGS.allowlistOnly,
    allowedApps: raw?.allowedApps ?? DEFAULT_GHOST_CURSOR_SETTINGS.allowedApps,
  };
}

export interface GhostCursorPanelProps {
  value?: Partial<GhostCursorSettings> | null;
  highlightedSettingId?: string | null;
  onChange: (patch: Partial<GhostCursorSettings>) => void;
}

export function GhostCursorPanel({
  value,
  highlightedSettingId,
  onChange,
}: GhostCursorPanelProps) {
  const settings = normalizeGhostCursorSettings(value);
  const isMac = detectIsMac();
  const activePacing =
    PACING_OPTIONS.find((opt) => opt.value === settings.pacing) ??
    PACING_OPTIONS[1];

  return (
    <SettingCard
      title="Ghost Cursor (Beta)"
      description="Visible, non-focus-stealing cursor glide and intent highlight before UI actions, with instant human takeover (Esc, keypress, click, scroll, or mouse move)."
      icon={<MousePointer2 className="h-3.5 w-3.5 text-emerald-400" />}
      right={
        <span className="rounded-full border border-emerald-400/25 bg-emerald-500/10 px-2 py-0.5 text-[9.5px] font-medium text-emerald-200">
          {settings.enabled
            ? settings.previewOnly
              ? "Preview only"
              : "Armed"
            : "Off"}
        </span>
      }
    >
      <SettingRow
        settingId="agents-ghost-cursor"
        highlighted={highlightedSettingId === "agents-ghost-cursor"}
        title="Enable Ghost Cursor sidecar"
        description={
          settings.enabled
            ? "Sidecar spawns lazily only when an explicit UI action runs. Overlay panels stay excluded from screen captures."
            : "Off by default. While disabled, the sidecar never spawns and consumes zero background CPU or RAM."
        }
        htmlFor="ghost-cursor-enabled-toggle"
      >
        <ToggleSwitch
          id="ghost-cursor-enabled-toggle"
          checked={settings.enabled}
          onChange={(enabled) => onChange({ enabled })}
          tone="emerald"
          ariaLabel="Enable Ghost Cursor sidecar"
        />
      </SettingRow>

      {settings.enabled && (
        <>
          {!isMac && (
            <div className="py-2 text-[10px] leading-relaxed text-amber-200/90">
              Native Ghost Cursor overlay & Accessibility sidecar is currently
              supported on macOS only. Settings are saved and will remain inert
              on this platform.
            </div>
          )}

          <SettingRow
            title="Cursor speed & anticipation pacing"
            description={
              <span>
                Couples cursor glide speed and pre-click abort window:{" "}
                <span className="font-mono text-[9.5px] text-slate-300">
                  {activePacing.summary}
                </span>
              </span>
            }
            vertical
          >
            <SegmentedControl
              value={settings.pacing}
              onChange={(pacing) => onChange({ pacing })}
              ariaLabel="Ghost Cursor pacing preset"
              options={PACING_OPTIONS.map(({ value: v, label, title }) => ({
                value: v,
                label,
                title,
              }))}
            />
          </SettingRow>

          <SettingRow
            title="Preview-only (dry-run) mode"
            description="Glide cursor, draw target highlight, and display intent pill without ever dispatching AXPress clicks."
            htmlFor="ghost-cursor-preview-only-toggle"
          >
            <ToggleSwitch
              id="ghost-cursor-preview-only-toggle"
              checked={settings.previewOnly}
              onChange={(previewOnly) => onChange({ previewOnly })}
              tone="amber"
              ariaLabel="Preview-only mode"
            />
          </SettingRow>

          <SettingRow
            title="Restrict to allowlisted apps"
            description="Recommended. Password managers, System Settings, Keychain, and password fields are always hard-blocked."
            badge={
              <span className="inline-flex items-center gap-0.5 rounded bg-sky-500/15 px-1.5 py-0.5 text-[9px] font-medium text-sky-200">
                <Shield className="h-2.5 w-2.5" />
                Safe default
              </span>
            }
            htmlFor="ghost-cursor-allowlist-only-toggle"
          >
            <ToggleSwitch
              id="ghost-cursor-allowlist-only-toggle"
              checked={settings.allowlistOnly}
              onChange={(allowlistOnly) => onChange({ allowlistOnly })}
              tone="sky"
              ariaLabel="Restrict Ghost Cursor to allowlisted apps"
            />
          </SettingRow>

          {settings.allowlistOnly && (
            <SettingRow
              title="Allowed apps"
              description="Ghost Cursor actions are only permitted inside these applications."
              vertical
            >
              <ChipInput
                id="ghost-cursor-allowed-apps"
                values={settings.allowedApps}
                onChange={(allowedApps) => onChange({ allowedApps })}
                placeholder="Add app name (e.g. Orca)…"
                ariaLabel="Ghost Cursor allowed apps"
                suggestions={APP_SUGGESTIONS}
                tone="emerald"
                emptyHint="No apps allowlisted — Ghost Cursor actions will be blocked until you add at least one app."
              />
            </SettingRow>
          )}
        </>
      )}
    </SettingCard>
  );
}
