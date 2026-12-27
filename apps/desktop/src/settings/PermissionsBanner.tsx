import { memo } from "react";
import { RotateCcw, ShieldAlert, X } from "lucide-react";
import type { PermissionStatus } from "../types";
import { BRAND } from "../lib/brand";

interface Props {
  permissions: PermissionStatus;
  dismissed: boolean;
  onDismiss: () => void;
  onRequest: (kind: string) => void;
  onRestart: () => void;
}

export const PermissionsBanner = memo(function PermissionsBanner({
  permissions,
  dismissed,
  onDismiss,
  onRequest,
  onRestart,
}: Props) {
  // Only prompt up-front for Screen Recording on macOS:
  // Microphone prompts natively on first click (0 restarts), and Accessibility is optional.
  if (
    dismissed ||
    permissions.platform !== "macos" ||
    permissions.screenRecording
  ) {
    return null;
  }

  return (
    <div className="mx-2.5 mt-2 rounded-xl border border-amber-400/25 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-100">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 font-medium text-amber-200">
          <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
          <span>Enable Screen Recording to see your screen</span>
        </div>
        <button
          type="button"
          onClick={onDismiss}
          className="rounded p-0.5 text-amber-200/70 hover:bg-amber-400/15 hover:text-amber-100"
          title="Dismiss"
          aria-label="Dismiss Screen Recording banner"
        >
          <X className="h-3 w-3" />
        </button>
      </div>
      <p className="mt-1 text-[10px] text-amber-200/80">
        Allow {BRAND.name} in System Settings, then click Restart once (macOS requirement).
      </p>
      <div className="mt-1.5 flex items-center gap-1.5">
        <button
          type="button"
          onClick={() => onRequest("screenRecording")}
          className="rounded-md border border-amber-400/35 bg-amber-400/15 px-2 py-0.5 text-[10px] font-medium text-amber-100 transition hover:bg-amber-400/25"
        >
          Open Screen Recording Settings
        </button>
        <button
          type="button"
          onClick={onRestart}
          className="inline-flex items-center gap-1 rounded-md border border-white/15 bg-white/10 px-2 py-0.5 text-[10px] font-medium text-slate-100 transition hover:bg-white/20"
          title="Restart HUD after enabling Screen Recording"
        >
          <RotateCcw className="h-3 w-3" />
          Restart HUD
        </button>
      </div>
    </div>
  );
});
