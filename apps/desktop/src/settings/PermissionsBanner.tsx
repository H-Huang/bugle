import { memo } from "react";
import { Check, RotateCcw, ShieldAlert, X } from "lucide-react";
import type { PermissionStatus } from "../types";
import { BRAND } from "../lib/brand";

interface Props {
  permissions: PermissionStatus;
  dismissed: boolean;
  allowDismiss?: boolean;
  onDismiss: () => void;
  onRequest: (kind: string) => void;
  onRestart: () => void;
}

interface PermissionItem {
  kind: "microphone" | "accessibility" | "screenRecording";
  label: string;
  granted: boolean;
  missingHeadline: string;
  missingReason: string;
}

export const PermissionsBanner = memo(function PermissionsBanner({
  permissions,
  dismissed,
  allowDismiss = true,
  onDismiss,
  onRequest,
  onRestart,
}: Props) {
  if (permissions.platform !== "macos") {
    return null;
  }

  const items: PermissionItem[] = [
    {
      kind: "microphone",
      label: "Microphone",
      granted: permissions.microphone,
      missingHeadline: "Enable Microphone to use voice features",
      missingReason:
        "Required for Voice Type, Voice Lock, and call transcription.",
    },
    {
      kind: "accessibility",
      label: "Accessibility",
      granted: permissions.accessibility,
      missingHeadline: "Enable Accessibility to voice-type into apps",
      missingReason:
        "Required to type into other apps and detect the active input.",
    },
    {
      kind: "screenRecording",
      label: "Screen Recording",
      granted: permissions.screenRecording,
      missingHeadline: "Enable Screen Recording to see your screen",
      missingReason:
        "Required for Ask Screen, Dashcam, and call audio. Click Restart after enabling.",
    },
  ];

  const missing = items.filter((item) => !item.granted);
  if (missing.length === 0 || (allowDismiss && dismissed)) {
    return null;
  }

  const headline =
    missing.length === 1
      ? missing[0].missingHeadline
      : `Permissions required to use ${BRAND.name}`;
  const description =
    missing.length === 1
      ? missing[0].missingReason
      : "Enable these in System Settings — voice typing, screen capture, and auto-submit won't work without them.";

  return (
    <div
      data-testid="permissions-banner"
      className="mx-2.5 mt-2 rounded-xl border border-amber-400/30 bg-amber-500/12 px-3 py-2 text-[11px] text-amber-100"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 font-medium text-amber-200">
          <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
          <span>{headline}</span>
        </div>
        {allowDismiss && (
          <button
            type="button"
            onClick={onDismiss}
            className="rounded p-0.5 text-amber-200/70 hover:bg-amber-400/15 hover:text-amber-100"
            title="Dismiss"
            aria-label="Dismiss permissions banner"
          >
            <X className="h-3 w-3" />
          </button>
        )}
      </div>
      <p className="mt-1 text-[10px] leading-snug text-amber-200/85">
        {description}
      </p>
      <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
        {items.map((item) =>
          item.granted ? (
            <span
              key={item.kind}
              className="inline-flex items-center gap-1 rounded-md border border-emerald-400/30 bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-200"
            >
              <Check className="h-2.5 w-2.5 text-emerald-300" />
              <span>{item.label}</span>
            </span>
          ) : (
            <button
              key={item.kind}
              type="button"
              onClick={() => onRequest(item.kind)}
              className="rounded-md border border-amber-400/40 bg-amber-400/20 px-2 py-0.5 text-[10px] font-medium text-amber-50 transition hover:bg-amber-400/30"
            >
              Enable {item.label}
            </button>
          )
        )}
        {!permissions.screenRecording && (
          <button
            type="button"
            onClick={onRestart}
            className="inline-flex items-center gap-1 rounded-md border border-white/15 bg-white/10 px-2 py-0.5 text-[10px] font-medium text-slate-100 transition hover:bg-white/20"
            title="Restart HUD after enabling Screen Recording"
          >
            <RotateCcw className="h-2.5 w-2.5" />
            <span>Restart</span>
          </button>
        )}
      </div>
    </div>
  );
});
