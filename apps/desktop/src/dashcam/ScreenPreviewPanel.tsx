import { memo, useEffect, useState } from "react";
import {
  Check,
  Copy,
  FileText,
  Image as ImageIcon,
  RefreshCw,
  ShieldCheck,
  X,
} from "lucide-react";
import { useTransientFlag } from "../lib/hooks";
import { api } from "../lib/ipc";
import type { ContextSnapshot, FastPreviewFrame } from "../types";

interface Props {
  snapshot: ContextSnapshot | null;
  isLive: boolean;
  pausedForPrivacy: boolean;
  expanded: boolean;
  refreshingOcr: boolean;
  onPrivacyChange: (redacted: boolean) => void;
  onToggleExpand: () => void;
  onRefreshOcr: () => void;
}

export const ScreenPreviewPanel = memo(function ScreenPreviewPanel({
  snapshot,
  isLive,
  pausedForPrivacy,
  expanded,
  refreshingOcr,
  onPrivacyChange,
  onToggleExpand,
  onRefreshOcr,
}: Props) {
  const [viewMode, setViewMode] = useState<"image" | "text">("image");
  const [liveFrame, setLiveFrame] = useState<FastPreviewFrame | null>(null);
  const [documentHidden, setDocumentHidden] = useState<boolean>(
    () => typeof document !== "undefined" && document.hidden
  );
  const [copiedText, triggerCopiedText] = useTransientFlag(1500);

  useEffect(() => {
    const onVisibilityChange = () => {
      setDocumentHidden(document.hidden);
    };
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, []);

  // Self-contained ~2.2 FPS preview polling: only runs while panel is expanded,
  // window is visible, permissions allow capture, and user is viewing the Image tab.
  const shouldPoll =
    expanded && isLive && !documentHidden && viewMode === "image";

  useEffect(() => {
    if (!shouldPoll) {
      setLiveFrame(null);
    }
  }, [shouldPoll]);

  useEffect(() => {
    if (!shouldPoll) return;
    let cancelled = false;
    let timer: number | null = null;

    const tick = async () => {
      try {
        const frame = await api.captureFastPreview();
        if (!cancelled) {
          setLiveFrame((prev) => {
            if (
              prev &&
              prev.redacted === frame.redacted &&
              prev.redactionReason === frame.redactionReason &&
              prev.thumbBase64 === frame.thumbBase64 &&
              prev.window.appName === frame.window.appName &&
              prev.window.windowTitle === frame.window.windowTitle
            ) {
              return prev;
            }
            return frame;
          });
          onPrivacyChange(frame.redacted);
        }
      } catch {
        // Ignore transient capture errors
      }
      if (!cancelled) {
        timer = window.setTimeout(tick, 450);
      }
    };

    void tick();
    return () => {
      cancelled = true;
      if (timer !== null) {
        window.clearTimeout(timer);
      }
    };
  }, [shouldPoll, onPrivacyChange]);

  if (!expanded) return null;

  // Only consult `liveFrame` while on the Image tab so switching to the Text tab never
  // displays a stale Privacy Guard banner from a previous app after polling paused.
  const activeLiveFrame = viewMode === "image" ? liveFrame : null;
  const isRedacted = Boolean(pausedForPrivacy || activeLiveFrame?.redacted);
  const activeWindow = activeLiveFrame?.window ?? snapshot?.window ?? null;
  // Never fall back to a stale non-redacted snapshot thumbnail if activeLiveFrame is redacted.
  const thumbBase64 = isRedacted
    ? null
    : activeLiveFrame?.thumbBase64 ?? snapshot?.screenshotThumbBase64 ?? null;
  const thumbMime =
    activeLiveFrame?.thumbBase64 != null
      ? "image/jpeg"
      : snapshot?.screenshotMime || "image/jpeg";
  const redactionReason =
    activeLiveFrame?.redactionReason ?? snapshot?.redactionReason ?? null;

  const extractedText =
    snapshot?.combinedText?.trim() ||
    snapshot?.ocrText?.trim() ||
    snapshot?.axText?.trim() ||
    "";

  const handleSelectTextTab = () => {
    setViewMode("text");
    if (!extractedText && !refreshingOcr) {
      onRefreshOcr();
    }
  };

  const handleCopyExtracted = async () => {
    if (!extractedText) return;
    try {
      await api.copyToClipboard(extractedText);
      triggerCopiedText();
    } catch {
      // Clipboard may be temporarily unavailable
    }
  };

  return (
    <div className="border-b border-white/10 bg-white/[0.02] px-3 py-2">
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-1.5 text-[10.5px]">
          {shouldPoll && !isRedacted && (
            <span className="h-1.5 w-1.5 shrink-0 animate-pulse rounded-full bg-emerald-400" />
          )}
          {isRedacted ? (
            <>
              <ShieldCheck className="h-3 w-3 shrink-0 text-amber-400" />
              <span className="truncate text-amber-300">
                Privacy Guard: {redactionReason || "paused"}
              </span>
            </>
          ) : activeWindow?.appName ? (
            <span className="truncate text-slate-300">
              <strong className="font-medium text-slate-100">
                {activeWindow.appName}
              </strong>
              {activeWindow.windowTitle &&
              activeWindow.windowTitle !== activeWindow.appName
                ? ` — ${activeWindow.windowTitle}`
                : ""}
            </span>
          ) : (
            <span className="text-slate-400">Live screen preview</span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1">
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => setViewMode("image")}
            className={`rounded-md p-1 transition ${
              viewMode === "image"
                ? "bg-sky-500/20 text-sky-200"
                : "text-slate-400 hover:bg-white/10 hover:text-slate-200"
            }`}
            title="Live Screen"
            aria-label="Live Screen"
          >
            <ImageIcon className="h-3 w-3" />
          </button>
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={handleSelectTextTab}
            className={`rounded-md p-1 transition ${
              viewMode === "text"
                ? "bg-sky-500/20 text-sky-200"
                : "text-slate-400 hover:bg-white/10 hover:text-slate-200"
            }`}
            title="Extracted Screen Text"
            aria-label="Extracted Text"
          >
            <FileText className="h-3 w-3" />
          </button>
          {viewMode === "text" && (
            <>
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={onRefreshOcr}
                disabled={refreshingOcr}
                aria-label="Refresh screen text"
                title="Refresh screen text"
                className="rounded-md p-1 text-slate-400 transition hover:bg-white/10 hover:text-slate-200 disabled:opacity-50"
              >
                <RefreshCw
                  className={`h-3 w-3 ${refreshingOcr ? "animate-spin text-sky-400" : ""}`}
                />
              </button>
              {extractedText && (
                <button
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={handleCopyExtracted}
                  className="rounded-md p-1 text-slate-400 transition hover:bg-white/10 hover:text-slate-200"
                  title="Copy extracted text"
                  aria-label="Copy extracted text"
                >
                  {copiedText ? (
                    <Check className="h-3 w-3 text-emerald-400" />
                  ) : (
                    <Copy className="h-3 w-3" />
                  )}
                </button>
              )}
            </>
          )}
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={onToggleExpand}
            aria-label="Close live screen preview"
            title="Hide preview"
            className="rounded-md p-1 text-slate-500 transition hover:bg-white/10 hover:text-slate-200"
          >
            <X className="h-3 w-3" />
          </button>
        </div>
      </div>

      <div className="mt-2">
        {viewMode === "image" ? (
          thumbBase64 && !isRedacted ? (
            <div className="overflow-hidden rounded-lg border border-white/10 bg-black/50">
              <img
                src={`data:${thumbMime};base64,${thumbBase64}`}
                alt="Live screen context preview"
                decoding="async"
                className="max-h-36 w-full object-contain"
              />
            </div>
          ) : (
            <div className="rounded-lg border border-dashed border-white/10 px-3 py-3 text-center text-[10.5px] text-slate-400">
              {isRedacted
                ? "Screen capture paused by Privacy Guard."
                : "Starting live screen preview..."}
            </div>
          )
        ) : (
          <div className="hud-scroll max-h-32 overflow-y-auto rounded-lg border border-white/10 bg-slate-950/80 p-2 font-mono text-[10px] leading-relaxed text-slate-300 select-text whitespace-pre-wrap">
            {refreshingOcr
              ? "Reading screen text..."
              : extractedText ||
                "No text extracted yet. Click refresh to scan the screen."}
          </div>
        )}
      </div>
    </div>
  );
});

export default ScreenPreviewPanel;
