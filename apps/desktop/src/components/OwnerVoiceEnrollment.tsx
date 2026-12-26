import { memo, useEffect, useRef, useState } from "react";
import { Check, CheckCircle2, Loader2, Mic, Shield, X } from "lucide-react";
import { api } from "../lib/ipc";
import type { OwnerVoiceprintStatus, OwnerVoiceTestResult } from "../types";

export const OWNER_VOICE_PROMPTS = [
  "Deploy the quantized Whisper service and check the latency metrics.",
  "Summarize the active terminal output and highlight any failing tests.",
  "Switch back to the main branch, fix the race condition, and submit it.",
] as const;

export interface OwnerVoiceEnrollmentProps {
  /** Whether OS microphone permission is granted (when false, prompts user to enable it first). */
  micGranted?: boolean;
  onRequestMicPermission?: () => void;
  /** Optional initial status (useful for tests or when parent already fetched status). */
  initialStatus?: OwnerVoiceprintStatus | null;
  /** Called whenever enrollment status changes (e.g. sample added or cleared). */
  onStatusChange?: (status: OwnerVoiceprintStatus) => void;
  /** Compact styling for the 380px WelcomeFlow onboarding card. */
  compact?: boolean;
}

export const OwnerVoiceEnrollment = memo(function OwnerVoiceEnrollment({
  micGranted = true,
  onRequestMicPermission,
  initialStatus = null,
  onStatusChange,
  compact = false,
}: OwnerVoiceEnrollmentProps) {
  const [status, setStatus] = useState<OwnerVoiceprintStatus | null>(
    initialStatus
  );
  const [captureMode, setCaptureMode] = useState<
    "idle" | "enroll" | "test" | "saving"
  >("idle");
  const captureModeRef = useRef(captureMode);
  captureModeRef.current = captureMode;
  const [promptIdx, setPromptIdx] = useState(() =>
    initialStatus ? initialStatus.sampleCount % OWNER_VOICE_PROMPTS.length : 0
  );
  const [saveForTraining, setSaveForTraining] = useState(true);
  const [feedback, setFeedback] = useState<{
    text: string;
    tone: "ok" | "err";
  } | null>(null);
  const [testResult, setTestResult] = useState<OwnerVoiceTestResult | null>(
    null
  );

  useEffect(() => {
    if (initialStatus) {
      setStatus(initialStatus);
      return;
    }
    let disposed = false;
    if (typeof api.getOwnerVoiceprintStatus === "function") {
      Promise.resolve(api.getOwnerVoiceprintStatus())
        .then((next) => {
          if (!disposed && next) {
            setStatus(next);
            setPromptIdx(next.sampleCount % OWNER_VOICE_PROMPTS.length);
            onStatusChange?.(next);
          }
        })
        .catch(() => {});
    }
    return () => {
      disposed = true;
    };
  }, [initialStatus, onStatusChange]);

  // Safety cleanup: never leave enrollment mic capture open if user skips or leaves onboarding.
  useEffect(() => {
    return () => {
      if (
        captureModeRef.current === "enroll" ||
        captureModeRef.current === "test"
      ) {
        if (typeof api.cancelOwnerVoiceCapture === "function") {
          void Promise.resolve(api.cancelOwnerVoiceCapture()).catch(() => {});
        }
      }
    };
  }, []);

  const sampleCount = status?.sampleCount ?? 0;
  const targetSamples = OWNER_VOICE_PROMPTS.length;
  const completedRecommended = Boolean(
    status?.enrolled && sampleCount >= targetSamples
  );

  const handleStartEnroll = async () => {
    if (!micGranted && onRequestMicPermission) {
      onRequestMicPermission();
      return;
    }
    setFeedback(null);
    setTestResult(null);
    try {
      await api.startOwnerVoiceCapture();
      setCaptureMode("enroll");
    } catch (err) {
      setFeedback({
        text: err instanceof Error ? err.message : String(err),
        tone: "err",
      });
    }
  };

  const handleFinishEnroll = async () => {
    setCaptureMode("saving");
    setFeedback(null);
    try {
      const res = await api.finishOwnerVoiceSample(
        OWNER_VOICE_PROMPTS[promptIdx],
        saveForTraining
      );
      setStatus(res.status);
      onStatusChange?.(res.status);
      setPromptIdx((idx) => (idx + 1) % OWNER_VOICE_PROMPTS.length);
      const clipNote = res.clipId ? " · saved for fine-tuning" : "";
      setFeedback({
        text: `Sample ${res.status.sampleCount}/${targetSamples} saved (${res.durationSecs.toFixed(1)}s${clipNote}).`,
        tone: "ok",
      });
    } catch (err) {
      setFeedback({
        text: err instanceof Error ? err.message : String(err),
        tone: "err",
      });
    } finally {
      setCaptureMode("idle");
    }
  };

  const handleStartTest = async () => {
    if (!micGranted && onRequestMicPermission) {
      onRequestMicPermission();
      return;
    }
    setFeedback(null);
    setTestResult(null);
    try {
      await api.startOwnerVoiceCapture();
      setCaptureMode("test");
    } catch (err) {
      setFeedback({
        text: err instanceof Error ? err.message : String(err),
        tone: "err",
      });
    }
  };

  const handleFinishTest = async () => {
    setCaptureMode("saving");
    setFeedback(null);
    try {
      const res = await api.testOwnerVoiceMatch();
      setTestResult(res);
    } catch (err) {
      setFeedback({
        text: err instanceof Error ? err.message : String(err),
        tone: "err",
      });
    } finally {
      setCaptureMode("idle");
    }
  };

  const handleCancel = async () => {
    setCaptureMode("idle");
    try {
      await api.cancelOwnerVoiceCapture();
    } catch {
      // ignore cancel errors
    }
  };

  return (
    <div
      data-testid="owner-voice-enrollment"
      className={`rounded-xl border ${
        completedRecommended
          ? "border-emerald-400/30 bg-emerald-500/[0.08]"
          : "border-white/10 bg-white/[0.03]"
      } ${compact ? "p-2.5" : "p-3"}`}
    >
      <div className="flex items-center justify-between gap-2">
        <div className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-slate-100">
          {completedRecommended ? (
            <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
          ) : (
            <Shield className="h-3.5 w-3.5 shrink-0 text-emerald-300" />
          )}
          <span>
            {completedRecommended
              ? `Voice Lock ready (${sampleCount} samples)`
              : status?.enrolled
                ? `Voice Lock active (${sampleCount}/${targetSamples} samples)`
                : "Recognize my voice (optional, ~10s)"}
          </span>
        </div>

        {/* 3-step progress dots */}
        <div className="flex items-center gap-1" aria-label="Voiceprint sample progress">
          {OWNER_VOICE_PROMPTS.map((_, idx) => {
            const done = idx < sampleCount;
            const current = !done && idx === Math.min(sampleCount, targetSamples - 1);
            return (
              <span
                key={idx}
                className={`h-1.5 w-4 rounded-full transition ${
                  done
                    ? "bg-emerald-400"
                    : current
                      ? "bg-sky-400/70"
                      : "bg-white/15"
                }`}
              />
            );
          })}
        </div>
      </div>

      <p className="mt-1 text-[10px] leading-relaxed text-slate-400">
        {completedRecommended
          ? "HUD will ignore YouTube, TV, and nearby voices (<2 ms on Apple Neural Engine)."
          : "Read 3 short sentences so HUD only wakes on your voice — and saves gold clips for future local fine-tuning."}
      </p>

      {!completedRecommended && (
        <div className="mt-2 rounded-lg border border-white/8 bg-black/25 px-2.5 py-1.5 text-[10.5px] leading-snug text-slate-100">
          &ldquo;{OWNER_VOICE_PROMPTS[promptIdx]}&rdquo;
        </div>
      )}

      <div className="mt-2 flex flex-wrap items-center gap-1.5">
        {captureMode === "enroll" ? (
          <>
            <button
              type="button"
              data-testid="owner-voice-stop-save"
              onClick={() => void handleFinishEnroll()}
              className="inline-flex items-center gap-1 rounded-lg border border-emerald-400/50 bg-emerald-500/20 px-2.5 py-1 text-[10.5px] font-semibold text-emerald-100 transition hover:bg-emerald-500/30"
            >
              <Check className="h-3 w-3" />
              <span>Stop &amp; Save</span>
            </button>
            <button
              type="button"
              onClick={() => void handleCancel()}
              className="inline-flex items-center gap-1 rounded-lg border border-white/12 bg-white/5 px-2 py-1 text-[10px] text-slate-300 hover:bg-white/10"
            >
              <X className="h-3 w-3" />
              <span>Cancel</span>
            </button>
            <span className="inline-flex items-center gap-1 text-[10px] text-rose-300">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-rose-400" />
              <span>Reading…</span>
            </span>
          </>
        ) : captureMode === "test" ? (
          <>
            <button
              type="button"
              data-testid="owner-voice-stop-test"
              onClick={() => void handleFinishTest()}
              className="inline-flex items-center gap-1 rounded-lg border border-sky-400/50 bg-sky-500/20 px-2.5 py-1 text-[10.5px] font-semibold text-sky-100 transition hover:bg-sky-500/30"
            >
              <Check className="h-3 w-3" />
              <span>Score Match</span>
            </button>
            <button
              type="button"
              onClick={() => void handleCancel()}
              className="inline-flex items-center gap-1 rounded-lg border border-white/12 bg-white/5 px-2 py-1 text-[10px] text-slate-300 hover:bg-white/10"
            >
              <X className="h-3 w-3" />
              <span>Cancel</span>
            </button>
            <span className="inline-flex items-center gap-1 text-[10px] text-sky-300">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-sky-400" />
              <span>Speak or play audio…</span>
            </span>
          </>
        ) : (
          <>
            {!completedRecommended && (
              <button
                type="button"
                data-testid="owner-voice-record-btn"
                disabled={captureMode === "saving"}
                onClick={() => void handleStartEnroll()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-400/45 bg-emerald-500/15 px-2.5 py-1 text-[10.5px] font-semibold text-emerald-100 transition hover:bg-emerald-500/25 disabled:opacity-40"
              >
                {captureMode === "saving" ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : (
                  <Mic className="h-3 w-3" />
                )}
                <span>
                  {captureMode === "saving"
                    ? "Saving on ANE…"
                    : !micGranted
                      ? "Enable Microphone first"
                      : `Record Sample ${Math.min(sampleCount + 1, targetSamples)}/${targetSamples}`}
                </span>
              </button>
            )}

            {status?.enrolled && (
              <button
                type="button"
                data-testid="owner-voice-test-btn"
                disabled={captureMode === "saving"}
                onClick={() => void handleStartTest()}
                className="inline-flex items-center gap-1 rounded-lg border border-white/12 bg-white/[0.05] px-2 py-1 text-[10px] font-medium text-slate-200 transition hover:bg-white/10 disabled:opacity-40"
              >
                <Shield className="h-3 w-3" />
                <span>Test Voice</span>
              </button>
            )}
          </>
        )}
      </div>

      {!completedRecommended && (
        <label className="mt-2 flex cursor-pointer items-center gap-1.5 text-[9.5px] text-slate-400">
          <input
            type="checkbox"
            checked={saveForTraining}
            onChange={(e) => setSaveForTraining(e.target.checked)}
            className="h-3 w-3 rounded border-white/20 bg-black/40 accent-emerald-400"
          />
          <span>Save clips locally for future Whisper fine-tuning</span>
        </label>
      )}

      {feedback && (
        <div
          className={`mt-1.5 rounded-md border px-2 py-1 text-[9.5px] ${
            feedback.tone === "ok"
              ? "border-emerald-400/30 bg-emerald-500/10 text-emerald-200"
              : "border-rose-400/30 bg-rose-500/10 text-rose-200"
          }`}
        >
          {feedback.text}
        </div>
      )}

      {testResult && (
        <div
          className={`mt-1.5 rounded-md border px-2 py-1 text-[9.5px] ${
            testResult.matched
              ? "border-emerald-400/35 bg-emerald-500/15 text-emerald-100"
              : "border-amber-400/35 bg-amber-500/15 text-amber-100"
          }`}
        >
          <span className="font-semibold">
            {testResult.matched ? "Matched your voice" : "Different voice"}
          </span>{" "}
          · {Math.round(testResult.similarity * 100)}% (threshold{" "}
          {Math.round(testResult.threshold * 100)}%)
        </div>
      )}
    </div>
  );
});
