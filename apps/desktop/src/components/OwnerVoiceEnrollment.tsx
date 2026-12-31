import { memo, useCallback, useEffect, useRef, useState } from "react";
import {
  Check,
  CheckCircle2,
  Loader2,
  Mic,
  Shield,
  Square,
  Trash2,
  Volume2,
  X,
} from "lucide-react";
import { useWavPlayback } from "../lib/audioPlayback";
import { api } from "../lib/ipc";
import type {
  OwnerVoiceEnrollmentClip,
  OwnerVoiceprintStatus,
  OwnerVoiceTestResult,
} from "../types";
import { EnrolledVoiceClipsList } from "./EnrolledVoiceClipsList";
import { LiveVoiceWaveform } from "./LiveVoiceWaveform";

export const OWNER_TEST_AUTO_STOP_SECS = 4;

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
  /** Called after a new sample is saved (e.g. to refresh voice dataset stats). */
  onSampleSaved?: (status: OwnerVoiceprintStatus) => void;
  /** Called after the user clears their voiceprint in settings mode. */
  onCleared?: (status: OwnerVoiceprintStatus) => void;
  /** Compact styling for the 380px WelcomeFlow onboarding card. */
  compact?: boolean;
  /** `"settings"` enables extra-sample recording, Clear button, and backend details. */
  variant?: "onboarding" | "settings";
}

export const OwnerVoiceEnrollment = memo(function OwnerVoiceEnrollment({
  micGranted = true,
  onRequestMicPermission,
  initialStatus = null,
  onStatusChange,
  onSampleSaved,
  onCleared,
  compact = false,
  variant = "onboarding",
}: OwnerVoiceEnrollmentProps) {
  const isSettings = variant === "settings";
  const [status, setStatus] = useState<OwnerVoiceprintStatus | null>(
    initialStatus
  );
  const [captureMode, setCaptureMode] = useState<
    "idle" | "starting" | "enroll" | "test" | "saving"
  >("idle");
  const [saveForTraining, setSaveForTraining] = useState(true);
  const captureModeRef = useRef(captureMode);
  captureModeRef.current = captureMode;
  const mountedRef = useRef(true);
  const [promptIdx, setPromptIdx] = useState(() =>
    initialStatus ? initialStatus.sampleCount % OWNER_VOICE_PROMPTS.length : 0
  );
  const [feedback, setFeedback] = useState<{
    text: string;
    tone: "ok" | "err";
  } | null>(null);
  const [testResult, setTestResult] = useState<OwnerVoiceTestResult | null>(
    null
  );
  const [lastSampleWav, setLastSampleWav] = useState<string | null>(null);
  const [preloadedClipWavs, setPreloadedClipWavs] = useState<
    Record<string, string>
  >({});
  const [replacingClip, setReplacingClip] = useState<{
    clip: OwnerVoiceEnrollmentClip;
    slotNumber: number;
  } | null>(null);
  const [deletingClipId, setDeletingClipId] = useState<string | null>(null);
  const [testCountdownSecs, setTestCountdownSecs] = useState<number>(
    OWNER_TEST_AUTO_STOP_SECS
  );
  const wavPlayback = useWavPlayback();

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
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (
        captureModeRef.current === "starting" ||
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

  const handleStartEnroll = async (
    replaceTarget?: { clip: OwnerVoiceEnrollmentClip; slotNumber: number }
  ) => {
    if (captureModeRef.current !== "idle" || deletingClipId) return;
    if (!micGranted && onRequestMicPermission) {
      onRequestMicPermission();
      return;
    }
    wavPlayback.stop();
    setFeedback(null);
    setTestResult(null);
    setLastSampleWav(null);
    setReplacingClip(replaceTarget ?? null);
    captureModeRef.current = "starting";
    setCaptureMode("starting");
    try {
      await api.startOwnerVoiceCapture();
      if (!mountedRef.current || captureModeRef.current !== "starting") {
        if (typeof api.cancelOwnerVoiceCapture === "function") {
          void Promise.resolve(api.cancelOwnerVoiceCapture()).catch(() => {});
        }
        return;
      }
      captureModeRef.current = "enroll";
      setCaptureMode("enroll");
    } catch (err) {
      if (mountedRef.current) {
        captureModeRef.current = "idle";
        setCaptureMode("idle");
        setReplacingClip(null);
        setFeedback({
          text: err instanceof Error ? err.message : String(err),
          tone: "err",
        });
      }
    }
  };

  const handleReplaceClip = (
    clip: OwnerVoiceEnrollmentClip,
    index: number
  ) => {
    void handleStartEnroll({ clip, slotNumber: index + 1 });
  };

  const handleFinishEnroll = async () => {
    const activeReplace = replacingClip;
    setCaptureMode("saving");
    setFeedback(null);
    try {
      const res = activeReplace
        ? await api.finishOwnerVoiceSample(
            activeReplace.clip.promptText,
            true,
            activeReplace.clip.id
          )
        : await api.finishOwnerVoiceSample(
            OWNER_VOICE_PROMPTS[promptIdx],
            saveForTraining
          );
      setStatus(res.status);
      onStatusChange?.(res.status);
      onSampleSaved?.(res.status);
      if (!activeReplace) {
        setPromptIdx((idx) => (idx + 1) % OWNER_VOICE_PROMPTS.length);
      }
      setLastSampleWav(res.playbackWavBase64 ?? null);
      if (res.clipId && res.playbackWavBase64) {
        const clipId = res.clipId;
        const wavB64 = res.playbackWavBase64;
        setPreloadedClipWavs((prev) => {
          const next = { ...prev };
          if (activeReplace) {
            delete next[activeReplace.clip.id];
          }
          next[clipId] = wavB64;
          return next;
        });
      } else if (activeReplace) {
        setPreloadedClipWavs((prev) => {
          const next = { ...prev };
          delete next[activeReplace.clip.id];
          return next;
        });
      }
      const simText =
        isSettings && typeof res.similarityToExisting === "number"
          ? ` · ${Math.round(res.similarityToExisting * 100)}% match to existing voiceprint`
          : "";
      setFeedback({
        text: activeReplace
          ? `Sample #${activeReplace.slotNumber} replaced (${res.durationSecs.toFixed(1)}s${simText}) — voiceprint rebuilt.`
          : isSettings
            ? `Sample #${res.status.sampleCount} saved (${res.durationSecs.toFixed(1)}s${simText}).`
            : `Sample ${res.status.sampleCount}/${targetSamples} saved (${res.durationSecs.toFixed(1)}s).`,
        tone: "ok",
      });
    } catch (err) {
      setFeedback({
        text: err instanceof Error ? err.message : String(err),
        tone: "err",
      });
    } finally {
      setReplacingClip(null);
      setCaptureMode("idle");
    }
  };

  const playWav = wavPlayback.play;
  const handleFinishTest = useCallback(async () => {
    if (captureModeRef.current !== "test") return;
    captureModeRef.current = "saving";
    setCaptureMode("saving");
    setFeedback(null);
    try {
      const res = await api.testOwnerVoiceMatch();
      setTestResult(res);
      if (res.playbackWavBase64) {
        playWav(res.playbackWavBase64, "test");
      }
    } catch (err) {
      setFeedback({
        text: err instanceof Error ? err.message : String(err),
        tone: "err",
      });
    } finally {
      captureModeRef.current = "idle";
      setCaptureMode("idle");
    }
  }, [playWav]);

  useEffect(() => {
    if (captureMode !== "test") {
      setTestCountdownSecs(OWNER_TEST_AUTO_STOP_SECS);
      return;
    }
    setTestCountdownSecs(OWNER_TEST_AUTO_STOP_SECS);
    let remaining = OWNER_TEST_AUTO_STOP_SECS;
    const timer = window.setInterval(() => {
      remaining -= 1;
      setTestCountdownSecs(Math.max(0, remaining));
      if (remaining <= 0) {
        window.clearInterval(timer);
        void handleFinishTest();
      }
    }, 1000);
    return () => {
      window.clearInterval(timer);
    };
  }, [captureMode, handleFinishTest]);

  const handleStartTest = async () => {
    if (captureModeRef.current !== "idle" || deletingClipId) return;
    if (!micGranted && onRequestMicPermission) {
      onRequestMicPermission();
      return;
    }
    wavPlayback.stop();
    setFeedback(null);
    setTestResult(null);
    captureModeRef.current = "starting";
    setCaptureMode("starting");
    try {
      await api.startOwnerVoiceCapture();
      if (!mountedRef.current || captureModeRef.current !== "starting") {
        if (typeof api.cancelOwnerVoiceCapture === "function") {
          void Promise.resolve(api.cancelOwnerVoiceCapture()).catch(() => {});
        }
        return;
      }
      captureModeRef.current = "test";
      setCaptureMode("test");
    } catch (err) {
      if (mountedRef.current) {
        captureModeRef.current = "idle";
        setCaptureMode("idle");
        setFeedback({
          text: err instanceof Error ? err.message : String(err),
          tone: "err",
        });
      }
    }
  };

  const handleCancel = async () => {
    wavPlayback.stop();
    captureModeRef.current = "idle";
    setCaptureMode("idle");
    setReplacingClip(null);
    try {
      await api.cancelOwnerVoiceCapture();
    } catch {
      // ignore cancel errors
    }
  };

  const handleDeleteClip = async (
    clip: OwnerVoiceEnrollmentClip,
    index: number
  ) => {
    if (captureModeRef.current !== "idle" || deletingClipId) return;
    wavPlayback.stop();
    setDeletingClipId(clip.id);
    setFeedback(null);
    setTestResult(null);
    try {
      const next = await api.deleteOwnerVoiceSample(clip.id);
      setPreloadedClipWavs((prev) => {
        if (!(clip.id in prev)) return prev;
        const copy = { ...prev };
        delete copy[clip.id];
        return copy;
      });
      setStatus(next);
      onStatusChange?.(next);
      if (!next.enrolled) {
        setPromptIdx(0);
        setLastSampleWav(null);
        onCleared?.(next);
        setFeedback({
          text: `Sample #${index + 1} removed — voiceprint cleared.`,
          tone: "ok",
        });
      } else {
        onSampleSaved?.(next);
        setFeedback({
          text: `Sample #${index + 1} removed — voiceprint rebuilt from ${next.sampleCount} ${
            next.sampleCount === 1 ? "sample" : "samples"
          }.`,
          tone: "ok",
        });
      }
    } catch (err) {
      setFeedback({
        text: err instanceof Error ? err.message : String(err),
        tone: "err",
      });
    } finally {
      if (mountedRef.current) {
        setDeletingClipId(null);
      }
    }
  };

  const handleClear = async () => {
    if (captureModeRef.current !== "idle" || deletingClipId) return;
    wavPlayback.stop();
    setFeedback(null);
    setTestResult(null);
    setLastSampleWav(null);
    setReplacingClip(null);
    try {
      const next = await api.clearOwnerVoiceprint();
      setPreloadedClipWavs({});
      setStatus(next);
      setPromptIdx(0);
      onStatusChange?.(next);
      onCleared?.(next);
      setFeedback({
        text: "Voiceprint cleared.",
        tone: "ok",
      });
    } catch (err) {
      setFeedback({
        text: err instanceof Error ? err.message : String(err),
        tone: "err",
      });
    }
  };

  const showPromptBox =
    isSettings || !completedRecommended || Boolean(replacingClip);
  const showRecordButton = isSettings || !completedRecommended;
  const activePromptText = replacingClip
    ? replacingClip.clip.promptText
    : OWNER_VOICE_PROMPTS[promptIdx];

  return (
    <div
      data-testid="owner-voice-enrollment"
      className={`rounded-xl border ${
        completedRecommended && !isSettings
          ? "border-emerald-400/30 bg-emerald-500/[0.08]"
          : "border-white/10 bg-white/[0.03]"
      } ${compact ? "p-2.5" : "p-3"}`}
    >
      <div className="flex items-center justify-between gap-2">
        <div className="min-w-0">
          <div className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-slate-100">
            {isSettings ? (
              <span
                className={`inline-block h-2 w-2 shrink-0 rounded-full ${
                  status?.enrolled
                    ? "bg-emerald-400"
                    : status?.needsReEnroll
                      ? "bg-amber-400"
                      : "bg-slate-500"
                }`}
              />
            ) : completedRecommended ? (
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
            ) : (
              <Shield className="h-3.5 w-3.5 shrink-0 text-emerald-300" />
            )}
            <span>
              {isSettings
                ? status?.enrolled
                  ? `Enrolled · ${sampleCount} ${sampleCount === 1 ? "sample" : "samples"}`
                  : status?.needsReEnroll
                    ? "Re-enrollment recommended (upgraded to Neural Engine)"
                    : "Not enrolled yet (record 3 short sentences)"
                : completedRecommended
                  ? `Voice Lock ready (${sampleCount} samples)`
                  : status?.enrolled
                    ? `Voice Lock active (${sampleCount}/${targetSamples} samples)`
                    : "Recognize my voice (optional, ~10s)"}
            </span>
          </div>
          {isSettings && (
            <div className="mt-0.5 text-[9.5px] text-slate-400">
              {status?.neuralAneReady
                ? "Apple Neural Engine 192-D CAM++ ready (~1.7 ms)"
                : `Active backend: ${status?.activeBackendId ?? "initializing…"}`}
            </div>
          )}
        </div>

        {isSettings ? (
          status?.enrolled && (
            <button
              type="button"
              disabled={captureMode !== "idle" || Boolean(deletingClipId)}
              onClick={() => void handleClear()}
              className="inline-flex shrink-0 items-center gap-1 rounded-md border border-rose-400/30 bg-rose-500/10 px-2 py-1 text-[10px] font-medium text-rose-200 transition hover:bg-rose-500/20 disabled:opacity-40"
            >
              <Trash2 className="h-3 w-3" />
              Clear
            </button>
          )
        ) : (
          /* 3-step progress dots */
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
        )}
      </div>

      {!isSettings && (
        <p className="mt-1 text-[10px] leading-relaxed text-slate-400">
          {completedRecommended
            ? "Your unique voiceprint is saved on-device to recognize only your voice and filter out background voices."
            : "Read 3 short sentences to create your personal voiceprint and filter out background voices."}
        </p>
      )}

      <div
        data-testid="owner-voice-biometric-notice"
        className="mt-1.5 rounded-lg border border-white/8 bg-white/[0.025] px-2 py-1.5 text-[9.5px] leading-relaxed text-slate-400"
      >
        <span className="font-medium text-slate-200">Local Biometric Notice:</span>{" "}
        Creates a 192-D speaker voiceprint stored strictly on your device (
        <code className="text-slate-300">voiceprints.json</code>) and never synced or uploaded —
        even if you enable optional cloud features.
        Delete anytime here or in <strong className="text-slate-300">Settings → My Data</strong>.
        {showPromptBox && (
          <label className="mt-1 flex cursor-pointer items-center gap-1.5 text-slate-300">
            <input
              type="checkbox"
              data-testid="owner-voice-save-training-checkbox"
              checked={saveForTraining}
              onChange={(e) => setSaveForTraining(e.target.checked)}
              className="h-3 w-3 accent-emerald-400"
            />
            <span>Also save enrollment WAV clips locally to improve personal STT</span>
          </label>
        )}
      </div>

      {showPromptBox && (
        <div className="mt-2">
          {replacingClip ? (
            <div
              data-testid="owner-voice-replacing-banner"
              className="mb-1 flex items-center justify-between gap-2 text-[10.5px] font-semibold text-amber-200"
            >
              <span>
                Replacing sample #{replacingClip.slotNumber} — read this sentence again
              </span>
            </div>
          ) : (
            isSettings && (
              <div className="mb-1 flex items-center justify-between gap-2">
                <div className="text-[10.5px] font-semibold text-slate-200">
                  {status?.enrolled
                    ? `Add another sample (prompt ${promptIdx + 1}/${targetSamples})`
                    : `Enrollment prompt ${promptIdx + 1} of ${targetSamples}`}
                </div>
                <button
                  type="button"
                  disabled={captureMode !== "idle" || Boolean(deletingClipId)}
                  onClick={() =>
                    setPromptIdx((idx) => (idx + 1) % OWNER_VOICE_PROMPTS.length)
                  }
                  className="text-[9.5px] text-slate-400 underline-offset-2 hover:text-slate-200 hover:underline disabled:opacity-40"
                >
                  Next sentence
                </button>
              </div>
            )
          )}
          <div
            className={`rounded-lg border px-2.5 py-1.5 text-[10.5px] leading-snug ${
              replacingClip
                ? "border-amber-400/35 bg-amber-500/10 text-amber-50"
                : "border-white/8 bg-black/25 text-slate-100"
            }`}
          >
            &ldquo;{activePromptText}&rdquo;
          </div>
        </div>
      )}

      {(captureMode === "enroll" || captureMode === "test") && (
        <div className="mt-2">
          <LiveVoiceWaveform
            tone={captureMode}
            compact={compact}
            idleLabel={
              captureMode === "test"
                ? `Speak now… playing back in ${testCountdownSecs}s`
                : replacingClip
                  ? `Replacing sample #${replacingClip.slotNumber}… read sentence`
                  : "Recording… read sentence"
            }
            activeLabel={
              captureMode === "test"
                ? `Hearing audio… playing back in ${testCountdownSecs}s`
                : "Hearing your voice"
            }
          />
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
              <span>{replacingClip ? "Stop & Replace" : "Stop & Save"}</span>
            </button>
            <button
              type="button"
              data-testid="owner-voice-cancel"
              onClick={() => void handleCancel()}
              className="inline-flex items-center gap-1 rounded-lg border border-white/12 bg-white/5 px-2 py-1 text-[10px] text-slate-300 hover:bg-white/10"
            >
              <X className="h-3 w-3" />
              <span>Cancel</span>
            </button>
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
              <span>Stop &amp; Play Now</span>
            </button>
            <button
              type="button"
              onClick={() => void handleCancel()}
              className="inline-flex items-center gap-1 rounded-lg border border-white/12 bg-white/5 px-2 py-1 text-[10px] text-slate-300 hover:bg-white/10"
            >
              <X className="h-3 w-3" />
              <span>Cancel</span>
            </button>
          </>
        ) : (
          <>
            {showRecordButton && (
              <button
                type="button"
                data-testid="owner-voice-record-btn"
                disabled={
                  captureMode === "saving" ||
                  captureMode === "starting" ||
                  Boolean(deletingClipId)
                }
                onClick={() => void handleStartEnroll()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-400/45 bg-emerald-500/15 px-2.5 py-1 text-[10.5px] font-semibold text-emerald-100 transition hover:bg-emerald-500/25 disabled:opacity-40"
              >
                {captureMode === "saving" || captureMode === "starting" ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : (
                  <Mic className="h-3 w-3" />
                )}
                <span>
                  {captureMode === "saving"
                    ? "Saving voiceprint…"
                    : captureMode === "starting"
                      ? "Starting mic…"
                      : !micGranted
                        ? "Enable Microphone first"
                        : isSettings && status?.enrolled
                          ? "Record Extra Sample"
                          : `Record Sample ${Math.min(sampleCount + 1, targetSamples)}/${targetSamples}`}
                </span>
              </button>
            )}

            {status?.enrolled && (
              <button
                type="button"
                data-testid="owner-voice-test-btn"
                disabled={
                  captureMode === "saving" ||
                  captureMode === "starting" ||
                  Boolean(deletingClipId)
                }
                onClick={() => void handleStartTest()}
                className="inline-flex items-center gap-1 rounded-lg border border-white/12 bg-white/[0.05] px-2 py-1 text-[10px] font-medium text-slate-200 transition hover:bg-white/10 disabled:opacity-40"
              >
                <Shield className="h-3 w-3" />
                <span>{isSettings ? "Test My Voice" : "Test Voice"}</span>
              </button>
            )}
          </>
        )}
      </div>

      {feedback && (
        <div
          className={`mt-1.5 flex items-center justify-between gap-2 rounded-md border px-2 py-1 text-[9.5px] ${
            feedback.tone === "ok"
              ? "border-emerald-400/30 bg-emerald-500/10 text-emerald-200"
              : "border-rose-400/30 bg-rose-500/10 text-rose-200"
          }`}
        >
          <span className="min-w-0">{feedback.text}</span>
          {feedback.tone === "ok" && lastSampleWav && (
            <button
              type="button"
              data-testid="owner-voice-replay-sample"
              onClick={() => wavPlayback.toggle(lastSampleWav, "sample")}
              className="inline-flex shrink-0 items-center gap-1 rounded border border-emerald-300/35 bg-emerald-500/15 px-1.5 py-0.5 text-[9.5px] font-medium text-emerald-100 transition hover:bg-emerald-500/25"
            >
              {wavPlayback.playingKey === "sample" ? (
                <>
                  <Square className="h-2.5 w-2.5 fill-current" />
                  <span>Stop</span>
                </>
              ) : (
                <>
                  <Volume2 className="h-2.5 w-2.5" />
                  <span>Play</span>
                </>
              )}
            </button>
          )}
        </div>
      )}

      {testResult && (
        <div
          className={`mt-1.5 flex items-center justify-between gap-2 rounded-md border px-2 py-1 text-[9.5px] ${
            testResult.matched
              ? "border-emerald-400/35 bg-emerald-500/15 text-emerald-100"
              : "border-amber-400/35 bg-amber-500/15 text-amber-100"
          }`}
        >
          <span className="min-w-0">
            <span className="font-semibold">
              {testResult.matched ? "Matched your voice" : "Different voice"}
            </span>{" "}
            · {Math.round(testResult.similarity * 100)}% (threshold{" "}
            {Math.round(testResult.threshold * 100)}%)
          </span>
          {testResult.playbackWavBase64 && (
            <button
              type="button"
              data-testid="owner-voice-replay-test"
              onClick={() =>
                wavPlayback.toggle(testResult.playbackWavBase64!, "test")
              }
              className="inline-flex shrink-0 items-center gap-1 rounded border border-white/20 bg-white/10 px-1.5 py-0.5 text-[9.5px] font-medium text-white transition hover:bg-white/20"
            >
              {wavPlayback.playingKey === "test" ? (
                <>
                  <Square className="h-2.5 w-2.5 fill-current" />
                  <span>Stop</span>
                </>
              ) : (
                <>
                  <Volume2 className="h-2.5 w-2.5" />
                  <span>Replay</span>
                </>
              )}
            </button>
          )}
        </div>
      )}

      {status?.enrollmentClips && status.enrollmentClips.length > 0 && (
        <div className="mt-2">
          <EnrolledVoiceClipsList
            clips={status.enrollmentClips}
            playback={wavPlayback}
            preloadedWavs={preloadedClipWavs}
            compact={compact}
            disabled={captureMode !== "idle"}
            onReplaceClip={handleReplaceClip}
            onDeleteClip={handleDeleteClip}
            replacingClipId={replacingClip?.clip.id ?? null}
            deletingClipId={deletingClipId}
          />
        </div>
      )}
    </div>
  );
});
