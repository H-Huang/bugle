import { memo, useEffect, useRef, useState } from "react";
import { api } from "../lib/ipc";

export interface LiveVoiceWaveformProps {
  /** Visual color theme: "enroll" (emerald/rose) or "test" (sky). */
  tone?: "enroll" | "test";
  /** Compact layout for the 380px WelcomeFlow card. */
  compact?: boolean;
  /** Prompt/status text shown while waiting for the first speech energy. */
  idleLabel?: string;
  /** Status text shown once live speech energy is detected. */
  activeLabel?: string;
}

const MIN_BAR_SCALE = 0.14;
const SPEECH_DETECT_RMS = 0.012;
const SPEECH_HOLD_MS = 550;

/**
 * Perceptually scales raw mic RMS (~0.004 room floor .. 0.15+ normal speech)
 * into a 0.14..1.0 bar height so conversational speech produces clear,
 * organic fluctuations without pegging on room noise.
 */
export function normalizeVoiceWaveformLevel(level: number): number {
  if (!Number.isFinite(level) || level <= 0.003) {
    return MIN_BAR_SCALE;
  }
  const normalized = Math.min(1, (level - 0.003) / 0.11);
  const curved = Math.pow(normalized, 0.58);
  return MIN_BAR_SCALE + curved * (1 - MIN_BAR_SCALE);
}

/**
 * Real-time scrolling voice waveform driven by the backend `owner-voice-level`
 * 15 Hz RMS stream. Updates bar transforms directly via DOM refs so live
 * fluctuations run at zero React re-renders per audio tick.
 */
export const LiveVoiceWaveform = memo(function LiveVoiceWaveform({
  tone = "enroll",
  compact = false,
  idleLabel,
  activeLabel,
}: LiveVoiceWaveformProps) {
  const barCount = compact ? 14 : 22;
  const barRefs = useRef<Array<HTMLSpanElement | null>>([]);
  const historyRef = useRef<number[]>(Array(barCount).fill(MIN_BAR_SCALE));
  const lastSpeechAtRef = useRef<number>(0);
  const hearingRef = useRef(false);
  const [hearing, setHearing] = useState(false);

  useEffect(() => {
    historyRef.current = Array(barCount).fill(MIN_BAR_SCALE);
    lastSpeechAtRef.current = 0;
    hearingRef.current = false;
    setHearing(false);

    const paintBars = () => {
      const hist = historyRef.current;
      for (let i = 0; i < barCount; i++) {
        const el = barRefs.current[i];
        if (!el) continue;
        const scale = hist[i] ?? MIN_BAR_SCALE;
        el.style.transform = `scaleY(${scale.toFixed(3)})`;
        const opacity = 0.35 + ((scale - MIN_BAR_SCALE) / (1 - MIN_BAR_SCALE)) * 0.65;
        el.style.opacity = opacity.toFixed(2);
      }
    };

    paintBars();

    let disposed = false;
    let unlisten: (() => void) | null = null;
    const holdTimer = window.setInterval(() => {
      if (
        hearingRef.current &&
        Date.now() - lastSpeechAtRef.current > SPEECH_HOLD_MS
      ) {
        hearingRef.current = false;
        setHearing(false);
      }
    }, 200);

    const onLevel = (rawLevel: number) => {
      if (disposed) return;
      const level = Number.isFinite(rawLevel) ? Math.max(0, rawLevel) : 0;
      const nextScale = normalizeVoiceWaveformLevel(level);
      const hist = historyRef.current;
      hist.shift();
      hist.push(nextScale);
      paintBars();

      if (level >= SPEECH_DETECT_RMS) {
        lastSpeechAtRef.current = Date.now();
        if (!hearingRef.current) {
          hearingRef.current = true;
          setHearing(true);
        }
      }
    };

    if (typeof api.onOwnerVoiceLevel === "function") {
      Promise.resolve(api.onOwnerVoiceLevel(onLevel))
        .then((fn) => {
          if (disposed) {
            fn();
          } else {
            unlisten = fn;
          }
        })
        .catch(() => {
          // Non-Tauri browser preview / mocked test environment
        });
    }

    return () => {
      disposed = true;
      window.clearInterval(holdTimer);
      unlisten?.();
    };
  }, [barCount]);

  const resolvedIdleLabel =
    idleLabel ??
    (tone === "test"
      ? "Listening… say anything or play audio"
      : compact
        ? "Listening… read sentence"
        : "Listening… read the sentence above");

  const resolvedActiveLabel =
    activeLabel ??
    (tone === "test" ? "Hearing audio…" : "Hearing your voice");

  const containerTone =
    tone === "test"
      ? "border-sky-400/25 bg-sky-500/[0.07]"
      : hearing
        ? "border-emerald-400/35 bg-emerald-500/[0.08]"
        : "border-rose-400/25 bg-rose-500/[0.06]";

  const barTone =
    tone === "test"
      ? "bg-sky-400"
      : hearing
        ? "bg-emerald-400"
        : "bg-rose-400/80";

  const dotTone =
    tone === "test"
      ? "bg-sky-400"
      : hearing
        ? "bg-emerald-400"
        : "bg-rose-400";

  const textTone =
    tone === "test"
      ? "text-sky-200"
      : hearing
        ? "text-emerald-200"
        : "text-rose-200";

  return (
    <div
      data-testid="live-voice-waveform"
      data-hearing={hearing ? "true" : "false"}
      aria-label="Live microphone voice level"
      className={`flex items-center justify-between gap-2.5 rounded-md border transition-colors ${containerTone} ${
        compact ? "px-2 py-1.5" : "px-2.5 py-2"
      }`}
    >
      <div className="flex min-w-0 items-center gap-1.5">
        <span
          className={`h-2 w-2 shrink-0 animate-pulse rounded-full ${dotTone}`}
        />
        <span className={`truncate text-[10px] font-medium ${textTone}`}>
          {hearing ? resolvedActiveLabel : resolvedIdleLabel}
        </span>
      </div>

      <div
        className={`flex shrink-0 items-center ${
          compact ? "h-4 gap-[2px]" : "h-5 gap-[2.5px]"
        }`}
        aria-hidden="true"
      >
        {Array.from({ length: barCount }).map((_, idx) => (
          <span
            key={idx}
            ref={(el) => {
              barRefs.current[idx] = el;
              if (el && !el.style.transform) {
                el.style.transform = `scaleY(${MIN_BAR_SCALE})`;
                el.style.opacity = "0.35";
              }
            }}
            className={`h-full w-[2.5px] origin-center rounded-full transition-[background-color,transform] duration-75 will-change-transform ${barTone}`}
          />
        ))}
      </div>
    </div>
  );
});
