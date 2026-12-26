import { memo, useEffect, useState } from "react";
import { Send } from "lucide-react";

interface AutoSendRingProps {
  /** Normalized countdown progress in [0, 1], or null in armed-only mode. */
  progress?: number | null;
  /** Remaining seconds for timed countdown, or null in armed-only mode. */
  remainingSecs?: number | null;
  /**
   * Optional wall-clock countdown start (`Date.now()` ms) and duration.
   * When provided (and not `armedOnly`), `AutoSendRing` drives its own
   * 100 ms countdown timer internally so parent cards / `App` never re-render
   * on every tick.
   */
  startedAtMs?: number | null;
  totalMs?: number | null;
  /** True when SwitchOnly mode is armed (no passive timer). */
  armedOnly?: boolean;
  /** Diameter in pixels (default 28). */
  size?: number;
}

export const AutoSendRing = memo(function AutoSendRing({
  progress: controlledProgress = null,
  remainingSecs: controlledRemainingSecs = null,
  startedAtMs = null,
  totalMs = null,
  armedOnly = false,
  size = 28,
}: AutoSendRingProps) {
  const selfTimed =
    !armedOnly &&
    typeof startedAtMs === "number" &&
    typeof totalMs === "number" &&
    totalMs > 0;

  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  useEffect(() => {
    if (!selfTimed) return;
    setNowMs(Date.now());
    const id = window.setInterval(() => {
      setNowMs(Date.now());
    }, 100);
    return () => window.clearInterval(id);
  }, [selfTimed, startedAtMs, totalMs]);

  const progress = selfTimed
    ? Math.max(0, Math.min(1, (nowMs - (startedAtMs as number)) / (totalMs as number)))
    : controlledProgress;
  const remainingSecs = selfTimed
    ? Math.max(0, ((totalMs as number) - (nowMs - (startedAtMs as number))) / 1000)
    : controlledRemainingSecs;

  const strokeWidth = size >= 26 ? 2.5 : 2.25;
  const radius = (size - strokeWidth * 2) / 2;
  const circumference = 2 * Math.PI * radius;
  const clamped = Math.max(0, Math.min(1, progress ?? 0));
  const dashOffset = armedOnly ? 0 : circumference * (1 - clamped);
  const urgent = !armedOnly && remainingSecs !== null && remainingSecs <= 0.7;

  return (
    <span
      data-testid="auto-send-ring"
      aria-label={
        armedOnly
          ? "Armed to submit on switch"
          : `Auto-sending in ${(remainingSecs ?? 0).toFixed(1)} seconds`
      }
      className="relative inline-flex shrink-0 items-center justify-center"
      style={{ width: size, height: size }}
    >
      <svg
        width={size}
        height={size}
        viewBox={`0 0 ${size} ${size}`}
        className="-rotate-90"
      >
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="currentColor"
          strokeWidth={strokeWidth}
          className={armedOnly ? "text-emerald-950/90" : "text-sky-950/90"}
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="currentColor"
          strokeWidth={strokeWidth}
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={dashOffset}
          className={
            armedOnly
              ? "text-emerald-400/90"
              : urgent
                ? "text-amber-300 transition-[stroke-dashoffset] duration-100 ease-linear"
                : "text-sky-400 transition-[stroke-dashoffset] duration-100 ease-linear"
          }
        />
      </svg>
      <span className="pointer-events-none absolute inset-0 flex items-center justify-center">
        {armedOnly ? (
          <Send className="h-2.5 w-2.5 text-emerald-200" />
        ) : (
          <span
            className={`font-mono text-[8.5px] font-semibold leading-none tabular-nums ${
              urgent ? "text-amber-200" : "text-sky-100"
            }`}
          >
            {(remainingSecs ?? 0).toFixed(1)}
          </span>
        )}
      </span>
    </span>
  );
});
