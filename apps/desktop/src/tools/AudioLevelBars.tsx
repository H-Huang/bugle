import { memo, useEffect, useRef } from "react";
import {
  getAudioLevel,
  subscribeAudioLevel,
  type AudioLevelChannel,
} from "../lib/audioLevelStore";

interface Props {
  channel: AudioLevelChannel;
  scales: readonly number[];
  gain: number;
  minRatio?: number;
  className?: string;
  barClassName: string;
  title?: string;
}

/**
 * GPU-composited audio level bars driven directly via DOM refs + `transform: scaleY(...)`.
 * Subscribes outside React state so 15Hz+ audio metering triggers zero React re-renders.
 */
export const AudioLevelBars = memo(function AudioLevelBars({
  channel,
  scales,
  gain,
  minRatio = 0.2,
  className = "flex h-3 items-end gap-[2px]",
  barClassName,
  title,
}: Props) {
  const barRefs = useRef<Array<HTMLSpanElement | null>>([]);

  useEffect(() => {
    const apply = (level: number) => {
      for (let i = 0; i < scales.length; i++) {
        const el = barRefs.current[i];
        if (!el) continue;
        const ratio = Math.max(
          minRatio,
          Math.min(1, level * gain * scales[i])
        );
        el.style.transform = `scaleY(${ratio.toFixed(3)})`;
      }
    };

    apply(getAudioLevel(channel));
    return subscribeAudioLevel(channel, apply);
  }, [channel, scales, gain, minRatio]);

  const resolvedBarClassName = /\bw-/.test(barClassName)
    ? barClassName
    : `w-[2px] rounded-full ${barClassName}`;
  const originClass = /\borigin-/.test(resolvedBarClassName)
    ? ""
    : "origin-bottom ";

  return (
    <div className={className} title={title}>
      {scales.map((_, i) => (
        <span
          key={i}
          ref={(el) => {
            barRefs.current[i] = el;
            if (el && !el.style.transform) {
              el.style.transform = `scaleY(${minRatio})`;
            }
          }}
          className={`h-full ${originClass}will-change-transform ${resolvedBarClassName}`}
        />
      ))}
    </div>
  );
});
