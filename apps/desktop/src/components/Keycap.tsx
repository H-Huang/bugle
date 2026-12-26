import { Fragment, memo } from "react";
import { splitFormattedHotkey } from "../lib/platform";

interface KeycapProps {
  label: string;
  size?: "xs" | "sm" | "md";
  tone?: "neutral" | "amber" | "emerald" | "rose" | "sky" | "purple";
  className?: string;
  testId?: string;
}

const CAP_SIZE_CLASSES: Record<NonNullable<KeycapProps["size"]>, string> = {
  xs: "min-w-[16px] h-[18px] px-1 text-[11px] leading-none",
  sm: "min-w-[22px] h-[22px] px-1.5 text-[12.5px] leading-none",
  md: "min-w-[24px] h-[24px] px-1.5 text-[13px] leading-none",
};

const GAP_CLASSES: Record<NonNullable<KeycapProps["size"]>, string> = {
  xs: "gap-[2px]",
  sm: "gap-1",
  md: "gap-1",
};

const TONE_CLASSES: Record<NonNullable<KeycapProps["tone"]>, string> = {
  neutral:
    "border-white/35 bg-[#263046] text-white shadow-[0_1.5px_0_rgba(255,255,255,0.22)]",
  amber:
    "border-amber-300/65 bg-[#332710] text-amber-50 shadow-[0_1.5px_0_rgba(252,211,77,0.3)]",
  emerald:
    "border-emerald-300/60 bg-[#123325] text-emerald-50 shadow-[0_1.5px_0_rgba(110,231,183,0.28)]",
  rose:
    "border-rose-300/60 bg-[#381623] text-rose-50 shadow-[0_1.5px_0_rgba(253,164,175,0.28)]",
  sky:
    "border-sky-300/60 bg-[#132942] text-sky-50 shadow-[0_1.5px_0_rgba(125,211,252,0.28)]",
  purple:
    "border-purple-300/60 bg-[#2a1940] text-purple-50 shadow-[0_1.5px_0_rgba(216,180,254,0.28)]",
};

/**
 * High-contrast, system-UI-font individual physical keycaps.
 * Renders each key in a chord (e.g. [⌥] [⇧] [M]) as its own crisp keycap at font-medium
 * in SF Pro / Inter so macOS modifier glyphs (⌘, ⌥, ⇧) never blur or fill in.
 */
export const Keycap = memo(function Keycap({
  label,
  size = "sm",
  tone = "neutral",
  className = "",
  testId,
}: KeycapProps) {
  const tokens = splitFormattedHotkey(label);
  const isPlusJoined = label.includes("+");
  return (
    <span
      data-testid={testId}
      className={`inline-flex shrink-0 items-center ${GAP_CLASSES[size]} ${className}`}
    >
      {tokens.map((tok, i) => (
        <Fragment key={`${tok}-${i}`}>
          {i > 0 && isPlusJoined && (
            <span className="text-[10px] font-medium text-slate-400">+</span>
          )}
          <kbd
            className={`inline-flex items-center justify-center whitespace-nowrap rounded-[5px] border font-sans font-medium antialiased ${CAP_SIZE_CLASSES[size]} ${TONE_CLASSES[tone]}`}
          >
            {tok}
          </kbd>
        </Fragment>
      ))}
    </span>
  );
});
