import { createContext } from "react";
import type { CallInspectLens, CustomTranscriptAction } from "../types";

export type PresetInspectLens = Exclude<CallInspectLens, "custom">;

export interface RemoteSpeakerSummary {
  id: string;
  label: string;
  color?: number | null;
}

export interface WordFixTarget {
  sectionId: string;
  segmentIds: string[];
  speaker: "user" | "system";
  speakerId?: string | null;
  speakerLabel?: string | null;
  speakerColor?: number | null;
  timestamp?: string;
  excerpt: string;
  fullSegmentText: string;
  mode: "flag" | "fix";
}

export const CustomTranscriptActionsContext = createContext<{
  actions: CustomTranscriptAction[];
  onRun: (toolId: string, actionId: string, excerpt: string) => void;
}>({
  actions: [],
  onRun: () => {},
});

const REMOTE_SPEAKER_BADGES = [
  "bg-emerald-500/20 text-emerald-300 hover:bg-emerald-500/35",
  "bg-amber-500/20 text-amber-300 hover:bg-amber-500/35",
  "bg-violet-500/20 text-violet-300 hover:bg-violet-500/35",
  "bg-rose-500/20 text-rose-300 hover:bg-rose-500/35",
  "bg-cyan-500/20 text-cyan-300 hover:bg-cyan-500/35",
  "bg-orange-500/20 text-orange-300 hover:bg-orange-500/35",
] as const;

export function remoteBadgeClasses(colorIdx?: number | null): string {
  const idx =
    typeof colorIdx === "number" && Number.isFinite(colorIdx)
      ? Math.abs(Math.trunc(colorIdx)) % REMOTE_SPEAKER_BADGES.length
      : 0;
  return REMOTE_SPEAKER_BADGES[idx];
}

export function formatCountdown(totalSecs: number): string {
  const safe = Math.max(0, Math.floor(totalSecs));
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  if (hrs > 0) {
    return `${hrs}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}
