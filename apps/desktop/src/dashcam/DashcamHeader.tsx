import { memo, useCallback, useEffect, useRef, useState } from "react";
import { BRAND } from "../lib/brand";
import {
  Bookmark,
  Camera,
  Captions,
  ChevronDown,
  ChevronUp,
  Circle,
  Ghost,
  GripVertical,
  Inbox,
  Keyboard,
  Loader2,
  Mic,
  MicOff,
  Monitor,
  Pause,
  Play,
  Settings,
  Square,
} from "lucide-react";
import {
  getAudioLevel,
  subscribeAudioLevel,
} from "../lib/audioLevelStore";
import { isReadingAppName } from "../lib/hudSurface";
import { AudioLevelBars } from "../tools/AudioLevelBars";
import { Keycap } from "../components/Keycap";
import type {
  AlwaysOnVoiceStatus,
  AppSettings,
  DashcamStatus,
  ToolRouteState,
  VoiceState,
} from "../types";

const TRANSCRIPT_WAVE_SCALES = [0.55, 1.0, 0.75, 0.45] as const;
const VOICE_RAIL_WAVE_SCALES = [0.45, 0.85, 1.0, 0.75, 0.45] as const;
const VOICE_COMPACT_WAVE_SCALES = [0.55, 1.0, 0.65] as const;
const CONVERSATION_AUDIO_THRESHOLD = 0.015;
const CONVERSATION_HOLD_MS = 1200;

export interface DashcamHeaderProps {
  settings: AppSettings | null;
  dashcamStatus: DashcamStatus | null;
  alwaysOnVoice?: AlwaysOnVoiceStatus | null;
  callMicActive?: boolean;
  voiceState: VoiceState;
  dictateArmed: boolean;
  compact: boolean;
  compactHasBody?: boolean;
  focusedAppName?: string;
  focusedWindowRedacted?: boolean;
  showPreview: boolean;
  showSettings: boolean;
  shortcutBadgesVisible: boolean;
  attentionCount?: number;
  attentionTopPriority?: "blocked" | "urgent" | "ready" | "info" | null;
  onOpenAttention?: () => void;
  hotkeyLabels: {
    ptt: string;
    modeInput: string;
    modeAsk: string;
    modeCall: string;
    shortcutHints: string;
    captureAsk: string;
    toggleStealth: string;
    toggleVoiceMute: string;
    pauseDashcam: string;
    togglePreview: string;
    toggleSettings: string;
    toggleCompact: string;
  };
  onToggleDashcamPause: () => Promise<void>;
  onToggleAlwaysOnMute?: () => void;
  onReclaimVoiceMic?: () => void;
  onToggleVoice: () => void;
  onCompactPrimaryAction: () => void;
  onToggleShortcutHints: () => void;
  onTogglePreview: () => void;
  onToggleStealth: () => void;
  onToggleSettings: () => void;
  onToggleCompact: () => void;
}

export interface DashcamToolRailProps {
  dashcamStatus: DashcamStatus | null;
  toolRoute: ToolRouteState | null;
  alwaysOnVoice?: AlwaysOnVoiceStatus | null;
  callMicActive?: boolean;
  voiceState: VoiceState;
  dictateArmed: boolean;
  transcriptOpen: boolean;
  attentionOpen?: boolean;
  attentionCount?: number;
  attentionActiveWatches?: number;
  attentionTopPriority?: "blocked" | "urgent" | "ready" | "info" | null;
  callSpeechActive: boolean;
  shortcutBadgesVisible: boolean;
  hotkeyLabels: {
    ptt: string;
    modeInput: string;
    modeCall: string;
    toggleVoiceMute: string;
    toggleQueue?: string;
    saveClip: string;
  };
  saveMenuOpen?: boolean;
  onSaveMenuOpenChange?: (open: boolean) => void;
  onToggleDictateTool: () => void;
  onToggleAlwaysOnMute?: () => void;
  onReclaimVoiceMic?: () => void;
  onToggleTranscriptTool: () => void;
  onToggleAttentionTool?: () => void;
  onSaveRetroactiveClip: (lastMinutes: number) => Promise<void>;
  onStartDashcamSession: () => Promise<void>;
  onStopDashcamSession: () => Promise<void>;
}

function formatSessionElapsed(startedAtIso?: string | null): string {
  if (!startedAtIso) return "00:00";
  const startedMs = Date.parse(startedAtIso);
  if (Number.isNaN(startedMs)) return "00:00";
  const secs = Math.max(0, Math.floor((Date.now() - startedMs) / 1000));
  const mins = Math.floor(secs / 60);
  const rem = secs % 60;
  return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

function formatMb(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 MB";
  const mb = bytes / (1024 * 1024);
  return mb < 1
    ? `${Math.max(1, Math.round(bytes / 1024))} KB`
    : `${mb.toFixed(1)} MB`;
}

const PinnedSessionElapsedText = memo(function PinnedSessionElapsedText({
  startedAt,
}: {
  startedAt?: string | null;
}) {
  const [sessionElapsed, setSessionElapsed] = useState(() =>
    formatSessionElapsed(startedAt)
  );

  useEffect(() => {
    if (!startedAt) {
      setSessionElapsed("00:00");
      return;
    }
    const update = () => setSessionElapsed(formatSessionElapsed(startedAt));
    update();
    const id = window.setInterval(update, 1000);
    return () => window.clearInterval(id);
  }, [startedAt]);

  return <>{sessionElapsed}</>;
});

/**
 * Floating vertical rail of individual tool boxes positioned to the left of the main HUD box.
 */
export const DashcamToolRail = memo(function DashcamToolRail({
  dashcamStatus,
  toolRoute,
  alwaysOnVoice,
  callMicActive = false,
  voiceState,
  dictateArmed,
  transcriptOpen,
  attentionOpen = false,
  attentionCount = 0,
  attentionActiveWatches = 0,
  attentionTopPriority = null,
  callSpeechActive,
  shortcutBadgesVisible,
  hotkeyLabels,
  saveMenuOpen: controlledSaveMenuOpen,
  onSaveMenuOpenChange,
  onToggleDictateTool,
  onToggleAlwaysOnMute,
  onReclaimVoiceMic,
  onToggleTranscriptTool,
  onToggleAttentionTool,
  onSaveRetroactiveClip,
  onStartDashcamSession,
  onStopDashcamSession,
}: DashcamToolRailProps) {
  const [uncontrolledSaveMenuOpen, setUncontrolledSaveMenuOpen] = useState(false);
  const saveMenuOpen = controlledSaveMenuOpen ?? uncontrolledSaveMenuOpen;
  const onSaveMenuOpenChangeRef = useRef(onSaveMenuOpenChange);
  onSaveMenuOpenChangeRef.current = onSaveMenuOpenChange;
  const saveMenuOpenRef = useRef(saveMenuOpen);
  saveMenuOpenRef.current = saveMenuOpen;
  const setSaveMenuOpen = useCallback(
    (next: boolean | ((prev: boolean) => boolean)) => {
      const resolved =
        typeof next === "function" ? next(saveMenuOpenRef.current) : next;
      if (onSaveMenuOpenChangeRef.current) {
        onSaveMenuOpenChangeRef.current(resolved);
      } else {
        setUncontrolledSaveMenuOpen(resolved);
      }
    },
    []
  );
  const [savingClip, setSavingClip] = useState(false);
  const [callAudioHot, setCallAudioHot] = useState(false);
  const callAudioHotRef = useRef(false);
  const saveMenuRef = useRef<HTMLDivElement | null>(null);
  const callAudioHoldTimerRef = useRef<number | null>(null);

  const dashcamPaused = Boolean(dashcamStatus?.paused ?? false);
  const pinnedSessionActive = Boolean(dashcamStatus?.activeSessionId);
  const activeSessionStartedAt = dashcamStatus?.activeSessionStartedAt;

  useEffect(() => {
    const onLevel = (level: number) => {
      if (level >= CONVERSATION_AUDIO_THRESHOLD) {
        if (callAudioHoldTimerRef.current !== null) {
          window.clearTimeout(callAudioHoldTimerRef.current);
          callAudioHoldTimerRef.current = null;
        }
        if (!callAudioHotRef.current) {
          callAudioHotRef.current = true;
          setCallAudioHot(true);
        }
      } else if (callAudioHotRef.current && callAudioHoldTimerRef.current === null) {
        callAudioHoldTimerRef.current = window.setTimeout(() => {
          callAudioHoldTimerRef.current = null;
          callAudioHotRef.current = false;
          setCallAudioHot(false);
        }, CONVERSATION_HOLD_MS);
      }
    };
    if (getAudioLevel("call") >= CONVERSATION_AUDIO_THRESHOLD) {
      callAudioHotRef.current = true;
      setCallAudioHot(true);
    }
    const unsub = subscribeAudioLevel("call", onLevel);
    return () => {
      unsub();
      if (callAudioHoldTimerRef.current !== null) {
        window.clearTimeout(callAudioHoldTimerRef.current);
        callAudioHoldTimerRef.current = null;
      }
    };
  }, []);

  const conversationActive = !dashcamPaused && (callSpeechActive || callAudioHot);

  useEffect(() => {
    if (!saveMenuOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (
        saveMenuRef.current &&
        !saveMenuRef.current.contains(e.target as Node)
      ) {
        setSaveMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        setSaveMenuOpen(false);
      }
    };
    document.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown, true);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown, true);
    };
  }, [saveMenuOpen, setSaveMenuOpen]);

  const handleClipMinutes = async (mins: number) => {
    if (savingClip) return;
    setSavingClip(true);
    setSaveMenuOpen(false);
    try {
      await onSaveRetroactiveClip(mins);
    } finally {
      setSavingClip(false);
    }
  };

  const handleSessionToggle = async () => {
    if (savingClip) return;
    setSavingClip(true);
    setSaveMenuOpen(false);
    try {
      if (pinnedSessionActive) {
        await onStopDashcamSession();
      } else {
        await onStartDashcamSession();
      }
    } finally {
      setSavingClip(false);
    }
  };

  const utilityTileBase =
    "relative flex w-full flex-col items-center justify-center gap-0.5 rounded-xl border px-1 py-1.5 text-[8.5px] font-medium leading-tight shadow-md transition";

  return (
    <div
      role="toolbar"
      aria-label="Dashcam tool dock"
      aria-orientation="vertical"
      className="relative z-40 flex w-[60px] shrink-0 flex-col gap-1.5 py-0.5"
    >
      {/* Primary Mic Status & Mute Switch — unmistakable Live / Mic On / Paused / Muted indicator */}
      {(() => {
        const alwaysOn = Boolean(alwaysOnVoice?.enabled);
        const alwaysOnMuted = alwaysOn && Boolean(alwaysOnVoice?.muted);
        const alwaysOnArmed = alwaysOn && Boolean(alwaysOnVoice?.armed) && !alwaysOnMuted;
        const listening =
          voiceState === "listening" || (alwaysOn && Boolean(alwaysOnVoice?.active));
        const manualRecordingWhileMuted = alwaysOnMuted && voiceState === "listening";
        const pausedForTranscriptMic =
          alwaysOn &&
          !alwaysOnMuted &&
          !listening &&
          (Boolean(callMicActive) ||
            Boolean(alwaysOnVoice?.reason?.toLowerCase().includes("transcript mic")));
        const alwaysOnPaused =
          alwaysOn &&
          !alwaysOnMuted &&
          !listening &&
          !alwaysOnArmed &&
          (pausedForTranscriptMic ||
            Boolean(alwaysOnVoice?.reason?.startsWith("Paused")));
        const canReclaimMic = pausedForTranscriptMic && Boolean(onReclaimVoiceMic);
        const useMuteToggle =
          alwaysOn &&
          Boolean(onToggleAlwaysOnMute) &&
          !manualRecordingWhileMuted &&
          !canReclaimMic;
        const micState = listening
          ? "listening"
          : voiceState === "transcribing"
            ? "transcribing"
            : alwaysOnMuted
              ? "muted"
              : alwaysOnPaused
                ? "paused"
                : alwaysOn
                  ? "unmuted"
                  : "idle";
        const handleVoiceTileClick = () => {
          if (canReclaimMic && onReclaimVoiceMic) {
            onReclaimVoiceMic();
          } else if (useMuteToggle && onToggleAlwaysOnMute) {
            onToggleAlwaysOnMute();
          } else {
            onToggleDictateTool();
          }
        };
        const ariaLabel = canReclaimMic
          ? `Reclaim mic for Voice Type (${hotkeyLabels.ptt})`
          : useMuteToggle
            ? alwaysOnMuted
              ? `Unmute Voice Type (${hotkeyLabels.ptt})`
              : `Mute Voice Type (${hotkeyLabels.ptt})`
            : listening
              ? `Stop Voice Type (${hotkeyLabels.ptt})`
              : `Voice Type tool (${hotkeyLabels.ptt})`;
        const title = manualRecordingWhileMuted
          ? `Manual Voice Type active while Always-On is muted (click or tap ${hotkeyLabels.ptt} to stop)`
          : canReclaimMic
            ? `${alwaysOnVoice?.reason ?? "Paused · Transcript mic active"} · Click or press ${hotkeyLabels.ptt} to reclaim mic for Voice Type`
            : useMuteToggle
              ? alwaysOnMuted
                ? `Mic muted (closed) · Click or press ${hotkeyLabels.ptt} to unmute`
                : listening
                  ? `Listening — click or press ${hotkeyLabels.ptt} to mute & close mic`
                  : alwaysOnPaused
                    ? `${alwaysOnVoice?.reason ?? "Paused"} · Click or press ${hotkeyLabels.ptt} to mute (closes mic)`
                    : `Mic unmuted (${alwaysOnVoice?.reason ?? "ready"}) · Click or press ${hotkeyLabels.ptt} to mute (closes mic)`
              : listening
                ? `Voice Type active — typing into focused app (click or tap ${hotkeyLabels.ptt} to stop)`
                : voiceState === "transcribing"
                  ? "Finalizing Voice Type..."
                  : `Start Voice Type — stream your voice straight into the focused input (${hotkeyLabels.ptt} · ${toolRoute?.reason ?? "ready"})`;
        const tileStyle = listening
          ? "border-rose-400/80 bg-gradient-to-b from-rose-500/25 to-[#251019]/[0.97] text-rose-50 shadow-[0_0_16px_rgba(244,63,94,0.3)]"
          : voiceState === "transcribing"
            ? "border-amber-400/50 bg-[#1f180c]/[0.96] text-amber-100"
            : alwaysOnMuted
              ? "border-rose-400/30 bg-[#171015]/[0.95] text-rose-200/80 hover:border-emerald-400/45 hover:text-emerald-200"
              : alwaysOnPaused
                ? "border-amber-400/60 bg-gradient-to-b from-amber-500/20 to-[#1f170b]/[0.97] text-amber-100 shadow-[0_0_12px_rgba(245,158,11,0.2)] hover:border-emerald-400/55 hover:text-emerald-100"
                : alwaysOnArmed
                  ? "border-emerald-400/65 bg-gradient-to-b from-emerald-500/20 to-[#0c1d17]/[0.97] text-emerald-50 shadow-[0_0_12px_rgba(16,185,129,0.22)] hover:border-rose-400/50 hover:text-rose-100"
                  : alwaysOn
                    ? "border-emerald-400/30 bg-[#0c1715]/[0.94] text-emerald-100/85 hover:border-rose-400/45 hover:text-rose-100"
                    : dictateArmed
                      ? "border-amber-400/35 bg-[#18140c]/[0.95] text-amber-100/90 hover:border-rose-400/45 hover:text-rose-100"
                      : "border-white/12 bg-[#0c0f16]/[0.95] text-slate-400 hover:border-rose-400/40 hover:text-rose-100";
        return (
          <button
            type="button"
            data-testid="rail-voice-type-btn"
            data-mic-state={micState}
            onMouseDown={(e) => e.preventDefault()}
            onClick={handleVoiceTileClick}
            disabled={voiceState === "transcribing"}
            aria-pressed={alwaysOn ? !alwaysOnMuted && !alwaysOnPaused : listening}
            aria-label={ariaLabel}
            title={title}
            className={`relative flex w-full flex-col items-center justify-center gap-0.5 rounded-xl border px-1 py-2.5 text-[9px] font-medium leading-tight shadow-lg transition disabled:opacity-60 ${tileStyle}`}
          >
            {listening ? (
              <>
                <AudioLevelBars
                  channel="voice"
                  scales={VOICE_RAIL_WAVE_SCALES}
                  gain={6.5}
                  minRatio={0.28}
                  className="flex h-4 items-center gap-[2px]"
                  barClassName="w-[2.5px] origin-center rounded-full bg-rose-300 transition-transform duration-75"
                  title="Live microphone input"
                />
                <span className="mt-0.5 text-[8.5px] font-semibold tracking-tight text-rose-50">
                  Listening
                </span>
                <span className="rounded-full bg-rose-500/30 px-1.5 py-[1px] text-[7px] font-bold uppercase tracking-wider text-rose-200">
                  Live
                </span>
                <span className="pointer-events-none absolute right-1.5 top-1.5 flex h-2 w-2">
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-rose-400 opacity-75" />
                  <span className="relative inline-flex h-2 w-2 rounded-full bg-rose-400 shadow-[0_0_6px_#fb7185]" />
                </span>
              </>
            ) : voiceState === "transcribing" ? (
              <>
                <Loader2 className="h-4 w-4 shrink-0 animate-spin text-amber-300" />
                <span className="mt-0.5 text-[8.5px] font-semibold tracking-tight">
                  Finish
                </span>
              </>
            ) : alwaysOnMuted ? (
              <>
                <MicOff className="h-4 w-4 shrink-0 text-rose-300/80" />
                <span className="mt-0.5 text-[8.5px] font-semibold tracking-tight">
                  Muted
                </span>
              </>
            ) : alwaysOnPaused ? (
              <>
                <MicOff className="h-4 w-4 shrink-0 text-amber-300" />
                <span className="mt-0.5 text-[8.5px] font-semibold tracking-tight text-amber-100">
                  Paused
                </span>
                <span className="pointer-events-none absolute right-1.5 top-1.5 h-2 w-2 rounded-full bg-amber-400 shadow-[0_0_8px_#fbbf24]" />
              </>
            ) : alwaysOn ? (
              <>
                <Mic
                  className={`h-4 w-4 shrink-0 ${
                    alwaysOnArmed ? "text-emerald-300" : "text-emerald-300/75"
                  }`}
                />
                <span className="mt-0.5 text-[8.5px] font-semibold tracking-tight text-emerald-50">
                  Mic On
                </span>
                {alwaysOnArmed && (
                  <span className="pointer-events-none absolute right-1.5 top-1.5 h-2 w-2 rounded-full bg-emerald-400 shadow-[0_0_8px_#34d399]" />
                )}
              </>
            ) : (
              <>
                <Mic className="h-4 w-4 shrink-0" />
                <span className="mt-0.5 text-[8.5px] tracking-tight">
                  Voice Type
                </span>
              </>
            )}
            {shortcutBadgesVisible && (
              <Keycap
                label={hotkeyLabels.ptt}
                size="xs"
                tone="rose"
                className="mt-0.5"
              />
            )}
          </button>
        );
      })()}

      <div className="mx-auto my-0.5 h-px w-6 bg-white/10" aria-hidden="true" />

      {/* Secondary Utility: Live Transcript Drawer */}
      <button
        type="button"
        data-testid="rail-transcript-btn"
        onMouseDown={(e) => e.preventDefault()}
        onClick={onToggleTranscriptTool}
        aria-pressed={transcriptOpen}
        aria-label={`Transcript tool (${hotkeyLabels.modeCall})`}
        title={
          conversationActive
            ? `Active conversation audio detected — click to ${transcriptOpen ? "hide" : "show"} live transcript (${hotkeyLabels.modeCall})`
            : transcriptOpen
              ? `Hide live transcript drawer (${hotkeyLabels.modeCall})`
              : `Show live transcript drawer (${hotkeyLabels.modeCall})`
        }
        className={`${utilityTileBase} ${
          transcriptOpen
            ? "border-emerald-400/45 bg-[#0c1d16]/[0.96] text-emerald-100 shadow-emerald-950/30"
            : conversationActive
              ? "border-emerald-400/35 bg-[#0c1814]/[0.95] text-emerald-200 hover:border-emerald-400/50 hover:text-emerald-100"
              : "border-white/8 bg-[#0c0f16]/[0.85] text-slate-500 hover:border-emerald-400/30 hover:text-emerald-100"
        }`}
      >
        {conversationActive ? (
          <AudioLevelBars
            channel="call"
            scales={TRANSCRIPT_WAVE_SCALES}
            gain={6.0}
            minRatio={0.28}
            className="flex h-3.5 items-center gap-[2px]"
            barClassName="w-[2px] origin-center rounded-full bg-emerald-300 transition-transform duration-100"
            title="Live conversation audio"
          />
        ) : (
          <Captions className="h-3.5 w-3.5 shrink-0" />
        )}
        <span className="text-[8px] tracking-tight">Transcript</span>
        {shortcutBadgesVisible && (
          <Keycap
            label={hotkeyLabels.modeCall}
            size="xs"
            tone="emerald"
            className="mt-0.5"
          />
        )}
      </button>

      {/* Secondary Utility: Universal Attention Queue Backlog */}
      {onToggleAttentionTool && (
        <button
          type="button"
          data-testid="rail-attention-queue-btn"
          onMouseDown={(e) => e.preventDefault()}
          onClick={onToggleAttentionTool}
          aria-pressed={attentionOpen}
          aria-label={
            attentionCount > 0
              ? `Attention Queue (${attentionCount} pending)`
              : "Attention Queue"
          }
          title={
            attentionCount > 0
              ? `${attentionCount} item${attentionCount === 1 ? "" : "s"} waiting — click to ${attentionOpen ? "hide" : "open"} Attention Queue${hotkeyLabels.toggleQueue ? ` (${hotkeyLabels.toggleQueue})` : ""}`
              : attentionActiveWatches > 0
                ? `Watching ${attentionActiveWatches} background thread${attentionActiveWatches === 1 ? "" : "s"} — click to open Attention Queue${hotkeyLabels.toggleQueue ? ` (${hotkeyLabels.toggleQueue})` : ""}`
                : attentionOpen
                  ? `Hide Attention Queue backlog${hotkeyLabels.toggleQueue ? ` (${hotkeyLabels.toggleQueue})` : ""}`
                  : `Open Attention Queue backlog${hotkeyLabels.toggleQueue ? ` (${hotkeyLabels.toggleQueue})` : ""}`
          }
          className={`${utilityTileBase} ${
            attentionOpen
              ? attentionTopPriority === "blocked"
                ? "border-amber-400/55 bg-[#20180c]/[0.96] text-amber-100 shadow-amber-950/30"
                : attentionTopPriority === "urgent"
                  ? "border-rose-400/55 bg-[#201016]/[0.96] text-rose-100 shadow-rose-950/30"
                  : "border-amber-400/45 bg-[#1b160d]/[0.96] text-amber-100 shadow-amber-950/25"
              : attentionCount > 0
                ? attentionTopPriority === "blocked"
                  ? "border-amber-400/45 bg-[#1d160b]/[0.95] text-amber-200 hover:border-amber-400/65 hover:text-amber-100"
                  : attentionTopPriority === "urgent"
                    ? "border-rose-400/45 bg-[#1d1015]/[0.95] text-rose-200 hover:border-rose-400/65 hover:text-rose-100"
                    : "border-emerald-400/35 bg-[#0c1814]/[0.95] text-emerald-200 hover:border-emerald-400/55 hover:text-emerald-100"
                : "border-white/8 bg-[#0c0f16]/[0.85] text-slate-500 hover:border-amber-400/35 hover:text-amber-100"
          }`}
        >
          <Inbox className="h-3.5 w-3.5 shrink-0" />
          <span className="text-[8px] tracking-tight">Queue</span>
          {shortcutBadgesVisible && hotkeyLabels.toggleQueue && (
            <Keycap
              label={hotkeyLabels.toggleQueue}
              size="xs"
              tone={attentionOpen || attentionCount > 0 ? "amber" : "neutral"}
              className="mt-0.5"
            />
          )}
          {attentionCount > 0 ? (
            <span
              data-testid="rail-attention-count-badge"
              className={`pointer-events-none absolute -right-1 -top-1 flex h-4 min-w-[16px] items-center justify-center rounded-full px-1 text-[9px] font-bold tabular-nums shadow ${
                attentionTopPriority === "blocked"
                  ? "bg-amber-400 text-zinc-950"
                  : attentionTopPriority === "urgent"
                    ? "bg-rose-400 text-zinc-950"
                    : "bg-emerald-400 text-zinc-950"
              }`}
            >
              {attentionCount > 99 ? "99+" : attentionCount}
            </span>
          ) : attentionActiveWatches > 0 ? (
            <span
              data-testid="rail-attention-watch-dot"
              className="pointer-events-none absolute right-1.5 top-1.5 h-1.5 w-1.5 rounded-full bg-emerald-400 shadow-[0_0_6px_#34d399]"
            />
          ) : null}
        </button>
      )}

      {/* Secondary Utility: Save Clip / Pin Session */}
      <div ref={saveMenuRef} className="relative">
        <button
          type="button"
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => setSaveMenuOpen((v) => !v)}
          aria-expanded={saveMenuOpen}
          aria-label="Save Dashcam clip or session"
          title={`Save retroactive clip (last 5m/15m/30m) or Start/Stop a pinned session (${hotkeyLabels.saveClip})`}
          className={`${utilityTileBase} ${
            pinnedSessionActive
              ? "border-rose-400/45 bg-[#201016]/[0.96] text-rose-100 shadow-rose-950/30"
              : saveMenuOpen
                ? "border-sky-400/45 bg-[#0e1a28]/[0.96] text-sky-100"
                : "border-white/8 bg-[#0c0f16]/[0.85] text-slate-500 hover:border-sky-400/30 hover:text-sky-100"
          }`}
        >
          {savingClip ? (
            <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
          ) : pinnedSessionActive ? (
            <Square className="h-3 w-3 shrink-0 fill-rose-300 text-rose-300" />
          ) : (
            <Bookmark className="h-3.5 w-3.5 shrink-0" />
          )}
          <span className="max-w-full truncate font-mono text-[8px]">
            {pinnedSessionActive ? (
              <PinnedSessionElapsedText startedAt={activeSessionStartedAt} />
            ) : (
              "Save"
            )}
          </span>
          {shortcutBadgesVisible && (
            <Keycap
              label={hotkeyLabels.saveClip}
              size="xs"
              tone="sky"
              className="mt-0.5"
            />
          )}
        </button>

        {saveMenuOpen && (
          <div
            data-testid="dashcam-save-popover"
            className="absolute left-full top-0 z-50 ml-1.5 w-52 rounded-xl border border-white/15 bg-[#121722] p-1.5 text-[11px] shadow-2xl"
          >
            <div className="px-2 py-1 text-[9.5px] font-semibold uppercase tracking-wider text-slate-400">
              Retroactive Dashcam Save
            </div>
            {[5, 15, 30].map((mins) => (
              <button
                key={mins}
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => void handleClipMinutes(mins)}
                className="flex w-full items-center justify-between rounded-lg px-2 py-1.5 text-left text-slate-200 transition hover:bg-sky-500/20 hover:text-white"
              >
                <span>Save last {mins} min</span>
                <span className="font-mono text-[9.5px] text-slate-400">
                  {mins}m
                </span>
              </button>
            ))}

            <div className="my-1 border-t border-white/10" />

            <div className="px-2 py-1 text-[9.5px] font-semibold uppercase tracking-wider text-slate-400">
              Explicit Session
            </div>
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => void handleSessionToggle()}
              className={`flex w-full items-center justify-between rounded-lg px-2 py-1.5 text-left font-medium transition ${
                pinnedSessionActive
                  ? "bg-rose-500/20 text-rose-100 hover:bg-rose-500/30"
                  : "text-emerald-200 hover:bg-emerald-500/20 hover:text-emerald-50"
              }`}
            >
              <span className="inline-flex items-center gap-1.5">
                {pinnedSessionActive ? (
                  <Square className="h-3 w-3 fill-current" />
                ) : (
                  <Circle className="h-3 w-3 fill-emerald-400 text-emerald-400" />
                )}
                <span>
                  {pinnedSessionActive
                    ? "Stop & Save Session"
                    : "Start Session"}
                </span>
              </span>
              {pinnedSessionActive && (
                <span className="font-mono text-[10px]">
                  <PinnedSessionElapsedText startedAt={activeSessionStartedAt} />
                </span>
              )}
            </button>

            {dashcamStatus && (
              <div className="mt-1.5 border-t border-white/10 px-2 pt-1.5 text-[9.5px] text-slate-400">
                Ring: {dashcamStatus.snapshotCount} snaps ·{" "}
                {dashcamStatus.transcriptCount} lines ·{" "}
                {formatMb(dashcamStatus.diskBytes)}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
});

/**
 * Slim, uncluttered top bar inside the main HUD box: Dashcam live/pause pill, wide drag handle,
 * Ghost (Stealth) mode toggle, and utility icons.
 */
export const DashcamHeader = memo(function DashcamHeader({
  settings,
  dashcamStatus,
  alwaysOnVoice,
  callMicActive = false,
  voiceState,
  dictateArmed,
  compact,
  compactHasBody = false,
  focusedAppName,
  focusedWindowRedacted = false,
  showPreview,
  showSettings,
  shortcutBadgesVisible,
  attentionCount = 0,
  attentionTopPriority = null,
  onOpenAttention,
  hotkeyLabels,
  onToggleDashcamPause,
  onToggleAlwaysOnMute,
  onReclaimVoiceMic,
  onToggleVoice,
  onCompactPrimaryAction,
  onToggleShortcutHints,
  onTogglePreview,
  onToggleStealth,
  onToggleSettings,
  onToggleCompact,
}: DashcamHeaderProps) {
  const [pausingDashcam, setPausingDashcam] = useState(false);

  const dashcamPaused = Boolean(
    dashcamStatus?.paused ?? settings?.dashcam?.paused ?? false
  );
  const dashcamEnabled = Boolean(
    dashcamStatus?.enabled ?? settings?.dashcam?.enabled ?? true
  );
  const pinnedSessionActive = Boolean(dashcamStatus?.activeSessionId);
  const activeSessionStartedAt = dashcamStatus?.activeSessionStartedAt;

  const handlePauseClick = async () => {
    if (pausingDashcam) return;
    setPausingDashcam(true);
    try {
      await onToggleDashcamPause();
    } finally {
      setPausingDashcam(false);
    }
  };

  const stealthOn = Boolean(settings?.excludeFromCapture);
  const compactPausedForTranscriptMic =
    Boolean(alwaysOnVoice?.enabled) &&
    !alwaysOnVoice?.muted &&
    voiceState !== "listening" &&
    !alwaysOnVoice?.active &&
    (Boolean(callMicActive) ||
      Boolean(alwaysOnVoice?.reason?.toLowerCase().includes("transcript mic")));
  const compactAlwaysOnPaused =
    Boolean(alwaysOnVoice?.enabled) &&
    !alwaysOnVoice?.muted &&
    !alwaysOnVoice?.armed &&
    voiceState !== "listening" &&
    !alwaysOnVoice?.active &&
    (compactPausedForTranscriptMic ||
      Boolean(alwaysOnVoice?.reason?.startsWith("Paused")));
  const compactDotClass = focusedWindowRedacted
    ? "bg-amber-400"
    : voiceState === "listening" || Boolean(alwaysOnVoice?.active)
      ? "bg-rose-400 animate-pulse"
      : compactAlwaysOnPaused
        ? "bg-amber-400"
        : alwaysOnVoice?.enabled && alwaysOnVoice.armed && !alwaysOnVoice.muted
          ? "bg-emerald-400"
          : dictateArmed
            ? "bg-amber-400/90"
            : "bg-sky-400/80";

  return (
    <div
      data-tauri-drag-region="deep"
      className={`relative z-30 flex min-w-0 items-center ${
        compact
          ? `cursor-grab active:cursor-grabbing gap-1 px-1.5 ${
              compactHasBody ? "h-8 shrink-0" : "flex-1"
            }`
          : "shrink-0 gap-1 border-b border-white/10 px-2 py-1.5"
      }`}
    >
      {/* Drag Handle */}
      <div
        data-tauri-drag-region="deep"
        className="flex shrink-0 cursor-grab items-center py-0.5 active:cursor-grabbing"
        title={`Drag to move ${BRAND.name}`}
      >
        <GripVertical
          className={`pointer-events-none text-slate-600 ${
            compact ? "h-3 w-3" : "h-3.5 w-3.5"
          }`}
        />
      </div>

      {/* 1-Click Privacy Pause / Resume (no distracting green Live light) */}
      <button
        type="button"
        onMouseDown={(e) => e.preventDefault()}
        onClick={() => void handlePauseClick()}
        disabled={pausingDashcam}
        aria-label={dashcamPaused ? "Resume Dashcam" : "Pause Dashcam"}
        title={
          dashcamPaused
            ? `Dashcam paused — click or press ${hotkeyLabels.pauseDashcam} to resume rolling screen & audio memory`
            : pinnedSessionActive
              ? `Pinned session recording — click or press ${hotkeyLabels.pauseDashcam} to pause Dashcam`
              : `Pause Dashcam rolling screen & audio memory (${dashcamStatus?.retentionHours ?? 4}h history · ${hotkeyLabels.pauseDashcam})`
        }
        className={`relative inline-flex shrink-0 items-center justify-center gap-1 border transition disabled:opacity-60 ${
          dashcamPaused || !dashcamEnabled
            ? compact
              ? "h-[22px] w-[22px] rounded-md border-amber-400/35 bg-amber-500/15 text-amber-100 hover:bg-amber-500/25"
              : "h-6 rounded-lg border-amber-400/35 bg-amber-500/15 px-1.5 text-[10.5px] font-semibold text-amber-100 hover:bg-amber-500/25"
            : pinnedSessionActive
              ? compact
                ? "h-[22px] rounded-md border-rose-400/45 bg-rose-500/20 px-1.5 text-[9.5px] font-semibold text-rose-100 hover:bg-rose-500/30"
                : "h-6 rounded-lg border-rose-400/45 bg-rose-500/20 px-1.5 text-[10.5px] font-semibold text-rose-100 hover:bg-rose-500/30"
              : compact
                ? "h-[22px] w-[22px] rounded-md border-transparent text-slate-400 hover:bg-white/8 hover:text-slate-200"
                : "h-6 w-6 rounded-lg border-transparent text-slate-400 hover:bg-white/8 hover:text-slate-200"
        }`}
      >
        {dashcamPaused || !dashcamEnabled ? (
          <>
            <Play
              className={`${compact ? "h-3 w-3" : "h-2.5 w-2.5"} shrink-0 fill-current opacity-85`}
            />
            {!compact && <span>Paused</span>}
          </>
        ) : pinnedSessionActive ? (
          <>
            <span className="font-mono">
              <PinnedSessionElapsedText startedAt={activeSessionStartedAt} />
            </span>
            <Pause className="h-2.5 w-2.5 shrink-0 opacity-80" />
          </>
        ) : (
          <Pause className={`${compact ? "h-3 w-3" : "h-3.5 w-3.5"} shrink-0`} />
        )}
      </button>

      {/* Wide Center Drag Spacer (shows compact focused-app indicator when collapsed) */}
      <div
        data-tauri-drag-region="deep"
        className={`flex flex-1 items-center gap-1.5 self-stretch cursor-grab active:cursor-grabbing ${
          compact ? "min-w-0 overflow-hidden px-0.5" : "min-w-[6px]"
        }`}
        title={
          compact && focusedAppName
            ? `${focusedWindowRedacted ? "Private" : dictateArmed ? "Typing into" : "Focused"} · ${focusedAppName} (drag to move)`
            : `Drag to move ${BRAND.name}`
        }
      >
        {compact && (
          <div
            data-testid="compact-app-indicator"
            className="pointer-events-none flex min-w-0 items-center gap-1.5"
          >
            <span
              className={`h-1.5 w-1.5 shrink-0 rounded-full ${compactDotClass}`}
            />
            <span className="truncate text-[10.5px] font-medium text-slate-200">
              {focusedWindowRedacted
                ? "Private"
                : focusedAppName || "HUD"}
            </span>
          </div>
        )}
      </div>

      {/* Compact Mode Quick Controls */}
      {compact && (
        <div className="flex shrink-0 items-center gap-0.5">
          {attentionCount > 0 && onOpenAttention && (
            <button
              type="button"
              data-testid="compact-attention-badge"
              onMouseDown={(e) => e.preventDefault()}
              onClick={onOpenAttention}
              aria-label={`${attentionCount} item${attentionCount === 1 ? "" : "s"} need attention`}
              title="Open Attention Queue"
              className={`inline-flex h-[22px] shrink-0 items-center gap-1 rounded-md border px-1.5 text-[10px] font-semibold transition ${
                attentionTopPriority === "blocked"
                  ? "border-amber-400/45 bg-amber-500/20 text-amber-100 hover:bg-amber-500/30"
                  : attentionTopPriority === "urgent"
                    ? "border-rose-400/45 bg-rose-500/20 text-rose-100 hover:bg-rose-500/30"
                    : "border-emerald-400/40 bg-emerald-500/20 text-emerald-100 hover:bg-emerald-500/30"
              }`}
            >
              <span className="h-1.5 w-1.5 rounded-full bg-current" />
              <span className="tabular-nums">{attentionCount}</span>
              <span>
                {attentionTopPriority === "blocked"
                  ? "blocked"
                  : attentionTopPriority === "urgent"
                    ? "urgent"
                    : "ready"}
              </span>
            </button>
          )}
          {alwaysOnVoice?.enabled && onToggleAlwaysOnMute ? (
            (() => {
              const compactListening =
                voiceState === "listening" || Boolean(alwaysOnVoice.active);
              const compactManualWhileMuted =
                alwaysOnVoice.muted && voiceState === "listening";
              const compactCanReclaim =
                compactPausedForTranscriptMic && Boolean(onReclaimVoiceMic);
              return (
                <button
                  type="button"
                  data-testid="compact-always-on-mute-btn"
                  data-mic-state={
                    compactListening
                      ? "listening"
                      : alwaysOnVoice.muted
                        ? "muted"
                        : compactAlwaysOnPaused
                          ? "paused"
                          : "unmuted"
                  }
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={
                    compactManualWhileMuted
                      ? onToggleVoice
                      : compactCanReclaim && onReclaimVoiceMic
                        ? onReclaimVoiceMic
                        : onToggleAlwaysOnMute
                  }
                  aria-pressed={!alwaysOnVoice.muted && !compactAlwaysOnPaused}
                  aria-label={
                    compactManualWhileMuted
                      ? "Stop recording"
                      : compactCanReclaim
                        ? "Reclaim mic for Voice Type"
                        : alwaysOnVoice.muted
                          ? "Unmute Always-On Voice"
                          : "Mute Always-On Voice"
                  }
                  title={
                    compactManualWhileMuted
                      ? `Stop manual dictation (${hotkeyLabels.ptt})`
                      : compactCanReclaim
                        ? `${alwaysOnVoice.reason} · Click or press ${hotkeyLabels.ptt} to reclaim mic for Voice Type`
                        : `${alwaysOnVoice.reason} · Click or press ${hotkeyLabels.ptt} to ${alwaysOnVoice.muted ? "unmute Always-On Voice" : "mute Always-On Voice (closes mic)"}`
                  }
                  className={`relative inline-flex h-[22px] w-[22px] shrink-0 items-center justify-center rounded-md border transition ${
                    compactListening
                      ? "border-rose-400/70 bg-rose-500/25 text-rose-100 shadow-[0_0_8px_rgba(244,63,94,0.3)]"
                      : alwaysOnVoice.muted
                        ? "border-rose-400/25 bg-rose-500/10 text-rose-300/80 hover:border-emerald-400/35 hover:text-emerald-200"
                        : compactAlwaysOnPaused
                          ? "border-amber-400/55 bg-amber-500/20 text-amber-200 hover:border-emerald-400/45 hover:text-emerald-200"
                          : alwaysOnVoice.armed
                            ? "border-emerald-400/50 bg-emerald-500/20 text-emerald-200 hover:border-rose-400/35 hover:text-rose-200"
                            : "border-emerald-400/25 bg-emerald-500/10 text-emerald-200/80 hover:border-rose-400/35 hover:text-rose-200"
                  }`}
                >
                  {compactListening ? (
                    <AudioLevelBars
                      channel="voice"
                      scales={VOICE_COMPACT_WAVE_SCALES}
                      gain={6.5}
                      minRatio={0.3}
                      className="flex h-3 items-center gap-[1.5px]"
                      barClassName="w-[2px] origin-center rounded-full bg-rose-200 transition-transform duration-75"
                      title="Live microphone input"
                    />
                  ) : alwaysOnVoice.muted || compactAlwaysOnPaused ? (
                    <MicOff className="h-3 w-3 shrink-0" />
                  ) : (
                    <Mic className="h-3 w-3 shrink-0" />
                  )}
                  {!alwaysOnVoice.muted &&
                    (compactListening || alwaysOnVoice.armed || compactAlwaysOnPaused) && (
                      <span
                        className={`pointer-events-none absolute right-[2px] top-[2px] h-1.5 w-1.5 rounded-full ${
                          compactListening
                            ? "bg-rose-400 animate-pulse"
                            : compactAlwaysOnPaused
                              ? "bg-amber-400 shadow-[0_0_5px_#fbbf24]"
                              : "bg-emerald-400 shadow-[0_0_5px_#34d399]"
                        }`}
                      />
                    )}
                </button>
              );
            })()
          ) : (
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={onToggleVoice}
              aria-label={voiceState === "listening" ? "Stop recording" : "Speak"}
              title={
                voiceState === "listening"
                  ? `Stop recording (${hotkeyLabels.ptt})`
                  : `Speak (${hotkeyLabels.ptt})`
              }
              className={`relative inline-flex h-[22px] w-[22px] shrink-0 items-center justify-center rounded-md border transition ${
                voiceState === "listening"
                  ? "border-rose-400/50 bg-rose-500/25 text-rose-100"
                  : "border-white/10 bg-white/5 text-slate-200 hover:bg-white/10"
              }`}
            >
              {voiceState === "listening" ? (
                <MicOff className="h-3 w-3 shrink-0" />
              ) : (
                <Mic className="h-3 w-3 shrink-0" />
              )}
            </button>
          )}
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={onCompactPrimaryAction}
            aria-label={
              isReadingAppName(focusedAppName)
                ? "What am I looking at on this page?"
                : "Ask Screen"
            }
            title={
              isReadingAppName(focusedAppName)
                ? `What am I looking at on this page? (${hotkeyLabels.captureAsk})`
                : `Ask Screen (${hotkeyLabels.captureAsk})`
            }
            className="relative inline-flex h-[22px] w-[22px] shrink-0 items-center justify-center rounded-md border border-sky-400/30 bg-sky-500/15 text-sky-200 transition hover:bg-sky-500/25"
          >
            <Camera className="h-3 w-3 shrink-0" />
          </button>
        </div>
      )}

      {/* Right Utility Icons — Ghost/Stealth always visible! */}
      <div className="flex shrink-0 items-center gap-0.5">
        <button
          type="button"
          onMouseDown={(e) => e.preventDefault()}
          onClick={onToggleStealth}
          aria-pressed={stealthOn}
          aria-label="Toggle Stealth mode"
          className={`relative inline-flex shrink-0 items-center justify-center gap-1 border text-[10px] font-medium transition ${
            compact
              ? "h-[22px] w-[22px] rounded-md"
              : stealthOn
                ? "h-6 rounded-lg px-1.5"
                : "h-6 w-6 rounded-lg"
          } ${
            stealthOn
              ? "border-purple-400/45 bg-purple-500/20 text-purple-100"
              : "border-transparent text-slate-400 hover:bg-white/8 hover:text-slate-200"
          }`}
          title={
            stealthOn
              ? `Ghost / Stealth ON — hidden from screen share, Dock & menu bar (${hotkeyLabels.toggleStealth})`
              : `Ghost / Stealth OFF — click to hide HUD, Dock & menu bar from screen share (${hotkeyLabels.toggleStealth})`
          }
        >
          <Ghost className={`${compact ? "h-3 w-3" : "h-3.5 w-3.5"} shrink-0`} />
          {stealthOn && !compact && <span>Ghost</span>}
        </button>

        {!compact && (
          <>
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={onTogglePreview}
              aria-label="Toggle live screen preview"
              className={`relative inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-lg transition ${
                showPreview
                  ? "bg-sky-500/20 text-sky-200"
                  : "text-slate-400 hover:bg-white/8 hover:text-slate-200"
              }`}
              title={
                showPreview
                  ? `Hide live screen preview (${hotkeyLabels.togglePreview})`
                  : `Show what the Dashcam sees (${hotkeyLabels.togglePreview})`
              }
            >
              <Monitor className="h-3.5 w-3.5 shrink-0" />
            </button>

            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={onToggleShortcutHints}
              aria-label={`Toggle shortcut badges (${hotkeyLabels.shortcutHints})`}
              className={`relative inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-lg transition ${
                shortcutBadgesVisible
                  ? "bg-amber-500/25 text-amber-200 ring-1 ring-amber-400/45"
                  : "text-slate-400 hover:bg-white/8 hover:text-slate-200"
              }`}
              title={`Show keyboard shortcuts (${hotkeyLabels.shortcutHints})`}
            >
              <Keyboard className="h-3.5 w-3.5 shrink-0" />
            </button>

            <button
              type="button"
              disabled={!settings}
              onMouseDown={(e) => e.preventDefault()}
              onClick={onToggleSettings}
              aria-label="Settings"
              className={`relative inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-lg transition disabled:opacity-40 ${
                showSettings
                  ? "bg-white/12 text-white"
                  : "text-slate-400 hover:bg-white/8 hover:text-slate-200"
              }`}
              title={`Settings (${hotkeyLabels.toggleSettings})`}
            >
              <Settings className="h-3.5 w-3.5 shrink-0" />
            </button>
          </>
        )}

        <button
          type="button"
          onMouseDown={(e) => e.preventDefault()}
          onClick={onToggleCompact}
          aria-label={compact ? "Expand HUD" : "Collapse HUD"}
          className={`relative inline-flex shrink-0 items-center justify-center text-slate-400 transition hover:bg-white/8 hover:text-slate-200 ${
            compact
              ? "h-[22px] w-[22px] rounded-md border border-transparent"
              : "h-6 w-6 rounded-lg"
          }`}
          title={
            compact
              ? `Expand HUD (${hotkeyLabels.toggleCompact})`
              : `Collapse to mini bar (${hotkeyLabels.toggleCompact})`
          }
        >
          {compact ? (
            <ChevronDown className="h-3 w-3 shrink-0" />
          ) : (
            <ChevronUp className="h-3.5 w-3.5 shrink-0" />
          )}
        </button>
      </div>
    </div>
  );
});
