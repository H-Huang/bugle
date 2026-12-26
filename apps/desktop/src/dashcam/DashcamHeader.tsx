import { memo, useEffect, useRef, useState } from "react";
import {
  Bookmark,
  Camera,
  ChevronDown,
  ChevronUp,
  Circle,
  Ghost,
  GripVertical,
  Headphones,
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
const CONVERSATION_AUDIO_THRESHOLD = 0.015;
const CONVERSATION_HOLD_MS = 1200;

export interface DashcamHeaderProps {
  settings: AppSettings | null;
  dashcamStatus: DashcamStatus | null;
  alwaysOnVoice?: AlwaysOnVoiceStatus | null;
  voiceState: VoiceState;
  dictateArmed: boolean;
  compact: boolean;
  compactHasBody?: boolean;
  focusedAppName?: string;
  focusedWindowRedacted?: boolean;
  showPreview: boolean;
  showSettings: boolean;
  shortcutBadgesVisible: boolean;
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
  voiceState: VoiceState;
  dictateArmed: boolean;
  transcriptOpen: boolean;
  callSpeechActive: boolean;
  shortcutBadgesVisible: boolean;
  hotkeyLabels: {
    ptt: string;
    modeInput: string;
    modeCall: string;
    toggleVoiceMute: string;
    saveClip: string;
  };
  saveMenuOpen?: boolean;
  onSaveMenuOpenChange?: (open: boolean) => void;
  onToggleDictateTool: () => void;
  onToggleAlwaysOnMute?: () => void;
  onToggleTranscriptTool: () => void;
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

function formatAlwaysOnPillLabel(
  status: AlwaysOnVoiceStatus,
  voiceListening: boolean
): string {
  if (status.active || voiceListening) return "Listening";
  if (status.muted) return "Mic Muted";
  if (status.armed) return "Voice Armed";
  const reason = status.reason || "";
  if (reason.includes("Active meeting")) return "Paused · Meeting";
  if (reason.includes("Transcript mic")) return "Paused · Transcript Mic";
  if (reason.includes("Call mic")) return "Paused · Call mic";
  if (reason.includes("Call Mode")) return "Paused · Transcript";
  if (reason.includes("Privacy Guard")) return "Paused · Private";
  if (reason.includes("Focus a text input")) return "Focus text box";
  if (reason.includes("Ask HUD")) return "Ask HUD mode";
  if (reason.includes("HUD focused")) return "HUD focused";
  if (reason.includes("AI & coding")) return "Coding apps only";
  if (reason.includes("Whisper")) return "Needs Whisper";
  return "Voice Standby";
}

function usePinnedSessionElapsed(
  pinnedSessionActive: boolean,
  startedAt?: string | null
): string {
  const [sessionElapsed, setSessionElapsed] = useState("00:00");

  useEffect(() => {
    if (!pinnedSessionActive || !startedAt) {
      setSessionElapsed("00:00");
      return;
    }
    const update = () => setSessionElapsed(formatSessionElapsed(startedAt));
    update();
    const id = window.setInterval(update, 1000);
    return () => window.clearInterval(id);
  }, [pinnedSessionActive, startedAt]);

  return sessionElapsed;
}

/**
 * Floating vertical rail of individual tool boxes positioned to the left of the main HUD box.
 */
export const DashcamToolRail = memo(function DashcamToolRail({
  dashcamStatus,
  toolRoute,
  alwaysOnVoice,
  voiceState,
  dictateArmed,
  transcriptOpen,
  callSpeechActive,
  shortcutBadgesVisible,
  hotkeyLabels,
  saveMenuOpen: controlledSaveMenuOpen,
  onSaveMenuOpenChange,
  onToggleDictateTool,
  onToggleAlwaysOnMute,
  onToggleTranscriptTool,
  onSaveRetroactiveClip,
  onStartDashcamSession,
  onStopDashcamSession,
}: DashcamToolRailProps) {
  const [uncontrolledSaveMenuOpen, setUncontrolledSaveMenuOpen] = useState(false);
  const saveMenuOpen = controlledSaveMenuOpen ?? uncontrolledSaveMenuOpen;
  const setSaveMenuOpen = (next: boolean | ((prev: boolean) => boolean)) => {
    const resolved = typeof next === "function" ? next(saveMenuOpen) : next;
    if (onSaveMenuOpenChange) {
      onSaveMenuOpenChange(resolved);
    } else {
      setUncontrolledSaveMenuOpen(resolved);
    }
  };
  const [savingClip, setSavingClip] = useState(false);
  const [callAudioHot, setCallAudioHot] = useState(false);
  const callAudioHotRef = useRef(false);
  const saveMenuRef = useRef<HTMLDivElement | null>(null);
  const callAudioHoldTimerRef = useRef<number | null>(null);

  const dashcamPaused = Boolean(dashcamStatus?.paused ?? false);
  const pinnedSessionActive = Boolean(dashcamStatus?.activeSessionId);
  const sessionElapsed = usePinnedSessionElapsed(
    pinnedSessionActive,
    dashcamStatus?.activeSessionStartedAt
  );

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
  }, [saveMenuOpen]);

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

  const tileBase =
    "relative flex w-full flex-col items-center justify-center gap-0.5 rounded-xl border px-1 py-2 text-[9px] font-medium leading-tight shadow-lg transition";

  return (
    <div
      role="toolbar"
      aria-label="Dashcam tool dock"
      aria-orientation="vertical"
      className="relative z-40 flex w-[60px] shrink-0 flex-col gap-1.5 py-0.5"
    >
      {/* Voice Type Tool Box — Always-On Focus-Armed (1-click Mute/Unmute) or manual PTT */}
      {(() => {
        const alwaysOn = Boolean(alwaysOnVoice?.enabled);
        const alwaysOnMuted = alwaysOn && Boolean(alwaysOnVoice?.muted);
        const alwaysOnArmed = alwaysOn && Boolean(alwaysOnVoice?.armed) && !alwaysOnMuted;
        const listening =
          voiceState === "listening" || (alwaysOn && Boolean(alwaysOnVoice?.active));
        const manualRecordingWhileMuted = alwaysOnMuted && voiceState === "listening";
        const useMuteToggle = alwaysOn && Boolean(onToggleAlwaysOnMute) && !manualRecordingWhileMuted;
        const handleVoiceTileClick = () => {
          if (useMuteToggle && onToggleAlwaysOnMute) {
            onToggleAlwaysOnMute();
          } else {
            onToggleDictateTool();
          }
        };
        const ariaLabel = useMuteToggle
          ? alwaysOnMuted
            ? `Unmute Voice Type (${hotkeyLabels.toggleVoiceMute})`
            : `Mute Voice Type (${hotkeyLabels.toggleVoiceMute})`
          : listening
            ? `Stop Voice Type (${hotkeyLabels.ptt})`
            : `Voice Type tool (${hotkeyLabels.ptt})`;
        const title = manualRecordingWhileMuted
          ? `Manual Voice Type active while Always-On is muted (click or tap ${hotkeyLabels.ptt} to stop)`
          : useMuteToggle
            ? alwaysOnMuted
              ? `Always-On Voice Type is muted (mic closed) · Click or press ${hotkeyLabels.toggleVoiceMute} to unmute · ${hotkeyLabels.ptt} still starts manual dictation`
              : listening
                ? `Always-On Voice Type listening — click or press ${hotkeyLabels.toggleVoiceMute} to mute & close mic (${hotkeyLabels.ptt} to stop turn)`
                : alwaysOnArmed
                  ? `Always-On armed (${alwaysOnVoice?.reason ?? "ready"}) · Click or press ${hotkeyLabels.toggleVoiceMute} to mute (closes mic)`
                  : `Always-On standby (${alwaysOnVoice?.reason ?? "focus a text input"}) · Click or press ${hotkeyLabels.toggleVoiceMute} to mute (closes mic)`
            : listening
              ? `Voice Type active — typing into focused app (click or tap ${hotkeyLabels.ptt} to stop)`
              : voiceState === "transcribing"
                ? "Finalizing Voice Type..."
                : `Start Voice Type — stream your voice straight into the focused input (${hotkeyLabels.ptt} · ${toolRoute?.reason ?? "ready"})`;
        const tileStyle = listening
          ? "border-rose-400/60 bg-[#251019]/[0.97] text-rose-100 shadow-rose-950/40"
          : voiceState === "transcribing"
            ? "border-amber-400/45 bg-[#1f180c]/[0.96] text-amber-100"
            : alwaysOnMuted
              ? "border-slate-500/35 bg-[#0f131d]/[0.95] text-slate-400 hover:border-emerald-400/40 hover:text-emerald-200"
              : alwaysOnArmed
                ? "border-emerald-400/45 bg-[#0c1d17]/[0.96] text-emerald-100 hover:border-rose-400/45 hover:text-rose-100"
                : alwaysOn
                  ? "border-sky-400/30 bg-[#0d1422]/[0.95] text-sky-100/85 hover:border-rose-400/40 hover:text-rose-100"
                  : dictateArmed
                    ? "border-amber-400/35 bg-[#18140c]/[0.95] text-amber-100/90 hover:border-rose-400/45 hover:text-rose-100"
                    : "border-white/12 bg-[#0c0f16]/[0.95] text-slate-400 hover:border-rose-400/40 hover:text-rose-100";
        return (
          <button
            type="button"
            data-testid="rail-voice-type-btn"
            onMouseDown={(e) => e.preventDefault()}
            onClick={handleVoiceTileClick}
            disabled={voiceState === "transcribing"}
            aria-pressed={alwaysOn ? !alwaysOnMuted : listening}
            aria-label={ariaLabel}
            title={title}
            className={`${tileBase} disabled:opacity-60 ${tileStyle}`}
          >
            {listening ? (
              <>
                <MicOff className="h-3.5 w-3.5 shrink-0 text-rose-300" />
                <span className="text-[8.5px] tracking-tight">Listening</span>
                <span className="absolute right-1.5 top-1.5 h-1.5 w-1.5 rounded-full bg-rose-400 shadow-[0_0_6px_#fb7185] animate-pulse" />
              </>
            ) : voiceState === "transcribing" ? (
              <>
                <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-amber-300" />
                <span className="text-[8.5px] tracking-tight">Finish</span>
              </>
            ) : alwaysOnMuted ? (
              <>
                <MicOff className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                <span className="text-[8.5px] tracking-tight">Muted</span>
              </>
            ) : alwaysOnArmed ? (
              <>
                <Mic className="h-3.5 w-3.5 shrink-0 text-emerald-300" />
                <span className="text-[8.5px] tracking-tight">Armed</span>
                <span className="absolute right-1.5 top-1.5 h-1.5 w-1.5 rounded-full bg-emerald-400 shadow-[0_0_6px_#34d399]" />
              </>
            ) : alwaysOn ? (
              <>
                <Mic className="h-3.5 w-3.5 shrink-0 text-sky-300/80" />
                <span className="text-[8.5px] tracking-tight">Standby</span>
              </>
            ) : (
              <>
                <Mic className="h-3.5 w-3.5 shrink-0" />
                <span className="text-[8.5px] tracking-tight">Voice Type</span>
              </>
            )}
            {shortcutBadgesVisible && (
              <Keycap
                label={
                  useMuteToggle ? hotkeyLabels.toggleVoiceMute : hotkeyLabels.ptt
                }
                size="xs"
                tone="rose"
                className="mt-0.5"
              />
            )}
          </button>
        );
      })()}

      {/* Transcript Tool Box */}
      <button
        type="button"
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
        className={`${tileBase} ${
          transcriptOpen
            ? "border-emerald-400/45 bg-[#0c1d16]/[0.96] text-emerald-100 shadow-emerald-950/30"
            : conversationActive
              ? "border-emerald-400/35 bg-[#0c1814]/[0.95] text-emerald-200 hover:border-emerald-400/50 hover:text-emerald-100"
              : "border-white/12 bg-[#0c0f16]/[0.95] text-slate-400 hover:border-emerald-400/30 hover:text-emerald-100"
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
          <Headphones className="h-3.5 w-3.5 shrink-0" />
        )}
        <span className="text-[8.5px] tracking-tight">Transcript</span>
        {shortcutBadgesVisible && (
          <Keycap
            label={hotkeyLabels.modeCall}
            size="xs"
            tone="emerald"
            className="mt-0.5"
          />
        )}
      </button>

      {/* Save Clip / Pin Session Tool Box */}
      <div ref={saveMenuRef} className="relative">
        <button
          type="button"
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => setSaveMenuOpen((v) => !v)}
          aria-expanded={saveMenuOpen}
          aria-label="Save Dashcam clip or session"
          title={`Save retroactive clip (last 5m/15m/30m) or Start/Stop a pinned session (${hotkeyLabels.saveClip})`}
          className={`${tileBase} ${
            pinnedSessionActive
              ? "border-rose-400/45 bg-[#201016]/[0.96] text-rose-100 shadow-rose-950/30"
              : saveMenuOpen
                ? "border-sky-400/45 bg-[#0e1a28]/[0.96] text-sky-100"
                : "border-white/12 bg-[#0c0f16]/[0.95] text-slate-400 hover:border-sky-400/30 hover:text-sky-100"
          }`}
        >
          {savingClip ? (
            <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
          ) : pinnedSessionActive ? (
            <Square className="h-3 w-3 shrink-0 fill-rose-300 text-rose-300" />
          ) : (
            <Bookmark className="h-3.5 w-3.5 shrink-0" />
          )}
          <span className="max-w-full truncate font-mono">
            {pinnedSessionActive ? sessionElapsed : "Save"}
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
                <span className="font-mono text-[10px]">{sessionElapsed}</span>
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
  voiceState,
  dictateArmed,
  compact,
  compactHasBody = false,
  focusedAppName,
  focusedWindowRedacted = false,
  showPreview,
  showSettings,
  shortcutBadgesVisible,
  hotkeyLabels,
  onToggleDashcamPause,
  onToggleAlwaysOnMute,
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
  const sessionElapsed = usePinnedSessionElapsed(
    pinnedSessionActive,
    dashcamStatus?.activeSessionStartedAt
  );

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
  const compactDotClass = focusedWindowRedacted
    ? "bg-amber-400"
    : voiceState === "listening" || Boolean(alwaysOnVoice?.active)
      ? "bg-rose-400 animate-pulse"
      : alwaysOnVoice?.enabled && alwaysOnVoice.armed && !alwaysOnVoice.muted
        ? "bg-emerald-400"
        : dictateArmed
          ? "bg-amber-400/90"
          : "bg-sky-400/80";

  return (
    <div
      data-tauri-drag-region="deep"
      className={`relative z-30 flex items-center ${
        compact
          ? `cursor-grab active:cursor-grabbing gap-1 px-1.5 ${
              compactHasBody ? "h-8 shrink-0" : "flex-1"
            }`
          : "gap-1.5 border-b border-white/10 px-2.5 py-1.5"
      }`}
    >
      {/* Drag Handle */}
      <div
        data-tauri-drag-region="deep"
        className="flex shrink-0 cursor-grab items-center py-0.5 active:cursor-grabbing"
        title="Drag to move Computer HUD"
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
              ? `Pinned session recording (${sessionElapsed}) — click or press ${hotkeyLabels.pauseDashcam} to pause Dashcam`
              : `Pause Dashcam rolling screen & audio memory (${dashcamStatus?.retentionHours ?? 4}h ring · ${hotkeyLabels.pauseDashcam})`
        }
        className={`relative inline-flex shrink-0 items-center justify-center gap-1 border transition disabled:opacity-60 ${
          dashcamPaused || !dashcamEnabled
            ? compact
              ? "h-[22px] w-[22px] rounded-md border-amber-400/35 bg-amber-500/15 text-amber-100 hover:bg-amber-500/25"
              : "rounded-lg border-amber-400/35 bg-amber-500/15 px-2 py-1 text-[10.5px] font-semibold text-amber-100 hover:bg-amber-500/25"
            : pinnedSessionActive
              ? compact
                ? "h-[22px] rounded-md border-rose-400/45 bg-rose-500/20 px-1.5 text-[9.5px] font-semibold text-rose-100 hover:bg-rose-500/30"
                : "rounded-lg border-rose-400/45 bg-rose-500/20 px-2 py-1 text-[10.5px] font-semibold text-rose-100 hover:bg-rose-500/30"
              : compact
                ? "h-[22px] w-[22px] rounded-md border-transparent text-slate-400 hover:bg-white/8 hover:text-slate-200"
                : "rounded-lg border-transparent p-1.5 text-slate-400 hover:bg-white/8 hover:text-slate-200"
        }`}
      >
        {dashcamPaused || !dashcamEnabled ? (
          <>
            <Play
              className={`${compact ? "h-3 w-3" : "h-2.5 w-2.5"} fill-current opacity-85`}
            />
            {!compact && <span>Paused</span>}
          </>
        ) : pinnedSessionActive ? (
          <>
            <span className="font-mono">{sessionElapsed}</span>
            <Pause className="h-2.5 w-2.5 opacity-80" />
          </>
        ) : (
          <Pause className={compact ? "h-3 w-3" : "h-3.5 w-3.5"} />
        )}
      </button>

      {/* Focus-Armed Always-On Voice Type status pill (1-click Mute/Unmute) */}
      {!compact && alwaysOnVoice?.enabled && onToggleAlwaysOnMute && (
        <button
          type="button"
          data-testid="always-on-voice-pill"
          onMouseDown={(e) => e.preventDefault()}
          onClick={onToggleAlwaysOnMute}
          aria-pressed={!alwaysOnVoice.muted}
          aria-label={
            alwaysOnVoice.muted
              ? "Unmute Always-On Voice"
              : "Mute Always-On Voice"
          }
          title={`${alwaysOnVoice.reason} · Click or press ${hotkeyLabels.toggleVoiceMute} to ${alwaysOnVoice.muted ? "unmute Always-On standby" : "mute Always-On standby (closes mic)"} · ${hotkeyLabels.ptt} always starts dictation`}
          className={`relative inline-flex shrink-0 items-center gap-1.5 rounded-lg border px-2 py-0.5 text-[11px] font-medium transition ${
            alwaysOnVoice.active || voiceState === "listening"
              ? "border-rose-400/50 bg-rose-500/20 text-rose-50"
              : alwaysOnVoice.muted
                ? "border-white/15 bg-white/[0.05] text-slate-300 hover:border-emerald-400/40 hover:text-emerald-100"
                : alwaysOnVoice.armed
                  ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-100 hover:border-rose-400/40 hover:text-rose-100"
                  : "border-white/15 bg-white/[0.05] text-slate-200 hover:border-rose-400/40 hover:text-rose-100"
          }`}
        >
          {alwaysOnVoice.muted ? (
            <MicOff className="h-3.5 w-3.5 shrink-0 text-slate-300" />
          ) : (
            <span
              className={`h-2 w-2 shrink-0 rounded-full ${
                alwaysOnVoice.active || voiceState === "listening"
                  ? "bg-rose-400 animate-pulse"
                  : alwaysOnVoice.armed
                    ? "bg-emerald-400 shadow-[0_0_6px_#34d399]"
                    : "bg-sky-400/80"
              }`}
            />
          )}
          <span className="max-w-[135px] truncate">
            {formatAlwaysOnPillLabel(
              alwaysOnVoice,
              voiceState === "listening"
            )}
          </span>
          <Keycap
            testId="always-on-mute-kbd"
            label={hotkeyLabels.toggleVoiceMute}
            size="xs"
            tone={shortcutBadgesVisible ? "amber" : "neutral"}
          />
        </button>
      )}

      {/* Wide Center Drag Spacer (shows compact focused-app indicator when collapsed) */}
      <div
        data-tauri-drag-region="deep"
        className={`flex flex-1 items-center gap-1.5 self-stretch cursor-grab active:cursor-grabbing ${
          compact ? "min-w-0 overflow-hidden px-0.5" : "min-w-[16px]"
        }`}
        title={
          compact && focusedAppName
            ? `${focusedWindowRedacted ? "Private" : dictateArmed ? "Typing into" : "Focused"} · ${focusedAppName} (drag to move)`
            : "Drag to move Computer HUD"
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
          {alwaysOnVoice?.enabled && onToggleAlwaysOnMute ? (
            (() => {
              const compactListening =
                voiceState === "listening" || Boolean(alwaysOnVoice.active);
              const compactManualWhileMuted =
                alwaysOnVoice.muted && voiceState === "listening";
              return (
                <button
                  type="button"
                  data-testid="compact-always-on-mute-btn"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={
                    compactManualWhileMuted ? onToggleVoice : onToggleAlwaysOnMute
                  }
                  aria-pressed={!alwaysOnVoice.muted}
                  aria-label={
                    compactManualWhileMuted
                      ? "Stop recording"
                      : alwaysOnVoice.muted
                        ? "Unmute Always-On Voice"
                        : "Mute Always-On Voice"
                  }
                  title={
                    compactManualWhileMuted
                      ? `Stop manual dictation (${hotkeyLabels.ptt})`
                      : `${alwaysOnVoice.reason} · Click or press ${hotkeyLabels.toggleVoiceMute} to ${alwaysOnVoice.muted ? "unmute Always-On Voice" : "mute Always-On Voice (closes mic)"} · ${hotkeyLabels.ptt} manual dictation`
                  }
                  className={`relative inline-flex h-[22px] w-[22px] items-center justify-center rounded-md border transition ${
                    compactListening
                      ? "border-rose-400/50 bg-rose-500/25 text-rose-100"
                      : alwaysOnVoice.muted
                        ? "border-white/10 bg-white/[0.04] text-slate-400 hover:border-emerald-400/35 hover:text-emerald-200"
                        : alwaysOnVoice.armed
                          ? "border-emerald-400/35 bg-emerald-500/15 text-emerald-200 hover:border-rose-400/35 hover:text-rose-200"
                          : "border-sky-400/25 bg-sky-500/10 text-sky-200 hover:border-rose-400/35 hover:text-rose-200"
                  }`}
                >
                  {alwaysOnVoice.muted || compactListening ? (
                    <MicOff className="h-3 w-3" />
                  ) : (
                    <Mic className="h-3 w-3" />
                  )}
                  {!alwaysOnVoice.muted && (
                    <span
                      className={`pointer-events-none absolute right-[2px] top-[2px] h-1.5 w-1.5 rounded-full ${
                        compactListening
                          ? "bg-rose-400 animate-pulse"
                          : alwaysOnVoice.armed
                            ? "bg-emerald-400 shadow-[0_0_5px_#34d399]"
                            : "bg-sky-400/80"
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
              className={`relative inline-flex h-[22px] w-[22px] items-center justify-center rounded-md border transition ${
                voiceState === "listening"
                  ? "border-rose-400/50 bg-rose-500/25 text-rose-100"
                  : "border-white/10 bg-white/5 text-slate-200 hover:bg-white/10"
              }`}
            >
              {voiceState === "listening" ? (
                <MicOff className="h-3 w-3" />
              ) : (
                <Mic className="h-3 w-3" />
              )}
            </button>
          )}
          <button
            type="button"
            onMouseDown={(e) => e.preventDefault()}
            onClick={onCompactPrimaryAction}
            aria-label="Ask Screen"
            title={`Ask Screen (${hotkeyLabels.captureAsk})`}
            className="relative inline-flex h-[22px] w-[22px] items-center justify-center rounded-md border border-sky-400/30 bg-sky-500/15 text-sky-200 transition hover:bg-sky-500/25"
          >
            <Camera className="h-3 w-3" />
          </button>
        </div>
      )}

      {/* Right Utility Icons — Ghost/Stealth always visible! */}
      <div className={`flex shrink-0 items-center ${compact ? "gap-0.5" : "gap-1"}`}>
        <button
          type="button"
          onMouseDown={(e) => e.preventDefault()}
          onClick={onToggleStealth}
          aria-pressed={stealthOn}
          aria-label="Toggle Stealth mode"
          className={`relative inline-flex items-center justify-center gap-1 border text-[10px] font-medium transition ${
            compact ? "h-[22px] w-[22px] rounded-md" : "rounded-lg px-1.5 py-1"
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
          <Ghost className={compact ? "h-3 w-3" : "h-3.5 w-3.5"} />
          {stealthOn && !compact && <span>Ghost</span>}
        </button>

        {!compact && (
          <>
            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={onTogglePreview}
              aria-label="Toggle live screen preview"
              className={`relative rounded-lg p-1.5 transition ${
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
              <Monitor className="h-3.5 w-3.5" />
            </button>

            <button
              type="button"
              onMouseDown={(e) => e.preventDefault()}
              onClick={onToggleShortcutHints}
              aria-label={`Toggle shortcut badges (${hotkeyLabels.shortcutHints})`}
              className={`relative rounded-lg p-1.5 transition ${
                shortcutBadgesVisible
                  ? "bg-amber-500/25 text-amber-200 ring-1 ring-amber-400/45"
                  : "text-slate-400 hover:bg-white/8 hover:text-slate-200"
              }`}
              title={`Show keyboard shortcuts (${hotkeyLabels.shortcutHints})`}
            >
              <Keyboard className="h-3.5 w-3.5" />
            </button>

            <button
              type="button"
              disabled={!settings}
              onMouseDown={(e) => e.preventDefault()}
              onClick={onToggleSettings}
              aria-label="Settings"
              className={`relative rounded-lg p-1.5 transition disabled:opacity-40 ${
                showSettings
                  ? "bg-white/12 text-white"
                  : "text-slate-400 hover:bg-white/8 hover:text-slate-200"
              }`}
              title={`Settings (${hotkeyLabels.toggleSettings})`}
            >
              <Settings className="h-3.5 w-3.5" />
            </button>
          </>
        )}

        <button
          type="button"
          onMouseDown={(e) => e.preventDefault()}
          onClick={onToggleCompact}
          aria-label={compact ? "Expand HUD" : "Collapse HUD"}
          className={`relative inline-flex items-center justify-center text-slate-400 transition hover:bg-white/8 hover:text-slate-200 ${
            compact
              ? "h-[22px] w-[22px] rounded-md border border-transparent"
              : "rounded-lg p-1.5"
          }`}
          title={
            compact
              ? `Expand HUD (${hotkeyLabels.toggleCompact})`
              : `Collapse to mini bar (${hotkeyLabels.toggleCompact})`
          }
        >
          {compact ? (
            <ChevronDown className="h-3 w-3" />
          ) : (
            <ChevronUp className="h-3.5 w-3.5" />
          )}
        </button>
      </div>
    </div>
  );
});
