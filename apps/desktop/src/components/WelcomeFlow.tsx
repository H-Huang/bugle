import { memo, useCallback, useEffect, useImperativeHandle, useRef, useState, forwardRef } from "react";
import {
  ArrowRight,
  Check,
  CheckCircle2,
  Download,
  Headphones,
  KeyRound,
  Mic,
  Monitor,
  Plug,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Terminal,
} from "lucide-react";
import type { OwnerVoiceprintStatus, PermissionStatus, VoiceState } from "../types";
import { api } from "../lib/ipc";
import { BRAND } from "../lib/brand";
import { OwnerVoiceEnrollment } from "./OwnerVoiceEnrollment";

export type WelcomeGoal = "voiceprint" | "voice" | "screen" | "calls";

export interface WelcomeFlowHandle {
  handleUserMessage: (text: string) => void;
}

interface WelcomeFlowProps {
  permissions: PermissionStatus | null;
  voiceState: VoiceState;
  primaryNeedsApiKey: boolean;
  pttHotkeyLabel: string;
  captureAskHotkeyLabel: string;
  orcaSessionLabel?: string | null;
  detectedMcpClientNames?: string[];
  onRequestPermission: (kind: string) => void;
  onRestartApp: () => void;
  onTryVoice: () => void;
  onTryScreenAsk: (prompt?: string) => void;
  onTryCalls: () => void;
  onUseOrcaSession?: () => void;
  onOpenModelSettings: () => void;
  onOpenAgentsSettings: () => void;
  onComplete: () => void;
}

type WelcomeMessage =
  | { id: string; kind: "welcome" }
  | { id: string; kind: "user"; text: string }
  | { id: string; kind: "goal-guide"; goal: WelcomeGoal }
  | {
      id: string;
      kind: "reply";
      title?: string;
      body: string;
      suggestGoals?: boolean;
      runPromptText?: string;
    }
  | { id: string; kind: "wrapup"; reason?: string };

export interface WelcomeIntentMatch {
  action: "goal" | "skip" | "models" | "privacy" | "hotkeys" | "capabilities" | "ask";
  goal?: WelcomeGoal;
}

const GOAL_META: Record<
  WelcomeGoal,
  {
    label: string;
    userBubble: string;
    tagline: string;
    icon: typeof Mic;
    accentText: string;
    accentBg: string;
  }
> = {
  voiceprint: {
    label: "Teach HUD my voice (Voice Lock)",
    userBubble: "I want to set up my voiceprint",
    tagline: "Ignore YouTube & background voices (<2 ms) + save clips for local fine-tuning",
    icon: ShieldCheck,
    accentText: "text-teal-300",
    accentBg:
      "border-teal-400/30 bg-teal-500/12 hover:border-teal-400/50 hover:bg-teal-500/20",
  },
  voice: {
    label: "Voice-type in my apps",
    userBubble: "I want to voice-type into my apps",
    tagline: "Talk into any app; say “submit” or switch tabs to auto-send",
    icon: Mic,
    accentText: "text-sky-300",
    accentBg: "border-sky-400/25 bg-sky-500/10 hover:border-sky-400/45 hover:bg-sky-500/18",
  },
  screen: {
    label: "Ask about my screen",
    userBubble: "I want to ask about what’s on my screen",
    tagline: "Instant answers about errors, docs, or whatever window is open",
    icon: Monitor,
    accentText: "text-indigo-300",
    accentBg:
      "border-indigo-400/25 bg-indigo-500/10 hover:border-indigo-400/45 hover:bg-indigo-500/18",
  },
  calls: {
    label: "Transcribe calls & work",
    userBubble: "I want to transcribe calls and meetings",
    tagline: "Local live captions for meetings & system audio",
    icon: Headphones,
    accentText: "text-emerald-300",
    accentBg:
      "border-emerald-400/25 bg-emerald-500/10 hover:border-emerald-400/45 hover:bg-emerald-500/18",
  },
};

const ALL_GOALS: WelcomeGoal[] = ["voiceprint", "voice", "screen", "calls"];

/**
 * Deterministic natural-language router so first-run chat works instantly
 * even before any API key or cloud model is configured.
 */
export function classifyWelcomeMessage(raw: string): WelcomeIntentMatch {
  const lower = raw.trim().toLowerCase();
  if (!lower) {
    return { action: "capabilities" };
  }

  if (/^(skip|done|finish|exit|close|start|let'?s go|never\s?mind)\b/.test(lower)) {
    return { action: "skip" };
  }

  if (/\b(api\s*key|openai|anthropic|claude\s*key|gemini|cloud\s*model|local\s*model|ollama|model\s*setup)\b/.test(lower)) {
    return { action: "models" };
  }

  if (/\b(priva|local|cloud|data|record.*upload|stealth|screen\s*share|security|safe)\b/.test(lower)) {
    return { action: "privacy" };
  }

  if (/\b(hotkey|shortcut|keybind|keyboard|command)\b/.test(lower)) {
    return { action: "hotkeys" };
  }

  if (/\b(voiceprint|voice\s*print|voice\s*lock|enroll|recognize\s+my\s+voice|teach.*my\s+voice|fine-?tun)\b/.test(lower)) {
    return { action: "goal", goal: "voiceprint" };
  }

  if (/\b(voice|dictat|type|typing|speak|mic|microphone|submit|auto-?submit|orca|slack|whisper)\b/.test(lower)) {
    return { action: "goal", goal: "voice" };
  }

  if (/\b(call|meeting|zoom|meet|transcrib|caption|system\s*audio|interview)\b/.test(lower)) {
    return { action: "goal", goal: "calls" };
  }

  if (/\b(screen|screenshot|ocr|looking at|explain|error|debug|summarize|dashcam)\b/.test(lower)) {
    return { action: "goal", goal: "screen" };
  }

  if (/\b(what\s*(do|can)\s*you|how\s*does\s*this\s*work|help|about|features|explain yourself)\b/.test(lower)) {
    return { action: "capabilities" };
  }

  return { action: "ask" };
}

function nextId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
}

interface PermissionChipProps {
  label: string;
  granted: boolean;
  detail?: string;
  onGrant: () => void;
}

const PermissionChip = memo(function PermissionChip({
  label,
  granted,
  detail,
  onGrant,
}: PermissionChipProps) {
  if (granted) {
    return (
      <span className="inline-flex items-center gap-1 rounded-lg border border-emerald-400/30 bg-emerald-500/12 px-2 py-1 text-[10.5px] font-medium text-emerald-200">
        <Check className="h-3 w-3 text-emerald-400" />
        <span>{label} ready</span>
      </span>
    );
  }
  return (
    <button
      type="button"
      onClick={onGrant}
      className="inline-flex items-center gap-1.5 rounded-lg border border-amber-400/35 bg-amber-500/15 px-2.5 py-1 text-[10.5px] font-medium text-amber-100 transition hover:bg-amber-500/25"
    >
      <span>Enable {label}</span>
      {detail && <span className="text-[9.5px] text-amber-200/75">· {detail}</span>}
    </button>
  );
});

interface ModelDownloadProgress {
  downloadedBytes: number;
  totalBytes: number | null;
  done: boolean;
  error: string | null;
}

function formatDownloadMb(bytes: number): string {
  const mb = bytes / (1024 * 1024);
  return mb >= 100 ? `${Math.round(mb)} MB` : `${mb.toFixed(1)} MB`;
}

export const WelcomeFlow = memo(
  forwardRef<WelcomeFlowHandle, WelcomeFlowProps>(function WelcomeFlow(
    {
      permissions,
      voiceState,
      primaryNeedsApiKey,
      pttHotkeyLabel,
      captureAskHotkeyLabel,
      orcaSessionLabel,
      detectedMcpClientNames = [],
      onRequestPermission,
      onRestartApp,
      onTryVoice,
      onTryScreenAsk,
      onTryCalls,
      onUseOrcaSession,
      onOpenModelSettings,
      onOpenAgentsSettings,
      onComplete,
    },
    ref
  ) {
    const [messages, setMessages] = useState<WelcomeMessage[]>([
      { id: "welcome-0", kind: "welcome" },
    ]);
    const [activeGoal, setActiveGoal] = useState<WelcomeGoal | null>(null);
    const [triedVoice, setTriedVoice] = useState(false);
    const [triedCalls, setTriedCalls] = useState(false);
    const [wrapupShown, setWrapupShown] = useState(false);
    const [ownerVoiceStatus, setOwnerVoiceStatus] =
      useState<OwnerVoiceprintStatus | null>(null);
    const [showWrapupVoiceEnroll, setShowWrapupVoiceEnroll] = useState(false);
    const [whisperDownload, setWhisperDownload] =
      useState<ModelDownloadProgress | null>(null);
    const [localAiDownload, setLocalAiDownload] =
      useState<ModelDownloadProgress | null>(null);
    const bottomRef = useRef<HTMLDivElement | null>(null);
    const prevVoiceStateRef = useRef<VoiceState>(voiceState);

    useEffect(() => {
      let disposed = false;
      if (typeof api.getOwnerVoiceprintStatus === "function") {
        Promise.resolve(api.getOwnerVoiceprintStatus())
          .then((status) => {
            if (!disposed && status) setOwnerVoiceStatus(status);
          })
          .catch(() => {});
      }
      return () => {
        disposed = true;
      };
    }, []);

    useEffect(() => {
      if (typeof api.onHudEvent !== "function") return;
      let disposed = false;
      let unlistenFn: (() => void) | null = null;
      Promise.resolve(
        api.onHudEvent((evt) => {
          if (disposed) return;
          if (evt.type === "whisperDownloadProgress") {
            setWhisperDownload({
              downloadedBytes: evt.data.downloadedBytes,
              totalBytes: evt.data.totalBytes ?? null,
              done: evt.data.done,
              error: evt.data.error ?? null,
            });
          } else if (evt.type === "embeddedLlmDownloadProgress") {
            setLocalAiDownload({
              downloadedBytes: evt.data.downloadedBytes,
              totalBytes: evt.data.totalBytes ?? null,
              done: evt.data.done,
              error: evt.data.error ?? null,
            });
          }
        })
      )
        .then((fn) => {
          if (disposed) {
            fn?.();
          } else {
            unlistenFn = fn ?? null;
          }
        })
        .catch(() => {});
      return () => {
        disposed = true;
        unlistenFn?.();
      };
    }, []);

    useEffect(() => {
      if (voiceState === "listening" && activeGoal === "voice") {
        setTriedVoice(true);
      }
      prevVoiceStateRef.current = voiceState;
    }, [voiceState, activeGoal]);

    useEffect(() => {
      if (messages.length > 1) {
        bottomRef.current?.scrollIntoView?.({ behavior: "smooth", block: "end" });
      }
    }, [messages.length]);

    const appendMessages = useCallback((items: WelcomeMessage[]) => {
      setMessages((prev) => [...prev, ...items]);
    }, []);

    const handleSelectGoal = useCallback(
      (goal: WelcomeGoal, customUserText?: string) => {
        setActiveGoal(goal);
        const meta = GOAL_META[goal];
        appendMessages([
          { id: nextId("u"), kind: "user", text: customUserText ?? meta.userBubble },
          { id: nextId("g"), kind: "goal-guide", goal },
        ]);
      },
      [appendMessages]
    );

    const handleShowWrapup = useCallback(
      (reason?: string, userBubbleText?: string) => {
        setWrapupShown(true);
        const batch: WelcomeMessage[] = [];
        if (userBubbleText) {
          batch.push({ id: nextId("u"), kind: "user", text: userBubbleText });
        }
        batch.push({ id: nextId("w"), kind: "wrapup", reason });
        appendMessages(batch);
      },
      [appendMessages]
    );

    const handleTryScreenAction = useCallback(
      (promptText = "What am I looking at right now?") => {
        onComplete();
        onTryScreenAsk(promptText);
      },
      [onComplete, onTryScreenAsk]
    );

    const handleTryVoiceAction = useCallback(() => {
      setTriedVoice(true);
      onTryVoice();
    }, [onTryVoice]);

    const handleTryCallsAction = useCallback(() => {
      setTriedCalls(true);
      onTryCalls();
    }, [onTryCalls]);

    const handleUserMessage = useCallback(
      (raw: string) => {
        const text = raw.trim();
        if (!text) return;
        const match = classifyWelcomeMessage(text);

        if (match.action === "skip") {
          onComplete();
          return;
        }

        if (match.action === "goal" && match.goal) {
          handleSelectGoal(match.goal, text);
          return;
        }

        if (match.action === "models") {
          handleShowWrapup(
            "You can stay 100% local with Whisper & local models, or plug in an OpenAI, Anthropic, or Gemini key anytime.",
            text
          );
          return;
        }

        if (match.action === "privacy") {
          appendMessages([
            { id: nextId("u"), kind: "user", text },
            {
              id: nextId("r"),
              kind: "reply",
              title: "Local-first & private by default",
              body: "Voice transcription (Whisper) and Dashcam history run locally on your machine. Nothing is sent to the cloud unless you explicitly add an API key and ask a cloud model — and Stealth Mode hides the HUD from screen sharing.",
              suggestGoals: true,
            },
          ]);
          return;
        }

        if (match.action === "hotkeys") {
          appendMessages([
            { id: nextId("u"), kind: "user", text },
            {
              id: nextId("r"),
              kind: "reply",
              title: "Key shortcuts",
              body: `Press ${pttHotkeyLabel} to toggle Voice Type, or ${captureAskHotkeyLabel} to capture your screen and ask a question. You can customize every shortcut in Settings → Shortcuts.`,
              suggestGoals: true,
            },
          ]);
          return;
        }

        if (match.action === "capabilities") {
          appendMessages([
            { id: nextId("u"), kind: "user", text },
            {
              id: nextId("r"),
              kind: "reply",
              title: "Here’s what I can help with",
              body: "1) Voice-type directly into any app (with Smart Turn auto-submit and a “submit” keyword). 2) Answer questions about whatever is on your screen. 3) Transcribe live calls & meetings locally with system audio.",
              suggestGoals: true,
            },
          ]);
          return;
        }

        // General freeform prompt
        appendMessages([
          { id: nextId("u"), kind: "user", text },
          {
            id: nextId("r"),
            kind: "reply",
            body: primaryNeedsApiKey
              ? "Want me to answer that right now using built-in local AI and your current screen context, or keep exploring setup?"
              : "Want me to answer that live using your current screen context, or keep exploring setup?",
            suggestGoals: false,
            runPromptText: text,
          },
        ]);
      },
      [
        appendMessages,
        captureAskHotkeyLabel,
        handleSelectGoal,
        handleShowWrapup,
        onComplete,
        primaryNeedsApiKey,
        pttHotkeyLabel,
      ]
    );

    useImperativeHandle(
      ref,
      () => ({
        handleUserMessage,
      }),
      [handleUserMessage]
    );

    const isMac = permissions?.platform === "macos";
    const micGranted = Boolean(permissions?.microphone);
    const axGranted = Boolean(permissions?.accessibility);
    const screenGranted = Boolean(permissions?.screenRecording);

    const downloadRows = [
      whisperDownload ? { key: "speech", label: "Local speech model", state: whisperDownload } : null,
      localAiDownload ? { key: "local-ai", label: "Local AI model", state: localAiDownload } : null,
    ].filter(
      (item): item is { key: string; label: string; state: ModelDownloadProgress } =>
        item !== null
    );
    const showDownloadBanner = downloadRows.some(
      (item) => !item.state.done || Boolean(item.state.error)
    );

    return (
      <div
        data-testid="welcome-flow"
        className="mx-auto flex w-full max-w-[380px] flex-col gap-2.5 pb-2"
      >
        {showDownloadBanner && (
          <div
            data-testid="welcome-model-downloads"
            className="rounded-2xl border border-sky-400/20 bg-sky-500/[0.08] px-3 py-2.5 text-left"
          >
            <div className="flex items-center gap-1.5 text-[10.5px] font-semibold text-sky-200">
              <Download className="h-3 w-3 shrink-0 animate-pulse text-sky-300" />
              <span>Preparing local models for first run</span>
            </div>
            <div className="mt-2 flex flex-col gap-2">
              {downloadRows.map(({ key, label, state }) => {
                const total = state.totalBytes ?? 0;
                const pct =
                  total > 0
                    ? Math.min(100, Math.round((state.downloadedBytes / total) * 100))
                    : null;
                return (
                  <div key={key} className="space-y-1">
                    <div className="flex items-center justify-between gap-2 text-[10.5px]">
                      <span className="inline-flex items-center gap-1 font-medium text-slate-200">
                        {state.done && !state.error && (
                          <Check className="h-3 w-3 text-emerald-400" />
                        )}
                        <span>{label}</span>
                      </span>
                      <span className="tabular-nums text-[10px] text-slate-300">
                        {state.error
                          ? "Download paused — will retry"
                          : state.done
                            ? "Ready"
                            : pct !== null
                              ? `${pct}% · ${formatDownloadMb(state.downloadedBytes)} / ${formatDownloadMb(total)}`
                              : `${formatDownloadMb(state.downloadedBytes)}`}
                      </span>
                    </div>
                    {!state.done && !state.error && (
                      <div className="h-1 w-full overflow-hidden rounded-full bg-white/10">
                        <div
                          className="h-full rounded-full bg-sky-400 transition-all duration-200"
                          style={{ width: `${pct ?? 18}%` }}
                        />
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}
        {messages.map((msg) => {
          if (msg.kind === "welcome") {
            return (
              <div
                key={msg.id}
                className="rounded-2xl border border-white/10 bg-[#141923] p-3.5 text-left shadow-sm"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-sky-300">
                    <Sparkles className="h-3.5 w-3.5" />
                    <span>{BRAND.name}</span>
                  </div>
                  <button
                    type="button"
                    onClick={onComplete}
                    className="text-[10.5px] font-medium text-slate-400 transition hover:text-slate-200"
                  >
                    Skip setup →
                  </button>
                </div>

                <p className="mt-2 text-[12.5px] leading-relaxed text-slate-100">
                  I float quietly over your screen so you can{" "}
                  <span className="font-medium text-white">lock onto your voice</span>,{" "}
                  <span className="font-medium text-white">voice-type into any app</span>,{" "}
                  <span className="font-medium text-white">ask about what’s on screen</span>, or{" "}
                  <span className="font-medium text-white">transcribe calls locally</span>.
                </p>
                <p className="mt-2 text-[12px] font-medium text-slate-300">
                  What would you like to try first?
                </p>

                <div className="mt-2.5 flex flex-col gap-1.5">
                  {ALL_GOALS.map((goal) => {
                    const meta = GOAL_META[goal];
                    const Icon = meta.icon;
                    const voiceprintBadge =
                      goal === "voiceprint"
                        ? ownerVoiceStatus?.enrolled
                          ? ownerVoiceStatus.sampleCount >= 3
                            ? "Ready"
                            : `${ownerVoiceStatus.sampleCount}/3`
                          : "~10s"
                        : null;
                    return (
                      <button
                        key={goal}
                        type="button"
                        data-testid={`welcome-goal-${goal}`}
                        onClick={() => handleSelectGoal(goal)}
                        className={`group flex items-start gap-2.5 rounded-xl border px-3 py-2 text-left transition ${meta.accentBg}`}
                      >
                        <Icon className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${meta.accentText}`} />
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center justify-between gap-1 text-[11.5px] font-semibold text-slate-100">
                            <span className="inline-flex items-center gap-1.5">
                              <span>{meta.label}</span>
                              {voiceprintBadge && (
                                <span
                                  className={`rounded-full border px-1.5 py-0 text-[9.5px] font-medium ${
                                    ownerVoiceStatus?.enrolled
                                      ? "border-emerald-400/35 bg-emerald-500/15 text-emerald-200"
                                      : "border-teal-400/35 bg-teal-500/15 text-teal-200"
                                  }`}
                                >
                                  {voiceprintBadge}
                                </span>
                              )}
                            </span>
                            <ArrowRight className="h-3 w-3 shrink-0 text-slate-400 transition group-hover:translate-x-0.5 group-hover:text-white" />
                          </div>
                          <p className="mt-0.5 text-[10.5px] leading-snug text-slate-300/85">
                            {meta.tagline}
                          </p>
                        </div>
                      </button>
                    );
                  })}
                </div>

                <p className="mt-2.5 text-[10.5px] text-slate-500">
                  Or just ask me a question in the box below — everything runs locally by default.
                </p>
              </div>
            );
          }

          if (msg.kind === "user") {
            return (
              <div key={msg.id} className="flex justify-end">
                <div className="max-w-[85%] rounded-2xl rounded-br-md border border-sky-400/30 bg-sky-500/20 px-3 py-2 text-[12px] leading-snug text-sky-50">
                  {msg.text}
                </div>
              </div>
            );
          }

          if (msg.kind === "goal-guide") {
            const otherGoals = ALL_GOALS.filter((g) => g !== msg.goal);

            if (msg.goal === "voiceprint") {
              return (
                <div
                  key={msg.id}
                  data-testid="welcome-guide-voiceprint"
                  className="rounded-2xl border border-white/10 bg-[#141923] p-3.5 text-left"
                >
                  <div className="flex items-center gap-1.5 text-[11.5px] font-semibold text-teal-200">
                    <ShieldCheck className="h-3.5 w-3.5 text-teal-300" />
                    <span>My Voiceprint — Voice Lock &amp; fine-tuning clips</span>
                  </div>
                  <p className="mt-1.5 text-[11.5px] leading-relaxed text-slate-300">
                    Read 3 short sentences once so HUD recognizes only your voice on the Apple
                    Neural Engine (&lt;2 ms) — ignoring YouTube, TV, and nearby speakers. Your
                    private clips stay on this Mac for future local fine-tuning.
                  </p>

                  {permissions && (
                    <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                      <PermissionChip
                        label="Microphone"
                        granted={micGranted}
                        onGrant={() => onRequestPermission("microphone")}
                      />
                    </div>
                  )}

                  <div className="mt-2.5">
                    <OwnerVoiceEnrollment
                      compact
                      micGranted={micGranted}
                      onRequestMicPermission={() => onRequestPermission("microphone")}
                      initialStatus={ownerVoiceStatus}
                      onStatusChange={setOwnerVoiceStatus}
                    />
                  </div>

                  <div className="mt-3 flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => handleSelectGoal("voice")}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-sky-400/40 bg-sky-500/18 px-3 py-1.5 text-[11.5px] font-semibold text-sky-50 transition hover:bg-sky-500/28"
                    >
                      <Mic className="h-3.5 w-3.5" />
                      <span>Next: Voice Type</span>
                    </button>

                    {!wrapupShown && (
                      <button
                        type="button"
                        onClick={() => handleShowWrapup()}
                        className="inline-flex items-center gap-1 rounded-xl border border-white/10 bg-white/[0.04] px-2.5 py-1.5 text-[11px] font-medium text-slate-300 transition hover:bg-white/10 hover:text-white"
                      >
                        <span>Wrap up</span>
                        <ArrowRight className="h-3 w-3" />
                      </button>
                    )}

                    {ownerVoiceStatus?.enrolled && (
                      <button
                        type="button"
                        onClick={onComplete}
                        className="inline-flex items-center gap-1 rounded-xl border border-emerald-400/35 bg-emerald-500/15 px-2.5 py-1.5 text-[11px] font-semibold text-emerald-100 transition hover:bg-emerald-500/25"
                      >
                        <Check className="h-3 w-3" />
                        <span>Done</span>
                      </button>
                    )}
                  </div>

                  <div className="mt-2.5 flex flex-wrap items-center gap-1.5 border-t border-white/[0.07] pt-2 text-[10px] text-slate-400">
                    <span>Also try:</span>
                    {otherGoals.map((g) => (
                      <button
                        key={g}
                        type="button"
                        onClick={() => handleSelectGoal(g)}
                        className="rounded-md bg-white/[0.05] px-2 py-0.5 text-slate-300 transition hover:bg-white/12 hover:text-white"
                      >
                        {GOAL_META[g].label}
                      </button>
                    ))}
                  </div>
                </div>
              );
            }

            if (msg.goal === "voice") {
              const isListening = voiceState === "listening";
              return (
                <div
                  key={msg.id}
                  data-testid="welcome-guide-voice"
                  className="rounded-2xl border border-white/10 bg-[#141923] p-3.5 text-left"
                >
                  <div className="flex items-center gap-1.5 text-[11.5px] font-semibold text-sky-200">
                    <Mic className="h-3.5 w-3.5 text-sky-400" />
                    <span>Voice Type — talk into any app</span>
                  </div>
                  <p className="mt-1.5 text-[11.5px] leading-relaxed text-slate-300">
                    Click any text box (Orca, Slack, browser, terminal) and press{" "}
                    <kbd className="rounded border border-white/15 bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-slate-100">
                      {pttHotkeyLabel}
                    </kbd>{" "}
                    to speak. Say <span className="font-medium text-sky-200">“submit”</span> at the
                    end or switch apps to send automatically.
                  </p>

                  {permissions && (
                    <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                      <PermissionChip
                        label="Microphone"
                        granted={micGranted}
                        onGrant={() => onRequestPermission("microphone")}
                      />
                      {isMac && (
                        <PermissionChip
                          label="Accessibility"
                          detail="types into apps"
                          granted={axGranted}
                          onGrant={() => onRequestPermission("accessibility")}
                        />
                      )}
                    </div>
                  )}

                  <div className="mt-2.5">
                    <OwnerVoiceEnrollment
                      compact
                      micGranted={micGranted}
                      onRequestMicPermission={() => onRequestPermission("microphone")}
                      initialStatus={ownerVoiceStatus}
                      onStatusChange={setOwnerVoiceStatus}
                    />
                  </div>

                  <div className="mt-3 flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      data-testid="welcome-try-voice"
                      onClick={handleTryVoiceAction}
                      className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-[11.5px] font-semibold transition ${
                        isListening
                          ? "border-rose-400/45 bg-rose-500/20 text-rose-100 hover:bg-rose-500/30"
                          : "border-sky-400/45 bg-sky-500/20 text-sky-50 hover:bg-sky-500/30"
                      }`}
                    >
                      <Mic className={`h-3.5 w-3.5 ${isListening ? "animate-pulse" : ""}`} />
                      <span>
                        {isListening
                          ? "Listening… click to stop"
                          : `Try Voice Type (${pttHotkeyLabel})`}
                      </span>
                    </button>

                    {!wrapupShown && (
                      <button
                        type="button"
                        onClick={() => handleShowWrapup()}
                        className="inline-flex items-center gap-1 rounded-xl border border-white/10 bg-white/[0.04] px-2.5 py-1.5 text-[11px] font-medium text-slate-300 transition hover:bg-white/10 hover:text-white"
                      >
                        <span>Next</span>
                        <ArrowRight className="h-3 w-3" />
                      </button>
                    )}
                  </div>

                  {triedVoice && (
                    <div className="mt-2.5 flex items-center justify-between gap-2 rounded-xl border border-emerald-400/25 bg-emerald-500/10 px-2.5 py-1.5 text-[11px] text-emerald-200">
                      <span className="inline-flex items-center gap-1.5">
                        <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                        <span>
                          {isListening
                            ? "Mic is live — speak into any focused app!"
                            : "Voice Type is ready whenever you need it."}
                        </span>
                      </span>
                      <button
                        type="button"
                        onClick={onComplete}
                        className="shrink-0 font-semibold text-emerald-100 underline-offset-2 hover:underline"
                      >
                        Done
                      </button>
                    </div>
                  )}

                  <div className="mt-2.5 flex flex-wrap items-center gap-1.5 border-t border-white/[0.07] pt-2 text-[10px] text-slate-400">
                    <span>Also try:</span>
                    {otherGoals.map((g) => (
                      <button
                        key={g}
                        type="button"
                        onClick={() => handleSelectGoal(g)}
                        className="rounded-md bg-white/[0.05] px-2 py-0.5 text-slate-300 transition hover:bg-white/12 hover:text-white"
                      >
                        {GOAL_META[g].label}
                      </button>
                    ))}
                  </div>
                </div>
              );
            }

            if (msg.goal === "screen") {
              return (
                <div
                  key={msg.id}
                  data-testid="welcome-guide-screen"
                  className="rounded-2xl border border-white/10 bg-[#141923] p-3.5 text-left"
                >
                  <div className="flex items-center gap-1.5 text-[11.5px] font-semibold text-indigo-200">
                    <Monitor className="h-3.5 w-3.5 text-indigo-400" />
                    <span>Ask about your screen</span>
                  </div>
                  <p className="mt-1.5 text-[11.5px] leading-relaxed text-slate-300">
                    Press{" "}
                    <kbd className="rounded border border-white/15 bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-slate-100">
                      {captureAskHotkeyLabel}
                    </kbd>{" "}
                    or type below anytime. I read the active window and answer concisely without
                    leaving your app.
                    {primaryNeedsApiKey && (
                      <span className="mt-1 block text-[10.5px] text-slate-400">
                        Runs privately with built-in local AI by default — add a cloud API key
                        anytime for deeper vision answers.
                      </span>
                    )}
                  </p>

                  {permissions && isMac && (
                    <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                      <PermissionChip
                        label="Screen Recording"
                        granted={screenGranted}
                        onGrant={() => onRequestPermission("screenRecording")}
                      />
                      {!screenGranted && (
                        <button
                          type="button"
                          onClick={onRestartApp}
                          className="inline-flex items-center gap-1 rounded-lg border border-white/12 bg-white/[0.05] px-2 py-1 text-[10px] font-medium text-slate-200 transition hover:bg-white/12"
                        >
                          <RotateCcw className="h-2.5 w-2.5" />
                          <span>Restart after enabling</span>
                        </button>
                      )}
                    </div>
                  )}

                  <div className="mt-3 flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      data-testid="welcome-try-screen"
                      onClick={() => handleTryScreenAction("What am I looking at right now?")}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-400/45 bg-indigo-500/20 px-3 py-1.5 text-[11.5px] font-semibold text-indigo-50 transition hover:bg-indigo-500/30"
                    >
                      <Sparkles className="h-3.5 w-3.5" />
                      <span>Try: “What am I looking at?”</span>
                    </button>

                    {!wrapupShown && (
                      <button
                        type="button"
                        onClick={() => handleShowWrapup()}
                        className="inline-flex items-center gap-1 rounded-xl border border-white/10 bg-white/[0.04] px-2.5 py-1.5 text-[11px] font-medium text-slate-300 transition hover:bg-white/10 hover:text-white"
                      >
                        <span>Next</span>
                        <ArrowRight className="h-3 w-3" />
                      </button>
                    )}
                  </div>

                  <div className="mt-2.5 flex flex-wrap items-center gap-1.5 border-t border-white/[0.07] pt-2 text-[10px] text-slate-400">
                    <span>Also try:</span>
                    {otherGoals.map((g) => (
                      <button
                        key={g}
                        type="button"
                        onClick={() => handleSelectGoal(g)}
                        className="rounded-md bg-white/[0.05] px-2 py-0.5 text-slate-300 transition hover:bg-white/12 hover:text-white"
                      >
                        {GOAL_META[g].label}
                      </button>
                    ))}
                  </div>
                </div>
              );
            }

            // msg.goal === "calls"
            return (
              <div
                key={msg.id}
                data-testid="welcome-guide-calls"
                className="rounded-2xl border border-white/10 bg-[#141923] p-3.5 text-left"
              >
                <div className="flex items-center gap-1.5 text-[11.5px] font-semibold text-emerald-200">
                  <Headphones className="h-3.5 w-3.5 text-emerald-400" />
                  <span>Transcribe calls &amp; work locally</span>
                </div>
                <p className="mt-1.5 text-[11.5px] leading-relaxed text-slate-300">
                  Capture live captions from Zoom, Meet, or videos on your Mac without any meeting
                  bot joining. Highlight any line to ask follow-ups or save a transcript.
                </p>

                {permissions && (
                  <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                    {isMac && (
                      <PermissionChip
                        label="Screen & System Audio"
                        granted={screenGranted}
                        onGrant={() => onRequestPermission("screenRecording")}
                      />
                    )}
                    <PermissionChip
                      label="Microphone"
                      granted={micGranted}
                      onGrant={() => onRequestPermission("microphone")}
                    />
                  </div>
                )}

                <div className="mt-3 flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    data-testid="welcome-try-calls"
                    onClick={handleTryCallsAction}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-400/45 bg-emerald-500/20 px-3 py-1.5 text-[11.5px] font-semibold text-emerald-50 transition hover:bg-emerald-500/30"
                  >
                    <Headphones className="h-3.5 w-3.5" />
                    <span>{triedCalls ? "Transcript Drawer Open" : "Open Live Transcript"}</span>
                  </button>

                  {!wrapupShown && (
                    <button
                      type="button"
                      onClick={() => handleShowWrapup()}
                      className="inline-flex items-center gap-1 rounded-xl border border-white/10 bg-white/[0.04] px-2.5 py-1.5 text-[11px] font-medium text-slate-300 transition hover:bg-white/10 hover:text-white"
                    >
                      <span>Next</span>
                      <ArrowRight className="h-3 w-3" />
                    </button>
                  )}
                </div>

                <div className="mt-2.5 flex flex-wrap items-center gap-1.5 border-t border-white/[0.07] pt-2 text-[10px] text-slate-400">
                  <span>Also try:</span>
                  {otherGoals.map((g) => (
                    <button
                      key={g}
                      type="button"
                      onClick={() => handleSelectGoal(g)}
                      className="rounded-md bg-white/[0.05] px-2 py-0.5 text-slate-300 transition hover:bg-white/12 hover:text-white"
                    >
                      {GOAL_META[g].label}
                    </button>
                  ))}
                </div>
              </div>
            );
          }

          if (msg.kind === "reply") {
            return (
              <div
                key={msg.id}
                className="rounded-2xl border border-white/10 bg-[#141923] p-3.5 text-left"
              >
                {msg.title && (
                  <div className="text-[11.5px] font-semibold text-slate-100">{msg.title}</div>
                )}
                <p
                  className={`${msg.title ? "mt-1" : ""} text-[11.5px] leading-relaxed text-slate-300`}
                >
                  {msg.body}
                </p>

                {msg.runPromptText && (
                  <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => {
                        onComplete();
                        onTryScreenAsk(msg.runPromptText);
                      }}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-sky-400/40 bg-sky-500/20 px-3 py-1.5 text-[11px] font-semibold text-sky-50 transition hover:bg-sky-500/30"
                    >
                      <Sparkles className="h-3 w-3" />
                      <span>Ask HUD with my screen</span>
                    </button>
                  </div>
                )}

                {msg.suggestGoals && (
                  <div className="mt-2.5 flex flex-wrap gap-1.5">
                    {ALL_GOALS.map((goal) => (
                      <button
                        key={goal}
                        type="button"
                        onClick={() => handleSelectGoal(goal)}
                        className="rounded-lg border border-white/12 bg-white/[0.05] px-2.5 py-1 text-[10.5px] font-medium text-slate-200 transition hover:border-sky-400/40 hover:bg-sky-500/15 hover:text-sky-100"
                      >
                        {GOAL_META[goal].label}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            );
          }

          // msg.kind === "wrapup"
          return (
            <div
              key={msg.id}
              data-testid="welcome-wrapup"
              className="rounded-2xl border border-white/10 bg-[#141923] p-3.5 text-left"
            >
              <div className="flex items-center gap-1.5 text-[11.5px] font-semibold text-slate-100">
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
                <span>One quick choice before you go</span>
              </div>
              <p className="mt-1.5 text-[11.5px] leading-relaxed text-slate-300">
                {msg.reason ??
                  "Want to keep everything 100% local on your machine, or connect a cloud model for deeper screen answers?"}
              </p>

              <div className="mt-3 flex flex-col gap-1.5">
                {!ownerVoiceStatus?.enrolled && (
                  showWrapupVoiceEnroll ? (
                    <OwnerVoiceEnrollment
                      compact
                      micGranted={micGranted}
                      onRequestMicPermission={() => onRequestPermission("microphone")}
                      initialStatus={ownerVoiceStatus}
                      onStatusChange={setOwnerVoiceStatus}
                    />
                  ) : (
                    <button
                      type="button"
                      data-testid="welcome-wrapup-enroll-voice"
                      onClick={() => setShowWrapupVoiceEnroll(true)}
                      className="flex items-center justify-between gap-2 rounded-xl border border-sky-400/30 bg-sky-500/12 px-3 py-2 text-[11.5px] font-medium text-sky-100 transition hover:bg-sky-500/20"
                    >
                      <span className="inline-flex items-center gap-1.5">
                        <Mic className="h-3.5 w-3.5 text-sky-300" />
                        <span>Enroll my voice (~10s · Voice Lock &amp; fine-tuning)</span>
                      </span>
                      <ArrowRight className="h-3 w-3 text-sky-300" />
                    </button>
                  )
                )}

                <button
                  type="button"
                  data-testid="welcome-finish-local"
                  onClick={onComplete}
                  className="flex items-center justify-between gap-2 rounded-xl border border-emerald-400/35 bg-emerald-500/15 px-3 py-2 text-[11.5px] font-semibold text-emerald-100 transition hover:bg-emerald-500/25"
                >
                  <span>Keep 100% local &amp; start</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>

                <button
                  type="button"
                  data-testid="welcome-add-api-key"
                  onClick={() => {
                    onComplete();
                    onOpenModelSettings();
                  }}
                  className="flex items-center justify-between gap-2 rounded-xl border border-white/12 bg-white/[0.05] px-3 py-2 text-[11.5px] font-medium text-slate-200 transition hover:bg-white/10"
                >
                  <span className="inline-flex items-center gap-1.5">
                    <KeyRound className="h-3.5 w-3.5 text-sky-300" />
                    <span>Add API Key (OpenAI / Anthropic / Gemini)</span>
                  </span>
                  <ArrowRight className="h-3 w-3 text-slate-400" />
                </button>

                {orcaSessionLabel && onUseOrcaSession && (
                  <button
                    type="button"
                    onClick={() => {
                      onComplete();
                      onUseOrcaSession();
                    }}
                    className="flex items-center justify-between gap-2 rounded-xl border border-sky-400/30 bg-sky-500/12 px-3 py-2 text-[11.5px] font-medium text-sky-100 transition hover:bg-sky-500/20"
                  >
                    <span className="inline-flex items-center gap-1.5 truncate">
                      <Terminal className="h-3.5 w-3.5 shrink-0 text-sky-300" />
                      <span className="truncate">Connect to {orcaSessionLabel}</span>
                    </span>
                    <ArrowRight className="h-3 w-3 shrink-0 text-sky-300" />
                  </button>
                )}

                {detectedMcpClientNames.length > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      onComplete();
                      onOpenAgentsSettings();
                    }}
                    className="flex items-center justify-between gap-2 rounded-xl border border-white/10 bg-white/[0.03] px-3 py-1.5 text-[11px] font-medium text-slate-300 transition hover:bg-white/[0.08] hover:text-white"
                  >
                    <span className="inline-flex items-center gap-1.5 truncate">
                      <Plug className="h-3.5 w-3.5 shrink-0 text-purple-300" />
                      <span className="truncate">
                        Wire MCP for {detectedMcpClientNames.slice(0, 2).join(", ")}
                      </span>
                    </span>
                    <ArrowRight className="h-3 w-3 shrink-0 text-slate-400" />
                  </button>
                )}
              </div>
            </div>
          );
        })}
        <div ref={bottomRef} />
      </div>
    );
  })
);
