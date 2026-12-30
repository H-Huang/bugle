import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowUpRight,
  Bell,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Clock,
  EyeOff,
  FastForward,
  Flame,
  GripVertical,
  Loader2,
  Mic,
  MicOff,
  Minimize2,
  Pause,
  Play,
  RotateCcw,
  Send,
  Settings,
  Sparkles,
  Terminal,
  Video,
  X,
} from "lucide-react";
import {
  ATTENTION_ITEMS,
  DICTATION_AGENT_REPLY,
  DICTATION_SCRIPT_WORDS,
  EXPLAIN_CODE_LINES,
  EXPLAIN_SNIPPETS,
  MEETING_AI_CARDS,
  MEETING_TURNS,
  SHOWCASE_SCENARIOS,
  type DemoAttentionItem,
  type DemoAttentionPriority,
  type ShowcaseScenarioId,
} from "./showcaseData";

/* -------------------------------------------------------------------------- */
/* Helpers                                                                    */
/* -------------------------------------------------------------------------- */

function renderInlineMarkdown(text: string): React.ReactNode {
  const lines = text.split("\n");
  return lines.map((line, lineIdx) => {
    const tokens = line.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
    return (
      <React.Fragment key={lineIdx}>
        {tokens.map((tok, i) => {
          if (tok.startsWith("**") && tok.endsWith("**")) {
            return <strong key={i}>{tok.slice(2, -2)}</strong>;
          }
          if (tok.startsWith("`") && tok.endsWith("`")) {
            return (
              <code key={i} className="bshow-inline-code">
                {tok.slice(1, -1)}
              </code>
            );
          }
          return <React.Fragment key={i}>{tok}</React.Fragment>;
        })}
        {lineIdx < lines.length - 1 && <br />}
      </React.Fragment>
    );
  });
}

/* -------------------------------------------------------------------------- */
/* Exact replica of Bugle's AutoSendRing SVG                                  */
/* -------------------------------------------------------------------------- */

function DemoAutoSendRing({
  progress,
  remainingSecs,
  armedOnly = false,
  size = 28,
}: {
  progress: number;
  remainingSecs: number;
  armedOnly?: boolean;
  size?: number;
}) {
  const strokeWidth = 2.5;
  const radius = (size - strokeWidth * 2) / 2;
  const circumference = 2 * Math.PI * radius;
  const clamped = Math.max(0, Math.min(1, progress));
  const dashOffset = armedOnly ? 0 : circumference * (1 - clamped);
  const urgent = !armedOnly && remainingSecs <= 0.7;

  const trackColor = armedOnly ? "rgba(6, 78, 59, 0.9)" : "rgba(12, 74, 110, 0.9)";
  const strokeColor = armedOnly
    ? "#34d399"
    : urgent
      ? "#fcd34d"
      : "#38bdf8";

  return (
    <span
      className="bshow-ring"
      style={{ width: size, height: size }}
      aria-label={
        armedOnly
          ? "Armed to submit on switch"
          : `Auto-sending in ${remainingSecs.toFixed(1)} seconds`
      }
    >
      <svg
        width={size}
        height={size}
        viewBox={`0 0 ${size} ${size}`}
        style={{ transform: "rotate(-90deg)" }}
      >
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke={trackColor}
          strokeWidth={strokeWidth}
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke={strokeColor}
          strokeWidth={strokeWidth}
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={dashOffset}
          style={{ transition: "stroke-dashoffset 100ms linear" }}
        />
      </svg>
      <span className="bshow-ring-label">
        {armedOnly ? (
          <Send size={10} color="#a7f3d0" />
        ) : (
          <span
            className="bshow-ring-num"
            style={{ color: urgent ? "#fde68a" : "#e0f2fe" }}
          >
            {remainingSecs.toFixed(1)}
          </span>
        )}
      </span>
    </span>
  );
}

/* -------------------------------------------------------------------------- */
/* Compact animated voice waveform bars                                       */
/* -------------------------------------------------------------------------- */

function DemoWaveform({ active }: { active: boolean }) {
  const [tick, setTick] = useState(0);

  useEffect(() => {
    if (!active) return;
    const id = window.setInterval(() => setTick((t) => t + 1), 110);
    return () => window.clearInterval(id);
  }, [active]);

  const bars = 14;
  return (
    <span className="bshow-wave" aria-hidden="true">
      {Array.from({ length: bars }, (_, idx) => {
        const wave = active
          ? 0.22 +
            0.78 *
              Math.abs(
                Math.sin((tick + idx * 0.65) * 0.85) *
                  Math.cos((tick * 0.4 + idx) * 0.55)
              )
          : 0.16;
        return (
          <span
            key={idx}
            className="bshow-wave-bar"
            data-active={active}
            style={{
              transform: `scaleY(${wave.toFixed(2)})`,
              opacity: active ? 0.45 + wave * 0.55 : 0.3,
            }}
          />
        );
      })}
    </span>
  );
}

/* -------------------------------------------------------------------------- */
/* Main Interactive App Showcase                                              */
/* -------------------------------------------------------------------------- */

type DictationPhase =
  | "idle"
  | "speaking"
  | "countdown"
  | "sent"
  | "sent_switch"
  | "cancelled";

export default function InteractiveAppShowcase({
  initialScenario = "dictation",
}: {
  initialScenario?: ShowcaseScenarioId;
}) {
  const [scenario, setScenario] = useState<ShowcaseScenarioId>(initialScenario);
  const [isPlaying, setIsPlaying] = useState(true);
  const [stealthMode, setStealthMode] = useState(false);

  /* --- Scenario 1: Dictation + Smart Auto-Submit state --- */
  const [dictationPhase, setDictationPhase] =
    useState<DictationPhase>("speaking");
  const [spokenCount, setSpokenCount] = useState(0);
  const [countdownMsLeft, setCountdownMsLeft] = useState(2200);
  const [autoSubmitMode, setAutoSubmitMode] = useState<"timed" | "switchOnly">(
    "timed"
  );
  const [voiceActionMode, setVoiceActionMode] = useState<"type" | "ask">("type");
  const [agentReplyCount, setAgentReplyCount] = useState(0);
  const COUNTDOWN_TOTAL_MS = 2200;

  /* --- Scenario 2: Attention Queue & Auto-Next state --- */
  const [queueItems, setQueueItems] =
    useState<DemoAttentionItem[]>(ATTENTION_ITEMS);
  const [selectedQueueIdx, setSelectedQueueIdx] = useState(0);
  const [focusedWorktreeId, setFocusedWorktreeId] = useState("att-1");
  const [autoNextEnabled, setAutoNextEnabled] = useState(true);
  const [resolvedMap, setResolvedMap] = useState<Record<string, string>>({});
  const [autoNextBanner, setAutoNextBanner] = useState<string | null>(null);

  /* --- Scenario 3: Highlight -> Explain Anchor Pill state --- */
  const [activeSnippetId, setActiveSnippetId] = useState<string>("refresh-race");
  const [pillStage, setPillStage] = useState<
    "idle" | "pill" | "thinking" | "answered"
  >("pill");
  const [activeFollowupIdx, setActiveFollowupIdx] = useState<number | null>(
    null
  );
  const [streamedExplainChars, setStreamedExplainChars] = useState(0);

  /* --- Scenario 4: Live Call Copilot state --- */
  const [visibleTurnCount, setVisibleTurnCount] = useState(1);
  const [meetingAiMode, setMeetingAiMode] = useState<"none" | "ask" | "recap">(
    "none"
  );

  const timerRef = useRef<number | null>(null);

  const clearTimer = () => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  };

  /* Reset scenario state cleanly when switching tabs or clicking Replay */
  const resetScenario = (target: ShowcaseScenarioId, autoPlay = true) => {
    clearTimer();
    setIsPlaying(autoPlay);
    if (target === "dictation") {
      setDictationPhase(autoPlay ? "speaking" : "idle");
      setSpokenCount(0);
      setCountdownMsLeft(COUNTDOWN_TOTAL_MS);
      setAgentReplyCount(0);
      setVoiceActionMode("type");
    } else if (target === "attention") {
      setQueueItems(ATTENTION_ITEMS);
      setSelectedQueueIdx(0);
      setFocusedWorktreeId("att-1");
      setAutoNextEnabled(true);
      setResolvedMap({});
      setAutoNextBanner(null);
    } else if (target === "explain") {
      setActiveSnippetId("refresh-race");
      setPillStage("pill");
      setActiveFollowupIdx(null);
      setStreamedExplainChars(0);
    } else if (target === "meeting") {
      setVisibleTurnCount(1);
      setMeetingAiMode("none");
    }
  };

  const handleSelectScenario = (next: ShowcaseScenarioId) => {
    setScenario(next);
    resetScenario(next, true);
  };

  /* ------------------------------------------------------------------------ */
  /* Scripted Playback Engines                                                */
  /* ------------------------------------------------------------------------ */

  // Scenario 1: Voice Typing -> Smart Turn Countdown -> Auto-Submit
  useEffect(() => {
    if (scenario !== "dictation" || !isPlaying) return;

    if (dictationPhase === "idle") {
      timerRef.current = window.setTimeout(() => {
        setSpokenCount(0);
        setAgentReplyCount(0);
        setCountdownMsLeft(COUNTDOWN_TOTAL_MS);
        setDictationPhase("speaking");
      }, 300);
      return clearTimer;
    }

    if (dictationPhase === "speaking") {
      if (spokenCount < DICTATION_SCRIPT_WORDS.length) {
        timerRef.current = window.setTimeout(() => {
          setSpokenCount((c) => c + 1);
        }, 190);
      } else {
        timerRef.current = window.setTimeout(() => {
          setCountdownMsLeft(COUNTDOWN_TOTAL_MS);
          setDictationPhase("countdown");
        }, 320);
      }
      return clearTimer;
    }

    if (dictationPhase === "countdown") {
      if (autoSubmitMode === "switchOnly") {
        // Stay armed in switch-only mode so user can click Switch-to-Submit or Send now
        return;
      }
      if (countdownMsLeft > 0) {
        timerRef.current = window.setTimeout(() => {
          setCountdownMsLeft((ms) => Math.max(0, ms - 100));
        }, 100);
      } else {
        setDictationPhase("sent");
      }
      return clearTimer;
    }

    if (dictationPhase === "sent" || dictationPhase === "sent_switch") {
      if (agentReplyCount < DICTATION_AGENT_REPLY.length) {
        timerRef.current = window.setTimeout(() => {
          setAgentReplyCount((c) => c + 1);
        }, 420);
        return clearTimer;
      }
    }
  }, [
    scenario,
    isPlaying,
    dictationPhase,
    spokenCount,
    countdownMsLeft,
    autoSubmitMode,
    agentReplyCount,
  ]);

  // Scenario 2: Scripted Attention Queue auto-demo
  useEffect(() => {
    if (scenario !== "attention" || !isPlaying) return;
    if (queueItems.length === 0) return;
    // Gently highlight the first jump if nothing has been resolved yet
    if (Object.keys(resolvedMap).length === 0 && !autoNextBanner) {
      timerRef.current = window.setTimeout(() => {
        setAutoNextBanner("Ready — click Jump & Talk (⌥]) or Resolve & Auto-Next");
      }, 900);
      return clearTimer;
    }
  }, [scenario, isPlaying, queueItems.length, resolvedMap, autoNextBanner]);

  // Scenario 3: Scripted Explain Pill -> Thinking -> Streamed Local Answer
  const activeSnippet = useMemo(
    () =>
      EXPLAIN_SNIPPETS.find((s) => s.id === activeSnippetId) ??
      EXPLAIN_SNIPPETS[0],
    [activeSnippetId]
  );

  const currentExplainAnswer =
    activeFollowupIdx !== null
      ? activeSnippet.followups[activeFollowupIdx]?.answer ??
        activeSnippet.answer
      : activeSnippet.answer;

  const currentExplainQuestion =
    activeFollowupIdx !== null
      ? activeSnippet.followups[activeFollowupIdx]?.question ??
        activeSnippet.question
      : activeSnippet.question;

  useEffect(() => {
    if (scenario !== "explain") return;

    if (isPlaying && pillStage === "pill") {
      timerRef.current = window.setTimeout(() => {
        setPillStage("thinking");
        setStreamedExplainChars(0);
      }, 1300);
      return clearTimer;
    }

    if (pillStage === "thinking") {
      timerRef.current = window.setTimeout(() => {
        setPillStage("answered");
        setStreamedExplainChars(14);
      }, 520);
      return clearTimer;
    }

    if (
      pillStage === "answered" &&
      streamedExplainChars < currentExplainAnswer.length
    ) {
      timerRef.current = window.setTimeout(() => {
        setStreamedExplainChars((n) =>
          Math.min(currentExplainAnswer.length, n + 16)
        );
      }, 28);
      return clearTimer;
    }
  }, [
    scenario,
    isPlaying,
    pillStage,
    streamedExplainChars,
    currentExplainAnswer,
  ]);

  // Scenario 4: Scripted Diarized Call Transcript
  useEffect(() => {
    if (scenario !== "meeting" || !isPlaying) return;
    if (visibleTurnCount < MEETING_TURNS.length) {
      timerRef.current = window.setTimeout(() => {
        setVisibleTurnCount((c) => c + 1);
      }, 1450);
      return clearTimer;
    }
    if (meetingAiMode === "none") {
      timerRef.current = window.setTimeout(() => {
        setMeetingAiMode("ask");
      }, 950);
      return clearTimer;
    }
  }, [scenario, isPlaying, visibleTurnCount, meetingAiMode]);

  /* ------------------------------------------------------------------------ */
  /* Derived HUD chrome state                                                 */
  /* ------------------------------------------------------------------------ */

  const spokenText = DICTATION_SCRIPT_WORDS.slice(0, spokenCount).join(" ");

  const activeQueueItem =
    queueItems[Math.min(selectedQueueIdx, Math.max(0, queueItems.length - 1))] ??
    null;

  const focusedThread =
    ATTENTION_ITEMS.find((it) => it.id === focusedWorktreeId) ??
    ATTENTION_ITEMS[0];

  const hudBorderTone = useMemo(() => {
    if (stealthMode) return "stealth";
    if (scenario === "dictation" && dictationPhase === "speaking")
      return "listening";
    if (scenario === "meeting") return "meeting";
    if (scenario === "attention") return "attention";
    return "default";
  }, [stealthMode, scenario, dictationPhase]);

  const focusedAppInfo = useMemo(() => {
    if (scenario === "dictation") {
      return {
        app: "Orca",
        primary: "acme-api",
        secondary: "fix-empty-input",
        badge: null as string | null,
      };
    }
    if (scenario === "attention") {
      return {
        app: focusedThread.appName,
        primary: focusedThread.contextPrimary,
        secondary: focusedThread.contextSecondary,
        badge: null as string | null,
      };
    }
    if (scenario === "explain") {
      return {
        app: "VS Code",
        primary: "src/auth.ts",
        secondary: "acme-api",
        badge: null as string | null,
      };
    }
    return {
      app: "Zoom",
      primary: "Architecture Sync",
      secondary: "3 speakers",
      badge: "Meeting",
    };
  }, [scenario, focusedThread]);

  const handleJumpAttention = (item: DemoAttentionItem) => {
    setFocusedWorktreeId(item.id);
    setAutoNextBanner(`Focused ${item.subtitle} — mic armed for voice reply`);
  };

  const handleResolveAttention = (item: DemoAttentionItem) => {
    setResolvedMap((prev) => ({ ...prev, [item.id]: item.resolvedLine }));
    const remaining = queueItems.filter((q) => q.id !== item.id);
    setQueueItems(remaining);
    setSelectedQueueIdx(0);
    if (autoNextEnabled && remaining.length > 0) {
      const next = remaining[0];
      setFocusedWorktreeId(next.id);
      setAutoNextBanner(
        `Auto-next jumped to ${next.subtitle} (${next.priority})`
      );
    } else if (remaining.length === 0) {
      setAutoNextBanner("All caught up — Attention Queue clear!");
    } else {
      setAutoNextBanner(`Resolved ${item.subtitle} (Auto-next paused)`);
    }
  };

  const handleTriggerExplain = (snippetId: string) => {
    setIsPlaying(false);
    setActiveSnippetId(snippetId);
    setActiveFollowupIdx(null);
    setPillStage("pill");
    setStreamedExplainChars(0);
  };

  const handleExpandExplainPill = () => {
    setPillStage("thinking");
    setStreamedExplainChars(0);
  };

  const activeMeta =
    SHOWCASE_SCENARIOS.find((s) => s.id === scenario) ?? SHOWCASE_SCENARIOS[0];

  const priorityMeta = (p: DemoAttentionPriority) => {
    if (p === "blocked") {
      return { label: "Blocked", tone: "amber", Icon: AlertTriangle };
    }
    if (p === "urgent") {
      return { label: "Urgent", tone: "rose", Icon: Flame };
    }
    return { label: "Ready", tone: "emerald", Icon: CheckCircle2 };
  };

  return (
    <div className="bshow-root not-content">
      {/* Top Scenario Picker Tabs */}
      <div className="bshow-tabs" role="tablist" aria-label="Bugle UI demos">
        {SHOWCASE_SCENARIOS.map((item) => {
          const active = item.id === scenario;
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={active}
              className="bshow-tab"
              data-active={active}
              onClick={() => handleSelectScenario(item.id)}
            >
              <span className="bshow-tab-num">{item.badge}</span>
              <span className="bshow-tab-label">{item.label}</span>
            </button>
          );
        })}
      </div>

      {/* Playback & Context Controls Ribbon */}
      <div className="bshow-toolbar">
        <div className="bshow-toolbar-desc">
          <strong>{activeMeta.label}:</strong> {activeMeta.shortDesc}
        </div>
        <div className="bshow-toolbar-actions">
          <button
            type="button"
            className="bshow-ctrl-btn"
            onClick={() => setIsPlaying((p) => !p)}
            title={isPlaying ? "Pause scripted demo" : "Resume scripted demo"}
          >
            {isPlaying ? <Pause size={13} /> : <Play size={13} />}
            <span>{isPlaying ? "Pause" : "Play"}</span>
          </button>
          <button
            type="button"
            className="bshow-ctrl-btn"
            onClick={() => resetScenario(scenario, true)}
            title="Replay this scenario from the start"
          >
            <RotateCcw size={13} />
            <span>Replay</span>
          </button>
          <a className="bshow-doc-link" href={activeMeta.docHref}>
            {activeMeta.docLabel}
          </a>
        </div>
      </div>

      {/* Simulated macOS Desktop Stage */}
      <div className="bshow-stage" data-stealth={stealthMode}>
        {/* Simulated macOS Menu Bar */}
        <div className="bshow-menubar">
          <div className="bshow-menubar-left">
            <span className="bshow-menubar-dot" />
            <span className="bshow-menubar-app">{focusedAppInfo.app}</span>
            <span className="bshow-menubar-item">File</span>
            <span className="bshow-menubar-item">Edit</span>
            <span className="bshow-menubar-item">View</span>
          </div>
          <div className="bshow-menubar-right">
            <span className="bshow-menubar-pill">
              <span className="bshow-rec-dot" />
              Bugle Local · 100% On-Device
            </span>
            <span>Tue 10:15 AM</span>
          </div>
        </div>

        {/* Desktop Canvas: Target Workspace (left) + Floating Bugle HUD (right) */}
        <div className="bshow-desktop">
          {/* ============================================================== */}
          {/* LEFT: Simulated Target App Window                              */}
          {/* ============================================================== */}
          <div className="bshow-workspace">
            {/* macOS Window Chrome */}
            <div className="bshow-win-bar">
              <div className="bshow-traffic" aria-hidden="true">
                <span className="bshow-tl-r" />
                <span className="bshow-tl-y" />
                <span className="bshow-tl-g" />
              </div>
              <div className="bshow-win-title">
                {scenario === "dictation" && (
                  <>
                    <Terminal size={12} />
                    <span>Orca — acme-api / fix-empty-input</span>
                  </>
                )}
                {scenario === "attention" && (
                  <>
                    <Terminal size={12} />
                    <span>
                      Orca — {focusedThread.subtitle} ({queueItems.length}{" "}
                      waiting)
                    </span>
                  </>
                )}
                {scenario === "explain" && (
                  <>
                    <Sparkles size={12} />
                    <span>VS Code — acme-api / src/auth.ts</span>
                  </>
                )}
                {scenario === "meeting" && (
                  <>
                    <Video size={12} />
                    <span>Zoom — Architecture Sync (No Meeting Bot)</span>
                  </>
                )}
              </div>
              <span className="bshow-win-tag">Synthetic Demo</span>
            </div>

            {/* Scenario 1 Workspace: Coding Agent Terminal */}
            {scenario === "dictation" && (
              <div className="bshow-term-body">
                <div className="bshow-term-line muted">
                  ● Coding Agent · acme-api (branch: fix-empty-input)
                </div>
                <div className="bshow-term-line muted">
                  Workspace clean · 14 files indexed · ready for instructions.
                </div>

                <div className="bshow-prompt-box" data-active={dictationPhase === "speaking"}>
                  <span className="bshow-prompt-caret">❯</span>
                  <span className="bshow-prompt-text">
                    {spokenText || (
                      <span className="bshow-prompt-placeholder">
                        Speak naturally — words stream here live…
                      </span>
                    )}
                    {(dictationPhase === "speaking" ||
                      dictationPhase === "countdown") && (
                      <span className="bshow-cursor" />
                    )}
                  </span>
                  {dictationPhase === "countdown" && (
                    <span className="bshow-prompt-badge">
                      {autoSubmitMode === "switchOnly"
                        ? "Armed · switch tab to send"
                        : `Smart Turn · ${(countdownMsLeft / 1000).toFixed(1)}s`}
                    </span>
                  )}
                  {(dictationPhase === "sent" ||
                    dictationPhase === "sent_switch") && (
                    <span className="bshow-prompt-badge ok">
                      {dictationPhase === "sent_switch"
                        ? "↵ Sent on switch"
                        : "↵ Auto-submitted"}
                    </span>
                  )}
                  {dictationPhase === "cancelled" && (
                    <span className="bshow-prompt-badge warn">
                      Ring cancelled — text kept
                    </span>
                  )}
                </div>

                {(dictationPhase === "sent" ||
                  dictationPhase === "sent_switch") && (
                  <div className="bshow-agent-reply">
                    {DICTATION_AGENT_REPLY.slice(0, agentReplyCount).map(
                      (line, idx) => (
                        <div
                          key={idx}
                          className={`bshow-term-line ${
                            line.startsWith("✓")
                              ? "ok"
                              : line.startsWith("✗")
                                ? "err"
                                : ""
                          }`}
                        >
                          {renderInlineMarkdown(line)}
                        </div>
                      )
                    )}
                  </div>
                )}

                {/* Interactive Try-It Controls */}
                <div className="bshow-try-bar">
                  <span className="bshow-try-label">Try it:</span>
                  <button
                    type="button"
                    className="bshow-try-chip"
                    data-active={autoSubmitMode === "timed"}
                    onClick={() => {
                      setAutoSubmitMode("timed");
                      if (dictationPhase === "countdown") {
                        setCountdownMsLeft(COUNTDOWN_TOTAL_MS);
                      }
                    }}
                  >
                    Slow ring + switch
                  </button>
                  <button
                    type="button"
                    className="bshow-try-chip"
                    data-active={autoSubmitMode === "switchOnly"}
                    onClick={() => setAutoSubmitMode("switchOnly")}
                  >
                    Switch / keyword only
                  </button>
                  {dictationPhase === "countdown" && (
                    <button
                      type="button"
                      className="bshow-try-chip accent"
                      onClick={() => {
                        setDictationPhase("sent_switch");
                        setAgentReplyCount(0);
                      }}
                    >
                      Simulate Switch Tab → Send
                    </button>
                  )}
                </div>
              </div>
            )}

            {/* Scenario 2 Workspace: Multi-Thread Agent Worktrees */}
            {scenario === "attention" && (
              <div className="bshow-att-workspace">
                <div className="bshow-wt-tabs">
                  {ATTENTION_ITEMS.map((wt) => {
                    const isActive = wt.id === focusedThread.id;
                    const isResolved = Boolean(resolvedMap[wt.id]);
                    const p = priorityMeta(wt.priority);
                    return (
                      <button
                        key={wt.id}
                        type="button"
                        className="bshow-wt-tab"
                        data-active={isActive}
                        onClick={() => setFocusedWorktreeId(wt.id)}
                      >
                        <span
                          className="bshow-wt-dot"
                          data-tone={isResolved ? "done" : p.tone}
                        />
                        <span>{wt.contextPrimary}</span>
                        <span className="bshow-wt-sub">
                          {wt.contextSecondary}
                        </span>
                      </button>
                    );
                  })}
                </div>

                <div className="bshow-term-body">
                  {focusedThread.terminalLines.map((ln, idx) => (
                    <div key={idx} className={`bshow-term-line ${ln.kind}`}>
                      {ln.text}
                    </div>
                  ))}
                  {resolvedMap[focusedThread.id] ? (
                    <div className="bshow-term-line ok">
                      {resolvedMap[focusedThread.id]}
                    </div>
                  ) : (
                    <div className="bshow-att-action-row">
                      <button
                        type="button"
                        className="bshow-try-chip accent"
                        onClick={() => handleResolveAttention(focusedThread)}
                      >
                        <Mic size={11} />
                        <span>
                          {focusedThread.actionPrompt}
                          {autoNextEnabled ? " → Auto-next" : ""}
                        </span>
                      </button>
                    </div>
                  )}
                  {autoNextBanner && (
                    <div className="bshow-autonext-toast">
                      <FastForward size={12} />
                      <span>{autoNextBanner}</span>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Scenario 3 Workspace: Code Editor + Floating ✨ Explain Pill */}
            {scenario === "explain" && (
              <div className="bshow-editor-wrap">
                <div className="bshow-editor-bar">
                  <span className="bshow-editor-hint">
                    Click a highlighted block to move the floating{" "}
                    <strong>✨ Explain</strong> pill:
                  </span>
                  <div className="bshow-editor-picks">
                    {EXPLAIN_SNIPPETS.map((sn) => (
                      <button
                        key={sn.id}
                        type="button"
                        className="bshow-try-chip"
                        data-active={sn.id === activeSnippet.id}
                        onClick={() => handleTriggerExplain(sn.id)}
                      >
                        {sn.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="bshow-code-area">
                  {EXPLAIN_CODE_LINES.map((code, idx) => {
                    const lineNo = idx + 1;
                    const highlighted =
                      lineNo >= activeSnippet.lineStart &&
                      lineNo <= activeSnippet.lineEnd;
                    return (
                      <div
                        key={lineNo}
                        className="bshow-code-line"
                        data-highlighted={highlighted}
                        onClick={() => {
                          const match = EXPLAIN_SNIPPETS.find(
                            (s) => lineNo >= s.lineStart && lineNo <= s.lineEnd
                          );
                          if (match) handleTriggerExplain(match.id);
                        }}
                      >
                        <span className="bshow-line-num">{lineNo}</span>
                        <span className="bshow-line-src">{code}</span>
                      </div>
                    );
                  })}

                  {/* Floating Anchor Pill / Expanded Popover overlaid on editor */}
                  {pillStage === "pill" && (
                    <div className="bshow-anchor-pill-pos">
                      <div className="bshow-anchor-pill">
                        <button
                          type="button"
                          className="bshow-anchor-pill-btn"
                          onClick={handleExpandExplainPill}
                        >
                          <Sparkles size={13} color="#818cf8" />
                          <span>Explain</span>
                        </button>
                        <button
                          type="button"
                          className="bshow-anchor-pill-x"
                          aria-label="Dismiss explain pill"
                          onClick={() => setPillStage("idle")}
                        >
                          <X size={11} />
                        </button>
                      </div>
                    </div>
                  )}

                  {(pillStage === "thinking" || pillStage === "answered") && (
                    <div className="bshow-anchor-popover">
                      <div className="bshow-anchor-pop-head">
                        <div className="bshow-anchor-pop-title">
                          <GripVertical size={12} color="#64748b" />
                          <Sparkles size={12} color="#818cf8" />
                          <span>VS Code · src/auth.ts</span>
                        </div>
                        <div className="bshow-anchor-pop-right">
                          {pillStage === "thinking" ? (
                            <span className="bshow-pop-badge thinking">
                              <Loader2 size={10} className="bshow-spin" />
                              Thinking
                            </span>
                          ) : (
                            <span className="bshow-pop-badge ready">
                              180ms · local Qwen3.5
                            </span>
                          )}
                          <button
                            type="button"
                            className="bshow-icon-xs"
                            title="Collapse to pill"
                            onClick={() => setPillStage("pill")}
                          >
                            <Minimize2 size={11} />
                          </button>
                          <button
                            type="button"
                            className="bshow-icon-xs"
                            title="Dismiss"
                            onClick={() => setPillStage("idle")}
                          >
                            <X size={11} />
                          </button>
                        </div>
                      </div>
                      <div className="bshow-anchor-pop-body">
                        <div className="bshow-anchor-quote">
                          “{activeSnippet.selectedText}”
                        </div>
                        <div className="bshow-anchor-q">
                          {currentExplainQuestion}
                        </div>
                        <div className="bshow-anchor-a">
                          {pillStage === "thinking" ? (
                            <span className="bshow-muted">
                              Analyzing highlighted lines locally…
                            </span>
                          ) : (
                            renderInlineMarkdown(
                              currentExplainAnswer.slice(
                                0,
                                streamedExplainChars
                              )
                            )
                          )}
                        </div>
                        {pillStage === "answered" &&
                          streamedExplainChars >= currentExplainAnswer.length && (
                            <div className="bshow-anchor-chips">
                              {activeSnippet.followups.map((fu, idx) => (
                                <button
                                  key={idx}
                                  type="button"
                                  className="bshow-followup-chip"
                                  data-active={activeFollowupIdx === idx}
                                  onClick={() => {
                                    setActiveFollowupIdx(idx);
                                    setPillStage("thinking");
                                    setStreamedExplainChars(0);
                                  }}
                                >
                                  <Sparkles size={10} />
                                  <span>{fu.question}</span>
                                </button>
                              ))}
                            </div>
                          )}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Scenario 4 Workspace: Video Call (No Bot) */}
            {scenario === "meeting" && (
              <div className="bshow-call-grid">
                {[
                  {
                    name: "Alice Chen",
                    initials: "AC",
                    role: "Backend Lead",
                    speaking:
                      MEETING_TURNS[visibleTurnCount - 1]?.speaker ===
                      "Alice Chen",
                  },
                  {
                    name: "Sam Taylor",
                    initials: "ST",
                    role: "Infra Engineer",
                    speaking:
                      MEETING_TURNS[visibleTurnCount - 1]?.speaker ===
                      "Sam Taylor",
                  },
                  {
                    name: "Alex Rivera",
                    initials: "AR",
                    role: "Product",
                    speaking: false,
                  },
                  {
                    name: "You (Local Mic)",
                    initials: "YO",
                    role: "Bugle Stealth HUD",
                    speaking:
                      MEETING_TURNS[visibleTurnCount - 1]?.speaker === "You",
                  },
                ].map((person) => (
                  <div
                    key={person.name}
                    className="bshow-call-tile"
                    data-speaking={person.speaking}
                  >
                    <div className="bshow-avatar">{person.initials}</div>
                    <div className="bshow-call-meta">
                      <span className="bshow-call-name">{person.name}</span>
                      <span className="bshow-call-role">{person.role}</span>
                    </div>
                    {person.speaking && (
                      <span className="bshow-speaking-pill">Speaking</span>
                    )}
                  </div>
                ))}
                <div className="bshow-call-footer">
                  <span>
                    Zero meeting bots · System audio + mic diarized locally
                  </span>
                  <button
                    type="button"
                    className="bshow-try-chip"
                    data-active={stealthMode}
                    onClick={() => setStealthMode((s) => !s)}
                  >
                    <EyeOff size={11} />
                    <span>
                      {stealthMode
                        ? "Stealth ON (invisible to screen share)"
                        : "Toggle Stealth Mode"}
                    </span>
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* ============================================================== */}
          {/* RIGHT: Floating Bugle HUD Overlay (Real App Visual Replica)    */}
          {/* ============================================================== */}
          <aside
            className="bshow-hud"
            data-border={hudBorderTone}
            aria-label="Bugle floating HUD preview"
          >
            {stealthMode && (
              <div className="bshow-stealth-ribbon">
                <EyeOff size={11} />
                <span>Stealth · Excluded from screen share &amp; capture</span>
              </div>
            )}

            {/* 1. Slim Top Dashcam Header */}
            <div className="bshow-hud-top">
              <div className="bshow-hud-top-left">
                <span className="bshow-hud-brand">
                  <span className="bshow-rec-dot" />
                  <span>Bugle</span>
                </span>
                <span
                  className="bshow-mic-pill"
                  data-live={
                    scenario === "dictation" && dictationPhase === "speaking"
                  }
                >
                  {scenario === "dictation" && dictationPhase === "speaking" ? (
                    <>
                      <Mic size={10} />
                      <span>Listening</span>
                    </>
                  ) : scenario === "meeting" ? (
                    <>
                      <Mic size={10} />
                      <span>Recording</span>
                    </>
                  ) : (
                    <>
                      <MicOff size={10} />
                      <span>Armed</span>
                    </>
                  )}
                </span>
              </div>
              <div className="bshow-hud-top-right">
                <button
                  type="button"
                  className="bshow-hud-icon-btn"
                  data-active={stealthMode}
                  title="Toggle Stealth Mode (exclude from screen capture)"
                  onClick={() => setStealthMode((s) => !s)}
                >
                  <EyeOff size={12} />
                </button>
                <button
                  type="button"
                  className="bshow-hud-icon-btn"
                  data-active={scenario === "attention"}
                  title="Attention Queue"
                  onClick={() => handleSelectScenario("attention")}
                >
                  <Bell size={12} />
                  {queueItems.length > 0 && (
                    <span className="bshow-hud-badge">{queueItems.length}</span>
                  )}
                </button>
                <span className="bshow-hud-icon-btn" aria-hidden="true">
                  <Settings size={12} />
                </span>
              </div>
            </div>

            {/* 2. Focused App Band */}
            <div
              className="bshow-app-band"
              data-mode={
                scenario === "meeting"
                  ? "meeting"
                  : voiceActionMode === "type"
                    ? "type"
                    : "ask"
              }
            >
              <button
                type="button"
                className="bshow-action-toggle"
                data-mode={voiceActionMode}
                title="Click to toggle Typing into vs Ask about"
                onClick={() =>
                  setVoiceActionMode((m) => (m === "type" ? "ask" : "type"))
                }
              >
                {voiceActionMode === "type" ? "⌨ Typing into" : "✦ Ask about"}
              </button>
              <span className="bshow-app-name">{focusedAppInfo.app}</span>
              <span className="bshow-sep">·</span>
              <span className="bshow-ctx-pill">
                <span className="bshow-ctx-dot" />
                <span>{focusedAppInfo.primary}</span>
              </span>
              {focusedAppInfo.badge && (
                <span className="bshow-scenario-badge">
                  {focusedAppInfo.badge}
                </span>
              )}
            </div>

            {/* 3. Attention Queue Strip (shown in Attention scenario) */}
            {scenario === "attention" && activeQueueItem && (
              <div
                className="bshow-att-strip"
                data-tone={priorityMeta(activeQueueItem.priority).tone}
              >
                <div className="bshow-att-head">
                  <div className="bshow-att-badges">
                    {(() => {
                      const meta = priorityMeta(activeQueueItem.priority);
                      const Icon = meta.Icon;
                      return (
                        <span className="bshow-prio-pill" data-tone={meta.tone}>
                          <Icon size={10} />
                          {meta.label}
                        </span>
                      );
                    })()}
                    <span className="bshow-src-pill">
                      {activeQueueItem.sourceLabel}
                    </span>
                    <span className="bshow-att-reason">
                      {activeQueueItem.reason}
                    </span>
                  </div>
                  <div className="bshow-att-pager">
                    <button
                      type="button"
                      aria-label="Previous attention item"
                      onClick={() =>
                        setSelectedQueueIdx(
                          (idx) =>
                            (idx - 1 + queueItems.length) % queueItems.length
                        )
                      }
                    >
                      <ChevronLeft size={11} />
                    </button>
                    <span>
                      {Math.min(selectedQueueIdx, queueItems.length - 1) + 1}/
                      {queueItems.length}
                    </span>
                    <button
                      type="button"
                      aria-label="Next attention item"
                      onClick={() =>
                        setSelectedQueueIdx(
                          (idx) => (idx + 1) % queueItems.length
                        )
                      }
                    >
                      <ChevronRight size={11} />
                    </button>
                  </div>
                </div>

                <div className="bshow-att-title">{activeQueueItem.title}</div>
                <div className="bshow-att-sub">{activeQueueItem.subtitle}</div>
                <div className="bshow-att-preview">
                  {renderInlineMarkdown(activeQueueItem.preview)}
                </div>

                <div className="bshow-att-actions">
                  <button
                    type="button"
                    className="bshow-jump-btn"
                    onClick={() => handleJumpAttention(activeQueueItem)}
                  >
                    <ArrowUpRight size={12} />
                    <span>Jump &amp; Talk</span>
                    <kbd>⌥]</kbd>
                  </button>
                  <button
                    type="button"
                    className="bshow-flow-btn"
                    data-enabled={autoNextEnabled}
                    onClick={() => setAutoNextEnabled((v) => !v)}
                  >
                    <FastForward size={10} />
                    <span>Auto-next · Orca</span>
                  </button>
                  <button
                    type="button"
                    className="bshow-snooze-btn"
                    onClick={() =>
                      setSelectedQueueIdx(
                        (idx) => (idx + 1) % queueItems.length
                      )
                    }
                  >
                    <Clock size={10} />
                    <span>15m</span>
                  </button>
                </div>
              </div>
            )}

            {/* 4. Main HUD Card Stream */}
            <div className="bshow-hud-body">
              {/* --- Scenario 1 Cards --- */}
              {scenario === "dictation" && (
                <>
                  <div className="bshow-wave-strip">
                    <DemoWaveform active={dictationPhase === "speaking"} />
                    <span className="bshow-wave-meta">
                      {dictationPhase === "speaking"
                        ? "Parakeet TDT · 42ms"
                        : dictationPhase === "countdown"
                          ? autoSubmitMode === "switchOnly"
                            ? "Armed · switch or say send"
                            : "Smart Turn · end-of-turn"
                          : "Ready · ⌥ Space"}
                    </span>
                  </div>

                  <article
                    className="bshow-card"
                    data-tone={
                      dictationPhase === "speaking"
                        ? "streaming"
                        : "dictation"
                    }
                  >
                    <div className="bshow-card-head">
                      <div className="bshow-card-head-left">
                        {dictationPhase === "speaking" ? (
                          <Loader2
                            size={13}
                            color="#fb7185"
                            className="bshow-spin"
                          />
                        ) : (
                          <Mic size={13} color="#34d399" />
                        )}
                        <span className="bshow-card-title">
                          {dictationPhase === "speaking"
                            ? "Live Dictation"
                            : "Dictation"}
                        </span>
                        {(dictationPhase === "sent" ||
                          dictationPhase === "sent_switch") && (
                          <span className="bshow-sent-pill">
                            <Check size={10} />
                            {dictationPhase === "sent_switch"
                              ? "Sent on switch"
                              : "Sent"}
                          </span>
                        )}
                      </div>
                      <span className="bshow-card-time">42ms</span>
                    </div>

                    <p className="bshow-card-text">
                      {spokenText || "Waiting for speech…"}
                    </p>

                    {dictationPhase === "countdown" && (
                      <div className="bshow-autosend-row">
                        <DemoAutoSendRing
                          progress={
                            1 - countdownMsLeft / COUNTDOWN_TOTAL_MS
                          }
                          remainingSecs={countdownMsLeft / 1000}
                          armedOnly={autoSubmitMode === "switchOnly"}
                        />
                        <div className="bshow-autosend-meta">
                          <span className="bshow-autosend-label">
                            {autoSubmitMode === "switchOnly"
                              ? "Switch tab or click Send"
                              : "Auto-submitting to Orca"}
                          </span>
                          <div className="bshow-autosend-btns">
                            <button
                              type="button"
                              className="bshow-mini-btn sky"
                              onClick={() => {
                                setDictationPhase("sent");
                                setAgentReplyCount(0);
                              }}
                            >
                              Send now <kbd>⌥↩</kbd>
                            </button>
                            <button
                              type="button"
                              className="bshow-mini-btn"
                              onClick={() => {
                                setDictationPhase("cancelled");
                                setIsPlaying(false);
                              }}
                            >
                              Cancel <kbd>Esc</kbd>
                            </button>
                          </div>
                        </div>
                      </div>
                    )}
                  </article>
                </>
              )}

              {/* --- Scenario 2 Cards --- */}
              {scenario === "attention" && (
                <>
                  {queueItems.length === 0 ? (
                    <article className="bshow-card" data-tone="dictation">
                      <div className="bshow-card-head">
                        <div className="bshow-card-head-left">
                          <CheckCircle2 size={13} color="#34d399" />
                          <span className="bshow-card-title">
                            Queue Cleared
                          </span>
                        </div>
                      </div>
                      <p className="bshow-card-text">
                        All 3 agent threads triaged. Hit <strong>Replay</strong>{" "}
                        above to run the Attention Queue again.
                      </p>
                    </article>
                  ) : (
                    <article className="bshow-card" data-tone="ai">
                      <div className="bshow-card-head">
                        <div className="bshow-card-head-left">
                          <Sparkles size={13} color="#38bdf8" />
                          <span className="bshow-card-title">
                            Hands-Free Flow
                          </span>
                        </div>
                        <span className="bshow-card-time">
                          {queueItems.length} waiting
                        </span>
                      </div>
                      <p className="bshow-card-text">
                        Click <strong>Jump &amp; Talk</strong> above or approve
                        the focused thread on the left to watch{" "}
                        <strong>Auto-next</strong> hop straight to the next
                        waiting agent.
                      </p>
                    </article>
                  )}
                </>
              )}

              {/* --- Scenario 3 Cards --- */}
              {scenario === "explain" && (
                <article className="bshow-card" data-tone="ai">
                  <div className="bshow-card-head">
                    <div className="bshow-card-head-left">
                      <Sparkles size={13} color="#818cf8" />
                      <span className="bshow-card-title">
                        Anchor Pill · Local Qwen3.5
                      </span>
                    </div>
                    <span className="bshow-card-time">0 cloud calls</span>
                  </div>
                  <p className="bshow-card-text">
                    Highlighting code in any editor spawns the floating{" "}
                    <strong>✨ Explain</strong> pill right beside your cursor.
                    Answers are saved here too so you can reopen or ask
                    follow-ups later.
                  </p>
                  {pillStage === "idle" && (
                    <button
                      type="button"
                      className="bshow-mini-btn sky"
                      style={{ marginTop: "0.45rem" }}
                      onClick={() => setPillStage("pill")}
                    >
                      Reopen ✨ Explain Pill
                    </button>
                  )}
                </article>
              )}

              {/* --- Scenario 4: Live Call Diarized Transcript Drawer --- */}
              {scenario === "meeting" && (
                <>
                  <div className="bshow-transcript-list">
                    {MEETING_TURNS.slice(0, visibleTurnCount).map((turn) => (
                      <div key={turn.id} className="bshow-turn">
                        <div className="bshow-turn-head">
                          <span
                            className="bshow-speaker"
                            data-self={turn.role === "self"}
                          >
                            {turn.speaker}
                          </span>
                          <span className="bshow-turn-time">{turn.time}</span>
                        </div>
                        <p className="bshow-turn-text">{turn.text}</p>
                      </div>
                    ))}
                  </div>

                  <div className="bshow-call-quick">
                    <button
                      type="button"
                      className="bshow-mini-btn sky"
                      data-active={meetingAiMode === "ask"}
                      onClick={() => setMeetingAiMode("ask")}
                    >
                      <Sparkles size={10} /> What to Ask
                    </button>
                    <button
                      type="button"
                      className="bshow-mini-btn"
                      data-active={meetingAiMode === "recap"}
                      onClick={() => setMeetingAiMode("recap")}
                    >
                      Catch me up
                    </button>
                  </div>

                  {meetingAiMode !== "none" && (
                    <article className="bshow-card" data-tone="ai">
                      <div className="bshow-card-head">
                        <div className="bshow-card-head-left">
                          <Sparkles size={13} color="#38bdf8" />
                          <span className="bshow-card-title">
                            {MEETING_AI_CARDS[meetingAiMode].title}
                          </span>
                        </div>
                        <span className="bshow-card-time">Private</span>
                      </div>
                      <p className="bshow-card-text">
                        {renderInlineMarkdown(
                          MEETING_AI_CARDS[meetingAiMode].body
                        )}
                      </p>
                    </article>
                  )}
                </>
              )}
            </div>
          </aside>
        </div>
      </div>
    </div>
  );
}
