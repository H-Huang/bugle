import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  ArrowUpRight,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  CornerDownLeft,
  FastForward,
  Ghost,
  GripVertical,
  Headphones,
  Inbox,
  Keyboard,
  Loader2,
  Mic,
  Minimize2,
  Monitor,
  Pause,
  Play,
  Plug,
  RotateCcw,
  Send,
  Settings,
  Sparkles,
  Terminal,
  Video,
  X,
} from "lucide-react";
import "./InteractiveAppShowcase.css";
import {
  AGENT_RUN_LINES,
  ATTENTION_QUEUE,
  CALL_AI_CARDS,
  CALL_TURNS,
  DICTATION_WORDS,
  EXPLAIN_ANSWER,
  EXPLAIN_CODE_LINES,
  EXPLAIN_FOLLOWUPS,
  MCP_CONTEXT_PILLS,
  MCP_TOOL_CALLS,
  WALKTHROUGH_STEPS,
  type CalloutSide,
  type WalkthroughStep,
} from "./showcaseData";

/* -------------------------------------------------------------------------- */
/* Helpers                                                                    */
/* -------------------------------------------------------------------------- */

function renderInline(text: string): React.ReactNode {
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
              <code key={i} className="bshow-code">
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
/* Exact AutoSendRing SVG                                                     */
/* -------------------------------------------------------------------------- */

function AutoSendRing({
  progress,
  remainingSecs,
  done = false,
  size = 28,
}: {
  progress: number;
  remainingSecs: number;
  done?: boolean;
  size?: number;
}) {
  const strokeWidth = 2.5;
  const radius = (size - strokeWidth * 2) / 2;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = done
    ? 0
    : circumference * (1 - Math.max(0, Math.min(1, progress)));
  const urgent = !done && remainingSecs <= 0.8;

  return (
    <span className="bshow-ring" style={{ width: size, height: size }}>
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
          stroke={done ? "rgba(6, 78, 59, 0.9)" : "rgba(12, 74, 110, 0.9)"}
          strokeWidth={strokeWidth}
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke={done ? "#34d399" : urgent ? "#fcd34d" : "#38bdf8"}
          strokeWidth={strokeWidth}
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={dashOffset}
          style={{ transition: "stroke-dashoffset 60ms linear, stroke 180ms ease" }}
        />
      </svg>
      <span
        className="bshow-ring-num"
        style={{ color: done ? "#a7f3d0" : urgent ? "#fde68a" : "#e0f2fe" }}
      >
        {done ? <Check size={11} /> : remainingSecs.toFixed(1)}
      </span>
    </span>
  );
}

/* -------------------------------------------------------------------------- */
/* 5-bar Audio Level Indicator (matches DashcamToolRail)                      */
/* -------------------------------------------------------------------------- */

function RailBars({ tone }: { tone: "rose" | "emerald" }) {
  const [tick, setTick] = useState(0);

  useEffect(() => {
    const id = window.setInterval(() => setTick((t) => t + 1), 110);
    return () => window.clearInterval(id);
  }, []);

  const scales = [0.55, 0.92, 1.0, 0.84, 0.52];
  return (
    <span className="bshow-rail-bars" data-tone={tone} aria-hidden="true">
      {scales.map((base, idx) => {
        const h =
          0.28 + 0.72 * base * Math.abs(Math.sin((tick + idx * 0.9) * 0.9));
        return (
          <span
            key={idx}
            className="bshow-rail-bar"
            style={{ transform: `scaleY(${h.toFixed(2)})` }}
          />
        );
      })}
    </span>
  );
}

/* -------------------------------------------------------------------------- */
/* Spotlight & Anchored Coachmark Geometry                                    */
/* -------------------------------------------------------------------------- */

interface BoxRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

interface CalloutPos {
  left: number;
  top: number;
  side: CalloutSide;
}

interface BeamBridge {
  fromX: number;
  toX: number;
  y: number;
}

type SubmitBeat = "paused" | "counting" | "entering" | "submitted";
type McpStage = 0 | 1 | 2;
const AUTOSUBMIT_COUNTDOWN_MS = 2600;

export default function InteractiveAppShowcase() {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const calloutRef = useRef<HTMLDivElement | null>(null);

  const [stepIdx, setStepIdx] = useState(0);
  const step = WALKTHROUGH_STEPS[stepIdx];
  const isIntro = step.id === "intro";
  const isLast = stepIdx === WALKTHROUGH_STEPS.length - 1;
  const tourStepsCount = WALKTHROUGH_STEPS.length - 1;

  // Interactive HUD chrome controls
  const [compact, setCompact] = useState(false);
  const [ghostOverride, setGhostOverride] = useState<boolean | null>(null);
  const [dashcamPaused, setDashcamPaused] = useState(false);
  const [voiceMode, setVoiceMode] = useState<"type" | "ask">("type");
  const [autoNext, setAutoNext] = useState(true);

  // Per-step animated states
  const [wordCount, setWordCount] = useState(0);
  const [submitBeat, setSubmitBeat] = useState<SubmitBeat>("paused");
  const [submitRunKey, setSubmitRunKey] = useState(0);
  const [mcpStage, setMcpStage] = useState<McpStage>(0);
  const [mcpRunKey, setMcpRunKey] = useState(0);
  const [ringMs, setRingMs] = useState(AUTOSUBMIT_COUNTDOWN_MS);
  const submitTimersRef = useRef<number[]>([]);
  const [sentBySwitch, setSentBySwitch] = useState(false);
  const [attentionIdx, setAttentionIdx] = useState(0);
  const [attentionResolved, setAttentionResolved] = useState(false);
  const [followupIdx, setFollowupIdx] = useState<number | null>(null);
  const [callAi, setCallAi] = useState<"ask" | "recap">("ask");

  // Spotlight + moving coachmark + measured HUD→App beam bridge
  const [spot, setSpot] = useState<BoxRect | null>(null);
  const [callout, setCallout] = useState<CalloutPos | null>(null);
  const [bridge, setBridge] = useState<BeamBridge | null>(null);

  const ghostOn = ghostOverride ?? step.id === "call";

  const goToStep = useCallback((next: number) => {
    const clamped = Math.max(0, Math.min(WALKTHROUGH_STEPS.length - 1, next));
    setStepIdx(clamped);
    setCompact(false);
    setGhostOverride(null);
    const id = WALKTHROUGH_STEPS[clamped].id;
    if (id === "speaking") {
      setWordCount(0);
      setSentBySwitch(false);
    }
    if (id === "autosubmit") {
      setWordCount(DICTATION_WORDS.length);
      setSubmitBeat("paused");
      setRingMs(AUTOSUBMIT_COUNTDOWN_MS);
      setSubmitRunKey((k) => k + 1);
      setSentBySwitch(false);
    }
    if (id === "mcp") {
      setWordCount(DICTATION_WORDS.length);
      setMcpStage(0);
      setMcpRunKey((k) => k + 1);
    }
    if (id === "sent") {
      setWordCount(DICTATION_WORDS.length);
    }
    if (id === "attention") {
      setAttentionIdx(0);
      setAttentionResolved(false);
    }
    if (id === "explain-pill" || id === "explain-popover") {
      setFollowupIdx(null);
    }
    if (id === "call") {
      setCallAi("ask");
    }
  }, []);

  const goToStepById = useCallback(
    (id: WalkthroughStep["id"]) => {
      const idx = WALKTHROUGH_STEPS.findIndex((s) => s.id === id);
      if (idx >= 0) goToStep(idx);
    },
    [goToStep]
  );

  const handleNext = useCallback(() => {
    goToStep(isLast ? 0 : stepIdx + 1);
  }, [goToStep, isLast, stepIdx]);

  const handlePrev = useCallback(() => {
    if (stepIdx > 0) goToStep(stepIdx - 1);
  }, [goToStep, stepIdx]);

  // Keep Astro's dev-only toolbar tucked in the bottom-left (under the sidebar) on this page
  useEffect(() => {
    type AstroToolbarEl = HTMLElement & {
      setToolbarPlacement?: (
        p: "bottom-left" | "bottom-center" | "bottom-right"
      ) => void;
    };
    let prevPlacement: "bottom-left" | "bottom-center" | "bottom-right" | null =
      null;
    const apply = () => {
      const el = document.querySelector(
        "astro-dev-toolbar"
      ) as AstroToolbarEl | null;
      const root = el?.shadowRoot?.querySelector("#dev-toolbar-root");
      if (!el || !root) return false;
      const cur = root.getAttribute("data-placement");
      if (
        prevPlacement === null &&
        (cur === "bottom-left" ||
          cur === "bottom-center" ||
          cur === "bottom-right")
      ) {
        prevPlacement = cur;
      }
      if (cur !== "bottom-left") {
        if (typeof el.setToolbarPlacement === "function") {
          el.setToolbarPlacement("bottom-left");
        } else {
          root.setAttribute("data-placement", "bottom-left");
        }
      }
      return true;
    };

    let obs: MutationObserver | null = null;
    if (!apply()) {
      obs = new MutationObserver(() => {
        if (apply()) obs?.disconnect();
      });
      obs.observe(document.body, { childList: true });
    }
    return () => {
      obs?.disconnect();
      if (prevPlacement && prevPlacement !== "bottom-left") {
        const el = document.querySelector(
          "astro-dev-toolbar"
        ) as AstroToolbarEl | null;
        el?.setToolbarPlacement?.(prevPlacement);
      }
    };
  }, []);

  // Keyboard arrow navigation
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement
      ) {
        return;
      }
      if (e.key === "ArrowRight") {
        e.preventDefault();
        handleNext();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        handlePrev();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [handleNext, handlePrev]);

  // Step 2: live word streaming
  useEffect(() => {
    if (step.id !== "speaking") return;
    setWordCount(0);
    let count = 0;
    const id = window.setInterval(() => {
      count += 1;
      setWordCount(count);
      if (count >= DICTATION_WORDS.length) {
        window.clearInterval(id);
      }
    }, 145);
    return () => window.clearInterval(id);
  }, [step.id]);

  const clearSubmitTimers = useCallback(() => {
    for (const id of submitTimersRef.current) {
      window.clearTimeout(id);
      window.clearInterval(id);
    }
    submitTimersRef.current = [];
  }, []);

  const triggerManualEnter = useCallback(() => {
    clearSubmitTimers();
    setRingMs(0);
    setSubmitBeat("entering");
    const doneId = window.setTimeout(() => {
      setSubmitBeat("submitted");
    }, 1550);
    submitTimersRef.current = [doneId];
  }, [clearSubmitTimers]);

  // Step 3: Deliberate 4-beat Auto-Submit choreography
  // paused (0.85s settle) → counting (2.6s smooth ring) → entering (1.65s beam + Enter press) → submitted (settled + Replay)
  useEffect(() => {
    if (step.id !== "autosubmit") return;
    clearSubmitTimers();
    let alive = true;

    setSubmitBeat("paused");
    setRingMs(AUTOSUBMIT_COUNTDOWN_MS);

    const tStartCount = window.setTimeout(() => {
      if (!alive) return;
      setSubmitBeat("counting");
      let left = AUTOSUBMIT_COUNTDOWN_MS;
      const iv = window.setInterval(() => {
        if (!alive) return;
        left = Math.max(0, left - 50);
        setRingMs(left);
        if (left === 0) {
          window.clearInterval(iv);
        }
      }, 50);
      submitTimersRef.current.push(iv);

      const tEnter = window.setTimeout(() => {
        if (!alive) return;
        setRingMs(0);
        setSubmitBeat("entering");
      }, AUTOSUBMIT_COUNTDOWN_MS + 80);

      const tSubmitted = window.setTimeout(() => {
        if (!alive) return;
        setSubmitBeat("submitted");
      }, AUTOSUBMIT_COUNTDOWN_MS + 1700);

      submitTimersRef.current.push(tEnter, tSubmitted);
    }, 850);

    submitTimersRef.current.push(tStartCount);

    return () => {
      alive = false;
      clearSubmitTimers();
    };
  }, [step.id, submitRunKey, clearSubmitTimers]);

  // Step 4: Smooth staggered MCP context handoff (0: beam + fetching → 1: call 1 ready → 2: call 2 + patch ready)
  useEffect(() => {
    if (step.id !== "mcp") return;
    setMcpStage(0);
    const t1 = window.setTimeout(() => setMcpStage(1), 620);
    const t2 = window.setTimeout(() => setMcpStage(2), 1080);
    return () => {
      window.clearTimeout(t1);
      window.clearTimeout(t2);
    };
  }, [step.id, mcpRunKey]);

  // Measure active spotlight target & position floating coachmark card
  const measureSpotlight = useCallback(() => {
    const root = rootRef.current;
    if (!root || !step.target) {
      setSpot(null);
      setCallout(null);
      setBridge(null);
      return;
    }
    const rootRect = root.getBoundingClientRect();

    let box: BoxRect | null = null;
    let nextBridge: BeamBridge | null = null;
    let targetEl: HTMLElement | null = null;
    if (step.target === "autosend-stage" || step.target === "mcp-stage") {
      // Frame both Orca's active surface AND Bugle's paired HUD card together
      const leftSel =
        step.target === "mcp-stage"
          ? '[data-tour="mcp-call"]'
          : '[data-tour="prompt-box"]';
      const rightSel =
        step.target === "mcp-stage"
          ? '[data-tour="hud-mcp"]'
          : '[data-tour="hud-card"]';
      const a = root.querySelector<HTMLElement>(leftSel);
      const b = root.querySelector<HTMLElement>(rightSel);
      if (a && b) {
        const ra = a.getBoundingClientRect();
        const rb = b.getBoundingClientRect();
        const left = Math.min(ra.left, rb.left) - rootRect.left;
        const top = Math.min(ra.top, rb.top) - rootRect.top;
        const right = Math.max(ra.right, rb.right) - rootRect.left;
        const bottom = Math.max(ra.bottom, rb.bottom) - rootRect.top;
        box = { left, top, width: right - left, height: bottom - top };

        const fromX = rb.left - rootRect.left;
        const toX = ra.right - rootRect.left;
        if (fromX - toX > 24) {
          const overlapTop = Math.max(ra.top, rb.top);
          const overlapBottom = Math.min(ra.bottom, rb.bottom);
          const midY =
            overlapBottom > overlapTop
              ? (overlapTop + overlapBottom) / 2
              : (ra.top + ra.bottom + rb.top + rb.bottom) / 4;
          nextBridge = {
            fromX: Math.round(fromX),
            toX: Math.round(toX),
            y: Math.round(midY - rootRect.top),
          };
        }
      }
    } else {
      targetEl = root.querySelector<HTMLElement>(
        `[data-tour="${step.target}"]`
      );
      if (targetEl) {
        const r = targetEl.getBoundingClientRect();
        box = {
          left: r.left - rootRect.left,
          top: r.top - rootRect.top,
          width: r.width,
          height: r.height,
        };
      }
    }

    setBridge(nextBridge);

    if (!box) {
      setSpot(null);
      setCallout(null);
      return;
    }

    const pad =
      step.target === "autosend-stage" || step.target === "mcp-stage" ? 12 : 8;
    const padded: BoxRect = {
      left: Math.max(8, box.left - pad),
      top: Math.max(8, box.top - pad),
      width: Math.min(rootRect.width - 16, box.width + pad * 2),
      height: box.height + pad * 2,
    };
    setSpot(padded);

    const cw = calloutRef.current?.offsetWidth || 308;
    const ch = calloutRef.current?.offsetHeight || 144;
    const gap = 16;
    const margin = 14;
    const bottomSafe = 46;

    // Keep left-side coachmarks clear of Bugle's detached tool rail (Mic/Transcript/Queue)
    const railEl = targetEl?.closest(".bshow-hud")
      ? root.querySelector<HTMLElement>(".bshow-rail")
      : null;
    const leftAnchor = railEl
      ? Math.min(
          padded.left,
          railEl.getBoundingClientRect().left - rootRect.left
        )
      : padded.left;

    const fits: Record<CalloutSide, boolean> = {
      left: leftAnchor - gap - cw >= margin,
      right: padded.left + padded.width + gap + cw <= rootRect.width - margin,
      top: padded.top - gap - ch >= margin,
      bottom:
        padded.top + padded.height + gap + ch <= rootRect.height - bottomSafe,
    };

    const order: CalloutSide[] = [
      step.side,
      "bottom",
      "top",
      "left",
      "right",
    ];
    const chosen = order.find((s) => fits[s]) ?? "bottom";

    let cx = padded.left + padded.width / 2 - cw / 2;
    let cy = padded.top + padded.height / 2 - ch / 2;

    if (chosen === "left") {
      cx = leftAnchor - gap - cw;
    } else if (chosen === "right") {
      cx = padded.left + padded.width + gap;
    } else if (chosen === "top") {
      cy = padded.top - gap - ch;
    } else {
      cy = padded.top + padded.height + gap;
    }

    cx = Math.max(margin, Math.min(rootRect.width - cw - margin, cx));
    cy = Math.max(margin, Math.min(rootRect.height - ch - bottomSafe, cy));

    setCallout({ left: Math.round(cx), top: Math.round(cy), side: chosen });
  }, [step.side, step.target]);

  useLayoutEffect(() => {
    measureSpotlight();
    const raf = window.requestAnimationFrame(measureSpotlight);
    const t = window.setTimeout(measureSpotlight, 120);
    return () => {
      window.cancelAnimationFrame(raf);
      window.clearTimeout(t);
    };
  }, [
    measureSpotlight,
    stepIdx,
    submitBeat,
    compact,
    attentionIdx,
    callAi,
  ]);

  useEffect(() => {
    const root = rootRef.current;
    if (!root) return;
    const ro = new ResizeObserver(() => measureSpotlight());
    ro.observe(root);
    window.addEventListener("resize", measureSpotlight);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", measureSpotlight);
    };
  }, [measureSpotlight]);

  const spokenText =
    step.id === "intro" || step.id === "armed"
      ? ""
      : DICTATION_WORDS.slice(
          0,
          step.id === "speaking" ? wordCount : DICTATION_WORDS.length
        ).join(" ");

  const listening = step.id === "speaking";
  const inOrca =
    step.id === "intro" ||
    step.id === "armed" ||
    step.id === "speaking" ||
    step.id === "autosubmit" ||
    step.id === "mcp" ||
    step.id === "sent" ||
    step.id === "attention";

  const activeOrcaRepo =
    step.id === "attention"
      ? ATTENTION_QUEUE[attentionIdx].repo
      : sentBySwitch && step.id === "sent"
        ? "acme-web"
        : "acme-api";

  const queueCount =
    step.id === "sent"
      ? 2
      : step.id === "attention"
        ? attentionResolved
          ? 1
          : 2
        : 0;

  const hudBorder = ghostOn
    ? "ghost"
    : listening
      ? "listening"
      : step.id === "mcp"
        ? "mcp"
        : step.id === "call"
          ? "meeting"
          : step.id === "attention"
            ? "attention"
            : "default";

  const inExplain =
    step.id === "explain-pill" || step.id === "explain-popover";

  const focusMeta = inOrca
    ? { app: "Orca", chip: activeOrcaRepo, badge: null as string | null }
    : inExplain
      ? { app: "VS Code", chip: "auth.ts", badge: null as string | null }
      : { app: "Zoom", chip: "Arch Sync", badge: "Meeting" };

  const activeAttention = ATTENTION_QUEUE[attentionIdx];
  const autoSubmitFired =
    step.id === "autosubmit" &&
    (submitBeat === "entering" || submitBeat === "submitted");

  return (
    <div
      ref={rootRef}
      className="bshow-root not-content"
      data-ghost={ghostOn}
      data-step={step.id}
    >
      {/* Full-bleed desktop canvas */}
      <div className="bshow-desktop">
        {/* LEFT: Target App Window */}
        <div className="bshow-pane-col bshow-pane-app">
          <div className="bshow-pane-tag">
            <span className="bshow-pane-tag-label">Your App</span>
            <span className="bshow-pane-tag-sep" aria-hidden="true">·</span>
            <span className="bshow-pane-tag-sub">
              {inOrca ? "Orca" : inExplain ? "VS Code" : "Zoom"}
            </span>
          </div>
          <div className="bshow-window">
          <div className="bshow-win-head">
            <div className="bshow-dots" aria-hidden="true">
              <span className="r" />
              <span className="y" />
              <span className="g" />
            </div>
            <div className="bshow-win-title">
              {inOrca && (
                <>
                  <Terminal size={12} />
                  <span>Orca</span>
                </>
              )}
              {inExplain && (
                <>
                  <Sparkles size={12} />
                  <span>auth.ts — VS Code</span>
                </>
              )}
              {step.id === "call" && (
                <>
                  <Video size={12} />
                  <span>Zoom — Arch Sync</span>
                </>
              )}
            </div>
          </div>

          {/* Orca Workspace (Steps 1–5) */}
          {inOrca && (
            <div className="bshow-win-body">
              <div className="bshow-wt-row">
                {(["acme-api", "acme-web", "acme-cli"] as const).map((repo) => {
                  const isActive = activeOrcaRepo === repo;
                  const dotTone =
                    repo === "acme-api"
                      ? step.id === "mcp" ||
                        step.id === "sent" ||
                        autoSubmitFired
                        ? "emerald"
                        : "sky"
                      : repo === "acme-web" &&
                          (step.id === "sent" || step.id === "attention")
                        ? attentionResolved && step.id === "attention"
                          ? "emerald"
                          : "amber"
                        : repo === "acme-cli" &&
                            (step.id === "sent" || step.id === "attention")
                          ? "emerald"
                          : "muted";
                  return (
                    <button
                      key={repo}
                      type="button"
                      className="bshow-wt"
                      data-active={isActive}
                      onClick={() => {
                        if (step.id === "autosubmit" && repo === "acme-web") {
                          setSentBySwitch(true);
                          goToStepById("sent");
                        } else if (step.id === "attention") {
                          if (repo === "acme-web") setAttentionIdx(0);
                          if (repo === "acme-cli") setAttentionIdx(1);
                        }
                      }}
                    >
                      <span className="bshow-wt-dot" data-tone={dotTone} />
                      <span>{repo}</span>
                    </button>
                  );
                })}
              </div>

              <div className="bshow-term">
                {step.id !== "attention" ? (
                  <>
                    <div className="bshow-line muted">
                      ● Claude Code · acme-api (main)
                    </div>

                    {/* Prompt / Auto-Submit Animation Container (constant height on Step 3 — zero spotlight jump) */}
                    <div
                      data-tour="prompt-box"
                      className="bshow-prompt-stage"
                      data-beat={step.id === "autosubmit" ? submitBeat : "idle"}
                    >
                      {step.id === "autosubmit" ? (
                        <>
                          <div
                            className={`bshow-prompt ${
                              submitBeat === "submitted" ? "committed" : ""
                            }`}
                            data-entering={submitBeat === "entering"}
                            data-counting={submitBeat === "counting"}
                          >
                            <span
                              className={`bshow-caret ${
                                submitBeat === "submitted" ? "ok" : ""
                              }`}
                            >
                              ❯
                            </span>
                            <span className="bshow-prompt-val">
                              {DICTATION_WORDS.join(" ")}
                              {(submitBeat === "paused" ||
                                submitBeat === "counting") && (
                                <span className="bshow-cursor" />
                              )}
                            </span>

                            {submitBeat === "paused" && (
                              <span className="bshow-stage-pill muted">
                                Pause detected
                              </span>
                            )}
                            {submitBeat === "counting" && (
                              <span
                                className="bshow-stage-pill"
                                data-urgent={ringMs <= 800}
                              >
                                Auto-submit {(ringMs / 1000).toFixed(1)}s
                              </span>
                            )}
                            {submitBeat === "entering" && (
                              <span className="bshow-enter-keycap">
                                <CornerDownLeft size={11} />
                                <span>Enter</span>
                              </span>
                            )}
                            {submitBeat === "submitted" && (
                              <span className="bshow-sent-pill">
                                <CornerDownLeft size={10} />
                                <span>Auto-submitted</span>
                              </span>
                            )}
                          </div>

                          {/* Pre-allocated status line below prompt (zero height shift across all 4 beats) */}
                          <div
                            className="bshow-autosubmit-status"
                            data-beat={submitBeat}
                          >
                            {submitBeat === "paused" && (
                              <>
                                <span className="bshow-status-dot" />
                                <span>
                                  End of thought detected — Smart Turn arming…
                                </span>
                              </>
                            )}
                            {submitBeat === "counting" && (
                              <>
                                <span className="bshow-status-dot sky" />
                                <span>
                                  Countdown winding down in Bugle HUD — keep
                                  speaking or press <kbd>Esc</kbd> to cancel
                                </span>
                              </>
                            )}
                            {submitBeat === "entering" && (
                              <>
                                <CornerDownLeft size={12} color="#6ee7b7" />
                                <span>
                                  Bugle sends <strong>↵ Enter</strong> straight
                                  into Orca
                                </span>
                              </>
                            )}
                            {submitBeat === "submitted" && (
                              <>
                                <Loader2
                                  size={12}
                                  color="#38bdf8"
                                  className="bshow-spin"
                                />
                                <span>
                                  Claude Code started · Running{" "}
                                  <code>pnpm test src/parser.test.ts</code>…
                                </span>
                              </>
                            )}
                          </div>
                        </>
                      ) : (
                        <div
                          className="bshow-prompt"
                          data-speaking={step.id === "speaking"}
                        >
                          <span className="bshow-caret">❯</span>
                          <span className="bshow-prompt-val">
                            {spokenText || (
                              <span className="bshow-placeholder">
                                Ready for prompt…
                              </span>
                            )}
                            {(step.id === "intro" ||
                              step.id === "armed" ||
                              step.id === "speaking") && (
                              <span className="bshow-cursor" />
                            )}
                          </span>

                          {(step.id === "mcp" || step.id === "sent") && (
                            <span className="bshow-sent-pill">
                              {sentBySwitch && step.id === "sent"
                                ? "↵ Switch"
                                : "↵ Sent"}
                            </span>
                          )}
                        </div>
                      )}
                    </div>

                    {/* Step 4: Agent pulling live screen & memory via Bugle MCP */}
                    {step.id === "mcp" && (
                      <div
                        data-tour="mcp-call"
                        className="bshow-mcp-box"
                        data-ready={mcpStage >= 2}
                      >
                        <div className="bshow-mcp-head">
                          <span className="bshow-mcp-badge">
                            <Plug size={11} />
                            <span>MCP · bugle</span>
                          </span>
                          <span className="bshow-mcp-meta">
                            {mcpStage < 2
                              ? "Pulling local screen & memory…"
                              : "Context grounded locally"}
                          </span>
                        </div>

                        <div className="bshow-mcp-calls">
                          {MCP_TOOL_CALLS.map((call, idx) => {
                            const resolved = mcpStage >= idx + 1;
                            return (
                              <div
                                key={call.tool}
                                className="bshow-mcp-row"
                                data-resolved={resolved}
                              >
                                <div className="bshow-mcp-call">
                                  {resolved ? (
                                    <Check size={11} color="#34d399" />
                                  ) : (
                                    <Loader2
                                      size={11}
                                      color="#818cf8"
                                      className="bshow-spin"
                                    />
                                  )}
                                  <span className="bshow-mcp-fn">
                                    {call.tool}
                                    <span className="bshow-mcp-args">
                                      ({call.args})
                                    </span>
                                  </span>
                                </div>
                                <div
                                  className="bshow-mcp-res"
                                  data-resolved={resolved}
                                >
                                  {resolved
                                    ? `→ ${call.result}`
                                    : "→ Reading from local Bugle…"}
                                </div>
                              </div>
                            );
                          })}
                        </div>

                        {/* Pre-allocated result block (opacity-only reveal, zero height shift) */}
                        <div
                          className="bshow-mcp-done"
                          data-ready={mcpStage >= 2}
                        >
                          <div className="bshow-line">
                            Patched src/parser.ts — guard empty trim() before
                            tokenization
                          </div>
                          <div className="bshow-line ok">
                            ✓ 24/24 tests passing (0.31s)
                          </div>
                        </div>
                      </div>
                    )}

                    {step.id === "sent" && (
                      <div className="bshow-out">
                        {AGENT_RUN_LINES.map((ln, idx) => (
                          <div
                            key={idx}
                            className={`bshow-line ${
                              ln.startsWith("✓")
                                ? "ok"
                                : ln.startsWith("$")
                                  ? "muted"
                                  : ""
                            }`}
                          >
                            {ln}
                          </div>
                        ))}
                      </div>
                    )}
                  </>
                ) : (
                  <>
                    <div className="bshow-line muted">
                      ● Claude Code · {activeAttention.repo}
                    </div>
                    {activeAttention.terminalLines.map((ln, idx) => (
                      <div key={idx} className={`bshow-line ${ln.kind}`}>
                        {renderInline(ln.text)}
                      </div>
                    ))}
                    {attentionResolved && attentionIdx === 0 ? (
                      <div className="bshow-line ok">
                        {activeAttention.resolvedLine}
                      </div>
                    ) : (
                      <button
                        type="button"
                        className="bshow-term-btn"
                        onClick={() => {
                          setAttentionResolved(true);
                          if (autoNext && attentionIdx === 0) {
                            window.setTimeout(() => setAttentionIdx(1), 550);
                          }
                        }}
                      >
                        <Mic size={11} />
                        <span>{activeAttention.actionLabel}</span>
                      </button>
                    )}
                  </>
                )}
              </div>
            </div>
          )}

          {/* VS Code + Highlighted Selection → Floating ✨ Explain Pill (Step 7) & Expanded Popover (Step 8) */}
          {inExplain && (
            <div className="bshow-code-wrap">
              {EXPLAIN_CODE_LINES.slice(0, 4).map((line, idx) => (
                <div key={idx + 1} className="bshow-code-row">
                  <span className="bshow-ln">{idx + 1}</span>
                  <span className="bshow-src">{line}</span>
                </div>
              ))}

              <div
                data-tour="explain-pill"
                className="bshow-code-hi-block"
              >
                {EXPLAIN_CODE_LINES.slice(4, 10).map((line, idx) => {
                  const ln = idx + 5;
                  return (
                    <div
                      key={ln}
                      className="bshow-code-row"
                      data-hi="true"
                      onClick={() =>
                        goToStepById(
                          step.id === "explain-pill"
                            ? "explain-popover"
                            : "explain-pill"
                        )
                      }
                    >
                      <span className="bshow-ln">{ln}</span>
                      <span className="bshow-src">{line}</span>
                    </div>
                  );
                })}

                {step.id === "explain-pill" && (
                  <div className="bshow-anchor-pill">
                    <button
                      type="button"
                      className="bshow-anchor-main"
                      onClick={() => goToStepById("explain-popover")}
                    >
                      <Sparkles size={13} color="#818cf8" />
                      <span>Explain</span>
                    </button>
                    <button
                      type="button"
                      className="bshow-anchor-x"
                      aria-label="Open explanation"
                      onClick={() => goToStepById("explain-popover")}
                    >
                      <X size={11} />
                    </button>
                  </div>
                )}
              </div>

              {EXPLAIN_CODE_LINES.slice(10).map((line, idx) => (
                <div key={idx + 11} className="bshow-code-row">
                  <span className="bshow-ln">{idx + 11}</span>
                  <span className="bshow-src">{line}</span>
                </div>
              ))}

              {step.id === "explain-popover" && (
                <div data-tour="explain-popover" className="bshow-popover">
                  <div className="bshow-pop-head">
                    <div className="bshow-pop-left">
                      <GripVertical size={12} color="#64748b" />
                      <Sparkles size={12} color="#818cf8" />
                      <span>VS Code · auth.ts</span>
                    </div>
                    <div className="bshow-pop-right">
                      <span className="bshow-pop-ms">180ms</span>
                      <button
                        type="button"
                        className="bshow-xs-btn"
                        aria-label="Collapse"
                        onClick={() => goToStepById("explain-pill")}
                      >
                        <Minimize2 size={11} />
                      </button>
                    </div>
                  </div>
                  <div className="bshow-pop-body">
                    <div className="bshow-pop-quote">
                      fetch(&apos;/api/auth/refresh&apos;) → s.accessToken =
                      token
                    </div>
                    <div className="bshow-pop-ans">
                      {renderInline(
                        followupIdx !== null
                          ? EXPLAIN_FOLLOWUPS[followupIdx].a
                          : EXPLAIN_ANSWER
                      )}
                    </div>
                    <div className="bshow-pop-chips">
                      {EXPLAIN_FOLLOWUPS.map((fu, i) => (
                        <button
                          key={i}
                          type="button"
                          className="bshow-pop-chip"
                          data-active={followupIdx === i}
                          onClick={() =>
                            setFollowupIdx((cur) => (cur === i ? null : i))
                          }
                        >
                          {fu.q}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Zoom Call (Step 7) */}
          {step.id === "call" && (
            <div className="bshow-call">
              {[
                { name: "Alice", initials: "AC", speaking: false },
                { name: "Sam", initials: "ST", speaking: true },
                { name: "You", initials: "YO", speaking: false },
              ].map((p) => (
                <div
                  key={p.name}
                  className="bshow-tile"
                  data-speaking={p.speaking}
                >
                  <div className="bshow-ava">{p.initials}</div>
                  <span className="bshow-tile-name">{p.name}</span>
                </div>
              ))}
            </div>
          )}
          </div>
        </div>

        {/* RIGHT: Exact Floating Bugle HUD (Detached Left Rail + Dark Glass Card) */}
        <div className="bshow-pane-col bshow-pane-bugle">
          <div className="bshow-pane-tag bshow-pane-tag--bugle">
            <span className="bshow-pane-tag-dot" aria-hidden="true" />
            <span className="bshow-pane-tag-label">Bugle</span>
            <span className="bshow-pane-tag-sep" aria-hidden="true">·</span>
            <span className="bshow-pane-tag-sub">Floating HUD</span>
          </div>
          <div className="bshow-bugle-frame">
            <div
              className="bshow-hud-cluster"
              data-tour={step.id === "call" ? "hud-call" : undefined}
            >
          {/* Exact Detached Left Vertical Tool Rail (DashcamToolRail) */}
          {!compact && (
            <div className="bshow-rail" aria-label="Bugle tool rail">
              <button
                type="button"
                data-tour="rail-mic"
                className="bshow-rail-mic"
                data-state={listening ? "listening" : "armed"}
                onClick={() => goToStepById("speaking")}
                title="Voice Type"
              >
                {listening ? (
                  <>
                    <RailBars tone="rose" />
                    <span className="bshow-rail-lbl">Listening</span>
                    <span className="bshow-live-tag">Live</span>
                    <span className="bshow-dot-abs rose" />
                  </>
                ) : (
                  <>
                    <Mic size={15} />
                    <span className="bshow-rail-lbl">Mic On</span>
                    <span className="bshow-dot-abs emerald" />
                  </>
                )}
              </button>

              <span className="bshow-rail-sep" aria-hidden="true" />

              <button
                type="button"
                className="bshow-rail-util"
                data-active={step.id === "call"}
                data-tone="emerald"
                onClick={() => goToStepById("call")}
                title="Transcript"
              >
                {step.id === "call" ? (
                  <RailBars tone="emerald" />
                ) : (
                  <Headphones size={13} />
                )}
                <span>Transcript</span>
              </button>

              <button
                type="button"
                data-tour="rail-queue"
                className="bshow-rail-util"
                data-active={step.id === "attention"}
                data-pending={queueCount > 0}
                data-tone="amber"
                onClick={() => goToStepById("attention")}
                title="Attention Queue"
              >
                <Inbox size={13} />
                <span>Queue</span>
                {queueCount > 0 && (
                  <span className="bshow-rail-badge">{queueCount}</span>
                )}
              </button>
            </div>
          )}

          {/* Exact Main Floating HUD Window (#0c0f16, rounded-2xl) */}
          <aside
            className="bshow-hud"
            data-border={hudBorder}
            data-compact={compact}
            aria-label="Bugle HUD"
          >
            {/* Slim Top Bar (DashcamHeader) */}
            <div className="bshow-hud-head">
              <GripVertical size={13} className="bshow-grip" />

              <button
                type="button"
                className="bshow-head-btn"
                data-paused={dashcamPaused}
                onClick={() => setDashcamPaused((p) => !p)}
                title={dashcamPaused ? "Resume Dashcam" : "Pause Dashcam"}
              >
                {dashcamPaused ? <Play size={11} /> : <Pause size={12} />}
                {dashcamPaused && !compact && <span>Paused</span>}
              </button>

              <div className="bshow-head-spacer">
                {compact && (
                  <span className="bshow-compact-app">
                    <span
                      className="bshow-compact-dot"
                      data-state={listening ? "listening" : "armed"}
                    />
                    <span>{focusMeta.app}</span>
                  </span>
                )}
              </div>

              <div className="bshow-head-right">
                <button
                  type="button"
                  className="bshow-head-btn"
                  data-ghost={ghostOn}
                  onClick={() => setGhostOverride(!ghostOn)}
                  title="Ghost / Stealth mode"
                >
                  <Ghost size={12} />
                  {ghostOn && !compact && <span>Ghost</span>}
                </button>
                {!compact && (
                  <>
                    <span className="bshow-head-icon" aria-hidden="true">
                      <Monitor size={12} />
                    </span>
                    <span className="bshow-head-icon" aria-hidden="true">
                      <Keyboard size={12} />
                    </span>
                    <span className="bshow-head-icon" aria-hidden="true">
                      <Settings size={12} />
                    </span>
                  </>
                )}
                <button
                  type="button"
                  className="bshow-head-btn"
                  onClick={() => setCompact((c) => !c)}
                  title={compact ? "Expand HUD" : "Collapse to mini bar"}
                >
                  {compact ? (
                    <ChevronDown size={13} />
                  ) : (
                    <ChevronUp size={13} />
                  )}
                </button>
              </div>
            </div>

            {!compact && (
              <>
                {/* Focused App Band */}
                <div
                  className="bshow-focus-band"
                  data-tone={
                    step.id === "call"
                      ? "meeting"
                      : voiceMode === "type"
                        ? "type"
                        : "ask"
                  }
                >
                  <button
                    type="button"
                    className="bshow-mode-chip"
                    data-mode={voiceMode}
                    onClick={() =>
                      setVoiceMode((m) => (m === "type" ? "ask" : "type"))
                    }
                  >
                    {voiceMode === "type" ? "⌨ Typing into" : "✦ Ask about"}
                  </button>
                  <span className="bshow-app">{focusMeta.app}</span>
                  <span className="bshow-dot-sep">·</span>
                  <span className="bshow-ctx">
                    <span className="bshow-ctx-dot" />
                    <span>{focusMeta.chip}</span>
                  </span>
                  {focusMeta.badge && (
                    <span className="bshow-meet-badge">{focusMeta.badge}</span>
                  )}
                </div>

                {/* Attention Queue Strip (Step 5) */}
                {step.id === "attention" && (
                  <div
                    data-tour="attention-strip"
                    className="bshow-att"
                    data-tone={
                      activeAttention.priority === "blocked"
                        ? "amber"
                        : "emerald"
                    }
                  >
                    <div className="bshow-att-top">
                      <div className="bshow-att-meta">
                        <span
                          className="bshow-prio"
                          data-tone={
                            activeAttention.priority === "blocked"
                              ? "amber"
                              : "emerald"
                          }
                        >
                          {activeAttention.priority === "blocked" ? (
                            <AlertTriangle size={10} />
                          ) : (
                            <CheckCircle2 size={10} />
                          )}
                          {activeAttention.priority === "blocked"
                            ? "Blocked"
                            : "Ready"}
                        </span>
                        <span className="bshow-src-chip">
                          {activeAttention.source}
                        </span>
                        <span className="bshow-att-age">
                          {activeAttention.age}
                        </span>
                      </div>
                      <div className="bshow-pager">
                        <button
                          type="button"
                          aria-label="Previous"
                          onClick={() =>
                            setAttentionIdx(
                              (i) =>
                                (i - 1 + ATTENTION_QUEUE.length) %
                                ATTENTION_QUEUE.length
                            )
                          }
                        >
                          <ChevronLeft size={10} />
                        </button>
                        <span>
                          {attentionIdx + 1}/{ATTENTION_QUEUE.length}
                        </span>
                        <button
                          type="button"
                          aria-label="Next"
                          onClick={() =>
                            setAttentionIdx(
                              (i) => (i + 1) % ATTENTION_QUEUE.length
                            )
                          }
                        >
                          <ChevronRight size={10} />
                        </button>
                      </div>
                    </div>

                    <div className="bshow-att-title">
                      {activeAttention.title}
                    </div>

                    <div className="bshow-att-btns">
                      <button
                        type="button"
                        className="bshow-jump"
                        onClick={() =>
                          setAttentionIdx(
                            (i) => (i + 1) % ATTENTION_QUEUE.length
                          )
                        }
                      >
                        <ArrowUpRight size={11} />
                        <span>Jump &amp; Talk</span>
                        <kbd>⌥]</kbd>
                      </button>
                      <button
                        type="button"
                        className="bshow-autonext"
                        data-on={autoNext}
                        onClick={() => setAutoNext((v) => !v)}
                      >
                        <FastForward size={10} />
                        <span>Auto-next</span>
                      </button>
                    </div>
                  </div>
                )}

                {/* HUD Stream Body */}
                <div className="bshow-body">
                  {/* Overview & Step 1: Real Empty Ready State */}
                  {(step.id === "intro" || step.id === "armed") && (
                    <div className="bshow-ready-empty">
                      <p className="bshow-ready-title">
                        Always-on dictation ready
                      </p>
                      <p className="bshow-ready-sub">
                        Everything you say types straight into your focused app.
                      </p>
                    </div>
                  )}

                  {/* Steps 2–4: Activity Log + Live Dictation / AutoSendRing / Sent */}
                  {(step.id === "speaking" ||
                    step.id === "autosubmit" ||
                    step.id === "sent") && (
                    <>
                      <div className="bshow-log-bar">
                        <span className="bshow-log-title">Activity Log</span>
                        <span className="bshow-log-count">1</span>
                      </div>
                      <article
                        data-tour="hud-card"
                        className="bshow-card"
                        data-accent={
                          step.id === "sent" || autoSubmitFired
                            ? "emerald"
                            : "rose"
                        }
                      >
                        <div className="bshow-card-top">
                          <span className="bshow-card-lbl">
                            {step.id === "sent" || autoSubmitFired ? (
                              <Mic size={13} color="#34d399" />
                            ) : (
                              <Loader2
                                size={13}
                                color="#fb7185"
                                className="bshow-spin"
                              />
                            )}
                            <span>
                              {step.id === "sent" || autoSubmitFired
                                ? "Dictation"
                                : "Live Dictation"}
                            </span>
                            {(step.id === "sent" || autoSubmitFired) && (
                              <span className="bshow-ok-chip">
                                <Check size={10} />
                                {sentBySwitch
                                  ? "Sent on switch"
                                  : step.id === "autosubmit"
                                    ? "Auto-submitted"
                                    : "Sent"}
                              </span>
                            )}
                          </span>
                          <span className="bshow-card-ts">10:14</span>
                        </div>

                        <p className="bshow-card-p">
                          {spokenText || "Listening…"}
                        </p>

                        {step.id === "autosubmit" && (
                          <div className="bshow-ring-row">
                            <div className="bshow-ring-left">
                              <AutoSendRing
                                progress={
                                  submitBeat === "paused"
                                    ? 0
                                    : 1 - ringMs / AUTOSUBMIT_COUNTDOWN_MS
                                }
                                remainingSecs={ringMs / 1000}
                                done={
                                  submitBeat === "entering" ||
                                  submitBeat === "submitted"
                                }
                              />
                              <div className="bshow-ring-stack">
                                <span className="bshow-ring-label">
                                  {submitBeat === "paused"
                                    ? "Smart Turn · Pause detected"
                                    : submitBeat === "counting"
                                      ? `Auto-submitting in ${(ringMs / 1000).toFixed(1)}s`
                                      : submitBeat === "entering"
                                        ? "Dispatching ↵ Enter → Orca"
                                        : "Submitted hands-free"}
                                </span>
                                <span className="bshow-beat-trail">
                                  <span data-on={true}>1 Pause</span>
                                  <span>·</span>
                                  <span data-on={submitBeat !== "paused"}>
                                    2 Ring
                                  </span>
                                  <span>·</span>
                                  <span
                                    data-on={
                                      submitBeat === "entering" ||
                                      submitBeat === "submitted"
                                    }
                                  >
                                    3 ↵ Enter
                                  </span>
                                </span>
                              </div>
                            </div>
                            <div className="bshow-ring-actions">
                              {submitBeat === "paused" ||
                              submitBeat === "counting" ? (
                                <button
                                  type="button"
                                  className="bshow-sm-btn sky"
                                  onClick={triggerManualEnter}
                                >
                                  <Send size={10} />
                                  <span>Send now</span>
                                </button>
                              ) : (
                                <button
                                  type="button"
                                  className="bshow-sm-btn"
                                  onClick={() =>
                                    setSubmitRunKey((k) => k + 1)
                                  }
                                  title="Replay auto-submit animation"
                                >
                                  <RotateCcw size={10} />
                                  <span>Replay</span>
                                </button>
                              )}
                            </div>
                          </div>
                        )}
                      </article>
                    </>
                  )}

                  {/* Step 4: MCP Context Served Card + Prior Dictation */}
                  {step.id === "mcp" && (
                    <>
                      <div className="bshow-log-bar">
                        <span className="bshow-log-title">Activity Log</span>
                        <span className="bshow-log-count">2</span>
                      </div>

                      <article
                        data-tour="hud-mcp"
                        className="bshow-card"
                        data-accent="indigo"
                      >
                        <div className="bshow-card-top">
                          <span className="bshow-card-lbl">
                            <Plug size={13} color="#818cf8" />
                            <span>MCP · Context Served</span>
                            <span
                              className="bshow-mcp-status"
                              data-ready={mcpStage >= 2}
                            >
                              {mcpStage < 2 ? "Serving…" : "Local"}
                            </span>
                          </span>
                          <button
                            type="button"
                            className="bshow-xs-btn"
                            title="Replay MCP call"
                            onClick={() => setMcpRunKey((k) => k + 1)}
                          >
                            <RotateCcw size={10} />
                          </button>
                        </div>

                        <p className="bshow-card-p">
                          Shared live desktop context with{" "}
                          <strong>Claude Code</strong> via local{" "}
                          <code className="bshow-code">bugle-mcp</code>.
                        </p>

                        <div className="bshow-mcp-chips">
                          {MCP_CONTEXT_PILLS.map((label) => (
                            <span key={label} className="bshow-mcp-chip">
                              <span className="bshow-mcp-chip-dot" />
                              <span>{label}</span>
                            </span>
                          ))}
                        </div>
                      </article>

                      <article className="bshow-card" data-accent="emerald">
                        <div className="bshow-card-top">
                          <span className="bshow-card-lbl">
                            <Mic size={13} color="#34d399" />
                            <span>Dictation</span>
                            <span className="bshow-ok-chip">
                              <Check size={10} />
                              Sent
                            </span>
                          </span>
                          <span className="bshow-card-ts">10:14</span>
                        </div>
                        <p className="bshow-card-p">
                          {DICTATION_WORDS.join(" ")}
                        </p>
                      </article>
                    </>
                  )}

                  {/* Step 6: Attention Activity */}
                  {step.id === "attention" && (
                    <>
                      <div className="bshow-log-bar">
                        <span className="bshow-log-title">Activity Log</span>
                        <span className="bshow-log-count">1</span>
                      </div>
                      <article className="bshow-card" data-accent="emerald">
                        <div className="bshow-card-top">
                          <span className="bshow-card-lbl">
                            <Mic size={13} color="#34d399" />
                            <span>Dictation</span>
                            <span className="bshow-ok-chip">
                              <Check size={10} />
                              Sent
                            </span>
                          </span>
                          <span className="bshow-card-ts">10:14</span>
                        </div>
                        <p className="bshow-card-p">
                          {DICTATION_WORDS.join(" ")}
                        </p>
                      </article>
                    </>
                  )}

                  {/* Step 7: Explain Pill Ready State */}
                  {step.id === "explain-pill" && (
                    <div className="bshow-ready-empty">
                      <p className="bshow-ready-title">Selection detected</p>
                      <p className="bshow-ready-sub">
                        Click the floating Explain pill beside your selection to
                        inspect it locally.
                      </p>
                    </div>
                  )}

                  {/* Step 8: Explain Logged Card */}
                  {step.id === "explain-popover" && (
                    <>
                      <div className="bshow-log-bar">
                        <span className="bshow-log-title">Feed</span>
                        <span className="bshow-log-count">1</span>
                      </div>
                      <article className="bshow-card" data-accent="sky">
                        <div className="bshow-card-top">
                          <span className="bshow-card-lbl">
                            <Sparkles size={13} color="#38bdf8" />
                            <span>Explain · auth.ts</span>
                          </span>
                          <span className="bshow-card-ts">10:15</span>
                        </div>
                        <p className="bshow-card-p">
                          {renderInline(
                            followupIdx !== null
                              ? EXPLAIN_FOLLOWUPS[followupIdx].a
                              : EXPLAIN_ANSWER
                          )}
                        </p>
                      </article>
                    </>
                  )}

                  {/* Step 7: Live Call Conversation */}
                  {step.id === "call" && (
                    <>
                      <div className="bshow-log-bar">
                        <span className="bshow-log-title">Conversation</span>
                        <span className="bshow-log-count">3</span>
                      </div>
                      <div className="bshow-turns">
                        {CALL_TURNS.map((t) => (
                          <div key={t.id} className="bshow-turn">
                            <div className="bshow-turn-top">
                              <span className="bshow-spk" data-self={t.self}>
                                {t.speaker}
                              </span>
                              <span className="bshow-time">{t.time}</span>
                            </div>
                            <p className="bshow-turn-p">{t.text}</p>
                          </div>
                        ))}
                      </div>

                      <div className="bshow-call-btns">
                        <button
                          type="button"
                          className="bshow-sm-btn sky"
                          data-active={callAi === "ask"}
                          onClick={() => setCallAi("ask")}
                        >
                          <Sparkles size={10} />
                          <span>What to Ask</span>
                        </button>
                        <button
                          type="button"
                          className="bshow-sm-btn"
                          data-active={callAi === "recap"}
                          onClick={() => setCallAi("recap")}
                        >
                          <span>Summary</span>
                        </button>
                      </div>

                      <article className="bshow-card" data-accent="sky">
                        <div className="bshow-card-top">
                          <span className="bshow-card-lbl">
                            <Sparkles size={13} color="#38bdf8" />
                            <span>{CALL_AI_CARDS[callAi].title}</span>
                          </span>
                        </div>
                        <p className="bshow-card-p">
                          {renderInline(CALL_AI_CARDS[callAi].body)}
                        </p>
                      </article>
                    </>
                  )}
                </div>

                {/* Quiet Bottom Ask Bar */}
                <div className="bshow-input-bar" aria-hidden="true">
                  <span>Ask about your screen…</span>
                  <kbd>⌥ Space</kbd>
                </div>
              </>
            )}
          </aside>
            </div>
          </div>
        </div>
      </div>

      {/* Animated Glowing Spotlight Cutout (hidden on undimmed Overview) */}
      {!isIntro && spot && (
        <div
          className="bshow-spotlight"
          data-accent={step.accent}
          aria-hidden="true"
          style={{
            left: spot.left,
            top: spot.top,
            width: spot.width,
            height: spot.height,
          }}
        />
      )}

      {/* Pixel-accurate HUD → App Beam Bridge for Step 3 (↵ Enter) & Step 4 (MCP) */}
      {bridge &&
        ((step.id === "autosubmit" && submitBeat === "entering") ||
          (step.id === "mcp" && mcpStage < 2)) && (
          <div
            key={
              step.id === "mcp"
                ? `mcp-${mcpRunKey}`
                : `enter-${submitRunKey}-${submitBeat}`
            }
            className="bshow-bridge"
            data-tone={step.id === "mcp" ? "indigo" : "sky"}
            aria-hidden="true"
            style={
              {
                left: bridge.toX,
                top: bridge.y,
                width: bridge.fromX - bridge.toX,
                "--bridge-w": `${bridge.fromX - bridge.toX}px`,
              } as React.CSSProperties
            }
          >
            <span className="bshow-bridge-line" />
            <span
              className={`bshow-bridge-pill ${
                step.id === "mcp" ? "indigo" : ""
              }`}
            >
              {step.id === "mcp" ? (
                <>
                  <Plug size={11} />
                  <span>MCP Context</span>
                </>
              ) : (
                <>
                  <CornerDownLeft size={11} />
                  <span>↵ Enter</span>
                </>
              )}
            </span>
          </div>
        )}

      {/* Undimmed Full-View Intro Card (before diving into the spotlight tour) */}
      {isIntro ? (
        <div
          className="bshow-intro"
          role="region"
          aria-label="Interactive walkthrough overview"
        >
          <div className="bshow-intro-text">
            <div className="bshow-intro-head">
              <span className="bshow-coach-badge" data-accent="sky">
                Walkthrough · {tourStepsCount} steps
              </span>
              <span className="bshow-intro-title">{step.title}</span>
            </div>
            <p className="bshow-intro-body">{step.body}</p>
          </div>
          <button
            type="button"
            className="bshow-dive-btn"
            onClick={handleNext}
          >
            <span>Dive in</span>
            <ArrowRight size={14} />
          </button>
        </div>
      ) : (
        /* Moving Anchored Coachmark Callout Card */
        <div
          ref={calloutRef}
          className="bshow-coach"
          data-accent={step.accent}
          data-side={callout?.side ?? step.side}
          data-ready={Boolean(callout)}
          role="region"
          aria-label={`Step ${stepIdx} of ${tourStepsCount}`}
          style={
            callout
              ? {
                  transform: `translate3d(${callout.left}px, ${callout.top}px, 0)`,
                }
              : undefined
          }
        >
          <div className="bshow-coach-head">
            <span className="bshow-coach-badge" data-accent={step.accent}>
              {stepIdx} / {tourStepsCount}
            </span>
            <span className="bshow-coach-title">{step.title}</span>
          </div>
          <p className="bshow-coach-body">{step.body}</p>
          <div className="bshow-coach-foot">
            <button
              type="button"
              className="bshow-coach-back"
              disabled={stepIdx === 0}
              onClick={handlePrev}
              aria-label="Previous step"
            >
              <ArrowLeft size={13} />
              <span>{stepIdx === 1 ? "Overview" : "Back"}</span>
            </button>
            <button
              type="button"
              className="bshow-coach-next"
              data-accent={step.accent}
              onClick={handleNext}
            >
              <span>{isLast ? "Restart" : "Next"}</span>
              {isLast ? <RotateCcw size={12} /> : <ArrowRight size={13} />}
            </button>
          </div>
        </div>
      )}

      {/* Whisper-quiet bottom step dots for quick jump */}
      <div className="bshow-dots-nav" role="tablist" aria-label="Walkthrough steps">
        {WALKTHROUGH_STEPS.map((s, idx) => (
          <button
            key={s.id}
            type="button"
            role="tab"
            aria-selected={idx === stepIdx}
            aria-label={
              s.id === "intro" ? "Overview" : `Step ${idx}: ${s.title}`
            }
            className="bshow-nav-dot"
            data-intro={s.id === "intro"}
            data-active={idx === stepIdx}
            data-past={idx < stepIdx}
            onClick={() => goToStep(idx)}
          />
        ))}
      </div>
    </div>
  );
}
