import { useEffect, useMemo, useRef, useState } from "react";
import { Loader2, Mic, Square } from "lucide-react";
import { api } from "../lib/ipc";
import type {
  DictationStylePreset,
  DictationStylePreviewResponse,
} from "../types";

interface DictationStylePlaygroundProps {
  defaultStyle: DictationStylePreset;
  appStyles: Record<string, DictationStylePreset>;
  removeFillerWords: boolean;
  customVocabularyKey: string;
  onQuickSetDefaultStyle?: (style: DictationStylePreset) => void;
}

const DEFAULT_SIMULATED_APPS = [
  "Slack",
  "Messages",
  "Mail",
  "Notion",
  "Orca",
  "VS Code",
] as const;

const SAMPLE_PRESETS: Array<{
  id: string;
  label: string;
  app: string;
  text: string;
}> = [
  {
    id: "chat",
    label: "Chat sample",
    app: "Slack",
    text: "Um, sounds good.",
  },
  {
    id: "email",
    label: "Email / Doc sample",
    app: "Mail",
    text: "First check the logs. Second run the tests. New paragraph looks good to ship.",
  },
  {
    id: "code",
    label: "Code sample",
    app: "Orca",
    text: "Open cargo dot toml and main dot rs and check dot env.",
  },
];

function presetLabel(preset: DictationStylePreset): string {
  switch (preset) {
    case "off":
      return "Off (Pure)";
    case "casual":
      return "Casual";
    case "structured":
      return "Structured";
    case "codeLiteral":
      return "Code-Literal";
    case "auto":
    default:
      return "Auto";
  }
}

function presetPillClasses(preset: DictationStylePreset): string {
  switch (preset) {
    case "off":
      return "border-slate-400/30 bg-slate-500/15 text-slate-200";
    case "casual":
      return "border-sky-400/30 bg-sky-500/15 text-sky-200";
    case "structured":
      return "border-amber-400/30 bg-amber-500/15 text-amber-200";
    case "codeLiteral":
      return "border-emerald-400/30 bg-emerald-500/15 text-emerald-200";
    case "auto":
    default:
      return "border-white/15 bg-white/[0.06] text-slate-200";
  }
}

function presetActiveRing(preset: DictationStylePreset): string {
  switch (preset) {
    case "off":
      return "border-slate-300/45 bg-slate-500/15";
    case "casual":
      return "border-sky-400/45 bg-sky-500/10";
    case "structured":
      return "border-amber-400/45 bg-amber-500/10";
    case "codeLiteral":
      return "border-emerald-400/45 bg-emerald-500/10";
    case "auto":
    default:
      return "border-white/20 bg-white/[0.05]";
  }
}

function resolutionSourceLabel(
  source: DictationStylePreviewResponse["resolutionSource"]
): string {
  switch (source) {
    case "appOverride":
      return "App override";
    case "defaultStyle":
      return "Default style";
    case "autoDetected":
    default:
      return "Auto-detected";
  }
}

function styleSummary(preset: DictationStylePreset): string {
  switch (preset) {
    case "off":
      return "Pure dictation — no tone or formatting changes.";
    case "casual":
      return "Softens stiff trailing periods on short single sentences while keeping ? and !.";
    case "structured":
      return "Formats spoken paragraph breaks and sequential lists on stop.";
    case "codeLiteral":
      return "Expands spoken filenames (e.g. main dot rs -> main.rs) with zero rewrite delay.";
    case "auto":
    default:
      return "Automatically selects a style based on the active app.";
  }
}

export function DictationStylePlayground({
  defaultStyle,
  appStyles,
  removeFillerWords,
  customVocabularyKey,
  onQuickSetDefaultStyle,
}: DictationStylePlaygroundProps) {
  const [simApp, setSimApp] = useState<string>("Orca");
  const [inputText, setInputText] = useState<string>(SAMPLE_PRESETS[2].text);
  const [preview, setPreview] = useState<DictationStylePreviewResponse | null>(
    null
  );
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [micState, setMicState] = useState<"idle" | "recording" | "transcribing">(
    "idle"
  );
  const [micLevel, setMicLevel] = useState<number>(0);
  const [micDurationSecs, setMicDurationSecs] = useState<number>(0);
  const [micLiveStreaming, setMicLiveStreaming] = useState<boolean>(true);
  const [micMeta, setMicMeta] = useState<string | null>(null);
  const [micError, setMicError] = useState<string | null>(null);

  const reqSeqRef = useRef(0);
  const micStateRef = useRef(micState);
  micStateRef.current = micState;
  const captureGenRef = useRef(0);
  const preMicTextRef = useRef("");
  const liveTranscriptRef = useRef("");

  const appStylesKey = useMemo(
    () =>
      Object.entries(appStyles)
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([k, v]) => `${k}:${v}`)
        .join("|"),
    [appStyles]
  );

  const simulatedApps = useMemo(() => {
    const list: string[] = [...DEFAULT_SIMULATED_APPS];
    const seen = new Set(list.map((a) => a.toLowerCase()));
    for (const appName of Object.keys(appStyles)) {
      const clean = appName.trim();
      if (clean && !seen.has(clean.toLowerCase())) {
        seen.add(clean.toLowerCase());
        list.push(clean);
      }
    }
    return list;
  }, [appStyles]);

  useEffect(() => {
    const reqId = ++reqSeqRef.current;
    let cancelled = false;
    const timer = window.setTimeout(() => {
      void api
        .previewDictationStyle({
          appName: simApp.trim() || "Notes",
          text: inputText,
          defaultStyle,
          appStyles,
        })
        .then((res) => {
          if (cancelled || reqId !== reqSeqRef.current) return;
          setPreview(res);
          setPreviewError(null);
        })
        .catch((err) => {
          if (cancelled || reqId !== reqSeqRef.current) return;
          setPreviewError(String(err));
        });
    }, 45);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    simApp,
    inputText,
    defaultStyle,
    appStyles,
    appStylesKey,
    removeFillerWords,
    customVocabularyKey,
  ]);

  // Live streaming poll loop while recording so the user immediately sees what they're saying
  // AND sees the styled output update in real time.
  useEffect(() => {
    if (micState !== "recording") return;
    const gen = captureGenRef.current;
    let cancelled = false;
    let prevSamples = 0;

    const runLoop = async () => {
      while (!cancelled && captureGenRef.current === gen) {
        try {
          const poll = await api.pollStylePlaygroundVoiceCapture(prevSamples);
          if (cancelled || captureGenRef.current !== gen) break;
          if (!poll.recording) break;
          setMicLevel(poll.level);
          setMicDurationSecs(poll.durationSecs);
          setMicLiveStreaming(poll.liveStreaming);
          if (poll.rawText && poll.rawText.trim()) {
            prevSamples = poll.totalSamples;
            liveTranscriptRef.current = poll.rawText;
            setInputText(poll.rawText);
            if (typeof poll.decodeMs === "number") {
              setMicMeta(`Live · ${poll.decodeMs} ms`);
            }
          }
        } catch {
          // Transient poll errors shouldn't break recording; final pass still runs on Stop.
        }
        await new Promise((r) => window.setTimeout(r, 180));
      }
    };

    void runLoop();
    return () => {
      cancelled = true;
    };
  }, [micState]);

  useEffect(() => {
    return () => {
      if (micStateRef.current === "recording") {
        void api.cancelOwnerVoiceCapture().catch(() => {});
      }
    };
  }, []);

  const handleToggleMic = async () => {
    setMicError(null);
    if (micState === "idle") {
      try {
        await api.startOwnerVoiceCapture();
        captureGenRef.current += 1;
        preMicTextRef.current = inputText;
        liveTranscriptRef.current = "";
        setInputText("");
        setMicLevel(0);
        setMicDurationSecs(0);
        setMicLiveStreaming(true);
        setMicMeta(null);
        setMicState("recording");
      } catch (err) {
        setMicError(String(err));
      }
      return;
    }
    if (micState === "recording") {
      captureGenRef.current += 1;
      setMicState("transcribing");
      try {
        const res = await api.finishStylePlaygroundVoiceCapture();
        const finalRaw = res.rawText.trim() || liveTranscriptRef.current.trim();
        if (finalRaw) {
          setInputText(finalRaw);
          setMicMeta(
            `Transcribed ${res.durationSecs.toFixed(1)}s in ${res.decodeMs} ms`
          );
        } else {
          setInputText(preMicTextRef.current);
          setMicError("No speech detected — try speaking a phrase again.");
        }
      } catch (err) {
        if (liveTranscriptRef.current.trim()) {
          setInputText(liveTranscriptRef.current);
        } else {
          setInputText(preMicTextRef.current);
        }
        setMicError(String(err));
      } finally {
        setMicLevel(0);
        setMicState("idle");
      }
    }
  };

  const resolvedStyle = preview?.resolvedStyle ?? (defaultStyle === "auto" ? "codeLiteral" : defaultStyle);

  const comparisonCards: Array<{
    preset: Exclude<DictationStylePreset, "auto">;
    label: string;
    output: string;
  }> = preview
    ? [
        { preset: "off", label: "Off (Pure)", output: preview.allStyles.off },
        { preset: "casual", label: "Casual", output: preview.allStyles.casual },
        {
          preset: "structured",
          label: "Structured",
          output: preview.allStyles.structured,
        },
        {
          preset: "codeLiteral",
          label: "Code-Literal",
          output: preview.allStyles.codeLiteral,
        },
      ]
    : [];

  return (
    <div
      data-testid="dictation-style-playground"
      className="space-y-2.5 rounded-lg border border-white/10 bg-white/[0.025] p-2.5"
    >
      {/* Row 1: Simulated app picker + active style resolution badge */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1">
          <span className="mr-0.5 text-[10px] font-medium uppercase tracking-wide text-slate-400">
            Simulate app
          </span>
          {simulatedApps.map((appName) => {
            const active =
              simApp.trim().toLowerCase() === appName.toLowerCase();
            return (
              <button
                key={appName}
                type="button"
                onClick={() => setSimApp(appName)}
                className={`rounded-md border px-1.5 py-0.5 text-[10.5px] transition ${
                  active
                    ? "border-sky-400/45 bg-sky-500/20 font-medium text-sky-100"
                    : "border-white/10 bg-white/[0.03] text-slate-300 hover:border-white/20 hover:bg-white/[0.06]"
                }`}
              >
                {appName}
              </button>
            );
          })}
          <input
            type="text"
            aria-label="Simulate app in style playground"
            value={simApp}
            onChange={(e) => setSimApp(e.target.value)}
            placeholder="Custom app…"
            className="w-[104px] rounded-md border border-white/10 bg-white/[0.04] px-1.5 py-0.5 text-[10.5px] text-slate-200 placeholder:text-slate-500 focus:border-sky-400/50 focus:outline-none"
          />
        </div>

        {preview && (
          <span
            data-testid="style-playground-resolved-badge"
            className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium ${presetPillClasses(preview.resolvedStyle)}`}
          >
            <span>{presetLabel(preview.resolvedStyle)}</span>
            <span className="opacity-65">·</span>
            <span className="opacity-85">
              {resolutionSourceLabel(preview.resolutionSource)}
            </span>
          </span>
        )}
      </div>

      {/* Row 2: Sample chips + live Speak button + editable input */}
      <div className="space-y-1.5">
        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <div className="flex flex-wrap items-center gap-1">
            {SAMPLE_PRESETS.map((sample) => (
              <button
                key={sample.id}
                type="button"
                onClick={() => {
                  setSimApp(sample.app);
                  setInputText(sample.text);
                  setMicMeta(null);
                  setMicError(null);
                }}
                className="rounded border border-white/10 bg-white/[0.03] px-1.5 py-0.5 text-[10px] text-slate-300 transition hover:border-white/20 hover:bg-white/[0.07]"
              >
                {sample.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            aria-label={
              micState === "recording"
                ? "Stop and test spoken sample"
                : "Speak sample into style playground"
            }
            disabled={micState === "transcribing"}
            onClick={() => void handleToggleMic()}
            className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[10.5px] font-medium transition disabled:opacity-50 ${
              micState === "recording"
                ? "border-rose-400/50 bg-rose-500/20 text-rose-100 hover:bg-rose-500/30"
                : "border-sky-400/35 bg-sky-500/15 text-sky-200 hover:bg-sky-500/25"
            }`}
          >
            {micState === "transcribing" ? (
              <>
                <Loader2 className="h-3 w-3 animate-spin" />
                Transcribing…
              </>
            ) : micState === "recording" ? (
              <>
                <Square className="h-2.5 w-2.5 fill-current" />
                Stop & test
              </>
            ) : (
              <>
                <Mic className="h-3 w-3" />
                Speak to test
              </>
            )}
          </button>
        </div>

        <div className="space-y-1">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-[10px] font-medium text-slate-400">
              What you said (raw speech)
            </span>
            {micState === "recording" && (
              <div
                data-testid="style-playground-live-meter"
                className="flex items-center gap-1.5 text-[10px] text-rose-200"
              >
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-rose-400" />
                <span>
                  {micLiveStreaming
                    ? `Listening… ${micDurationSecs.toFixed(1)}s`
                    : `Listening (${micDurationSecs.toFixed(1)}s — transcribes on Stop)`}
                </span>
                <div className="h-1.5 w-12 overflow-hidden rounded-full bg-white/10">
                  <div
                    className="h-full rounded-full bg-rose-400 transition-all duration-75"
                    style={{
                      width: `${Math.max(8, Math.round(micLevel * 100))}%`,
                    }}
                  />
                </div>
              </div>
            )}
          </div>

          <textarea
            aria-label="Test dictation input"
            rows={2}
            value={inputText}
            onChange={(e) => {
              setInputText(e.target.value);
              setMicMeta(null);
            }}
            placeholder={
              micState === "recording"
                ? micLiveStreaming
                  ? "Listening… speak naturally and watch your words appear live…"
                  : "Listening… speak your phrase, then click Stop & test…"
                : "Type, paste, or click Speak to test how Bugle formats dictation…"
            }
            className={`w-full resize-none rounded-md border bg-[#0d111a]/80 px-2.5 py-1.5 text-[11.5px] leading-relaxed text-slate-100 placeholder:text-slate-500 focus:outline-none ${
              micState === "recording"
                ? "border-rose-400/50 ring-1 ring-rose-400/25"
                : "border-white/10 focus:border-sky-400/50"
            }`}
          />
        </div>

        {(micMeta || micError || previewError) && (
          <div className="flex flex-wrap items-center justify-between gap-2 text-[10px]">
            {micMeta && <span className="text-emerald-300/90">{micMeta}</span>}
            {(micError || previewError) && (
              <span className="text-rose-300">{micError || previewError}</span>
            )}
          </div>
        )}
      </div>

      {/* Row 3: Resolved output for the simulated app */}
      <div
        className={`rounded-md border px-2.5 py-2 ${presetActiveRing(resolvedStyle)}`}
      >
        <div className="mb-1 flex flex-wrap items-center justify-between gap-1.5">
          <span className="text-[10px] font-medium text-slate-300">
            What Bugle types in{" "}
            <span className="text-slate-100">{simApp.trim() || "Notes"}</span>
          </span>
          {defaultStyle !== "off" && onQuickSetDefaultStyle && (
            <button
              type="button"
              onClick={() => onQuickSetDefaultStyle("off")}
              className="text-[10px] text-slate-400 underline decoration-white/20 underline-offset-2 transition hover:text-slate-200"
            >
              Turn off for pure dictation
            </button>
          )}
        </div>
        <div
          data-testid="style-playground-output"
          className="min-h-[20px] whitespace-pre-wrap font-mono text-[11.5px] leading-relaxed text-white"
        >
          {preview ? preview.finalOutput || "(empty)" : "…"}
        </div>
        <p className="mt-1 text-[10px] text-slate-400">
          {styleSummary(resolvedStyle)}
        </p>
      </div>

      {/* Row 4: 4-way side-by-side comparison so users clearly see every preset vs Off */}
      {comparisonCards.length > 0 && (
        <div className="grid grid-cols-2 gap-1.5">
          {comparisonCards.map((card) => {
            const isActive = preview?.resolvedStyle === card.preset;
            return (
              <div
                key={card.preset}
                data-testid={`style-compare-${card.preset}`}
                className={`rounded-md border px-2 py-1.5 transition ${
                  isActive
                    ? presetActiveRing(card.preset)
                    : "border-white/8 bg-white/[0.015]"
                }`}
              >
                <div className="mb-0.5 flex items-center justify-between gap-1">
                  <span className="text-[10px] font-medium text-slate-300">
                    {card.label}
                  </span>
                  {isActive && (
                    <span className="rounded bg-white/10 px-1 py-0.2 text-[9px] font-medium text-white">
                      Active
                    </span>
                  )}
                </div>
                <div className="whitespace-pre-wrap break-words text-[10.5px] leading-snug text-slate-200">
                  {card.output || "(empty)"}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
