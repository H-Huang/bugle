import { useState } from "react";

type ScenarioId = "normal" | "quietUsb" | "coworker" | "quoted";
type NodeStatus = "pass" | "boost" | "block" | "hold" | "sleep" | "send";

interface StageTrace {
  status: NodeStatus;
  badge: string;
  headline: string;
  plainEnglish: string;
  beforeLabel: string;
  beforeValue: string;
  afterLabel: string;
  afterValue: string;
  visual: "wave-clean" | "wave-boost" | "wave-block" | "route" | "text-diff" | "submit" | "held" | "asleep";
  settingTip: { key: string; hint: string } | null;
}

interface Scenario {
  id: ScenarioId;
  label: string;
  spoken: string;
  context: string;
  resultBadge: string;
  resultTone: "emerald" | "rose" | "amber";
  stages: StageTrace[];
}

interface StageMeta {
  num: string;
  short: string;
  question: string;
  color: string;
  source: string;
  docHref: string;
  docLabel: string;
}

const DOCS_BASE = "/computer-hud/guide";

const STAGE_META: StageMeta[] = [
  {
    num: "1",
    short: "Mic",
    question: "Grab audio cleanly",
    color: "#38bdf8",
    source: "crates/perception/src/audio.rs",
    docHref: `${DOCS_BASE}/architecture/capture-and-dsp/`,
    docLabel: "1. Mic & Audio Cleanup",
  },
  {
    num: "2",
    short: "Level",
    question: "Clean & balance volume",
    color: "#22d3ee",
    source: "crates/dictation-core/src/dsp.rs",
    docHref: `${DOCS_BASE}/architecture/capture-and-dsp/`,
    docLabel: "1. Mic & Audio Cleanup",
  },
  {
    num: "3",
    short: "Wake Guard",
    question: "Should we wake up?",
    color: "#a78bfa",
    source: "apps/desktop/src-tauri/src/always_on_voice.rs",
    docHref: `${DOCS_BASE}/architecture/wake-gates-and-voice-lock/`,
    docLabel: "2. Wake, Privacy & Safety",
  },
  {
    num: "4",
    short: "Target",
    question: "Where should text go?",
    color: "#60a5fa",
    source: "apps/desktop/src-tauri/src/dictation.rs",
    docHref: `${DOCS_BASE}/guides/voice-typing/`,
    docLabel: "3. Context & Target Routing",
  },
  {
    num: "5",
    short: "Transcribe",
    question: "Turn speech into words",
    color: "#34d399",
    source: "crates/dictation-core/src/engine.rs",
    docHref: `${DOCS_BASE}/architecture/streaming-stt-and-text/`,
    docLabel: "4. Speech, Diff & Polish",
  },
  {
    num: "6",
    short: "Polish",
    question: "Remove 'um' & fix terms",
    color: "#fbbf24",
    source: "crates/dictation-core/src/text_pipeline.rs",
    docHref: `${DOCS_BASE}/architecture/streaming-stt-and-text/`,
    docLabel: "4. Speech, Diff & Polish",
  },
  {
    num: "7",
    short: "Send",
    question: "Press Enter or wait?",
    color: "#fb7185",
    source: "crates/dictation-core/src/turn_detector.rs",
    docHref: `${DOCS_BASE}/guides/auto-submit-and-keywords/`,
    docLabel: "5. Turn Detection & Auto-Submit",
  },
];

function buildScenarios(
  voiceLockOn: boolean,
  smartPolishOn: boolean,
  switchOnly: boolean
): Record<ScenarioId, Scenario> {
  return {
    normal: {
      id: "normal",
      label: "Normal Speech",
      spoken: '"Um, run the clippy check, submit"',
      context: "Cursor is inside Orca terminal · MacBook mic",
      resultBadge: 'Typed "Run the clippy check" + Pressed ⏎',
      resultTone: "emerald",
      stages: [
        {
          status: "pass",
          badge: "16 kHz",
          headline: "Captures your mic locally",
          plainEnglish:
            "Converts your microphone feed to 16 kHz mono on-device. If you plug in a new USB mic while idle, it switches automatically within 2 seconds.",
          beforeLabel: "Mic input",
          beforeValue: "48 kHz MacBook Pro Mic",
          afterLabel: "Output",
          afterValue: "16 kHz mono stream (0% cloud)",
          visual: "wave-clean",
          settingTip: {
            key: "stt.inputDevice",
            hint: "Pin a desk mic if you use AirPods for music.",
          },
        },
        {
          status: "pass",
          badge: "Clean",
          headline: "Removes desk hum & balances volume",
          plainEnglish:
            "Filters out low-frequency fan/AC rumble below 100 Hz and keeps speech at a steady, clear volume while holding silence dead quiet.",
          beforeLabel: "Raw audio",
          beforeValue: "Speech + laptop fan hum",
          afterLabel: "Leveled audio",
          afterValue: "Crisp speech · silence muted",
          visual: "wave-clean",
          settingTip: {
            key: "stt.vadThreshold",
            hint: "Default 0.025 adapts automatically to your room.",
          },
        },
        {
          status: "pass",
          badge: voiceLockOn ? "Verified" : "Passed",
          headline: "All wake guards pass (~1% CPU)",
          plainEnglish: voiceLockOn
            ? "Confirms your cursor is in a real text box, your voice is close to the mic, Silero hears speech, and Owner Voice Lock matches your voiceprint."
            : "Confirms your cursor is in a real text box (not a password), your voice is close to the mic, and Silero VAD hears real speech.",
          beforeLabel: "Checks",
          beforeValue: voiceLockOn
            ? "Text box ✓ · Near-field ✓ · Silero ✓ · Your voice ✓"
            : "Text box ✓ · Near-field ✓ · Silero ✓",
          afterLabel: "Decision",
          afterValue: "Wake Whisper (pre-roll audio kept)",
          visual: "wave-clean",
          settingTip: {
            key: "stt.alwaysOnVoiceScope",
            hint: "Limit to AI & coding apps if you want fewer wakes.",
          },
        },
        {
          status: "pass",
          badge: "External App",
          headline: "Routes straight to Orca",
          plainEnglish:
            "Hands the buffered opening words straight to the active target — OS typing for external apps, or instant local IPC for the HUD chat bar.",
          beforeLabel: "Focused app",
          beforeValue: "Orca (editable terminal prompt)",
          afterLabel: "Delivery",
          afterValue: "Live keystroke stream · 0 clipped words",
          visual: "route",
          settingTip: {
            key: "⌥Space",
            hint: "Press anytime to mute Always-On or use Push-to-Talk.",
          },
        },
        {
          status: "pass",
          badge: "2-Pass GPU",
          headline: "Fast live draft, then high-accuracy polish",
          plainEnglish:
            "Shows instant words while you talk using a fast model, then upgrades accuracy with large-v3-turbo when you pause. Uses your screen terms as hints.",
          beforeLabel: "Live partial",
          beforeValue: '"Um, run the clippy check, submit"',
          afterLabel: "Final pass",
          afterValue: '"Um, run the clippy check, submit"',
          visual: "text-diff",
          settingTip: {
            key: "stt.streamingModel",
            hint: "Auto Dual-Model by default for speed + accuracy.",
          },
        },
        {
          status: "pass",
          badge: smartPolishOn ? "Clean + LLM" : "<1 ms",
          headline: smartPolishOn
            ? "Strips 'Um' & checks grammar with Smart Polish"
            : "Strips 'Um' & applies your vocabulary",
          plainEnglish: smartPolishOn
            ? "Instantly removes filler words ('um', 'uh'), fixes your custom terms, and runs an optional LLM rewrite only if Whisper wasn't confident."
            : "Instantly removes hesitation fillers ('um', 'uh') and enforces your custom spelling rules in under 1 millisecond.",
          beforeLabel: "Before cleanup",
          beforeValue: '"Um, run the clippy check, submit"',
          afterLabel: "After cleanup",
          afterValue: '"Run the clippy check, submit"',
          visual: "text-diff",
          settingTip: {
            key: "stt.customVocabulary",
            hint: 'Add jargon like "Orca = orka" so it always spells right.',
          },
        },
        {
          status: "send",
          badge: "Sent ⏎",
          headline: 'Strips "submit" and presses Enter',
          plainEnglish: switchOnly
            ? 'In Switch-Only mode there are no countdown timers — saying "submit" (or switching panes) strips the keyword and sends immediately.'
            : 'Detects trailing "submit" after a tiny 250 ms quiet tail, deletes the word, and presses Enter. (Or just wait for the Smart Turn ring / switch panes.)',
          beforeLabel: "Dictated text",
          beforeValue: '"Run the clippy check, submit"',
          afterLabel: "Final action",
          afterValue: 'Typed "Run the clippy check" → Pressed ⏎',
          visual: "submit",
          settingTip: {
            key: "stt.askSendKeyword",
            hint: 'Customize words (default: "submit, send, send it").',
          },
        },
      ],
    },

    quietUsb: {
      id: "quietUsb",
      label: "Quiet USB Mic",
      spoken: '"Fix the sidebar alignment"',
      context: "Low-gain USB/XLR mic (-46 dB) · Cursor in Cursor IDE",
      resultBadge: 'Boosted +18 dB → Typed "Fix the sidebar alignment"',
      resultTone: "emerald",
      stages: [
        {
          status: "pass",
          badge: "Low Signal",
          headline: "Quiet mic enters very soft",
          plainEnglish:
            "Many USB & XLR mics (like Fifine or SM7B) output 10× quieter audio than a MacBook mic. Bugle keeps the raw feed intact for Stage 2.",
          beforeLabel: "Mic input",
          beforeValue: "USB Mic · ~0.005 RMS (very quiet)",
          afterLabel: "Status",
          afterValue: "Passed to adaptive DSP",
          visual: "wave-boost",
          settingTip: {
            key: "stt.inputDevice",
            hint: "Auto-switches when you plug/unplug your USB mic.",
          },
        },
        {
          status: "boost",
          badge: "Boost +18 dB",
          headline: "Learns quiet room floor & boosts speech",
          plainEnglish:
            "Instead of using a fixed loudness cutoff that would chop off quiet mics, it tracks your mic's idle room floor and smoothly boosts your voice up to +20 dB.",
          beforeLabel: "Raw level",
          beforeValue: "Tiny waveform (-46 dBFS)",
          afterLabel: "After AGC",
          afterValue: "Full speech (-24 dBFS) · quiet tail preserved",
          visual: "wave-boost",
          settingTip: {
            key: "stt.vadThreshold",
            hint: "Keep at 0.025 (<= 0.035) so adaptive boosting stays on.",
          },
        },
        {
          status: "pass",
          badge: "Woke Cleanly",
          headline: "Wakes on the very first syllable",
          plainEnglish:
            "Because your voice is still much louder than your mic's own quiet room floor (high SNR), the wake guard recognizes close speech immediately.",
          beforeLabel: "Signal vs room",
          beforeValue: "Speech is 6× louder than idle floor",
          afterLabel: "Decision",
          afterValue: "Wake Whisper · zero clipped first words",
          visual: "wave-clean",
          settingTip: null,
        },
        {
          status: "pass",
          badge: "External App",
          headline: "Routes to Cursor IDE",
          plainEnglish:
            "Streams keystrokes straight into the focused Cursor prompt while keeping the pre-roll audio intact.",
          beforeLabel: "Focused app",
          beforeValue: "Cursor (chat input)",
          afterLabel: "Delivery",
          afterValue: "Live keystroke stream",
          visual: "route",
          settingTip: null,
        },
        {
          status: "pass",
          badge: "2-Pass GPU",
          headline: "Transcribes cleanly with leveled audio",
          plainEnglish:
            "Whisper receives normalized speech instead of faint audio, preventing dropped words or silent hallucinations.",
          beforeLabel: "Leveled audio",
          beforeValue: "-24 dBFS consistent volume",
          afterLabel: "Transcript",
          afterValue: '"Fix the sidebar alignment"',
          visual: "text-diff",
          settingTip: null,
        },
        {
          status: "pass",
          badge: "<1 ms",
          headline: "Text is already clean",
          plainEnglish:
            "No fillers to remove; preserves clean punctuation and capitalization automatically.",
          beforeLabel: "Before",
          beforeValue: '"Fix the sidebar alignment"',
          afterLabel: "After",
          afterValue: '"Fix the sidebar alignment"',
          visual: "text-diff",
          settingTip: null,
        },
        {
          status: "send",
          badge: switchOnly ? "Armed" : "Smart Ring",
          headline: switchOnly
            ? "Stays armed until you switch or say submit"
            : "Shows calm countdown ring (or click away to send)",
          plainEnglish: switchOnly
            ? "No timer will interrupt you. Switch windows/panes to fire it in the background, or say 'submit'."
            : "Cursor is in the AI-app allowlist, so a calm 2.5–3.8 s ring appears. Keep talking to pause it, or click away to send immediately.",
          beforeLabel: "Turn status",
          beforeValue: "Complete sentence detected",
          afterLabel: "Action",
          afterValue: switchOnly
            ? "Waiting for switch or keyword"
            : "Calm ring → Auto-submits (Esc cancels)",
          visual: "submit",
          settingTip: {
            key: "stt.dictationAutoSubmitMode",
            hint: "Pick 'switchOnly' if you hate countdown timers.",
          },
        },
      ],
    },

    coworker: {
      id: "coworker",
      label: "Coworker / Speaker Bleed",
      spoken: '"Hey did you see that video?"',
      context: "Someone talks across the room or YouTube plays on speakers",
      resultBadge: "Blocked at Stage 3 · Metal GPU stayed asleep (0% GPU)",
      resultTone: "rose",
      stages: [
        {
          status: "pass",
          badge: "16 kHz",
          headline: "Mic hears background sound",
          plainEnglish:
            "Your microphone physically picks up distant voices or laptop speakers in the room.",
          beforeLabel: "Room audio",
          beforeValue: "Distant voice / speaker bleed",
          afterLabel: "Status",
          afterValue: "Sent to pre-AGC measurement",
          visual: "wave-block",
          settingTip: null,
        },
        {
          status: "pass",
          badge: "Measured",
          headline: "Measures raw loudness BEFORE boosting",
          plainEnglish:
            "Crucially, Bugle inspects how quiet the voice was BEFORE auto-gain boosts it — so a distant coworker isn't artificially boosted to look close.",
          beforeLabel: "Raw peak",
          beforeValue: "10× quieter than your close voice",
          afterLabel: "Signal note",
          afterValue: "Flagged as far-field / low SNR",
          visual: "wave-block",
          settingTip: null,
        },
        {
          status: "block",
          badge: "BLOCKED",
          headline: voiceLockOn
            ? "Blocked by Near-Field + Owner Voice Lock"
            : "Blocked by Near-Field Distance Guard",
          plainEnglish: voiceLockOn
            ? "Two walls stop it: raw loudness is too far from the mic, AND Apple Neural Engine Voice Lock (~1.7 ms) sees the voiceprint isn't yours."
            : "Raw pre-AGC loudness is far below your normal close-mic voice (and tightens further when speakers are playing), so Always-On stays silent.",
          beforeLabel: "Incoming",
          beforeValue: "Far voice / non-owner voiceprint",
          afterLabel: "Decision",
          afterValue: "REJECTED · Never wakes Whisper",
          visual: "wave-block",
          settingTip: {
            key: "stt.ownerVoiceLockEnabled",
            hint: "Turn on in loud offices (10 s enrollment, ~1.7 ms ANE).",
          },
        },
        {
          status: "sleep",
          badge: "Asleep",
          headline: "Never reached — nothing typed",
          plainEnglish:
            "Because Stage 3 rejected the audio, your focused app is completely untouched.",
          beforeLabel: "App impact",
          beforeValue: "None",
          afterLabel: "Cursor",
          afterValue: "Unchanged",
          visual: "asleep",
          settingTip: null,
        },
        {
          status: "sleep",
          badge: "0% GPU",
          headline: "Metal GPU stayed asleep",
          plainEnglish:
            "Whisper never even ran — zero battery drain, zero GPU heat, zero random garbage text.",
          beforeLabel: "GPU usage",
          beforeValue: "0%",
          afterLabel: "Status",
          afterValue: "Idle standby",
          visual: "asleep",
          settingTip: null,
        },
        {
          status: "sleep",
          badge: "Asleep",
          headline: "Skipped",
          plainEnglish: "No text was produced to clean up.",
          beforeLabel: "Status",
          beforeValue: "Idle",
          afterLabel: "Status",
          afterValue: "Idle",
          visual: "asleep",
          settingTip: null,
        },
        {
          status: "sleep",
          badge: "Asleep",
          headline: "Skipped",
          plainEnglish: "Nothing typed, nothing submitted.",
          beforeLabel: "Status",
          beforeValue: "Idle",
          afterLabel: "Status",
          afterValue: "Idle",
          visual: "asleep",
          settingTip: null,
        },
      ],
    },

    quoted: {
      id: "quoted",
      label: 'Quoting "say submit"',
      spoken: '"Tell the user to say submit"',
      context: "You talk ABOUT the submit keyword inside a normal sentence",
      resultBadge: 'Guard triggered → Typed full sentence, did NOT press ⏎',
      resultTone: "amber",
      stages: [
        {
          status: "pass",
          badge: "16 kHz",
          headline: "Captures your voice cleanly",
          plainEnglish: "Normal close-mic speech enters the pipeline.",
          beforeLabel: "Mic input",
          beforeValue: "Close-mic speech",
          afterLabel: "Output",
          afterValue: "16 kHz mono stream",
          visual: "wave-clean",
          settingTip: null,
        },
        {
          status: "pass",
          badge: "Clean",
          headline: "Filters hum & levels speech",
          plainEnglish: "Standard 100 Hz high-pass and gentle leveling.",
          beforeLabel: "Raw audio",
          beforeValue: "Clear speech",
          afterLabel: "Leveled audio",
          afterValue: "Normalized -24 dBFS",
          visual: "wave-clean",
          settingTip: null,
        },
        {
          status: "pass",
          badge: "Passed",
          headline: "All wake guards pass",
          plainEnglish: "Cursor is in an editable field and speech is close-mic.",
          beforeLabel: "Checks",
          beforeValue: "Text box ✓ · Near-field ✓ · Silero ✓",
          afterLabel: "Decision",
          afterValue: "Wake Whisper",
          visual: "wave-clean",
          settingTip: null,
        },
        {
          status: "pass",
          badge: "External App",
          headline: "Routes to your active prompt",
          plainEnglish: "Streams text into the focused window.",
          beforeLabel: "Focused app",
          beforeValue: "Orca / Slack / Docs",
          afterLabel: "Delivery",
          afterValue: "Live keystroke stream",
          visual: "route",
          settingTip: null,
        },
        {
          status: "pass",
          badge: "2-Pass GPU",
          headline: "Transcribes the full sentence",
          plainEnglish:
            "Whisper outputs the exact words you spoke, ending with the word 'submit'.",
          beforeLabel: "Audio",
          beforeValue: "Spoken sentence",
          afterLabel: "Transcript",
          afterValue: '"Tell the user to say submit"',
          visual: "text-diff",
          settingTip: null,
        },
        {
          status: "pass",
          badge: "<1 ms",
          headline: "No fillers to strip",
          plainEnglish: "Keeps the sentence verbatim.",
          beforeLabel: "Before",
          beforeValue: '"Tell the user to say submit"',
          afterLabel: "After",
          afterValue: '"Tell the user to say submit"',
          visual: "text-diff",
          settingTip: null,
        },
        {
          status: "hold",
          badge: "HELD · No ⏎",
          headline: 'Grammar guard sees "say" before "submit"',
          plainEnglish:
            'Single-word keywords are protected by a grammar & quoting guard. Because "say" directly precedes "submit" (just like "to submit", "auto-submit", or "click send"), it treats it as normal English and does NOT press Enter.',
          beforeLabel: "Preceding word",
          beforeValue: '"...to [say] submit" → quoting verb!',
          afterLabel: "Final action",
          afterValue: 'Kept typing "Tell the user to say submit" · No ⏎',
          visual: "held",
          settingTip: {
            key: "stt.askSendKeyword",
            hint: "Multi-word phrases like 'send it' always trigger intentionally.",
          },
        },
      ],
    },
  };
}

function WaveformSvg({
  mode,
}: {
  mode: "wave-clean" | "wave-boost" | "wave-block";
}) {
  const bars = [
    18, 28, 42, 68, 52, 84, 62, 34, 72, 90, 56, 40, 78, 60, 30, 48, 24, 14,
  ];
  const leftColor =
    mode === "wave-block"
      ? "#fb7185"
      : mode === "wave-boost"
      ? "#38bdf8"
      : "#38bdf8";
  const rightColor =
    mode === "wave-block"
      ? "#334155"
      : mode === "wave-boost"
      ? "#34d399"
      : "#34d399";

  return (
    <div className="hud-trace-wave-box">
      <div className="hud-trace-wave-col">
        <span className="hud-trace-micro">BEFORE</span>
        <svg viewBox="0 0 180 48" className="hud-wave-svg" aria-hidden="true">
          {bars.map((h, i) => {
            const scale = mode === "wave-boost" ? 0.22 : mode === "wave-block" ? 0.35 : 0.72;
            const barH = Math.max(4, h * scale * 0.46);
            return (
              <rect
                key={i}
                x={i * 10 + 2}
                y={24 - barH / 2}
                width={5}
                height={barH}
                rx={2.5}
                fill={leftColor}
                opacity={mode === "wave-boost" ? 0.7 : 0.85}
              />
            );
          })}
        </svg>
      </div>

      <span className="hud-trace-arrow" aria-hidden="true">
        {mode === "wave-block" ? "✕" : "→"}
      </span>

      <div className="hud-trace-wave-col">
        <span className="hud-trace-micro">
          {mode === "wave-block"
            ? "STOPPED"
            : mode === "wave-boost"
            ? "AFTER +18 dB AGC"
            : "CLEAN SIGNAL"}
        </span>
        <svg viewBox="0 0 180 48" className="hud-wave-svg" aria-hidden="true">
          {bars.map((h, i) => {
            const scale = mode === "wave-block" ? 0.08 : 0.92;
            const barH = Math.max(3, h * scale * 0.46);
            return (
              <rect
                key={i}
                x={i * 10 + 2}
                y={24 - barH / 2}
                width={5}
                height={barH}
                rx={2.5}
                fill={rightColor}
                opacity={mode === "wave-block" ? 0.45 : 0.95}
              />
            );
          })}
        </svg>
      </div>
    </div>
  );
}

export default function VoicePipelineExplorer() {
  const [scenarioId, setScenarioId] = useState<ScenarioId>("normal");
  const [selectedIdx, setSelectedIdx] = useState<number>(6);
  const [voiceLockOn, setVoiceLockOn] = useState<boolean>(true);
  const [smartPolishOn, setSmartPolishOn] = useState<boolean>(false);
  const [switchOnly, setSwitchOnly] = useState<boolean>(false);

  const scenarios = buildScenarios(voiceLockOn, smartPolishOn, switchOnly);
  const scenario = scenarios[scenarioId];
  const stageMeta = STAGE_META[selectedIdx];
  const trace = scenario.stages[selectedIdx];

  const handleSelectScenario = (id: ScenarioId) => {
    setScenarioId(id);
    if (id === "quietUsb") setSelectedIdx(1);
    else if (id === "coworker") setSelectedIdx(2);
    else if (id === "quoted") setSelectedIdx(6);
    else setSelectedIdx(6);
  };

  return (
    <div className="hud-viz-shell not-content">
      {/* Top Scenario & Module Bar */}
      <div className="hud-viz-toolbar">
        <div className="hud-viz-toolbar-row">
          <div className="hud-viz-group">
            <span className="hud-viz-label">Try a case</span>
            {(["normal", "quietUsb", "coworker", "quoted"] as ScenarioId[]).map(
              (id) => (
                <button
                  key={id}
                  type="button"
                  className="hud-viz-pill"
                  data-active={scenarioId === id}
                  onClick={() => handleSelectScenario(id)}
                >
                  {scenarios[id].label}
                </button>
              )
            )}
          </div>
        </div>

        <div className="hud-viz-toolbar-row">
          <div className="hud-viz-group">
            <span className="hud-viz-label">Options</span>
            <button
              type="button"
              className="hud-viz-pill"
              data-tone="purple"
              data-active={voiceLockOn}
              onClick={() => setVoiceLockOn((v) => !v)}
            >
              <span className="hud-viz-dot" aria-hidden="true" />
              Owner Voice Lock
            </button>
            <button
              type="button"
              className="hud-viz-pill"
              data-tone="emerald"
              data-active={smartPolishOn}
              onClick={() => setSmartPolishOn((v) => !v)}
            >
              <span className="hud-viz-dot" aria-hidden="true" />
              Smart Polish LLM
            </button>
            <button
              type="button"
              className="hud-viz-pill"
              data-active={switchOnly}
              onClick={() => setSwitchOnly((v) => !v)}
            >
              <span className="hud-viz-dot" aria-hidden="true" />
              {switchOnly ? "Switch-Only (No Timer)" : "Timed Ring + Switch"}
            </button>
          </div>
        </div>
      </div>

      {/* Concrete Input -> Outcome Banner */}
      <div className="hud-trace-banner">
        <div className="hud-trace-input">
          <span className="hud-trace-micro">SPOKEN INPUT</span>
          <strong className="hud-trace-quote">{scenario.spoken}</strong>
          <span className="hud-trace-ctx">{scenario.context}</span>
        </div>
        <div className="hud-trace-outcome" data-tone={scenario.resultTone}>
          <span className="hud-trace-micro">FINAL RESULT</span>
          <strong>{scenario.resultBadge}</strong>
        </div>
      </div>

      {/* 7-Stage Connected Visual Flow Diagram */}
      <div className="hud-flow-diagram" role="tablist" aria-label="Voice pipeline stages">
        {STAGE_META.map((meta, idx) => {
          const st = scenario.stages[idx];
          const isSelected = idx === selectedIdx;
          return (
            <button
              key={meta.num}
              type="button"
              role="tab"
              aria-selected={isSelected}
              className="hud-flow-node"
              data-selected={isSelected}
              data-status={st.status}
              style={{ "--node-color": meta.color } as React.CSSProperties}
              onClick={() => setSelectedIdx(idx)}
            >
              <div className="hud-flow-node-top">
                <span className="hud-flow-num">{meta.num}</span>
                <span className="hud-flow-chip" data-status={st.status}>
                  {st.badge}
                </span>
              </div>
              <span className="hud-flow-title">{meta.short}</span>
              <span className="hud-flow-q">{meta.question}</span>
            </button>
          );
        })}
      </div>

      {/* Human-Readable Stage Detail + Live Visual Before/After */}
      <div className="hud-trace-detail">
        <div>
          <div className="hud-trace-head">
            <span
              className="hud-viz-badge"
              style={{ borderColor: stageMeta.color, color: stageMeta.color }}
            >
              Step {stageMeta.num} · {stageMeta.short}
            </span>
            <span className="hud-flow-chip" data-status={trace.status}>
              {trace.badge}
            </span>
          </div>

          <h3 className="hud-trace-title">{trace.headline}</h3>
          <p className="hud-trace-copy">{trace.plainEnglish}</p>

          {trace.settingTip && (
            <div className="hud-trace-tip">
              <code>{trace.settingTip.key}</code>
              <span>{trace.settingTip.hint}</span>
            </div>
          )}

          <div className="hud-trace-actions">
            <a href={stageMeta.docHref} className="hud-trace-doc-link">
              Read deep dive: {stageMeta.docLabel} →
            </a>
          </div>
        </div>

        <div className="hud-trace-visual-panel">
          {(trace.visual === "wave-clean" ||
            trace.visual === "wave-boost" ||
            trace.visual === "wave-block") && (
            <WaveformSvg mode={trace.visual} />
          )}

          <div className="hud-io-pair">
            <div className="hud-io-box">
              <span className="hud-trace-micro">{trace.beforeLabel}</span>
              <div className="hud-io-val">{trace.beforeValue}</div>
            </div>
            <div className="hud-io-box" data-status={trace.status}>
              <span className="hud-trace-micro">{trace.afterLabel}</span>
              <div className="hud-io-val">{trace.afterValue}</div>
            </div>
          </div>

          <div className="hud-trace-source">
            <span>Code:</span> <code>{stageMeta.source}</code>
          </div>
        </div>
      </div>
    </div>
  );
}
