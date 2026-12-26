import { useState } from "react";

interface Recipe {
  id: string;
  shortTitle: string;
  title: string;
  tagline: string;
  highlights: string[];
  settingsJson: Record<string, unknown>;
}

const RECIPES: Recipe[] = [
  {
    id: "solo",
    shortTitle: "Quiet Solo Desk",
    title: "Quiet Solo Desk",
    tagline:
      "Zero-effort defaults — fastest hands-free dictation & Smart Turn auto-submit.",
    highlights: [
      "Adaptive standby VAD tracks your mic's idle room floor (works on both MacBook array and quiet USB/XLR mics).",
      "Dual-model streaming shows instant live partials while polishing pauses with large-v3-turbo.",
      "Calm circular Smart Turn ring + instant Switch-to-Submit in Orca, Claude, ChatGPT, and Cursor.",
    ],
    settingsJson: {
      alwaysOnVoiceType: true,
      alwaysOnVoiceScope: "allEditableInputs",
      vadThreshold: 0.025,
      streamingModel: null,
      dictationAutoSubmitEnabled: true,
      dictationAutoSubmitMode: "timed",
      autoSubmitAccelerateOnSwitch: true,
      askSendKeywordEnabled: true,
      askSendKeyword: "submit, send, send it",
    },
  },
  {
    id: "office",
    shortTitle: "Open Office / Speakers",
    title: "Open Office / Loud Speakers",
    tagline:
      "Blocks coworkers across the room and laptop YouTube bleed without losing sensitivity.",
    highlights: [
      "Enroll Owner Voice Lock (~1.7 ms on Apple Neural Engine) so only your voice wakes Always-On.",
      "Narrow Always-On scope to AI & coding apps so casual chatter never types into random browser fields.",
      "Keep manual ⌥Space unlocked (`ownerVoiceLockStrictManual: false`) as an instant fallback if your voice is hoarse.",
    ],
    settingsJson: {
      alwaysOnVoiceType: true,
      alwaysOnVoiceScope: "aiAndCodingAppsOnly",
      vadThreshold: 0.032,
      ownerVoiceLockEnabled: true,
      ownerVoiceLockThreshold: 0.38,
      ownerVoiceLockStrictManual: false,
    },
  },
  {
    id: "thoughtful",
    shortTitle: "Thoughtful Speaker",
    title: "Thoughtful / Slow Speaker",
    tagline:
      "Zero passive timer cutoffs — pause 5 seconds mid-thought without ever submitting early.",
    highlights: [
      "Switch `dictationAutoSubmitMode` to `switchOnly` to disable timed countdowns completely.",
      'Still lets you fire prompts effortlessly by switching panes/apps (Switch-to-Submit) or saying "submit" / "send".',
      "Increase `alwaysOnIdleStandbySecs` to 8 s if you take long pauses before continuing a sentence.",
    ],
    settingsJson: {
      alwaysOnVoiceType: true,
      alwaysOnIdleStandbySecs: 8,
      dictationAutoSubmitEnabled: true,
      dictationAutoSubmitMode: "switchOnly",
      autoSubmitAccelerateOnSwitch: true,
      askSendKeywordEnabled: true,
      askSendKeyword: "submit, send, send it",
    },
  },
  {
    id: "airpods",
    shortTitle: "AirPods / Bluetooth",
    title: "AirPods / Bluetooth Headphones",
    tagline:
      "Keep full-quality stereo music & video while Always-On stays instant.",
    highlights: [
      "Pin `inputDevice` to your MacBook Pro or USB desk mic while leaving macOS Sound Output on AirPods.",
      "Prevents Bluetooth headsets from dropping into low-bitrate mono HFP/SCO mode while Always-On is unmuted.",
      "If you rely on AirPods as your only mic, tap ⌥Space to mute Always-On while listening — muting closes CoreAudio completely.",
    ],
    settingsJson: {
      inputDevice: "MacBook Pro Microphone",
      alwaysOnVoiceType: true,
      vadThreshold: 0.025,
    },
  },
];

export default function PresetConfigurator() {
  const [activeId, setActiveId] = useState<string>("solo");
  const [copied, setCopied] = useState<boolean>(false);
  const active = RECIPES.find((r) => r.id === activeId) ?? RECIPES[0];
  const formattedJson = JSON.stringify({ stt: active.settingsJson }, null, 2);

  const handleCopy = () => {
    void navigator.clipboard?.writeText(formattedJson).then(() => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1400);
    });
  };

  return (
    <div className="hud-viz-shell not-content">
      <div className="hud-viz-toolbar">
        <div className="hud-viz-toolbar-row">
          <div className="hud-viz-group">
            <span className="hud-viz-label">Preset</span>
            {RECIPES.map((r) => (
              <button
                key={r.id}
                type="button"
                className="hud-viz-pill"
                data-active={r.id === active.id}
                onClick={() => {
                  setActiveId(r.id);
                  setCopied(false);
                }}
              >
                {r.shortTitle}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="hud-viz-inspector" style={{ gridTemplateColumns: "minmax(0, 1.05fr) minmax(0, 1fr)" }}>
        <div>
          <h3
            style={{
              margin: "0 0 0.35rem",
              fontSize: "1.08rem",
              fontWeight: 700,
              color: "#f8fafc",
            }}
          >
            {active.title}
          </h3>
          <p
            style={{
              margin: "0 0 0.9rem",
              fontSize: "0.86rem",
              color: "#94a3b8",
              lineHeight: 1.55,
            }}
          >
            {active.tagline}
          </p>
          <ul
            style={{
              margin: 0,
              paddingLeft: "1.1rem",
              display: "flex",
              flexDirection: "column",
              gap: "0.5rem",
              fontSize: "0.84rem",
              color: "#cbd5e1",
              lineHeight: 1.55,
            }}
          >
            {active.highlights.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>

        <div className="hud-json-card">
          <div className="hud-json-head">
            <span>settings.json · stt</span>
            <button
              type="button"
              className="hud-viz-pill"
              data-tone="emerald"
              data-active={copied}
              style={{ padding: "0.2rem 0.58rem", fontSize: "0.7rem" }}
              onClick={handleCopy}
            >
              {copied ? "Copied!" : "Copy JSON"}
            </button>
          </div>
          <pre className="hud-json-pre">
            <code>{formattedJson}</code>
          </pre>
        </div>
      </div>
    </div>
  );
}
