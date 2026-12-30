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
      "Zero-effort defaults — fastest hands-free voice typing & Smart Auto-Submit.",
    highlights: [
      "Adaptive standby VAD tracks your room floor automatically (works on built-in laptop mics and quiet USB/XLR mics).",
      "Live streaming shows instant partials while refining completed phrases on pauses.",
      "Calm Smart Turn countdown ring plus instant Switch-to-Submit in Orca, Claude Code, ChatGPT, and Cursor.",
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
      "Blocks coworkers across the room and laptop audio bleed without losing sensitivity.",
    highlights: [
      "Enroll Owner Voice Lock in Settings → Voice so only your voice wakes Always-On.",
      "Scope Always-On to coding & AI apps so casual chatter never types into random browser fields.",
      "Keep manual ⌥Space unlocked as an instant fallback if your voice is hoarse.",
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
      "Zero passive timer cutoffs — pause mid-thought for several seconds without ever submitting early.",
    highlights: [
      "Set dictationAutoSubmitMode to switchOnly to disable timed countdowns completely.",
      'Still send hands-free by switching panes/apps (Switch-to-Submit) or saying "submit" / "send".',
      "Raise alwaysOnIdleStandbySecs to 8 s if you take longer pauses between sentences.",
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
      "Pin inputDevice to your laptop or USB desk mic while leaving system Sound Output on AirPods.",
      "Prevents Bluetooth headsets from dropping into low-bitrate mono call mode while Always-On is active.",
      "If AirPods are your only mic, tap ⌥Space to mute Always-On while listening — muting closes the mic stream completely.",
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
            <span className="hud-viz-label">Desk Preset</span>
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

      <div className="hud-viz-inspector hud-preset-inspector">
        <div>
          <h3 className="hud-preset-title">{active.title}</h3>
          <p className="hud-preset-tagline">{active.tagline}</p>
          <ul className="hud-preset-list">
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
              className="hud-viz-pill hud-preset-copy"
              data-tone="emerald"
              data-active={copied}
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
