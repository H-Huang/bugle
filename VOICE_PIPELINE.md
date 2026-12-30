# Bugle — Voice Pipeline Architecture & Configuration Guide

This document maps the entire voice stack end-to-end: **what each stage does**, **where it lives in code**, **every user-facing degree of freedom**, **which modules are optional/opt-in**, and **the internal tuning constants** that govern latency and noise rejection.

---

## 1. End-to-End Pipeline Overview

```mermaid
flowchart TD
    Mic["1. Mic Capture (cpal · 48k/44.1k/16k/8k -> 16 kHz mono f32)<br/>2s idle default-device hot-swap · HFP/A2DP auto-recovery"]
    Ring["Dev Flight Recorder (5-min raw RAM ring · optional)"]
    DSP["2. Pre-Processing DSP<br/>100 Hz HPF · MicLevelTracker (room floor + speech RMS)<br/>SNR-relative noise gate · Continuous AGC (+20 dB -> 0.065 RMS)"]

    Mic --> Ring
    Mic --> DSP

    DSP --> Wake["3. Always-On Wake & Eligibility Gates (Idle Standby)<br/>Live AX editable check · Scope · AFK 30s · Room cooldown 18s · TTS cooldown<br/>Pre-AGC near-field SNR · Post-AGC RMS · Silero VAD<br/>Optional: Owner Voice Lock (ANE CAM++ wake + mid-session)"]
    PTT["Manual Trigger (⌥Space / Mic button)"]

    Wake --> Route["4. Target Router"]
    PTT --> Route

    Route -->|"HUD PromptBar focused"| PB["PromptBar Voice (IPC 'prompt-bar-voice')"]
    Route -->|"Anchor Pill focused"| AP["Anchor Pill Voice (IPC 'anchor-pill-voice')"]
    Route -->|"Editable external app"| Ext["Live Dictation (OS Keystroke Injection)"]
    Route -->|"Non-editable app / Ask mode"| Ask["Ask HUD Voice (LLM / VLM)"]
    Route -->|"Record / Call Mode"| Rec["Dual-Stream Call Transcript + Diarization"]

    PB --> STT["5. Streaming STT & Diff<br/>Parakeet TDT ONNX (default EN) + Shallow-Fusion Hotword Trie<br/>or Whisper (Metal GPU / Multilingual / Cloud)<br/>Unified DSP + Silero recent-speech detector"]
    AP --> STT
    Ext --> STT
    Ask --> STT

    STT --> Text["6. Text Post-Processing<br/>Filler removal · Custom Vocab + Adaptive User Profile<br/>Optional: Confidence-gated Smart Polish LLM<br/>Optional: Auto-learn rare terms · Stage 2 Personal LoRA"]

    Text --> Submit["7. End-of-Turn & Submission<br/>Spoken Submit Keyword (with quoting/grammar guard)<br/>Smart Turn prosody + syntactic closure + cadence bias<br/>Switch-to-Submit ('Fire & Walk Away') · Attention Queue Auto-Next"]

    Submit --> Post["Post-Session<br/>Continue-to-Amend (Ask HUD) · Idle return to VAD standby<br/>Optional: Spoken Agent Reply (TTS) · Local Voice Dataset (default localOnly)"]
```

---

## 2. The 5 Voice Modes (What Runs Where)

| Mode | How It Starts | Where Text Goes | How It Submits / Stops | Primary File(s) |
| --- | --- | --- | --- | --- |
| **External Live Dictation** | Focus-Armed Always-On wake in an editable app, or `⌥Space` | Injected live via OS keystrokes (`LiveDictationEngine` prefix-locked diff) | Spoken keyword, Smart Turn countdown (`timed`), Switch-to-Submit, `⌥↩`, or `⌥Space` | `apps/desktop/src-tauri/src/dictation.rs`, `crates/dictation-core/src/engine.rs` |
| **HUD PromptBar Dictation** | Always-On wake or `⌥Space` / Mic button while HUD chat box is focused | Streamed directly into `PromptBar` over Tauri IPC (`prompt-bar-voice`); never steals OS focus | Spoken keyword, auto-armed pause (`1.55 s`), `Enter`, or `⌥Space` | `apps/desktop/src-tauri/src/dictation.rs`, `apps/desktop/src/tools/PromptBar.tsx` |
| **Anchor Pill Dictation** | `⌥Space` or inline Mic button while Anchor Pill is expanded & focused | Streamed into Anchor Pill follow-up input over IPC (`anchor-pill-voice`) | Manual stop / `Enter` | `apps/desktop/src-tauri/src/dictation.rs`, `apps/desktop/src-tauri/src/anchor_pill.rs` |
| **Ask HUD Voice** | `⌥Space` in a non-editable app, or context switch during live dictation | Ask HUD streaming card -> Active LLM / VLM target | Spoken keyword, Smart Auto-Send (with 1.8 s Continue-to-Amend), `⌥↩`, or `⌥Space` | `apps/desktop/src-tauri/src/dictation.rs`, `crates/desktop-core/src/text_helpers.rs` |
| **Record / Call Mode** | User opens Record / Transcript drawer (optional mic + system audio) | Diarized rolling transcript + Call Copilot / Dashcam memory | Manual stop; pauses Always-On when "Your Mic" is active | `crates/perception/src/audio.rs`, `crates/dictation-core/src/record.rs`, `crates/dictation-core/src/diarization.rs` |

> **Spoken Voice Flagging** runs inline during Live Dictation: saying `"flag dictation ..."` (or pressing `⌘⌥⇧F`) backspaces the phrase and saves a permanent Dev Flight Recorder repro bundle (`raw.wav`, `processed.wav`, `trace.json`, `logs.txt`).

---

## 3. Stage-by-Stage Breakdown

### Stage 1 — Audio Capture, Resampling & Recovery
- **Code:** `crates/perception/src/audio.rs`
- Captures raw PCM via `cpal` (CoreAudio / WASAPI / ALSA) and resamples 48 kHz / 44.1 kHz / 16 kHz / 8 kHz down to **16 kHz mono `f32`**.
- **Bluetooth / HFP resilience:** `StreamRecoveryPolicy` auto-reopens dropped streams when AirPods/headsets switch between A2DP and HFP/SCO.
- **OS default-device hot-swap:** When `stt.inputDevice` is `None` ("System Default") and the mic is strictly idle (neither recording nor mid-speech), probes the OS default input every **2 s** and seamlessly reopens + resets DSP trackers if a USB mic or dock was plugged in.
- **Clean mic release:** When Always-On is muted (and neither Call Mic nor legacy VAD is active), the OS audio stream is closed completely (macOS orange mic dot turns off; Bluetooth headsets return to full-quality A2DP).

### Stage 2 — Pre-Processing DSP
- **Code:** `crates/dictation-core/src/dsp.rs`
- **High-Pass Filter (`HighPass16k`):** 1st-order ~100 Hz cutoff strips DC offset, fan hum, AC rumble, and desk thumps.
- **Per-Mic Level Tracking (`MicLevelTracker`):** Tracks each microphone's ambient room floor (fast downward adaptation, slow upward drift, ignoring `>2.2×` speech spikes) and close-mic speech RMS. Resets automatically on mic change.
- **SNR-Relative Noise Gate:** In normal/quiet sensitivity (`vadThreshold <= 0.035`), gates relative to the mic's tracked floor (`2.8×–5.0×` SNR, min `0.0008` RMS) so quiet USB/XLR mics aren't choked; in strict noisy-room mode (`> 0.035`), enforces a hard RMS floor.
- **Continuous Speech AGC:** Lifts speech smoothly toward `-24 dBFS` (`0.065` RMS, max `+20 dB` / `10×` gain) while clamping gated silence `<= 0.00045` RMS (`-67 dBFS`) so Whisper doesn't hallucinate on boosted room tone.

### Stage 3 — Focus-Armed Always-On Eligibility & Wake Gates
- **Code:** `apps/desktop/src-tauri/src/always_on_voice.rs`, `crates/perception/src/audio.rs`, `apps/desktop/src-tauri/src/owner_voice.rs`
- **Context Eligibility (must ALL pass before waking):**
  1. Enabled, unmuted, Local Whisper active, not already dictating, Call Mic inactive, no active meeting context.
  2. Not Privacy-Guarded / redacted (e.g. 1Password), not paused for a live room conversation (`18 s` cooldown after non-owner room speech), not AFK (`<= 30 s` since last OS keyboard/mouse/scroll input), and outside `500 ms` TTS playback cooldown.
  3. Fresh `<2 ms` Accessibility check confirms cursor is in a non-password editable text input (`AXSecureTextField` always returns `false`), or inside HUD `PromptBar`.
  4. Matches `alwaysOnVoiceScope` (`allEditableInputs` vs `aiAndCodingAppsOnly`) and per-app Voice App Routing.
- **Multi-Layer Acoustic Wake Gate (in order):**
  1. **Adaptive Standby VAD:** `MicLevelTracker::adaptive_vad_threshold` (down to `0.0020` RMS, ducked when system speakers play) accumulates `>= 300 ms` (`4,800` samples) while preserving pre-roll so leading syllables aren't clipped.
  2. **Pre-AGC Near-Field SNR & Distance Gate (`check_always_on_raw_near_field`):** Checks raw 32 ms peak RMS *before* AGC boosts distant voices — requires `>= 2.4×` floor (`3.5×` during system audio) and rejects far-field speech `< 0.16×` of learned close-mic speech (`< 0.28×` during speaker playback). Uses a cloned tracker so rejected probes never corrupt learned speech level.
  3. **Post-AGC Continuity + Silero VAD (`passes_always_on_wake_gate`):** Requires `>= 4` active 32 ms frames and 4 consecutive Silero VAD frames @ `0.45` (`6` frames @ `0.55` during speaker playback without Voice Lock).
  4. **Optional Owner Voice Lock (`owner_voice.rs`, `crates/desktop-core/src/dictation_policy.rs`):** Sub-2 ms Apple Neural Engine `CamPlusPlus` 192-D speaker verification (`>= 0.38` cosine similarity) + rival rejection against active YouTube/call speaker centroids. When an opening pre-roll buffer hasn't yet accumulated `0.5 s` of voiced speech (`OWNER_VERIFY_UNVERIFIED_WAIT_MAX_SAMPLES = 1.5 s`), waits cleanly without dropping opening syllables and rejects unverifiable mic bleed while system audio is actively speaking.

### Stage 4 — Target Routing
- **Code:** `apps/desktop/src-tauri/src/dictation.rs`, `apps/desktop/src-tauri/src/adapters_ext.rs`
- Routes the active audio session without reopening CoreAudio (`start_from_vad()` preserves full pre-roll):
  - **PromptBar / Anchor Pill** -> IPC streaming (`prompt-bar-voice` / `anchor-pill-voice`) with generation fencing (`sessionGen`) so stale partials can never repopulate a cleared box after submit.
  - **External Editable App** -> Live Dictation via OS keystroke injection + app-specific submit adapter (Orca targeted pane via `send_enter_to_orca_pane`, or `CGEventPostToPid` / `Return` / `Cmd+Return`).
  - **Non-Editable Reading App** -> Ask HUD voice question (supports seamless mid-session transitions when switching apps).

### Stage 5 — Streaming STT, Context Biasing & Live Diff Engine
- **Code:** `crates/perception/src/parakeet.rs`, `crates/dictation-core/src/context_bias.rs`, `crates/perception/src/whisper.rs`, `crates/perception/src/voice_prompt.rs`, `crates/dictation-core/src/engine.rs`, `apps/desktop/src-tauri/src/dictation.rs`
- **Default Engine — Parakeet TDT (`parakeet-tdt-0.6b-v2`, INT8 ONNX):** Default for English installs (`stt.model = "parakeet-tdt-0.6b-v2"`). Runs fast, single-model streaming and final passes with high accuracy and low CPU/RAM overhead, automatically hot-reloading a Stage 2 personalized `decoder_joint-personal.int8.onnx` overlay when present.
- **Stage 1 Shallow-Fusion Hotword Biasing (`ContextBiasTrie`):** Compiles user `customVocabulary`, auto-learned terms, Adaptive User Profile terms, and active window/screen terms (`useScreenContextPrompt`) into a cached BPE Aho-Corasick trie that acoustically biases Parakeet TDT non-blank logits in nanoseconds (strictly honoring the `<blk>` non-override invariant so silence never hallucinates).
- **Whisper Fallback / Multilingual Mode (`whisper.rs`):** Selected automatically for non-English languages (or manually in Settings). Supports **Dual-Model** (`streamingModel: None`, fast greedy `base.en`/`base` streaming + heavy primary model pause/final polish with beam size 3) or **Single-Model** (`streamingModel: "same"`), biased via `initial_prompt`.
- **Prefix-Locked Live Diff (`LiveDictationEngine`):** Locks confirmed earlier words so partial jitter never triggers runaway backspaces, preserves held-back terminal punctuation cleanly across pause-boundary rollovers, and rolls forward seamlessly past long-window limits (~25 s rollover with overlap merge).
- **Unified Recent-Speech Detection (`detect_recent_dictation_speech`):** Used across Standalone Ask HUD, PromptBar, and Anchor Pill (and `engine.has_speech_in_slice` in External Live Dictation). Combines 100 ms peak RMS, trailing 1 s DSP leveling (for quiet USB/XLR mics), and Silero VAD confirmation (so noisy-room hum doesn't stall silence timers).

### Stage 6 — Deterministic & Optional LLM Post-Processing
- **Code:** `crates/dictation-core/src/text_pipeline.rs`, `apps/desktop/src-tauri/src/dictation.rs`
- **`DictationTextPipeline` (<1 ms, always local):**
  - Strips standalone hesitation fillers (`um`, `uh`, `er`, `erm`, `hmm`) while preserving punctuation and ALL-CAPS acronyms.
  - Applies user `customVocabulary` and explicit aliases (`"Term = alias1 | alias2"`) with phonetic near-miss guards that never overwrite common English words.
- **Optional Smart Polish (`smartPolish`):** Confidence-gated LLM cleanup triggered only on low-confidence passes using screen context + prior user corrections.
- **Auto-Learn Vocabulary (`autoLearnVocabulary`):** Harvests high-confidence rare/technical terms into local prompt biasing.

### Stage 7 — End-of-Turn & Hands-Free Submission
- **Code:** `crates/dictation-core/src/turn_detector.rs`, `crates/dictation-core/src/auto_submit.rs`, `crates/dictation-core/src/text_pipeline.rs`, `crates/adapters/src/orca.rs`, `apps/desktop/src/cards/HudCardItem.tsx`
- **App Policy Tiers (`resolve_dictation_submit_policy`):**
  - `AutoSubmit`: Allowlisted AI/agent apps (`Orca`, `Claude`, `ChatGPT`, `Cursor`, `Antigravity`, `Windsurf`, `Perplexity`, `Raycast`, `Spotlight`, plus matching browser URLs).
  - `KeywordOnly`: Human chat & terminals (Slack, Discord, iMessage, Terminal/iTerm, GitHub) — never timed-submits, only explicit spoken keyword or shortcut.
  - `Disabled`: Code editors and general documents (except agent chat surfaces).
- **Three Submission Triggers + Post-Submit Auto-Next:**
  1. **Spoken Submit Keyword (`match_trailing_send_keyword`):** Comma-separated aliases (default `"submit, send, send it"`). Single-word keywords pass a grammar & quoting guard (`GRAMMAR_CONNECTORS` blocks `"to submit"`, `"auto-submit"`, `"click send"`, `"say submit"`, `"word submit"`, quoted `"submit"`, and question verbs like `"Did it submit?"`). Confirmed after a **250 ms** quiet tail, then backspaced and replaced with `Return`/`Cmd+Return`. The pre-submit HUD banner dynamically displays up to two configured options (`say "submit" or "send"`).
  2. **Smart Turn Countdown:** Combines on-device Smart Turn ONNX acoustic prosody + English `syntactic_closure_score` + local Adaptive User Profile cadence bias + keyboard/mouse interaction cues. In `timed` mode, shows a calm cancellable circular ring (`2.5–3.8 s`); in `switchOnly` mode, stays armed with zero timer cutoffs.
  3. **Switch-to-Submit ("Fire & Walk Away"):** When `autoSubmitAccelerateOnSwitch` is on, switching apps or Orca panes accelerates an armed/active turn and submits directly to the *previous* context in the background.
  4. **Within-App Attention Queue Auto-Next (`attention.rs`):** After submitting in an app with other waiting coding-agent threads (Orca, Antigravity, Claude Code, Codex), automatically advances to the next eligible thread (`attentionAutoNextMode`: `needsInput` for approvals/errors/questions/follow-ups, or `allWaiting` to also include completed `Ready` turns).

---

## 4. Degrees of Freedom (User-Configurable Settings)

All keys live under `settings.stt.*` in `crates/shared-types/src/lib.rs` (unless noted).

### A. Capture, Mode & Trigger

| Setting Key | Default | Values / Range | What It Controls & Trade-Off |
| --- | --- | --- | --- |
| `stt.provider` | `localWhisper` | `localWhisper`, `openai`, `groq`, `deepgram`, `appleSpeech`, `custom` | Local Metal GPU streaming (required for Always-On, Smart Turn, and live keyword stop) vs cloud/OS batch STT. |
| `stt.inputDevice` | `null` | `null` (System Default) or device name | Pins a specific mic (disables 2 s OS default hot-swap; useful to keep built-in/USB mic while listening on AirPods). |
| `stt.alwaysOnVoiceType` | `true` | `bool` | Master switch for Focus-Armed Always-On wake. Off = manual `⌥Space` Push-to-Talk only. |
| `stt.alwaysOnVoiceScope` | `allEditableInputs` | `allEditableInputs`, `aiAndCodingAppsOnly` | Restricts Always-On arming to AI/agent & coding apps only (reduces accidental dictation in docs/email). |
| `stt.alwaysOnIdleStandbySecs` | `5` | seconds (`u64`) | Idle silence before an auto-armed session drops back to low-power Silero standby (frees Metal GPU). |
| `stt.callMicDefaultOn` | `true` | `bool` | Auto-enables user's mic ("You") when opening Record / Call Mode. |

### B. Acoustic & Noise Rejection

| Setting Key | Default | Values / Range | What It Controls & Trade-Off |
| --- | --- | --- | --- |
| `stt.vadThreshold` | `0.025` | `0.005–0.10` (`<= 0.035` adaptive; `> 0.035` strict noisy-room) | Lower = more sensitive for soft voices. `<= 0.035` adapts continuously to each mic's room floor; `> 0.035` enforces a strict raw floor for loud cafés/offices. |
| `stt.ownerVoiceLockEnabled` | `false` *(opt-in)* | `bool` | Gates Always-On wake to your enrolled voiceprint (~1.7 ms ANE `CamPlusPlus`). Biggest win for shared rooms and loud speakers. |
| `stt.ownerVoiceLockThreshold` | `0.38` | `0.25–0.65` | Cosine similarity cutoff. Higher = stricter against others; lower = more forgiving when tired/hoarse or changing mics. |
| `stt.ownerVoiceLockStrictManual` | `false` *(opt-in)* | `bool` | Also enforces Voice Lock on manual `⌥Space`. Off by default so manual PTT stays an instant escape hatch. |

### C. Transcription Accuracy & Latency

| Setting Key | Default | Values / Range | What It Controls & Trade-Off |
| --- | --- | --- | --- |
| `stt.model` | `parakeet-tdt-0.6b-v2` *(EN default)* | `parakeet-tdt-0.6b-v2` or Whisper GGML model ID (`large-v3-turbo-q8_0`, etc.) | Primary local STT model. Parakeet TDT ONNX is default for English; Whisper GGML is used for multilingual or manual override. |
| `stt.streamingModel` | `null` (Auto) | `null` (Auto), `"same"` (Single-Model), or explicit Whisper model ID | For Whisper models, Auto Dual-Model streams `base.en`/`base` and polishes with `model`. Parakeet TDT runs single-model natively. |
| `stt.language` | `"en"` | ISO code (`"en"`, `"es"`, …) or `"auto"` | Explicit language is faster & avoids multilingual drift; `"auto"` enables multilingual Whisper detection. |
| `stt.finalPassBeamSize` | `3` | `1` (greedy) – `5` | Higher beam search improves finalization accuracy at a small latency cost; live streaming is always greedy (`1`). |
| `stt.useScreenContextPrompt` | `true` | `bool` | Feeds high-signal terms from the active window into Whisper's `initial_prompt` (huge boost for code symbols/names). |
| `stt.customVocabulary` | `[]` | `Vec<String>` (`"Term"` or `"Term = a \| b"`) | Biases Whisper AND deterministically rewrites phonetic near-misses in `<1 ms`. |
| `stt.autoLearnVocabulary` | `true` | `bool` | Automatically remembers high-confidence rare/technical words you dictate. |
| `stt.removeFillerWords` | `true` | `bool` | Strips standalone `um`, `uh`, `er`, `erm`, `hmm` in `<1 ms`. |
| `stt.smartPolish` | `false` *(opt-in)* | `bool` | Runs a confidence-gated LLM polish pass only when Whisper token confidence is low. |

### D. Submission & Hands-Free Cadence

| Setting Key | Default | Values / Range | What It Controls & Trade-Off |
| --- | --- | --- | --- |
| `stt.dictationAutoSubmitEnabled` | `true` | `bool` | Master toggle for hands-free submission in external allowlisted AI/agent apps. |
| `stt.dictationAutoSubmitMode` | `timed` | `timed` (*Slow ring + switch*), `switchOnly` (*Switch / keyword only*) | `timed` runs Smart Turn circular countdowns; `switchOnly` eliminates passive timer cutoffs completely. |
| `stt.autoSubmitAccelerateOnSwitch` | `true` | `bool` | Enables Switch-to-Submit ("Fire & Walk Away") when switching apps or Orca panes. |
| `stt.dictationAutoSubmitApps` | 9 AI/agent apps | `Vec<String>` | Allowlist of app names / browser domains eligible for Smart Auto-Submit. |
| `stt.askAutoSendEnabled` | `true` | `bool` | Smart Turn countdown auto-send for Ask HUD voice questions. |
| `stt.wakeWordEnabled` | `true` | `bool` | Enables configurable leading Ask HUD Wake Word (outside text inputs via standby probe, and inside text inputs via zero-keystroke hot-pivot with declarative grammar guard). |
| `stt.wakeWord` | `"bugle"` | Comma-separated aliases | Leading wake word(s) that route speech to Ask HUD (supports bare pause-after-wake, one-breath questions, and polite lead-ins like `"Hey Bugle"`). |
| `stt.askSendKeywordEnabled` | `true` | `bool` | Enables trailing spoken submit keywords across external apps, PromptBar, and Ask HUD. |
| `stt.askSendKeyword` | `"submit, send, send it"` | Comma/pipe-separated aliases | Any listed phrase at the end of an utterance strips itself and presses Enter (first two options display in the HUD pre-submit banner). |

---

## 5. Optional / Opt-In Modules (Safe to Leave Off or Toggle Independently)

These sit cleanly outside the core capture -> Whisper -> inject path:

| Optional Module | Setting Key | Default | What It Adds | Cost / Requirements |
| --- | --- | --- | --- | --- |
| **Owner Voice Lock** | `stt.ownerVoiceLockEnabled` | `false` | Rejects coworkers & speaker bleed before waking Always-On | Requires 3-clip enrollment; ~1.7 ms on Apple Neural Engine (`CamPlusPlus` CoreML); acoustic fallback elsewhere |
| **Smart Polish** | `stt.smartPolish` | `false` | LLM rewrite on low-confidence dictation passes using screen context + Fix history | Extra local/cloud LLM call on low-confidence utterances only |
| **Spoken Agent Replies (TTS)** | `tts.speakAgentReplies` | `false` | Reads Ask HUD replies aloud (with 500 ms Always-On echo cooldown) | macOS native speech / configured TTS engine |
| **Local Voice Dataset & Personal LoRA** | `stt.dataCollection.mode` | `localOnly` *(private local-only default)* | Archives private `0600` WAV + transcript + user edits (500 MB cap; excludes flagged/heavily-backspaced unedited clips from clean replay) for Stage 2 Parakeet decoder LoRA or Whisper LoRA | Disk space only; 100% local |
| **Dev Flight Recorder** | `devRecorder.enabled` | Debug: `true`, Prod: `false` | 5-min RAM ring + 30-min rolling clip pool + permanent `⌘⌥⇧F` / spoken flag repro bundles | RAM (~19 MB for 5-min ring) + rolling disk cap (120 MB) |
| **Legacy Hands-Free VAD** | `stt.enableVad` | `false` | Older pre-Always-On continuous VAD capture | Superseded by `alwaysOnVoiceType` |

---

## 6. Internal Engineering Constants (Hardcoded Tuning Levers)

When tuning edge cases without adding more Settings UI clutter, these are the primary constants to inspect:

| Constant / Formula | Current Value | Location | Purpose |
| --- | --- | --- | --- |
| `STANDBY_WAKE_MIN_SAMPLES` | `4_800` (300 ms) | `apps/desktop/src-tauri/src/always_on_voice.rs` | Minimum buffered speech before Always-On inspects focus & Silero (filters clicks/coughs) |
| `DEFAULT_ALWAYS_ON_AFK_DISARM_SECS` | `30.0 s` | `apps/desktop/src-tauri/src/always_on_voice.rs` | Auto-disarms Always-On when no OS keyboard/mouse/scroll activity occurs |
| `ROOM_CONVERSATION_COOLDOWN_SECS` | `18 s` | `apps/desktop/src-tauri/src/always_on_voice.rs` | Pauses Always-On after Owner Voice Lock rejects live non-owner room speech; cleared by click/key or `⌥Space` |
| Pre-AGC near-field SNR & speech ratios | `2.4×` floor / `0.16×` speech (`3.5×` / `0.28×` w/ speakers) | `crates/perception/src/audio.rs` (`check_always_on_raw_near_field`) | Blocks distant across-the-room voices & speaker bleed before AGC |
| Silero wake continuity | `4` frames @ `0.45` (`6` @ `0.55` w/ speakers) | `crates/perception/src/audio.rs` (`passes_always_on_wake_gate`) | Requires sustained human speech frames (32 ms each) to wake |
| `TARGET_SPEECH_RMS` / `MAX_AGC_GAIN` / `MAX_SILENCE_RMS` | `0.065` / `10.0×` (+20 dB) / `0.00045` | `crates/dictation-core/src/dsp.rs` | Normalizes quiet USB/XLR mics without lifting room tone into Whisper |
| Default-device hot-swap probe | Every `2 s` (idle only) | `crates/perception/src/audio.rs` | Auto-switches standby stream when OS default input changes |
| `TAIL_QUIET_SAMPLES` | `4_000` (250 ms) | `apps/desktop/src-tauri/src/dictation.rs` | Post-keyword quiet tail before backspacing keyword & hitting Enter |
| `AUTO_ARMED_PAUSE_MS` | `1_550 ms` | `apps/desktop/src-tauri/src/dictation.rs` | Pause auto-submit timeout for Always-On `PromptBar` dictation |
| `ASK_AUTO_SEND_AMEND_WINDOW_MS` | `1_800 ms` | `apps/desktop/src-tauri/src/dictation.rs` | Grace window to resume speaking after Ask auto-send and amend the prompt |
| `GRAMMAR_CONNECTORS` | ~85 words (connectors, UI verbs, speech/quoting verbs) | `crates/dictation-core/src/text_pipeline.rs` | Prevents single-word `"submit"`/`"send"` false triggers in natural prose |

---

## 7. Recommended Configuration Recipes

- **Quiet Solo Desk (Default):** Keep defaults (`alwaysOnVoiceType: true`, `dictationAutoSubmitMode: "timed"`, `vadThreshold: 0.025`, `streamingModel: null`).
- **Open Office / Shared Room / Loud Speakers:** Enroll and enable **Owner Voice Lock** (`ownerVoiceLockEnabled: true`), optionally narrow `alwaysOnVoiceScope: "aiAndCodingAppsOnly"`, and if background chatter is very loud, raise `vadThreshold` above `0.035` (e.g. `0.045`).
- **Thoughtful / Slow Speaker (Zero Mid-Thought Cutoffs):** Switch `dictationAutoSubmitMode` to `"switchOnly"` — keeps Switch-to-Submit and spoken `"submit"`/`"send"` instant while removing passive countdown timers completely.
- **AirPods / Bluetooth Headphones User:** Pin `stt.inputDevice` to your MacBook/desk mic while leaving macOS Audio Output on AirPods — keeps Always-On instant with zero Bluetooth HFP audio-quality drop.
