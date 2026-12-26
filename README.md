<div align="center">

# Computer HUD

**A local-first floating desktop HUD for everything you see, say, and build.**

Always-on screen & audio Dashcam memory · Hands-free on-device voice typing · Instant highlight-to-explain on your own GPU · Live call copilot · Two-way MCP bridge for coding agents.

[![CI](https://github.com/H-Huang/computer-hud/actions/workflows/ci.yml/badge.svg)](https://github.com/H-Huang/computer-hud/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Platforms](https://img.shields.io/badge/Platforms-macOS%20%7C%20Linux%20%7C%20Windows-38bdf8.svg)](#quick-start)
[![Website](https://img.shields.io/badge/Pitch%20%26%20Demo-Live%20Page-a78bfa.svg)](https://h-huang.github.io/computer-hud/)

**[Explore the Interactive Pitch Page ↗](https://h-huang.github.io/computer-hud/)** · [Local Preview (`docs/index.html`)](docs/index.html) · [Quick Start](#quick-start) · [Build a Tool](#extensible-tools--sdk) · [Contributing](CONTRIBUTING.md)

</div>

---

## Why Computer HUD?

Today's desktop AI stack is fragmented across half a dozen cloud subscriptions: a voice dictation app, a meeting bot that joins your calls, a screen recorder, a highlight-to-explain extension, and manual copy-pasting of browser errors into your coding agent.

**Computer HUD unifies all of them into one fast, open-source, local-first Rust + Tauri v2 overlay:**

- **100% local-first ML core:** Embedded `whisper.cpp` (Metal/CUDA/Vulkan/CPU), Silero VAD, CoreML CAM++ speaker diarization, Smart Turn end-of-turn detection, Apple Vision OCR, SQLite FTS5 Dashcam memory, and a bundled on-device `Qwen2.5` GGUF model via Hugging Face Candle—zero telemetry and zero API key required to get started.
- **Private & stealth by default:** No meeting bots join your calls. **Privacy Guard** automatically pauses capture on password managers, banking sites, and Incognito windows, while 1-click **Ghost / Stealth mode** hides the HUD from screen shares, screenshots, and the macOS Dock/menu bar.
- **Built for the agentic coding era:** Gives Claude Code, Codex, Cursor, and Antigravity live read/search access to what you saw and heard over a localhost token-authenticated **MCP server**, and routes spoken prompts + screen context straight into live Orca or `tmux` sessions.

---

## What's Inside

### 1. Always-On Dashcam Memory
- Continuously indexes screen changes (deduplicated with 64-bit perceptual dHash at **Tier 0** with zero LLM cost) and speech-gated system audio into a bounded local **SQLite FTS5** ring buffer.
- 1-click **Save Clip** (retroactive last N minutes) or explicit named **Sessions**, with configurable retention hours, MB disk cap, and ignored media apps (Spotify, Apple Music, etc.).

### 2. Focus-Armed Always-On Voice Type & Smart Auto-Submit
- Speak straight into any focused input without holding a hotkey—or press **`⌥ Space`** (`Alt+Space`) for push-to-talk.
- **2-pass local Whisper** (low-latency streaming + high-accuracy final pass), automatic mic AGC/noise gate, **Smart Turn** end-of-turn auto-submit, and per-app **Type vs. Ask HUD** routing (e.g., auto-type in coding apps, Ask HUD with live page context in Chrome).
- **My Voiceprint (Voice Lock):** Enroll your voice on-device to reject background YouTube/roommate speech, plus a personal dictionary, inline transcript edit diffs, and an optional local Whisper LoRA trainer ([`tools/whisper-lora`](tools/whisper-lora/README.md)).

#### Voice & Auto-Submit Feature Glossary

| Feature Name | What It Does | Settings Location & Key |
| --- | --- | --- |
| **Smart Auto-Submit** | Automatically presses `Return` (or `⌘↩`) after you finish speaking in allowlisted AI/agent apps (Orca, Claude, ChatGPT, Cursor, Antigravity, Windsurf, Perplexity, Raycast, Spotlight). Shows a cancellable circular countdown ring (`Esc` to cancel, `⌥↩` to send now, or keep speaking to pause). Slack & raw terminals stay keyword-only; code editors & password managers never auto-submit. | **Settings → Voice → Smart Auto-Submit in AI Apps** (`stt.dictationAutoSubmitEnabled`) |
| **Switch-to-Submit** *(Accelerate on context switch / "Fire & Walk Away")* | Submits your previous prompt immediately the moment you switch to another Orca pane/worktree or another app—without stealing focus from where you just went. In Orca, dispatches a targeted `orca terminal send --enter` directly to the previous pane; across apps, posts a background Return keystroke to the previous PID. | **Settings → Voice → Switch-to-Submit (Accelerate on context switch)** (`stt.autoSubmitAccelerateOnSwitch`) |
| **Trigger Modes** | **`Slow ring + switch`** (`timed`): 2.5–3.8s Smart Turn countdown ring plus instant Switch-to-Submit.<br>**`Switch / keyword only`** (`switchOnly`): zero passive timer (0% mid-thought cutoffs); submits only when you switch context, say your send keyword, or press `⌥↩`. | **Settings → Voice → Trigger mode** (`stt.dictationAutoSubmitMode`) |
| **Smart Auto-Send** | The Ask HUD counterpart to Smart Auto-Submit—automatically dispatches spoken questions to the HUD responder after Smart Turn detects end-of-turn (or immediately on context switch). | **Settings → Voice → Smart Auto-Send** (`stt.askAutoSendEnabled`) |
| **Spoken Send Keywords** | Trailing voice triggers (default `"send it"`, `"submit"`) that strip the keyword and submit immediately in any allowlisted or keyword-only app. | **Settings → Voice** (`stt.askSendKeywordEnabled`, `stt.askSendKeyword`) |

### 3. On-Page Highlight-to-Explain (Anchor Pill)
- Highlight any term or paragraph in any app to float a minimal **`✨ Explain`** pill powered by a built-in on-device GPU/CPU GGUF model (`Qwen2.5` via `crates/embedded-llm`)—zero Ollama or cloud setup needed.
- Every explanation automatically archives into your main HUD history so nothing disappears when you dismiss the pill.

### 4. Live Call & Meeting Copilot
- Dual-stream mic + system audio capture (CoreAudio / WASAPI / PipeWire—no meeting bot) with on-device **CAM++ speaker diarization** and rename/merge speaker profiles.
- Stays quiet until you click a transcript excerpt or flag a section for instant **Explain**, **Critique**, **Suggested Reply**, or **What to Ask** lenses.

### 5. Live Agent Session Bridge & Two-Way Local MCP Server
- Auto-discovers live **Orca agent terminals** (`antigravity`, `claude`, `codex`), **`tmux` panes**, and terminal apps so speaking to the HUD routes your prompt + screen context + screenshot path straight into that session.
- **1-click MCP Installer** (**Settings → Agents & MCP**) for Antigravity, Claude Code, Codex, and Cursor.
- Embedded localhost-only (`127.0.0.1:38421`) Axum HTTP/WebSocket + MCP server protected by a per-install `0600` bearer token, plus the standalone `computer-hud-mcp` stdio proxy exposing `get_current_context`, `capture_screen`, `list_context_history`, `search_memory`, `get_timeline`, `get_transcript_window`, `get_snapshot_frame`, `save_clip`, `push_hud_card`, `update_hud_card`, and `dismiss_hud_card`.

### 6. Floating Overlay, Stealth & Multi-Provider Models
- Frameless, resizable HUD with **4 Window Size presets** (`Compact`, `Standard`, `Large`, `Extra Large`), collapsed mini-pill mode, click-through mode, and macOS all-Spaces / fullscreen overlay support.
- Optional cloud or local responder models: **OpenAI**, **Anthropic**, **Google Gemini**, **Ollama**, or any **OpenAI-compatible** endpoint, plus optional Tier-1 local watcher classification for proactive triggers.

---

## Quick Start

### Prerequisites

- **Node.js** 20+ & **pnpm** 9+
- **Rust** stable toolchain (`cargo`, `rustc`, `clippy`)
- **macOS:** Xcode Command Line Tools (`xcode-select --install`). Apple Metal GPU acceleration for Whisper and embedded Qwen2.5 GGUF is enabled automatically.
- **Windows:** MSVC Build Tools + WebView2 (preinstalled on Windows 10/11). Live typing, clipboard PNG/text, stealth capture exclusion (`WDA_EXCLUDEFROMCAPTURE`), and WASAPI loopback work natively.
- **Linux (Debian/Ubuntu):**
  ```bash
  sudo apt-get install -y \
    cmake clang libclang-dev pkg-config libssl-dev libasound2-dev \
    libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev \
    libdbus-1-dev libpipewire-0.3-dev libspa-0.2-dev libgbm-dev libdrm-dev \
    libwayland-dev libx11-dev libxcb1-dev libxcb-randr0-dev libxcb-shm0-dev \
    libxcb-xfixes0-dev libxrandr-dev libxdo-dev patchelf
  ```
  Optional Linux runtime tools: `xdotool` (X11) or `wtype`/`ydotool` (Wayland) for live typing, `wl-copy` or `xclip`/`xsel` for clipboard, `parec` (`pipewire-pulse`/`pulseaudio-utils`) for call audio loopback, and `tesseract` for OCR.

### Run Locally

```bash
git clone https://github.com/H-Huang/computer-hud.git
cd computer-hud
pnpm install
pnpm dev
```

Or build & sign a local macOS `.app` bundle:

```bash
pnpm build:macos
open "target/debug/bundle/macos/Computer HUD.app"
```

### Optional GPU Whisper Builds (Windows / Linux)

On Windows and Linux, embedded Whisper defaults to CPU and can opt into GPU acceleration:

```bash
cargo build --release --manifest-path apps/desktop/src-tauri/Cargo.toml --features vulkan
# Also supported: --features cuda (NVIDIA) or --features hipblas (AMD ROCm)
```

### Connect Your Coding Agents via MCP

Open **Settings → Agents & MCP** in the HUD for 1-click installation, or build the stdio bridge manually:

```bash
cargo build --bin computer-hud-mcp
```

```json
{
  "mcpServers": {
    "computer-hud": {
      "command": "/path/to/computer-hud/target/debug/computer-hud-mcp",
      "env": {
        "COMPUTER_HUD_PORT": "38421"
      }
    }
  }
}
```

---

## Default Global Hotkeys

| Action | macOS | Windows / Linux |
| --- | --- | --- |
| Show / Hide HUD | `⌘ ⇧ Space` | `Ctrl ⇧ Space` |
| Capture Screen & Ask | `⌘ ⇧ A` | `Ctrl ⇧ A` |
| Push-to-Talk Voice | `⌥ Space` | `Alt Space` |
| Send Spoken Ask / Submit | `⌥ ↩` | `Alt Enter` |
| Mute / Unmute Always-On Voice | `⌥ ⇧ M` | `Alt ⇧ M` |
| Toggle Ghost / Stealth Mode | `⌘ ⌥ ⇧ G` | `Ctrl Alt ⇧ G` |
| Toggle Shortcut Badges | `⌥ S` | `Alt S` |
| Toggle Click-Through Overlay | `⌘ ⌥ ⇧ T` | `Ctrl Alt ⇧ T` |
| Flag Dictation / Voice Note | `⌘ ⌥ ⇧ F` | `Ctrl Alt ⇧ F` |

All hotkeys can be customized in **Settings → Shortcuts**.

---

## macOS Permissions & Persistent Local Signing

- **Screen Recording:** Required to see your screen (macOS requires restarting the app once after first grant).
- **Microphone & Speech Recognition:** Prompted natively when voice starts.
- **Accessibility:** Enables structured active-window text extraction and live typing/paste.

> **Tip — Keep macOS permissions across local rebuilds:** Ad-hoc signed binaries change their code hash on each rebuild, causing macOS TCC to re-prompt. Create a one-time self-signed certificate in **Keychain Access → Certificate Assistant → Create a Certificate…** named `Computer HUD Local Dev` (Type: **Code Signing**). `pnpm build:macos` (`scripts/build-macos.sh`) automatically detects and signs with it.

---

## Extensible Tools & SDK

Computer HUD separates its MIT perception/ML core from pluggable **Tools** and **App Adapters** so anyone can extend it cleanly:

1. **Tier 1 — Zero-Code Declarative Tools (`tool.json`):**
   - Drop a `tool.json` into your tools directory (or click **Settings → Tools → Starter Tool**, or copy [`examples/tools/action-items/tool.json`](examples/tools/action-items/tool.json)).
   - Declare `slots` (`transcriptAction`, `rail`, `hotkey`, `contextRule`), `capabilities`, and prompt templates (`{{selectedText}}`, `{{transcriptWindow}}`, `{{appName}}`, `{{windowTitle}}`, `{{screenOcr}}`).
2. **Tier 2 — Process & External Tools (`agent-bus` HTTP + WebSocket SDK):**
   - Spawned tools receive `COMPUTER_HUD_BUS_URL` and an ephemeral per-tool scoped `COMPUTER_HUD_TOOL_TOKEN` enforced against approved capabilities.
   - Request ref-counted live transcription leases (`/api/v1/leases/transcription`), stream capability-filtered `HudEvent`s (`/api/v1/tools/events`), search Dashcam memory (`/api/v1/memory/search`), and push interactive cards (`/api/v1/cards`).
   - See the zero-dependency JS SDK in [`examples/tools/sdk/computer-hud-sdk.mjs`](examples/tools/sdk/computer-hud-sdk.mjs) and [`examples/tools/live-keyword-watcher`](examples/tools/live-keyword-watcher/manifest.json).
3. **Tier 3 — Native In-Process Rust Tools (`crates/hud-sdk`):**
   - Implement `HudTool` against `HudHostApi` for zero-overhead native Rust tools.

---

## Workspace Architecture

```text
computer-hud/
├── apps/desktop/              # Tauri v2 desktop app (src-tauri/) + React 19 / Tailwind v4 UI (src/)
├── crates/
│   ├── shared-types/          # ContextSnapshot, HudCard, AppSettings, Dashcam & HudEvent schemas
│   ├── hud-sdk/               # Tool/Adapter manifests, capabilities, scoped tokens, transcription leases
│   ├── dictation-core/        # Pure-Rust LiveDictationEngine, audio DSP/AGC, text pipeline, turn detector, diarization
│   ├── desktop-core/          # Pure-Rust desktop domain logic, settings migrations, My Data helpers
│   ├── embedded-llm/          # Zero-dependency local GGUF inference (Candle on Metal/CPU)
│   ├── perception/            # Screen capture, window inspection, Vision OCR, Whisper, Silero VAD, CoreML diarization, TTS
│   ├── adapters/              # Live session & context adapters (Orca, tmux, Antigravity, terminals, browsers)
│   ├── context-engine/        # Tier 0 perceptual/text diff, PrivacyGuard, SQLite FTS5 Dashcam memory store
│   ├── agent-bus/             # Multi-provider streaming VLM client + local Axum MCP & Tool API server
│   ├── hud-mcp-installer/     # 1-click MCP config installer for Antigravity, Claude Code, Codex, Cursor
│   ├── hud-devtools/          # Dev Flight Recorder, dictation traces, transcript export, E2E test suites
│   └── hud-dev-dylib/         # Dev-only dynamic link shim for fast desktop rebuilds
├── examples/tools/            # Starter Tier 1 tool.json, Tier 2 Node.js process tool, and JS SDK
├── tools/whisper-lora/        # Optional on-device Whisper LoRA personalization pipeline (Python)
└── docs/                      # Interactive pitch & landing page (GitHub Pages)
```

---

## Verification Commands

```bash
# Fast inner-loop tests
./scripts/cargo-fast.sh light
./scripts/cargo-fast.sh desktop
pnpm typecheck && pnpm test:ui

# Full pre-PR verification (matches CI)
pnpm verify
```

---

## Contributing, Security & License

- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) for dev setup, fast build/test commands, and PR guidelines.
- **Code of Conduct:** [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- **Security & Privacy:** See [SECURITY.md](SECURITY.md) for local-first data handling and private vulnerability reporting.
- **Third-Party Model Notices:** [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- **License:** [MIT](LICENSE)
