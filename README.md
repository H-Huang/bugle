# Computer HUD

A lightweight, cross-platform floating desktop HUD built with **Tauri v2 (Rust + React/TypeScript)** that observes what is on your screen, listens to your voice, and connects live screen + voice context to LLMs, active coding agent sessions (Antigravity `agy`, Claude Code, Codex), and automations.

## Features

- **Cross-Platform Floating Overlay (`crates/perception` + `apps/desktop`)**
  - Frameless, translucent, always-on-top widget with compact pill mode and system tray controls.
  - **macOS:** Floats across all Spaces and over fullscreen apps (`NSFloatingWindowLevel` + `CanJoinAllSpaces | FullScreenAuxiliary`), with a 1-click **Stealth** toggle (`NSWindowSharingNone`) when you want to hide the HUD from screen-sharing/screenshots.
  - **Windows:** Capture exclusion via `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`.
  - Toggleable **click-through** mode so the HUD never blocks clicks underneath.
- **Multi-Signal Screen Perception (`crates/perception` + `crates/context-engine`)**
  - Fast display capture (`xcap`), 64-bit dHash perceptual frame diffing (**Tier 0** zero-LLM diff), active window & browser URL inspection, macOS `AXUIElement` text extraction, and on-device **Apple Vision OCR** (`VNRecognizeTextRequest`).
  - **Privacy Guard:** Automatically pauses capture on blocked apps (1Password, Keychain Access, Bitwarden, etc.), banking URLs, and Incognito/Private windows.
- **Voice-First Input (Push-to-Talk & Hands-Free VAD)**
  - Hold **`Option+Space`** (`Alt+Space`) anywhere to speak while capturing your active screen.
  - Optional **Hands-Free Voice Activity Detection (VAD)** with a 0.5s pre-roll buffer.
  - Pluggable STT: built-in **Apple Speech Recognition** (free & on-device on macOS, zero API key required), local **`whisper.cpp`** (`whisper-cli` with Metal GPU acceleration), **OpenAI / Groq / local Whisper HTTP**, or **Deepgram Nova**.
- **Two-Tier Model Pipeline (API or Local)**
  - **Tier 1 Watcher Model (optional):** Local **Ollama** (`qwen2.5vl`, `gemma3`) or fast API (`Gemini Flash`, `Claude Haiku`, `GPT-4o-mini`) to classify screen changes for proactive triggers.
  - **Tier 2 Primary Streaming Responder:** OpenAI, Anthropic, Google Gemini, Ollama, or any OpenAI-compatible endpoint, with API keys encrypted locally (or read from env vars `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `DEEPGRAM_API_KEY`).
- **Live Agent Session Bridge & Two-Way Local MCP Server (`crates/agent-bus`)**
  - Auto-discovers live **Orca agent terminals** (`antigravity`, `claude`, `codex`), **`tmux` panes**, and macOS terminal apps—select one in the HUD top bar so speaking to the HUD automatically delivers your prompt + screen context + screenshot path directly into that live session.
  - Embedded local **`axum` HTTP/WebSocket + MCP server** on `127.0.0.1:38421` (protected by a per-install token in `~/Library/Application Support/computer-hud/mcp-token` on macOS or `~/.config/computer-hud/mcp-token` on Linux) plus a standalone `computer-hud-mcp` stdio proxy binary exposing screen, Dashcam memory, transcript, and HUD card tools (`get_current_context`, `capture_screen`, `list_context_history`, `search_memory`, `get_timeline`, `get_transcript_window`, `get_snapshot_frame`, `save_clip`, `push_hud_card`, `update_hud_card`, `dismiss_hud_card`).

---

## Quick Start (Local Development)

### Prerequisites
- **Node.js** 20+ & **pnpm** 10+
- **Rust** toolchain (`cargo` / `rustc`)
- **macOS:** Xcode Command Line Tools (`xcode-select --install`)
- **Windows:** MSVC Build Tools + WebView2 (built into Windows 10/11). Live typing, clipboard PNG/text, stealth capture-exclusion, and Call Copilot WASAPI loopback work natively out of the box.
- **Linux:** Tauri & native capture build deps (Debian/Ubuntu: `libwebkit2gtk-4.1-dev`, `libayatana-appindicator3-dev`, `librsvg2-dev`, `libasound2-dev`, `libx11-dev`, `libxdo-dev`, `libxcb1-dev`, `libxcb-randr0-dev`, `libdbus-1-dev`, `libpipewire-0.3-dev`, `libgbm-dev`, `libegl-dev`, `libwayland-dev`), plus optional runtime tools:
  - Live typing & auto-paste: `xdotool` (X11) or `wtype` / `ydotool` (Wayland)
  - Clipboard: `wl-copy` (Wayland) or `xclip` / `xsel` (X11)
  - Call Copilot system audio loopback: `parec` (`pipewire-pulse` or `pulseaudio-utils`)
  - Optional on-device OCR: `tesseract`

### Optional GPU Whisper Builds (Windows / Linux)
macOS enables Apple Metal automatically. On Windows and Linux, embedded Whisper defaults to CPU and can opt into GPU acceleration:
```bash
cargo build --release --manifest-path apps/desktop/src-tauri/Cargo.toml --features vulkan
# Also supported: --features cuda (NVIDIA) or --features hipblas (AMD ROCm)
```

### Run Locally
```bash
pnpm install
pnpm dev
```

Or build & sign the macOS `.app` bundle directly:
```bash
pnpm build:macos
open "target/debug/bundle/macos/Computer HUD.app"
```

### Build the Standalone MCP Stdio Bridge
```bash
cargo build --bin computer-hud-mcp
```
Then open **Settings → Agents & MCP** inside the HUD and click **Copy Antigravity MCP Config**, and paste it into `~/.gemini/antigravity-cli/settings.json` (or Claude Desktop / Cursor MCP config):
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
|---|---|---|
| Show / Hide HUD | `⌘ ⇧ Space` | `Ctrl ⇧ Space` |
| Capture Screen & Ask | `⌘ ⇧ A` | `Ctrl ⇧ A` |
| Push-to-Talk Voice (hold & release) | `⌥ Space` | `Alt Space` |
| Toggle Continuous Screen Watching | `⌘ ⌥ ⇧ W` | `Ctrl Alt ⇧ W` |
| Toggle Click-Through Overlay | `⌘ ⌥ ⇧ T` | `Ctrl Alt ⇧ T` |

---

## macOS Permissions & Keeping Grants Across Rebuilds

- **Screen Recording** — required to see your screen (macOS requires restarting the app once after first grant).
- **Microphone & Speech Recognition** — prompted natively by macOS the first time you click **Speak** or press `⌥ Space` (no restart needed).
- **Accessibility (Optional)** — enhances structured active-window text extraction and AppleScript terminal paste fallback; can be enabled anytime under **Settings → Triggers & Privacy**.

> **Tip — Avoid re-granting permissions after local rebuilds:** Ad-hoc signed binaries change their code hash on every rebuild, causing macOS TCC to ask again. Create a one-time local code signing certificate in **Keychain Access → Certificate Assistant → Create a Certificate…** named `Computer HUD Local Dev` (Self Signed Root, Type: **Code Signing**). `pnpm build:macos` (`scripts/build-macos.sh`) will automatically detect and sign with it so macOS permissions persist across rebuilds.

---

## Optional Local Voice & Watcher Setup (100% On-Device)

- **Local Whisper (`whisper.cpp` with Metal):**
  ```bash
  brew install whisper-cpp
  mkdir -p ~/.cache/computer-hud/models
  curl -L -o ~/.cache/computer-hud/models/ggml-base.en.bin \
    https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin
  ```
  Then choose **Local whisper-cli** under **Settings → Voice**.

- **Local Watcher / Vision Model (Ollama):**
  ```bash
  brew install ollama
  ollama serve
  ollama pull qwen2.5vl:7b
  ```
  Then choose **Ollama (Local)** in **Settings → Models**.

---

## Extensible Tools & SDK

Computer HUD decouples its **MIT perception/ML platform core** (Whisper, Silero VAD, CoreML diarization, ScreenCaptureKit, Apple Vision OCR, Privacy Guard, Dashcam SQLite memory) from **pluggable Tools** so anyone can build custom workflows—from 20-line zero-code prompt tools to full live-transcription background processes:

1. **Tier 1 — Zero-Code Declarative Tools (`tool.json`):**
   - Drop a `tool.json` into your tools directory (click **Settings → Tools → Starter Tool** to generate a working example immediately, or copy [examples/tools/action-items/tool.json](examples/tools/action-items/tool.json)).
   - Tools declare `slots` (`transcriptAction`, `rail`, `hotkey`, `contextRule`), `capabilities`, `inputs`, and a `prompt` template (`{{selectedText}}`, `{{transcriptWindow}}`, `{{appName}}`, `{{windowTitle}}`, `{{screenOcr}}`).
   - Enabled `transcriptAction` tools appear directly inside the inline click-to-act tray whenever you click a transcript excerpt.
2. **Tier 2 — Local Process & External Tools (`agent-bus` HTTP + WebSocket SDK):**
   - Spawned process tools (`manifest.json` with `runtime.type: "process"`) receive `COMPUTER_HUD_BUS_URL` and an ephemeral per-tool scoped `COMPUTER_HUD_TOOL_TOKEN` enforced against their approved `capabilities`.
   - Call `/api/v1/leases/transcription` for **ref-counted live Mic / SystemAudio transcription** (auto-released on disconnect), subscribe to capability-filtered live `HudEvent`s over `/api/v1/tools/events` (WebSocket), run `/api/v1/llm/complete`, search Dashcam memory via `/api/v1/memory/search`, and push interactive cards via `/api/v1/cards`.
   - See the zero-dependency JS SDK in [examples/tools/sdk/computer-hud-sdk.mjs](examples/tools/sdk/computer-hud-sdk.mjs) and the working [examples/tools/live-keyword-watcher](examples/tools/live-keyword-watcher/manifest.json) example.
3. **Native In-Process Rust Tools (`crates/hud-sdk`):**
   - Implement the `HudTool` trait against `HudHostApi` for zero-overhead native Rust tools.

---

## Workspace Architecture

```text
computer-hud/
├── crates/
│   ├── shared-types/      # ContextSnapshot, HudCard, TriggerRule, AppSettings, Dashcam & HudEvent schemas
│   ├── hud-sdk/           # ToolManifest, ToolCapability, HudHostApi, HudTool, ToolRegistry, scoped tokens, ref-counted transcription leases
│   ├── dictation-core/    # Pure-Rust LiveDictationEngine, audio DSP, text pipeline, diarization math
│   ├── perception/        # ScreenCapturer, WindowInspector, Apple Vision OCR, embedded Whisper, Silero VAD, CoreML diarization
│   ├── adapters/          # Live coding agent session adapters (Orca, tmux, Antigravity, macOS Terminal)
│   ├── context-engine/    # Tier 0 perceptual/text diff, PrivacyGuard, SQLite Dashcam memory store, Context/Tool routers
│   └── agent-bus/         # Multi-provider streaming VLM client, Axum MCP + /api/v1 scoped Tool API + WS server
├── examples/
│   └── tools/             # Starter Tier 1 tool.json, Tier 2 Node.js process tool, and zero-dep JS SDK
└── apps/
    └── desktop/           # Tauri v2 shell (src-tauri/) + React 19 / Tailwind v4 floating HUD UI (src/)
```

## Verification Commands
```bash
cargo t
cargo cl-all
pnpm typecheck && pnpm --filter @computer-hud/desktop test -- --run && pnpm ui:build
```
