<div align="center">

# Bugle

**A local-first desktop companion for voice typing, screen memory, and coding agents.**

Runs 100% on your machine — no API key, no meeting bots, and zero telemetry required.

[![CI](https://github.com/H-Huang/bugle/actions/workflows/ci.yml/badge.svg)](https://github.com/H-Huang/bugle/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Platforms](https://img.shields.io/badge/Platforms-macOS%20%7C%20Windows%20%7C%20Linux-38bdf8.svg)](#install-on-your-computer)
[![Website](https://img.shields.io/badge/Website%20%26%20Guide-Live-a78bfa.svg)](https://h-huang.github.io/bugle/)

**[Install](#install-on-your-computer)** · **[What It Does](#what-it-does)** · **[Shortcuts](#shortcuts)** · **[User Guide ↗](https://h-huang.github.io/bugle/guide/)** · **[Contributing](CONTRIBUTING.md)**

</div>

---

## What It Does

- **Hands-Free Voice Typing:** Speak directly into any app with local **Parakeet TDT** (default for English) or **Whisper** (`whisper.cpp` for multilingual & fallback), shallow-fusion hotword biasing, Voice Lock (ignores background speech), and Smart Auto-Submit for AI/coding apps.
- **Attention Queue & Auto-Next:** Tracks waiting coding-agent threads across **Orca**, **Antigravity**, **Claude Code**, and **Codex**, surfacing approvals, errors, and follow-up questions so you can jump straight in and reply with your voice.
- **Highlight to Explain:** Select text anywhere on your screen to float an instant **✨ Explain** pill powered by an embedded local GGUF model (Apple Metal / CPU).
- **Private Screen & Audio Dashcam:** Rolling local SQLite memory of what you saw and heard, with 1-click **Save Clip**, **Privacy Guard** (auto-pauses on password managers & Incognito), and **Stealth Mode** (hidden from screen shares).
- **Live Call & Meeting Copilot:** Local mic + system audio transcription with speaker diarization and automatic Zoom/meeting active-speaker labeling—no bots joining your calls.
- **1-Click Coding Agent Bridge (MCP):** Connect **Claude Code**, **Cursor**, **Codex**, or **Antigravity** so your agents can pull live screen, window, and transcript context automatically.

---

## Install on Your Computer

### Quick Install (macOS Prebuilt Release)

Once a public GitHub Release is published, install or update in one command (automatically picks Apple Silicon or Intel, copies to `/Applications`, and clears Gatekeeper quarantine):

```bash
curl -fsSL https://raw.githubusercontent.com/H-Huang/bugle/main/scripts/install-macos.sh | bash
```

Or build from source on macOS, Windows, or Linux below.

### 1. Prerequisites (Build from Source)

Make sure you have **[Node.js](https://nodejs.org/) 20+**, **[pnpm](https://pnpm.io/) 9+**, and **[Rust](https://rustup.rs/) (stable)** installed, plus your OS build tools:

- **macOS (13+ Ventura or newer):**
  ```bash
  xcode-select --install
  ```
  *(Apple Metal GPU acceleration is enabled automatically.)*

<details>
<summary><strong>Windows (10/11) prerequisites</strong></summary>

Install **Visual Studio Build Tools** with the **Desktop development with C++** workload. WebView2 is preinstalled on Windows 10/11.

</details>

<details>
<summary><strong>Linux (Debian / Ubuntu) prerequisites</strong></summary>

```bash
sudo apt-get update && sudo apt-get install -y \
  cmake clang libclang-dev pkg-config libssl-dev libasound2-dev \
  libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev \
  libdbus-1-dev libpipewire-0.3-dev libspa-0.2-dev libgbm-dev libdrm-dev \
  libwayland-dev libx11-dev libxcb1-dev libxcb-randr0-dev libxcb-shm0-dev \
  libxcb-xfixes0-dev libxrandr-dev libxdo-dev patchelf
```

Optional runtime helpers: `xdotool` (X11) or `wtype`/`ydotool` (Wayland) for live typing, `wl-copy`/`xclip` for clipboard, `parec` for system audio, and `tesseract` for OCR.

</details>

### 2. Clone & Install Dependencies

```bash
git clone https://github.com/H-Huang/bugle.git
cd bugle
pnpm install
```

### 3. Build & Launch

**macOS — install to `/Applications`:**
```bash
pnpm build:macos:release
cp -R "target/release/bundle/macos/Bugle.app" /Applications/
open "/Applications/Bugle.app"
```

**Windows / Linux — build an installer:**
```bash
pnpm build
```
*(Outputs `.exe`/`.msi` on Windows or `.AppImage`/`.deb` on Linux inside `target/release/bundle/`.)*

**Or run directly in dev mode (any OS):**
```bash
pnpm dev
```

<details>
<summary><strong>Optional:</strong> GPU-accelerated Whisper on Windows / Linux (Vulkan / CUDA / ROCm)</summary>

```bash
cargo build --release --manifest-path apps/desktop/src-tauri/Cargo.toml --features vulkan
# Also supported: --features cuda (NVIDIA) or --features hipblas (AMD ROCm)
```

</details>

### 4. First Launch

- **No API key required:** Local speech (**Parakeet TDT** for English or **Whisper** for multilingual) and on-device AI models download automatically on first launch. You can optionally add OpenAI, Anthropic, Gemini, or Ollama in **Settings → Models**.
- **macOS Permissions:** Grant these when prompted in **System Settings → Privacy & Security**:
  1. **Microphone** — for voice typing & call transcription.
  2. **Accessibility** — to type into focused apps and read active window text.
  3. **Screen Recording** — to see your screen *(macOS requires restarting the app once after enabling)*.

---

## Connect Your Coding Agents (MCP)

Open **Settings → Agents & MCP** inside the app and flip the switch for **Claude Code**, **Cursor**, **Codex**, or **Antigravity**. Bugle wires the local MCP server and auto-context rule for you automatically.

---

## Shortcuts

| Action | macOS | Windows / Linux |
| --- | --- | --- |
| Show / Hide HUD | `Cmd + Shift + Space` | `Ctrl + Shift + Space` |
| Push-to-Talk Voice | `Option + Space` | `Alt + Space` |
| Capture Screen & Ask | `Cmd + Shift + A` | `Ctrl + Shift + A` |
| Send Spoken Prompt / Submit | `Option + Return` | `Alt + Enter` |
| Mute / Unmute Always-On Voice | `Option + Shift + M` | `Alt + Shift + M` |
| Toggle Stealth (Hide from Screen Share) | `Cmd + Option + Shift + G` | `Ctrl + Alt + Shift + G` |

Customize all shortcuts anytime in **Settings → Shortcuts**.

---

## Learn More

- **[Website & Interactive Demo](https://h-huang.github.io/bugle/)** · **[User Guide](https://h-huang.github.io/bugle/guide/)**
- **[Voice Pipeline Architecture](VOICE_PIPELINE.md)** — how capture, DSP, Voice Lock, Parakeet TDT / Whisper, shallow-fusion biasing, and Smart Turn work
- **[Contributing & Dev Guide](CONTRIBUTING.md)** — fast build/test commands, workspace map, and custom tool SDK (`examples/tools/`)
- **[Privacy Policy](https://h-huang.github.io/bugle/guide/privacy/)** · **[Terms of Use](https://h-huang.github.io/bugle/guide/terms/)** · **[Security](SECURITY.md)** · **[Third-Party Model Notices](THIRD_PARTY_NOTICES.md)** · **[MIT License](LICENSE)**
