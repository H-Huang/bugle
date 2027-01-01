<div align="center">

<img src="docs/favicon.svg" alt="Bugle logo" width="64" height="64" />

# Bugle

**Talk to your computer, with all the context.**

A local-first floating desktop HUD for always-on voice typing, rolling screen &amp; call memory, and loopback MCP context for coding agents.

Runs **100% on-device** — no account, no API key, no meeting bots, and zero telemetry.

[![CI](https://github.com/H-Huang/bugle/actions/workflows/ci.yml/badge.svg)](https://github.com/H-Huang/bugle/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Platforms](https://img.shields.io/badge/Platforms-macOS%20%7C%20Windows%20%7C%20Linux-38bdf8.svg)](#install-on-your-computer)
[![Website](https://img.shields.io/badge/Website%20%26%20Demo-Live-a78bfa.svg)](https://h-huang.github.io/bugle/)

**[Interactive Walkthrough ↗](https://h-huang.github.io/bugle/guide/guides/interactive-demo/)** · **[Install](#install-on-your-computer)** · **[MCP Setup](#connect-your-coding-agents-mcp)** · **[Docs ↗](https://h-huang.github.io/bugle/guide/)** · **[Contact ↗](https://h-huang.github.io/bugle/guide/contact/)**

<br />

<a href="https://h-huang.github.io/bugle/guide/guides/interactive-demo/">
  <img src="docs/walkthrough.gif" alt="Bugle live voice typing and Smart Turn auto-submit into your focused app" width="860" />
</a>

<sub><em>Always-on voice typing &amp; auto-submit — <a href="https://h-huang.github.io/bugle/guide/guides/interactive-demo/">try the full interactive walkthrough in your browser ↗</a></em></sub>

</div>

---

## Install on Your Computer

Download prebuilt installers for **macOS** (Apple Silicon `.dmg`), **Windows** (`-setup.exe`), and **Linux** (`.AppImage` / `.deb`) from **[GitHub Releases](https://github.com/H-Huang/bugle/releases/latest)** or the **[landing page](https://h-huang.github.io/bugle/#download)**, or install in one command:

**macOS** *(Apple Silicon, macOS 13+ — downloads `.dmg`, verifies SHA-256, installs to `/Applications`, clears quarantine)*:
```bash
curl -fsSL https://raw.githubusercontent.com/H-Huang/bugle/main/scripts/install-macos.sh | bash
```

**Linux** *(x64 — verifies SHA-256 and installs `.deb` on Debian/Ubuntu or `.AppImage` to `~/.local/bin/bugle`)*:
```bash
curl -fsSL https://raw.githubusercontent.com/H-Huang/bugle/main/scripts/install-linux.sh | bash
```

**Windows** *(x64, PowerShell — verifies SHA-256, unblocks, and launches `-setup.exe`)*:
```powershell
irm https://raw.githubusercontent.com/H-Huang/bugle/main/scripts/install-windows.ps1 | iex
```

### First Launch

- **No API key required:** On-device speech and local AI models download automatically on first launch.
- **macOS Permissions:** Grant these when prompted in **System Settings → Privacy & Security**:
  1. **Microphone** — for voice typing and call transcription.
  2. **Accessibility** — to type into focused apps and read active window text.
  3. **Screen Recording** — to read your screen *(macOS requires restarting Bugle once after enabling)*.

<details>
<summary><strong>Build from source (macOS, Windows, Linux)</strong></summary>

#### 1. Prerequisites

Install **[Node.js](https://nodejs.org/) 20+**, **[pnpm](https://pnpm.io/) 9+**, and **[Rust](https://rustup.rs/) (stable)**, plus OS build tools:

- **macOS (13+ Ventura or newer):**
  ```bash
  xcode-select --install
  ```
  *(Apple Metal GPU acceleration is enabled automatically.)*

- **Windows (10/11):** Install **Visual Studio Build Tools** with the **Desktop development with C++** workload. WebView2 is preinstalled on Windows 10/11.

- **Linux (Debian / Ubuntu):**
  ```bash
  sudo apt-get update && sudo apt-get install -y \
    cmake clang libclang-dev pkg-config libssl-dev libasound2-dev \
    libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev \
    libdbus-1-dev libpipewire-0.3-dev libspa-0.2-dev libgbm-dev libdrm-dev \
    libwayland-dev libx11-dev libxcb-dev libxcb-randr0-dev libxcb-shm0-dev \
    libxcb-xfixes0-dev libxrandr-dev libxdo-dev patchelf
  ```
  Optional runtime helpers: `xdotool` (X11) or `wtype`/`ydotool` (Wayland) for live typing, `wl-copy`/`xclip` for clipboard, `parec` for system audio, and `tesseract` for OCR.

#### 2. Clone & Install Dependencies

```bash
git clone https://github.com/H-Huang/bugle.git
cd bugle
pnpm install
```

#### 3. Build & Launch

**macOS — build & install to `/Applications`:**
```bash
pnpm build:macos:release
cp -R "target/release/bundle/macos/Bugle.app" /Applications/
open "/Applications/Bugle.app"
```

**Windows / Linux — build an installer:**
```bash
pnpm build
```
*(Outputs `.exe` on Windows or `.AppImage`/`.deb` on Linux inside `target/release/bundle/`.)*

**Run in dev mode (any OS):**
```bash
pnpm dev
```

**Optional GPU-accelerated Whisper on Windows / Linux (Vulkan / CUDA / ROCm):**
```bash
cargo build --release --manifest-path apps/desktop/src-tauri/Cargo.toml --features vulkan
# Also supported: --features cuda (NVIDIA) or --features hipblas (AMD ROCm)
```

</details>

---

## What It Feels Like in Practice

| Workflow | What Bugle Does |
| --- | --- |
| **Hands-Free Voice Coding** | Speak naturally into any terminal, editor, or chat box with **Always-On Voice Type** (local streaming speech-to-text), **Smart Turn** auto-submit, **Switch-to-Submit** across panes/windows, and **Owner Voice Lock** to ignore background voices. |
| **Zero Copy-Paste Agent Context (Local MCP)** | Say *"fix the 401 I just hit in Chrome"*—your coding agent pulls your active window, recent screen moments, errors, and call notes straight from Bugle's loopback MCP server without pasting logs or screenshots. |
| **Multi-Agent Attention Queue** | Running parallel coding agents across **Orca**, **Claude Code**, **Codex**, or **Antigravity**? Triage waiting threads, approvals, and errors from one floating strip and jump straight back to the exact pane. |
| **Invisible Call Copilot & Rolling Recall** | Bot-free local call transcription with speaker labels and 1-click *Explain / Critique / Reply* lenses—hidden from screen shares in **Ghost Mode**. Plus automatic **Return Recaps**, retroactive **dashcam clips**, and **Highlight-to-Explain** anywhere on screen. |

---

## Connect Your Coding Agents (MCP)

Open **Settings → Agents & MCP** inside Bugle and flip the 1-click switch for **Claude Code**, **Cursor**, **Codex**, or **Antigravity**. Bugle configures the local MCP server (`127.0.0.1`) and auto-context instructions automatically.

See the [MCP Tools Reference ↗](https://h-huang.github.io/bugle/guide/integrations/mcp-tools/) and [Supported Coding Agents ↗](https://h-huang.github.io/bugle/guide/integrations/supported-agents/) for setup details.

---

## Privacy & Local-First Guarantees

| Guarantee | Details |
| --- | --- |
| **100% On-Device by Default** | Local speech (**Parakeet TDT** for English, **Whisper** for multilingual) and embedded local AI models run directly on your CPU/GPU. Cloud LLM keys (OpenAI, Anthropic, Gemini, Ollama) are strictly opt-in. |
| **Bounded Rolling Memory** | Dashcam frames and transcripts live in auto-pruned local SQLite with configurable caps and 1-click wipe in **Settings → My Data**. |
| **Built-In Privacy Guard** | Automatically pauses capture in password managers, Private/Incognito windows, OS secure password fields, and custom excluded apps. |
| **Loopback-Only MCP (`127.0.0.1`)** | The MCP server binds strictly to localhost with bearer-token auth—never exposed to your network, zero accounts, zero telemetry. |

See [Privacy, Security & Permissions ↗](https://h-huang.github.io/bugle/guide/reference/privacy-and-security/) for full details.

---

## Shortcuts & Settings

Bugle comes with customizable global keyboard shortcuts (toggling the HUD, push-to-talk, saving clips, Ghost Mode, and more). You can look up or change any shortcut or setting anytime by asking **Bugle's in-app chat**, or browse them in **Settings → Shortcuts**.

---

## Learn More

- **[Website & Interactive Demo ↗](https://h-huang.github.io/bugle/)** · **[User Guide ↗](https://h-huang.github.io/bugle/guide/)** · **[Contact & Feedback ↗](https://h-huang.github.io/bugle/guide/contact/)**
- **[Contributing & Dev Guide](CONTRIBUTING.md)** — fast build/test commands, workspace map, and development workflow
- **[Privacy Policy ↗](https://h-huang.github.io/bugle/guide/privacy/)** · **[Terms of Use ↗](https://h-huang.github.io/bugle/guide/terms/)** · **[Security](SECURITY.md)** · **[Model Notices](THIRD_PARTY_NOTICES.md)** · **[MIT License](LICENSE)**
