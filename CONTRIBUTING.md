# Contributing to Computer HUD

Thank you for your interest in contributing to **Computer HUD**! We welcome bug reports, feature proposals, app adapters, custom tools, platform improvements, documentation updates, and pull requests.

Please read our [Code of Conduct](CODE_OF_CONDUCT.md) before participating.

---

## Ways to Contribute

- **Report bugs or dictation/UI rough edges:** Open an issue with OS, hardware/GPU, steps to reproduce, and sanitized logs. (Never upload private screenshots, API keys, or sensitive Dev Flight Recorder audio clips to public issues.)
- **Build Tools & App Adapters:** You can extend Computer HUD without touching Rust core by adding declarative `tool.json` plugins (see [`examples/tools/`](examples/tools/)) or process/adapter integrations via `crates/hud-sdk`.
- **Improve Linux & Windows support:** Native X11/Wayland, PipeWire/PulseAudio, Windows WASAPI, and Vulkan/CUDA Whisper improvements are especially welcome.
- **Core Rust & UI improvements:** Voice DSP, turn detection, diarization, Dashcam search, embedded Metal/CPU LLM inference, MCP tooling, and React HUD polish.
- **Documentation & Examples:** Guides, troubleshooting tips, hotkeys, and starter tools.

---

## Development Setup

### Prerequisites

- **Node.js** 20+ and **pnpm** 9+
- **Rust** stable toolchain (`rustup`, `cargo`, `rustc`, `clippy`)
- **macOS:** Xcode Command Line Tools (`xcode-select --install`)
- **Windows:** MSVC Build Tools + WebView2
- **Linux (Debian/Ubuntu):**
  ```bash
  sudo apt-get install -y \
    cmake clang libclang-dev pkg-config libssl-dev libasound2-dev \
    libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev \
    libdbus-1-dev libpipewire-0.3-dev libspa-0.2-dev libgbm-dev libdrm-dev \
    libwayland-dev libx11-dev libxcb1-dev libxcb-randr0-dev libxcb-shm0-dev \
    libxcb-xfixes0-dev libxrandr-dev libxdo-dev patchelf
  ```

### Clone & Run Locally

```bash
git clone https://github.com/H-Huang/computer-hud.git
cd computer-hud
pnpm install
pnpm dev
```

On macOS, `pnpm build:macos` builds and signs a local `.app` bundle (and automatically reuses a self-signed Keychain certificate named `Computer HUD Local Dev` if you create one, so Screen Recording and Accessibility permissions persist across rebuilds).

---

## Fast Build, Test & Lint Loop

This workspace uses tailored Cargo aliases and `./scripts/cargo-fast.sh` to keep incremental iteration fast (1–3 s warm rebuilds):

| Task | Command | Notes |
| --- | --- | --- |
| Pure-Rust dictation/DSP tests | `./scripts/cargo-fast.sh core` | Isolated `target-core`, ~1–2 s warm |
| Light Rust crates (`dictation-core`, `shared-types`, `hud-sdk`, `desktop-core`) | `./scripts/cargo-fast.sh light` | Zero Tauri/C++/Metal deps |
| Desktop backend unit tests | `./scripts/cargo-fast.sh desktop` | Uses `--features dev-dylib` for fast linking |
| Desktop backend Clippy | `./scripts/cargo-fast.sh desktop-clippy` | Reuses `dev-dylib` cache |
| Single crate unit tests | `./scripts/cargo-fast.sh test -p <crate> --lib` | e.g. `perception`, `context-engine`, `adapters` |
| Fast workspace unit tests | `cargo t-unit` | All workspace `--lib` tests |
| Full fast workspace tests | `cargo t` | Unit + fast E2E & IPC contract tests |
| Full workspace Clippy | `cargo cl-all` | Matches CI (`-D warnings` on all targets) |
| Frontend typecheck & tests | `pnpm typecheck && pnpm test:ui` | TypeScript + Vitest |
| Frontend production build | `pnpm ui:build` | TypeScript + Vite bundle |
| Linux verification from macOS | `pnpm test:linux:fast` | Cached Ubuntu 24.04 Docker image + Xvfb/D-Bus |
| Full pre-PR verification | `pnpm verify` | `cargo cl-all`, `cargo t`, UI tests, and UI build |

### Build Tips

- **Avoid `RUSTFLAGS="-D warnings"`** — it invalidates the entire dependency cache (including C++ `whisper-rs-sys`). Use `cargo cl-all` or `cargo clippy -- -D warnings` instead.
- **Avoid `cargo-nextest` on macOS** — spawning 100+ unsigned Metal/AppKit test binaries triggers macOS `syspolicyd` throttling. Use `cargo t` / `cargo t-unit` instead.
- **Reclaim build cache disk space:** Run `pnpm prune:target` whenever `target/` grows large.

---

## Workspace Map

```text
computer-hud/
├── apps/desktop/            # Tauri v2 desktop app (src-tauri/) + React 19 / Tailwind v4 UI (src/)
├── crates/
│   ├── shared-types/        # IPC, AppSettings, HudCard, Dashcam, and HudEvent schemas
│   ├── hud-sdk/             # Tool & Adapter manifests, capabilities, scoped tokens, transcription leases
│   ├── dictation-core/      # Pure-Rust live dictation engine, DSP/AGC, text pipeline, diarization, turn detector
│   ├── desktop-core/        # Pure-Rust desktop business logic, settings migrations, My Data helpers
│   ├── embedded-llm/        # Zero-dependency local GGUF inference (Candle on Metal/CPU)
│   ├── perception/          # Screen capture, window inspection, OCR, Whisper, Silero VAD, CoreML diarization, TTS
│   ├── adapters/            # Live session & context adapters (Orca, tmux, Antigravity, terminals, browsers)
│   ├── context-engine/      # Perceptual diffing, Privacy Guard, SQLite FTS5 Dashcam memory store
│   ├── agent-bus/           # Multi-provider streaming VLM client + local Axum MCP & Tool API server
│   ├── hud-mcp-installer/   # 1-click MCP config installer for Antigravity, Claude Code, Codex, Cursor
│   ├── hud-devtools/        # Dev Flight Recorder, dictation traces, transcript export, E2E harnesses
│   └── hud-dev-dylib/       # Dev-only dynamic link shim for fast desktop rebuilds
├── examples/tools/          # Starter Tier 1 tool.json, Tier 2 process tool, and JS SDK
├── tools/whisper-lora/      # Optional local Whisper LoRA personalization pipeline (Python)
└── docs/                    # Project landing & pitch page (GitHub Pages)
```

---

## Pull Request Guidelines

1. **Fork & branch** from `main` using a descriptive branch name (e.g., `fix/activity-log-overflow` or `feat/linux-wayland-paste`).
2. **Keep PRs focused:** One logical feature or fix per PR makes review fast and safe.
3. **Add tests:** Include unit or regression tests for bug fixes and new behaviors (Rust `#[test]` or Vitest in `apps/desktop/src/__tests__/`).
4. **Preserve privacy & local-first defaults:**
   - Never add telemetry, analytics, or silent outbound network requests.
   - Local HTTP/WS endpoints must bind to `127.0.0.1` only and enforce token authentication.
   - Respect Privacy Guard and Stealth / Ghost mode in any new capture or UI surface.
5. **Run verification before opening your PR:**
   ```bash
   pnpm verify
   ```
6. **UI changes:** Attach a before/after screenshot or short clip in the PR description.

---

## Security & Sensitive Data

Please **do not** report security vulnerabilities in public GitHub issues. Follow the private disclosure instructions in [SECURITY.md](SECURITY.md).
