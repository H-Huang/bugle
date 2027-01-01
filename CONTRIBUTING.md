# Contributing to Bugle

Welcome! This guide is kept short so you can understand the goals, grab an idea from [`features/`](features/), and get a fast dev loop running in minutes.

---

## Vision

**Talk to your computer and it gets things done for you.** Ask about whatever you're working on and it already knows your context and history—like a true desktop copilot.

- **Voice-first action:** Speak naturally into any app or agent so talking feels faster than typing and clicking.
- **Persistent personal context:** Remember what you've seen, heard, and worked on—stored locally under your control—so you never have to re-explain context to your tools or coding agents.
- **Ambient & cross-platform:** Quietly works across **macOS, Windows, and Linux** (and eventually mobile) without getting in your way.

## Non-Negotiables

Every change should uphold these core rules:

1. **100% local-first & zero telemetry:** Everything works offline out of the box (no required API keys, no analytics, no silent outbound network calls).
2. **Privacy & stealth by default:** Respect **Privacy Guard** (pause on password managers / Incognito) and **Stealth Mode** (hidden from screen shares). Local HTTP/WS endpoints must bind to `127.0.0.1` only and enforce token auth.
3. **Low-friction UX:** Keep voice typing, auto-submit, and HUD cards fast, reliable, and non-intrusive. Keep user-facing feature names **versionless** (e.g., *Smart Turn*, not *Smart Turn v3*).
4. **Stay clean & tested:** Add regression tests for bug fixes and new behaviors; never commit copyrighted/restricted audio or unredacted personal recordings (see [`AGENTS.md`](AGENTS.md)).

---

## Feature Ideas & Collaborating

Active feature ideas and TODOs live in [`features/`](features/) as dated files (`features/YYYY-MM-DD.md`)—created whenever a new batch of ideas comes up so nothing gets lost over time.

- **Adding ideas:** Create a new `features/YYYY-MM-DD.md` (or append to the latest one) using [`features/_template.md`](features/_template.md).
- **Picking up a feature:** Update that feature's `Status` to `in-progress` and set `Owner` to your name, then branch off `main` (`feat/<short-name>` or `fix/<short-name>`).
- **Shipping:** Mark the feature `shipped` (with PR link) when merged.

---

## Setup & Fast Dev Loop

**Prerequisites:** Node.js 20+, pnpm 9+, Rust stable (`rustup` + `clippy`), plus OS build tools (Xcode CLT on macOS, MSVC Build Tools on Windows, or the Tauri/X11/PipeWire apt deps in [`docker/linux-test.Dockerfile`](docker/linux-test.Dockerfile) on Linux).

```bash
pnpm install
pnpm dev
```

| Task | Command | Notes |
| --- | --- | --- |
| Voice DSP / dictation engine tests | `./scripts/cargo-fast.sh core` | ~1–2 s warm (`target-core`) |
| Desktop backend unit tests | `./scripts/cargo-fast.sh desktop` | Uses `--features dev-dylib` |
| Single crate unit tests | `./scripts/cargo-fast.sh test -p <crate> --lib` | e.g. `perception`, `adapters` |
| Full fast Rust suite (591 tests) | `cargo t` | ~6–9 s warm |
| Full Rust Clippy (`-D warnings`) | `cargo cl-all` | Matches CI |
| Frontend typecheck + Vitest (155 tests) | `pnpm typecheck && pnpm test:ui` | ~8–14 s |
| Linux verification from macOS | `pnpm test:linux:fast` | Cached Ubuntu 24.04 Docker |
| Full pre-PR verification | `pnpm verify` | Clippy + Rust tests + UI tests + UI build |

**Build tips:**
- Never set `RUSTFLAGS="-D warnings"` (busts the C++ `whisper-rs-sys` / `llama-cpp-sys-2` cache); use `cargo cl-all`.
- Don't use `cargo-nextest` on macOS (spawning 100+ unsigned Mach-O binaries triggers `syspolicyd` throttling).
- Run `pnpm prune:target` if `target/` grows large, and see [`.github/BRANDING.md`](.github/BRANDING.md) (`pnpm brand:check` / `pnpm brand:social`) if you touch app naming, icons, social preview, or repo URLs.
- Optional pre-push guard: run `pnpm hooks:install` once per clone to catch accidental secrets/PII before pushing (installing [`gitleaks`](https://github.com/gitleaks/gitleaks), e.g. `brew install gitleaks`, also mirrors CI's secret scan locally — optional; pushes still work without it).
- Using a coding agent? [`AGENTS.md`](AGENTS.md) has the deeper dev loops, Dev Flight Recorder debugging playbook, and release-candidate workflow.

---

## Workspace Map

```text
├── apps/
│   ├── desktop/              # Tauri v2 backend (src-tauri/) + React 19 / Tailwind v4 UI (src/)
│   └── docs/                 # Astro user guide & site
├── crates/
│   ├── shared-types/         # IPC, AppSettings, HudCard, Dashcam, and HudEvent schemas
│   ├── hud-sdk/              # Tool & Adapter manifests, capabilities, scoped tokens
│   ├── dictation-core/       # Pure-Rust live dictation engine, DSP/AGC, text pipeline, turn detector
│   ├── call-core/            # Call/meeting transcription & speaker clustering
│   ├── desktop-core/         # Pure-Rust desktop logic, settings migrations, My Data helpers
│   ├── embedded-llm/         # Local LLM client & worker orchestration
│   ├── hud-llm-worker/       # Isolated llama.cpp Metal/CPU inference worker binary
│   ├── perception/           # Capture, window inspection, OCR, Whisper, Silero VAD, diarization, TTS
│   ├── adapters/             # App context adapters (Orca, tmux, Antigravity, terminals, browsers)
│   ├── context-engine/       # Perceptual diffing, Privacy Guard, SQLite FTS5 Dashcam store
│   ├── agent-bus/            # Multi-provider streaming LLM client + local Axum MCP/Tool server
│   ├── hud-mcp-installer/    # 1-click MCP installer (Antigravity, Claude Code, Codex, Cursor)
│   ├── hud-devtools/         # Dev Flight Recorder, traces, E2E harnesses
│   └── hud-dev-dylib/        # Dev-only dynamic link shim for fast desktop rebuilds
├── features/                 # Dated feature brain-dumps (`YYYY-MM-DD.md`)
├── examples/tools/           # Starter tool.json & process tool plugins
└── tools/voice-lora/         # Optional local Voice LoRA pipeline (Parakeet TDT & Whisper, Python)
```

---

## PR Checklist

- One focused feature or fix per PR, branched from `main`.
- Tests added for new behavior or bug fixes.
- `pnpm verify` passes locally (and `pnpm brand:check` if branding/config changed).
- UI changes include a quick screenshot or clip in the PR description.
- Never upload private screenshots, API keys, or raw Dev Flight Recorder clips. See [`SECURITY.md`](SECURITY.md) for vulnerability reports and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) for community norms.
