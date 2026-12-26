# Computer HUD — Agent Development Guide

## Fast Test & Lint Loop (Always Prefer These Over Raw `cargo test` / `RUSTFLAGS`)

- **Ultra-fast dictation engine & audio DSP loop (zero Tauri/C++/Metal deps — ~0.3–0.6 s rebuild + run!):**
  - `cargo t-core` (`test -p dictation-core --lib`) — tests `crates/dictation-core/src/engine.rs` (`LiveDictationEngine`) and `crates/dictation-core/src/dsp.rs` (`process_mic_pcm`, `dedup_overlap_prefix`).
- **Inner-loop single-crate tests (fastest — 0.1–2 s warm, skips unrelated crates & empty doc-tests):**
  - `cargo test -p <crate> --lib`
  - Example: `cargo test -p perception --lib` or `cargo test -p computer-hud-desktop --lib`
- **Fast workspace unit suite (skips empty doc-tests, zero-test bin harnesses, and E2E integration binaries):**
  - `cargo t-unit` (~2–3 s warm across all workspace `--lib` unit tests)
- **Full fast workspace suite (unit + fast E2E/Silero tests):**
  - `cargo t` (~6–9 s warm; skips empty doc-tests, zero-test bin harnesses, and ignored OS/ML tests)
- **Do NOT use `cargo-nextest` on macOS in this repo:**
  - `nextest` spawns 1 OS process per test (115+ processes); repeatedly launching unsigned 20 MB Metal/AppKit Mach-O binaries thrashes macOS `syspolicyd` (~4 min vs ~2–9 s for in-process `cargo t-unit` / `cargo t`).
- **Slow OS/ML integration tests** (Apple Vision cold boot, full Whisper GPU E2E):
  - Run explicitly with `cargo t-all` or `cargo test -- --ignored <test_name>`
- **Fast check & Clippy / Lint loop (never set `RUSTFLAGS="-D warnings"` — it busts the entire dep cache including C++ `whisper-rs-sys`):**
  - **Single crate (fastest, ~1–3 s warm):** `cargo check -p <crate> --lib` or `cargo clippy -p <crate> --lib -- -D warnings`
  - **Full workspace inner-loop:** `cargo chk` (`check --workspace --lib --tests`) or `cargo cl` (`clippy --workspace --lib -- -D warnings`)
  - **Pre-commit full check:** `cargo cl-all` (`clippy --workspace --all-targets -- -D warnings`)
  - `cargo clippy` is already a superset of `cargo check`, and `cargo test` / `cargo t` already compiles; do not run `cargo check` redundantly right before them.
- **Running lint/tests while `tauri dev` (or another agent) holds `target/.cargo-lock`:**
  - Pass `CARGO_TARGET_DIR=target-check` (gitignored via `target-*/`), e.g. `CARGO_TARGET_DIR=target-check cargo cl` or `CARGO_TARGET_DIR=target-check cargo t-unit`. Paired with `sccache`, third-party deps hit cache without blocking on `tauri dev`.
- **Fast Linux verification from macOS (cached Ubuntu 24.04 Docker image + Xvfb/D-Bus/AT-SPI2 runtime tests):**
  - `pnpm test:linux:fast` (`./scripts/test-linux-docker.sh fast`) — inner-loop Linux Clippy + unit + X11/D-Bus integration tests (`perception`, `embedded-llm`, `shared-types`, `dictation-core`).
  - `pnpm test:linux:e2e` (`./scripts/test-linux-docker.sh e2e`) — runs `crates/perception/tests/linux_runtime_e2e.rs` under `xvfb-run` + `dbus-run-session`.
  - `pnpm test:linux` (`./scripts/test-linux-docker.sh`) — full Linux workspace `cargo cl-all` + `cargo t` (mirrors the `rust-linux` GitHub Actions job).
- **Preventing `target/debug/deps` bloat (slows APFS `readdir` on every `rustc` call):**
  - If `target/` grows large, prune orphaned split-debuginfo `*.rcgu.o` files (>30 min) and stale artifacts (>24 h) safely without removing active builds: `find target/debug/deps -maxdepth 1 -type f -name '*.rcgu.o' -mmin +30 -delete && find target/debug/deps -maxdepth 1 -type f -mtime +0 -delete && find target/debug/incremental -mindepth 2 -maxdepth 2 -type d -mtime +0 -exec rm -rf {} +`.

## Investigating User-Reported Voice / HUD Issues (Dev Flight Recorder)

When the user mentions a recent dictation miss, dropped word, noise-gate choke, or HUD issue — or asks you to **"check my latest flag"** or **"investigate what I just said"** — search the local **Dev Flight Recorder** directory first:

- **macOS:** `~/Library/Application Support/computer-hud/dev-recorder/`
- **Linux:** `~/.config/computer-hud/dev-recorder/`
- **Windows:** `%APPDATA%\computer-hud\dev-recorder\`

### Directory Layout
- **`YYYY-MM-DD.jsonl`** — Append-only searchable daily timeline (one JSON object per line):
  - `kind: "utterance"` — every spoken utterance (`ts`, `source`, `app`, `context`, `model`, `rawTranscript`, `typedText`, `finalText`, `droppedWords`, `anomalies`, `vadThreshold`, `rawRms`, `processedRms`, `audioSecs`, `clipDir`)
  - `kind: "flag"` — user-flagged issues via global hotkey (`⌘ ⌥ ⇧ F` / `Ctrl Alt ⇧ F`), Settings button, or card Flag button (`ts`, `id`, `trigger`, `note`, `app`, `typedText`, `droppedWords`, `anomalies`, `audioSecs`, `flagDir`)
- **`clips/<timestamp>-<id>/`** — Rolling FIFO pool of recent unflagged utterances (default 30 min / 120 MB cap):
  - `meta.json`, `raw.wav` (pre-DSP 16 kHz mono), `processed.wav` (post-`process_mic_pcm` 16 kHz mono)
- **`flags/<flag-timestamp>-<id>/`** — Permanent (never auto-pruned) investigation bundles:
  - `manifest.json` (note, `gitHead`, active app/window/context, `vadThreshold`, RMS stats, `settingsSummary`)
  - `raw.wav` (last 60s pre-DSP 16 kHz mono from the 5-min RAM ring)
  - `processed.wav` (exact `process_mic_pcm` output Whisper received)
  - `trace.json` (per-pass `DictationPassTrace` + `RolloverTrace` when available)
  - `logs.txt` (last 300 lines of backend `tracing` output)

### Investigation Playbook
1. **Locate the relevant event:**
   - Latest flag: `ls -t ~/Library/Application\ Support/computer-hud/dev-recorder/flags | head -n 5`
   - Search by phrase, app, or anomaly in today's timeline:
     ```bash
     grep -i "<phrase-or-flag>" ~/Library/Application\ Support/computer-hud/dev-recorder/$(date +%Y-%m-%d).jsonl
     ```
2. **Isolate the failing layer by comparing `raw.wav` vs `processed.wav`:**
   - Check `rawRms` vs `processedRms` in `manifest.json` / `meta.json` — if `raw.wav` has clear speech that `processed.wav` attenuated, the bug is in `process_mic_pcm` (`crates/dictation-core/src/dsp.rs`, called from `crates/perception/src/audio.rs`).
   - Replay both WAVs deterministically through Whisper:
     ```bash
     cargo run -p perception --example replay_wav -- <bundle_dir>/raw.wav
     cargo run -p perception --example replay_wav -- <bundle_dir>/processed.wav
     ```
   - If Whisper transcribes accurately in `replay_wav` but `trace.json` shows missing/scrambled words in `typedText`, the bug is in `LiveDictationEngine` (`crates/dictation-core/src/engine.rs` / `apps/desktop/src-tauri/src/tools/live_dictation.rs`) or OS keystroke injection (`crates/perception/src/platform_window.rs`).
   - Inspect `logs.txt` for audio stream drops, IPC errors, or hotkey/window focus warnings.
3. **Lock in a regression test:**
   - Add a unit test in `crates/dictation-core/src/dsp.rs` (DSP/noise gate), `crates/dictation-core/src/engine.rs` (diff/rollover), `crates/perception/src/audio.rs` (stream/VAD), or `crates/hud-devtools/tests/live_dictation_e2e.rs` before closing out the fix.
