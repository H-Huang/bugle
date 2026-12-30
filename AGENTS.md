# Bugle — Agent Development Guide

## Git Hygiene (Never Auto-Push)

- **NEVER run `git push` unless the user explicitly asks you to push in the current request.**
- Creating local `git commit`s for verified, logically grouped changes is fine, but always leave them unpushed so the user can review the outstanding commits (`git log origin/main..HEAD`) and decide when to push.

## Engineering Discipline: Structural, Generalizable Fixes

- **Always fix the underlying structural failure mode, not the single reported phrase or edge case.** Before writing code for any flagged bug or dictation miss, identify the class of failures it represents and solve it at the right architectural layer (model lifecycle, DSP/VAD gating, alignment/diff invariants, phonetic/vocabulary pipeline, or state-machine hysteresis).
- **Avoid accumulating brittle hardcoded rules or special-case patches**, especially in `crates/dictation-core/src/engine.rs`, `crates/dictation-core/src/text_pipeline.rs`, and `apps/desktop/src-tauri/src/dictation.rs`:
  - **NEVER** hardcode one-off word/phrase rewrites, speaker-specific aliases, or ad-hoc per-utterance branches to make one repro pass.
  - Prefer simplifying, unifying, or generalizing existing logic (e.g., frequency-based diffs, voiced-stop phonetic folding, state-machine hysteresis, or timestamp/signal-driven invariants) over layering another boolean flag, magic threshold, or fallback branch on top.
  - When a module already has overlapping heuristics for the same concern, consolidate or replace them rather than adding a new special case alongside them.
- **Test the general invariant, not just the reported string:** Every regression test should exercise both the triggering scenario and neighboring cases (including negative/guard cases so the fix cannot over-fire on normal speech).
- **Prototype and A/B-benchmark before implementing large or trade-off-heavy changes:** Before landing non-trivial algorithmic, streaming-pipeline, model/runtime, or tuning changes (e.g., rollover windows, pass pacing, VAD/DSP thresholds, execution providers, or caching layers), run a disposable A/B prototype against real local recordings/traces (`dev-recorder/clips/`, `flags/`, `dictation-traces.jsonl`) and measure **both** sides of the trade-off against the current baseline:
  - **Latency & resource cost:** p50/p95 decode and end-to-end word-update latency, total CPU/GPU time, and memory footprint.
  - **Quality & accuracy:** streaming/final WER against full-clip reference, dropped/duplicated words, backspace churn, and rollover/fallback counts.
  - Ship only when the measurements show a clear net win worth the added complexity; otherwise delete the scratch prototype cleanly and report the findings.

## Fast Test & Lint Loop (Always Prefer These Over Raw `cargo test` / `RUSTFLAGS`)

- **Ultra-fast dictation engine & audio DSP loop (zero Tauri/C++/Metal deps, isolated ~45 MB `target-core` so it NEVER blocks behind desktop builds — ~1–2.5 s warm rebuild + run!):**
  - `./scripts/cargo-fast.sh core` (or `pnpm test:core` / `CARGO_TARGET_DIR=target-core cargo t-core`) — tests `crates/dictation-core` (`LiveDictationEngine`, `process_mic_pcm`, `turn_detector`, `diarization`, `record`).
  - `./scripts/cargo-fast.sh light` — runs `dictation-core` + `shared-types` + `hud-sdk` unit tests in isolated `target-core`.
- **Fast desktop unit tests & lint (`--features dev-dylib` — links a ~7 MB binary against prebuilt `libhud_dev_dylib.dylib` instead of a ~54 MB static binary, and shares `pnpm dev`'s feature graph):**
  - `./scripts/cargo-fast.sh desktop` (or `pnpm test:desktop` / `cargo t-fast`) — runs `bugle-desktop --features dev-dylib --lib`. Filter during inner-loop edits: `./scripts/cargo-fast.sh desktop -- <test_name>`.
  - `./scripts/cargo-fast.sh desktop-clippy` (`cargo cl-fast`) / `./scripts/cargo-fast.sh desktop-check` (`cargo chk-fast`) — clippy/check using the same `--features dev-dylib` cache. Avoid chaining `cargo clippy && cargo test` on every inner-loop edit (it compiles the 16k-line desktop crate twice); iterate with `desktop -- <filter>` and run `desktop-clippy` once before finishing.
- **Inner-loop single-crate tests (fastest — 0.1–2 s warm, skips unrelated crates & empty doc-tests):**
  - `./scripts/cargo-fast.sh test -p <crate> --lib` (e.g. `perception`, `context-engine`, `adapters`)
- **Fast workspace unit suite (skips empty doc-tests, zero-test bin harnesses, and E2E integration binaries):**
  - `cargo t-unit` (~2–3 s warm across all workspace `--lib` unit tests)
- **Full fast workspace suite (unit + fast E2E/Silero tests):**
  - `cargo t` (~6–9 s warm; skips empty doc-tests, zero-test bin harnesses, and ignored OS/ML tests)
- **Do NOT use `cargo-nextest` on macOS in this repo:**
  - `nextest` spawns 1 OS process per test (115+ processes); repeatedly launching unsigned 20 MB Metal/AppKit Mach-O binaries thrashes macOS `syspolicyd` (~4 min vs ~2–9 s for in-process `cargo t-unit` / `cargo t`).
- **Slow OS/ML integration tests** (Apple Vision cold boot, full Whisper GPU E2E):
  - Run explicitly with `cargo t-all` or `cargo test -- --ignored <test_name>`
- **Fast check & Clippy / Lint loop (never set `RUSTFLAGS="-D warnings"` — it busts the entire dep cache including C++ `whisper-rs-sys`):**
  - **Desktop (fastest, reuses `dev-dylib` cache):** `./scripts/cargo-fast.sh desktop-clippy` (`cargo cl-fast`)
  - **Single crate:** `./scripts/cargo-fast.sh clippy -p <crate> --lib -- -D warnings`
  - **Full workspace inner-loop:** `cargo chk` (`check --workspace --lib --tests`) or `cargo cl` (`clippy --workspace --lib -- -D warnings`)
  - **Pre-commit full check:** `cargo cl-all` (`clippy --workspace --all-targets -- -D warnings`)
  - `cargo clippy` is already a superset of `cargo check`, and `cargo test` / `cargo t` / `cargo t-fast` already compiles; do not run `cargo check` redundantly right before them.
- **Live `pnpm dev` auto-reloads changes automatically:**
  - During development the user typically keeps `pnpm dev` (`tauri dev` + Vite) running in the background. It automatically hot-reloads frontend edits and rebuilds/relaunches `target/debug/bugle-desktop` on Rust edits — do **not** tell the user to manually rebuild or restart Bugle unless you verified `pnpm dev` isn't running or they are testing a packaged `.app` bundle.
- **Avoiding `.cargo-lock` stalls while `pnpm dev` or concurrent agents are building:**
  - Prefer `./scripts/cargo-fast.sh ...` — it runs pure-Rust crates (`core` / `light`) in tiny `target-core` (~45 MB), and for heavy desktop builds probes `target-check/debug/.cargo-lock` first, seamlessly falling back to `target/` if `target-check` is locked while `target/` is idle (zero extra 30 GB target dirs).
  - Or explicitly pass `CARGO_TARGET_DIR=target-core` for `dictation-core` / `shared-types` / `hud-sdk` and `CARGO_TARGET_DIR=target-check` when you want manual control.
- **Fast Linux verification from macOS (cached Ubuntu 24.04 Docker image + Xvfb/D-Bus/AT-SPI2 runtime tests):**
  - `pnpm test:linux:fast` (`./scripts/test-linux-docker.sh fast`) — inner-loop Linux Clippy + unit + X11/D-Bus integration tests (`perception`, `embedded-llm`, `shared-types`, `dictation-core`).
  - `pnpm test:linux:e2e` (`./scripts/test-linux-docker.sh e2e`) — runs `crates/perception/tests/linux_runtime_e2e.rs` under `xvfb-run` + `dbus-run-session`.
  - `pnpm test:linux` (`./scripts/test-linux-docker.sh`) — full Linux workspace `cargo cl-all` + `cargo t` (mirrors the `rust-linux` GitHub Actions job).
- **Preventing `target/` and `target-check/` bloat (slows APFS `readdir` on every `rustc` call):**
  - Run `./scripts/cargo-fast.sh prune` (or `pnpm prune:target` / `./scripts/prune-target.sh`). It is lock-safe (skips any target dir holding `.cargo-lock` / `.cargo-build-lock` / `.cargo-artifact-lock`) and prunes superseded workspace `incremental/` hashes, stale test/bin executables, and orphaned `.rcgu.o` files without evicting active third-party `.rlib`/`build/` caches (pass `--aggressive` only when you want to trim superseded third-party hashes too).

## Investigating User-Reported Voice / HUD Issues (Dev Flight Recorder)

When the user mentions a recent dictation miss, dropped word, noise-gate choke, or HUD issue — or asks you to **"check my latest flag"** or **"investigate what I just said"** — search the local **Dev Flight Recorder** directory first:

- **macOS:** `~/Library/Application Support/bugle/dev-recorder/`
- **Linux:** `~/.config/bugle/dev-recorder/`
- **Windows:** `%APPDATA%\bugle\dev-recorder\`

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
   - Latest flag: `ls -t ~/Library/Application\ Support/bugle/dev-recorder/flags | head -n 5`
   - Search by phrase, app, or anomaly in today's timeline:
     ```bash
     grep -i "<phrase-or-flag>" ~/Library/Application\ Support/bugle/dev-recorder/$(date +%Y-%m-%d).jsonl
     ```
2. **Isolate the failing layer by comparing `raw.wav` vs `processed.wav`:**
   - Check `rawRms` vs `processedRms` in `manifest.json` / `meta.json` — if `raw.wav` has clear speech that `processed.wav` attenuated, the bug is in `process_mic_pcm` (`crates/dictation-core/src/dsp.rs`, called from `crates/perception/src/audio.rs`).
   - Replay both WAVs deterministically through Whisper:
     ```bash
     cargo run -p perception --example replay_wav -- <bundle_dir>/raw.wav
     cargo run -p perception --example replay_wav -- <bundle_dir>/processed.wav
     ```
   - If Whisper transcribes accurately in `replay_wav` but `trace.json` shows missing/scrambled words in `typedText`, the bug is in `LiveDictationEngine` (`crates/dictation-core/src/engine.rs` / `crates/hud-devtools/src/live_dictation.rs`) or OS keystroke injection (`crates/perception/src/platform_window.rs`).
   - Inspect `logs.txt` for audio stream drops, IPC errors, or hotkey/window focus warnings.
3. **Fix structurally and lock in a generalizable regression test:**
   - Fix the underlying architectural/algorithmic cause (not a one-off phrase patch — see *Engineering Discipline* above), and add a unit test in `crates/dictation-core/src/dsp.rs` (DSP/noise gate), `crates/dictation-core/src/engine.rs` (diff/rollover), `crates/perception/src/audio.rs` (stream/VAD), or `crates/hud-devtools/tests/live_dictation_e2e.rs` covering both the failure class and negative guards before closing out the fix.

## Voice & Auto-Submit Feature Glossary & Code Map

> **Product Naming Rule:** Keep user-facing feature names **versionless** (e.g., **Smart Turn**, not "Smart Turn v3") so features can iterate cleanly without renaming UI or docs. Keep explicit version strings strictly for underlying model filenames, download URLs, and third-party license notices.

Use these canonical names when referencing or modifying hands-free submission features:

| Feature Name | Settings Key(s) | Primary Code Locations |
| --- | --- | --- |
| **Smart Auto-Submit** *(external AI/agent apps)* | `stt.dictationAutoSubmitEnabled`, `stt.dictationAutoSubmitMode` (`timed` = *"Slow ring + switch"*, `switchOnly` = *"Switch / keyword only"*), `stt.dictationAutoSubmitApps` | Policy & allowlist: `crates/dictation-core/src/auto_submit.rs`, `apps/desktop/src-tauri/src/adapters_ext.rs`<br>Turn detector & countdown timing: `crates/dictation-core/src/turn_detector.rs`<br>Runtime loop: `apps/desktop/src-tauri/src/dictation.rs`<br>UI settings & ring: `apps/desktop/src/settings/SettingsDrawer.tsx`, `apps/desktop/src/cards/HudCardItem.tsx` |
| **Switch-to-Submit** *(Accelerate on context switch / "Fire & Walk Away")* | `stt.autoSubmitAccelerateOnSwitch` | Transition handler (`LiveContextTransition::SwitchContext` + `SWITCH_GESTURE_GRACE_MS`): `apps/desktop/src-tauri/src/dictation.rs`<br>Orca targeted pane submit (`send_enter_to_orca_pane`, `recent_handles` cache, `--worktree` fallback): `crates/adapters/src/orca.rs`, `crates/adapters/src/lib.rs`<br>Cross-app background submit (`CGEventPostToPid`): `crates/perception/src/platform_window.rs`, `crates/perception/native/macos_native.m`<br>Click/focus polling & cache invalidation: `apps/desktop/src-tauri/src/background.rs` |
| **Smart Auto-Send** *(Ask HUD)* | `stt.askAutoSendEnabled`, `stt.autoSubmitAccelerateOnSwitch` | `apps/desktop/src-tauri/src/dictation.rs` (Ask countdown + switch acceleration) |
| **Focus-Armed Always-On Voice Type** | `stt.alwaysOnVoiceType`, `stt.alwaysOnVoiceScope`, `stt.alwaysOnIdleStandbySecs` | `apps/desktop/src-tauri/src/always_on_voice.rs` |

## Adding New Features & Settings (Conversational Settings Registry)

Whenever you add a new user-facing feature or `AppSettings` field, keep the main Ask HUD conversational settings assistant automatically in sync:

- **Search & Deep-Link Index:** Add a card entry in `apps/desktop/src/settings/settingsIndex.ts` (`SETTINGS_SEARCH_INDEX`) — `getAllSettingsCapabilities()` automatically makes every index entry discoverable, explainable, and deep-linkable in Ask HUD chat.
- **Chat-Editable Capability (or Explicit Exclusion):** Add a typed descriptor (with `settingsPath`, plain-English `symptoms`, and `risk` tier) to `SETTINGS_CAPABILITIES` in `apps/desktop/src/lib/settingsAssistant.ts` so users can update it via chat with preview & 1-click Undo — or add internal/runtime/sensitive paths to `NON_CHAT_SETTINGS_PATHS`.
- **Enforced by CI:** `ipc_contract_tests::app_settings_fields_are_accounted_for_in_settings_assistant_registry` fails automatically if any serialized `AppSettings` field is left unregistered, and `settingsAssistant.test.ts` guards `SETTINGS_SEARCH_INDEX` deep-link integrity.

## Cold First-Run Onboarding Testing (macOS Debug Sandbox)

Debug macOS bundles built via `./scripts/build-macos.sh` use a separate app name and bundle ID (**`Bugle Debug.app`** / `com.bugle.desktop.debug`) so their macOS TCC permissions and tray menu stay completely separate from release builds (`Bugle.app` / `com.bugle.desktop`) and `pnpm dev`.

Use `./scripts/test-cold-onboarding.sh` to run or reset a true cold first-run test (ungranted Microphone / Accessibility / Screen Recording permissions, no `settings.json`, no downloaded Whisper/LLM/VAD models, no enrolled voiceprint, and an empty `secrets.json` that skips Keychain migration) without touching your real `~/Library/Application Support/bugle` or `~/Library/Caches/bugle`:

- **Launch a fresh cold first-run** (builds `Bugle Debug.app` automatically if missing):
  - `pnpm onboarding:cold` (or `./scripts/test-cold-onboarding.sh`)
- **Rebuild the debug bundle, wipe sandbox + TCC, and relaunch:**
  - `./scripts/test-cold-onboarding.sh --rebuild`
- **Reset settings, voiceprint, and TCC while keeping models already downloaded in the sandbox:**
  - `./scripts/test-cold-onboarding.sh --keep-models`
- **Clear everything when done** (stops `Bugle Debug.app`, deletes `/tmp/bugle-cold-first-run` and its restart marker `/tmp/bugle-debug-sandbox-home`, and resets TCC for `com.bugle.desktop.debug`):
  - `pnpm onboarding:cold:clean` (or `./scripts/test-cold-onboarding.sh --clean`)
- Note: The active sandbox marker keeps `Bugle Debug.app` attached to `/tmp/bugle-cold-first-run` across macOS System Settings **"Quit & Reopen"** (after granting Screen Recording) and **Restart HUD**, so the Setup Checklist stays visible until completed or cleared with `--clean`.

## Open-Source Hygiene: Synthetic Test Data, Audio Fixtures & Licensing

This repository is public and open source. Agents MUST follow these rules automatically whenever writing tests, comments, docs, audio fixtures, or commits:

- **Synthetic test data ONLY — NEVER commit real personal, coworker, or workplace data (even in unit tests, comments, or repro regressions):**
  - When turning a real Dev Flight Recorder flag, Zoom/Meet accessibility dump, browser title, or agent terminal snippet into a unit test or doc comment, **always anonymize every real identifier first**.
  - **NEVER commit to git (in code, tests, comments, fixtures, or commit messages):**
    - Real people's names (coworkers, meeting participants, personal handles/profiles like `- Google Chrome - <real name>` or `@<real name>`). Use clearly fictional names (`Alice Chen`, `Bob Smith`, `Sam Taylor`, `Alex Rivera`, `Jordan Marie Taylor`, `@alex`).
    - Real employer/company names, internal tools/portals, internal repo paths, office/conference room codes (e.g. real floor/city rooms), or real Jira/Linear ticket IDs. Use synthetic placeholders (`Acme Learning`, `HQ-12-Cedar`, `ENG-335`, `scripts/ci_runner.py`).
    - Real local home paths (`/Users/<real-username>`), personal emails, private URLs, Slack/workspace IDs, or real API keys/tokens (use `/Users/dev`, `/Users/test`, `user@example.com`, and obvious dummy redaction strings like `sk-proj-abcdefghijklmnopqrstuvwxyz123456`).
- **Dev/test only — NEVER ship test fixtures in the app binary or installer:**
  - Test audio fixtures live strictly in test-only directories (`apps/desktop/src-tauri/tests/fixtures/` or `crates/*/tests/fixtures/`) and are loaded only inside `#[cfg(test)]` modules or integration tests (`tests/*.rs`).
  - **NEVER** add test fixtures to `apps/desktop/src-tauri/tauri.conf.json` (`bundle.resources`), **NEVER** embed them with `include_bytes!` / `include_str!` in production targets, and **NEVER** add test-only TTS/audio crates to `[dependencies]` (use `[dev-dependencies]` only).
- **Strict OSS audio & dataset provenance (NEVER commit restricted media):**
  - **NEVER commit to git:**
    - YouTube, podcast, broadcast, or music clips (third-party copyright).
    - Pre-rendered macOS `say` / Apple, Windows, or cloud-TTS recordings (OS/API EULAs do not grant redistribution rights for standalone voice recordings). Local on-the-fly `say` output must stay exclusively in the unversioned local cache (`~/Library/Caches/bugle/test-fixtures/synth/`).
    - Non-commercial (`CC BY-NC`), share-alike (`CC BY-SA`), or research-only datasets/TTS voices.
    - Personal user recordings from Dev Flight Recorder (`dev-recorder/clips/`, `flags/`) without explicit owner approval and CC0 release.
  - **Allowed in git (test fixtures only):**
    - **CC0 1.0** (public domain — e.g., Mozilla Common Voice, VoxPopuli, maintainer-donated CC0 clips).
    - **CC BY 4.0** (e.g., LibriSpeech, CSTR VCTK).
    - **Apache-2.0 / MIT / BSD** (e.g., Kokoro-82M Apache-2.0 speech, Piper TTS voices individually verified as CC0/MIT/CC-BY, and deterministic Rust DSP perturbations).
  - **Mandatory attribution:** Every committed audio file must be listed in `apps/desktop/src-tauri/tests/fixtures/README.md` with its exact source URL, license, and attribution; new third-party models/datasets must also be recorded in `THIRD_PARTY_NOTICES.md`.
- **Permissions & TCC hygiene:**
  - Never modify `apps/desktop/src-tauri/Entitlements.plist`, `tauri.conf.json` capabilities/permissions, or reset real-app TCC grants (`com.bugle.desktop`) without explicit user approval. Limit TCC resets strictly to the debug sandbox bundle (`com.bugle.desktop.debug` via `./scripts/test-cold-onboarding.sh`).

## Release Candidates & Last-Known-Good (LKG) Health

When the user asks **"is main healthy?"**, **"what's a good release candidate?"**, or **"roll back to the last known good commit"**, use the two-tier LKG + local telemetry workflow:

- **Automatic CI-green tags (`.github/workflows/ci.yml` → `mark-lkg`):**
  - Every `push` to `main` that passes all CI jobs (`frontend`, `docs`, `python-lora`, `rust-macos`, `rust-linux`, `rust-windows`, `security`) automatically stamps an immutable **`lkg/YYYY-MM-DD-<shortsha>`** tag and advances the rolling **`lkg-main`** tag strictly forward (never rewinding on delayed older runs, and never triggering `v*` release builds in `.github/workflows/release.yml`).
  - Quick rollback to the last CI-green commit: `git fetch --tags origin && git checkout lkg-main`.
- **Evaluate Release Candidates (`pnpm rc:check` / `scripts/check-rc.mjs`):**
  - Run `pnpm rc:check --fetch` (supports `--limit N`, `--min-utterances N`, `--baseline-days N`, `--json`) to score recent `main` commits by combining:
    1. **CI LKG tag** (`lkg/*` / `lkg-main`)
    2. **Local dogfooding soak** (`dev_utterances` logged on that `git_head` in `memory.db`)
    3. **Baseline-relative friction regression** (compares passive `auto_heavy_backspace` + `auto_missed_submit` rates against the user's own 30-day rolling baseline — flags `FRICTION_SPIKE` only at `>= max(10%, 2x baseline)` with `>= 15` utterances)
    4. **Manual flag veto** (blocks `RC_READY` if `dev_flags` has an explicit flag on that commit)
- **Promote a chosen RC to a signed release build (`.github/workflows/release.yml`):**
  - `pnpm release:bump <X.Y.Z-rc.1> && git commit -am "release: v<X.Y.Z-rc.1>" && git tag v<X.Y.Z-rc.1> && git push origin main --tags`
