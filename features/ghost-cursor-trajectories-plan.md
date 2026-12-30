# Ghost Cursor & Clean Trajectories — Implementation Plan

- **Feature entry:** [`2026-12-27.md`](2026-12-27.md#ghost-cursor--explicit-computer-use-actions--clean-trajectories)
- **Status:** `in-progress` (PR 1 & PR 2 landed; PR 3 next)
- **Owner:** Andrew Huang

## 1. Goal & Strategic Wedge

Turn [`experiments/ghost-cursor/`](../experiments/ghost-cursor/) into a feature-flagged Bugle capability that delivers two outcomes together:

1. **Legible, real-time, safe computer-use UX:** Show explicit intent and visible cursor motion before Bugle (or a connected coding agent) interacts with a desktop UI control, with hardware-level human preemption, mid-flight voice steering, and zero hijacking of the physical mouse.
2. **Clean local trajectories for a Symbolic World Model (SWM):** Every action or human abort produces an aligned local transition tuple `(s_t, intent, a_t, s_{t+1} diff, outcome, correction?)` that consolidates into an **external, auditable, compressive Symbolic World Model** (per-app software maps, user risk/policy overrides, and compiled programmatic skills) rather than relying on sample-inefficient weight fine-tuning—lifting local/small models to high reliability and shifting routine actions from System 2 (LLM) to System 1 (deterministic skills).

> **Split with Agentic Coding Copilot:** Ghost Cursor owns the **sensorimotor loop** and **Software Map / UI micro-skills** layer; higher-level workspace/thread maps and triage priority rules live in [`Agentic Coding Copilot: Context Detection & Thread Triage`](2026-12-27.md#agentic-coding-copilot-context-detection--thread-triage) and compose on top of Ghost Cursor (`ui_guide`, `ui_act`).

### Architectural Non-Goals
- **No full-desktop cloud video streaming or persisted raw media by default:** Perception stays local, allowlist-scoped, and window-bounded; any frame/audio buffers stay strictly in volatile RAM rings while persisted logs default to redacted AX trees and text summaries.
- **No physical pointer hijacking:** Background actions use Accessibility (`AXPress`) and app adapters so the user keeps their physical mouse and focus while supervising actions peripherally.
- **AX & adapters primary, pixels secondary:** Use structured AX trees and app adapters as the primary grounding/execution substrate (deterministic, low-compute, and far more resistant to layout drift and on-screen prompt injection); treat optional window crops as secondary verification only.
- **No SFT/RL fine-tuning for volatile UI dynamics:** App layouts, user preferences, and workflows change constantly; keep learned UI/workflow knowledge outside model weights in inspectable symbolic files and skills.

---

## 2. Feature Gating & Settings UX

- **Default-off feature flag:** Add `ghostCursor: GhostCursorSettings` to `AppSettings` in `crates/shared-types/` with `enabled: false` by default.
  - When `enabled == false`, the sidecar never spawns, voice/MCP UI-action routes stay disabled, and trajectory capture is completely inert (zero background CPU/RAM cost).
- **Settings UI:** Create a self-contained `apps/desktop/src/settings/GhostCursorPanel.tsx` mounted inside **Agents & MCP** (or **Developer** during early beta) so we do not crowd the 10-tab `SettingsDrawer.tsx` immediately. It can move to its own top-level tab later cleanly.
- **Cursor speed / caution pacing:** Couple glide duration (`durationMs`) and pre-click anticipation hold (`anticipationMs`) under one user-facing pacing control so cautious users get both a slower approach and more reaction time to abort:
  - `cautious` — ~450 ms glide + ~750 ms anticipation hold
  - `balanced` *(default)* — ~220 ms glide + ~380 ms anticipation hold
  - `fast` — ~120 ms glide + ~150 ms anticipation hold
- **Preview-only (dry-run) & Guide mode:** Optional dry-run toggle in Settings, plus a first-class **Guide / Annotate** action (`ui_guide` — persistent bounding-box highlight, pointer, and callout pill without mutating state) so voice or MCP agents can visually direct attention (e.g., triaging which coding-agent pane needs input) with zero mutation risk.

---

## 3. Voice-First, MCP-Ready Architecture

Optimize initial UX for **voice commands first**, while keeping **MCP coding agents** first-class by routing both through one internal `UiActionRequest` contract and Action Orchestrator:

```text
Voice (prompt_routing.rs) ──┐
                            ├──▶ UiActionRequest ──▶ Action Orchestrator
MCP (agent-bus tools_api) ──┘      │                       ├── Privacy & Risk Gate
                                   │                       ├── Ghost Cursor Sidecar (NDJSON)
                                   │                       ├── Pre/Post State + AX Diff
                                   │                       └── TrajectoryRecorder (local FIFO)
```

Shared `UiActionRequest` fields:
- `source`: `Voice { utterance_id }` | `Mcp { agent_id }`
- `intent`: required plain-English description (shown in the Ghost Cursor pill and persisted to `episode.json`)
- `target_app`: optional explicit app/window target
- `steps`: bounded step list (1 step in Phase 1; up to 3 in Phase 2)
- `risk_mode`: `preview_only` | `standard` | `require_confirm`

### Dictation vs. UI Action Disambiguation (Never Guess Inside a Text Input)
- **Default stays typing:** When the cursor is inside an editable text field (e.g., Antigravity, Slack, editor prompt boxes), speech always goes to **Live Dictation** and types the prompt. Never infer a UI click action from bare spoken dictation (phrases like *"click the submit button"* or *"close that tab"* are common prompt text).
- **Wake word gate inside text inputs:** Triggering a spoken UI action while focused in a text box requires the explicit wake word prefix (e.g., *"Bugle, click run"* / *"Hey Bugle, ..."*), reusing the existing wake-word hot-pivot path.
- **Outside a text input:** When no editable text field is focused, spoken UI commands can route to the HUD / Ghost Cursor without a wake word.
- **Optional dedicated hotkey:** Support an optional separate action hotkey distinct from the normal talk-to-type hotkey (`⌥Space`) so dictation and UI actions never collide.
- **Agent-driven (MCP) option:** Users can keep strictly dictating prompts to an AI agent while the agent itself drives Ghost Cursor via MCP (`ui_guide`, `ui_preview`, `ui_act`) instead of speaking click commands.
- **Always cancellable before execution:** Every action shows the Ghost Cursor glide + anticipation hold before clicking; moving/clicking/typing in the target window or pressing `Esc` cancels it (with double-tap `Esc` as the global hard stop).
- **Risky actions always confirm:** Mutating/external controls (`Delete`, `Send`, `Merge`, `Deploy`, `Purchase`) pause for explicit confirmation before clicking.

---

## 4. Clean Trajectory Schema (v1)

Modeled on the local FIFO/retention pattern in `crates/hud-devtools/src/dev_recorder.rs`, stored locally under Bugle app data (never synced or uploaded):

```text
trajectories/<YYYY-MM-DD>/<episode-id>/
├── episode.json        # metadata, source, intent, steps, diffs, outcome
├── step-01-pre-ax.json # pruned interactive AX tree + focused element + normalized bounds
├── step-01-post-ax.json
├── step-01-pre.png     # optional window-cropped screenshot (omitted in AX-only mode)
└── step-01-post.png
```

### `episode.json` Core Fields
- **Identity & Provenance:** `schema_version`, `episode_id`, `ts`, `git_head`, `source` (`GhostCursorVoice` | `GhostCursorMcp` | `PassiveHuman`), `intent: Option<String>`, `app`, `window_title`, optional adapter context (`workspace` / `worktree` / `thread_id`).
- **Pre-State (`s_t`):** Window bounds, pruned interactive `AXControl` list (`role`, `label`, relative `bounds`, `enabled`), focused node, optional perceptual hash & crop filename.
- **Action (`a_t`):** Primitive (`ax_press` | `focus_window` | `type_text` | `press_key`), target AX node fingerprint, risk tier, pacing preset, anticipation duration.
- **Post-State (`s_{t+1}`):** Settled AX diff (`nodes_added`, `nodes_removed`, `focus_changed`, `title_changed`, `value_changed`), settle latency, optional post-crop & perceptual hash delta.
- **Outcome Enum:**
  - `confirmed_success` — expected AX/visual transition observed, no abort/undo in follow-up window
  - `no_op` — action dispatched, but AX tree and frame hash did not meaningfully change
  - `human_abort` — user triggered takeover during anticipation beat (high-signal negative label)
  - `human_correction` — user immediately undid (`Cmd+Z`) or clicked a different control shortly after
  - `target_missing` / `ax_error` — target control vanished, drifted, or rejected `AXPress`
- **Contrastive Correction Metadata (`correction: Option<TrajectoryCorrection>`, added in PR 3):**
  - `barge_in_text: Option<String>` — redacted interim/final spoken steering or abort reason (e.g., *"no, the other tab"*)
  - `followup_target: Option<TrajectoryAxControl>` — the AX control the user actually clicked within a short post-abort window (allowlisted apps only), giving the SWM *what should have happened instead* rather than a bare negative label.

### Active vs. Passive Capture Scope
- **PR 2 captures Ghost Cursor actions only** (highest intent/outcome signal, lowest privacy/perf cost).
- Keeping `source` and `intent: Option<String>` in the v1 schema allows adding opt-in **passive human dynamics capture** strictly on an explicit app allowlist later without migrating or discarding existing bundles.

---

## 5. Safety & Privacy Contract

### App & Surface Boundaries
- **Allowlist-first mode (recommended default):** Ghost Cursor actions and trajectory capture only run in explicitly enabled apps (e.g., Orca, VS Code, Terminal), with an explicit opt-in switch to expand beyond the allowlist.
- **Pre-capture Privacy Guard gate:** Reuse `crates/context-engine/src/privacy.rs` *before* reading AX trees or capturing crops. Blocked apps, password managers, incognito/private tabs, and Stealth exclusions abort immediately and write nothing.
- **Hard-blocked surfaces (non-overridable):** Permanently refuse actions on `AXSecureTextField` (password fields), macOS System Settings / TCC / Keychain / Touch ID / sudo prompts, and browser payment/checkout forms.

### Execution & Takeover Guards
- **Zero screenshot / VLM pollution:** All overlay panels keep `sharingType = .none` (`NSWindowSharingNone`), `ignoresMouseEvents = true`, and `.nonactivatingPanel`.
- **Instant human takeover (two-level abort):**
  - *Target-scoped yield (anticipation beat):* Cancel the pending action if the physical mouse enters/moves over the target window, clicks or types inside the target window, or receives single `Esc` while the target window is focused (avoiding false aborts while the user works normally in another app).
  - *Global hard stop:* **Double-tap `Esc`** (or the dedicated tray/global kill chord) immediately aborts any active chain, cancels pending actions, and hides/terminates the overlay from anywhere without colliding with normal single-`Esc` usage (Vim, modals, autocomplete).
- **Pre-fire drift check (TOCTOU guard):** Re-verify the target control's PID, role, label, and bounds immediately before calling `AXPress`; abort if focus shifted or a modal/toast appeared.
- **Explicit 4-tier risk policy:**
  - *Tier 0 (Inspect):* Highlight/preview only.
  - *Tier 1 (Reversible — tabs, toggles, run tests):* Auto-execute after pacing anticipation beat.
  - *Tier 2 (Mutating / External — Delete, Merge, Send, Submit, Deploy, Purchase):* Always pause for explicit confirmation (hotkey, HUD click, or spoken *"confirm"*).
  - *Tier 3 (Forbidden — auth/passwords/system security):* Hard-blocked.
- **Step budget, rate limits & kill switch:** Hard cap of 1 step in Phase 1 (max 3 in Phase 2), cooldown between MCP-initiated actions, and a global hotkey / tray kill switch that cancels active chains and terminates the sidecar.

### Trajectory Data Hygiene
- **AX-only capture option:** Setting to record structured AX trees and diffs without saving PNG crops.
- **Pre-storage scrubbing:** Strip or hash free-text values inside `AXTextField` / `AXTextArea` and run `crates/shared-types/src/redact.rs` before writing `episode.json` to disk.
- **Local retention & auditability:** Surface every executed/aborted action in **My Data** with configurable TTL, MB storage cap, deterministic filtering of noisy/interrupted episodes, and one-click wipe.

---

## 6. Milestone PR Roadmap

| Milestone | Branch | Status | Scope |
| --- | --- | --- | --- |
| **PR 0** | *(docs / `main`)* | `done` | Plan, v1 trajectory schema, and safety contract alignment (`features/`). |
| **PR 1** | `feat/ghost-cursor-sidecar` | `done` | Bidirectional NDJSON stdin/stdout protocol in `experiments/ghost-cursor/` (`list_controls`, `snapshot_ax`, `preview`, `act`, `abort`, `hide`); Rust sidecar manager + AX diffing + risky-control unit tests (`crates/shared-types`, `crates/perception`); `GhostCursorSettings` (`enabled: false` default) + `GhostCursorPanel.tsx` with pacing presets. |
| **PR 2** | `feat/trajectory-recorder` | `done` | Privacy-gated local `TrajectoryRecorder` (`crates/context-engine/src/trajectory_recorder.rs`) writing v1 episode bundles, pre-storage scrubbing, `ax_only: true` default, deterministic noise filtering, and `My Data` stats/audit/purge UI. |
| **PR 3** | `feat/ghost-cursor-voice-1step` | `next` | Phase 1 single-step Action Orchestrator (`apps/desktop/src-tauri/`): inline Privacy/risk gate -> pre-state -> preview + **OS event-tap preemption** -> TOCTOU re-check -> `AXPress` -> **event-driven AX settle watcher** (exit on stabilized diff instead of fixed sleep) -> log trajectory; Tier 2 timed countdown ring / voice confirmation; 1-step spoken UI command routing (`prompt_routing.rs`) with **mid-flight interim voice steering** (`"stop"`, `"wait"`, `"no, the second one"` from `dictation-core` without waiting for turn-end VAD), optional speculative glide-only pre-targeting, and optional `correction` (`barge_in_text`, `followup_target`) capture on aborts/corrections. |
| **PR 4** | `feat/ghost-cursor-mcp` | `planned` | Opt-in scoped MCP tools (`ui_inspect`, `ui_guide`, `ui_preview`, `ui_act`) in `crates/agent-bus/src/tools_api.rs` sharing the exact `UiActionRequest` orchestrator, inline hot-path safety gate, OS event-tap preemption, rate limits, and audit log; enrich `ui_inspect` with compressed SWM app-map annotations (known control transitions, settle latencies, `no_op` warnings, user-elevated risk tiers) once available so external agents skip exploratory loops. |
| **PR 5** | `feat/ghost-cursor-chains-swm` | `planned` | Phase 2 bounded 2–3 step chains + **3-layer local Symbolic World Model (`SwmStore`)** consolidated from `TrajectoryRecorder` bundles (and opt-in `PassiveHuman` allowlisted observation), auditable in `My Data`:<br>1. **Per-App Software Map** (`swm/apps/<app>.json`): control fingerprints → expected `GhostAxDiff`, median `settle_ms`, `no_op`/abort rates.<br>2. **User Policy & Risk Overrides** (`swm/policies.json`): auto-elevate Tier 2 confirmation and disambiguation rules from `human_abort` / `human_correction` + `correction` metadata.<br>3. **Compiled Programmatic Skills** (`swm/skills/<app>/<skill>.json`): deterministic AX/adapter recipes with explicit `pre_ax` predicates, `post_ax` diff assertions (verified via the continuous settle watcher), and `on_drift` escalation to System 2 (`embedded-llm` / configured LLM).<br>Includes offline eval harness over local trajectories measuring counterfactual `post-AX diff` / `no_op` prediction, multi-step `pass^k` consistency, and System-1 skill hit rate. |

---

## Open Questions for Review

- *(Resolved in PR 1–2)* Allowlist-first default (`allowlist_only: true`), AX-only trajectory default (`ax_only: true`), and `GhostCursorPanel.tsx` mounted in Settings.
1. **Sidecar packaging:** Keep the macOS Swift sidecar built alongside `scripts/build-macos.sh` (similar to `computer-hud-llm` in `crates/hud-llm-worker`) and gracefully report unsupported on Windows/Linux until native UIA/AT-SPI2 backends exist?
2. **SWM storage format:** Keep `swm/` as human-readable JSON files alongside `trajectories/` (easiest to audit/edit in `My Data` and diff) vs. SQLite tables in `memory.db`?
