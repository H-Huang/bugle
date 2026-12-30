# Personal Voice LoRA (`tools/voice-lora`)

Standalone, data-gated personal LoRA adaptation toolkit for Bugle's local STT engines (**Parakeet TDT** `decoder_joint` INT8 ONNX overlay + **Whisper** `small.en` / `large-v3-turbo` GGML export), completely independent of the Rust/Tauri workspace.

It ingests local voice clips collected on-device, automatically chooses a safe LoRA configuration based on how much data a user has accumulated, trains in **low-memory mode** by default (Apple Silicon MPS, CUDA, or CPU), enforces an automated **WER regression gate**, and exports a merged `whisper.cpp` GGML `.bin` model ready to load via `stt.whisperModelPath`.

## Why data-gated tiers?

Every user accumulates voice data and flagged corrections at a different pace. Training a high-rank LoRA on 10 clips overfits and degrades general English. Instead, `voice-lora` combines **three label tiers** (`gold_user_edit`, `silver_llm_polish`, and high-confidence `pseudo_large_model` self-distillation from `large-v3-turbo` → `small.en`) and automatically scales training capacity:

| Tier | Readiness Threshold | Recommended Action |
|---|---|---|
| **Tier 0 (`vocab_only`)** | `< 50` usable clips and `< 15` gold edits | Do **not** train LoRA yet; rely on `learned-vocab.json` + prompt biasing. |
| **Tier 1 (`small_conservative`)** | `>= 50` usable clips (or `>= 15` gold + `>= 30` total) | Conservative `openai/whisper-small.en` LoRA (`r=4`, `alpha=8`, `q_proj`/`v_proj`, 2 epochs, Gold upweighted `4x`). |
| **Tier 2 (`small_standard`)** | `>= 150` usable clips and `>= 15` min speech (or `>= 25` gold + `>= 100` total) | Standard `openai/whisper-small.en` LoRA (`r=8`, `alpha=16`, `q/k/v/out_proj`, 3 epochs, Gold upweighted `3x`). |
| **Tier 3 (`full_personal`)** | `>= 300` usable clips and `>= 30` min speech and `>= 30` gold edits | Full `small.en` (`r=8`) **and** optional `openai/whisper-large-v3-turbo` LoRA (`r=8`, `alpha=16`, 2 epochs). |

## Low-Memory Mode & Non-Disruptive Background Training

Low-memory mode is **enabled by default** (`--memory-mode low`):
- **Frozen `bfloat16` base + `fp32` LoRA weights + activation checkpointing** + `batch_size=1` / `grad_accum=8` (~1.6 GB peak for `small.en`, ~4.2 GB for `large-v3-turbo`).
- **Pre-flight RAM guard & auto-downgrade**: probes reclaimable RAM before importing PyTorch; automatically downgrades `large-v3-turbo` → `small.en` on constrained machines or skips cleanly if free RAM is below safety headroom.
- **Runtime OOM backoff**: automatically halves `batch_size` and doubles `grad_accum_steps` on OOM instead of crashing.
- **Non-disruptive background worker** (`voice-lora background`):
  - Runs at lowest CPU/IO priority (`nice 19`, `ProcessType=Background`, capped MPS memory fraction `0.45`, 60 ms inter-step GPU yields).
  - Requires AC power, user idle time (`--min-idle-secs`), quiet Bugle dictation files (`--min-quiet-hud-secs`), and a minimum new-clip delta (`+25` total or `+5` gold) before starting.
  - **Live dictation yield**: checks between batches if Bugle recorded new dictation (or unplugged AC power) and immediately aborts and frees GPU/RAM so dictation is never disrupted.
  - **Zero resident daemon**: when scheduled via macOS `launchd`, it wakes periodically, checks conditions in ~30 ms, and exits immediately if nothing needs training.

## Quickstart (using `uv`)

```bash
cd tools/voice-lora
uv sync --extra dev --extra parakeet

# Parakeet TDT (primary English LoRA pipeline)
uv run voice-lora parakeet inspect --include-dev-recorder
uv run voice-lora parakeet audit --include-dev-recorder
uv run voice-lora parakeet train --include-dev-recorder
uv run voice-lora parakeet eval --include-dev-recorder

# Whisper LoRA (multilingual / Whisper backend)
# 1. Inspect your local Bugle dataset, host RAM, & recommended tier
uv run voice-lora inspect
uv run voice-lora inspect --include-dev-recorder

# 2. Dry-run background readiness checks (RAM, AC power, idle time, clip delta)
uv run voice-lora background check --include-dev-recorder

# 3. Run one low-memory background cycle (train -> WER gate -> atomic GGML export)
uv run voice-lora background run

# 4. Optional: install macOS LaunchAgent (checks every 2 hours, nice 19, background QoS)
uv run voice-lora background install-schedule
uv run voice-lora background status
uv run voice-lora background uninstall-schedule

# Or run individual Whisper stages manually:
uv run voice-lora train --output-dir runs/my-small-en --memory-mode low --include-dev-recorder
uv run voice-lora eval --adapter-dir runs/my-small-en/adapter --val-manifest runs/my-small-en/val_manifest.jsonl
uv run voice-lora export --adapter-dir runs/my-small-en/adapter --output runs/my-small-en/ggml-small.en-personal.bin
```

> **Tip:** Point `stt.whisperModelPath` to the promoted `.bin` file (`~/Library/Caches/bugle/voice-lora/models/ggml-personal-whisper.bin`). If you have `whisper-quantize` on `PATH`, pass `--quantize q5_1` to shrink the f16 `.bin` (~488 MB) down to ~181 MB.

## Running tests

```bash
cd tools/voice-lora
uv run pytest
```
