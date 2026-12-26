"""PEFT LoRA training loop for Whisper STT on Apple Silicon (MPS), CUDA, or CPU.

Supports automatic low-memory mode (bfloat16/float16 frozen base + fp32 LoRA +
activation checkpointing + batch_size=1/grad_accum=8), runtime OOM backoff, and
non-disruptive background yielding so Computer HUD stays responsive.
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Callable, Sequence

from .dataset import (
    VoiceSample,
    expand_weighted_samples,
    load_audio_16k_mono,
    split_train_val,
    summarize_samples,
    trim_silence,
    write_manifest,
)
from .resources import (
    MemoryProfile,
    apply_runtime_resource_limits,
    probe_system_resources,
    select_memory_profile,
)
from .tiering import LoraTrainingPlan, select_training_plan


class TrainingInterruptedError(RuntimeError):
    """Raised cleanly when background training yields because the app became active."""


def select_device(device_override: str | None = None) -> str:
    import torch

    if device_override and device_override != "auto":
        return device_override
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _resolve_torch_dtype(dtype_name: str, device: str):
    import torch

    if dtype_name == "bfloat16":
        if device == "cuda" and not torch.cuda.is_bf16_supported():
            return torch.float16
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    return torch.float32


def _enable_activation_checkpointing(base_model) -> None:
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()
    if hasattr(base_model, "activation_checkpointing_enable"):
        base_model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
    elif hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )


def _is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "mps backend out of memory" in msg
        or "cuda out of memory" in msg
        or "not enough memory" in msg
    )


def _clear_device_cache(device: str) -> None:
    gc.collect()
    try:
        import torch

        if device == "mps" and torch.backends.mps.is_available():
            torch.mps.synchronize()
            torch.mps.empty_cache()
        elif device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


def _prepare_batch(samples: Sequence[VoiceSample], processor, device: str, input_dtype):
    features = []
    label_ids = []
    for sample in samples:
        pcm, sr = load_audio_16k_mono(sample.audio_path)
        pcm = trim_silence(pcm, sr)
        mel = processor.feature_extractor(pcm, sampling_rate=sr).input_features[0]
        tokens = processor.tokenizer(sample.text).input_ids
        features.append({"input_features": mel})
        label_ids.append({"input_ids": tokens})

    batch = processor.feature_extractor.pad(features, return_tensors="pt")
    labels_batch = processor.tokenizer.pad(label_ids, return_tensors="pt")
    labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

    # Strip leading BOS token if the tokenizer inserted it (WhisperForConditionalGeneration shifts internally).
    bos = processor.tokenizer.bos_token_id
    if bos is not None and labels.shape[1] > 0 and (labels[:, 0] == bos).all().item():
        labels = labels[:, 1:]

    return batch["input_features"].to(device=device, dtype=input_dtype), labels.to(device=device)


def train_personal_lora(
    samples: Sequence[VoiceSample],
    output_dir: Path,
    requested_model: str | None = None,
    force: bool = False,
    batch_size: int | None = None,
    grad_accum_steps: int | None = None,
    val_ratio: float = 0.15,
    epochs_override: int | None = None,
    rank_override: int | None = None,
    memory_mode: str = "auto",
    background: bool = False,
    device_override: str | None = None,
    ignore_ram_gate: bool = False,
    should_abort: Callable[[], str | None] | None = None,
) -> dict:
    """Trains a personal Whisper LoRA adapter according to data-volume & memory policies."""
    summary = summarize_samples(samples)
    plan: LoraTrainingPlan = select_training_plan(
        summary, requested_model=requested_model, force=force
    )
    if not plan.trainable:
        raise RuntimeError(plan.reason)

    resources = probe_system_resources()
    # Select device after checking resources; set MPS watermark before initializing MPS.
    device = select_device(device_override)
    mem_profile: MemoryProfile = select_memory_profile(
        resources=resources,
        requested_model=plan.base_model,
        device=device,
        memory_mode=memory_mode,
        background=background,
        batch_size_override=batch_size,
        grad_accum_override=grad_accum_steps,
    )
    if not mem_profile.fits_in_memory and not ignore_ram_gate:
        raise MemoryError(
            f"Skipping training to avoid memory pressure: {mem_profile.reason}. "
            "Close heavy apps or pass --memory-mode low."
        )

    apply_runtime_resource_limits(mem_profile, background=background)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    output_dir.mkdir(parents=True, exist_ok=True)
    train_raw, val_samples = split_train_val(samples, val_ratio=val_ratio)
    train_weighted = expand_weighted_samples(train_raw, plan)
    if not train_weighted:
        raise RuntimeError("No training samples left after train/val split.")

    write_manifest(train_raw, output_dir / "train_manifest.jsonl")
    write_manifest(val_samples, output_dir / "val_manifest.jsonl")

    rank = rank_override if rank_override is not None else plan.lora_rank
    alpha = rank * 2 if rank_override is not None else plan.lora_alpha
    epochs = epochs_override if epochs_override is not None else plan.epochs
    active_batch_size = max(1, mem_profile.batch_size)
    active_grad_accum = max(1, mem_profile.grad_accum_steps)
    input_dtype = _resolve_torch_dtype(mem_profile.base_dtype, device)

    processor = WhisperProcessor.from_pretrained(mem_profile.effective_model)
    base_model = WhisperForConditionalGeneration.from_pretrained(
        mem_profile.effective_model,
        torch_dtype=input_dtype,
    )
    base_model.config.use_cache = False
    if mem_profile.gradient_checkpointing:
        _enable_activation_checkpointing(base_model)

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=plan.lora_dropout,
        target_modules=list(plan.target_modules),
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    # Keep trainable LoRA weights in fp32 for stable AdamW updates even with a half-precision base.
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)
    model = model.to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=plan.learning_rate,
        weight_decay=plan.weight_decay,
    )

    steps_per_epoch = max(1, math.ceil(len(train_weighted) / active_batch_size))
    total_opt_steps = max(1, math.ceil(steps_per_epoch / active_grad_accum) * epochs)
    warmup_steps = max(1, total_opt_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    adapter_dir = output_dir / "adapter"
    best_val_loss = float("inf")
    history: list[dict] = []
    oom_backoffs = 0

    try:
        for epoch in range(1, epochs + 1):
            while True:
                try:
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    running_loss = 0.0
                    batches_seen = 0

                    # Deterministic per-epoch permutation for reproducibility.
                    gen = torch.Generator().manual_seed(42 + epoch)
                    perm = torch.randperm(len(train_weighted), generator=gen).tolist()
                    ordered = [train_weighted[i] for i in perm]

                    for batch_idx, start in enumerate(
                        range(0, len(ordered), active_batch_size), start=1
                    ):
                        if should_abort is not None:
                            abort_reason = should_abort()
                            if abort_reason:
                                raise TrainingInterruptedError(abort_reason)

                        chunk = ordered[start : start + active_batch_size]
                        input_features, labels = _prepare_batch(
                            chunk, processor, device, input_dtype
                        )
                        out = model(input_features=input_features, labels=labels)
                        loss = out.loss.float() / float(active_grad_accum)
                        loss.backward()
                        running_loss += float(out.loss.detach().float().cpu().item())
                        batches_seen += 1
                        del input_features, labels, out, loss

                        if (
                            batch_idx % active_grad_accum == 0
                            or start + active_batch_size >= len(ordered)
                        ):
                            torch.nn.utils.clip_grad_norm_(
                                (p for p in model.parameters() if p.requires_grad), max_norm=1.0
                            )
                            optimizer.step()
                            scheduler.step()
                            optimizer.zero_grad(set_to_none=True)

                            if mem_profile.step_sleep_ms > 0:
                                if device == "mps" and torch.backends.mps.is_available():
                                    torch.mps.synchronize()
                                time.sleep(mem_profile.step_sleep_ms / 1000.0)

                    avg_train_loss = running_loss / max(1, batches_seen)
                    break
                except RuntimeError as exc:
                    if _is_oom_error(exc) and active_batch_size > 1:
                        optimizer.zero_grad(set_to_none=True)
                        _clear_device_cache(device)
                        active_batch_size = max(1, active_batch_size // 2)
                        active_grad_accum = min(32, active_grad_accum * 2)
                        oom_backoffs += 1
                        continue
                    raise

            val_loss = None
            if val_samples:
                model.eval()
                val_running = 0.0
                val_batches = 0
                with torch.no_grad():
                    for start in range(0, len(val_samples), active_batch_size):
                        if should_abort is not None:
                            abort_reason = should_abort()
                            if abort_reason:
                                raise TrainingInterruptedError(abort_reason)
                        chunk = val_samples[start : start + active_batch_size]
                        input_features, labels = _prepare_batch(
                            chunk, processor, device, input_dtype
                        )
                        out = model(input_features=input_features, labels=labels)
                        val_running += float(out.loss.detach().float().cpu().item())
                        val_batches += 1
                        del input_features, labels, out
                val_loss = val_running / max(1, val_batches)

            epoch_rec = {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 4),
                "val_loss": round(val_loss, 4) if val_loss is not None else None,
                "batch_size": active_batch_size,
                "grad_accum_steps": active_grad_accum,
            }
            history.append(epoch_rec)

            score_for_best = val_loss if val_loss is not None else avg_train_loss
            if score_for_best <= best_val_loss:
                best_val_loss = score_for_best
                model.save_pretrained(str(adapter_dir))
                processor.save_pretrained(str(adapter_dir))

            _clear_device_cache(device)
    finally:
        del model, base_model, optimizer, scheduler
        _clear_device_cache(device)

    meta = {
        "dataset": summary.to_dict(),
        "plan": plan.to_dict(),
        "resources": resources.to_dict(),
        "memory_profile": mem_profile.to_dict(),
        "overrides": {
            "epochs": epochs,
            "lora_rank": rank,
            "lora_alpha": alpha,
            "final_batch_size": active_batch_size,
            "final_grad_accum_steps": active_grad_accum,
            "oom_backoffs": oom_backoffs,
        },
        "device": device,
        "base_model_used": mem_profile.effective_model,
        "train_clips_raw": len(train_raw),
        "train_clips_weighted": len(train_weighted),
        "val_clips": len(val_samples),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
        "best_val_loss": round(best_val_loss, 4),
        "history": history,
        "adapter_dir": str(adapter_dir),
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return meta
