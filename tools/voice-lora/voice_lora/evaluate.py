"""WER/CER evaluation and automated regression gate before promoting a personal LoRA."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import jiwer

from .dataset import (
    SPOKEN_FILLER_TOKENS,
    VoiceSample,
    load_audio_16k_mono,
    load_custom_manifest,
    trim_silence,
)

_PUNCT_RE = re.compile(r"[^\w\s']")
_WS_RE = re.compile(r"\s+")


def normalize_transcript(text: str, *, strip_fillers: bool = False) -> str:
    """Case- and punctuation-insensitive normalization for fair WER comparison."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    normalized = _WS_RE.sub(" ", cleaned).strip()
    if not strip_fillers or not normalized:
        return normalized
    return " ".join(tok for tok in normalized.split() if tok not in SPOKEN_FILLER_TOKENS)


def compute_wer_cer(
    references: Sequence[str],
    hypotheses: Sequence[str],
    *,
    strip_fillers: bool = False,
) -> tuple[float, float]:
    norm_refs = [normalize_transcript(r, strip_fillers=strip_fillers) for r in references]
    norm_hyps = [normalize_transcript(h, strip_fillers=strip_fillers) for h in hypotheses]
    pairs = [(r, h) for r, h in zip(norm_refs, norm_hyps) if r]
    if not pairs:
        return 0.0, 0.0
    r_list, h_list = zip(*pairs)
    wer = float(jiwer.wer(list(r_list), list(h_list)))
    cer = float(jiwer.cer(list(r_list), list(h_list)))
    return round(wer, 4), round(cer, 4)


@dataclass(frozen=True)
class GateDecision:
    promote: bool
    reason: str
    personal_base_wer: float
    personal_lora_wer: float
    personal_wer_delta: float
    canary_base_wer: float | None = None
    canary_lora_wer: float | None = None
    canary_wer_delta: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_promotion_gate(
    personal_base_wer: float,
    personal_lora_wer: float,
    canary_base_wer: float | None = None,
    canary_lora_wer: float | None = None,
    min_personal_improvement: float = 0.005,
    max_canary_regression: float = 0.015,
) -> GateDecision:
    """Decides whether a trained LoRA should replace the base model.

    Rules:
    1. Must not regress on the user's held-out clips, and must improve WER by at least
       `min_personal_improvement` (or keep a 0.0 WER spotless when base is already 0.0).
    2. When a general-English canary manifest is supplied, must not regress WER by more
       than `max_canary_regression` (default +1.5% absolute).
    """
    personal_delta = round(personal_lora_wer - personal_base_wer, 4)
    canary_delta = (
        round(canary_lora_wer - canary_base_wer, 4)
        if canary_base_wer is not None and canary_lora_wer is not None
        else None
    )

    if canary_delta is not None and canary_delta > max_canary_regression:
        return GateDecision(
            promote=False,
            reason=(
                f"Rejected: general-English canary WER regressed by +{canary_delta:.2%} "
                f"(max allowed +{max_canary_regression:.2%})."
            ),
            personal_base_wer=personal_base_wer,
            personal_lora_wer=personal_lora_wer,
            personal_wer_delta=personal_delta,
            canary_base_wer=canary_base_wer,
            canary_lora_wer=canary_lora_wer,
            canary_wer_delta=canary_delta,
        )

    improved_enough = (personal_base_wer - personal_lora_wer) >= min_personal_improvement
    if not improved_enough:
        return GateDecision(
            promote=False,
            reason=(
                f"Rejected: personal held-out WER changed by {personal_delta:+.2%} "
                f"({personal_base_wer:.2%} -> {personal_lora_wer:.2%}), below required "
                f"-{min_personal_improvement:.2%} improvement."
            ),
            personal_base_wer=personal_base_wer,
            personal_lora_wer=personal_lora_wer,
            personal_wer_delta=personal_delta,
            canary_base_wer=canary_base_wer,
            canary_lora_wer=canary_lora_wer,
            canary_wer_delta=canary_delta,
        )

    return GateDecision(
        promote=True,
        reason=(
            f"Approved: personal held-out WER improved {personal_base_wer:.2%} -> "
            f"{personal_lora_wer:.2%} ({personal_delta:+.2%})"
            + (
                f", canary delta {canary_delta:+.2%}."
                if canary_delta is not None
                else " (no canary manifest provided)."
            )
        ),
        personal_base_wer=personal_base_wer,
        personal_lora_wer=personal_lora_wer,
        personal_wer_delta=personal_delta,
        canary_base_wer=canary_base_wer,
        canary_lora_wer=canary_lora_wer,
        canary_wer_delta=canary_delta,
    )


def _select_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _transcribe_samples(
    model,
    processor,
    samples: Sequence[VoiceSample],
    device: str,
) -> list[str]:
    import torch

    model.eval()
    preds: list[str] = []
    with torch.no_grad():
        for sample in samples:
            pcm, sr = load_audio_16k_mono(sample.audio_path)
            pcm = trim_silence(pcm, sr)
            feats = processor.feature_extractor(
                pcm, sampling_rate=sr, return_tensors="pt"
            ).input_features.to(device)
            generated_ids = model.generate(input_features=feats, max_new_tokens=224)
            text = processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
            preds.append(text.strip())
    return preds


def run_evaluation(
    adapter_dir: Path,
    val_manifest: Path,
    base_model: str | None = None,
    canary_manifest: Path | None = None,
    report_path: Path | None = None,
) -> dict:
    """Runs base vs LoRA transcription on held-out clips and applies the promotion gate."""
    from peft import PeftConfig, PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    peft_cfg = PeftConfig.from_pretrained(str(adapter_dir))
    resolved_base = base_model or peft_cfg.base_model_name_or_path
    if not resolved_base:
        raise ValueError("Could not determine base_model from adapter config; pass --base-model.")

    val_samples = load_custom_manifest(val_manifest)
    if not val_samples:
        raise ValueError(f"Validation manifest is empty or unreadable: {val_manifest}")
    canary_samples = load_custom_manifest(canary_manifest) if canary_manifest else []

    device = _select_device()
    processor = WhisperProcessor.from_pretrained(resolved_base)
    base = WhisperForConditionalGeneration.from_pretrained(resolved_base).to(device)

    val_refs = [s.text for s in val_samples]
    base_val_preds = _transcribe_samples(base, processor, val_samples, device)
    personal_base_wer, personal_base_cer = compute_wer_cer(val_refs, base_val_preds)

    canary_refs = [s.text for s in canary_samples]
    canary_base_wer = canary_lora_wer = None
    if canary_samples:
        base_canary_preds = _transcribe_samples(base, processor, canary_samples, device)
        canary_base_wer, _ = compute_wer_cer(canary_refs, base_canary_preds)

    lora = PeftModel.from_pretrained(base, str(adapter_dir)).to(device)
    lora_val_preds = _transcribe_samples(lora, processor, val_samples, device)
    personal_lora_wer, personal_lora_cer = compute_wer_cer(val_refs, lora_val_preds)

    if canary_samples:
        lora_canary_preds = _transcribe_samples(lora, processor, canary_samples, device)
        canary_lora_wer, _ = compute_wer_cer(canary_refs, lora_canary_preds)

    gate = evaluate_promotion_gate(
        personal_base_wer=personal_base_wer,
        personal_lora_wer=personal_lora_wer,
        canary_base_wer=canary_base_wer,
        canary_lora_wer=canary_lora_wer,
    )

    examples = [
        {
            "clip_id": s.clip_id,
            "quality": s.quality,
            "reference": s.text,
            "base": b,
            "lora": l,
        }
        for s, b, l in zip(val_samples, base_val_preds, lora_val_preds)
    ]

    report = {
        "base_model": resolved_base,
        "adapter_dir": str(adapter_dir),
        "device": device,
        "val_clips": len(val_samples),
        "canary_clips": len(canary_samples),
        "personal_base_cer": personal_base_cer,
        "personal_lora_cer": personal_lora_cer,
        "gate": gate.to_dict(),
        "examples": examples,
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
