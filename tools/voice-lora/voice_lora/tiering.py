"""Data-volume-gated LoRA adaptation policy.

Every user accumulates voice clips and flagged corrections at a different rate.
This module maps dataset volume + label-quality counts to a safe, regularized LoRA
profile so low-data users never suffer catastrophic forgetting on general English.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Iterable


class AdaptationTier(str, Enum):
    VOCAB_ONLY = "vocab_only"
    SMALL_CONSERVATIVE = "small_conservative"
    SMALL_STANDARD = "small_standard"
    FULL_PERSONAL = "full_personal"


@dataclass(frozen=True)
class DatasetSummary:
    total_clips: int
    gold_clips: int
    silver_clips: int
    pseudo_clips: int
    total_speech_secs: float

    @property
    def total_speech_mins(self) -> float:
        return self.total_speech_secs / 60.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["total_speech_mins"] = round(self.total_speech_mins, 2)
        return d


@dataclass(frozen=True)
class LoraTrainingPlan:
    tier: AdaptationTier
    trainable: bool
    reason: str
    base_model: str
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    target_modules: tuple[str, ...]
    epochs: int
    learning_rate: float
    weight_decay: float
    gold_weight: int
    silver_weight: int
    pseudo_weight: int
    supports_large_v3_turbo: bool

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tier"] = self.tier.value
        d["target_modules"] = list(self.target_modules)
        return d


def select_training_plan(
    summary: DatasetSummary,
    requested_model: str | None = None,
    force: bool = False,
) -> LoraTrainingPlan:
    """Chooses a safe LoRA profile based on dataset size and gold correction count."""
    total = summary.total_clips
    gold = summary.gold_clips
    mins = summary.total_speech_mins

    # Tier 3: Rich personal dataset -> full small.en + optional large-v3-turbo LoRA.
    if total >= 300 and mins >= 30.0 and gold >= 30:
        model = requested_model or "openai/whisper-small.en"
        is_turbo = "turbo" in model or "large" in model
        return LoraTrainingPlan(
            tier=AdaptationTier.FULL_PERSONAL,
            trainable=True,
            reason=(
                f"{total} usable clips ({mins:.1f} min, {gold} gold) meets Tier 3 "
                "threshold for full personal LoRA adaptation."
            ),
            base_model=model,
            lora_rank=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=("q_proj", "k_proj", "v_proj", "out_proj"),
            epochs=2 if is_turbo else 3,
            learning_rate=5e-5 if is_turbo else 1e-4,
            weight_decay=0.02,
            gold_weight=3,
            silver_weight=2,
            pseudo_weight=1,
            supports_large_v3_turbo=True,
        )

    # Tier 2: Moderate dataset -> standard small.en LoRA.
    if (total >= 150 and mins >= 15.0) or (gold >= 25 and total >= 100):
        model = requested_model or "openai/whisper-small.en"
        return LoraTrainingPlan(
            tier=AdaptationTier.SMALL_STANDARD,
            trainable=True,
            reason=(
                f"{total} usable clips ({mins:.1f} min, {gold} gold) meets Tier 2 "
                "threshold for standard small.en LoRA."
            ),
            base_model=model,
            lora_rank=8,
            lora_alpha=16,
            lora_dropout=0.08,
            target_modules=("q_proj", "k_proj", "v_proj", "out_proj"),
            epochs=3,
            learning_rate=1e-4,
            weight_decay=0.03,
            gold_weight=3,
            silver_weight=2,
            pseudo_weight=1,
            supports_large_v3_turbo=False,
        )

    # Tier 1: Early dataset -> tightly regularized small.en LoRA (r=4, q/v only).
    if total >= 50 or (gold >= 15 and total >= 30):
        model = requested_model or "openai/whisper-small.en"
        return LoraTrainingPlan(
            tier=AdaptationTier.SMALL_CONSERVATIVE,
            trainable=True,
            reason=(
                f"{total} usable clips ({mins:.1f} min, {gold} gold) meets Tier 1 "
                "threshold for conservative small.en LoRA (r=4, q_proj/v_proj)."
            ),
            base_model=model,
            lora_rank=4,
            lora_alpha=8,
            lora_dropout=0.10,
            target_modules=("q_proj", "v_proj"),
            epochs=2,
            learning_rate=8e-5,
            weight_decay=0.05,
            gold_weight=4,
            silver_weight=2,
            pseudo_weight=1,
            supports_large_v3_turbo=False,
        )

    # Tier 0: Too little data for safe weight updates unless user explicitly forces a dev run.
    need_clips = max(0, 50 - total)
    need_gold = max(0, 15 - gold)
    model = requested_model or "openai/whisper-small.en"
    if force and total >= 2:
        return LoraTrainingPlan(
            tier=AdaptationTier.SMALL_CONSERVATIVE,
            trainable=True,
            reason=(
                f"Forced dev run on {total} clips ({gold} gold) using ultra-conservative "
                "r=4 LoRA profile. Collect >=50 clips before promoting to daily use."
            ),
            base_model=model,
            lora_rank=4,
            lora_alpha=8,
            lora_dropout=0.12,
            target_modules=("q_proj", "v_proj"),
            epochs=2,
            learning_rate=5e-5,
            weight_decay=0.05,
            gold_weight=4,
            silver_weight=2,
            pseudo_weight=1,
            supports_large_v3_turbo=False,
        )

    return LoraTrainingPlan(
        tier=AdaptationTier.VOCAB_ONLY,
        trainable=False,
        reason=(
            f"Only {total} usable clips ({gold} gold, {mins:.1f} min). "
            f"Collect ~{need_clips} more accepted clips (or {need_gold} more gold edits "
            "with >=30 total clips) before training a LoRA; use learned-vocab + prompt "
            "biasing until then."
        ),
        base_model=model,
        lora_rank=0,
        lora_alpha=0,
        lora_dropout=0.0,
        target_modules=(),
        epochs=0,
        learning_rate=0.0,
        weight_decay=0.0,
        gold_weight=1,
        silver_weight=1,
        pseudo_weight=1,
        supports_large_v3_turbo=False,
    )


def summarize_qualities(qualities_and_secs: Iterable[tuple[str, float]]) -> DatasetSummary:
    total = gold = silver = pseudo = 0
    total_secs = 0.0
    for q, secs in qualities_and_secs:
        total += 1
        total_secs += max(0.0, float(secs))
        if q == "gold_user_edit":
            gold += 1
        elif q == "silver_llm_polish":
            silver += 1
        else:
            pseudo += 1
    return DatasetSummary(
        total_clips=total,
        gold_clips=gold,
        silver_clips=silver,
        pseudo_clips=pseudo,
        total_speech_secs=total_secs,
    )
