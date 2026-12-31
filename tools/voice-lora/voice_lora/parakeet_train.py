"""Cross-platform Stage 2 trainer for Parakeet TDT `decoder_joint` LoRA + KL-divergence anchor.

Works identically on:
- macOS (Apple Silicon & Intel, CPU or optional MPS)
- Windows (NVIDIA CUDA or CPU-only)
- Linux (NVIDIA CUDA or CPU-only)

Architecture:
1. Precomputes frozen FastConformer encoder features `[1, 1024, T]` once per clip using the
   existing local `encoder-model.int8.onnx` (cached on disk by audio fingerprint).
2. Dequantizes the tiny 9.3 MB `decoder_joint-model.int8.onnx` (~8.9M params) into FP32 PyTorch
   and attaches low-rank LoRA adapters (`~37K-147K` trainable params) to `joint_enc`, `joint_pred`,
   and `joint_out` vocab rows `0..1025` (keeping the 5 TDT duration rows strictly frozen).
3. Optimizes `L = w_quality * L_tdt + kl_beta * KL(p_base || p_adapted)` with zero extra RAM
   overhead for `p_base` (computed on-the-fly with LoRA temporarily toggled off).
4. Merges LoRA into FP32 weights, patches `decoder_joint-model.int8.onnx` in-place via per-column
   INT8 quantization, and runs a real ONNX Runtime held-out WER promotion gate before installing
   `decoder_joint-personal.int8.onnx`.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .dataset import (
    SPOKEN_FILLER_TOKENS,
    VoiceSample,
    collect_samples,
    load_audio_16k_mono,
    split_train_val,
    summarize_samples,
    trim_silence,
    write_manifest,
)
from .parakeet_mel import ParakeetVocab
from .parakeet_onnx import (
    PARAKEET_DECODER_FILENAME,
    PARAKEET_ENCODER_FILENAME,
    PARAKEET_PERSONAL_DECODER_FILENAME,
    PARAKEET_VOCAB_FILENAME,
    audio_cache_key,
    create_ort_cpu_session,
    default_parakeet_model_dir,
    export_decoder_joint_to_onnx,
    greedy_tdt_decode_onnx,
    load_cached_encoder_features,
    load_decoder_joint_from_onnx,
    precompute_encoder_features,
)
def _apply_low_priority() -> None:
    """Cross-platform background CPU priority lowering (POSIX `nice`, Windows best-effort)."""
    if hasattr(os, "nice"):
        try:
            os.nice(10)
        except OSError:
            pass

def emit_progress_jsonl(
    enabled: bool,
    *,
    kind: str,
    percent: int,
    phase: str,
    message: str,
    step: int | None = None,
    total: int | None = None,
) -> None:
    """Writes a single flushed JSON progress line to stderr for live desktop UI progress bars."""
    if not enabled:
        return
    payload: dict[str, Any] = {
        "event": "progress",
        "kind": kind,
        "percent": max(0, min(100, int(percent))),
        "phase": phase,
        "message": message,
    }
    if step is not None:
        payload["step"] = int(step)
    if total is not None:
        payload["total"] = int(total)
    sys.stderr.write(json.dumps(payload) + "\n")
    sys.stderr.flush()


def discover_builtin_oss_canary_samples(fixtures_dir: Path | None = None) -> list[VoiceSample]:
    """Discovers committed OSS general-English audio fixtures (LibriSpeech + Kokoro Apache-2.0)
    to serve as a zero-download catastrophic-forgetting canary suite."""
    candidates: list[Path] = []
    if fixtures_dir is not None:
        candidates.append(Path(fixtures_dir))
    else:
        cur = Path(__file__).resolve().parent
        for _ in range(6):
            cand = cur / "apps" / "desktop" / "src-tauri" / "tests" / "fixtures"
            if cand.is_dir():
                candidates.append(cand)
                break
            cur = cur.parent

    samples: list[VoiceSample] = []
    for root in candidates:
        if not root.is_dir():
            continue
        for wav in sorted(root.glob("librispeech_*.wav")):
            txt = wav.with_suffix(".txt")
            if not txt.is_file():
                continue
            ref = txt.read_text(encoding="utf-8").strip()
            if not ref:
                continue
            samples.append(
                VoiceSample(
                    clip_id=f"canary-{wav.stem}",
                    audio_path=str(wav),
                    text=ref,
                    quality="gold_user_edit",
                    duration_secs=10.0,
                    source="oss_canary",
                )
            )

        voices_manifest = root / "voices" / "manifest.json"
        if voices_manifest.is_file():
            try:
                entries = json.loads(voices_manifest.read_text(encoding="utf-8"))
            except Exception:
                entries = []
            if isinstance(entries, list):
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    fname = str(entry.get("file") or "").strip()
                    ref = str(entry.get("text") or "").strip()
                    cid = str(entry.get("id") or fname)
                    if not fname or not ref:
                        continue
                    wav = voices_manifest.parent / fname
                    if not wav.is_file():
                        continue
                    samples.append(
                        VoiceSample(
                            clip_id=f"canary-{cid}",
                            audio_path=str(wav),
                            text=ref,
                            quality="gold_user_edit",
                            duration_secs=float(entry.get("duration_secs") or 4.0),
                            source="oss_canary",
                        )
                    )
        if samples:
            break
    return samples


MIN_PARAKEET_LORA_CLIPS = 15
MIN_PARAKEET_LORA_GOLD = 3


@dataclass(frozen=True)
class ParakeetTrainConfig:
    output_dir: Path
    model_dir: Path | None = None
    device: str = "auto"  # "auto" | "cpu" | "cuda" | "mps"
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    epochs: int = 6
    learning_rate: float = 1.5e-3
    weight_decay: float = 0.01
    grad_accum: int = 4
    max_grad_norm: float = 1.0
    kl_beta: float = 0.35
    kl_temperature: float = 1.0
    gold_weight: float = 2.5
    silver_weight: float = 1.5
    replay_weight: float = 1.0
    freeze_duration_head: bool = True
    val_ratio: float = 0.15
    min_wer_improvement: float = 0.005
    max_canary_regression: float = 0.01
    seed: int = 42
    background: bool = False
    force: bool = False
    promote: bool = False
    enc_threads: int = 4
    progress_jsonl: bool = False
    work_dir: Path | None = None
    filter_quarantined: bool = True
    filler_invariant_gate: bool = True
    cache_dir: Path | None = None


@dataclass(frozen=True)
class ParakeetEvalReport:
    sample_count: int
    base_wer: float
    personal_wer: float
    wer_delta: float  # negative = improvement
    canary_count: int = 0
    canary_base_wer: float | None = None
    canary_personal_wer: float | None = None
    canary_wer_delta: float | None = None
    promoted: bool = False
    promotion_reason: str = ""
    examples: list[dict[str, str]] | None = None
    filler_invariant: bool = True
    raw_base_wer: float | None = None
    raw_personal_wer: float | None = None
    raw_wer_delta: float | None = None
    gold_count: int = 0
    gold_base_wer: float | None = None
    gold_personal_wer: float | None = None
    gold_wer_delta: float | None = None


def _normalize_wer_text(text: str, *, strip_fillers: bool = False) -> str:
    """Case- and punctuation-normalized text for fair WER evaluation.

    When `strip_fillers=True`, removes standalone spoken hesitation tokens (`SPOKEN_FILLER_TOKENS`)
    that Bugle's deterministic text pipeline already strips, using exact token matching so words
    containing filler substrings (e.g. "umbrella", "summary", "hub") are untouched.
    """
    out = []
    for ch in text.lower():
        if ch.isalnum() or ch == "'" or ch.isspace():
            out.append(ch)
        else:
            out.append(" ")
    tokens = "".join(out).split()
    if strip_fillers:
        tokens = [tok for tok in tokens if tok not in SPOKEN_FILLER_TOKENS]
    return " ".join(tokens)


def compute_wer_pair(
    references: Sequence[str],
    hypotheses: Sequence[str],
    *,
    strip_fillers: bool = False,
) -> float:
    """Computes corpus Word Error Rate (`jiwer` if installed, else exact pure-Python DP)."""
    refs = [_normalize_wer_text(r, strip_fillers=strip_fillers) for r in references]
    hyps = [_normalize_wer_text(h, strip_fillers=strip_fillers) for h in hypotheses]
    paired = [(r, h) for r, h in zip(refs, hyps) if r]
    if not paired:
        return 0.0
    try:
        from jiwer import wer as jiwer_wer

        return float(jiwer_wer([r for r, _ in paired], [h for _, h in paired]))
    except Exception:
        total_words = 0
        total_edits = 0
        for r, h in paired:
            rw, hw = r.split(), h.split()
            total_words += len(rw)
            total_edits += _word_edit_distance(rw, hw)
        return float(total_edits) / float(max(1, total_words))


def _word_edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    m, n = len(a), len(b)
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[n]


def check_promotion_gate(
    val_base_wer: float,
    val_personal_wer: float,
    canary_base_wer: float | None = None,
    canary_personal_wer: float | None = None,
    min_wer_improvement: float = 0.005,
    max_canary_regression: float = 0.01,
    val_sample_count: int | None = None,
) -> tuple[bool, str]:
    """Determines whether a personalized Parakeet decoder passes the anti-regression gate."""
    if val_sample_count is not None and val_sample_count <= 0:
        return (
            False,
            "no held-out validation clips available for promotion gate",
        )
    improvement = val_base_wer - val_personal_wer
    if improvement < min_wer_improvement:
        return (
            False,
            f"val WER improvement {improvement:+.4f} < required {min_wer_improvement:+.4f} "
            f"(base={val_base_wer:.4f}, personal={val_personal_wer:.4f})",
        )
    if canary_base_wer is not None and canary_personal_wer is not None:
        canary_reg = canary_personal_wer - canary_base_wer
        if canary_reg > max_canary_regression:
            return (
                False,
                f"canary WER regressed by {canary_reg:+.4f} > limit {max_canary_regression:+.4f} "
                f"(base={canary_base_wer:.4f}, personal={canary_personal_wer:.4f})",
            )
    return (
        True,
        f"val WER improved {val_base_wer:.4f} -> {val_personal_wer:.4f} ({improvement:+.4f})",
    )


def _sample_loss_weight(quality: str, cfg: ParakeetTrainConfig) -> float:
    if quality == "gold_user_edit":
        return cfg.gold_weight
    if quality == "silver_llm_polish":
        return cfg.silver_weight
    return cfg.replay_weight


def _resolve_parakeet_assets(model_dir: Path | None) -> tuple[Path, Path, Path, Path]:
    mdir = Path(model_dir) if model_dir is not None else default_parakeet_model_dir()
    enc = mdir / PARAKEET_ENCODER_FILENAME
    dec = mdir / PARAKEET_DECODER_FILENAME
    vocab = mdir / PARAKEET_VOCAB_FILENAME
    for req in (enc, dec, vocab):
        if not req.is_file():
            raise FileNotFoundError(
                f"Parakeet asset missing: {req}. Download Parakeet TDT in Bugle Settings -> Voice first."
            )
    return mdir, enc, dec, vocab


def _prepare_encoded_items(
    samples: Sequence[VoiceSample],
    encoder_sess: Any,
    vocab: ParakeetVocab,
    cache_dir: Path,
    background: bool = False,
    encoder_path: Path | None = None,
    on_step: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    total = len(samples)
    for idx, sample in enumerate(samples, start=1):
        target_ids = vocab.encode(sample.text)
        if not target_ids:
            if on_step is not None:
                on_step(idx, total)
            continue
        p = Path(sample.audio_path)
        if not p.is_file():
            if on_step is not None:
                on_step(idx, total)
            continue
        cache_file = cache_dir / f"{audio_cache_key(p, trim=True, encoder_path=encoder_path)}.npy"
        feats = load_cached_encoder_features(cache_file)
        if feats is None:
            audio, _ = load_audio_16k_mono(p)
            audio = trim_silence(audio)
            if audio.size < 1600:  # < 0.1s
                if on_step is not None:
                    on_step(idx, total)
                continue
            feats = precompute_encoder_features(encoder_sess, audio, cache_file)
        if feats.shape[2] == 0:
            if on_step is not None:
                on_step(idx, total)
            continue
        items.append(
            {
                "sample": sample,
                "features": feats,  # [1, 1024, T]
                "target_ids": target_ids,
            }
        )
        if on_step is not None:
            on_step(idx, total)
        if background:
            time.sleep(0.01)
    return items


def filter_quarantined_encoded_items(
    items: Sequence[dict[str, Any]],
    base_decoder_onnx: str | Path | None,
    vocab: ParakeetVocab | None,
    *,
    intra_threads: int = 4,
    decode_fn: Callable[[dict[str, Any]], str] | None = None,
    on_step: Callable[[int, int], None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filters ASR-misaligned/truncated clips using `audit.diagnose_alignment` on encoded features.

    Reuses already-computed FastConformer features (`item["features"]`) so filtering takes only a
    few seconds with zero duplicate encoder runs. Clean and `needs_review` clips are kept; clips
    with hard quarantine reasons (truncation, empty decode, extra audio, high-WER pseudo mismatch)
    are excluded before train/val splitting.
    """
    from .audit import diagnose_alignment

    if decode_fn is None:
        if base_decoder_onnx is None or vocab is None:
            raise ValueError("base_decoder_onnx and vocab are required when decode_fn is None")
        base_sess = create_ort_cpu_session(base_decoder_onnx, intra_threads=intra_threads)

        def _ort_decode(it: dict[str, Any]) -> str:
            return greedy_tdt_decode_onnx(base_sess, it["features"], vocab)

        decoder = _ort_decode
    else:
        decoder = decode_fn

    kept: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    total = len(items)
    for idx, item in enumerate(items, start=1):
        sample: VoiceSample = item["sample"]
        base_hyp = decoder(item)
        reasons, _warnings, wer_val, _cer_val = diagnose_alignment(
            sample.text, base_hyp, sample.quality
        )
        if reasons:
            quarantined.append(
                {
                    "clip_id": sample.clip_id,
                    "quality": sample.quality,
                    "source": sample.source,
                    "reasons": list(reasons),
                    "wer": round(float(wer_val), 4),
                    "ref": sample.text,
                    "base_hyp": base_hyp,
                }
            )
        else:
            kept.append(item)
        if on_step is not None:
            on_step(idx, total)
    return kept, quarantined


def evaluate_parakeet_decoder(
    base_decoder_onnx: str | Path,
    personal_decoder_onnx: str | Path,
    val_items: Sequence[dict[str, Any]],
    vocab: ParakeetVocab,
    canary_items: Sequence[dict[str, Any]] = (),
    min_wer_improvement: float = 0.005,
    max_canary_regression: float = 0.01,
    intra_threads: int = 4,
    filler_invariant: bool = True,
) -> ParakeetEvalReport:
    """Evaluates stock vs. personalized `decoder_joint` ONNX models via real ONNX Runtime."""
    base_sess = create_ort_cpu_session(base_decoder_onnx, intra_threads=intra_threads)
    pers_sess = create_ort_cpu_session(personal_decoder_onnx, intra_threads=intra_threads)

    refs: list[str] = []
    base_hyps: list[str] = []
    pers_hyps: list[str] = []
    gold_refs: list[str] = []
    gold_base_hyps: list[str] = []
    gold_pers_hyps: list[str] = []
    examples: list[dict[str, str]] = []

    for item in val_items:
        sample: VoiceSample = item["sample"]
        ref = sample.text
        feats = item["features"]
        bh = greedy_tdt_decode_onnx(base_sess, feats, vocab)
        ph = greedy_tdt_decode_onnx(pers_sess, feats, vocab)
        refs.append(ref)
        base_hyps.append(bh)
        pers_hyps.append(ph)
        if sample.quality == "gold_user_edit":
            gold_refs.append(ref)
            gold_base_hyps.append(bh)
            gold_pers_hyps.append(ph)
        changed = _normalize_wer_text(bh, strip_fillers=filler_invariant) != _normalize_wer_text(
            ph, strip_fillers=filler_invariant
        )
        if len(examples) < 12 and (changed or len(examples) < 3):
            examples.append({"quality": sample.quality, "ref": ref, "base": bh, "personal": ph})

    raw_base_wer = compute_wer_pair(refs, base_hyps, strip_fillers=False)
    raw_pers_wer = compute_wer_pair(refs, pers_hyps, strip_fillers=False)
    val_base_wer = (
        compute_wer_pair(refs, base_hyps, strip_fillers=True) if filler_invariant else raw_base_wer
    )
    val_pers_wer = (
        compute_wer_pair(refs, pers_hyps, strip_fillers=True) if filler_invariant else raw_pers_wer
    )

    gold_base_wer: float | None = None
    gold_pers_wer: float | None = None
    gold_delta: float | None = None
    if gold_refs:
        gold_base_wer = compute_wer_pair(
            gold_refs, gold_base_hyps, strip_fillers=filler_invariant
        )
        gold_pers_wer = compute_wer_pair(
            gold_refs, gold_pers_hyps, strip_fillers=filler_invariant
        )
        gold_delta = gold_pers_wer - gold_base_wer

    canary_base_wer: float | None = None
    canary_pers_wer: float | None = None
    canary_delta: float | None = None
    if canary_items:
        c_refs, c_base, c_pers = [], [], []
        for item in canary_items:
            c_refs.append(item["sample"].text)
            c_base.append(greedy_tdt_decode_onnx(base_sess, item["features"], vocab))
            c_pers.append(greedy_tdt_decode_onnx(pers_sess, item["features"], vocab))
        canary_base_wer = compute_wer_pair(c_refs, c_base, strip_fillers=filler_invariant)
        canary_pers_wer = compute_wer_pair(c_refs, c_pers, strip_fillers=filler_invariant)
        canary_delta = canary_pers_wer - canary_base_wer

    ok, reason = check_promotion_gate(
        val_base_wer=val_base_wer,
        val_personal_wer=val_pers_wer,
        canary_base_wer=canary_base_wer,
        canary_personal_wer=canary_pers_wer,
        min_wer_improvement=min_wer_improvement,
        max_canary_regression=max_canary_regression,
        val_sample_count=len(val_items),
    )
    return ParakeetEvalReport(
        sample_count=len(val_items),
        base_wer=val_base_wer,
        personal_wer=val_pers_wer,
        wer_delta=val_pers_wer - val_base_wer,
        canary_count=len(canary_items),
        canary_base_wer=canary_base_wer,
        canary_personal_wer=canary_pers_wer,
        canary_wer_delta=canary_delta,
        promoted=ok,
        promotion_reason=reason,
        examples=examples,
        filler_invariant=filler_invariant,
        raw_base_wer=raw_base_wer,
        raw_personal_wer=raw_pers_wer,
        raw_wer_delta=raw_pers_wer - raw_base_wer,
        gold_count=len(gold_refs),
        gold_base_wer=gold_base_wer,
        gold_personal_wer=gold_pers_wer,
        gold_wer_delta=gold_delta,
    )


def promote_personal_decoder_onnx(
    exported_onnx: str | Path,
    model_dir: Path | None = None,
) -> Path:
    """Atomically installs `decoder_joint-personal.int8.onnx` alongside stock
    `decoder_joint-model.int8.onnx` (leaving the stock decoder completely untouched)."""
    mdir = Path(model_dir) if model_dir is not None else default_parakeet_model_dir()
    dest = mdir / PARAKEET_PERSONAL_DECODER_FILENAME
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".onnx.tmp")
    shutil.copy2(str(exported_onnx), str(tmp))
    os.replace(tmp, dest)
    return dest


def revert_personal_decoder_onnx(model_dir: Path | None = None) -> bool:
    """Removes `decoder_joint-personal.int8.onnx` so Bugle reverts to stock Parakeet."""
    mdir = Path(model_dir) if model_dir is not None else default_parakeet_model_dir()
    dest = mdir / PARAKEET_PERSONAL_DECODER_FILENAME
    if dest.is_file():
        dest.unlink()
        return True
    return False


def inspect_parakeet_readiness(
    samples: Sequence[VoiceSample],
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Summarizes dataset readiness and Parakeet asset status without touching PyTorch."""
    summary = summarize_samples(samples)
    mdir = Path(model_dir) if model_dir is not None else default_parakeet_model_dir()
    assets_ready = all(
        (mdir / fn).is_file()
        for fn in (PARAKEET_ENCODER_FILENAME, PARAKEET_DECODER_FILENAME, PARAKEET_VOCAB_FILENAME)
    )
    personal_active = (mdir / PARAKEET_PERSONAL_DECODER_FILENAME).is_file()
    trainable = (
        assets_ready
        and summary.total_clips >= MIN_PARAKEET_LORA_CLIPS
        and summary.gold_clips >= MIN_PARAKEET_LORA_GOLD
    )
    if not assets_ready:
        reason = f"Parakeet TDT ONNX model not downloaded in {mdir}"
    elif summary.total_clips < MIN_PARAKEET_LORA_CLIPS:
        reason = (
            f"Need at least {MIN_PARAKEET_LORA_CLIPS} clips "
            f"(have {summary.total_clips}; use --force for dev runs)"
        )
    elif summary.gold_clips < MIN_PARAKEET_LORA_GOLD:
        reason = (
            f"Need at least {MIN_PARAKEET_LORA_GOLD} gold user-corrected clips "
            f"(have {summary.gold_clips}; use --force for dev runs)"
        )
    else:
        reason = (
            f"Ready for Stage 2 decoder_joint LoRA ({summary.total_clips} clips, "
            f"{summary.gold_clips} gold, {summary.total_speech_mins:.1f} min)"
        )
    return {
        "model_dir": str(mdir),
        "assets_ready": assets_ready,
        "personal_decoder_installed": personal_active,
        "personal_decoder_path": str(mdir / PARAKEET_PERSONAL_DECODER_FILENAME),
        "trainable": trainable,
        "reason": reason,
        "summary": asdict(summary),
    }


def _disjoint_train_val_split(
    samples: Sequence[VoiceSample],
    val_ratio: float,
    seed: str,
) -> tuple[list[VoiceSample], list[VoiceSample]]:
    """Splits samples into strictly disjoint `(train_samples, val_samples)`.

    When `split_train_val` produces an empty validation split on a tiny dataset (`>= 2` clips),
    pops one held-out clip out of `train_samples` instead of duplicating it into both splits.
    """
    train_samples, val_samples = split_train_val(samples, val_ratio=val_ratio, seed=seed)
    train_list = list(train_samples)
    val_list = list(val_samples)
    if not val_list and len(train_list) >= 2:
        val_list = [train_list.pop()]
    return train_list, val_list


def train_parakeet_decoder_lora(
    samples: Sequence[VoiceSample],
    cfg: ParakeetTrainConfig,
    canary_samples: Sequence[VoiceSample] = (),
) -> dict[str, Any]:
    """End-to-end cross-platform Parakeet Stage 2 `decoder_joint` LoRA + KL-anchor pipeline."""
    import torch

    from .parakeet_tdt import kl_anchor_loss, select_parakeet_device, tdt_loss_single

    t_start = time.perf_counter()
    if cfg.background:
        _apply_low_priority()

    readiness = inspect_parakeet_readiness(samples, cfg.model_dir)
    if not readiness["assets_ready"]:
        raise FileNotFoundError(readiness["reason"])
    if not readiness["trainable"] and not cfg.force:
        raise ValueError(readiness["reason"])
    if len(samples) < 2:
        raise ValueError(f"Need at least 2 samples to train/validate (got {len(samples)})")

    mdir, enc_path, dec_path, vocab_path = _resolve_parakeet_assets(cfg.model_dir)
    vocab = ParakeetVocab.load(vocab_path)
    device = select_parakeet_device(cfg.device)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    feat_cache_dir = cfg.cache_dir if cfg.cache_dir is not None else (cfg.output_dir / "encoder_cache")

    # 1. Precompute frozen encoder features via ONNX Runtime CPU (cross-platform, zero VRAM).
    if not canary_samples:
        canary_samples = discover_builtin_oss_canary_samples()

    emit_progress_jsonl(
        cfg.progress_jsonl,
        kind="train",
        percent=3,
        phase="Preparing dataset",
        message=f"Encoding {len(samples)} clips and {len(canary_samples)} canary clips…",
    )
    t_enc0 = time.perf_counter()
    enc_sess = create_ort_cpu_session(enc_path, intra_threads=cfg.enc_threads)
    total_enc_clips = max(1, len(samples) + len(canary_samples))
    enc_done = 0

    def _on_enc_step(_i: int, _n: int) -> None:
        nonlocal enc_done
        enc_done += 1
        pct = 5 + int(round(18.0 * enc_done / float(total_enc_clips)))
        emit_progress_jsonl(
            cfg.progress_jsonl,
            kind="train",
            percent=pct,
            phase="Extracting audio features",
            message=f"Encoded {enc_done}/{total_enc_clips} clips (frozen FastConformer)…",
            step=enc_done,
            total=total_enc_clips,
        )

    all_items = _prepare_encoded_items(
        samples, enc_sess, vocab, feat_cache_dir, cfg.background, encoder_path=enc_path, on_step=_on_enc_step
    )
    canary_items = (
        _prepare_encoded_items(
            canary_samples, enc_sess, vocab, feat_cache_dir, cfg.background, encoder_path=enc_path, on_step=_on_enc_step
        )
        if canary_samples
        else []
    )
    del enc_sess  # Free ~600 MB encoder RAM before audit filtering and training!
    enc_secs = time.perf_counter() - t_enc0

    # 1b. Alignment quarantine filter (excludes truncated/unaligned/mismatched clips BEFORE split).
    quarantined_records: list[dict[str, Any]] = []
    if cfg.filter_quarantined and all_items:
        emit_progress_jsonl(
            cfg.progress_jsonl,
            kind="train",
            percent=24,
            phase="Filtering misaligned clips",
            message=f"Running base Parakeet alignment audit on {len(all_items)} encoded clips…",
        )
        kept_items, quarantined_records = filter_quarantined_encoded_items(
            all_items,
            dec_path,
            vocab,
            intra_threads=cfg.enc_threads,
        )
        if quarantined_records:
            (cfg.output_dir / "quarantined_manifest.json").write_text(
                json.dumps(quarantined_records, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
    else:
        kept_items = all_items

    quarantined_reason_counts: dict[str, int] = {}
    for rec in quarantined_records:
        for reason in rec["reasons"]:
            quarantined_reason_counts[reason] = quarantined_reason_counts.get(reason, 0) + 1

    if len(kept_items) < 2:
        raise ValueError(
            f"Need at least 2 valid clips after alignment quarantine "
            f"(kept {len(kept_items)}, quarantined {len(quarantined_records)})"
        )
    if not cfg.force:
        clean_gold = sum(1 for it in kept_items if it["sample"].quality == "gold_user_edit")
        if len(kept_items) < MIN_PARAKEET_LORA_CLIPS:
            raise ValueError(
                f"Need at least {MIN_PARAKEET_LORA_CLIPS} clean clips after alignment quarantine "
                f"(kept {len(kept_items)}, quarantined {len(quarantined_records)}; "
                "review clips in Voice Dataset Inspector or use --force)"
            )
        if clean_gold < MIN_PARAKEET_LORA_GOLD:
            raise ValueError(
                f"Need at least {MIN_PARAKEET_LORA_GOLD} clean gold clips after alignment quarantine "
                f"(kept {clean_gold}, quarantined {len(quarantined_records)}; "
                "review clips in Voice Dataset Inspector or use --force)"
            )

    kept_samples = [it["sample"] for it in kept_items]
    item_by_sample_id = {id(it["sample"]): it for it in kept_items}
    train_samples, val_samples = _disjoint_train_val_split(
        kept_samples, val_ratio=cfg.val_ratio, seed=f"parakeet-lora-{cfg.seed}"
    )
    write_manifest(train_samples, cfg.output_dir / "train_manifest.jsonl")
    write_manifest(val_samples, cfg.output_dir / "val_manifest.jsonl")
    train_items = [item_by_sample_id[id(s)] for s in train_samples]
    val_items = [item_by_sample_id[id(s)] for s in val_samples]

    if not train_items:
        raise ValueError("No valid training items after audio loading and BPE tokenization")

    # 2. Load FP32 decoder_joint (~35 MB) and attach LoRA adapters.
    model = load_decoder_joint_from_onnx(dec_path).to(device)
    trainable_params = model.apply_lora(
        rank=cfg.rank,
        alpha=cfg.alpha,
        dropout=cfg.dropout,
        freeze_duration_head=cfg.freeze_duration_head,
    )
    total_params = sum(p.numel() for p in model.parameters())
    trainable_list = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        trainable_list, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    steps_per_epoch = max(1, math.ceil(len(train_items) / max(1, cfg.grad_accum)))
    total_opt_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = max(1, total_opt_steps // 10)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    # 3. Train with TDT loss + KL-divergence anti-forgetting anchor.
    t_train0 = time.perf_counter()
    epoch_history: list[dict[str, float | None]] = []
    best_val_loss = float("inf")
    best_lora_state: dict[str, torch.Tensor] | None = None

    for epoch in range(cfg.epochs):
        model.train()
        order = list(range(len(train_items)))
        random.shuffle(order)

        step_size = max(1, cfg.grad_accum)
        sum_tdt = 0.0
        sum_kl = 0.0
        seen = 0

        for batch_start in range(0, len(order), step_size):
            batch_indices = order[batch_start : batch_start + step_size]
            batch_denom = float(len(batch_indices))
            optimizer.zero_grad()

            for idx in batch_indices:
                item = train_items[idx]
                enc_t = torch.from_numpy(item["features"]).to(device)  # [1, 1024, T]
                y_ids = torch.tensor(item["target_ids"], dtype=torch.long, device=device)
                sos_t = torch.cat(
                    [torch.tensor([vocab.blank_idx], dtype=torch.long, device=device), y_ids]
                ).unsqueeze(0)

                # Reuse frozen LSTM prediction states across base & adapted joint passes when LSTM
                # is frozen (saves ~40-50% compute per step with identical math).
                lstm_frozen = not any(p.requires_grad for p in model.lstm.parameters())
                if lstm_frozen:
                    pred_out, _, _ = model.forward_prediction(sos_t, dtype=enc_t.dtype)
                    if cfg.kl_beta > 0.0:
                        model.set_lora_enabled(False)
                        with torch.no_grad():
                            base_logits = model.forward_joint(enc_t, pred_out)
                        model.set_lora_enabled(True)
                    else:
                        base_logits = None
                    adapt_logits = model.forward_joint(enc_t, pred_out)
                else:
                    if cfg.kl_beta > 0.0:
                        model.set_lora_enabled(False)
                        with torch.no_grad():
                            base_logits, _, _ = model(enc_t, sos_t)
                        model.set_lora_enabled(True)
                    else:
                        base_logits = None
                    adapt_logits, _, _ = model(enc_t, sos_t)
                l_tdt = tdt_loss_single(adapt_logits[0], y_ids, blank_idx=vocab.blank_idx)
                l_kl = (
                    kl_anchor_loss(
                        adapt_logits,
                        base_logits,
                        vocab_size=vocab.vocab_size,
                        temperature=cfg.kl_temperature,
                    )
                    if base_logits is not None
                    else torch.tensor(0.0, device=device)
                )
                w = _sample_loss_weight(item["sample"].quality, cfg)
                loss = (w * l_tdt + cfg.kl_beta * l_kl) / batch_denom
                loss.backward()

                sum_tdt += float(l_tdt.detach().item())
                sum_kl += float(l_kl.detach().item())
                seen += 1

            torch.nn.utils.clip_grad_norm_(trainable_list, cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            if cfg.background:
                time.sleep(0.02)

        # Validation TDT loss checkpoint selection (only when held-out val clips exist)
        val_loss = float("nan")
        if val_items:
            model.eval()
            val_tdt_sum = 0.0
            with torch.no_grad():
                for vitem in val_items:
                    enc_v = torch.from_numpy(vitem["features"]).to(device)
                    yv = torch.tensor(vitem["target_ids"], dtype=torch.long, device=device)
                    sos_v = torch.cat(
                        [torch.tensor([vocab.blank_idx], dtype=torch.long, device=device), yv]
                    ).unsqueeze(0)
                    v_logits, _, _ = model(enc_v, sos_v)
                    val_tdt_sum += float(
                        tdt_loss_single(v_logits[0], yv, blank_idx=vocab.blank_idx).item()
                    )
            val_loss = val_tdt_sum / float(len(val_items))
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_lora_state = model.lora_state_dict()

        epoch_history.append(
            {
                "epoch": float(epoch + 1),
                "train_tdt_loss": round(sum_tdt / float(max(1, seen)), 5),
                "train_kl_loss": round(sum_kl / float(max(1, seen)), 5),
                "val_tdt_loss": round(val_loss, 5) if math.isfinite(val_loss) else None,
            }
        )
        pct = 26 + int(round(52.0 * float(epoch + 1) / float(max(1, cfg.epochs))))
        emit_progress_jsonl(
            cfg.progress_jsonl,
            kind="train",
            percent=pct,
            phase=f"Training epoch {epoch + 1}/{cfg.epochs}",
            message=(
                f"Epoch {epoch + 1}/{cfg.epochs} · TDT {sum_tdt / float(max(1, seen)):.2f} · "
                f"KL {sum_kl / float(max(1, seen)):.3f}"
            ),
            step=epoch + 1,
            total=cfg.epochs,
        )

    # Restore best validation LoRA checkpoint before export.
    if best_lora_state is not None:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in best_lora_state:
                    p.copy_(best_lora_state[name].to(device))

    train_secs = time.perf_counter() - t_train0

    # 4. Save portable LoRA adapter (~150-600 KB) & export merged quantized ONNX (~9.3 MB).
    adapter_path = cfg.output_dir / "parakeet_lora_adapter.pt"
    torch.save(
        {
            "rank": cfg.rank,
            "alpha": cfg.alpha,
            "freeze_duration_head": cfg.freeze_duration_head,
            "state_dict": model.lora_state_dict(),
        },
        adapter_path,
    )

    emit_progress_jsonl(
        cfg.progress_jsonl,
        kind="train",
        percent=82,
        phase="Exporting INT8 model",
        message="Merging LoRA weights into personal Parakeet ONNX decoder…",
    )
    exported_onnx = cfg.output_dir / PARAKEET_PERSONAL_DECODER_FILENAME
    export_decoder_joint_to_onnx(model, dec_path, exported_onnx, update_lstm=False)

    # 5. Held-out ONNX Runtime WER promotion gate.
    emit_progress_jsonl(
        cfg.progress_jsonl,
        kind="train",
        percent=90,
        phase="Evaluating accuracy & canary",
        message=f"Scoring {len(val_items)} held-out clips and {len(canary_items)} general-English canary clips…",
    )
    eval_report = evaluate_parakeet_decoder(
        base_decoder_onnx=dec_path,
        personal_decoder_onnx=exported_onnx,
        val_items=val_items,
        vocab=vocab,
        canary_items=canary_items,
        min_wer_improvement=0.0 if cfg.force else cfg.min_wer_improvement,
        max_canary_regression=cfg.max_canary_regression,
        intra_threads=cfg.enc_threads,
        filler_invariant=cfg.filler_invariant_gate,
    )

    installed_path: str | None = None
    if cfg.promote and eval_report.promoted:
        installed_path = str(promote_personal_decoder_onnx(exported_onnx, mdir))

    summary = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "model": "parakeet-tdt-0.6b-v2",
        "device": str(device),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "rank": cfg.rank,
        "alpha": cfg.alpha,
        "kl_beta": cfg.kl_beta,
        "freeze_duration_head": cfg.freeze_duration_head,
        "filter_quarantined": cfg.filter_quarantined,
        "filler_invariant_gate": cfg.filler_invariant_gate,
        "quarantined_clips_filtered": len(quarantined_records),
        "quarantined_reason_counts": quarantined_reason_counts,
        "train_clips": len(train_items),
        "val_clips": len(val_items),
        "canary_clips": len(canary_items),
        "encoder_precompute_secs": round(enc_secs, 2),
        "train_secs": round(train_secs, 2),
        "total_secs": round(time.perf_counter() - t_start, 2),
        "best_val_tdt_loss": round(best_val_loss, 5) if math.isfinite(best_val_loss) else None,
        "epochs": epoch_history,
        "adapter_path": str(adapter_path),
        "exported_onnx_path": str(exported_onnx),
        "installed_personal_decoder_path": installed_path,
        "evaluation": asdict(eval_report),
    }
    summary_path = cfg.output_dir / "parakeet_lora_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if cfg.work_dir is not None:
        cfg.work_dir.mkdir(parents=True, exist_ok=True)
        latest_payload = {
            "updated_at": summary["trained_at"],
            "model": "parakeet-tdt-0.6b-v2",
            "promoted": bool(installed_path),
            "model_path": installed_path,
            "personal_base_wer": eval_report.base_wer,
            "personal_lora_wer": eval_report.personal_wer,
            "canary_base_wer": eval_report.canary_base_wer,
            "canary_personal_wer": eval_report.canary_personal_wer,
            "promotion_reason": eval_report.promotion_reason,
        }
        (cfg.work_dir / "parakeet-latest.json").write_text(
            json.dumps(latest_payload, indent=2), encoding="utf-8"
        )

    emit_progress_jsonl(
        cfg.progress_jsonl,
        kind="train",
        percent=100,
        phase="Complete",
        message=(
            f"Promoted personal model (WER {eval_report.base_wer * 100:.1f}% → {eval_report.personal_wer * 100:.1f}%)."
            if installed_path
            else eval_report.promotion_reason
        ),
    )
    return summary


def evaluate_parakeet_benchmark(
    samples: Sequence[VoiceSample],
    *,
    model_dir: Path | None = None,
    cache_dir: Path | None = None,
    canary_samples: Sequence[VoiceSample] = (),
    output_json: Path | None = None,
    enc_threads: int = 4,
    progress_jsonl: bool = False,
    filter_quarantined: bool = True,
    filler_invariant: bool = True,
) -> dict[str, Any]:
    """Runs a 3-bucket benchmark (Personal Gold Fixes, Clean Everyday Speech, General-English
    OSS Canary) comparing stock Parakeet vs. installed `decoder_joint-personal.int8.onnx`."""
    from .audit import diagnose_alignment

    t_start = time.perf_counter()
    mdir, enc_path, dec_path, vocab_path = _resolve_parakeet_assets(model_dir)
    personal_dec = mdir / PARAKEET_PERSONAL_DECODER_FILENAME
    has_personal = personal_dec.is_file()
    vocab = ParakeetVocab.load(vocab_path)

    gold_samples = [s for s in samples if s.quality == "gold_user_edit"]
    clean_samples = [s for s in samples if s.quality != "gold_user_edit"]
    canary_list = list(canary_samples) if canary_samples else discover_builtin_oss_canary_samples()

    total_clips = max(1, len(gold_samples) + len(clean_samples) + len(canary_list))
    emit_progress_jsonl(
        progress_jsonl,
        kind="eval",
        percent=4,
        phase="Preparing benchmark",
        message=(
            f"Evaluating {len(gold_samples)} fixes, {len(clean_samples)} clean clips, "
            f"and {len(canary_list)} canary clips…"
        ),
    )

    feat_cache = cache_dir if cache_dir is not None else (mdir / ".eval_encoder_cache")
    feat_cache.mkdir(parents=True, exist_ok=True)
    enc_sess = create_ort_cpu_session(enc_path, intra_threads=enc_threads)
    enc_done = 0

    def _on_enc(_i: int, _n: int) -> None:
        nonlocal enc_done
        enc_done += 1
        pct = 5 + int(round(40.0 * enc_done / float(total_clips)))
        emit_progress_jsonl(
            progress_jsonl,
            kind="eval",
            percent=pct,
            phase="Extracting audio features",
            message=f"Encoded {enc_done}/{total_clips} clips…",
            step=enc_done,
            total=total_clips,
        )

    gold_items = _prepare_encoded_items(
        gold_samples, enc_sess, vocab, feat_cache, encoder_path=enc_path, on_step=_on_enc
    )
    clean_items = _prepare_encoded_items(
        clean_samples, enc_sess, vocab, feat_cache, encoder_path=enc_path, on_step=_on_enc
    )
    canary_items = _prepare_encoded_items(
        canary_list, enc_sess, vocab, feat_cache, encoder_path=enc_path, on_step=_on_enc
    )
    del enc_sess

    base_sess = create_ort_cpu_session(dec_path, intra_threads=enc_threads)
    pers_sess = create_ort_cpu_session(personal_dec, intra_threads=enc_threads) if has_personal else None

    dec_total = max(1, len(gold_items) + len(clean_items) + len(canary_items))
    dec_done = 0
    examples: list[dict[str, str]] = []

    def _score_bucket(
        label: str, items: Sequence[dict[str, Any]], *, apply_quarantine: bool = False
    ) -> dict[str, Any]:
        nonlocal dec_done
        if not items:
            return {
                "count": 0,
                "quarantinedCount": 0,
                "baseWer": None,
                "personalWer": None,
                "werDelta": None,
                "rawBaseWer": None,
                "rawPersonalWer": None,
                "rawWerDelta": None,
            }
        refs: list[str] = []
        base_hyps: list[str] = []
        pers_hyps: list[str] = []
        quarantined_count = 0
        for item in items:
            sample: VoiceSample = item["sample"]
            ref = sample.text
            feats = item["features"]
            bh = greedy_tdt_decode_onnx(base_sess, feats, vocab)
            is_quarantined = False
            if apply_quarantine:
                q_reasons, _, _, _ = diagnose_alignment(ref, bh, sample.quality)
                is_quarantined = bool(q_reasons)
            if is_quarantined:
                quarantined_count += 1
            else:
                refs.append(ref)
                base_hyps.append(bh)
                if pers_sess is not None:
                    ph = greedy_tdt_decode_onnx(pers_sess, feats, vocab)
                    pers_hyps.append(ph)
                    if len(examples) < 8 and _normalize_wer_text(
                        bh, strip_fillers=filler_invariant
                    ) != _normalize_wer_text(ph, strip_fillers=filler_invariant):
                        examples.append({"bucket": label, "ref": ref, "base": bh, "personal": ph})
            dec_done += 1
            pct = 46 + int(round(50.0 * dec_done / float(dec_total)))
            emit_progress_jsonl(
                progress_jsonl,
                kind="eval",
                percent=pct,
                phase=f"Scoring {label}",
                message=f"Decoded {dec_done}/{dec_total} clips ({label})…",
                step=dec_done,
                total=dec_total,
            )
        if not refs:
            return {
                "count": 0,
                "quarantinedCount": quarantined_count,
                "baseWer": None,
                "personalWer": None,
                "werDelta": None,
                "rawBaseWer": None,
                "rawPersonalWer": None,
                "rawWerDelta": None,
            }
        raw_b = round(compute_wer_pair(refs, base_hyps, strip_fillers=False), 4)
        raw_p = (
            round(compute_wer_pair(refs, pers_hyps, strip_fillers=False), 4)
            if pers_sess is not None
            else None
        )
        raw_d = round(raw_p - raw_b, 4) if raw_p is not None else None
        b_wer = (
            round(compute_wer_pair(refs, base_hyps, strip_fillers=True), 4)
            if filler_invariant
            else raw_b
        )
        p_wer = (
            round(compute_wer_pair(refs, pers_hyps, strip_fillers=True), 4)
            if pers_sess is not None and filler_invariant
            else raw_p
        )
        delta = round(p_wer - b_wer, 4) if p_wer is not None else None
        return {
            "count": len(refs),
            "quarantinedCount": quarantined_count,
            "baseWer": b_wer,
            "personalWer": p_wer,
            "werDelta": delta,
            "rawBaseWer": raw_b,
            "rawPersonalWer": raw_p,
            "rawWerDelta": raw_d,
        }

    gold_res = _score_bucket("personal fixes", gold_items, apply_quarantine=filter_quarantined)
    clean_res = _score_bucket("clean speech", clean_items, apply_quarantine=filter_quarantined)
    canary_res = _score_bucket("general-English canary", canary_items, apply_quarantine=False)

    report = {
        "evaluatedAt": datetime.now(timezone.utc).isoformat(),
        "model": "parakeet-tdt-0.6b-v2",
        "hasPersonalModel": has_personal,
        "fillerInvariant": filler_invariant,
        "filterQuarantined": filter_quarantined,
        "elapsedSecs": round(time.perf_counter() - t_start, 2),
        "gold": gold_res,
        "clean": clean_res,
        "canary": canary_res,
        "examples": examples,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp.replace(output_json)

    emit_progress_jsonl(
        progress_jsonl,
        kind="eval",
        percent=100,
        phase="Complete",
        message="Benchmark complete.",
    )
    return report
