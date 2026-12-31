"""Sample-by-sample local voice dataset auditor (hygiene, dedup, and Parakeet alignment checks)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .dataset import (
    WHISPER_SAMPLE_RATE,
    VoiceSample,
    _source_priority,
    audio_acoustic_fingerprint,
    audio_frame_count,
    check_sample_hygiene,
    collect_samples,
    load_audio_16k_mono,
    normalize_text_key,
    trim_silence,
)
from .evaluate import compute_wer_cer


def _find_subsequence(haystack: Sequence[str], needle: Sequence[str], start: int = 0) -> int:
    if not needle or len(needle) > len(haystack):
        return -1
    end = len(haystack) - len(needle) + 1
    for idx in range(start, end):
        if tuple(haystack[idx : idx + len(needle)]) == tuple(needle):
            return idx
    return -1


def _has_glued_word_mismatch(ref_words: Sequence[str], hyp_words: Sequence[str]) -> bool:
    """Detects likely missing-space typos where a single ref token matches 2 adjacent hyp tokens."""
    if not ref_words or len(hyp_words) < 2:
        return False
    ref_set = set(ref_words)
    hyp_set = set(hyp_words)
    # Only flag tokens present in ref (not hyp) that equal two adjacent hyp words concatenated.
    for i in range(len(hyp_words) - 1):
        a, b = hyp_words[i], hyp_words[i + 1]
        if len(a) < 2 or len(b) < 2:
            continue
        glued = a + b
        if glued in ref_set and glued not in hyp_set:
            return True
    return False


def diagnose_alignment(
    reference_text: str,
    hypothesis_text: str,
    quality: str,
) -> tuple[list[str], list[str], float, float]:
    """Compares reference text against base ASR output to detect truncation, silence, and typos.

    Uses filler-invariant comparison so spoken "um"/"uh" hesitations stripped by Bugle's text
    pipeline do not trigger false truncation or high-WER quarantine flags.

    Returns `(quarantine_reasons, review_warnings, wer, cer)`.
    """
    wer, cer = compute_wer_cer([reference_text], [hypothesis_text], strip_fillers=True)
    raw_ref_words = normalize_text_key(reference_text).split()
    raw_hyp_words = normalize_text_key(hypothesis_text).split()
    ref_words = normalize_text_key(reference_text, strip_fillers=True).split()
    hyp_words = normalize_text_key(hypothesis_text, strip_fillers=True).split()

    reasons: list[str] = []
    warnings: list[str] = []

    if (raw_ref_words and not raw_hyp_words) or (ref_words and not hyp_words):
        reasons.append("empty_asr_decode")
        return reasons, warnings, wer, cer

    # Leading truncation: audio starts >= 3 words inside the reference text.
    if len(ref_words) >= 8 and len(hyp_words) >= 4:
        anchor_len = min(3, len(hyp_words))
        anchor = hyp_words[:anchor_len]
        if ref_words[:2] != hyp_words[:2]:
            match_idx = _find_subsequence(ref_words, anchor, start=3)
            if match_idx >= 3:
                reasons.append("leading_audio_truncated")

    # Trailing truncation: audio stops >= 3 words before the end of the reference text.
    if len(ref_words) >= 8 and len(hyp_words) >= 4:
        anchor_len = min(3, len(hyp_words))
        anchor = hyp_words[-anchor_len:]
        if ref_words[-2:] != hyp_words[-2:]:
            match_idx = _find_subsequence(ref_words, anchor, start=0)
            if 0 <= match_idx <= len(ref_words) - anchor_len - 3:
                reasons.append("trailing_audio_truncated")

    # Extra unrelated speech / repeated takes in clip (common in 60s ring buffers).
    if len(ref_words) >= 4 and len(hyp_words) >= max(int(len(ref_words) * 1.6), len(ref_words) + 6):
        reasons.append("extra_audio_in_clip")

    # Suspicious missing-space typo in a label (e.g. "commitand" vs "commit and").
    if _has_glued_word_mismatch(ref_words, hyp_words):
        warnings.append("whitespace_typo_suspect")

    if not reasons:
        if quality == "pseudo_large_model" and wer >= 0.35:
            reasons.append("high_wer_pseudo_mismatch")
        elif quality == "gold_user_edit" and wer >= 0.25:
            warnings.append("high_wer_gold_review")

    return reasons, warnings, wer, cer


def _sample_rank(sample: VoiceSample) -> tuple[int, int, str]:
    q_rank = {"gold_user_edit": 3, "silver_llm_polish": 2, "pseudo_large_model": 1}
    return (q_rank.get(sample.quality, 0), _source_priority(sample.source), sample.clip_id)


def audit_dataset(
    hud_dir: Path | None = None,
    include_dev_recorder: bool = False,
    include_system_audio: bool = False,
    extra_manifests: Sequence[Path] = (),
    min_pseudo_prob: float = 0.70,
    model_dir: Path | None = None,
    run_asr: bool = True,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Audits every local clip for duplicates, audio hygiene, truncation, and label discrepancies."""
    raw_samples = collect_samples(
        hud_dir=hud_dir,
        include_dev_recorder=include_dev_recorder,
        include_system_audio=include_system_audio,
        extra_manifests=extra_manifests,
        min_pseudo_prob=min_pseudo_prob,
        filter_hygiene=False,
        deduplicate=False,
    )

    ordered = sorted(raw_samples, key=_sample_rank, reverse=True)

    # Optional base Parakeet ONNX session for alignment checks.
    enc_sess = None
    dec_sess = None
    vocab = None
    asr_model_label = None
    if run_asr:
        from .parakeet_onnx import (
            PARAKEET_DECODER_FILENAME,
            PARAKEET_ENCODER_FILENAME,
            PARAKEET_VOCAB_FILENAME,
            ParakeetVocab,
            create_ort_cpu_session,
            default_parakeet_model_dir,
            extract_nemo_128_mel_features,
            greedy_tdt_decode_onnx,
        )

        resolved_model_dir = model_dir or default_parakeet_model_dir()
        enc_path = resolved_model_dir / PARAKEET_ENCODER_FILENAME
        dec_path = resolved_model_dir / PARAKEET_DECODER_FILENAME
        vocab_path = resolved_model_dir / PARAKEET_VOCAB_FILENAME
        if enc_path.is_file() and dec_path.is_file() and vocab_path.is_file():
            vocab = ParakeetVocab.load(vocab_path)
            enc_sess = create_ort_cpu_session(enc_path)
            dec_sess = create_ort_cpu_session(dec_path)
            asr_model_label = "parakeet-tdt-0.6b-v2"

    seen_paths: dict[str, str] = {}
    seen_audio_by_source: dict[str, list[tuple[str, str]]] = {}
    seen_frames_by_source: dict[int, list[tuple[str, str]]] = {}
    seen_audio_text: dict[tuple[str, str], str] = {}
    seen_text_by_source: dict[str, list[tuple[str, str]]] = {}
    seen_spaceless_by_source: dict[str, list[tuple[str, str]]] = {}

    entries: list[dict[str, Any]] = []
    counts = {
        "totalRaw": len(ordered),
        "unique": 0,
        "duplicates": 0,
        "clean": 0,
        "needsReview": 0,
        "quarantined": 0,
    }

    for sample in ordered:
        resolved_path = str(Path(sample.audio_path).resolve())
        text_key = normalize_text_key(sample.text)
        spaceless_key = text_key.replace(" ", "") if len(text_key) >= 20 else ""
        fp = audio_acoustic_fingerprint(sample.audio_path)
        frames = audio_frame_count(sample.audio_path)

        dup_of: str | None = None
        dup_reason: str | None = None
        if resolved_path in seen_paths:
            dup_of = seen_paths[resolved_path]
            dup_reason = "duplicate_path"
        elif fp is not None:
            for prev_src, prev_id in seen_audio_by_source.get(fp, ()):
                if prev_src != sample.source:
                    dup_of = prev_id
                    dup_reason = "cross_source_duplicate_audio"
                    break
            if dup_of is None and (fp, text_key) in seen_audio_text:
                dup_of = seen_audio_text[(fp, text_key)]
                dup_reason = "duplicate_audio_and_text"
        if dup_of is None and frames is not None and frames >= WHISPER_SAMPLE_RATE:
            for prev_src, prev_id in seen_frames_by_source.get(frames, ()):
                if prev_src != sample.source:
                    dup_of = prev_id
                    dup_reason = "cross_source_duplicate_frames"
                    break
        if dup_of is None and text_key:
            for prev_src, prev_id in seen_text_by_source.get(text_key, ()):
                if prev_src != sample.source:
                    dup_of = prev_id
                    dup_reason = "cross_source_duplicate_text"
                    break
        if dup_of is None and spaceless_key:
            for prev_src, prev_id in seen_spaceless_by_source.get(spaceless_key, ()):
                if prev_src != sample.source:
                    dup_of = prev_id
                    dup_reason = "cross_source_duplicate_text_compact"
                    break

        hygiene = check_sample_hygiene(sample)

        if dup_of is not None:
            counts["duplicates"] += 1
            entries.append(
                {
                    "clipId": sample.clip_id,
                    "audioPath": sample.audio_path,
                    "source": sample.source,
                    "quality": sample.quality,
                    "status": "duplicate",
                    "duplicateOf": dup_of,
                    "referenceText": sample.text,
                    "baseHypothesis": None,
                    "wer": None,
                    "cer": None,
                    "hygiene": hygiene.to_dict(),
                    "reasons": [dup_reason] if dup_reason else ["duplicate"],
                    "warnings": list(hygiene.warnings),
                }
            )
            continue

        counts["unique"] += 1
        seen_paths[resolved_path] = sample.clip_id
        if fp is not None:
            seen_audio_by_source.setdefault(fp, []).append((sample.source, sample.clip_id))
            seen_audio_text[(fp, text_key)] = sample.clip_id
        if frames is not None and frames >= WHISPER_SAMPLE_RATE:
            seen_frames_by_source.setdefault(frames, []).append((sample.source, sample.clip_id))
        if text_key:
            seen_text_by_source.setdefault(text_key, []).append((sample.source, sample.clip_id))
        if spaceless_key:
            seen_spaceless_by_source.setdefault(spaceless_key, []).append((sample.source, sample.clip_id))

        reasons = list(hygiene.reasons)
        warnings = list(hygiene.warnings)
        hyp: str | None = None
        wer: float | None = None
        cer: float | None = None

        if enc_sess is not None and dec_sess is not None and vocab is not None and "unreadable_audio" not in reasons:
            from .parakeet_onnx import extract_nemo_128_mel_features, greedy_tdt_decode_onnx

            raw_audio, sr = load_audio_16k_mono(sample.audio_path)
            trimmed = trim_silence(raw_audio, sr)
            if len(trimmed) > 0:
                feats, feat_len = extract_nemo_128_mel_features(trimmed)
                enc_out, enc_len = enc_sess.run(
                    None,
                    {
                        "audio_signal": feats,
                        "length": np.array([feat_len], dtype=np.int64),
                    },
                )
                enc_f = enc_out[:, :, : int(enc_len[0])]
                hyp = greedy_tdt_decode_onnx(dec_sess, enc_f, vocab)
            else:
                hyp = ""
            asr_reasons, asr_warnings, wer_val, cer_val = diagnose_alignment(
                sample.text, hyp, sample.quality
            )
            wer = round(wer_val, 4)
            cer = round(cer_val, 4)
            for r in asr_reasons:
                if r not in reasons:
                    reasons.append(r)
            for w in asr_warnings:
                if w not in warnings:
                    warnings.append(w)

        if reasons:
            status = "quarantined"
            counts["quarantined"] += 1
        elif warnings:
            status = "needs_review"
            counts["needsReview"] += 1
        else:
            status = "clean"
            counts["clean"] += 1

        entries.append(
            {
                "clipId": sample.clip_id,
                "audioPath": sample.audio_path,
                "source": sample.source,
                "quality": sample.quality,
                "status": status,
                "duplicateOf": None,
                "referenceText": sample.text,
                "baseHypothesis": hyp,
                "wer": wer,
                "cer": cer,
                "hygiene": hygiene.to_dict(),
                "reasons": reasons,
                "warnings": warnings,
            }
        )

    # Sort deterministically: quarantined -> needs_review -> clean -> duplicate, then clipId.
    status_order = {"quarantined": 0, "needs_review": 1, "clean": 2, "duplicate": 3}
    entries.sort(key=lambda e: (status_order.get(e["status"], 9), e["clipId"]))

    report = {
        "auditedAt": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model": asr_model_label,
        "counts": counts,
        "samples": entries,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
