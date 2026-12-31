"""Unit tests for dataset deduplication, hygiene gates, and sample-by-sample alignment audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_lora.audit import audit_dataset, diagnose_alignment
from voice_lora.dataset import (
    WHISPER_SAMPLE_RATE,
    VoiceSample,
    check_sample_hygiene,
    collect_samples,
    split_train_val,
)


def _write_modulated_wav(path: Path, secs: float, amp: float = 0.12, seed: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = int(WHISPER_SAMPLE_RATE * secs)
    t = np.linspace(0.0, secs, n, endpoint=False)
    envelope = 0.5 + 0.5 * np.sin(2.0 * np.pi * (1.2 + (seed % 5) * 0.3) * t)
    sig = amp * envelope * np.sin(2.0 * np.pi * (220.0 + seed * 17.0) * t)
    sig += amp * 0.05 * rng.standard_normal(n)
    sf.write(str(path), sig.astype(np.float32), WHISPER_SAMPLE_RATE, subtype="PCM_16")


def test_cross_source_dedup_prevents_train_val_leakage_and_preserves_distinct_enrollment_takes(
    tmp_path: Path,
) -> None:
    hud = tmp_path / "hud"
    ds_dir = hud / "voice-dataset"
    clips_dir = ds_dir / "clips" / "2026-12"
    ds_dir.mkdir(parents=True)

    # 1. Exact same audio saved to both voice-dataset (gold edit) and dev-recorder (uncorrected pseudo).
    shared_wav = clips_dir / "u1.wav"
    _write_modulated_wav(shared_wav, secs=4.0, seed=10)
    dev_clip_dir = hud / "dev-recorder" / "clips" / "c-u1"
    dev_clip_dir.mkdir(parents=True)
    (dev_clip_dir / "processed.wav").write_bytes(shared_wav.read_bytes())
    (dev_clip_dir / "meta.json").write_text(
        json.dumps({"id": "c-u1", "finalText": "Lets come in and push the changes.", "audioSecs": 4.0}),
        encoding="utf-8",
    )

    # 2. Same corrected text also exists as a 60s dev-recorder flag ring buffer -> voice_dataset must win.
    dev_flag_dir = hud / "dev-recorder" / "flags" / "f-u1"
    _write_modulated_wav(dev_flag_dir / "processed.wav", secs=60.0, seed=11)
    (dev_flag_dir / "manifest.json").write_text(
        json.dumps(
            {
                "id": "f-u1",
                "correctedText": "Let's commit and push the changes.",
                "audioSeconds": 60.0,
            }
        ),
        encoding="utf-8",
    )

    # 3. Two genuinely separate voice_enrollment takes of the SAME prompt inside voice-dataset
    #    (different audio waveforms) -> BOTH must be kept, and kept in the SAME train/val split!
    e1 = clips_dir / "enroll-1.wav"
    e2 = clips_dir / "enroll-2.wav"
    _write_modulated_wav(e1, secs=4.8, seed=21)
    _write_modulated_wav(e2, secs=5.1, seed=22)

    # 4. Extra unique gold clip so split_train_val has >= 2 distinct text groups.
    g2 = clips_dir / "g2.wav"
    _write_modulated_wav(g2, secs=4.2, seed=31)

    rows = [
        {
            "id": "u1",
            "audioPath": "clips/2026-12/u1.wav",
            "durationMs": 4000,
            "rawFinalText": "Lets come in and push the changes.",
            "userCorrectedText": "Let's commit and push the changes.",
            "labelQuality": "gold_user_edit",
        },
        {
            "id": "enroll-1",
            "audioPath": "clips/2026-12/enroll-1.wav",
            "durationMs": 4800,
            "rawFinalText": "Deploy the quantized Whisper service and check latency.",
            "userCorrectedText": "Deploy the quantized Whisper service and check latency.",
            "labelQuality": "gold_user_edit",
            "appCategory": "voice_enrollment",
        },
        {
            "id": "enroll-2",
            "audioPath": "clips/2026-12/enroll-2.wav",
            "durationMs": 5100,
            "rawFinalText": "Deploy the quantized Whisper service and check latency.",
            "userCorrectedText": "Deploy the quantized Whisper service and check latency.",
            "labelQuality": "gold_user_edit",
            "appCategory": "voice_enrollment",
        },
        {
            "id": "g2",
            "audioPath": "clips/2026-12/g2.wav",
            "durationMs": 4200,
            "rawFinalText": "Summarize the failing unit tests in this branch.",
            "userCorrectedText": "Summarize the failing unit tests in this branch.",
            "labelQuality": "gold_user_edit",
        },
    ]
    (ds_dir / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    samples = collect_samples(hud_dir=hud, include_dev_recorder=True)
    ids = {s.clip_id for s in samples}
    assert ids == {"u1", "enroll-1", "enroll-2", "g2"}
    assert "devclip-c-u1" not in ids
    assert "devflag-f-u1" not in ids

    # Group-aware split guarantees both enrollment takes land in the SAME split.
    train, val = split_train_val(samples, val_ratio=0.33)
    train_ids = {s.clip_id for s in train}
    val_ids = {s.clip_id for s in val}
    assert ("enroll-1" in train_ids) == ("enroll-2" in train_ids)
    assert ("enroll-1" in val_ids) == ("enroll-2" in val_ids)


def test_hygiene_quarantines_silent_ring_buffer_and_truncated_clips_but_keeps_clean_speech(
    tmp_path: Path,
) -> None:
    # Silent WAV paired with a real sentence -> quarantined.
    silent = tmp_path / "silent.wav"
    sf.write(str(silent), np.zeros(WHISPER_SAMPLE_RATE * 6, dtype=np.float32), WHISPER_SAMPLE_RATE)
    h_silent = check_sample_hygiene(
        VoiceSample("s1", str(silent), "This is a full spoken sentence with ten words.", "gold_user_edit", 6.0, "dev_recorder_flag")
    )
    assert h_silent.status == "quarantined"
    assert "silent_or_empty_audio" in h_silent.reasons

    # 60s continuous active ring buffer -> quarantined.
    ring = tmp_path / "ring60.wav"
    _write_modulated_wav(ring, secs=60.0, amp=0.08, seed=3)
    h_ring = check_sample_hygiene(
        VoiceSample("r1", str(ring), "Short sentence from a sixty second ring buffer.", "gold_user_edit", 30.0, "dev_recorder_flag")
    )
    assert h_ring.status == "quarantined"
    assert "unaligned_ring_buffer" in h_ring.reasons

    # 30.00s capped clip with 130 words (~4.3 w/s) -> exact_cap_truncation.
    capped = tmp_path / "capped30.wav"
    _write_modulated_wav(capped, secs=30.0, amp=0.10, seed=4)
    long_text = " ".join(f"word{i}" for i in range(130))
    h_cap = check_sample_hygiene(
        VoiceSample("c1", str(capped), long_text, "pseudo_large_model", 30.0, "voice_dataset")
    )
    assert h_cap.status == "quarantined"
    assert "exact_cap_truncation" in h_cap.reasons

    # Normal clean utterance with contractions ("let's start") -> clean (negative guard).
    clean = tmp_path / "clean.wav"
    _write_modulated_wav(clean, secs=5.0, amp=0.12, seed=5)
    h_clean = check_sample_hygiene(
        VoiceSample(
            "ok1",
            str(clean),
            "Sure, let's start with stage zero and it's still clean.",
            "gold_user_edit",
            5.0,
            "voice_dataset",
        )
    )
    assert h_clean.status == "clean"
    assert h_clean.reasons == ()
    assert h_clean.warnings == ()

    # Genuine single-letter stutter ("s sensible") -> needs_review.
    h_stutter = check_sample_hygiene(
        VoiceSample(
            "st1",
            str(clean),
            "We want to just do s sensible things for the user.",
            "pseudo_large_model",
            5.0,
            "voice_dataset",
        )
    )
    assert h_stutter.status == "needs_review"
    assert "stutter_or_duplicate_fragment" in h_stutter.warnings


def test_diagnose_alignment_detects_truncation_extra_audio_empty_decode_and_glued_typos() -> None:
    # Leading audio truncation (audio starts several words after reference begins).
    reasons, warnings, _, _ = diagnose_alignment(
        "Can we improve upon our local text model? I feel like it is pretty weak right now.",
        "Text model, I feel like it is pretty weak right now.",
        "gold_user_edit",
    )
    assert "leading_audio_truncated" in reasons

    # Empty ASR decode.
    reasons, _, _, _ = diagnose_alignment(
        "So we are able to run a job in GitLab.",
        "",
        "gold_user_edit",
    )
    assert "empty_asr_decode" in reasons

    # Multi-take / extra unrelated speech in clip.
    reasons, _, _, _ = diagnose_alignment(
        "What does this worktree add and why?",
        "What does this work tree add what does this work tree add and why did we create this branch earlier today?",
        "gold_user_edit",
    )
    assert "extra_audio_in_clip" in reasons

    # Missing-space typo ("commitand" vs "commit and") -> soft review warning, not hard quarantine.
    reasons, warnings, _, _ = diagnose_alignment(
        "Let's commitand push the current changes right now.",
        "Let's commit and push the current changes right now.",
        "gold_user_edit",
    )
    assert reasons == []
    assert "whitespace_typo_suspect" in warnings

    # Negative guard: legitimate 1-word domain correction on a clean gold clip passes cleanly.
    reasons, warnings, wer, _ = diagnose_alignment(
        "Okay, let's use the agent workflow then let's use whatever is already in main.",
        "Okay, let's use the atrium workflow then let's use whatever is already in main.",
        "gold_user_edit",
    )
    assert reasons == []
    assert warnings == []
    assert wer < 0.15

    # Spoken fillers ("um", "uh") stripped from reference text must NOT trigger false
    # high-WER or leading-truncation quarantine on clean pseudo clips.
    reasons, warnings, wer, _ = diagnose_alignment(
        "Run the unit tests before shipping.",
        "Um, uh, run the, erm, unit tests before shipping.",
        "pseudo_large_model",
    )
    assert reasons == []
    assert warnings == []
    assert wer == 0.0


def test_audit_dataset_reports_counts_without_asr(tmp_path: Path) -> None:
    hud = tmp_path / "hud"
    ds_dir = hud / "voice-dataset"
    clips_dir = ds_dir / "clips" / "2026-12"
    ds_dir.mkdir(parents=True)

    good = clips_dir / "good.wav"
    _write_modulated_wav(good, secs=4.0, seed=40)
    bad = clips_dir / "bad.wav"
    sf.write(str(bad), np.zeros(WHISPER_SAMPLE_RATE * 3, dtype=np.float32), WHISPER_SAMPLE_RATE)

    rows = [
        {
            "id": "good",
            "audioPath": "clips/2026-12/good.wav",
            "durationMs": 4000,
            "rawFinalText": "Run the fast test suite before finishing.",
            "labelQuality": "pseudo_large_model",
            "avgTokenProb": 0.95,
        },
        {
            "id": "bad",
            "audioPath": "clips/2026-12/bad.wav",
            "durationMs": 3000,
            "rawFinalText": "This audio file is actually completely silent.",
            "userCorrectedText": "This audio file is actually completely silent.",
            "labelQuality": "gold_user_edit",
        },
    ]
    (ds_dir / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    out_json = tmp_path / "audit.json"
    report = audit_dataset(hud_dir=hud, run_asr=False, output_json=out_json)
    assert out_json.is_file()
    assert report["counts"] == {
        "totalRaw": 2,
        "unique": 2,
        "duplicates": 0,
        "clean": 1,
        "needsReview": 0,
        "quarantined": 1,
    }


def test_excluded_from_training_skips_even_gold_clips(tmp_path: Path) -> None:
    hud = tmp_path / "hud"
    ds_dir = hud / "voice-dataset"
    clips_dir = ds_dir / "clips" / "2026-12"
    ds_dir.mkdir(parents=True)

    keep_wav = clips_dir / "keep.wav"
    excl_wav = clips_dir / "excl.wav"
    _write_modulated_wav(keep_wav, secs=4.0, seed=50)
    _write_modulated_wav(excl_wav, secs=4.2, seed=51)

    rows = [
        {
            "id": "keep",
            "audioPath": "clips/2026-12/keep.wav",
            "durationMs": 4000,
            "rawFinalText": "Keep this clean gold sample.",
            "userCorrectedText": "Keep this clean gold sample.",
            "labelQuality": "gold_user_edit",
        },
        {
            "id": "excl",
            "audioPath": "clips/2026-12/excl.wav",
            "durationMs": 4200,
            "rawFinalText": "Exclude this bad gold sample.",
            "userCorrectedText": "Exclude this bad gold sample.",
            "labelQuality": "gold_user_edit",
            "excludedFromTraining": True,
        },
    ]
    (ds_dir / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    samples = collect_samples(hud_dir=hud)
    assert [s.clip_id for s in samples] == ["keep"]

