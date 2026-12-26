"""Unit tests for the standalone whisper-lora pipeline (no network/model downloads required)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import soundfile as sf

from whisper_lora.dataset import (
    WHISPER_SAMPLE_RATE,
    collect_samples,
    expand_weighted_samples,
    split_train_val,
    trim_silence,
)
from whisper_lora.evaluate import compute_wer_cer, evaluate_promotion_gate
from whisper_lora.export_ggml import (
    GGML_MAGIC,
    map_hf_key_to_ggml,
    read_ggml_header_assets,
    write_ggml_model,
)
from whisper_lora.tiering import AdaptationTier, DatasetSummary, select_training_plan


def _write_tone_wav(path: Path, speech_secs: float = 1.5, pad_silence_secs: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, speech_secs, int(WHISPER_SAMPLE_RATE * speech_secs), endpoint=False)
    tone = (0.15 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    if pad_silence_secs > 0:
        pad = np.zeros(int(WHISPER_SAMPLE_RATE * pad_silence_secs), dtype=np.float32)
        pcm = np.concatenate([pad, tone, pad])
    else:
        pcm = tone
    sf.write(str(path), pcm, WHISPER_SAMPLE_RATE, subtype="PCM_16")


def test_tiering_scales_safely_with_user_data_volume() -> None:
    # Tier 0: too little data -> do not train unless forced
    s0 = DatasetSummary(total_clips=12, gold_clips=4, silver_clips=2, pseudo_clips=6, total_speech_secs=80.0)
    p0 = select_training_plan(s0)
    assert p0.tier == AdaptationTier.VOCAB_ONLY
    assert not p0.trainable
    assert not p0.supports_large_v3_turbo

    p0_forced = select_training_plan(s0, force=True)
    assert p0_forced.trainable
    assert p0_forced.lora_rank == 4

    # Tier 1: 50 pseudo clips (even with 0 flags!) -> conservative small.en r=4
    s1 = DatasetSummary(total_clips=55, gold_clips=0, silver_clips=0, pseudo_clips=55, total_speech_secs=350.0)
    p1 = select_training_plan(s1)
    assert p1.tier == AdaptationTier.SMALL_CONSERVATIVE
    assert p1.trainable
    assert p1.lora_rank == 4
    assert p1.target_modules == ("q_proj", "v_proj")
    assert p1.gold_weight == 4

    # Tier 1 via high-gold shortcut (15 gold + 30 total)
    s1_gold = DatasetSummary(total_clips=32, gold_clips=16, silver_clips=4, pseudo_clips=12, total_speech_secs=220.0)
    assert select_training_plan(s1_gold).tier == AdaptationTier.SMALL_CONSERVATIVE

    # Tier 2: moderate dataset -> standard small.en r=8
    s2 = DatasetSummary(total_clips=180, gold_clips=20, silver_clips=10, pseudo_clips=150, total_speech_secs=1200.0)
    p2 = select_training_plan(s2)
    assert p2.tier == AdaptationTier.SMALL_STANDARD
    assert p2.lora_rank == 8
    assert not p2.supports_large_v3_turbo

    # Tier 3: rich dataset -> full personal + supports large-v3-turbo
    s3 = DatasetSummary(total_clips=350, gold_clips=40, silver_clips=20, pseudo_clips=290, total_speech_secs=2400.0)
    p3 = select_training_plan(s3, requested_model="openai/whisper-large-v3-turbo")
    assert p3.tier == AdaptationTier.FULL_PERSONAL
    assert p3.supports_large_v3_turbo
    assert p3.epochs == 2


def test_dataset_ingestion_filtering_trimming_and_weighted_split(tmp_path: Path) -> None:
    hud = tmp_path / "hud"
    ds_dir = hud / "voice-dataset"
    clips_dir = ds_dir / "clips" / "2026-12"
    manifest = ds_dir / "manifest.jsonl"
    ds_dir.mkdir(parents=True)

    rows = []
    # 6 gold clips + 6 good pseudo clips + 1 low-confidence pseudo clip that must be filtered out
    for i in range(6):
        wav = clips_dir / f"gold-{i}.wav"
        _write_tone_wav(wav, speech_secs=1.8)
        rows.append(
            {
                "id": f"gold-{i}",
                "audioPath": f"clips/2026-12/gold-{i}.wav",
                "durationMs": 1800,
                "rawFinalText": f"wrong phrase {i}",
                "userCorrectedText": f"context router {i}",
                "labelQuality": "gold_user_edit",
                "avgTokenProb": 0.40,  # Gold must NEVER be dropped for low Whisper prob!
            }
        )
    for i in range(6):
        wav = clips_dir / f"pseudo-{i}.wav"
        _write_tone_wav(wav, speech_secs=2.0)
        rows.append(
            {
                "id": f"pseudo-{i}",
                "audioPath": f"clips/2026-12/pseudo-{i}.wav",
                "durationMs": 2000,
                "rawFinalText": f"clean accepted speech {i}",
                "labelQuality": "pseudo_large_model",
                "avgTokenProb": 0.91,
            }
        )
    noisy_wav = clips_dir / "noisy.wav"
    _write_tone_wav(noisy_wav, speech_secs=1.5)
    rows.append(
        {
            "id": "noisy-pseudo",
            "audioPath": "clips/2026-12/noisy.wav",
            "durationMs": 1500,
            "rawFinalText": "mumbled uncertain text",
            "labelQuality": "pseudo_large_model",
            "avgTokenProb": 0.42,
        }
    )
    yt_wav = clips_dir / "yt-fix.wav"
    _write_tone_wav(yt_wav, speech_secs=2.0)
    rows.append(
        {
            "id": "yt-system-gold",
            "audioPath": "clips/2026-12/yt-fix.wav",
            "durationMs": 2000,
            "speakerId": "system_audio",
            "appCategory": "record_correction:YouTube",
            "rawFinalText": "Today we build a Tory app.",
            "userCorrectedText": "Today we build a Tauri app.",
            "labelQuality": "gold_user_edit",
        }
    )
    yt_flag_wav = clips_dir / "yt-flag.wav"
    _write_tone_wav(yt_flag_wav, speech_secs=2.0)
    rows.append(
        {
            "id": "yt-unfixed-flag",
            "audioPath": "clips/2026-12/yt-flag.wav",
            "durationMs": 2000,
            "speakerId": "system_audio",
            "appCategory": "record_flag:YouTube",
            "rawFinalText": "Today we build a Tory app.",
            "labelQuality": "pseudo_large_model",
        }
    )
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Also create a dev-recorder clip and a flag with only a bug note (flag must be skipped).
    dev_clip = hud / "dev-recorder" / "clips" / "c1"
    _write_tone_wav(dev_clip / "processed.wav", speech_secs=2.0, pad_silence_secs=5.0)
    (dev_clip / "meta.json").write_text(
        json.dumps({"id": "c1", "finalText": "Yeah, let's make this.", "audioSecs": 12.0}),
        encoding="utf-8",
    )
    dev_flag = hud / "dev-recorder" / "flags" / "f1"
    _write_tone_wav(dev_flag / "processed.wav", speech_secs=2.0)
    (dev_flag / "manifest.json").write_text(
        json.dumps({"id": "f1", "note": "dictation cut off", "typedText": "cut off"}),
        encoding="utf-8",
    )

    samples = collect_samples(hud_dir=hud, include_dev_recorder=True, min_pseudo_prob=0.70)
    ids = {s.clip_id for s in samples}
    assert "noisy-pseudo" not in ids
    assert "yt-system-gold" not in ids
    assert "yt-unfixed-flag" not in ids
    assert "devflag-f1" not in ids
    assert "devclip-c1" in ids
    assert len(samples) == 13  # 6 gold + 6 pseudo + 1 dev clip

    # Opting into system audio includes corrected YouTube gold clips, never un-fixed record_flag clips.
    with_sys = collect_samples(
        hud_dir=hud, include_dev_recorder=True, include_system_audio=True, min_pseudo_prob=0.70
    )
    sys_ids = {s.clip_id for s in with_sys}
    assert "yt-system-gold" in sys_ids
    assert "yt-unfixed-flag" not in sys_ids

    # Silence trimming strips 10s of empty ring padding down to ~2.5s.
    raw_audio, sr = sf.read(str(dev_clip / "processed.wav"), dtype="float32")
    trimmed = trim_silence(raw_audio, sr)
    assert len(trimmed) / sr < 3.0
    assert len(trimmed) / sr >= 1.8

    # Stratified split preserves both gold & pseudo in val and has zero overlap.
    train, val = split_train_val(samples, val_ratio=0.20)
    assert {s.clip_id for s in train}.isdisjoint({s.clip_id for s in val})
    assert any(s.quality == "gold_user_edit" for s in val)
    assert any(s.quality == "pseudo_large_model" for s in val)

    plan = select_training_plan(
        DatasetSummary(total_clips=55, gold_clips=6, silver_clips=0, pseudo_clips=49, total_speech_secs=400.0)
    )
    weighted = expand_weighted_samples(train, plan)
    gold_in_train = sum(1 for s in train if s.quality == "gold_user_edit")
    gold_in_weighted = sum(1 for s in weighted if s.quality == "gold_user_edit")
    assert gold_in_weighted == gold_in_train * plan.gold_weight


def test_wer_and_promotion_regression_gate() -> None:
    wer, cer = compute_wer_cer(
        ["How is the Anchor Pill working?"],
        ["how is the anchor pill working"],
    )
    assert wer == 0.0
    assert cer == 0.0

    # Good personal gain + safe canary -> promote
    ok = evaluate_promotion_gate(
        personal_base_wer=0.14,
        personal_lora_wer=0.09,
        canary_base_wer=0.05,
        canary_lora_wer=0.055,
    )
    assert ok.promote

    # Canary regressed too much -> reject even if personal improved!
    bad_canary = evaluate_promotion_gate(
        personal_base_wer=0.14,
        personal_lora_wer=0.06,
        canary_base_wer=0.05,
        canary_lora_wer=0.08,
    )
    assert not bad_canary.promote

    # No meaningful personal improvement -> reject
    flat = evaluate_promotion_gate(
        personal_base_wer=0.10,
        personal_lora_wer=0.099,
        canary_base_wer=0.05,
        canary_lora_wer=0.05,
    )
    assert not flat.promote


def test_ggml_key_mapping_and_binary_roundtrip(tmp_path: Path) -> None:
    assert map_hf_key_to_ggml("model.encoder.conv1.weight") == "encoder.conv1.weight"
    assert map_hf_key_to_ggml("model.encoder.embed_positions.weight") == "encoder.positional_embedding"
    assert (
        map_hf_key_to_ggml("model.decoder.layers.3.encoder_attn.v_proj.weight")
        == "decoder.blocks.3.cross_attn.value.weight"
    )
    assert (
        map_hf_key_to_ggml("model.encoder.layers.0.fc1.bias") == "encoder.blocks.0.mlp.0.bias"
    )
    assert map_hf_key_to_ggml("proj_out.weight") is None

    out = tmp_path / "tiny-test.bin"
    hparams = (51864, 1500, 16, 2, 1, 448, 16, 2, 1, 80, 1)
    mel = np.zeros((80, 201), dtype=np.float32)
    vocab = [b"hello", b" world"]
    tensors = {
        "encoder.positional_embedding": np.ones((1500, 16), dtype=np.float32),
        "encoder.conv1.bias": np.zeros((16,), dtype=np.float32),
        "decoder.blocks.0.attn.query.weight": np.ones((16, 16), dtype=np.float32),
    }
    count = write_ggml_model(out, hparams, mel, vocab, tensors, use_f16=True)
    assert count == 3

    read_hp, read_mel, read_vocab = read_ggml_header_assets(out)
    assert read_hp == hparams
    assert read_mel.shape == (80, 201)
    assert read_vocab == vocab

    # Verify exact GGML tensor headers: positional_embedding stays f32, conv1.bias is 2D (1, 16) f32,
    # and 2D projection weight is stored as f16 with reversed dims.
    with out.open("rb") as f:
        assert struct.unpack("<I", f.read(4))[0] == GGML_MAGIC
        f.seek(44, 1)
        nm, nf = struct.unpack("<2i", f.read(8))
        f.seek(nm * nf * 4, 1)
        nv = struct.unpack("<i", f.read(4))[0]
        for _ in range(nv):
            l = struct.unpack("<i", f.read(4))[0]
            f.seek(l, 1)

        parsed = {}
        while True:
            hdr = f.read(12)
            if len(hdr) < 12:
                break
            nd, nl, ft = struct.unpack("<3i", hdr)
            dims = struct.unpack(f"<{nd}i", f.read(4 * nd))
            name = f.read(nl).decode("utf-8")
            ne = int(np.prod(dims))
            f.seek(ne * (4 if ft == 0 else 2), 1)
            parsed[name] = (dims, ft)

    assert parsed["encoder.positional_embedding"] == ((16, 1500), 0)
    assert parsed["encoder.conv1.bias"] == ((1, 16), 0)
    assert parsed["decoder.blocks.0.attn.query.weight"] == ((16, 16), 1)


def test_low_memory_profile_downgrades_large_model_and_gates_low_ram() -> None:
    from whisper_lora.resources import (
        SystemResources,
        parse_linux_meminfo,
        parse_macos_vm_stat,
        select_memory_profile,
    )

    vm_sample = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                     4077.
Pages active:                                 930048.
Pages inactive:                               881175.
Pages speculative:                             47580.
Pages purgeable:                                   0.
"""
    avail = parse_macos_vm_stat(vm_sample, 64 * 1024**3)
    assert 13.5 < avail < 15.0

    tot_lin, avail_lin = parse_linux_meminfo(
        "MemTotal:       16777216 kB\nMemAvailable:    4194304 kB\n"
    )
    assert abs(tot_lin - 16.0) < 0.01
    assert abs(avail_lin - 4.0) < 0.01

    # 8 GB Mac with 3.0 GB available -> low-memory small.en fits, large-v3-turbo auto-downgrades.
    mac_8gb = SystemResources("Darwin", 8.0, 3.0, 8, True, 300.0)
    prof = select_memory_profile(
        mac_8gb,
        requested_model="openai/whisper-large-v3-turbo",
        device="mps",
        memory_mode="auto",
        background=True,
    )
    assert prof.mode == "low_memory"
    assert prof.effective_model == "openai/whisper-small.en"
    assert prof.downgraded_from_model == "openai/whisper-large-v3-turbo"
    assert prof.base_dtype == "bfloat16"
    assert prof.batch_size == 1
    assert prof.grad_accum_steps == 8
    assert prof.gradient_checkpointing is True
    assert prof.mps_memory_fraction == 0.45
    assert prof.step_sleep_ms == 60
    assert prof.fits_in_memory is True

    # Critically low RAM (1.2 GB free) -> refuses to train to prevent desktop swap/stutter.
    starved = SystemResources("Darwin", 8.0, 1.2, 8, True, 300.0)
    prof_starved = select_memory_profile(
        starved,
        requested_model="openai/whisper-small.en",
        device="mps",
        memory_mode="low",
        background=True,
    )
    assert prof_starved.fits_in_memory is False


def test_background_readiness_gates_and_launchd_plist(tmp_path: Path) -> None:
    import plistlib

    from whisper_lora.background import (
        BackgroundPolicy,
        evaluate_background_readiness,
        render_launchd_plist,
    )
    from whisper_lora.resources import SystemResources

    summary = DatasetSummary(
        total_clips=80, gold_clips=10, silver_clips=5, pseudo_clips=65, total_speech_secs=500.0
    )
    good_res = SystemResources("Darwin", 16.0, 6.0, 8, True, 240.0)
    policy = BackgroundPolicy(min_idle_secs=120.0, min_quiet_hud_secs=120.0)

    # All gates green -> ready
    ok = evaluate_background_readiness(summary, good_res, {}, policy, hud_quiet_secs=300.0)
    assert ok.should_run is True

    # On battery -> skip
    batt_res = SystemResources("Darwin", 16.0, 6.0, 8, False, 240.0)
    assert evaluate_background_readiness(summary, batt_res, {}, policy, hud_quiet_secs=300.0).should_run is False

    # User actively typing -> skip
    active_res = SystemResources("Darwin", 16.0, 6.0, 8, True, 15.0)
    assert evaluate_background_readiness(summary, active_res, {}, policy, hud_quiet_secs=300.0).should_run is False

    # Recent HUD dictation -> skip
    assert evaluate_background_readiness(summary, good_res, {}, policy, hud_quiet_secs=20.0).should_run is False

    # Not enough new clips since last run -> skip, unless +5 gold arrived
    prev_small_delta = {"last_trained_total_clips": 70, "last_trained_gold_clips": 8}
    assert (
        evaluate_background_readiness(summary, good_res, prev_small_delta, policy, hud_quiet_secs=300.0).should_run
        is False
    )
    prev_gold_delta = {"last_trained_total_clips": 75, "last_trained_gold_clips": 5}
    assert (
        evaluate_background_readiness(summary, good_res, prev_gold_delta, policy, hud_quiet_secs=300.0).should_run
        is True
    )

    # LaunchAgent plist sets background QoS + nice 19 + low priority IO
    plist_bytes = render_launchd_plist(
        project_dir=tmp_path / "proj",
        work_dir=tmp_path / "work",
        interval_secs=3600,
    )
    parsed = plistlib.loads(plist_bytes)
    assert parsed["Nice"] == 19
    assert parsed["LowPriorityBackgroundIO"] is True
    assert parsed["ProcessType"] == "Background"
    assert parsed["RunAtLoad"] is False
    assert parsed["StartInterval"] == 3600

