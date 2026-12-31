"""Unit & integration tests for Stage 2 cross-platform Parakeet TDT decoder_joint LoRA.

Pure-NumPy tests run even in minimal CI environments (`pytest numpy soundfile jiwer` without
torch/onnx), while PyTorch and ONNX tests run automatically when installed locally.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from voice_lora.dataset import VoiceSample
from voice_lora.parakeet_mel import (
    NEMO_N_MELS,
    ParakeetVocab,
    extract_nemo_128_mel_features,
)
from voice_lora.parakeet_onnx import (
    _dequantize_per_col_int8,
    _infer_template_qmax,
    _quantize_per_col_int8,
    audio_cache_key,
    load_cached_encoder_features,
)
from voice_lora.parakeet_train import (
    ParakeetTrainConfig,
    _disjoint_train_val_split,
    _prepare_encoded_items,
    check_promotion_gate,
    compute_wer_pair,
    inspect_parakeet_readiness,
    train_parakeet_decoder_lora,
)


def test_nemo_128_mel_shape_normalization_and_masked_tail():
    # 1.0s 440 Hz sine wave -> valid_frames = 100, n_frames = 101
    t = np.arange(16_000, dtype=np.float32)
    pcm = 0.25 * np.sin(2.0 * np.pi * 440.0 * t / 16_000.0).astype(np.float32)
    feats, valid_frames = extract_nemo_128_mel_features(pcm)
    assert valid_frames == 100
    assert feats.shape == (1, NEMO_N_MELS, 101)
    assert np.all(np.isfinite(feats))
    # Trailing masked frame must be exactly zero.
    assert np.all(feats[0, :, valid_frames] == 0.0)
    # Active frames are per-bin zero-mean normalized.
    means = feats[0, :, :valid_frames].mean(axis=1)
    assert np.max(np.abs(means)) < 1e-3


def test_parakeet_vocab_parse_encode_decode_and_unknown_char_safety():
    sample = (
        "<unk> 0\n"
        "\u2581Hello 1\n"
        "\u2581M 2\n"
        "C 3\n"
        "P 4\n"
        "\u2581world 5\n"
        "\u2581don 6\n"
        "' 7\n"
        "t 8\n"
        "\u2581 9\n"
        "<blk> 10\n"
    )
    vocab = ParakeetVocab.parse(sample)
    assert vocab.blank_idx == 10
    assert vocab.vocab_size == 11
    ids = vocab.encode("Hello MCP world")
    assert ids == [1, 2, 3, 4, 5]
    assert vocab.decode(ids) == "Hello MCP world"
    # Unrepresentable emoji or em-dash flanked by spaces must NOT emit stray bare-space token 9.
    assert vocab.encode("Hello 🚀 world") == [1, 5]
    assert vocab.encode("Hello \u2014 world") == [1, 5]
    # Typographic smart apostrophe must normalize to ASCII "'" instead of being dropped.
    assert vocab.encode("don\u2019t") == vocab.encode("don't") == [6, 7, 8]
    assert vocab.decode(vocab.encode("don\u2019t")) == "don't"


def test_encoder_cache_key_tracks_encoder_and_recovers_from_corrupt_npy(tmp_path: Path):
    import soundfile as sf

    wav = tmp_path / "clip.wav"
    t = np.arange(8_000, dtype=np.float32)
    pcm = (0.2 * np.sin(2.0 * np.pi * 440.0 * t / 16_000.0)).astype(np.float32)
    sf.write(str(wav), pcm, 16_000)

    enc_a = tmp_path / "enc_a.onnx"
    enc_b = tmp_path / "enc_b.onnx"
    enc_a.write_bytes(b"encoder-v1")
    enc_b.write_bytes(b"encoder-v2-different-size")
    assert audio_cache_key(wav, encoder_path=enc_a) != audio_cache_key(wav, encoder_path=enc_b)

    # Corrupt and wrong-shape .npy files return None instead of raising or dropping clips.
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cache_file = cache_dir / f"{audio_cache_key(wav, trim=True, encoder_path=enc_a)}.npy"
    cache_file.write_bytes(b"not-a-valid-npy-file")
    assert load_cached_encoder_features(cache_file) is None

    bad_shape = tmp_path / "bad_shape.npy"
    np.save(str(bad_shape), np.zeros((1, 16, 4), dtype=np.float32))
    assert load_cached_encoder_features(bad_shape) is None

    class _StubEncoder:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, _outputs, _inputs):
            self.calls += 1
            return np.ones((1, 1024, 6), dtype=np.float32), np.array([6], dtype=np.int64)

    vocab = ParakeetVocab.parse("<unk> 0\n\u2581hello 1\n<blk> 2\n")
    stub = _StubEncoder()
    sample = VoiceSample("c1", str(wav), "hello", "gold_user_edit", 0.5, "dictation")
    items = _prepare_encoded_items([sample], stub, vocab, cache_dir, encoder_path=enc_a)
    assert len(items) == 1
    assert stub.calls == 1
    assert items[0]["features"].shape == (1, 1024, 6)
    # Second call hits the repaired cache cleanly without calling the encoder again.
    items2 = _prepare_encoded_items([sample], stub, vocab, cache_dir, encoder_path=enc_a)
    assert len(items2) == 1
    assert stub.calls == 1


def test_train_parakeet_enforces_readiness_gate_unless_forced(tmp_path: Path):
    pytest.importorskip("torch")
    for fn in ("encoder-model.int8.onnx", "decoder_joint-model.int8.onnx", "vocab.txt"):
        (tmp_path / fn).write_bytes(b"dummy")
    few = [
        VoiceSample("g0", str(tmp_path / "g0.wav"), "hello", "gold_user_edit", 2.0, "dictation")
    ]
    cfg = ParakeetTrainConfig(output_dir=tmp_path / "out", model_dir=tmp_path, force=False)
    with pytest.raises(ValueError, match="Need at least"):
        train_parakeet_decoder_lora(few, cfg)


def test_per_column_int8_quantize_roundtrip_accuracy():
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.4, size=(64, 32)).astype(np.float32)
    q, scale, zp = _quantize_per_col_int8(w)
    assert q.dtype == np.int8
    assert scale.shape == (32,)
    assert zp.shape == (32,)
    rec = _dequantize_per_col_int8(q, scale, zp)
    # Max quantization error <= half a step (~max_abs / 254)
    assert float(np.max(np.abs(w - rec))) < 0.02

    # 7-bit reduce_range ([-64, 64], used by sherpa-onnx for x86 AVX2 safety) must round-trip bit-exact
    q64, scale64, zp64 = _quantize_per_col_int8(w, q_max=64)
    assert _infer_template_qmax(q64) == 64
    assert _infer_template_qmax(q) == 127
    assert int(np.max(np.abs(q64.astype(np.int32)))) <= 64
    w64 = _dequantize_per_col_int8(q64, scale64, zp64)
    q64_rt, scale64_rt, zp64_rt = _quantize_per_col_int8(w64, q_max=_infer_template_qmax(q64))
    w64_rt = _dequantize_per_col_int8(q64_rt, scale64_rt, zp64_rt)
    assert np.array_equal(q64, q64_rt)
    assert np.allclose(w64, w64_rt, atol=1e-6)


def test_disjoint_train_val_split_never_leaks_train_clips_into_val(tmp_path: Path):
    two = [
        VoiceSample(f"c{i}", str(tmp_path / f"c{i}.wav"), f"text {i}", "gold_user_edit", 2.0, "dictation")
        for i in range(2)
    ]
    tr, va = _disjoint_train_val_split(two, val_ratio=0.15, seed="tiny-2")
    assert len(tr) == 1 and len(va) == 1
    assert {s.clip_id for s in tr}.isdisjoint({s.clip_id for s in va})

    # Single-clip dataset must NOT duplicate the sole clip into val.
    one = two[:1]
    tr1, va1 = _disjoint_train_val_split(one, val_ratio=0.15, seed="tiny-1")
    assert len(tr1) == 1 and len(va1) == 0


def test_promotion_gate_enforces_improvement_and_canary_anti_forgetting():
    ok, _ = check_promotion_gate(
        val_base_wer=0.18,
        val_personal_wer=0.12,
        canary_base_wer=0.05,
        canary_personal_wer=0.055,
    )
    assert ok

    # Rejects insufficient improvement on val
    ok_flat, reason_flat = check_promotion_gate(
        val_base_wer=0.10,
        val_personal_wer=0.099,
        min_wer_improvement=0.005,
    )
    assert not ok_flat
    assert "improvement" in reason_flat

    # Rejects canary catastrophic forgetting even when val improves
    ok_forgot, reason_forgot = check_promotion_gate(
        val_base_wer=0.20,
        val_personal_wer=0.10,
        canary_base_wer=0.05,
        canary_personal_wer=0.08,
        max_canary_regression=0.01,
    )
    assert not ok_forgot
    assert "canary" in reason_forgot

    # Rejects empty validation set even when min_wer_improvement == 0.0 (--force)
    ok_empty, reason_empty = check_promotion_gate(
        val_base_wer=0.0,
        val_personal_wer=0.0,
        min_wer_improvement=0.0,
        val_sample_count=0,
    )
    assert not ok_empty
    assert "no held-out validation" in reason_empty


def test_compute_wer_pair_normalizes_case_and_punctuation():
    assert compute_wer_pair(["Hello, world!"], ["hello world"]) == 0.0
    assert compute_wer_pair(["All the MCP tools"], ["All the MPP tools"]) == pytest.approx(0.25)


def test_inspect_parakeet_readiness_reports_missing_assets_and_gold_gate(tmp_path: Path):
    samples = [
        VoiceSample("c1", str(tmp_path / "a.wav"), "hello", "gold_user_edit", 2.0, "dictation")
    ]
    res = inspect_parakeet_readiness(samples, model_dir=tmp_path)
    assert not res["assets_ready"]
    assert not res["trainable"]

    # Create dummy assets
    for fn in ("encoder-model.int8.onnx", "decoder_joint-model.int8.onnx", "vocab.txt"):
        (tmp_path / fn).write_bytes(b"dummy")
    res2 = inspect_parakeet_readiness(samples, model_dir=tmp_path)
    assert res2["assets_ready"]
    assert not res2["trainable"]

    # Enough clips + gold clips -> trainable
    many = [
        VoiceSample(f"g{i}", str(tmp_path / f"g{i}.wav"), "hello", "gold_user_edit", 3.0, "dictation")
        for i in range(4)
    ] + [
        VoiceSample(f"p{i}", str(tmp_path / f"p{i}.wav"), "world", "pseudo_large_model", 3.0, "dictation")
        for i in range(12)
    ]
    res3 = inspect_parakeet_readiness(many, model_dir=tmp_path)
    assert res3["trainable"]
    assert "Ready for Stage 2" in res3["reason"]


def test_torch_lora_duration_freeze_tdt_loss_and_kl_anchor():
    torch = pytest.importorskip("torch")
    from voice_lora.parakeet_tdt import (
        ParakeetDecoderJoint,
        kl_anchor_loss,
        select_parakeet_device,
        tdt_loss_single,
    )

    assert select_parakeet_device("cpu") == torch.device("cpu")

    torch.manual_seed(0)
    # Small synthetic Parakeet-shaped decoder_joint for ultra-fast deterministic unit testing.
    model = ParakeetDecoderJoint(
        vocab_size=16,  # blank_idx = 15
        num_durations=5,
        enc_dim=32,
        pred_hidden=24,
        joint_dim=24,
        lstm_layers=2,
    )
    enc = torch.randn(1, 32, 12)
    target_ids = torch.tensor([2, 5, 7], dtype=torch.long)
    sos_targets = torch.tensor([[15, 2, 5, 7]], dtype=torch.long)

    with torch.no_grad():
        base_logits, _, _ = model(enc, sos_targets)
        base_dur_rows = model.joint_out.weight[16:].detach().clone()

    trainable = model.apply_lora(rank=4, alpha=8.0, dropout=0.0, freeze_duration_head=True)
    assert trainable > 0

    # Zero-init LoRA must produce exact base logits at step 0 -> KL == 0.0.
    logits0, _, _ = model(enc, sos_targets)
    assert torch.allclose(logits0, base_logits, atol=1e-5)
    kl0 = kl_anchor_loss(logits0, base_logits, vocab_size=16)
    assert float(kl0.item()) < 1e-6

    # Optimization step must reduce TDT loss while keeping the 5 duration rows strictly frozen!
    loss0 = float(tdt_loss_single(logits0[0], target_ids, blank_idx=15).item())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-2)
    for _ in range(10):
        opt.zero_grad()
        model.set_lora_enabled(False)
        with torch.no_grad():
            ref_logits, _, _ = model(enc, sos_targets)
        model.set_lora_enabled(True)
        adapt_logits, _, _ = model(enc, sos_targets)
        loss = tdt_loss_single(adapt_logits[0], target_ids, blank_idx=15) + 0.3 * kl_anchor_loss(
            adapt_logits, ref_logits, vocab_size=16
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        logits1, _, _ = model(enc, sos_targets)
        loss1 = float(tdt_loss_single(logits1[0], target_ids, blank_idx=15).item())
        assert loss1 < loss0, f"expected TDT loss to decrease ({loss0:.4f} -> {loss1:.4f})"

        # Merged model must match LoRA forward pass identically AND keep duration rows 16..21
        # of `joint_out.weight` strictly frozen bit-for-bit.
        merged = model.merge_lora()
        assert torch.equal(merged.joint_out.weight[16:], base_dur_rows)
        merged_logits, _, _ = merged(enc, sos_targets)
        assert torch.allclose(merged_logits, logits1, atol=1e-4)

        # Cached frozen-LSTM `forward_prediction` + `forward_joint` matches full `model(...)`
        pred_out, _, _ = model.forward_prediction(sos_targets, dtype=enc.dtype)
        model.set_lora_enabled(False)
        ref_full, _, _ = model(enc, sos_targets)
        ref_cached = model.forward_joint(enc, pred_out)
        assert torch.allclose(ref_full, ref_cached, atol=1e-6)
        model.set_lora_enabled(True)
        adapt_full, _, _ = model(enc, sos_targets)
        adapt_cached = model.forward_joint(enc, pred_out)
        assert torch.allclose(adapt_full, adapt_cached, atol=1e-6)


def test_lora_preserves_model_device_and_dtype_when_applied_after_to():
    torch = pytest.importorskip("torch")
    from voice_lora.parakeet_tdt import ParakeetDecoderJoint

    # 1. Dtype preservation on CPU (runs everywhere, including CPU-only CI)
    m64 = ParakeetDecoderJoint(
        vocab_size=16, num_durations=5, enc_dim=16, pred_hidden=12, joint_dim=12, lstm_layers=1
    ).to(dtype=torch.float64)
    m64.apply_lora(rank=4, alpha=8.0, dropout=0.0, freeze_duration_head=True)
    for name, p in m64.named_parameters():
        if "lora_" in name:
            assert p.dtype == torch.float64, f"{name} lost float64 dtype ({p.dtype})"

    # 2. Non-CPU device preservation via PyTorch 'meta' device (always available)
    m_meta = ParakeetDecoderJoint(
        vocab_size=16, num_durations=5, enc_dim=16, pred_hidden=12, joint_dim=12, lstm_layers=1
    ).to("meta")
    m_meta.apply_lora(rank=4, alpha=8.0, dropout=0.0, freeze_duration_head=True)
    for name, p in m_meta.named_parameters():
        if "lora_" in name:
            assert p.device.type == "meta", f"{name} created on {p.device} instead of meta"

    # 3. Live accelerator check (MPS or CUDA when available)
    accel = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else (torch.device("mps") if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else None)
    )
    if accel is not None:
        m_acc = ParakeetDecoderJoint(
            vocab_size=16, num_durations=5, enc_dim=16, pred_hidden=12, joint_dim=12, lstm_layers=1
        ).to(accel)
        m_acc.apply_lora(rank=4, alpha=8.0, dropout=0.0, freeze_duration_head=True)
        enc = torch.randn(1, 16, 6, device=accel)
        sos = torch.tensor([[15, 2, 5]], dtype=torch.long, device=accel)
        logits, _, _ = m_acc(enc, sos)
        assert logits.device.type == accel.type
        assert torch.isfinite(logits).all()


def test_load_voice_dataset_manifest_skips_excluded_pseudo_but_keeps_gold(tmp_path: Path) -> None:
    import json
    import soundfile as sf
    from voice_lora.dataset import load_voice_dataset_manifest

    wav_path = tmp_path / "clips" / "sample.wav"
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav_path), np.zeros(16_000, dtype=np.float32), 16_000)

    records = [
        {
            "id": "clean-pseudo",
            "audioPath": "clips/sample.wav",
            "rawFinalText": "Ship the release today.",
            "labelQuality": "pseudo_large_model",
            "avgTokenProb": 0.94,
            "durationMs": 1000,
        },
        {
            "id": "excluded-backspaced",
            "audioPath": "clips/sample.wav",
            "rawFinalText": "Make sure things don't work.",
            "labelQuality": "pseudo_large_model",
            "avgTokenProb": 0.96,
            "durationMs": 1000,
            "excludedFromPseudo": True,
            "exclusionReason": "auto_heavy_backspace",
        },
        {
            "id": "gold-override",
            "audioPath": "clips/sample.wav",
            "rawFinalText": "Make sure things don't work.",
            "userCorrectedText": "Make sure things still work.",
            "labelQuality": "gold_user_edit",
            "durationMs": 1000,
            "excludedFromPseudo": True,
        },
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    samples = load_voice_dataset_manifest(tmp_path)
    ids = [s.clip_id for s in samples]
    assert ids == ["clean-pseudo", "gold-override"]
    assert samples[1].text == "Make sure things still work."


def test_discover_builtin_oss_canary_samples_and_progress_jsonl(capsys):
    import json

    from voice_lora.parakeet_train import (
        discover_builtin_oss_canary_samples,
        emit_progress_jsonl,
    )

    canary = discover_builtin_oss_canary_samples()
    assert len(canary) >= 10
    assert all(Path(s.audio_path).is_file() and s.text.strip() for s in canary)

    emit_progress_jsonl(
        enabled=True,
        kind="eval",
        percent=137.4,  # clamped to 100
        phase="Scoring canary",
        message="Canary 10/10",
    )
    emit_progress_jsonl(
        enabled=False,
        kind="eval",
        percent=10,
        phase="Silent",
        message="Should not emit",
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = [ln for ln in captured.err.splitlines() if ln.strip()]
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload == {
        "event": "progress",
        "kind": "eval",
        "percent": 100,
        "phase": "Scoring canary",
        "message": "Canary 10/10",
    }


def test_filler_invariant_wer_blocks_filler_only_promotion_and_preserves_real_words():
    from voice_lora.parakeet_train import _normalize_wer_text

    refs = ["Run the unit tests and open the summary report"]
    base_hyps = ["Um, run the, uh, unit tests and erm open the summary report"]
    pers_hyps = ["Run the unit tests and open the summary report"]

    # Raw WER sees a fake huge improvement from dropping "um"/"uh"/"erm".
    raw_base = compute_wer_pair(refs, base_hyps, strip_fillers=False)
    raw_pers = compute_wer_pair(refs, pers_hyps, strip_fillers=False)
    assert raw_base > 0.25
    assert raw_pers == 0.0

    # Filler-invariant WER scores both identically -> promotion gate rejects filler-only gains.
    fi_base = compute_wer_pair(refs, base_hyps, strip_fillers=True)
    fi_pers = compute_wer_pair(refs, pers_hyps, strip_fillers=True)
    assert fi_base == 0.0
    assert fi_pers == 0.0
    ok, reason = check_promotion_gate(
        val_base_wer=fi_base,
        val_personal_wer=fi_pers,
        min_wer_improvement=0.005,
        val_sample_count=1,
    )
    assert not ok
    assert "improvement" in reason

    # Negative guard: real words containing filler substrings ("um", "uh", "erm", "mm")
    # must NEVER be altered or dropped.
    guarded = "Umbrella summary museum hub mumble terminal human"
    assert _normalize_wer_text(guarded, strip_fillers=True) == guarded.lower()
    assert compute_wer_pair(["Open the umbrella summary"], ["Open the umbrella summery"], strip_fillers=True) == pytest.approx(0.25)


def test_filter_quarantined_encoded_items_drops_misaligned_and_keeps_clean_and_review():
    from voice_lora.parakeet_train import filter_quarantined_encoded_items

    def _item(clip_id: str, ref: str, quality: str, hyp: str) -> dict:
        return {
            "sample": VoiceSample(clip_id, f"/tmp/{clip_id}.wav", ref, quality, 4.0, "voice_dataset"),
            "features": np.zeros((1, 1024, 4), dtype=np.float32),
            "target_ids": [1, 2],
            "_hyp": hyp,
        }

    items = [
        _item(
            "clean-pseudo",
            "Deploy the service after the fast checks pass.",
            "pseudo_large_model",
            "Um deploy the service after the fast checks pass.",
        ),
        _item(
            "gold-domain-fix",
            "Switch to the Agent workflow on this branch.",
            "gold_user_edit",
            "Switch to the Atrium workflow on this branch.",
        ),
        _item(
            "review-glued-typo",
            "Let's commitand push the current changes right now.",
            "gold_user_edit",
            "Let's commit and push the current changes right now.",
        ),
        _item(
            "bad-leading-trunc",
            "Can we improve upon our local text model? I feel like it is pretty weak right now.",
            "gold_user_edit",
            "Text model, I feel like it is pretty weak right now.",
        ),
        _item(
            "bad-empty",
            "Run the benchmark and save the report.",
            "pseudo_large_model",
            "",
        ),
        _item(
            "bad-pseudo-mismatch",
            "Refactor the audio ring buffer before Friday.",
            "pseudo_large_model",
            "Weather forecast looks sunny all weekend.",
        ),
    ]

    kept, quarantined = filter_quarantined_encoded_items(
        items,
        base_decoder_onnx=None,
        vocab=None,
        decode_fn=lambda it: it["_hyp"],
    )
    assert [it["sample"].clip_id for it in kept] == [
        "clean-pseudo",
        "gold-domain-fix",
        "review-glued-typo",
    ]
    q_by_id = {rec["clip_id"]: rec["reasons"] for rec in quarantined}
    assert set(q_by_id) == {"bad-leading-trunc", "bad-empty", "bad-pseudo-mismatch"}
    assert "leading_audio_truncated" in q_by_id["bad-leading-trunc"]
    assert "empty_asr_decode" in q_by_id["bad-empty"]
    assert "high_wer_pseudo_mismatch" in q_by_id["bad-pseudo-mismatch"]
