"""Merges a trained Whisper LoRA adapter and exports a whisper.cpp GGML `.bin` model.

Matches the exact GGML binary layout expected by `whisper.cpp` / `whisper-rs`:
  1. Magic `0x67676d6c` ("ggml")
  2. 11 int32 hparams (`n_vocab`, `n_audio_ctx`, `n_audio_state`, `n_audio_head`,
     `n_audio_layer`, `n_text_ctx`, `n_text_state`, `n_text_head`, `n_text_layer`,
     `n_mels`, `ftype`)
  3. Mel filterbank `[n_mels, n_fft]` float32
  4. Extra/base vocab table (`n_vocab_tokens` length-prefixed UTF-8 byte strings)
  5. Tensors (`n_dims`, `name_len`, `ftype`, reversed GGML dims, UTF-8 name, raw f32/f16 bytes)
"""

from __future__ import annotations

import os
import platform
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Mapping

import numpy as np

GGML_MAGIC = 0x67676D6C

# Exact mapping from Hugging Face WhisperForConditionalGeneration state_dict keys
# to whisper.cpp GGML tensor names.
_EXACT_KEY_MAP = {
    "model.encoder.conv1.weight": "encoder.conv1.weight",
    "model.encoder.conv1.bias": "encoder.conv1.bias",
    "model.encoder.conv2.weight": "encoder.conv2.weight",
    "model.encoder.conv2.bias": "encoder.conv2.bias",
    "model.encoder.embed_positions.weight": "encoder.positional_embedding",
    "model.encoder.layer_norm.weight": "encoder.ln_post.weight",
    "model.encoder.layer_norm.bias": "encoder.ln_post.bias",
    "model.decoder.embed_tokens.weight": "decoder.token_embedding.weight",
    "model.decoder.embed_positions.weight": "decoder.positional_embedding",
    "model.decoder.layer_norm.weight": "decoder.ln.weight",
    "model.decoder.layer_norm.bias": "decoder.ln.bias",
}

_LAYER_SUBKEY_MAP = {
    "self_attn.q_proj.weight": "attn.query.weight",
    "self_attn.q_proj.bias": "attn.query.bias",
    "self_attn.k_proj.weight": "attn.key.weight",
    "self_attn.v_proj.weight": "attn.value.weight",
    "self_attn.v_proj.bias": "attn.value.bias",
    "self_attn.out_proj.weight": "attn.out.weight",
    "self_attn.out_proj.bias": "attn.out.bias",
    "self_attn_layer_norm.weight": "attn_ln.weight",
    "self_attn_layer_norm.bias": "attn_ln.bias",
    "encoder_attn.q_proj.weight": "cross_attn.query.weight",
    "encoder_attn.q_proj.bias": "cross_attn.query.bias",
    "encoder_attn.k_proj.weight": "cross_attn.key.weight",
    "encoder_attn.v_proj.weight": "cross_attn.value.weight",
    "encoder_attn.v_proj.bias": "cross_attn.value.bias",
    "encoder_attn.out_proj.weight": "cross_attn.out.weight",
    "encoder_attn.out_proj.bias": "cross_attn.out.bias",
    "encoder_attn_layer_norm.weight": "cross_attn_ln.weight",
    "encoder_attn_layer_norm.bias": "cross_attn_ln.bias",
    "fc1.weight": "mlp.0.weight",
    "fc1.bias": "mlp.0.bias",
    "fc2.weight": "mlp.2.weight",
    "fc2.bias": "mlp.2.bias",
    "final_layer_norm.weight": "mlp_ln.weight",
    "final_layer_norm.bias": "mlp_ln.bias",
}


def map_hf_key_to_ggml(hf_key: str) -> str | None:
    """Maps a Hugging Face Whisper parameter key to its whisper.cpp GGML tensor name."""
    if hf_key in _EXACT_KEY_MAP:
        return _EXACT_KEY_MAP[hf_key]
    if hf_key == "proj_out.weight":
        # Tied to decoder.token_embedding.weight; whisper.cpp does not store proj_out separately.
        return None

    for prefix, ggml_prefix in (
        ("model.encoder.layers.", "encoder.blocks."),
        ("model.decoder.layers.", "decoder.blocks."),
    ):
        if hf_key.startswith(prefix):
            rest = hf_key[len(prefix) :]
            dot = rest.find(".")
            if dot == -1:
                return None
            layer_idx = rest[:dot]
            subkey = rest[dot + 1 :]
            mapped_sub = _LAYER_SUBKEY_MAP.get(subkey)
            if mapped_sub is None:
                return None
            return f"{ggml_prefix}{layer_idx}.{mapped_sub}"
    return None


def default_cached_ggml_dir() -> Path:
    system = platform.system()
    if system == "Darwin":
        base = Path.home() / "Library" / "Caches"
    elif system == "Windows":
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local) if local else Path.home() / "AppData" / "Local"
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        base = Path(xdg) if xdg else Path.home() / ".cache"
    primary = base / "bugle" / "models"
    legacy = base / "computer-hud" / "models"
    if not primary.exists() and legacy.exists():
        return legacy
    return primary


def find_reference_ggml(base_model: str) -> Path | None:
    """Finds a locally cached whisper.cpp GGML file matching `base_model` to copy exact mel/vocab."""
    models_dir = default_cached_ggml_dir()
    if not models_dir.is_dir():
        return None
    low = base_model.lower()
    candidates: list[str] = []
    if "small.en" in low:
        candidates = ["ggml-small.en.bin", "ggml-small.en-q5_1.bin"]
    elif "large-v3-turbo" in low:
        candidates = ["ggml-large-v3-turbo.bin", "ggml-large-v3-turbo-q5_0.bin"]
    elif "base.en" in low:
        candidates = ["ggml-base.en.bin"]
    for name in candidates:
        p = models_dir / name
        if p.is_file():
            return p
    return None


def read_ggml_header_assets(reference_ggml: Path) -> tuple[tuple[int, ...], np.ndarray, list[bytes]]:
    """Reads `(hparams, mel_filters, vocab_tokens)` directly from a reference GGML `.bin`."""
    with reference_ggml.open("rb") as f:
        magic = struct.unpack("<I", f.read(4))[0]
        if magic != GGML_MAGIC:
            raise ValueError(f"Invalid GGML magic 0x{magic:08x} in {reference_ggml}")
        hparams = struct.unpack("<11i", f.read(44))
        n_mels, n_fft = struct.unpack("<2i", f.read(8))
        mel = np.frombuffer(f.read(n_mels * n_fft * 4), dtype=np.float32).reshape(n_mels, n_fft)
        n_vocab_tokens = struct.unpack("<i", f.read(4))[0]
        tokens: list[bytes] = []
        for _ in range(n_vocab_tokens):
            tok_len = struct.unpack("<i", f.read(4))[0]
            tokens.append(f.read(tok_len))
    return hparams, mel.copy(), tokens


def _gpt2_bytes_to_unicode() -> dict[str, int]:
    """Inverse of GPT-2 byte-level BPE unicode mapping used by Whisper's tokenizer."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def extract_hf_mel_and_vocab(processor) -> tuple[np.ndarray, list[bytes]]:
    """Builds GGML mel filterbank `[n_mels, 201]` and raw UTF-8 vocab table from HF WhisperProcessor."""
    mel = np.asarray(processor.feature_extractor.mel_filters, dtype=np.float32)
    # HF stores mel_filters as (n_fft//2 + 1, n_mels); whisper.cpp expects (n_mels, n_fft//2 + 1).
    if mel.shape[0] == 201 and mel.shape[1] in (80, 128):
        mel = mel.T.copy()

    uni_to_byte = _gpt2_bytes_to_unicode()
    vocab_dict = processor.tokenizer.get_vocab()
    base_size = processor.tokenizer.vocab_size
    id_to_token = {idx: tok for tok, idx in vocab_dict.items() if idx < base_size}
    tokens: list[bytes] = []
    for idx in range(base_size):
        tok = id_to_token.get(idx, "")
        raw = bytes(uni_to_byte[ch] for ch in tok if ch in uni_to_byte)
        tokens.append(raw)
    return mel, tokens


def write_ggml_model(
    output_path: Path,
    hparams: tuple[int, ...],
    mel_filters: np.ndarray,
    vocab_tokens: list[bytes],
    tensors: Mapping[str, np.ndarray],
    use_f16: bool = True,
) -> int:
    """Writes a whisper.cpp-compatible GGML binary file and returns number of tensors written."""
    if len(hparams) != 11:
        raise ValueError(f"Expected 11 GGML hparams, got {len(hparams)}")

    out_hparams = list(hparams)
    out_hparams[10] = 1 if use_f16 else 0  # ftype: 1 = f16, 0 = f32

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_path.open("wb") as f:
        f.write(struct.pack("<I", GGML_MAGIC))
        f.write(struct.pack("<11i", *out_hparams))

        mel_f32 = np.ascontiguousarray(mel_filters, dtype=np.float32)
        f.write(struct.pack("<2i", mel_f32.shape[0], mel_f32.shape[1]))
        f.write(mel_f32.tobytes())

        f.write(struct.pack("<i", len(vocab_tokens)))
        for tok in vocab_tokens:
            f.write(struct.pack("<i", len(tok)))
            f.write(tok)

        for ggml_name, arr in tensors.items():
            data = np.asarray(arr)
            # whisper.cpp stores conv1/conv2 bias as 2D (out_channels, 1) -> reversed GGML dims (1, out_channels).
            if ggml_name in ("encoder.conv1.bias", "encoder.conv2.bias") and data.ndim == 1:
                data = data.reshape(data.shape[0], 1)

            # Match whisper.cpp's exact per-tensor precision policy:
            # 1D tensors, biases, LayerNorms, and positional embeddings stay f32; 2D/3D weights use f16.
            keep_f32 = (
                not use_f16
                or data.ndim < 2
                or ggml_name.endswith(".bias")
                or "positional_embedding" in ggml_name
            )
            if keep_f32:
                data = np.ascontiguousarray(data, dtype=np.float32)
                tensor_ftype = 0
            else:
                data = np.ascontiguousarray(data, dtype=np.float16)
                tensor_ftype = 1

            name_bytes = ggml_name.encode("utf-8")
            ggml_dims = tuple(reversed(data.shape))
            f.write(struct.pack("<3i", data.ndim, len(name_bytes), tensor_ftype))
            f.write(struct.pack(f"<{data.ndim}i", *ggml_dims))
            f.write(name_bytes)
            f.write(data.tobytes())
            written += 1

    return written


def export_merged_ggml(
    adapter_dir: Path,
    output_path: Path,
    base_model: str | None = None,
    reference_ggml: Path | None = None,
    use_f16: bool = True,
    quantize: str | None = None,
) -> dict:
    """Loads base Whisper + LoRA adapter, merges `W' = W + B*A`, and writes GGML `.bin`."""
    from peft import PeftConfig, PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    peft_cfg = PeftConfig.from_pretrained(str(adapter_dir))
    resolved_base = base_model or peft_cfg.base_model_name_or_path
    if not resolved_base:
        raise ValueError("Could not determine base_model; pass --base-model.")

    processor = WhisperProcessor.from_pretrained(resolved_base)
    base = WhisperForConditionalGeneration.from_pretrained(resolved_base)
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    cfg = merged.config

    ref_path = reference_ggml or find_reference_ggml(resolved_base)
    if ref_path is not None and ref_path.is_file():
        hparams, mel_filters, vocab_tokens = read_ggml_header_assets(ref_path)
    else:
        mel_filters, vocab_tokens = extract_hf_mel_and_vocab(processor)
        hparams = (
            int(cfg.vocab_size),
            int(cfg.max_source_positions),
            int(cfg.d_model),
            int(cfg.encoder_attention_heads),
            int(cfg.encoder_layers),
            int(cfg.max_target_positions),
            int(cfg.d_model),
            int(cfg.decoder_attention_heads),
            int(cfg.decoder_layers),
            int(cfg.num_mel_bins),
            1 if use_f16 else 0,
        )

    state = merged.state_dict()
    ggml_tensors: dict[str, np.ndarray] = {}
    for hf_key, tensor in state.items():
        ggml_name = map_hf_key_to_ggml(hf_key)
        if ggml_name is None:
            continue
        ggml_tensors[ggml_name] = tensor.detach().cpu().numpy()

    tensors_written = write_ggml_model(
        output_path=output_path,
        hparams=hparams,
        mel_filters=mel_filters,
        vocab_tokens=vocab_tokens,
        tensors=ggml_tensors,
        use_f16=use_f16,
    )

    final_path = output_path
    quantized_from: str | None = None
    if quantize:
        quant_bin = shutil.which("whisper-quantize") or shutil.which("quantize")
        if quant_bin is None:
            raise RuntimeError(
                f"--quantize {quantize} requested, but `whisper-quantize` was not found on PATH. "
                f"The unquantized f16 GGML model was already written to {output_path}."
            )
        quant_out = output_path.with_name(f"{output_path.stem}-{quantize}{output_path.suffix}")
        subprocess.run(
            [quant_bin, str(output_path), str(quant_out), quantize],
            check=True,
        )
        quantized_from = str(output_path)
        final_path = quant_out

    return {
        "base_model": resolved_base,
        "adapter_dir": str(adapter_dir),
        "reference_ggml": str(ref_path) if ref_path else None,
        "tensors_written": tensors_written,
        "output_path": str(final_path),
        "size_mb": round(final_path.stat().st_size / (1024 * 1024), 2),
        "quantized_from": quantized_from,
    }
