"""ONNX weight extraction, in-place INT8 re-quantization export, encoder feature caching,
and ONNX Runtime greedy TDT evaluation for Parakeet TDT `decoder_joint`.

In-place protobuf patching clones the stock `decoder_joint-model.int8.onnx` graph and replaces
only the quantized weight initializers (`int8` + per-column `scale`/`zero_point`, `float16` embed,
`float32` biases), guaranteeing 100% identical ONNX opsets, `DynamicQuantizeLSTM` ops, dynamic
axes, and `ort` compatibility across macOS, Windows, and Linux.
"""

from __future__ import annotations

import hashlib
import os
import platform
from pathlib import Path
from typing import Any

import numpy as np

from .parakeet_mel import ParakeetVocab, extract_nemo_128_mel_features

PARAKEET_MODEL_DIRNAME = "parakeet-tdt-0.6b-v2-int8"
PARAKEET_ENCODER_FILENAME = "encoder-model.int8.onnx"
PARAKEET_DECODER_FILENAME = "decoder_joint-model.int8.onnx"
PARAKEET_PERSONAL_DECODER_FILENAME = "decoder_joint-personal.int8.onnx"
PARAKEET_VOCAB_FILENAME = "vocab.txt"

# Initializer name mapping discovered from Parakeet TDT 0.6B v2 INT8 ONNX (`DynamicQuantizeLSTM`
# + `MatMulInteger`). We also discover them dynamically by op-type/node-name fallback if needed.
_ONNX_IOFC_TO_TORCH_IFGO = (0, 2, 3, 1)  # ONNX [i, o, f, c] -> PyTorch [i, f, g, o]
_TORCH_IFGO_TO_ONNX_IOFC = (0, 3, 1, 2)  # PyTorch [i, f, g, o] -> ONNX [i, o, f, c]


def default_parakeet_model_dir() -> Path:
    """Returns Bugle's default cached Parakeet TDT model directory across macOS/Windows/Linux."""
    system = platform.system()
    if system == "Darwin":
        cache_base = Path.home() / "Library" / "Caches"
    elif system == "Windows":
        local = os.environ.get("LOCALAPPDATA")
        cache_base = Path(local) if local else Path.home() / "AppData" / "Local"
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        cache_base = Path(xdg) if xdg else Path.home() / ".cache"
    primary = cache_base / "bugle" / "models" / PARAKEET_MODEL_DIRNAME
    legacy = cache_base / "computer-hud" / "models" / PARAKEET_MODEL_DIRNAME
    if not primary.exists() and legacy.exists():
        return legacy
    return primary


def _dequantize_per_col_int8(
    q: np.ndarray, scale: np.ndarray, zero_point: np.ndarray
) -> np.ndarray:
    """Dequantizes an INT8 tensor with per-last-axis `scale` and `zero_point` to float32."""
    return (q.astype(np.float32) - zero_point.astype(np.float32)) * scale.astype(np.float32)


def _infer_template_qmax(template_q: np.ndarray) -> int:
    """Infers whether a template INT8 initializer uses 7-bit `reduce_range` (`[-64, 64]`, used by
    sherpa-onnx / ONNX Runtime to prevent x86 AVX2 `vpmaddubsw` int16 saturation) or full signed
    INT8 (`[-127, 127]`). Preserving `q_max` makes untouched columns (e.g. frozen TDT duration
    logits) bit-exact on export and keeps cross-platform x86 AVX2 kernels overflow-free."""
    if template_q.size == 0:
        return 127
    peak = int(np.max(np.abs(template_q.astype(np.int32))))
    return 64 if 0 < peak <= 64 else 127


def _quantize_per_col_int8(
    w: np.ndarray,
    q_max: int = 127,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric per-last-axis INT8 quantization (`[-q_max, q_max]`, `zero_point = 0`) matching
    `DynamicQuantizeLSTM` and `MatMulInteger` initializer conventions."""
    w_f32 = np.asarray(w, dtype=np.float32)
    q_limit = float(max(1, min(127, int(q_max))))
    reduce_axes = tuple(range(w_f32.ndim - 1))
    max_abs = np.max(np.abs(w_f32), axis=reduce_axes)
    scale = np.where(max_abs > 1e-8, max_abs / q_limit, 1.0).astype(np.float32)
    broadcast_shape = (1,) * (w_f32.ndim - 1) + (w_f32.shape[-1],)
    q = np.clip(
        np.round(w_f32 / scale.reshape(broadcast_shape)), -int(q_limit), int(q_limit)
    ).astype(np.int8)
    zp = np.zeros_like(scale, dtype=np.int8)
    return q, scale, zp


def _reorder_gates(arr: np.ndarray, perm: tuple[int, int, int, int], axis: int) -> np.ndarray:
    chunks = np.split(arr, 4, axis=axis)
    return np.concatenate([chunks[i] for i in perm], axis=axis)


def _locate_decoder_joint_tensors(onnx_model: Any) -> dict[str, dict[str, str]]:
    """Inspects ONNX graph nodes to locate exact initializer names for embed, LSTM layers,
    and joint linear projections (robust against ONNX export numeric suffixes)."""
    init_names = {init.name for init in onnx_model.graph.initializer}
    lstm_nodes = [n for n in onnx_model.graph.node if n.op_type == "DynamicQuantizeLSTM"]
    if len(lstm_nodes) != 2:
        raise ValueError(f"expected 2 DynamicQuantizeLSTM nodes, found {len(lstm_nodes)}")

    matmul_nodes = {n.name: n for n in onnx_model.graph.node if n.op_type == "MatMulInteger"}

    def _find_matmul(substr: str) -> dict[str, str]:
        matches = [n for name, n in matmul_nodes.items() if substr in name]
        if len(matches) != 1:
            raise ValueError(f"expected 1 MatMulInteger matching {substr!r}, found {len(matches)}")
        node = matches[0]
        # MatMulInteger inputs: [A_q, B_q, A_zp, B_zp]
        b_q = node.input[1]
        b_zp = node.input[3]
        b_scale = b_q.replace("_quantized", "_scale")
        if b_scale not in init_names:
            raise ValueError(f"missing scale initializer {b_scale!r} for {node.name}")
        return {"q": b_q, "scale": b_scale, "zp": b_zp}

    embed_init = next(
        (n for n in init_names if "embed.weight" in n),
        None,
    )
    if embed_init is None:
        raise ValueError("missing decoder.prediction.embed.weight initializer")

    def _lstm_spec(node: Any) -> dict[str, str]:
        # DynamicQuantizeLSTM inputs:
        # [X, W_q, R_q, B, seq_lens, init_h, init_c, P, W_scale, W_zp, R_scale, R_zp]
        return {
            "w_q": node.input[1],
            "r_q": node.input[2],
            "b": node.input[3],
            "w_scale": node.input[8],
            "w_zp": node.input[9],
            "r_scale": node.input[10],
            "r_zp": node.input[11],
        }

    return {
        "embed": {"weight": embed_init},
        "lstm0": _lstm_spec(lstm_nodes[0]),
        "lstm1": _lstm_spec(lstm_nodes[1]),
        "joint_enc": {**_find_matmul("/joint/enc/"), "bias": "joint.enc.bias"},
        "joint_pred": {**_find_matmul("/joint/pred/"), "bias": "joint.pred.bias"},
        "joint_out": {**_find_matmul("/joint/joint_net/"), "bias": "joint.joint_net.2.bias"},
    }


def load_decoder_joint_from_onnx(onnx_path: str | Path) -> "ParakeetDecoderJoint":
    """Loads & dequantizes `decoder_joint-model.int8.onnx` into a FP32 PyTorch
    `ParakeetDecoderJoint` module."""
    import onnx
    from onnx import numpy_helper
    import torch

    from .parakeet_tdt import ParakeetDecoderJoint

    onnx_model = onnx.load(str(onnx_path))
    inits = {init.name: numpy_helper.to_array(init) for init in onnx_model.graph.initializer}
    spec = _locate_decoder_joint_tensors(onnx_model)

    embed_w = inits[spec["embed"]["weight"]].astype(np.float32)  # [V, H]
    vocab_size, pred_hidden = embed_w.shape

    enc_w = _dequantize_per_col_int8(
        inits[spec["joint_enc"]["q"]],
        inits[spec["joint_enc"]["scale"]],
        inits[spec["joint_enc"]["zp"]],
    )  # [enc_dim, joint_dim]
    enc_b = inits[spec["joint_enc"]["bias"]].astype(np.float32)

    pred_w = _dequantize_per_col_int8(
        inits[spec["joint_pred"]["q"]],
        inits[spec["joint_pred"]["scale"]],
        inits[spec["joint_pred"]["zp"]],
    )  # [pred_hidden, joint_dim]
    pred_b = inits[spec["joint_pred"]["bias"]].astype(np.float32)

    out_w = _dequantize_per_col_int8(
        inits[spec["joint_out"]["q"]],
        inits[spec["joint_out"]["scale"]],
        inits[spec["joint_out"]["zp"]],
    )  # [joint_dim, V+D]
    out_b = inits[spec["joint_out"]["bias"]].astype(np.float32)

    enc_dim, joint_dim = enc_w.shape
    num_durations = out_w.shape[1] - vocab_size

    model = ParakeetDecoderJoint(
        vocab_size=vocab_size,
        num_durations=num_durations,
        enc_dim=enc_dim,
        pred_hidden=pred_hidden,
        joint_dim=joint_dim,
        lstm_layers=2,
    )

    with torch.no_grad():
        model.embed.weight.copy_(torch.from_numpy(embed_w))

        for layer_idx, key in enumerate(("lstm0", "lstm1")):
            ls = spec[key]
            # DynamicQuantizeLSTM stores W [1, input_size, 4*H] and R [1, H, 4*H] in ONNX [i,o,f,c]
            w_iofc = _dequantize_per_col_int8(
                inits[ls["w_q"]], inits[ls["w_scale"]], inits[ls["w_zp"]]
            )[0]  # [in, 4H]
            r_iofc = _dequantize_per_col_int8(
                inits[ls["r_q"]], inits[ls["r_scale"]], inits[ls["r_zp"]]
            )[0]  # [H, 4H]
            b_all = inits[ls["b"]][0].astype(np.float32)  # [8H] = [Wb_iofc, Rb_iofc]
            half = b_all.shape[0] // 2
            wb_iofc, rb_iofc = b_all[:half], b_all[half:]

            # Reorder ONNX [i,o,f,c] -> PyTorch [i,f,g,o] and transpose [in, 4H] -> [4H, in].
            w_ifgo = _reorder_gates(w_iofc, _ONNX_IOFC_TO_TORCH_IFGO, axis=1).T.copy()
            r_ifgo = _reorder_gates(r_iofc, _ONNX_IOFC_TO_TORCH_IFGO, axis=1).T.copy()
            wb_ifgo = _reorder_gates(wb_iofc, _ONNX_IOFC_TO_TORCH_IFGO, axis=0).copy()
            rb_ifgo = _reorder_gates(rb_iofc, _ONNX_IOFC_TO_TORCH_IFGO, axis=0).copy()

            getattr(model.lstm, f"weight_ih_l{layer_idx}").copy_(torch.from_numpy(w_ifgo))
            getattr(model.lstm, f"weight_hh_l{layer_idx}").copy_(torch.from_numpy(r_ifgo))
            getattr(model.lstm, f"bias_ih_l{layer_idx}").copy_(torch.from_numpy(wb_ifgo))
            getattr(model.lstm, f"bias_hh_l{layer_idx}").copy_(torch.from_numpy(rb_ifgo))

        # ONNX MatMul is x @ W ([in, out]); PyTorch nn.Linear is x @ W^T ([out, in]).
        model.joint_enc.weight.copy_(torch.from_numpy(enc_w.T.copy()))
        model.joint_enc.bias.copy_(torch.from_numpy(enc_b))
        model.joint_pred.weight.copy_(torch.from_numpy(pred_w.T.copy()))
        model.joint_pred.bias.copy_(torch.from_numpy(pred_b))
        model.joint_out.weight.copy_(torch.from_numpy(out_w.T.copy()))
        model.joint_out.bias.copy_(torch.from_numpy(out_b))

    return model


def export_decoder_joint_to_onnx(
    model: "ParakeetDecoderJoint",
    template_onnx_path: str | Path,
    output_onnx_path: str | Path,
    update_lstm: bool = False,
) -> Path:
    """Merges LoRA adapters (if attached), re-quantizes updated matrices per-column to INT8,
    and writes an atomically-replaced ONNX file cloning the exact schema of `template_onnx_path`.

    By default (`update_lstm=False`), untouched LSTM and embedding initializers are preserved
    bit-for-bit from `template_onnx_path` so quantization drift is zero on frozen layers.
    """
    import onnx
    from onnx import numpy_helper

    merged = model.merge_lora().cpu()
    onnx_model = onnx.load(str(template_onnx_path))
    spec = _locate_decoder_joint_tensors(onnx_model)
    orig_inits = {i.name: numpy_helper.to_array(i) for i in onnx_model.graph.initializer}

    replacements: dict[str, np.ndarray] = {}

    def _patch_linear(key: str, linear: Any) -> None:
        w = linear.weight.detach().cpu().numpy().T.astype(np.float32)  # [in, out]
        b = linear.bias.detach().cpu().numpy().astype(np.float32)
        q_max = _infer_template_qmax(orig_inits[spec[key]["q"]])
        q, scale, zp = _quantize_per_col_int8(w, q_max=q_max)
        replacements[spec[key]["q"]] = q
        replacements[spec[key]["scale"]] = scale
        replacements[spec[key]["zp"]] = zp
        replacements[spec[key]["bias"]] = b

    _patch_linear("joint_enc", merged.joint_enc)
    _patch_linear("joint_pred", merged.joint_pred)
    _patch_linear("joint_out", merged.joint_out)

    if update_lstm:
        # Preserve original embed dtype (float16 or float32)
        orig_dtype = orig_inits[spec["embed"]["weight"]].dtype
        replacements[spec["embed"]["weight"]] = (
            merged.embed.weight.detach().cpu().numpy().astype(orig_dtype)
        )
        for layer_idx, key in enumerate(("lstm0", "lstm1")):
            ls = spec[key]
            w_ifgo = getattr(merged.lstm, f"weight_ih_l{layer_idx}").detach().cpu().numpy().T
            r_ifgo = getattr(merged.lstm, f"weight_hh_l{layer_idx}").detach().cpu().numpy().T
            wb_ifgo = getattr(merged.lstm, f"bias_ih_l{layer_idx}").detach().cpu().numpy()
            rb_ifgo = getattr(merged.lstm, f"bias_hh_l{layer_idx}").detach().cpu().numpy()

            w_iofc = _reorder_gates(w_ifgo, _TORCH_IFGO_TO_ONNX_IOFC, axis=1)[None, :, :]
            r_iofc = _reorder_gates(r_ifgo, _TORCH_IFGO_TO_ONNX_IOFC, axis=1)[None, :, :]
            wb_iofc = _reorder_gates(wb_ifgo, _TORCH_IFGO_TO_ONNX_IOFC, axis=0)
            rb_iofc = _reorder_gates(rb_ifgo, _TORCH_IFGO_TO_ONNX_IOFC, axis=0)
            b_all = np.concatenate([wb_iofc, rb_iofc], axis=0)[None, :].astype(np.float32)

            wq, ws, wzp = _quantize_per_col_int8(
                w_iofc, q_max=_infer_template_qmax(orig_inits[ls["w_q"]])
            )
            rq, rs, rzp = _quantize_per_col_int8(
                r_iofc, q_max=_infer_template_qmax(orig_inits[ls["r_q"]])
            )
            replacements[ls["w_q"]] = wq
            replacements[ls["w_scale"]] = ws[None, :] if ws.ndim == 1 else ws
            replacements[ls["w_zp"]] = wzp[None, :] if wzp.ndim == 1 else wzp
            replacements[ls["r_q"]] = rq
            replacements[ls["r_scale"]] = rs[None, :] if rs.ndim == 1 else rs
            replacements[ls["r_zp"]] = rzp[None, :] if rzp.ndim == 1 else rzp
            replacements[ls["b"]] = b_all

    for idx, init in enumerate(onnx_model.graph.initializer):
        if init.name in replacements:
            new_tensor = numpy_helper.from_array(replacements[init.name], name=init.name)
            onnx_model.graph.initializer[idx].CopyFrom(new_tensor)

    out_path = Path(output_onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    onnx.save(onnx_model, str(tmp_path))
    os.replace(tmp_path, out_path)
    return out_path


def create_ort_cpu_session(onnx_path: str | Path, intra_threads: int = 4) -> Any:
    """Creates a cross-platform CPU ONNX Runtime session (works on macOS/Windows/Linux)."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(intra_threads))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def load_cached_encoder_features(cache_path: Path | None) -> np.ndarray | None:
    """Loads cached `[1, 1024, T]` encoder features if present and valid; returns `None` if
    missing, corrupt/truncated, or malformed so callers can safely recompute from WAV."""
    if cache_path is None or not cache_path.is_file():
        return None
    try:
        arr = np.load(str(cache_path))
    except Exception:
        return None
    if arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[1] == 1024 and arr.shape[2] > 0:
        return arr.astype(np.float32, copy=False)
    return None


def precompute_encoder_features(
    encoder_sess: Any,
    pcm_16k: np.ndarray,
    cache_path: Path | None = None,
) -> np.ndarray:
    """Runs the frozen ONNX FastConformer encoder and returns `[1, 1024, T_enc]` float32 features."""
    cached = load_cached_encoder_features(cache_path)
    if cached is not None:
        return cached

    mel, valid_frames = extract_nemo_128_mel_features(pcm_16k)
    if valid_frames == 0:
        return np.zeros((1, 1024, 0), dtype=np.float32)

    enc_out, enc_lens = encoder_sess.run(
        ["outputs", "encoded_lengths"],
        {
            "audio_signal": mel.astype(np.float32),
            "length": np.array([valid_frames], dtype=np.int64),
        },
    )
    t_enc = int(min(max(0, int(enc_lens[0])), enc_out.shape[2]))
    feats = np.ascontiguousarray(enc_out[:, :, :t_enc], dtype=np.float32)
    if cache_path is not None and t_enc > 0:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp.npy")
        np.save(str(tmp), feats)
        os.replace(tmp, cache_path)
    return feats


def audio_cache_key(
    audio_path: str | Path,
    trim: bool = True,
    encoder_path: str | Path | None = None,
) -> str:
    p = Path(audio_path)
    stat = p.stat() if p.exists() else None
    enc_tag = ""
    if encoder_path is not None:
        ep = Path(encoder_path)
        estat = ep.stat() if ep.exists() else None
        enc_tag = f"|enc={ep.resolve()}:{estat.st_size if estat else 0}:{estat.st_mtime_ns if estat else 0}"
    raw = f"{p.resolve()}:{stat.st_size if stat else 0}:{stat.st_mtime_ns if stat else 0}:{trim}{enc_tag}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def greedy_tdt_decode_onnx(
    decoder_sess: Any,
    enc_features: np.ndarray,  # [1, 1024, T]
    vocab: ParakeetVocab,
    max_tokens_per_step: int = 10,
) -> str:
    """Exact ONNX Runtime greedy TDT decoder matching `crates/perception/src/parakeet.rs`."""
    t_len = int(enc_features.shape[2])
    if t_len == 0:
        return ""
    blank_idx = vocab.blank_idx
    vocab_size = vocab.vocab_size
    s1 = np.zeros((2, 1, 640), dtype=np.float32)
    s2 = np.zeros((2, 1, 640), dtype=np.float32)
    last_tok = np.array([[blank_idx]], dtype=np.int32)
    target_len = np.array([1], dtype=np.int32)

    emitted: list[int] = []
    t = 0
    emitted_on_frame = 0
    while t < t_len:
        frame = np.ascontiguousarray(enc_features[:, :, t : t + 1], dtype=np.float32)
        out_logits, _, next_s1, next_s2 = decoder_sess.run(
            ["outputs", "prednet_lengths", "output_states_1", "output_states_2"],
            {
                "encoder_outputs": frame,
                "targets": last_tok,
                "target_length": target_len,
                "input_states_1": s1,
                "input_states_2": s2,
            },
        )
        vec = out_logits.reshape(-1)
        tok_idx = int(np.argmax(vec[:vocab_size]))
        step = int(np.argmax(vec[vocab_size:]))
        if tok_idx != blank_idx:
            s1, s2 = next_s1, next_s2
            last_tok[0, 0] = tok_idx
            emitted.append(tok_idx)
            emitted_on_frame += 1
        if step > 0:
            t += step
            emitted_on_frame = 0
        elif tok_idx == blank_idx or emitted_on_frame >= max_tokens_per_step:
            t += 1
            emitted_on_frame = 0
    return vocab.decode(emitted)
