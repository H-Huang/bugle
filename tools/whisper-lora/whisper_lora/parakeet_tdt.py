"""Pure-PyTorch Parakeet TDT `decoder_joint` model, LoRA adapters, TDT loss, and KL anchor.

Zero NeMo dependency and 100% cross-platform: runs identically on CPU (Windows/Linux/macOS
without GPU), CUDA (Windows/Linux NVIDIA GPUs), and Apple Silicon MPS.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

PARAKEET_VOCAB_SIZE = 1025  # 1024 BPE tokens + <blk>=1024
PARAKEET_BLANK_IDX = 1024
PARAKEET_NUM_DURATIONS = 5  # durations {0, 1, 2, 3, 4}
PARAKEET_ENC_DIM = 1024
PARAKEET_PRED_HIDDEN = 640
PARAKEET_JOINT_DIM = 640
PARAKEET_LSTM_LAYERS = 2


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping an `nn.Linear` with optional frozen output-row mask.

    When `trainable_out_rows` is set (e.g. `1025` on `joint_out` of shape `1030`), LoRA updates
    ONLY rows `0..trainable_out_rows` so the 5 TDT duration-skip logits (`1025..1030`) stay
    strictly frozen and never destabilize frame-skip timing.
    """

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
        trainable_out_rows: int | None = None,
    ) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.rank)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        in_features = base.in_features
        out_features = base.out_features
        self.trainable_out_rows = (
            min(out_features, int(trainable_out_rows))
            if trainable_out_rows is not None
            else out_features
        )

        weight_device = base.weight.device
        weight_dtype = base.weight.dtype
        self.lora_a = nn.Parameter(
            torch.empty(self.rank, in_features, device=weight_device, dtype=weight_dtype)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(self.trainable_out_rows, self.rank, device=weight_device, dtype=weight_dtype)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.lora_enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.lora_enabled:
            return out
        delta = F.linear(F.linear(self.dropout(x), self.lora_a), self.lora_b) * self.scaling
        if self.trainable_out_rows < self.base.out_features:
            pad_cols = self.base.out_features - self.trainable_out_rows
            delta = F.pad(delta, (0, pad_cols))
        return out + delta

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        """Returns a plain `nn.Linear` with `W' = W + (alpha / r) * B @ A` merged in FP32."""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        weight = self.base.weight.detach().clone()
        delta_w = (self.lora_b @ self.lora_a) * self.scaling
        weight[: self.trainable_out_rows].add_(delta_w)
        merged.weight.copy_(weight)
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias.detach())
        return merged


class ParakeetDecoderJoint(nn.Module):
    """Exact pure-PyTorch replica of Parakeet TDT's `decoder_joint` network (~8.9M params)."""

    def __init__(
        self,
        vocab_size: int = PARAKEET_VOCAB_SIZE,
        num_durations: int = PARAKEET_NUM_DURATIONS,
        enc_dim: int = PARAKEET_ENC_DIM,
        pred_hidden: int = PARAKEET_PRED_HIDDEN,
        joint_dim: int = PARAKEET_JOINT_DIM,
        lstm_layers: int = PARAKEET_LSTM_LAYERS,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.num_durations = num_durations
        self.enc_dim = enc_dim
        self.pred_hidden = pred_hidden
        self.joint_dim = joint_dim
        self.lstm_layers = lstm_layers

        self.embed = nn.Embedding(vocab_size, pred_hidden)
        self.lstm = nn.LSTM(
            input_size=pred_hidden,
            hidden_size=pred_hidden,
            num_layers=lstm_layers,
            batch_first=True,
        )
        self.joint_enc: nn.Module = nn.Linear(enc_dim, joint_dim)
        self.joint_pred: nn.Module = nn.Linear(pred_hidden, joint_dim)
        self.joint_out: nn.Module = nn.Linear(joint_dim, vocab_size + num_durations)

    def forward_prediction(
        self,
        targets: torch.Tensor,  # [B, U] int64/int32 (targets[:, 0] == blank_idx SOS)
        input_states_1: torch.Tensor | None = None,  # [L, B, H]
        input_states_2: torch.Tensor | None = None,  # [L, B, H]
        *,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs embedding + 2-layer LSTM prediction network, returning `(pred_out, h_out, c_out)`."""
        bsz = targets.shape[0]
        state_dtype = dtype if dtype is not None else self.embed.weight.dtype
        if input_states_1 is None:
            input_states_1 = torch.zeros(
                self.lstm_layers, bsz, self.pred_hidden, device=targets.device, dtype=state_dtype
            )
        if input_states_2 is None:
            input_states_2 = torch.zeros(
                self.lstm_layers, bsz, self.pred_hidden, device=targets.device, dtype=state_dtype
            )

        emb = self.embed(targets.long())  # [B, U, H]
        # PyTorch's oneDNN/mkldnn backend on ARM64 CPU can fail to create LSTM primitives;
        # disabling mkldnn around the small 2-layer LSTM guarantees portability across all CPUs
        # without emitting Intel-GPU TF32 warnings.
        lstm_requires_grad = any(p.requires_grad for p in self.lstm.parameters())
        prev_mkldnn = torch.backends.mkldnn.enabled
        torch.backends.mkldnn.enabled = False
        try:
            if lstm_requires_grad:
                pred_out, (h_out, c_out) = self.lstm(emb, (input_states_1, input_states_2))
            else:
                with torch.no_grad():
                    pred_out, (h_out, c_out) = self.lstm(emb, (input_states_1, input_states_2))
        finally:
            torch.backends.mkldnn.enabled = prev_mkldnn
        return pred_out, h_out, c_out

    def forward(
        self,
        encoder_outputs: torch.Tensor,  # [B, enc_dim, T] (matching ONNX input layout)
        targets: torch.Tensor,  # [B, U] int64/int32 (targets[:, 0] == blank_idx SOS)
        input_states_1: torch.Tensor | None = None,  # [L, B, H]
        input_states_2: torch.Tensor | None = None,  # [L, B, H]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(logits [B, T, U, V+D], output_states_1 [L, B, H], output_states_2 [L, B, H])`."""
        pred_out, h_out, c_out = self.forward_prediction(
            targets,
            input_states_1,
            input_states_2,
            dtype=encoder_outputs.dtype,
        )
        logits = self.forward_joint(encoder_outputs, pred_out)
        return logits, h_out, c_out

    def forward_joint(
        self,
        encoder_outputs: torch.Tensor,  # [B, enc_dim, T]
        pred_out: torch.Tensor,  # [B, U, pred_hidden]
    ) -> torch.Tensor:
        """Runs only the joint network (`enc + pred -> ReLU -> out`) from precomputed LSTM states."""
        enc_proj = self.joint_enc(encoder_outputs.transpose(1, 2))  # [B, T, J]
        pred_proj = self.joint_pred(pred_out)  # [B, U, J]
        joint = F.relu(enc_proj.unsqueeze(2) + pred_proj.unsqueeze(1))  # [B, T, U, J]
        return self.joint_out(joint)  # [B, T, U, V+D]

    def set_lora_enabled(self, enabled: bool) -> None:
        """Toggles LoRA adapters on/off so frozen base logits for the KL anchor can be computed
        in-place with zero extra model copies or RAM overhead."""
        for module in (self.joint_enc, self.joint_pred, self.joint_out):
            if isinstance(module, LoRALinear):
                module.lora_enabled = enabled

    def apply_lora(
        self,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
        freeze_duration_head: bool = True,
        train_lstm_biases: bool = False,
    ) -> int:
        """Freezes all base weights and attaches LoRA adapters to `joint_enc`, `joint_pred`,
        and `joint_out` (optionally freezing the 5 duration rows). Returns trainable param count."""
        for p in self.parameters():
            p.requires_grad_(False)

        if isinstance(self.joint_enc, nn.Linear):
            self.joint_enc = LoRALinear(self.joint_enc, rank=rank, alpha=alpha, dropout=dropout)
        if isinstance(self.joint_pred, nn.Linear):
            self.joint_pred = LoRALinear(self.joint_pred, rank=rank, alpha=alpha, dropout=dropout)
        if isinstance(self.joint_out, nn.Linear):
            trainable_rows = self.vocab_size if freeze_duration_head else None
            self.joint_out = LoRALinear(
                self.joint_out,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                trainable_out_rows=trainable_rows,
            )

        if train_lstm_biases:
            for name, p in self.lstm.named_parameters():
                if "bias" in name:
                    p.requires_grad_(True)

        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def merge_lora(self) -> "ParakeetDecoderJoint":
        """Returns a clean `ParakeetDecoderJoint` with all LoRA adapters merged into base weights."""
        merged = ParakeetDecoderJoint(
            vocab_size=self.vocab_size,
            num_durations=self.num_durations,
            enc_dim=self.enc_dim,
            pred_hidden=self.pred_hidden,
            joint_dim=self.joint_dim,
            lstm_layers=self.lstm_layers,
        ).to(next(self.parameters()).device)

        merged.embed.weight.copy_(self.embed.weight.detach())
        merged.lstm.load_state_dict(self.lstm.state_dict())
        merged.joint_enc = (
            self.joint_enc.merged_linear()
            if isinstance(self.joint_enc, LoRALinear)
            else self._clone_linear(self.joint_enc)
        )
        merged.joint_pred = (
            self.joint_pred.merged_linear()
            if isinstance(self.joint_pred, LoRALinear)
            else self._clone_linear(self.joint_pred)
        )
        merged.joint_out = (
            self.joint_out.merged_linear()
            if isinstance(self.joint_out, LoRALinear)
            else self._clone_linear(self.joint_out)
        )
        return merged

    @staticmethod
    @torch.no_grad()
    def _clone_linear(layer: nn.Module) -> nn.Linear:
        assert isinstance(layer, nn.Linear)
        out = nn.Linear(
            layer.in_features,
            layer.out_features,
            bias=layer.bias is not None,
            device=layer.weight.device,
            dtype=layer.weight.dtype,
        )
        out.weight.copy_(layer.weight.detach())
        if layer.bias is not None and out.bias is not None:
            out.bias.copy_(layer.bias.detach())
        return out

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        """Extracts only trainable LoRA tensors (~200-600 KB checkpoint)."""
        return {
            name: p.detach().cpu().clone()
            for name, p in self.named_parameters()
            if p.requires_grad
        }


def tdt_loss_single(
    logits: torch.Tensor,  # [T, U+1, V+D]
    target_ids: torch.Tensor,  # [U] int64 (without SOS blank)
    blank_idx: int = PARAKEET_BLANK_IDX,
    durations: Sequence[int] = (0, 1, 2, 3, 4),
    length_normalize: bool = True,
) -> torch.Tensor:
    """Exact differentiable Token-and-Duration Transducer (TDT) NLL loss for a single utterance.

    Implements the forward algorithm over the `(t, u)` lattice (`t in 0..T`, `u in 0..=U`):
    - Label emission `(t, u) -> (t + d, u + 1)` for `d in durations` (`0..=4`), with log-prob
      `log_softmax(tok)[target[u]] + log_softmax(dur)[d]`.
    - Blank emission `(t, u) -> (t + d, u)` for `d in durations` with `d >= 1`, with log-prob
      `log_softmax(tok)[blank] + log_softmax(dur[d>=1])[d]` so total outgoing probability mass
      from every state `(t, u)` sums cleanly to `1.0`.
    - Valid termination: any transition landing at `u == U` with `t_next == T` (or blank-skipping
      past `T - 1` from `(t, U)` with `t + d >= T`, clamped to terminal frame `T`).

    Runs in pure PyTorch on CPU, CUDA, and MPS with zero custom C++/CUDA kernels.
    """
    t_len, u_plus_1, total_dim = logits.shape
    u_len = int(target_ids.shape[0])
    vocab_size = blank_idx + 1
    assert u_plus_1 == u_len + 1, f"expected U+1={u_len + 1}, got {u_plus_1}"
    assert total_dim == vocab_size + len(durations)

    tok_log_probs = F.log_softmax(logits[:, :, :vocab_size].float(), dim=-1)  # [T, U+1, V]
    dur_logits = logits[:, :, vocab_size:].float()  # [T, U+1, D]
    emit_dur_log_probs = F.log_softmax(dur_logits, dim=-1)  # [T, U+1, D]

    nonzero_dur_indices = [i for i, d in enumerate(durations) if d > 0]
    nonzero_durs = [durations[i] for i in nonzero_dur_indices]
    blank_dur_log_probs = F.log_softmax(
        dur_logits[:, :, nonzero_dur_indices], dim=-1
    )  # [T, U+1, D_nz]

    # Blank log-prob per (t, u): [T, U+1]
    lp_blank = tok_log_probs[:, :, blank_idx]
    # Target label log-prob per (t, u) for u in 0..U: [T, U]
    if u_len > 0:
        idx = target_ids.long().view(1, u_len, 1).expand(t_len, u_len, 1)
        lp_emit = tok_log_probs[:, :u_len, :].gather(dim=-1, index=idx).squeeze(-1)  # [T, U]
    else:
        lp_emit = tok_log_probs[:, :0, 0]

    neg_inf = torch.tensor(-1e9, device=logits.device, dtype=torch.float32)

    # alpha[t] is a 1-D tensor of shape [U+1] representing log P(reach state (t, u)) for t in 0..=T.
    # For t == T, alpha[T][U] accumulates all valid terminal paths that exited frame T-1 at u == U.
    # Build forward DP frame-by-frame (t = 0..T), vectorizing over u in 0..=U!
    # At each t, we first resolve d=0 label emissions (u -> u+1 at same frame t), then propagate
    # d >= 1 transitions to future frames t + d (clamping overshoots at u == U to terminal t = T).
    incoming: list[list[torch.Tensor]] = [[] for _ in range(t_len + 1)]
    init = torch.full((u_len + 1,), -1e9, device=logits.device, dtype=torch.float32)
    init[0] = 0.0
    incoming[0].append(init)

    has_zero_dur = 0 in durations
    zero_dur_idx = list(durations).index(0) if has_zero_dur else -1

    for t in range(t_len):
        if not incoming[t]:
            continue
        alpha_t = (
            incoming[t][0]
            if len(incoming[t]) == 1
            else torch.logsumexp(torch.stack(incoming[t], dim=0), dim=0)
        )

        # 1. Same-frame d=0 label emissions: (t, u) -> (t, u+1).
        # Must run sequentially in u so multi-token-per-frame emissions propagate within frame t.
        if has_zero_dur and u_len > 0:
            emit_d0 = lp_emit[t] + emit_dur_log_probs[t, :u_len, zero_dur_idx]  # [U]
            cols = [alpha_t[0]]
            for u in range(u_len):
                # Either already reached (t, u+1) from an earlier frame, or emit y_u from (t, u) at d=0.
                from_prev = cols[u] + emit_d0[u]
                cols.append(torch.logaddexp(alpha_t[u + 1], from_prev))
            alpha_t = torch.stack(cols, dim=0)

        # 2. Forward blank transitions: (t, u) -> (min(t + d, T), u) for d >= 1.
        # Note: blank transitions that skip past T-1 only terminate legally if u == U!
        for nz_i, d in enumerate(nonzero_durs):
            score = alpha_t + lp_blank[t] + blank_dur_log_probs[t, :, nz_i]  # [U+1]
            t_next = t + d
            if t_next < t_len:
                incoming[t_next].append(score)
            else:
                # Only u == U is a legal end-of-utterance termination.
                term = torch.full_like(score, -1e9)
                term[u_len] = score[u_len]
                incoming[t_len].append(term)

        # 3. Forward label transitions with d >= 1: (t, u) -> (t + d, u + 1).
        if u_len > 0:
            for d_i, d in enumerate(durations):
                if d == 0:
                    continue
                emit_score = alpha_t[:u_len] + lp_emit[t] + emit_dur_log_probs[t, :u_len, d_i]  # [U]
                t_next = t + d
                if t_next < t_len:
                    shifted = torch.cat([neg_inf.unsqueeze(0), emit_score], dim=0)  # [U+1]
                    incoming[t_next].append(shifted)
                else:
                    # Only emitting the FINAL label (u = U-1 -> U) can legally land at t >= T.
                    term = torch.full((u_len + 1,), -1e9, device=logits.device, dtype=torch.float32)
                    term[u_len] = emit_score[u_len - 1]
                    incoming[t_len].append(term)

    if not incoming[t_len]:
        return torch.tensor(0.0, device=logits.device, dtype=torch.float32, requires_grad=True)

    alpha_end = (
        incoming[t_len][0]
        if len(incoming[t_len]) == 1
        else torch.logsumexp(torch.stack(incoming[t_len], dim=0), dim=0)
    )
    nll = -alpha_end[u_len]
    if length_normalize:
        nll = nll / float(max(1, u_len))
    return nll


def kl_anchor_loss(
    adapted_logits: torch.Tensor,  # [..., V+D] or [..., V]
    base_logits: torch.Tensor,  # same shape (detached reference)
    vocab_size: int = PARAKEET_VOCAB_SIZE,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Computes `KL(softmax(base / T) || softmax(adapted / T))` over token logits `0..vocab_size`
    plus duration logits `vocab_size..` (when present).

    Anchors both the token and duration distributions to the pretrained Parakeet decoder so
    personal corrections cannot cause catastrophic forgetting of general English or TDT timing.
    """
    t = max(1e-3, float(temperature))

    def _kl(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        bt = b.detach().float() / t
        at = a.float() / t
        p_b = F.softmax(bt, dim=-1)
        return (p_b * (F.log_softmax(bt, dim=-1) - F.log_softmax(at, dim=-1))).sum(dim=-1).mean()

    loss = _kl(adapted_logits[..., :vocab_size], base_logits[..., :vocab_size])
    if adapted_logits.shape[-1] > vocab_size and base_logits.shape[-1] > vocab_size:
        loss = loss + _kl(adapted_logits[..., vocab_size:], base_logits[..., vocab_size:])
    return loss * (t * t)


def select_parakeet_device(requested: str = "auto") -> torch.device:
    """Cross-platform compute device selector for Parakeet `decoder_joint` LoRA training.

    - `cuda`: selected automatically on Windows/Linux machines with an NVIDIA GPU.
    - `cpu`: default fallback everywhere (macOS Apple Silicon/Intel, Windows/Linux without GPU).
      For the tiny 8.9M-param sequential LSTM + lattice DP, multi-core CPU avoids per-step GPU
      dispatch overhead and trains 100 clips in ~15-60s on any laptop.
    - `mps`: supported when explicitly requested on Apple Silicon (`--device mps`).
    """
    req = (requested or "auto").strip().lower()
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    if req == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")
        return torch.device("mps")
    if req == "cpu":
        return torch.device("cpu")
    # auto: prefer CUDA when present; otherwise CPU (fast, deterministic, zero-VRAM across OSes).
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def greedy_tdt_decode_torch(
    model: ParakeetDecoderJoint,
    enc_frames: torch.Tensor,  # [1, 1024, T]
    blank_idx: int = PARAKEET_BLANK_IDX,
    max_tokens_per_step: int = 10,
) -> list[int]:
    """Pure-PyTorch greedy TDT decoding matching Bugle's Rust `parakeet.rs` loop."""
    device = next(model.parameters()).device
    enc = enc_frames.to(device)
    t_len = int(enc.shape[2])
    h = torch.zeros(model.lstm_layers, 1, model.pred_hidden, device=device, dtype=enc.dtype)
    c = torch.zeros(model.lstm_layers, 1, model.pred_hidden, device=device, dtype=enc.dtype)
    last_tok = torch.tensor([[blank_idx]], dtype=torch.long, device=device)

    emitted: list[int] = []
    t = 0
    emitted_on_frame = 0
    with torch.no_grad():
        while t < t_len:
            frame = enc[:, :, t : t + 1]  # [1, 1024, 1]
            logits, next_h, next_c = model(frame, last_tok, h, c)
            vec = logits[0, 0, 0]
            tok_idx = int(torch.argmax(vec[: model.vocab_size]).item())
            step = int(torch.argmax(vec[model.vocab_size :]).item())
            if tok_idx != blank_idx:
                h, c = next_h, next_c
                last_tok[0, 0] = tok_idx
                emitted.append(tok_idx)
                emitted_on_frame += 1
            if step > 0:
                t += step
                emitted_on_frame = 0
            elif tok_idx == blank_idx or emitted_on_frame >= max_tokens_per_step:
                t += 1
                emitted_on_frame = 0
    return emitted
