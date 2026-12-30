"""Pure-NumPy NeMo 128-mel preprocessor and SentencePiece BPE tokenizer for Parakeet TDT.

Matches `crates/dictation-core/src/nemo_mel.rs` and `crates/dictation-core/src/context_bias.rs`
exactly so encoder embeddings precomputed in Python are numerically identical to Bugle's Rust
runtime on macOS, Windows, and Linux.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

NEMO_SAMPLE_RATE = 16_000
NEMO_N_FFT = 512
NEMO_N_FREQS = NEMO_N_FFT // 2 + 1  # 257
NEMO_WIN_LENGTH = 400
NEMO_WIN_PAD = (NEMO_N_FFT - NEMO_WIN_LENGTH) // 2  # 56
NEMO_HOP_LENGTH = 160
NEMO_N_MELS = 128
NEMO_PREEMPH = 0.97
NEMO_LOG_ZERO_GUARD = 1.0 / 16_777_216.0  # 2^-24


def _hz_to_mel_slaney(f: float) -> float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    if f >= min_log_hz:
        return min_log_mel + math.log(f / min_log_hz) / logstep
    return f / f_sp


def _mel_to_hz_slaney(m: float) -> float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    if m >= min_log_mel:
        return min_log_hz * math.exp(logstep * (m - min_log_mel))
    return f_sp * m


@lru_cache(maxsize=1)
def _nemo_mel_tables() -> tuple[np.ndarray, np.ndarray]:
    """Returns `(padded_hann_window_512, mel_filterbank_128x257)` as float32."""
    win = np.zeros(NEMO_N_FFT, dtype=np.float32)
    win[NEMO_WIN_PAD : NEMO_WIN_PAD + NEMO_WIN_LENGTH] = np.hanning(NEMO_WIN_LENGTH).astype(
        np.float32
    )

    fft_freqs = np.linspace(0.0, NEMO_SAMPLE_RATE / 2.0, NEMO_N_FREQS, dtype=np.float64)
    m_min = _hz_to_mel_slaney(0.0)
    m_max = _hz_to_mel_slaney(NEMO_SAMPLE_RATE / 2.0)
    mel_pts = np.linspace(m_min, m_max, NEMO_N_MELS + 2, dtype=np.float64)
    hz = np.array([_mel_to_hz_slaney(float(m)) for m in mel_pts], dtype=np.float64)

    fb = np.zeros((NEMO_N_MELS, NEMO_N_FREQS), dtype=np.float32)
    for m in range(NEMO_N_MELS):
        f_left, f_center, f_right = hz[m], hz[m + 1], hz[m + 2]
        enorm = 2.0 / (f_right - f_left)
        lower = (fft_freqs - f_left) / (f_center - f_left)
        upper = (f_right - fft_freqs) / (f_right - f_center)
        fb[m] = (np.maximum(0.0, np.minimum(lower, upper)) * enorm).astype(np.float32)
    return win, fb


def extract_nemo_128_mel_features(pcm_16k: np.ndarray) -> tuple[np.ndarray, int]:
    """Extracts NeMo 128-mel features `[1, 128, n_frames]` and `valid_frames` from 16 kHz mono PCM.

    Matches `dictation_core::extract_nemo_128_mel_features` (`preemph=0.97`, center zero-pad 256,
    `n_fft=512`, `win_length=400`, `hop=160`, Slaney 128-mel, `ln(E + 2^-24)`, Bessel per-bin
    normalization over `0..valid_frames`, trailing masked frame zeroed).
    """
    pcm = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
    if pcm.size == 0:
        return np.zeros((1, NEMO_N_MELS, 0), dtype=np.float32), 0

    # Pre-emphasis: y[0] = x[0], y[t] = x[t] - 0.97 * x[t-1]
    pre = np.empty_like(pcm)
    pre[0] = pcm[0]
    if pcm.size > 1:
        pre[1:] = pcm[1:] - NEMO_PREEMPH * pcm[:-1]

    pad = NEMO_N_FFT // 2
    padded = np.pad(pre, (pad, pad), mode="constant", constant_values=0.0)
    n_frames = 1 + (padded.size - NEMO_N_FFT) // NEMO_HOP_LENGTH
    valid_frames = pcm.size // NEMO_HOP_LENGTH
    if valid_frames == 0 or n_frames == 0:
        return np.zeros((1, NEMO_N_MELS, 0), dtype=np.float32), 0

    win, fb = _nemo_mel_tables()
    # Strided framing [n_frames, 512]
    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, NEMO_N_FFT),
        strides=(stride * NEMO_HOP_LENGTH, stride),
    )
    windowed = frames * win[None, :]
    spec = np.fft.rfft(windowed, n=NEMO_N_FFT, axis=1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)  # [n_frames, 257]

    mel = fb @ power.T  # [128, n_frames]
    log_mel = np.log(mel + NEMO_LOG_ZERO_GUARD).astype(np.float32)

    # Per-feature Bessel mean/std normalization over 0..valid_frames, zeroing trailing masked frames.
    active = log_mel[:, :valid_frames].astype(np.float64)
    mean = active.mean(axis=1, keepdims=True)
    if valid_frames > 1:
        var = ((active - mean) ** 2).sum(axis=1, keepdims=True) / float(valid_frames - 1)
    else:
        var = np.zeros_like(mean)
    std = np.sqrt(var) + 1e-5
    normed = np.zeros_like(log_mel, dtype=np.float32)
    normed[:, :valid_frames] = ((active - mean) / std).astype(np.float32)
    return normed[None, :, :], int(valid_frames)


class ParakeetVocab:
    """Parakeet TDT SentencePiece BPE vocabulary with shortest-path DP encoder/decoder."""

    def __init__(self, tokens: Sequence[str], blank_idx: int) -> None:
        self.tokens = list(tokens)
        self.blank_idx = int(blank_idx)
        self.piece_to_id: dict[str, int] = {}
        self.supported_chars: set[str] = set()
        self.max_piece_len = 0
        for idx, piece in enumerate(self.tokens):
            if idx == self.blank_idx or not piece:
                continue
            if piece.startswith("<") and piece.endswith(">") and len(piece) >= 3:
                continue
            self.max_piece_len = max(self.max_piece_len, len(piece))
            self.piece_to_id.setdefault(piece, idx)
            self.supported_chars.update(piece)

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    @classmethod
    def load(cls, path: str | Path) -> "ParakeetVocab":
        text = Path(path).read_text(encoding="utf-8")
        return cls.parse(text)

    @classmethod
    def parse(cls, content: str) -> "ParakeetVocab":
        pairs: list[tuple[int, str]] = []
        for raw_line in content.splitlines():
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            parts = line.rsplit(" ", 1)
            if len(parts) != 2:
                continue
            tok, id_str = parts
            pairs.append((int(id_str), tok.replace("\u2581", " ")))
        if not pairs:
            raise ValueError("Parakeet vocab.txt is empty")
        max_id = max(idx for idx, _ in pairs)
        tokens = [""] * (max_id + 1)
        blank_idx = None
        for idx, tok in pairs:
            if tok == "<blk>":
                blank_idx = idx
            tokens[idx] = tok
        if blank_idx is None:
            raise ValueError("Parakeet vocab.txt missing <blk> token")
        return cls(tokens=tokens, blank_idx=blank_idx)

    def _normalize_text(self, text: str) -> str:
        """Normalizes typographic punctuation to ASCII equivalents and strips characters outside
        the vocabulary alphabet BEFORE collapsing whitespace, preventing silent apostrophe loss
        (`don’t` -> `dont`) and stray bare-space tokens around emojis or dashes."""
        normalized = (
            text.replace("\u2018", "'")
            .replace("\u2019", "'")
            .replace("\u02bc", "'")
            .replace("\u2032", "'")
            .replace("\u201c", '"')
            .replace("\u201d", '"')
            .replace("\u2033", '"')
            .replace("\u2013", " ")
            .replace("\u2014", " ")
            .replace("\u2212", "-")
            .replace("\u2026", "...")
            .replace("\u00a0", " ")
            .replace("\u2009", " ")
            .replace("\u202f", " ")
        )
        filtered = "".join(
            ch if (ch.isspace() or ch in self.supported_chars) else ""
            for ch in normalized
        )
        return " ".join(filtered.strip().split())

    def encode(self, text: str) -> list[int]:
        """Encodes utterance text into Parakeet BPE token IDs (with SentencePiece leading space).

        Matches `BpeTokenizer::encode` (minimum token count, tie-break by lowest sum of token IDs).
        Typographic punctuation is normalized to ASCII and unknown characters are stripped cleanly
        before whitespace collapsing so no stray bare-space tokens are emitted.
        """
        cleaned = self._normalize_text(text)
        if not cleaned:
            return []
        surface = " " + cleaned
        n = len(surface)
        # dp[pos] = (token_count, id_sum, prev_pos, tok_id)
        dp: list[tuple[int, int, int, int] | None] = [None] * (n + 1)
        dp[0] = (0, 0, 0, 0)

        for start in range(n):
            cur = dp[start]
            if cur is None:
                continue
            cur_cnt, cur_sum, _, _ = cur
            matched_any = False
            max_end = min(n, start + self.max_piece_len)
            for end in range(start + 1, max_end + 1):
                tok_id = self.piece_to_id.get(surface[start:end])
                if tok_id is not None:
                    matched_any = True
                    cand = (cur_cnt + 1, cur_sum + tok_id, start, tok_id)
                    best = dp[end]
                    if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                        dp[end] = cand
            if not matched_any:
                # Fallback: skip unrepresentable character (e.g. stray emoji) with high penalty
                cand = (cur_cnt + 100, cur_sum, start, -1)
                best = dp[start + 1]
                if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                    dp[start + 1] = cand

        if dp[n] is None:
            return []
        out: list[int] = []
        pos = n
        while pos > 0:
            entry = dp[pos]
            assert entry is not None
            _, _, prev, tok_id = entry
            if tok_id >= 0:
                out.append(tok_id)
            pos = prev
        out.reverse()
        return out

    def decode(self, token_ids: Sequence[int]) -> str:
        pieces = [
            self.tokens[i]
            for i in token_ids
            if 0 <= i < len(self.tokens) and i != self.blank_idx and i != 0
        ]
        return "".join(pieces).strip()
