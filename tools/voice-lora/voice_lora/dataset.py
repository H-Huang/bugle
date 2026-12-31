"""Local Bugle voice dataset ingestion, silence trimming, and stratified splitting."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import soundfile as sf

from .tiering import DatasetSummary, LoraTrainingPlan, summarize_qualities

WHISPER_SAMPLE_RATE = 16_000
MAX_WHISPER_SECS = 30.0
MIN_SPEECH_SECS = 0.35


@dataclass(frozen=True)
class VoiceSample:
    clip_id: str
    audio_path: str
    text: str
    quality: str  # "gold_user_edit" | "silver_llm_polish" | "pseudo_large_model"
    duration_secs: float
    source: str
    avg_token_prob: float | None = None
    speaker_id: str | None = None

    def to_manifest_dict(self) -> dict:
        return asdict(self)


def default_bugle_dir() -> Path:
    system = platform.system()
    if system == "Darwin":
        base = Path.home() / "Library" / "Application Support"
    elif system == "Windows":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME")
        base = Path(xdg) if xdg else Path.home() / ".config"
    primary = base / "bugle"
    legacy = base / "computer-hud"
    if not primary.exists() and legacy.exists():
        return legacy
    return primary


default_computer_hud_dir = default_bugle_dir


def load_audio_16k_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """Reads a WAV/FLAC/OGG file as float32 mono at 16 kHz (linear resampling if needed)."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if sr != WHISPER_SAMPLE_RATE and len(audio) > 0:
        new_len = max(1, int(round(len(audio) * WHISPER_SAMPLE_RATE / sr)))
        old_idx = np.linspace(0.0, len(audio) - 1, num=len(audio), dtype=np.float32)
        new_idx = np.linspace(0.0, len(audio) - 1, num=new_len, dtype=np.float32)
        audio = np.interp(new_idx, old_idx, audio).astype(np.float32)
        sr = WHISPER_SAMPLE_RATE
    return audio, sr


def trim_silence(
    audio: np.ndarray,
    sample_rate: int = WHISPER_SAMPLE_RATE,
    frame_ms: int = 30,
    pad_ms: int = 250,
    max_secs: float = MAX_WHISPER_SECS,
) -> np.ndarray:
    """Trims dead leading/trailing silence while preserving natural onset/offset padding.

    Uses an adaptive RMS gate relative to the clip's peak energy so both quiet USB mics
    and hot headsets keep soft consonants while stripping 10-20s of empty ring-buffer tail.
    """
    if len(audio) == 0:
        return audio
    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    n_frames = len(audio) // frame_len
    if n_frames == 0:
        return audio[: int(sample_rate * max_secs)]

    trimmed_view = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(trimmed_view * trimmed_view, axis=1) + 1e-12)
    peak_rms = float(np.max(rms))
    if peak_rms < 1e-5:
        return audio[: int(sample_rate * max_secs)]

    # Adaptive floor: 8% of peak RMS, bounded to a sensible speech energy floor.
    threshold = max(peak_rms * 0.08, 0.002)
    active = np.flatnonzero(rms >= threshold)
    if len(active) == 0:
        return audio[: int(sample_rate * max_secs)]

    pad_samples = int(sample_rate * pad_ms / 1000)
    start = max(0, int(active[0]) * frame_len - pad_samples)
    end = min(len(audio), int(active[-1] + 1) * frame_len + pad_samples)
    sliced = audio[start:end]

    max_samples = int(sample_rate * max_secs)
    if len(sliced) > max_samples:
        # Keep the trailing 30s where the most recent utterance resides.
        sliced = sliced[-max_samples:]
    return sliced.astype(np.float32)


def _normalize_quality(raw: str | None) -> str:
    q = (raw or "").strip().lower()
    if q in ("gold_user_edit", "gold", "user_edit"):
        return "gold_user_edit"
    if q in ("silver_llm_polish", "silver", "llm_polish"):
        return "silver_llm_polish"
    return "pseudo_large_model"


def _probe_duration_secs(path: Path) -> float | None:
    try:
        info = sf.info(str(path))
        if info.samplerate > 0:
            return float(info.frames) / float(info.samplerate)
    except Exception:
        return None
    return None


def load_voice_dataset_manifest(
    voice_dataset_dir: Path,
    min_pseudo_prob: float = 0.70,
    include_system_audio: bool = False,
) -> list[VoiceSample]:
    """Loads clips from Bugle's `voice-dataset/manifest.jsonl`."""
    manifest_path = voice_dataset_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        return []

    samples: list[VoiceSample] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            quality = _normalize_quality(rec.get("labelQuality") or rec.get("label_quality"))
            speaker_id = rec.get("speakerId") or rec.get("speaker_id")
            app_category = str(rec.get("appCategory") or rec.get("app_category") or "")
            # Never train on clips the user explicitly excluded in the Voice Dataset Inspector.
            if rec.get("excludedFromTraining") or rec.get("excluded_from_training"):
                continue
            # Never train on un-corrected `record_flag` mishears (known wrong text until fixed!).
            if app_category.startswith("record_flag") and quality != "gold_user_edit":
                continue
            # Never train clean replay on clips the user flagged or heavily backspaced without editing.
            if (
                rec.get("excludedFromPseudo") or rec.get("excluded_from_pseudo")
            ) and quality != "gold_user_edit":
                continue
            # Keep YouTube / system-audio clips separate from personal-voice LoRA unless opted in.
            if speaker_id == "system_audio" and not include_system_audio:
                continue
            avg_prob = rec.get("avgTokenProb")
            if avg_prob is None:
                avg_prob = rec.get("avg_token_prob")
            if (
                quality == "pseudo_large_model"
                and avg_prob is not None
                and float(avg_prob) < min_pseudo_prob
            ):
                continue

            text = (
                rec.get("userCorrectedText")
                or rec.get("user_corrected_text")
                or rec.get("polishedText")
                or rec.get("polished_text")
                or rec.get("rawFinalText")
                or rec.get("raw_final_text")
                or rec.get("text")
                or ""
            ).strip()
            if not text:
                continue

            rel_audio = rec.get("audioPath") or rec.get("audio_path") or ""
            if not rel_audio:
                continue
            audio_path = Path(rel_audio)
            if not audio_path.is_absolute():
                audio_path = voice_dataset_dir / audio_path
            if not audio_path.is_file():
                continue

            duration_ms = rec.get("durationMs") or rec.get("duration_ms")
            if duration_ms is not None:
                duration_secs = float(duration_ms) / 1000.0
            else:
                duration_secs = _probe_duration_secs(audio_path) or 0.0
            if duration_secs < MIN_SPEECH_SECS:
                continue

            clip_id = str(rec.get("id") or f"voice-{line_no}")
            samples.append(
                VoiceSample(
                    clip_id=clip_id,
                    audio_path=str(audio_path),
                    text=text,
                    quality=quality,
                    duration_secs=min(duration_secs, MAX_WHISPER_SECS),
                    source="voice_dataset",
                    avg_token_prob=float(avg_prob) if avg_prob is not None else None,
                    speaker_id=rec.get("speakerId") or rec.get("speaker_id"),
                )
            )
    return samples


def load_dev_recorder_clips(dev_recorder_dir: Path) -> list[VoiceSample]:
    """Optionally loads unflagged/corrected utterances from `dev-recorder/` for early testing.

    Note: Flag bundles (`flags/*/manifest.json`) often store a developer bug *note* rather than
    a full transcript, so flags are only included when an explicit `correctedText` field exists.
    """
    samples: list[VoiceSample] = []

    clips_dir = dev_recorder_dir / "clips"
    if clips_dir.is_dir():
        for meta_path in sorted(clips_dir.glob("*/meta.json")):
            try:
                rec = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if rec.get("excludedFromTraining") or rec.get("excluded_from_training"):
                continue
            text = (
                rec.get("correctedText")
                or rec.get("finalText")
                or rec.get("typedText")
                or ""
            ).strip()
            if not text:
                continue
            # Prefer `processed.wav` because that matches the post-DSP PCM Whisper receives live.
            wav = meta_path.parent / "processed.wav"
            if not wav.is_file():
                wav = meta_path.parent / "raw.wav"
            if not wav.is_file():
                continue
            dur = float(rec.get("audioSecs") or 0.0) or (_probe_duration_secs(wav) or 0.0)
            if dur < MIN_SPEECH_SECS:
                continue
            quality = "gold_user_edit" if rec.get("correctedText") else "pseudo_large_model"
            samples.append(
                VoiceSample(
                    clip_id=f"devclip-{rec.get('id') or meta_path.parent.name}",
                    audio_path=str(wav),
                    text=text,
                    quality=quality,
                    duration_secs=min(dur, MAX_WHISPER_SECS),
                    source="dev_recorder_clip",
                )
            )

    flags_dir = dev_recorder_dir / "flags"
    if flags_dir.is_dir():
        for manifest_path in sorted(flags_dir.glob("*/manifest.json")):
            try:
                rec = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if rec.get("excludedFromTraining") or rec.get("excluded_from_training"):
                continue
            corrected = (rec.get("correctedText") or rec.get("userCorrectedText") or "").strip()
            if not corrected:
                continue
            wav = manifest_path.parent / "processed.wav"
            if not wav.is_file():
                wav = manifest_path.parent / "raw.wav"
            if not wav.is_file():
                continue
            dur = float(rec.get("audioSeconds") or 0.0) or (_probe_duration_secs(wav) or 0.0)
            if dur < MIN_SPEECH_SECS:
                continue
            samples.append(
                VoiceSample(
                    clip_id=f"devflag-{rec.get('id') or manifest_path.parent.name}",
                    audio_path=str(wav),
                    text=corrected,
                    quality="gold_user_edit",
                    duration_secs=min(dur, MAX_WHISPER_SECS),
                    source="dev_recorder_flag",
                )
            )

    return samples


def load_custom_manifest(manifest_path: Path) -> list[VoiceSample]:
    """Loads a simple JSONL manifest (`audio_path`, `text`, optional `quality`, `clip_id`)."""
    if not manifest_path.is_file():
        return []
    samples: list[VoiceSample] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for idx, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            text = (rec.get("text") or "").strip()
            raw_audio = rec.get("audio_path") or rec.get("audioPath") or ""
            if not text or not raw_audio:
                continue
            audio_path = Path(raw_audio)
            if not audio_path.is_absolute():
                audio_path = manifest_path.parent / audio_path
            if not audio_path.is_file():
                continue
            dur = float(rec.get("duration_secs") or 0.0) or (_probe_duration_secs(audio_path) or 0.0)
            if dur < MIN_SPEECH_SECS:
                continue
            samples.append(
                VoiceSample(
                    clip_id=str(rec.get("clip_id") or rec.get("id") or f"custom-{idx}"),
                    audio_path=str(audio_path),
                    text=text,
                    quality=_normalize_quality(rec.get("quality") or rec.get("label_quality")),
                    duration_secs=min(dur, MAX_WHISPER_SECS),
                    source=str(rec.get("source") or manifest_path.name),
                )
            )
    return samples


@dataclass(frozen=True)
class SampleHygiene:
    status: str  # "clean" | "needs_review" | "quarantined"
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    raw_duration_secs: float = 0.0
    trimmed_duration_secs: float = 0.0
    speech_rms: float = 0.0
    peak_rms: float = 0.0
    word_count: int = 0
    words_per_sec: float = 0.0

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "reasons": list(self.reasons),
            "warnings": list(self.warnings),
            "raw_duration_secs": round(self.raw_duration_secs, 2),
            "trimmed_duration_secs": round(self.trimmed_duration_secs, 2),
            "speech_rms": round(self.speech_rms, 5),
            "peak_rms": round(self.peak_rms, 5),
            "word_count": self.word_count,
            "words_per_sec": round(self.words_per_sec, 2),
        }


_NON_WORD_RE = re.compile(r"[^\w\s']+")
_WHITESPACE_RE = re.compile(r"\s+")
# Standalone spoken hesitation fillers that Bugle's deterministic text pipeline already strips.
# Scoring LoRA promotion gates invariant to these prevents an adapter from "passing" solely by
# learning to drop "um"/"uh" instead of improving actual vocabulary/accent recognition.
SPOKEN_FILLER_TOKENS: frozenset[str] = frozenset({"um", "uh", "erm", "hmm", "mm", "uhh", "umm"})
_SINGLE_LETTER_STUTTER_RE = re.compile(
    r"(?<![a-zA-Z'])\b([b-hj-z])\s+\1[a-z]{2,}\b", re.IGNORECASE
)
_REPEATED_SENTENCE_RE = re.compile(
    r"([a-z0-9']+(?:\s+[a-z0-9']+){3,})[.!?,;\s]+\1\b", re.IGNORECASE
)


def normalize_text_key(text: str, *, strip_fillers: bool = False) -> str:
    cleaned = _NON_WORD_RE.sub(" ", text.lower())
    normalized = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if not strip_fillers or not normalized:
        return normalized
    return " ".join(tok for tok in normalized.split() if tok not in SPOKEN_FILLER_TOKENS)


def audio_frame_count(path: str | Path) -> int | None:
    """Returns exact sample frame count for fast cross-source raw-vs-processed dedup."""
    try:
        info = sf.info(str(path))
        return int(info.frames) if info.frames > 0 else None
    except Exception:
        return None


def audio_acoustic_fingerprint(path: str | Path) -> str | None:
    """Computes a compact duration + 64-bin normalized RMS fingerprint for cross-source dedup.

    Two WAV copies of the same utterance (e.g. `voice-dataset/clips/<uuid>.wav` and
    `dev-recorder/clips/<ts>/processed.wav`) hash identically even when saved under
    different filenames or metadata headers.
    """
    try:
        audio, sr = load_audio_16k_mono(path)
    except Exception:
        return None
    if len(audio) == 0 or sr <= 0:
        return None
    dur_bucket = int(round((len(audio) / float(sr)) * 10.0))  # 100 ms resolution
    bins = 64
    chunk = max(1, len(audio) // bins)
    usable = audio[: chunk * bins]
    if len(usable) < bins:
        env = np.zeros(bins, dtype=np.uint8)
    else:
        framed = usable.reshape(bins, chunk)
        rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-12)
        peak = float(np.max(rms))
        if peak > 1e-6:
            env = np.clip(np.round((rms / peak) * 15.0), 0, 15).astype(np.uint8)
        else:
            env = np.zeros(bins, dtype=np.uint8)
    digest = hashlib.sha256(f"{dur_bucket}:".encode("ascii") + env.tobytes()).hexdigest()[:16]
    return f"{dur_bucket}:{digest}"


def check_sample_hygiene(sample: VoiceSample) -> SampleHygiene:
    """Fast, model-free audio/text sanity gate for local voice training clips."""
    words = [w for w in normalize_text_key(sample.text).split() if w]
    word_count = len(words)

    try:
        raw_audio, sr = load_audio_16k_mono(sample.audio_path)
    except Exception:
        return SampleHygiene(
            status="quarantined",
            reasons=("unreadable_audio",),
            word_count=word_count,
        )

    raw_dur = float(len(raw_audio)) / float(sr) if sr > 0 else 0.0
    trimmed = trim_silence(raw_audio, sr)
    trim_dur = float(len(trimmed)) / float(sr) if sr > 0 else 0.0

    if len(trimmed) > 0:
        speech_rms = float(np.sqrt(np.mean(trimmed * trimmed) + 1e-12))
        frame_len = max(1, int(sr * 0.03))
        n_frames = len(trimmed) // frame_len
        if n_frames > 0:
            frames = trimmed[: n_frames * frame_len].reshape(n_frames, frame_len)
            peak_rms = float(np.max(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)))
        else:
            peak_rms = speech_rms
    else:
        speech_rms = 0.0
        peak_rms = 0.0

    wps = float(word_count) / max(trim_dur, 0.1) if word_count > 0 else 0.0

    reasons: list[str] = []
    warnings: list[str] = []

    if trim_dur < MIN_SPEECH_SECS or speech_rms < 0.0015 or peak_rms < 0.005:
        reasons.append("silent_or_empty_audio")
    if raw_dur > 31.0 and trim_dur >= 29.5:
        reasons.append("unaligned_ring_buffer")
    if 29.95 <= raw_dur <= 30.05 and word_count >= 20 and wps > 3.8:
        reasons.append("exact_cap_truncation")
    if word_count >= 4 and wps > 6.0:
        reasons.append("implausible_speaking_rate_high")
    if word_count >= 4 and trim_dur >= 12.0 and wps < 0.35:
        reasons.append("implausible_speaking_rate_low")

    if "..." in sample.text or "…" in sample.text:
        warnings.append("ellipsis_in_transcript")
    if _SINGLE_LETTER_STUTTER_RE.search(sample.text) or _REPEATED_SENTENCE_RE.search(
        normalize_text_key(sample.text)
    ):
        warnings.append("stutter_or_duplicate_fragment")

    if reasons:
        status = "quarantined"
    elif warnings:
        status = "needs_review"
    else:
        status = "clean"

    return SampleHygiene(
        status=status,
        reasons=tuple(reasons),
        warnings=tuple(warnings),
        raw_duration_secs=raw_dur,
        trimmed_duration_secs=trim_dur,
        speech_rms=speech_rms,
        peak_rms=peak_rms,
        word_count=word_count,
        words_per_sec=wps,
    )


def _source_priority(source: str) -> int:
    if source == "voice_dataset":
        return 3
    if source == "dev_recorder_clip":
        return 1
    if source == "dev_recorder_flag":
        return 0
    return 2


def collect_samples(
    hud_dir: Path | None = None,
    include_dev_recorder: bool = False,
    include_system_audio: bool = False,
    extra_manifests: Sequence[Path] = (),
    min_pseudo_prob: float = 0.70,
    filter_hygiene: bool = True,
    deduplicate: bool = True,
) -> list[VoiceSample]:
    """Collects deduplicated, hygiene-checked training samples across local sources."""
    root = hud_dir or default_bugle_dir()
    collected: list[VoiceSample] = []
    collected.extend(
        load_voice_dataset_manifest(
            root / "voice-dataset",
            min_pseudo_prob=min_pseudo_prob,
            include_system_audio=include_system_audio,
        )
    )
    if include_dev_recorder:
        collected.extend(load_dev_recorder_clips(root / "dev-recorder"))
    for manifest in extra_manifests:
        collected.extend(load_custom_manifest(manifest))

    if not deduplicate:
        if not filter_hygiene:
            return sorted(collected, key=lambda s: s.clip_id)
        return sorted(
            [s for s in collected if check_sample_hygiene(s).status != "quarantined"],
            key=lambda s: s.clip_id,
        )

    # Deduplicate across sources so identical recordings in `voice-dataset/` and `dev-recorder/`
    # never leak across train/val or train simultaneously on raw + edited labels.
    quality_priority = {"gold_user_edit": 3, "silver_llm_polish": 2, "pseudo_large_model": 1}

    def _rank(s: VoiceSample) -> tuple[int, int, str]:
        return (quality_priority.get(s.quality, 0), _source_priority(s.source), s.clip_id)

    # Pass 1: exact resolved audio path.
    by_path: dict[str, VoiceSample] = {}
    for sample in collected:
        key = str(Path(sample.audio_path).resolve())
        prev = by_path.get(key)
        if prev is None or _rank(sample) > _rank(prev):
            by_path[key] = sample

    # Pass 2: cross-source acoustic & transcript deduplication, plus exact same-source duplicates.
    # Sort highest-priority first so canonical `voice_dataset` / `gold_user_edit` samples win.
    ordered = sorted(by_path.values(), key=_rank, reverse=True)
    kept: list[VoiceSample] = []
    seen_audio_by_source: dict[str, set[str]] = {}
    seen_frames_by_source: dict[int, set[str]] = {}
    seen_audio_text: set[tuple[str, str]] = set()
    seen_text_by_source: dict[str, set[str]] = {}
    seen_spaceless_by_source: dict[str, set[str]] = {}

    for sample in ordered:
        text_key = normalize_text_key(sample.text)
        spaceless_key = text_key.replace(" ", "") if len(text_key) >= 20 else ""
        fp = audio_acoustic_fingerprint(sample.audio_path)
        frames = audio_frame_count(sample.audio_path)

        # Same recording captured by another source (handles both exact PCM copies and
        # raw-vs-processed pairs that share the exact sample frame count).
        if fp is not None:
            prior_sources = seen_audio_by_source.get(fp)
            if prior_sources and any(src != sample.source for src in prior_sources):
                continue
            if (fp, text_key) in seen_audio_text:
                continue
        if frames is not None and frames >= WHISPER_SAMPLE_RATE:
            prior_frame_sources = seen_frames_by_source.get(frames)
            if prior_frame_sources and any(src != sample.source for src in prior_frame_sources):
                continue

        # Same utterance text captured by another source (e.g. 60s dev_recorder_flag ring vs
        # bounded voice_dataset clip, even if a missing-space typo was later fixed in one copy).
        if text_key:
            prior_text_sources = seen_text_by_source.get(text_key)
            if prior_text_sources and any(src != sample.source for src in prior_text_sources):
                continue
        if spaceless_key:
            prior_compact_sources = seen_spaceless_by_source.get(spaceless_key)
            if prior_compact_sources and any(src != sample.source for src in prior_compact_sources):
                continue

        if filter_hygiene and check_sample_hygiene(sample).status == "quarantined":
            continue

        kept.append(sample)
        if fp is not None:
            seen_audio_by_source.setdefault(fp, set()).add(sample.source)
            seen_audio_text.add((fp, text_key))
        if frames is not None and frames >= WHISPER_SAMPLE_RATE:
            seen_frames_by_source.setdefault(frames, set()).add(sample.source)
        if text_key:
            seen_text_by_source.setdefault(text_key, set()).add(sample.source)
        if spaceless_key:
            seen_spaceless_by_source.setdefault(spaceless_key, set()).add(sample.source)

    return sorted(kept, key=lambda s: s.clip_id)


def summarize_samples(samples: Iterable[VoiceSample]) -> DatasetSummary:
    return summarize_qualities((s.quality, s.duration_secs) for s in samples)


def split_train_val(
    samples: Sequence[VoiceSample],
    val_ratio: float = 0.15,
    seed: str = "voice-lora-v1",
) -> tuple[list[VoiceSample], list[VoiceSample]]:
    """Deterministic quality-stratified split grouped by normalized text to prevent leakage."""
    if len(samples) <= 1:
        return list(samples), []

    buckets: dict[str, list[VoiceSample]] = {}
    for s in samples:
        buckets.setdefault(s.quality, []).append(s)

    train: list[VoiceSample] = []
    val: list[VoiceSample] = []

    for quality, items in sorted(buckets.items()):
        # Group identical normalized texts (e.g. repeated enrollment prompts) so train and val
        # never share the exact same sentence.
        groups: dict[str, list[VoiceSample]] = {}
        for s in items:
            gkey = normalize_text_key(s.text) or s.clip_id
            groups.setdefault(gkey, []).append(s)

        ordered_groups = sorted(
            groups.items(),
            key=lambda kv: hashlib.sha256(f"{seed}:{quality}:{kv[0]}".encode("utf-8")).hexdigest(),
        )
        n_groups = len(ordered_groups)
        if n_groups == 1:
            for _, gitems in ordered_groups:
                train.extend(gitems)
            continue
        n_val_groups = max(1, int(round(n_groups * val_ratio)))
        n_val_groups = min(n_val_groups, n_groups - 1)
        for _, gitems in ordered_groups[:n_val_groups]:
            val.extend(gitems)
        for _, gitems in ordered_groups[n_val_groups:]:
            train.extend(gitems)

    # If every bucket had 1 group so val ended up empty, hold out the last sample.
    if not val and len(train) >= 2:
        val.append(train.pop())

    return train, val


def expand_weighted_samples(
    train_samples: Sequence[VoiceSample],
    plan: LoraTrainingPlan,
) -> list[VoiceSample]:
    """Upweights gold/silver samples per the selected LoRA tier policy."""
    weights = {
        "gold_user_edit": max(1, plan.gold_weight),
        "silver_llm_polish": max(1, plan.silver_weight),
        "pseudo_large_model": max(1, plan.pseudo_weight),
    }
    expanded: list[VoiceSample] = []
    for sample in train_samples:
        expanded.extend([sample] * weights.get(sample.quality, 1))
    return expanded


def write_manifest(samples: Sequence[VoiceSample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample.to_manifest_dict(), ensure_ascii=False) + "\n")
