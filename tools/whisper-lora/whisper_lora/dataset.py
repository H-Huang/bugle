"""Local Bugle voice dataset ingestion, silence trimming, and stratified splitting."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from dataclasses import asdict, dataclass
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


def default_computer_hud_dir() -> Path:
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


def collect_samples(
    hud_dir: Path | None = None,
    include_dev_recorder: bool = False,
    include_system_audio: bool = False,
    extra_manifests: Sequence[Path] = (),
    min_pseudo_prob: float = 0.70,
) -> list[VoiceSample]:
    """Collects deduplicated usable training samples across all configured local sources."""
    root = hud_dir or default_computer_hud_dir()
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

    # Deduplicate by resolved audio path, keeping higher-quality labels if duplicates exist.
    priority = {"gold_user_edit": 3, "silver_llm_polish": 2, "pseudo_large_model": 1}
    by_path: dict[str, VoiceSample] = {}
    for sample in collected:
        key = str(Path(sample.audio_path).resolve())
        prev = by_path.get(key)
        if prev is None or priority[sample.quality] > priority[prev.quality]:
            by_path[key] = sample
    return sorted(by_path.values(), key=lambda s: s.clip_id)


def summarize_samples(samples: Iterable[VoiceSample]) -> DatasetSummary:
    return summarize_qualities((s.quality, s.duration_secs) for s in samples)


def split_train_val(
    samples: Sequence[VoiceSample],
    val_ratio: float = 0.15,
    seed: str = "whisper-lora-v1",
) -> tuple[list[VoiceSample], list[VoiceSample]]:
    """Deterministic quality-stratified split so held-out eval never leaks into training."""
    if len(samples) <= 1:
        return list(samples), []

    buckets: dict[str, list[VoiceSample]] = {}
    for s in samples:
        buckets.setdefault(s.quality, []).append(s)

    train: list[VoiceSample] = []
    val: list[VoiceSample] = []

    for quality, items in sorted(buckets.items()):
        ordered = sorted(
            items,
            key=lambda s: hashlib.sha256(f"{seed}:{s.clip_id}".encode("utf-8")).hexdigest(),
        )
        n = len(ordered)
        if n == 1:
            train.extend(ordered)
            continue
        n_val = max(1, int(round(n * val_ratio)))
        n_val = min(n_val, n - 1)
        val.extend(ordered[:n_val])
        train.extend(ordered[n_val:])

    # If every bucket had size 1 so val ended up empty, hold out the last sample.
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
