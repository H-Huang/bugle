#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "kokoro-onnx>=0.4.5",
#   "numpy>=1.26",
#   "scipy>=1.13",
# ]
# ///
"""
Reproducibly generates dev/test-only multi-voice 16 kHz mono WAV fixtures
using Kokoro-82M (Apache-2.0 weights, MIT kokoro-onnx wrapper).

Output directory:
  apps/desktop/src-tauri/tests/fixtures/voices/

Model cache (never committed to git):
  ~/Library/Caches/computer-hud/test-fixtures/kokoro/  (macOS)
  ~/.cache/computer-hud/test-fixtures/kokoro/          (Linux)

NEVER bundle these fixtures into the shipping desktop binary or Tauri installer.
"""

from __future__ import annotations

import json
import os
import platform
import struct
import urllib.request
from pathlib import Path

import numpy as np
from kokoro_onnx import Kokoro
from scipy.signal import resample_poly

TARGET_SR = 16_000
MODEL_BASE_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
)
MODEL_FILE = "kokoro-v1.0.int8.onnx"
VOICES_FILE = "voices-v1.0.bin"

FIXTURES = [
    {
        "id": "af_heart_complete_turn",
        "voice": "af_heart",
        "lang": "en-us",
        "accent": "US English (Female)",
        "speed": 1.0,
        "text": "Please run the unit tests and summarize any failures.",
        "scenario": "complete_turn_smart_auto_submit",
    },
    {
        "id": "am_michael_keyword_send",
        "voice": "am_michael",
        "lang": "en-us",
        "accent": "US English (Male, baritone)",
        "speed": 1.0,
        "text": "Fix the authentication bug in the login handler. Send.",
        "scenario": "spoken_keyword_send_strip_and_submit",
    },
    {
        "id": "bf_emma_keyword_submit",
        "voice": "bf_emma",
        "lang": "en-gb",
        "accent": "British English (Female)",
        "speed": 1.0,
        "text": "Refactor the parser to handle empty inputs cleanly. Submit.",
        "scenario": "spoken_keyword_submit_strip_and_submit",
    },
    {
        "id": "bm_george_false_positive_send",
        "voice": "bm_george",
        "lang": "en-gb",
        "accent": "British English (Male)",
        "speed": 1.0,
        "text": "Can you send me the quarterly report before Friday?",
        "scenario": "false_positive_mid_sentence_send_preserved",
    },
    {
        "id": "am_fenrir_incomplete_hesitation",
        "voice": "am_fenrir",
        "lang": "en-us",
        "accent": "US English (Male, deep, brisk)",
        "speed": 1.15,
        "text": "I want you to update the database schema and",
        "scenario": "incomplete_mid_sentence_hesitation_holds",
    },
    {
        "id": "af_bella_fast_switch_submit",
        "voice": "af_bella",
        "lang": "en-us",
        "accent": "US English (Female, fast)",
        "speed": 1.25,
        "text": "Check why the staging deploy timed out yesterday.",
        "scenario": "fast_speaker_switch_to_submit",
    },
    {
        "id": "bm_lewis_slow_ask_hud",
        "voice": "bm_lewis",
        "lang": "en-gb",
        "accent": "British English (Male, slow)",
        "speed": 0.85,
        "text": "What does this compiler error mean?",
        "scenario": "slow_speaker_ask_hud_auto_send",
    },
    {
        "id": "af_nicole_soft_voice_flag",
        "voice": "af_nicole",
        "lang": "en-us",
        "accent": "US English (Female, soft)",
        "speed": 1.0,
        "text": "Update the readme with the new install steps. Flag this issue.",
        "scenario": "soft_voice_flag_phrase_erases_without_submit",
    },
]


def cache_dir() -> Path:
    if platform.system() == "Darwin":
        return Path.home() / "Library" / "Caches" / "computer-hud" / "test-fixtures" / "kokoro"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "computer-hud" / "test-fixtures" / "kokoro"


def ensure_file(dest: Path, url: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    return dest


def write_wav_pcm16_mono(path: Path, samples: np.ndarray, sample_rate: int = TARGET_SR) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    raw = pcm16.tobytes()
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(raw),
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        1,  # mono
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        len(raw),
    )
    path.write_bytes(header + raw)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "apps" / "desktop" / "src-tauri" / "tests" / "fixtures" / "voices"
    out_dir.mkdir(parents=True, exist_ok=True)

    cdir = cache_dir()
    model_path = ensure_file(cdir / MODEL_FILE, f"{MODEL_BASE_URL}/{MODEL_FILE}")
    voices_path = ensure_file(cdir / VOICES_FILE, f"{MODEL_BASE_URL}/{VOICES_FILE}")

    kokoro = Kokoro(str(model_path), str(voices_path))
    available = sorted(kokoro.get_voices())
    print(f"Kokoro-82M loaded ({len(available)} voices available)")

    manifest = []
    for item in FIXTURES:
        voice = item["voice"]
        if voice not in available:
            raise SystemExit(f"Voice {voice!r} not found in voices-v1.0.bin: {available}")

        samples, sr = kokoro.create(
            item["text"],
            voice=voice,
            speed=item["speed"],
            lang=item["lang"],
        )
        samples = np.asarray(samples, dtype=np.float32)

        # Resample 24 kHz -> 16 kHz cleanly with polyphase filter (up=2, down=3 for 24000 -> 16000)
        if sr != TARGET_SR:
            from math import gcd

            g = gcd(sr, TARGET_SR)
            samples = resample_poly(samples, TARGET_SR // g, sr // g).astype(np.float32)

        # Normalize peak to -3 dBFS (~0.708) so quiet/loud DSP perturbations start from a calibrated level
        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        if peak > 1e-6:
            samples = samples * (0.708 / peak)

        # Pad 200 ms leading + 300 ms trailing silence for clean speech onset & turn offset
        lead = np.zeros(int(TARGET_SR * 0.20), dtype=np.float32)
        tail = np.zeros(int(TARGET_SR * 0.30), dtype=np.float32)
        padded = np.concatenate([lead, samples, tail])

        wav_path = out_dir / f"{item['id']}.wav"
        write_wav_pcm16_mono(wav_path, padded, TARGET_SR)

        dur_s = len(padded) / TARGET_SR
        size_kb = wav_path.stat().st_size / 1024.0
        print(f"  {wav_path.name:40s}  {dur_s:4.2f}s  {size_kb:6.1f} KB  [{voice}, {item['speed']}x]")

        manifest.append(
            {
                **item,
                "file": wav_path.name,
                "sample_rate": TARGET_SR,
                "duration_secs": round(dur_s, 3),
                "source": "Kokoro-82M (https://huggingface.co/hexgrad/Kokoro-82M)",
                "license": "Apache-2.0",
            }
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    total_kb = sum((out_dir / m["file"]).stat().st_size for m in manifest) / 1024.0
    print(f"\nGenerated {len(manifest)} fixtures ({total_kb:.1f} KB total) in {out_dir}")


if __name__ == "__main__":
    main()
