# Dictation & Voice-to-Submission E2E Audio Fixtures (Dev / Test Only)

These audio fixtures are used **exclusively by test targets** (`live_dictation_e2e.rs`, `voice_submit_pipeline_e2e.rs`, `voice_submit_real_audio_e2e.rs`, and `record_mode_e2e_tests.rs`). They are **never** bundled into the shipping desktop binary or Tauri installer (`tauri.conf.json` has no `bundle.resources` for fixtures, and no production target embeds them).

## Checked-in Human Speech Fixtures (CC BY 4.0)

- `librispeech_0.wav` / `librispeech_0.txt` — 16 kHz mono 16-bit PCM human speech from [LibriSpeech ASR corpus](https://www.openslr.org/12/) (`test-clean`), licensed under **CC BY 4.0** (Vassil Panayotov et al.).
- `librispeech_3.wav` / `librispeech_3.txt` — 16 kHz mono 16-bit PCM human speech from [LibriSpeech ASR corpus](https://www.openslr.org/12/) (`test-clean`), licensed under **CC BY 4.0** (Vassil Panayotov et al.).

## Checked-in Multi-Voice Submission Fixtures (Apache-2.0)

Generated reproducibly via `uv run scripts/generate-voice-fixtures.py` using [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (**Apache-2.0**) and [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) (**MIT**):

| File | Voice / Accent / Rate | Scenario Tested | License |
| --- | --- | --- | --- |
| `voices/af_heart_complete_turn.wav` | `af_heart` — US English Female (`1.0x`) | Complete turn Smart Auto-Submit (clean, quiet USB mic, noisy 60 Hz room) | Apache-2.0 |
| `voices/am_michael_keyword_send.wav` | `am_michael` — US English Male baritone (`1.0x`) | Spoken trailing `"Send."` strip + Return (clean & noisy room) | Apache-2.0 |
| `voices/bf_emma_keyword_submit.wav` | `bf_emma` — British English Female (`1.0x`) | Spoken trailing `"Submit."` across Slack (`Return`) & GitHub (`CmdReturn`) | Apache-2.0 |
| `voices/bm_george_false_positive_send.wav` | `bm_george` — British English Male (`1.0x`) | False-positive mid-sentence `"send"` preserved (no keyword strip) | Apache-2.0 |
| `voices/am_fenrir_incomplete_hesitation.wav` | `am_fenrir` — US English Male deep (`1.15x`) | Incomplete trailing `"and"` held by Smart Turn (no premature submit) | Apache-2.0 |
| `voices/af_bella_fast_switch_submit.wav` | `af_bella` — US English Female fast (`1.25x`) | Switch-to-Submit across PIDs, Orca same-PID pane, and Chrome same-PID tab guard | Apache-2.0 |
| `voices/bm_lewis_slow_ask_hud.wav` | `bm_lewis` — British English Male slow (`0.85x`) | Ask HUD Smart Auto-Send | Apache-2.0 |
| `voices/af_nicole_soft_voice_flag.wav` | `af_nicole` — US English Female soft (`1.0x`) | Spoken `"Flag this issue."` strips trigger and suppresses submission | Apache-2.0 |

- `voices/manifest.json` — Machine-readable metadata and transcripts for the fixtures above.
- `voices/cassette-v1.json` — Deterministic CI replay cassette recorded from real local Whisper (`small.en-q5_1`) + real Smart Turn ONNX (`smart-turn-v3.2-cpu.onnx`) runs over the fixtures above. Refresh after model/pipeline changes with:
  ```bash
  HUD_E2E_UPDATE_CASSETTE=1 pnpm test:voice-submit:live
  ```

## Optional Local-Only Fixtures & Caches (Never Committed)

Tests fall back to `~/Library/Caches/computer-hud/test-fixtures/` for unversioned local assets:

- `youtube_clip.wav` / `youtube_clip.txt` — Optional local broadcast clip (kept out of git due to third-party copyright).
- `synth/` — Local on-the-fly macOS `say` WAVs (including `macos_local_extended_accent_sweep_live`; kept out of git due to OS EULA).
- `kokoro/` — Local cache of `kokoro-v1.0.int8.onnx` and `voices-v1.0.bin` used by `scripts/generate-voice-fixtures.py`.
- `whisper-cassette-v1.json` — Content-addressed real-Whisper replay cache for `live_dictation_e2e.rs` (bypass with `HUD_E2E_LIVE=1` or `pnpm test:dictation:live`).
