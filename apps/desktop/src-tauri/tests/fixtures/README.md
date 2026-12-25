# Live Dictation E2E Audio Fixtures

These audio fixtures are used by [`live_dictation_e2e.rs`](../live_dictation_e2e.rs) to validate real-human speech accuracy, punctuation, and streaming lockstep sync without needing network access.

## Checked-in fixtures

- `librispeech_0.wav` / `librispeech_0.txt` — 16 kHz mono 16-bit PCM speech sample from [LibriSpeech ASR corpus](https://www.openslr.org/12/) (`test-clean`), licensed under **CC BY 4.0**.
- `librispeech_3.wav` / `librispeech_3.txt` — 16 kHz mono 16-bit PCM speech sample from [LibriSpeech ASR corpus](https://www.openslr.org/12/) (`test-clean`), licensed under **CC BY 4.0**.

## Optional local-only fixtures & caches (not checked in)

`live_dictation_e2e.rs` checks this directory first and falls back to `~/Library/Caches/computer-hud/test-fixtures/` for local-only assets:

- `youtube_clip.wav` / `youtube_clip.txt` — Optional local broadcast/YouTube clip for conversational speech testing (kept out of git due to third-party copyright).
- `synth/` — Disk-cached synthesized macOS `say` WAVs.
- `whisper-cassette-v1.json` — Content-addressed real-Whisper replay cache (bypass with `HUD_E2E_LIVE=1` or `pnpm test:dictation:live`).
