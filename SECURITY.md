# Security Policy

## Local-First Architecture & Data Handling

Bugle is designed to run locally on your machine:

- **Screen & Audio Processing:** Local OCR (Apple Vision / platform OCR), local speech-to-text (Parakeet TDT / `whisper.cpp`), Silero VAD, Smart Turn end-of-turn detection, CoreML speaker diarization, and embedded local LLM inference (`bugle-llm` / Qwen3.5 GGUF) run on-device. Data is only sent to third-party LLM/STT APIs when you explicitly configure and invoke a cloud provider.
- **Privacy Guard:** Password managers, sensitive windows, and user-defined blocklists are excluded from screen capture, OCR, and memory indexing.
- **Local Agent Bus & MCP Server:** The local HTTP/WebSocket bridge binds exclusively to `127.0.0.1` and requires a per-user random bearer token stored with `0600` file permissions (`mcp-token` in your platform config directory).
- **API Keys:** Provider API keys are stored locally in a `0600`-permissioned `secrets.json` file in your user config directory (with one-time migration from the OS keychain where applicable). Do not commit or share your local config directory.
- **Dev Flight Recorder:** Diagnostic audio/trace bundles are written only to your local application support directory and are never uploaded automatically.

## Reporting a Vulnerability

If you discover a security vulnerability in Bugle, please report it privately rather than opening a public issue:

- Use **GitHub Security Advisories** ("Report a vulnerability") on this repository.
- Include a clear description of the issue, steps to reproduce, and any relevant platform details (OS version, build mode).

We will acknowledge reports promptly and coordinate a fix before public disclosure.
