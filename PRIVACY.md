# Privacy Policy

**Effective Date:** December 30, 2026  
**Applies To:** Bugle desktop application (`com.bugle.desktop`) and local CLI tools

## 1. Local-First Core Principle

Bugle is an open-source, **local-first** desktop application. By default, **zero user content (no screenshots, screen text, microphone audio, call transcripts, voiceprints, or activity logs) is uploaded to Bugle's maintainers or any third-party analytics/telemetry service.**

Bugle does **not** include third-party analytics, advertising SDKs, or automatic crash-reporting uploads.

## 2. What Bugle Stores Locally on Your Device

All captured data lives strictly in your operating system's local user directories (`~/Library/Application Support/bugle` and `~/Library/Caches/bugle` on macOS, or the OS-equivalent config/data/cache folders on Windows and Linux) with owner-only file permissions (`0600`/`0700`) where applicable:

| Local Data Store | What Is Stored | Default Retention / Cap | How to Control or Wipe |
| --- | --- | --- | --- |
| **Dashcam Memory (`dashcam/memory.db`, `frames/*.jpg`)** | Active window metadata, URLs, Accessibility/OCR text, keyframe screenshots, and FTS5 search index | 8 hours / 2 GB frames; 14 days text | Toggle Dashcam, configure Privacy Guard, or 1-click wipe in **Settings → My Data** |
| **Call & Meeting Transcripts (`memory.db`)** | Text transcripts when you explicitly record a call or enable opt-in Auto System Audio after acknowledging recording consent | 14 days rolling (`transcripts`); 90 days / 500 sessions (`transcript_sessions`) | Auto-system-audio is **off by default**; wipe anytime in **Settings → My Data** |
| **Voice Training Dataset (`voice-dataset/`)** | 16 kHz WAV clips and manual corrections used strictly for on-device vocabulary & personal LoRA training | 500 MB rolling cap | Switch to `Off` or wipe in **Settings → My Data** |
| **Owner Voiceprint (`voiceprints.json`)** *(Opt-In Biometric)* | A 192-D neural speaker embedding (`__owner_me__`) computed locally for Owner Voice Lock | Kept until deleted | Opt-in only; remote call speaker embeddings remain **RAM-only** and are never written to disk; delete anytime in **Settings → Voice** or **My Data** |
| **Interaction Timeline & Profile (`activity-log.jsonl`, `user-profile.json`)** | Window switches, dictated prompts, inferred domain/jargon preferences | 20 MB cap (`activity-log.jsonl`) | Wipe anytime in **Settings → My Data** |
| **Diagnostics & Repros (`dictation-traces.jsonl`, `dictation-repros/`, `dev-recorder/`)** | Latency metrics and user-flagged repro clips (`dev-recorder` is off in release builds by default) | 4 MB traces; 30m/120 MB FIFO dev clips | Clear anytime in **Settings → My Data** |
| **Local Settings & API Keys (`settings.json`, `secrets.json`, `mcp-token`)** | Preferences, optional user-entered cloud API keys, loopback MCP bearer token | Kept until cleared | Edit or remove keys in **Settings → Models & Keys** |

## 3. Built-In Privacy Guard Protections

Bugle automatically pauses screen capture, text reading, system-audio transcription, and voice capture when:
- A blocked app is focused (18 password managers and authenticators blocked by default, plus any apps you add);
- An Incognito / Private browser window is focused (on by default);
- Sensitive terminal tools (`sudo`, `ssh`, `gpg`, `op`, `vault`, etc.) or OS password/Secure Event Input fields are active;
- A URL or title matches blocked banking/sign-in patterns.

On macOS, matching blocked background windows are excluded at the compositor level via ScreenCaptureKit.

## 4. Network Connections Bugle Makes

Even in local-only mode, Bugle makes two limited infrastructure requests (containing **no user content**):
1. **On-Device ML Model Downloads (`huggingface.co`):** Downloads pinned, SHA-256-verified local model weights (Parakeet TDT, Whisper, Silero VAD, Smart Turn, CAM++, Qwen3.5 GGUF) directly to your local cache.
2. **Optional Software Update Checks (`github.com`):** Signed release builds periodically check GitHub Releases for app updates (`autoCheck` can be turned off in **Settings → Updates**).

## 5. Optional User-Configured Cloud & Agent Integrations

User content only leaves your machine when **you** explicitly configure and enable an external integration:
- **Cloud LLM / STT / TTS Providers:** If you add your own API key (OpenAI, Anthropic, Google Gemini, Deepgram, or a custom endpoint), prompts, screen context, or foreground audio you send are governed by that provider's own privacy policy and terms. *(Passive Dashcam system audio is hard-blocked from remote cloud STT.)*
- **Trigger Rule Webhooks:** Only fires to URLs you explicitly configure.
- **Local MCP Server (`127.0.0.1:38421`):** Binds strictly to loopback with a per-install `0600` token. However, if you connect third-party coding agents (e.g., Claude Code, Cursor, Codex, Antigravity), those agents can read local screen/transcript context via MCP and transmit it to their own cloud AI providers under their terms.

## 6. Biometric Data Notice

When you opt into **Owner Voice Lock**, Bugle computes a local numerical voiceprint embedding on your device so it can ignore background voices. Bugle's maintainers never receive, collect, store, sell, or have access to your voiceprint or audio clips. You may delete your voiceprint at any time in **Settings → Voice** or **Settings → My Data**.

## 7. Future Opt-In Cloud Features

If Bugle introduces optional cloud sync, crash reporting, or data-sharing features in the future, they will remain **strictly opt-in** (disabled by default for existing and new users), require explicit granular consent, and be accompanied by an updated Privacy Policy before any data leaves your device.

## 8. Contact & Security Reports

For security or privacy concerns, see [SECURITY.md](SECURITY.md) or open a private GitHub Security Advisory at `https://github.com/H-Huang/bugle/security/advisories`.
