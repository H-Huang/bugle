//! Pure, non-Tauri helpers for the Tap-to-Flag Voice Note workflow.

pub const POLL_INTERVAL_MS: u64 = 100;
pub const NO_SPEECH_TIMEOUT_MS: u64 = 4_500;
pub const POST_SPEECH_SILENCE_MS: u64 = 1_600;
pub const MIN_SPEECH_ARM_MS: u64 = 200;
pub const MAX_CAPTURE_MS: u64 = 20_000;
pub const MIN_TRANSCRIBE_SAMPLES: usize = 3_200; // 200ms @ 16kHz

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlagChime {
    Start,
    Saved,
    Cancelled,
}

/// Plays a subtle non-blocking native macOS system sound when `enabled` is true.
pub fn play_flag_chime(enabled: bool, kind: FlagChime) {
    if !enabled {
        return;
    }
    #[cfg(target_os = "macos")]
    {
        let (path, volume) = match kind {
            FlagChime::Start => ("/System/Library/Sounds/Tink.aiff", "0.35"),
            FlagChime::Saved => ("/System/Library/Sounds/Pop.aiff", "0.35"),
            FlagChime::Cancelled => ("/System/Library/Sounds/Basso.aiff", "0.25"),
        };
        if !std::path::Path::new(path).exists() {
            return;
        }
        let path_owned = path.to_string();
        let vol_owned = volume.to_string();
        std::thread::spawn(move || {
            let _ = std::process::Command::new("/usr/bin/afplay")
                .args(["-v", &vol_owned, &path_owned])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
        });
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = kind;
    }
}

/// Pure, deterministic speech/silence auto-stop tracker for voice-flag note capture.
#[derive(Debug, Clone, Default)]
pub struct VoiceFlagSilenceTracker {
    pub elapsed_ms: u64,
    pub speech_ms: u64,
    pub trailing_silence_ms: u64,
    pub speech_detected: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceFlagTickDecision {
    Continue,
    AutoStopAfterSpeech,
    AutoStopNoSpeech,
    AutoStopMaxDuration,
}

impl VoiceFlagSilenceTracker {
    pub fn new() -> Self {
        Self {
            elapsed_ms: 0,
            speech_ms: 0,
            trailing_silence_ms: 0,
            speech_detected: false,
        }
    }

    pub fn advance(&mut self, dt_ms: u64, chunk_has_speech: bool) -> VoiceFlagTickDecision {
        self.elapsed_ms = self.elapsed_ms.saturating_add(dt_ms);
        if chunk_has_speech {
            self.speech_ms = self.speech_ms.saturating_add(dt_ms);
            self.trailing_silence_ms = 0;
            if self.speech_ms >= MIN_SPEECH_ARM_MS {
                self.speech_detected = true;
            }
        } else if self.speech_detected {
            self.trailing_silence_ms = self.trailing_silence_ms.saturating_add(dt_ms);
        }

        if self.elapsed_ms >= MAX_CAPTURE_MS {
            return VoiceFlagTickDecision::AutoStopMaxDuration;
        }
        if self.speech_detected && self.trailing_silence_ms >= POST_SPEECH_SILENCE_MS {
            return VoiceFlagTickDecision::AutoStopAfterSpeech;
        }
        if !self.speech_detected && self.elapsed_ms >= NO_SPEECH_TIMEOUT_MS {
            return VoiceFlagTickDecision::AutoStopNoSpeech;
        }
        VoiceFlagTickDecision::Continue
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_flag_tracker_auto_stops_on_post_speech_silence() {
        let mut t = VoiceFlagSilenceTracker::new();
        // 300ms of speech arms speech_detected
        assert_eq!(t.advance(100, true), VoiceFlagTickDecision::Continue);
        assert_eq!(t.advance(100, true), VoiceFlagTickDecision::Continue);
        assert!(t.speech_detected);
        assert_eq!(t.advance(100, true), VoiceFlagTickDecision::Continue);

        // 1500ms of silence still continues
        for _ in 0..15 {
            assert_eq!(t.advance(100, false), VoiceFlagTickDecision::Continue);
        }
        // 1600ms of trailing silence triggers auto-stop
        assert_eq!(
            t.advance(100, false),
            VoiceFlagTickDecision::AutoStopAfterSpeech
        );
    }

    #[test]
    fn voice_flag_tracker_falls_back_to_silent_flag_when_no_speech_arrives() {
        let mut t = VoiceFlagSilenceTracker::new();
        for _ in 0..44 {
            assert_eq!(t.advance(100, false), VoiceFlagTickDecision::Continue);
        }
        assert!(!t.speech_detected);
        assert_eq!(
            t.advance(100, false),
            VoiceFlagTickDecision::AutoStopNoSpeech
        );
    }

    #[test]
    fn voice_flag_tracker_respects_hard_max_duration_cap() {
        let mut t = VoiceFlagSilenceTracker::new();
        for _ in 0..199 {
            assert_eq!(t.advance(100, true), VoiceFlagTickDecision::Continue);
        }
        assert_eq!(
            t.advance(100, true),
            VoiceFlagTickDecision::AutoStopMaxDuration
        );
    }
}
