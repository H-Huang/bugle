//! Pure-Rust dictation session traits and `AutoSubmitStateMachine`.
//!
//! Isolates hands-free auto-submit lifecycle state (countdown timers, hold-retry backoff,
//! Switch-to-Submit grace recovery, Continue-to-Amend window, and 250ms quiet-tail keyword
//! confirmation) from OS/Tauri runtime orchestration so it can be unit-tested deterministically
//! and embedded outside the desktop app.

use std::time::{Duration, Instant};

use crate::auto_submit::SubmitKeyKind;

/// Maximum elapsed time between the user's initiating click/shortcut and the subsequent
/// context-switch detection during which Switch-to-Submit ("Fire & Walk Away") still
/// accelerates submission of the previous prompt.
pub const SWITCH_GESTURE_GRACE_MS: u128 = 2_000;

/// Grace window after Ask HUD Smart Auto-Send fires during which resuming speech triggers
/// Continue-to-Amend (aborting the partial LLM response and appending to the prior prompt).
pub const ASK_AUTO_SEND_AMEND_WINDOW_MS: u64 = 1_800;

/// Required quiet tail duration (250 ms at 16 kHz) before confirming a spoken trailing send keyword.
pub const KEYWORD_QUIET_TAIL_SAMPLES: usize = 4_000;

/// Result of a single STT transcription pass returned by an [`SttTranscriber`] backend.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptionPass {
    pub text: String,
    pub avg_token_prob: Option<f32>,
    pub min_token_prob: Option<f32>,
}

/// Pure trait boundary for speech-to-text backends (Whisper, remote STT, or deterministic mocks).
pub trait SttTranscriber {
    fn transcribe(
        &mut self,
        pcm_16k: &[f32],
        streaming_mode: bool,
        initial_prompt: Option<&str>,
    ) -> Option<TranscriptionPass>;
}

/// Pure trait boundary for acoustic end-of-utterance predictors (e.g. Smart Turn ONNX).
pub trait TurnEndpointPredictor {
    fn predict_eou_prob(&mut self, pcm_16k: &[f32]) -> Option<f32>;
}

/// Pure trait boundary for injecting live typing diffs and submit keystrokes into a target surface.
pub trait TextSink {
    fn apply_tail_edit(&mut self, backspaces: usize, insert: &str) -> bool;
    fn send_submit_key(&mut self, key: SubmitKeyKind) -> bool;
}

/// Active Smart Auto-Send countdown state for Ask HUD prompts.
#[derive(Debug, Clone)]
pub struct AskAutoSendCountdown {
    pub started_at: Instant,
    pub total_ms: u64,
    pub prompt: String,
    pub score: f32,
    pub used_smart_turn: bool,
}

/// Active Smart Auto-Submit countdown / Switch-to-Submit armed state for external target apps.
#[derive(Debug, Clone)]
pub struct ExternalAutoSubmitCountdown<Target> {
    pub started_at: Instant,
    pub total_ms: u64,
    pub armed_only: bool,
    pub typed_text: String,
    pub score: f32,
    pub used_smart_turn: bool,
    pub submit_key: SubmitKeyKind,
    pub can_accelerate_on_switch: bool,
    pub target: Target,
}

/// Pending Ask-mode trailing send keyword awaiting 250 ms of quiet tail confirmation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingAskKeywordConfirm {
    pub seen_at_samples: usize,
    pub prompt: String,
    pub matched_keyword: String,
}

/// Pending external-dictation trailing submit keyword awaiting 250 ms of quiet tail confirmation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingExternalKeywordConfirm {
    pub seen_at_samples: usize,
    pub backspaces: usize,
    pub suffix_insert: String,
    pub cleaned_text: String,
    pub submit_key: SubmitKeyKind,
}

/// Post-send Ask Continue-to-Amend grace window state.
#[derive(Debug, Clone)]
pub struct AskAmendWindow<Meta> {
    pub sent_at: Instant,
    pub prompt: String,
    pub meta: Meta,
}

/// Result of resetting or cancelling timers so callers know which UI countdown rings to clear.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClearedCountdowns {
    pub ask: bool,
    pub external: bool,
}

impl ClearedCountdowns {
    pub fn any(self) -> bool {
        self.ask || self.external
    }
}

/// Pure, deterministic state machine governing both Ask HUD Smart Auto-Send and external-app
/// Smart Auto-Submit / Switch-to-Submit / Continue-to-Amend / spoken keyword confirmation.
#[derive(Debug, Clone)]
pub struct AutoSubmitStateMachine<Target, AmendMeta> {
    // --- Ask HUD state ---
    pub pending_ask_keyword: Option<PendingAskKeywordConfirm>,
    pub ask_first_speech_samples: Option<usize>,
    pub ask_last_speech_samples: usize,
    pub ask_last_speech_at: Option<Instant>,
    pub ask_last_transcribed_samples: usize,
    pub ask_last_eval_samples: usize,
    pub ask_last_eval_text: String,
    pub ask_hold_retry_at_ms: Option<u64>,
    pub ask_countdown: Option<AskAutoSendCountdown>,
    pub ask_amend_prefix: Option<String>,
    pub last_auto_sent_ask: Option<AskAmendWindow<AmendMeta>>,

    // --- External app Smart Auto-Submit state ---
    pub pending_external_keyword: Option<PendingExternalKeywordConfirm>,
    pub external_first_speech_samples: Option<usize>,
    pub external_last_speech_samples: usize,
    pub external_last_speech_at: Option<Instant>,
    pub external_last_transcribed_samples: usize,
    pub external_last_eval_samples: usize,
    pub external_last_eval_text: String,
    pub external_hold_retry_at_ms: Option<u64>,
    pub external_countdown: Option<ExternalAutoSubmitCountdown<Target>>,
    pub recently_interrupted_external: Option<(ExternalAutoSubmitCountdown<Target>, Instant)>,
    pub last_avg_token_prob: Option<f32>,

    // --- Shared interaction / suppression flags ---
    pub first_user_interaction_at: Option<Instant>,
    pub explicit_cancel: bool,
    pub suppressed_until_speech: bool,
}

impl<Target, AmendMeta> Default for AutoSubmitStateMachine<Target, AmendMeta> {
    fn default() -> Self {
        Self {
            pending_ask_keyword: None,
            ask_first_speech_samples: None,
            ask_last_speech_samples: 0,
            ask_last_speech_at: None,
            ask_last_transcribed_samples: 0,
            ask_last_eval_samples: 0,
            ask_last_eval_text: String::new(),
            ask_hold_retry_at_ms: None,
            ask_countdown: None,
            ask_amend_prefix: None,
            last_auto_sent_ask: None,
            pending_external_keyword: None,
            external_first_speech_samples: None,
            external_last_speech_samples: 0,
            external_last_speech_at: None,
            external_last_transcribed_samples: 0,
            external_last_eval_samples: 0,
            external_last_eval_text: String::new(),
            external_hold_retry_at_ms: None,
            external_countdown: None,
            recently_interrupted_external: None,
            last_avg_token_prob: None,
            first_user_interaction_at: None,
            explicit_cancel: false,
            suppressed_until_speech: false,
        }
    }
}

impl<Target, AmendMeta> AutoSubmitStateMachine<Target, AmendMeta> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Handles explicit user cancellation (`Esc` or Cancel button). Suppresses further automatic
    /// submits (including Switch-to-Submit) until the user speaks again.
    pub fn cancel_explicit(&mut self) -> ClearedCountdowns {
        let cleared = ClearedCountdowns {
            ask: self.ask_countdown.take().is_some(),
            external: self.external_countdown.take().is_some(),
        };
        self.pending_ask_keyword = None;
        self.pending_external_keyword = None;
        self.recently_interrupted_external = None;
        self.ask_hold_retry_at_ms = None;
        self.external_hold_retry_at_ms = None;
        if cleared.any() {
            self.suppressed_until_speech = true;
            self.explicit_cancel = true;
        }
        cleared
    }

    /// Resets all Ask and External auto-submit state on context switch or session reset.
    pub fn reset_all(&mut self) -> ClearedCountdowns {
        let ask = self.reset_ask_episode();
        let external = self.reset_external_episode();
        self.ask_amend_prefix = None;
        self.last_auto_sent_ask = None;
        ClearedCountdowns { ask, external }
    }

    /// Resets per-utterance Ask state after sending or switching away. Returns true if an active
    /// Ask countdown was cleared.
    pub fn reset_ask_episode(&mut self) -> bool {
        self.pending_ask_keyword = None;
        self.ask_first_speech_samples = None;
        self.ask_last_speech_samples = 0;
        self.ask_last_speech_at = None;
        self.ask_last_transcribed_samples = 0;
        self.ask_last_eval_samples = 0;
        self.ask_last_eval_text.clear();
        self.ask_hold_retry_at_ms = None;
        self.ask_amend_prefix = None;
        self.suppressed_until_speech = false;
        self.ask_countdown.take().is_some()
    }

    /// Resets per-utterance external dictation auto-submit state after a submission lands.
    /// Returns true if an active external countdown was cleared.
    pub fn reset_external_episode(&mut self) -> bool {
        self.pending_external_keyword = None;
        self.recently_interrupted_external = None;
        self.first_user_interaction_at = None;
        self.explicit_cancel = false;
        self.external_first_speech_samples = None;
        self.external_last_speech_samples = 0;
        self.external_last_speech_at = None;
        self.external_last_transcribed_samples = 0;
        self.external_last_eval_samples = 0;
        self.external_last_eval_text.clear();
        self.last_avg_token_prob = None;
        self.external_hold_retry_at_ms = None;
        self.suppressed_until_speech = false;
        self.external_countdown.take().is_some()
    }

    /// Records fresh Ask speech. Clears any pending countdown/retry and returns a previous
    /// `AskAmendWindow` if the user resumed speaking within the Continue-to-Amend grace window.
    pub fn on_ask_speech(
        &mut self,
        sample_count: usize,
        now: Instant,
    ) -> (bool, Option<AskAmendWindow<AmendMeta>>) {
        self.suppressed_until_speech = false;
        if self.ask_first_speech_samples.is_none() {
            self.ask_first_speech_samples = Some(sample_count);
        }
        self.ask_last_speech_samples = sample_count;
        self.ask_last_speech_at = Some(now);
        self.ask_hold_retry_at_ms = None;
        let cleared_cd = self.ask_countdown.take().is_some();
        let amend = self.last_auto_sent_ask.take().filter(|prev| {
            now.saturating_duration_since(prev.sent_at).as_millis()
                < ASK_AUTO_SEND_AMEND_WINDOW_MS as u128
        });
        (cleared_cd, amend)
    }

    /// Clears `last_auto_sent_ask` once the Continue-to-Amend grace window has elapsed silently.
    pub fn expire_ask_amend_window(&mut self, now: Instant) -> bool {
        if let Some(ref prev) = self.last_auto_sent_ask {
            if now.saturating_duration_since(prev.sent_at).as_millis()
                >= ASK_AUTO_SEND_AMEND_WINDOW_MS as u128
            {
                self.last_auto_sent_ask = None;
                return true;
            }
        }
        false
    }

    /// Records fresh external-dictation speech. Unsuppresses auto-submit and cancels any live timer.
    pub fn on_external_speech(&mut self, sample_count: usize, now: Instant) -> bool {
        self.suppressed_until_speech = false;
        self.explicit_cancel = false;
        self.recently_interrupted_external = None;
        self.first_user_interaction_at = None;
        if self.external_first_speech_samples.is_none() {
            self.external_first_speech_samples = Some(sample_count);
        }
        self.external_last_speech_samples = sample_count;
        self.external_last_speech_at = Some(now);
        self.external_hold_retry_at_ms = None;
        self.external_countdown.take().is_some()
    }

    /// Records manual keyboard/mouse interaction during external dictation. Stashes any active
    /// countdown briefly so a click/Cmd+Tab that triggers a context switch within
    /// [`SWITCH_GESTURE_GRACE_MS`] still completes Switch-to-Submit ("Fire & Walk Away").
    pub fn on_external_user_interaction(&mut self, now: Instant) -> bool {
        self.first_user_interaction_at.get_or_insert(now);
        self.pending_external_keyword = None;
        if let Some(cd) = self.external_countdown.take() {
            self.recently_interrupted_external = Some((cd, now));
            self.suppressed_until_speech = true;
            true
        } else {
            false
        }
    }

    /// Recovers either an active external countdown or one interrupted by a context-switch gesture
    /// within [`SWITCH_GESTURE_GRACE_MS`].
    pub fn take_external_countdown_for_switch(
        &mut self,
        now: Instant,
    ) -> Option<ExternalAutoSubmitCountdown<Target>> {
        self.external_countdown.take().or_else(|| {
            self.recently_interrupted_external
                .take()
                .filter(|(_, at)| {
                    now.saturating_duration_since(*at).as_millis() <= SWITCH_GESTURE_GRACE_MS
                })
                .map(|(cd, _)| cd)
        })
    }

    /// Returns true if a fallback Switch-to-Submit evaluation (when no countdown had armed yet)
    /// is eligible based on interaction grace and recent speech recency (<= 8s).
    pub fn eligible_for_switch_fallback(&self, now: Instant) -> bool {
        if self.explicit_cancel {
            return false;
        }
        let interaction_was_prior_edit = self.first_user_interaction_at.is_some_and(|at| {
            now.saturating_duration_since(at).as_millis() > SWITCH_GESTURE_GRACE_MS
        });
        if interaction_was_prior_edit {
            return false;
        }
        self.external_last_speech_at
            .is_some_and(|t| now.saturating_duration_since(t) <= Duration::from_secs(8))
    }

    /// Confirms and takes a pending external spoken keyword once `tail_is_quiet` and at least
    /// [`KEYWORD_QUIET_TAIL_SAMPLES`] have elapsed since the keyword was first seen.
    pub fn poll_pending_external_keyword(
        &mut self,
        sample_count: usize,
        tail_is_quiet: bool,
    ) -> Option<PendingExternalKeywordConfirm> {
        let ready = self.pending_external_keyword.as_ref().is_some_and(|p| {
            tail_is_quiet
                && sample_count.saturating_sub(p.seen_at_samples) >= KEYWORD_QUIET_TAIL_SAMPLES
                && !p.cleaned_text.trim().is_empty()
        });
        if ready {
            self.pending_external_keyword.take()
        } else {
            None
        }
    }

    /// Confirms and takes a pending Ask spoken keyword once `tail_is_quiet` and at least
    /// [`KEYWORD_QUIET_TAIL_SAMPLES`] have elapsed since the keyword was first seen.
    pub fn poll_pending_ask_keyword(
        &mut self,
        sample_count: usize,
        tail_is_quiet: bool,
    ) -> Option<PendingAskKeywordConfirm> {
        let ready = self.pending_ask_keyword.as_ref().is_some_and(|p| {
            tail_is_quiet
                && sample_count.saturating_sub(p.seen_at_samples) >= KEYWORD_QUIET_TAIL_SAMPLES
        });
        if ready {
            self.pending_ask_keyword.take()
        } else {
            None
        }
    }

    /// Fires and returns an expired non-`armed_only` external auto-submit countdown.
    pub fn poll_expired_external_countdown(
        &mut self,
        now: Instant,
    ) -> Option<ExternalAutoSubmitCountdown<Target>> {
        let expired = self.external_countdown.as_ref().is_some_and(|cd| {
            !cd.armed_only
                && now.saturating_duration_since(cd.started_at).as_millis() >= cd.total_ms as u128
        });
        if expired {
            self.external_countdown.take()
        } else {
            None
        }
    }

    /// Fires and returns an expired Ask auto-send countdown.
    pub fn poll_expired_ask_countdown(&mut self, now: Instant) -> Option<AskAutoSendCountdown> {
        let expired = self.ask_countdown.as_ref().is_some_and(|cd| {
            now.saturating_duration_since(cd.started_at).as_millis() >= cd.total_ms as u128
        });
        if expired {
            self.ask_countdown.take()
        } else {
            None
        }
    }

    /// Returns true when no external countdown or pending keyword blocks idle standby timeout.
    pub fn is_external_idle_for_standby(&self) -> bool {
        self.external_countdown.is_none() && self.pending_external_keyword.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_external_cd(now: Instant, total_ms: u64, armed_only: bool) -> ExternalAutoSubmitCountdown<u32> {
        ExternalAutoSubmitCountdown {
            started_at: now,
            total_ms,
            armed_only,
            typed_text: "fix the build".to_string(),
            score: 0.91,
            used_smart_turn: true,
            submit_key: SubmitKeyKind::Return,
            can_accelerate_on_switch: true,
            target: 42,
        }
    }

    #[test]
    fn switch_to_submit_recovers_interrupted_countdown_within_grace_and_expires_after() {
        let mut fsm: AutoSubmitStateMachine<u32, ()> = AutoSubmitStateMachine::new();
        let t0 = Instant::now();
        fsm.on_external_speech(16_000, t0);
        fsm.external_countdown = Some(sample_external_cd(t0, 2_000, false));

        // User clicks another pane -> interrupts countdown and stashes it.
        assert!(fsm.on_external_user_interaction(t0 + Duration::from_millis(500)));
        assert!(fsm.external_countdown.is_none());
        assert!(fsm.suppressed_until_speech);

        // Context switch arrives 600ms later (within 2000ms grace) -> recovered!
        let recovered = fsm.take_external_countdown_for_switch(t0 + Duration::from_millis(1_100));
        assert_eq!(recovered.map(|c| c.target), Some(42));

        // Past grace window -> not recovered.
        fsm.external_countdown = Some(sample_external_cd(t0, 2_000, false));
        fsm.on_external_user_interaction(t0 + Duration::from_millis(500));
        let expired = fsm.take_external_countdown_for_switch(t0 + Duration::from_millis(2_600));
        assert!(expired.is_none());
    }

    #[test]
    fn explicit_cancel_suppresses_switch_fallback_until_next_speech() {
        let mut fsm: AutoSubmitStateMachine<u32, ()> = AutoSubmitStateMachine::new();
        let t0 = Instant::now();
        fsm.on_external_speech(16_000, t0);
        fsm.external_countdown = Some(sample_external_cd(t0, 1_500, false));

        let cleared = fsm.cancel_explicit();
        assert!(cleared.external && !cleared.ask);
        assert!(fsm.explicit_cancel);
        assert!(!fsm.eligible_for_switch_fallback(t0 + Duration::from_millis(200)));

        // Speaking again clears explicit cancellation.
        fsm.on_external_speech(32_000, t0 + Duration::from_secs(1));
        assert!(fsm.eligible_for_switch_fallback(t0 + Duration::from_secs(2)));
    }

    #[test]
    fn armed_only_countdown_never_auto_expires_while_timed_countdown_fires() {
        let mut fsm: AutoSubmitStateMachine<u32, ()> = AutoSubmitStateMachine::new();
        let t0 = Instant::now();
        fsm.external_countdown = Some(sample_external_cd(t0, 1_000, true));
        assert!(fsm
            .poll_expired_external_countdown(t0 + Duration::from_secs(10))
            .is_none());

        fsm.external_countdown = Some(sample_external_cd(t0, 1_000, false));
        assert!(fsm
            .poll_expired_external_countdown(t0 + Duration::from_millis(900))
            .is_none());
        assert!(fsm
            .poll_expired_external_countdown(t0 + Duration::from_millis(1_000))
            .is_some());
    }

    #[test]
    fn ask_continue_to_amend_triggers_inside_grace_and_expires_after() {
        let mut fsm: AutoSubmitStateMachine<u32, Vec<String>> = AutoSubmitStateMachine::new();
        let t0 = Instant::now();
        fsm.last_auto_sent_ask = Some(AskAmendWindow {
            sent_at: t0,
            prompt: "Explain this error".to_string(),
            meta: vec!["card-1".to_string()],
        });

        let (_, amend) = fsm.on_ask_speech(16_000, t0 + Duration::from_millis(900));
        assert_eq!(amend.as_ref().map(|a| a.prompt.as_str()), Some("Explain this error"));

        fsm.last_auto_sent_ask = Some(AskAmendWindow {
            sent_at: t0,
            prompt: "Explain this error".to_string(),
            meta: vec![],
        });
        assert!(fsm.expire_ask_amend_window(t0 + Duration::from_millis(ASK_AUTO_SEND_AMEND_WINDOW_MS)));
        assert!(fsm.last_auto_sent_ask.is_none());
    }

    #[test]
    fn pending_keyword_requires_quiet_tail_and_250ms_elapsed() {
        let mut fsm: AutoSubmitStateMachine<u32, ()> = AutoSubmitStateMachine::new();
        fsm.pending_external_keyword = Some(PendingExternalKeywordConfirm {
            seen_at_samples: 10_000,
            backspaces: 8,
            suffix_insert: String::new(),
            cleaned_text: "ship it".to_string(),
            submit_key: SubmitKeyKind::Return,
        });
        assert!(fsm.poll_pending_external_keyword(12_000, true).is_none());
        assert!(fsm.poll_pending_external_keyword(14_000, false).is_none());
        let confirmed = fsm
            .poll_pending_external_keyword(14_000, true)
            .expect("should confirm after 250ms quiet tail");
        assert_eq!(confirmed.cleaned_text, "ship it");
        assert!(fsm.pending_external_keyword.is_none());
    }
}
