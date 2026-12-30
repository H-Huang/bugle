//! Pure-Rust `AutoSubmitStateMachine` for hands-free dictation sessions.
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

/// Consecutive speech-positive poll ticks required to cancel an already-ticking timed auto-submit
/// countdown (~80–120 ms at the 40 ms poll cadence), preventing isolated single-tick noise or
/// breath transients from wiping a live ring and restarting Smart Turn.
pub const COUNTDOWN_CANCEL_SPEECH_TICKS: u8 = 2;

/// A single poll delta containing at least this many samples (150 ms at 16 kHz) of confirmed
/// speech cancels a timed countdown immediately without waiting for a second tick.
pub const COUNTDOWN_CANCEL_IMMEDIATE_SAMPLES: usize = 2_400;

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
    pub ask_countdown_speech_streak: u8,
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
    pub external_countdown_speech_streak: u8,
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
            ask_countdown_speech_streak: 0,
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
            external_countdown_speech_streak: 0,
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
        self.ask_countdown_speech_streak = 0;
        self.external_countdown_speech_streak = 0;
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
        self.ask_countdown_speech_streak = 0;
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
        self.external_countdown_speech_streak = 0;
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
        self.ask_countdown_speech_streak = 0;
        let cleared_cd = self.ask_countdown.take().is_some();
        let amend = self.last_auto_sent_ask.take().filter(|prev| {
            now.saturating_duration_since(prev.sent_at).as_millis()
                < ASK_AUTO_SEND_AMEND_WINDOW_MS as u128
        });
        (cleared_cd, amend)
    }

    /// Processes a speech-positive Ask HUD poll tick with brief hysteresis when a timed countdown
    /// is actively ticking. Returns `(confirmed_speech, cleared_countdown, amend_window)`.
    pub fn on_ask_speech_tick(
        &mut self,
        sample_count: usize,
        recent_samples: usize,
        now: Instant,
    ) -> (bool, bool, Option<AskAmendWindow<AmendMeta>>) {
        if self.ask_countdown.is_some() {
            self.ask_countdown_speech_streak = self.ask_countdown_speech_streak.saturating_add(1);
            if self.ask_countdown_speech_streak < COUNTDOWN_CANCEL_SPEECH_TICKS
                && recent_samples < COUNTDOWN_CANCEL_IMMEDIATE_SAMPLES
            {
                return (false, false, None);
            }
        }
        let (cleared_cd, amend) = self.on_ask_speech(sample_count, now);
        (true, cleared_cd, amend)
    }

    /// Resets Ask countdown speech-cancel hysteresis on a quiet poll tick.
    pub fn on_ask_quiet_tick(&mut self) {
        self.ask_countdown_speech_streak = 0;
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
        self.external_countdown_speech_streak = 0;
        self.external_countdown.take().is_some()
    }

    /// Processes a speech-positive external dictation poll tick with brief hysteresis when a timed
    /// (`!armed_only`) countdown is actively ticking. Returns `(confirmed_speech, cleared_countdown)`.
    pub fn on_external_speech_tick(
        &mut self,
        sample_count: usize,
        recent_samples: usize,
        now: Instant,
    ) -> (bool, bool) {
        let timed_countdown_active = self
            .external_countdown
            .as_ref()
            .is_some_and(|cd| !cd.armed_only);
        if timed_countdown_active {
            self.external_countdown_speech_streak =
                self.external_countdown_speech_streak.saturating_add(1);
            if self.external_countdown_speech_streak < COUNTDOWN_CANCEL_SPEECH_TICKS
                && recent_samples < COUNTDOWN_CANCEL_IMMEDIATE_SAMPLES
            {
                return (false, false);
            }
        }
        let cleared = self.on_external_speech(sample_count, now);
        (true, cleared)
    }

    /// Resets external countdown speech-cancel hysteresis on a quiet poll tick.
    pub fn on_external_quiet_tick(&mut self) {
        self.external_countdown_speech_streak = 0;
    }

    /// Updates external transcription watermarks after a streaming STT pass completes.
    ///
    /// Keeps `external_last_speech_samples` anchored to actual speech (`engine_last_speech_sample`)
    /// rather than advancing it to a post-speech silent `sample_count`, so
    /// [`crate::slice_smart_turn_audio_window`] retains its intended +400ms trailing-silence
    /// alignment across hold-retries instead of pushing Smart Turn into dead silence.
    pub fn on_external_transcription_pass(
        &mut self,
        sample_count: usize,
        engine_last_speech_sample: usize,
        window_start_sample: usize,
        has_typed_text: bool,
        now: Instant,
    ) {
        self.external_last_transcribed_samples = sample_count;
        if has_typed_text {
            if self.external_first_speech_samples.is_none() {
                self.external_first_speech_samples = Some(window_start_sample);
            }
            if engine_last_speech_sample > 0 {
                self.external_last_speech_samples = self
                    .external_last_speech_samples
                    .max(engine_last_speech_sample);
            } else if self.external_last_speech_samples == 0 {
                self.external_last_speech_samples = sample_count;
            }
            if self.external_last_speech_at.is_none() {
                self.external_last_speech_at = Some(now);
            }
        }
    }

    /// Records manual keyboard/mouse interaction during external dictation. Stashes any active
    /// countdown briefly so a click/Cmd+Tab that triggers a context switch within
    /// [`SWITCH_GESTURE_GRACE_MS`] still completes Switch-to-Submit ("Fire & Walk Away").
    pub fn on_external_user_interaction(&mut self, now: Instant) -> bool {
        self.first_user_interaction_at.get_or_insert(now);
        self.pending_external_keyword = None;
        self.external_countdown_speech_streak = 0;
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
    /// Defers firing by one tick while `external_countdown_speech_streak > 0` so a user who
    /// begins speaking on the final poll of the ring still cancels cleanly on the next tick.
    pub fn poll_expired_external_countdown(
        &mut self,
        now: Instant,
    ) -> Option<ExternalAutoSubmitCountdown<Target>> {
        if self.external_countdown_speech_streak > 0 {
            return None;
        }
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
    /// Defers firing by one tick while `ask_countdown_speech_streak > 0` so speech onset right
    /// at timer expiry cancels cleanly instead of firing.
    pub fn poll_expired_ask_countdown(&mut self, now: Instant) -> Option<AskAutoSendCountdown> {
        if self.ask_countdown_speech_streak > 0 {
            return None;
        }
        let expired = self.ask_countdown.as_ref().is_some_and(|cd| {
            now.saturating_duration_since(cd.started_at).as_millis() >= cd.total_ms as u128
        });
        if expired {
            self.ask_countdown.take()
        } else {
            None
        }
    }

    /// Arms or updates a pending Ask spoken-keyword confirmation, preserving `seen_at_samples`
    /// when a repeated streaming pass matches the exact same stripped prompt & keyword so the
    /// 250 ms quiet-tail confirmation timer is never stalled by back-to-back identical passes.
    pub fn arm_pending_ask_keyword(
        &mut self,
        seen_at_samples: usize,
        matched_keyword: String,
        prompt: String,
    ) {
        let same_pending = self.pending_ask_keyword.as_ref().is_some_and(|p| {
            p.matched_keyword == matched_keyword && p.prompt == prompt
        });
        if !same_pending {
            self.pending_ask_keyword = Some(PendingAskKeywordConfirm {
                seen_at_samples,
                matched_keyword,
                prompt,
            });
        }
    }

    /// Arms or updates a pending external spoken-keyword confirmation, preserving `seen_at_samples`
    /// when a repeated streaming pass produces the exact same strip plan so the 250 ms quiet-tail
    /// confirmation timer is never stalled by back-to-back identical passes.
    pub fn arm_pending_external_keyword(
        &mut self,
        seen_at_samples: usize,
        backspaces: usize,
        suffix_insert: String,
        cleaned_text: String,
        submit_key: SubmitKeyKind,
    ) {
        let same_pending = self.pending_external_keyword.as_ref().is_some_and(|p| {
            p.backspaces == backspaces
                && p.suffix_insert == suffix_insert
                && p.cleaned_text == cleaned_text
                && p.submit_key == submit_key
        });
        if !same_pending {
            self.pending_external_keyword = Some(PendingExternalKeywordConfirm {
                seen_at_samples,
                backspaces,
                suffix_insert,
                cleaned_text,
                submit_key,
            });
        }
    }

    /// Returns true when no external countdown or pending keyword blocks idle standby timeout.
    pub fn is_external_idle_for_standby(&self) -> bool {
        self.external_countdown.is_none() && self.pending_external_keyword.is_none()
    }

    /// Resolves what the `hud_focused` pause loop should do with an external dictation session.
    ///
    /// Regression guard (`drop-20261227-180115-936-6a093777-9df.json`): when the user focuses the
    /// HUD window during a ticking Smart Auto-Submit countdown (e.g., scrolling the Activity Log or
    /// glancing at cards), pausing the loop unconditionally deadlocked both countdown expiry and
    /// idle-standby release indefinitely. Speech polling is paused while the HUD is focused, so
    /// any stale single-tick speech streak is cleared before checking expiry.
    pub fn poll_hud_focused_external_action(
        &mut self,
        now: Instant,
    ) -> HudFocusedExternalAction<Target> {
        self.external_countdown_speech_streak = 0;
        if let Some(expired) = self.poll_expired_external_countdown(now) {
            return HudFocusedExternalAction::BackgroundSubmit(expired);
        }
        // Speech polling is paused while the HUD is focused, so a pending keyword confirm without
        // an active timed countdown can never observe trailing speech and would otherwise stall
        // idle-standby release indefinitely.
        if self.external_countdown.is_none() {
            self.pending_external_keyword = None;
        }
        if self.is_external_idle_for_standby()
            || self
                .external_countdown
                .as_ref()
                .is_some_and(|cd| cd.armed_only)
        {
            HudFocusedExternalAction::CanReleaseToStandby
        } else {
            HudFocusedExternalAction::KeepWaiting
        }
    }
}

/// Action to take on an external dictation session while the HUD window itself has OS focus.
#[derive(Debug, Clone)]
pub enum HudFocusedExternalAction<Target> {
    /// A timed external countdown expired while the HUD was focused; deliver submit in the
    /// background to `Target` so the countdown never freezes at `0.0s`.
    BackgroundSubmit(ExternalAutoSubmitCountdown<Target>),
    /// Safe to release an auto-armed session back to standby once the idle timeout elapses
    /// (includes `armed_only` SwitchOnly countdowns so focusing the HUD cannot hold the mic open).
    CanReleaseToStandby,
    /// A timed external countdown is still ticking (not yet expired) or a keyword confirm is
    /// pending; keep waiting while respecting explicit Cancel / Send Now.
    KeepWaiting,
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
    fn hud_focused_external_poll_clears_stale_pending_keyword_when_no_countdown() {
        let mut fsm: AutoSubmitStateMachine<u32, ()> = AutoSubmitStateMachine::new();
        let t0 = Instant::now();
        fsm.arm_pending_external_keyword(
            16_000,
            4,
            String::new(),
            "run tests".to_string(),
            SubmitKeyKind::Return,
        );
        assert!(fsm.pending_external_keyword.is_some());
        assert!(!fsm.is_external_idle_for_standby());

        let action = fsm.poll_hud_focused_external_action(t0);
        assert!(matches!(action, HudFocusedExternalAction::CanReleaseToStandby));
        assert!(fsm.pending_external_keyword.is_none());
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

    #[test]
    fn timed_external_countdown_ignores_single_tick_blip_and_cancels_on_sustained_speech() {
        let mut fsm: AutoSubmitStateMachine<u32, ()> = AutoSubmitStateMachine::new();
        let t0 = Instant::now();
        fsm.on_external_speech(16_000, t0);
        fsm.external_countdown = Some(sample_external_cd(t0, 1_000, false));

        // Single 40 ms blip (640 samples) must NOT cancel the live ring or reset silence.
        let (confirmed1, cleared1) =
            fsm.on_external_speech_tick(16_640, 640, t0 + Duration::from_millis(400));
        assert!(!confirmed1);
        assert!(!cleared1);
        assert!(fsm.external_countdown.is_some());
        assert_eq!(fsm.external_last_speech_at, Some(t0));

        // Next tick is quiet -> streak resets cleanly and ring continues undisturbed.
        fsm.on_external_quiet_tick();
        assert_eq!(fsm.external_countdown_speech_streak, 0);

        // Two consecutive speech ticks confirm genuine resumed speech and cancel immediately.
        let (c_a, cl_a) =
            fsm.on_external_speech_tick(17_920, 640, t0 + Duration::from_millis(500));
        assert!(!c_a && !cl_a);
        let (c_b, cl_b) =
            fsm.on_external_speech_tick(18_560, 640, t0 + Duration::from_millis(540));
        assert!(c_b && cl_b);
        assert!(fsm.external_countdown.is_none());
        assert_eq!(fsm.external_last_speech_at, Some(t0 + Duration::from_millis(540)));

        // A large speech chunk (>= 150 ms) cancels on the first tick without extra latency.
        fsm.external_countdown = Some(sample_external_cd(t0, 1_000, false));
        let (c_big, cl_big) = fsm.on_external_speech_tick(
            21_000,
            COUNTDOWN_CANCEL_IMMEDIATE_SAMPLES,
            t0 + Duration::from_millis(700),
        );
        assert!(c_big && cl_big);
        assert!(fsm.external_countdown.is_none());
    }

    #[test]
    fn timed_countdown_defers_expiry_on_final_tick_speech_onset_then_cancels() {
        let mut fsm: AutoSubmitStateMachine<u32, ()> = AutoSubmitStateMachine::new();
        let t0 = Instant::now();
        fsm.external_countdown = Some(sample_external_cd(t0, 1_000, false));

        // User starts speaking right at timer expiry (t = 1000 ms): tick 1 holds expiry.
        let (confirmed1, cleared1) =
            fsm.on_external_speech_tick(16_640, 640, t0 + Duration::from_millis(1_000));
        assert!(!confirmed1 && !cleared1);
        assert!(
            fsm.poll_expired_external_countdown(t0 + Duration::from_millis(1_000))
                .is_none(),
            "must not fire on the exact tick a speech streak begins"
        );

        // Tick 2 confirms speech -> cancels cleanly instead of sending prematurely.
        let (confirmed2, cleared2) =
            fsm.on_external_speech_tick(17_280, 640, t0 + Duration::from_millis(1_040));
        assert!(confirmed2 && cleared2);
        assert!(fsm.external_countdown.is_none());
    }

    #[test]
    fn ask_timed_countdown_hysteresis_ignores_single_blip_and_cancels_on_second_tick() {
        let mut fsm: AutoSubmitStateMachine<u32, ()> = AutoSubmitStateMachine::new();
        let t0 = Instant::now();
        fsm.ask_countdown = Some(AskAutoSendCountdown {
            started_at: t0,
            total_ms: 1_000,
            prompt: "What does this error mean?".to_string(),
            score: 0.90,
            used_smart_turn: true,
        });

        let (c1, cl1, _) = fsm.on_ask_speech_tick(16_640, 640, t0 + Duration::from_millis(400));
        assert!(!c1 && !cl1);
        assert!(fsm.ask_countdown.is_some());

        fsm.on_ask_quiet_tick();
        assert!(fsm
            .poll_expired_ask_countdown(t0 + Duration::from_millis(1_000))
            .is_some());

        // Sustained speech cancels Ask countdown on tick 2.
        fsm.ask_countdown = Some(AskAutoSendCountdown {
            started_at: t0,
            total_ms: 1_000,
            prompt: "Check the logs".to_string(),
            score: 0.90,
            used_smart_turn: true,
        });
        let (c_a, cl_a, _) = fsm.on_ask_speech_tick(17_280, 640, t0 + Duration::from_millis(500));
        assert!(!c_a && !cl_a);
        let (c_b, cl_b, _) = fsm.on_ask_speech_tick(17_920, 640, t0 + Duration::from_millis(540));
        assert!(c_b && cl_b);
        assert!(fsm.ask_countdown.is_none());
    }

    #[test]
    fn arm_pending_keywords_preserve_seen_at_across_identical_passes() {
        let mut fsm: AutoSubmitStateMachine<u32, ()> = AutoSubmitStateMachine::new();
        fsm.arm_pending_external_keyword(
            16_000,
            5,
            String::new(),
            "fix the tests".to_string(),
            SubmitKeyKind::Return,
        );
        // Repeated identical pass 200ms later must NOT reset `seen_at_samples`.
        fsm.arm_pending_external_keyword(
            19_200,
            5,
            String::new(),
            "fix the tests".to_string(),
            SubmitKeyKind::Return,
        );
        assert_eq!(
            fsm.pending_external_keyword.as_ref().unwrap().seen_at_samples,
            16_000
        );
        // A genuinely changed transcript resets `seen_at_samples`.
        fsm.arm_pending_external_keyword(
            22_400,
            5,
            String::new(),
            "fix the unit tests".to_string(),
            SubmitKeyKind::Return,
        );
        assert_eq!(
            fsm.pending_external_keyword.as_ref().unwrap().seen_at_samples,
            22_400
        );

        fsm.arm_pending_ask_keyword(10_000, "send".to_string(), "explain this".to_string());
        fsm.arm_pending_ask_keyword(13_200, "send".to_string(), "explain this".to_string());
        assert_eq!(
            fsm.pending_ask_keyword.as_ref().unwrap().seen_at_samples,
            10_000
        );
    }

    #[test]
    fn hud_focused_expires_timed_countdown_instead_of_deadlocking_and_allows_armed_only_standby() {
        let t0 = Instant::now();
        let mut fsm: AutoSubmitStateMachine<u32, ()> = AutoSubmitStateMachine::new();
        fsm.external_countdown = Some(sample_external_cd(t0, 950, false));
        // Even if a single non-confirmed speech tick bumped the streak right before HUD focus,
        // the timed countdown must still wait before expiry and fire at >= 950ms.
        fsm.external_countdown_speech_streak = 1;

        assert!(matches!(
            fsm.poll_hud_focused_external_action(t0 + Duration::from_millis(500)),
            HudFocusedExternalAction::KeepWaiting
        ));
        match fsm.poll_hud_focused_external_action(t0 + Duration::from_millis(950)) {
            HudFocusedExternalAction::BackgroundSubmit(cd) => {
                assert_eq!(cd.target, 42);
                assert_eq!(cd.typed_text, "fix the build");
            }
            other => panic!("expected BackgroundSubmit on expiry, got {other:?}"),
        }
        assert!(fsm.external_countdown.is_none());
        assert!(matches!(
            fsm.poll_hud_focused_external_action(t0 + Duration::from_millis(1000)),
            HudFocusedExternalAction::CanReleaseToStandby
        ));

        // SwitchOnly armed_only countdown must not hold an auto-armed session open forever while HUD is focused.
        fsm.external_countdown = Some(sample_external_cd(t0, 0, true));
        assert!(matches!(
            fsm.poll_hud_focused_external_action(t0 + Duration::from_millis(100)),
            HudFocusedExternalAction::CanReleaseToStandby
        ));
    }

    #[test]
    fn post_speech_silent_streaming_pass_does_not_corrupt_smart_turn_speech_end_watermark() {
        let t0 = Instant::now();
        let mut fsm: AutoSubmitStateMachine<u32, ()> = AutoSubmitStateMachine::new();

        // Speech ends at sample 548_000 (34.25s).
        fsm.on_external_speech(548_000, t0);
        assert_eq!(fsm.external_last_speech_samples, 548_000);

        // A trailing-silence streaming pass runs 850ms later at sample 561_600 while engine's
        // Silero-verified last speech sample remains 548_000.
        fsm.on_external_transcription_pass(
            561_600,
            548_000,
            506_944,
            true,
            t0 + Duration::from_millis(850),
        );
        assert_eq!(fsm.external_last_transcribed_samples, 561_600);
        assert_eq!(
            fsm.external_last_speech_samples, 548_000,
            "silent streaming pass must not advance external_last_speech_samples into dead silence"
        );

        // Verify Smart Turn audio window remains pinned at speech_end + 400ms across hold-retries
        // even as silence grows past 2.5 seconds.
        let base_sample = 506_944usize;
        let pcm_at_1500ms = vec![0.1f32; 580_000 - base_sample];
        let pcm_at_3500ms = vec![0.1f32; 612_000 - base_sample];
        let win_1 = crate::slice_smart_turn_audio_window(
            &pcm_at_1500ms,
            base_sample,
            fsm.external_last_speech_samples,
        );
        let win_2 = crate::slice_smart_turn_audio_window(
            &pcm_at_3500ms,
            base_sample,
            fsm.external_last_speech_samples,
        );
        let expected_len = (548_000 - base_sample) + crate::SMART_TURN_TRAILING_SILENCE_SAMPLES;
        assert_eq!(win_1.len(), expected_len);
        assert_eq!(win_2.len(), expected_len);

        // Cold-start fallback: if speech arrived purely via a seeded pass before any speech tick
        // and engine_last_speech_sample is still 0, fall back to sample_count once so Smart Turn
        // can still evaluate.
        let mut cold_fsm: AutoSubmitStateMachine<u32, ()> = AutoSubmitStateMachine::new();
        cold_fsm.on_external_transcription_pass(16_000, 0, 0, true, t0);
        assert_eq!(cold_fsm.external_last_speech_samples, 16_000);
        assert_eq!(cold_fsm.external_first_speech_samples, Some(0));
    }
}
