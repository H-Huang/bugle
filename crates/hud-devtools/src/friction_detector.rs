//! Automatic post-dictation friction detection for the Dev Flight Recorder.
//!
//! Turns high-precision implicit user signals — without ever reading typed characters — into
//! permanent background Dev Flight Recorder flag bundles (`dev-recorder/flags/`):
//! - **`auto_missed_submit`**: The user manually pressed `Return` / `Cmd+Return` within a few
//!   seconds after an `always_on_idle_standby` utterance stalled in an app where Smart Auto-Submit
//!   was expected.
//! - **`auto_heavy_backspace`**: The user immediately mashed `Backspace`, `Option/Cmd+Backspace`,
//!   or `Cmd+Z` (Undo) right after unsubmitted dictation typed text into the same app, indicating a
//!   mishear, bad punctuation, or unintended wake.
//!
//! Synthetic keystrokes injected by Computer HUD itself are filtered out natively in `perception`
//! (`kCGEventSourceUserData`) before ever reaching this tracker.

/// Maximum delay (ms) after an unsubmitted utterance ends during which Backspace / word-delete
/// bursts are attributed to that utterance.
pub const HEAVY_BACKSPACE_WINDOW_MS: u64 = 6_000;
/// Maximum delay (ms) after an unsubmitted utterance ends during which `Cmd+Z` Undo is attributed
/// to that utterance.
pub const UNDO_WINDOW_MS: u64 = 4_000;
/// Maximum delay (ms) after `always_on_idle_standby` during which a manual `Return` in an
/// Auto-Submit app is treated as a missed Smart Turn submit.
pub const MISSED_SUBMIT_WINDOW_MS: u64 = 10_000;
/// Cooldown (ms) between automatic flags of the same trigger kind so key-repeat bursts never spam
/// multiple bundles.
pub const AUTO_FLAG_COOLDOWN_MS: u64 = 15_000;

/// Minimum plain Backspace presses required to flag a normal-length dictation.
pub const HEAVY_BACKSPACE_MIN_PRESSES: u32 = 5;
/// Lower plain Backspace threshold when the dictated phrase itself was short (`<= 15` chars).
pub const SHORT_UTTERANCE_BACKSPACE_MIN_PRESSES: u32 = 4;
pub const SHORT_UTTERANCE_MAX_CHARS: usize = 15;
/// Minimum Option/Cmd+Backspace (whole-word / whole-line delete) presses required to flag.
pub const HEAVY_WORD_DELETE_MIN_PRESSES: u32 = 2;
/// Minimum dictated character count before backspace/undo signals are eligible.
pub const MIN_TYPED_CHARS_FOR_BACKSPACE: usize = 4;
/// Minimum dictated character count before a manual Return counts as a missed Smart Turn submit.
pub const MIN_TYPED_CHARS_FOR_MISSED_SUBMIT: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeleteKeyKind {
    /// Standard single-character Backspace / Forward Delete.
    CharBackspace,
    /// Whole-word or whole-line delete (`Option+Backspace` / `Cmd+Backspace`).
    WordOrLineDelete,
    /// Undo shortcut (`Cmd+Z`).
    Undo,
}

impl DeleteKeyKind {
    /// Decodes the numeric tag emitted by `perception`'s native macOS key monitor.
    pub fn from_interaction_tag(tag: f64) -> Self {
        if (tag - 1.0).abs() < 0.25 {
            Self::Undo
        } else if (tag - 2.0).abs() < 0.25 {
            Self::WordOrLineDelete
        } else {
            Self::CharBackspace
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrackedDictationUtterance {
    /// Stable identifier for deduplication (clip/card/session ID).
    pub key: String,
    /// Optional `dev_utterances.id` linking downstream friction signals to the baseline utterance row.
    pub utterance_id: Option<String>,
    /// Utterance completion source (e.g. `"always_on_idle_standby"`, `"live_dictation_auto_submit"`).
    pub source: String,
    pub app_name: String,
    pub target_pid: Option<u32>,
    pub typed_text: String,
    /// True when timed Smart Auto-Submit was enabled and resolved to `AutoSubmit` for this app.
    pub auto_submit_expected: bool,
    pub ended_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoFrictionFlag {
    pub trigger: &'static str,
    pub note: String,
    pub utterance_id: Option<String>,
    pub source: String,
    pub app_name: String,
    pub typed_text: String,
    pub delay_ms: u64,
    pub backspaces: u32,
    pub word_deletes: u32,
    pub undos: u32,
}

#[derive(Debug, Clone)]
struct ActiveWindowState {
    utterance: TrackedDictationUtterance,
    backspaces: u32,
    word_deletes: u32,
    undos: u32,
    flagged_backspace: bool,
    flagged_missed_submit: bool,
}

/// Pure-Rust stateful detector tracking post-dictation Backspace/Undo bursts and manual Return
/// presses after missed Smart Turn auto-submits.
#[derive(Debug, Default)]
pub struct DictationFrictionTracker {
    latest: Option<ActiveWindowState>,
    last_backspace_flag_ms: Option<u64>,
    last_missed_submit_flag_ms: Option<u64>,
}

fn pids_compatible(tracked: Option<u32>, focused: Option<u32>) -> bool {
    match (tracked, focused) {
        (Some(a), Some(b)) => a == b,
        _ => true,
    }
}

fn clip_preview(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    let count = trimmed.chars().count();
    if count <= max_chars {
        trimmed.to_string()
    } else {
        let mut out: String = trimmed.chars().take(max_chars).collect();
        out.push('…');
        out
    }
}

fn is_already_submitted_source(source: &str) -> bool {
    source.ends_with("_submit")
}

fn is_standby_missed_submit_candidate(source: &str) -> bool {
    source == "always_on_idle_standby"
}

impl DictationFrictionTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a newly completed dictation utterance as the active post-utterance observation
    /// window. Replaces any previous tracked utterance.
    pub fn record_finished_utterance(&mut self, utterance: TrackedDictationUtterance) {
        let preserve_flags = self
            .latest
            .as_ref()
            .filter(|prev| !utterance.key.is_empty() && prev.utterance.key == utterance.key)
            .map(|prev| {
                (
                    prev.backspaces,
                    prev.word_deletes,
                    prev.undos,
                    prev.flagged_backspace,
                    prev.flagged_missed_submit,
                )
            });

        let (backspaces, word_deletes, undos, flagged_backspace, flagged_missed_submit) =
            preserve_flags.unwrap_or((0, 0, 0, false, false));

        self.latest = Some(ActiveWindowState {
            utterance,
            backspaces,
            word_deletes,
            undos,
            flagged_backspace,
            flagged_missed_submit,
        });
    }

    /// Updates or attaches an active live-dictation session so heavy Backspace/Undo bursts
    /// happening *before* the 5-second idle-standby timeout are still captured immediately.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_live_session_delete(
        &mut self,
        session_key: &str,
        app_name: &str,
        target_pid: Option<u32>,
        typed_text: &str,
        kind: DeleteKeyKind,
        focused_pid: Option<u32>,
        now_ms: u64,
    ) -> Option<AutoFrictionFlag> {
        let trimmed = typed_text.trim();
        if trimmed.chars().count() < MIN_TYPED_CHARS_FOR_BACKSPACE {
            return None;
        }
        let same_live = self
            .latest
            .as_ref()
            .is_some_and(|st| st.utterance.key == session_key);
        if !same_live {
            self.record_finished_utterance(TrackedDictationUtterance {
                key: session_key.to_string(),
                utterance_id: None,
                source: "live_dictation_active".to_string(),
                app_name: app_name.to_string(),
                target_pid,
                typed_text: trimmed.to_string(),
                auto_submit_expected: false,
                ended_at_ms: now_ms,
            });
        } else if let Some(st) = self.latest.as_mut() {
            if trimmed.len() > st.utterance.typed_text.len() {
                st.utterance.typed_text = trimmed.to_string();
            }
            st.utterance.ended_at_ms = now_ms;
        }
        self.on_delete_key(kind, focused_pid, now_ms)
    }

    /// Records a user-initiated Backspace / word-delete / `Cmd+Z` Undo keypress.
    /// Returns `Some(AutoFrictionFlag)` at most once per utterance when heavy deletion occurs
    /// immediately after unsubmitted dictation in the same application.
    pub fn on_delete_key(
        &mut self,
        kind: DeleteKeyKind,
        focused_pid: Option<u32>,
        now_ms: u64,
    ) -> Option<AutoFrictionFlag> {
        let st = self.latest.as_mut()?;
        if st.flagged_backspace || is_already_submitted_source(&st.utterance.source) {
            return None;
        }
        if !pids_compatible(st.utterance.target_pid, focused_pid) {
            return None;
        }
        let typed_chars = st.utterance.typed_text.trim().chars().count();
        if typed_chars < MIN_TYPED_CHARS_FOR_BACKSPACE {
            return None;
        }
        let delay_ms = now_ms.saturating_sub(st.utterance.ended_at_ms);
        let max_window = match kind {
            DeleteKeyKind::Undo => UNDO_WINDOW_MS,
            DeleteKeyKind::CharBackspace | DeleteKeyKind::WordOrLineDelete => {
                HEAVY_BACKSPACE_WINDOW_MS
            }
        };
        if delay_ms > max_window {
            return None;
        }

        match kind {
            DeleteKeyKind::CharBackspace => st.backspaces = st.backspaces.saturating_add(1),
            DeleteKeyKind::WordOrLineDelete => {
                st.word_deletes = st.word_deletes.saturating_add(1)
            }
            DeleteKeyKind::Undo => st.undos = st.undos.saturating_add(1),
        }

        let char_threshold = if typed_chars <= SHORT_UTTERANCE_MAX_CHARS {
            SHORT_UTTERANCE_BACKSPACE_MIN_PRESSES
        } else {
            HEAVY_BACKSPACE_MIN_PRESSES
        };
        // Combine weighted deletion effort (1 word/line delete ≈ 3 char backspaces).
        let weighted_deletes = st
            .backspaces
            .saturating_add(st.word_deletes.saturating_mul(3));
        let triggered = st.undos >= 1
            || st.word_deletes >= HEAVY_WORD_DELETE_MIN_PRESSES
            || st.backspaces >= char_threshold
            || weighted_deletes >= char_threshold.saturating_add(1);
        if !triggered {
            return None;
        }

        if self
            .last_backspace_flag_ms
            .is_some_and(|prev| now_ms.saturating_sub(prev) < AUTO_FLAG_COOLDOWN_MS)
        {
            st.flagged_backspace = true;
            return None;
        }

        st.flagged_backspace = true;
        self.last_backspace_flag_ms = Some(now_ms);

        let action_desc = if st.undos >= 1 {
            format!("Cmd+Z undo ({} undo)", st.undos)
        } else if st.word_deletes > 0 {
            format!(
                "{} word/line deletes + {} backspaces",
                st.word_deletes, st.backspaces
            )
        } else {
            format!("{} backspaces", st.backspaces)
        };
        let preview = clip_preview(&st.utterance.typed_text, 90);
        let note = format!(
            "Auto-flagged: {action_desc} within {:.1}s after dictation in {} (source: {}, typed: \"{}\")",
            delay_ms as f64 / 1000.0,
            st.utterance.app_name,
            st.utterance.source,
            preview,
        );

        Some(AutoFrictionFlag {
            trigger: "auto_heavy_backspace",
            note,
            utterance_id: st.utterance.utterance_id.clone(),
            source: st.utterance.source.clone(),
            app_name: st.utterance.app_name.clone(),
            typed_text: st.utterance.typed_text.clone(),
            delay_ms,
            backspaces: st.backspaces,
            word_deletes: st.word_deletes,
            undos: st.undos,
        })
    }

    /// Records a manual `Return` / `Cmd+Return` keypress (non-synthetic, without Shift).
    /// Returns `Some(AutoFrictionFlag)` when the user had to manually submit right after an
    /// `always_on_idle_standby` utterance stalled in an Auto-Submit app.
    pub fn on_manual_return(
        &mut self,
        focused_pid: Option<u32>,
        now_ms: u64,
    ) -> Option<AutoFrictionFlag> {
        let st = self.latest.as_mut()?;
        if st.flagged_missed_submit
            || !st.utterance.auto_submit_expected
            || !is_standby_missed_submit_candidate(&st.utterance.source)
        {
            return None;
        }
        if !pids_compatible(st.utterance.target_pid, focused_pid) {
            return None;
        }
        if st.utterance.typed_text.trim().chars().count() < MIN_TYPED_CHARS_FOR_MISSED_SUBMIT {
            return None;
        }
        let delay_ms = now_ms.saturating_sub(st.utterance.ended_at_ms);
        if delay_ms > MISSED_SUBMIT_WINDOW_MS {
            return None;
        }
        if self
            .last_missed_submit_flag_ms
            .is_some_and(|prev| now_ms.saturating_sub(prev) < AUTO_FLAG_COOLDOWN_MS)
        {
            st.flagged_missed_submit = true;
            return None;
        }

        st.flagged_missed_submit = true;
        self.last_missed_submit_flag_ms = Some(now_ms);

        let preview = clip_preview(&st.utterance.typed_text, 90);
        let note = format!(
            "Auto-flagged: manual Return {:.1}s after Smart Turn fell into standby in {} (typed: \"{}\")",
            delay_ms as f64 / 1000.0,
            st.utterance.app_name,
            preview,
        );

        Some(AutoFrictionFlag {
            trigger: "auto_missed_submit",
            note,
            utterance_id: st.utterance.utterance_id.clone(),
            source: st.utterance.source.clone(),
            app_name: st.utterance.app_name.clone(),
            typed_text: st.utterance.typed_text.clone(),
            delay_ms,
            backspaces: st.backspaces,
            word_deletes: st.word_deletes,
            undos: st.undos,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn standby_utterance(
        key: &str,
        app: &str,
        pid: u32,
        text: &str,
        auto_submit_expected: bool,
        ended_at_ms: u64,
    ) -> TrackedDictationUtterance {
        TrackedDictationUtterance {
            key: key.to_string(),
            utterance_id: Some(format!("utt-{key}")),
            source: "always_on_idle_standby".to_string(),
            app_name: app.to_string(),
            target_pid: Some(pid),
            typed_text: text.to_string(),
            auto_submit_expected,
            ended_at_ms,
        }
    }

    #[test]
    fn manual_return_after_standby_in_auto_submit_app_flags_missed_submit() {
        let mut tracker = DictationFrictionTracker::new();
        tracker.record_finished_utterance(standby_utterance(
            "u1",
            "Antigravity",
            4242,
            "What files are in this project?",
            true,
            10_000,
        ));

        let flag = tracker
            .on_manual_return(Some(4242), 12_500)
            .expect("should flag missed Smart Turn submit");
        assert_eq!(flag.trigger, "auto_missed_submit");
        assert_eq!(flag.delay_ms, 2_500);
        assert!(flag.note.contains("Antigravity"));

        // Second Return on the same utterance must not double-flag.
        assert!(tracker.on_manual_return(Some(4242), 13_000).is_none());
    }

    #[test]
    fn manual_return_ignored_in_non_auto_submit_app_or_other_pid_or_after_window() {
        let mut tracker = DictationFrictionTracker::new();
        // 1. App where auto-submit is not expected (e.g. Slack / Notes)
        tracker.record_finished_utterance(standby_utterance(
            "u1",
            "Slack",
            100,
            "Hey, are you free?",
            false,
            10_000,
        ));
        assert!(tracker.on_manual_return(Some(100), 11_000).is_none());

        // 2. Different PID focused
        tracker.record_finished_utterance(standby_utterance(
            "u2",
            "Antigravity",
            200,
            "Fix the login flow.",
            true,
            20_000,
        ));
        assert!(tracker.on_manual_return(Some(999), 21_000).is_none());

        // 3. After MISSED_SUBMIT_WINDOW_MS (10s)
        assert!(tracker
            .on_manual_return(Some(200), 20_000 + MISSED_SUBMIT_WINDOW_MS + 1)
            .is_none());
    }

    #[test]
    fn heavy_backspaces_flag_unsubmitted_dictation_once_and_respect_cooldown() {
        let mut tracker = DictationFrictionTracker::new();
        tracker.record_finished_utterance(standby_utterance(
            "u1",
            "Orca",
            500,
            "Fix the Intergravity adapter please",
            true,
            50_000,
        ));

        for i in 0..4 {
            assert!(
                tracker
                    .on_delete_key(DeleteKeyKind::CharBackspace, Some(500), 50_500 + i * 100)
                    .is_none(),
                "should not fire before 5th backspace"
            );
        }
        let flag = tracker
            .on_delete_key(DeleteKeyKind::CharBackspace, Some(500), 51_000)
            .expect("5th backspace should trigger auto_heavy_backspace");
        assert_eq!(flag.trigger, "auto_heavy_backspace");
        assert_eq!(flag.backspaces, 5);

        // Further key-repeat backspaces on same utterance must not re-fire.
        assert!(tracker
            .on_delete_key(DeleteKeyKind::CharBackspace, Some(500), 51_100)
            .is_none());

        // Next utterance within cooldown (15s) must be suppressed.
        tracker.record_finished_utterance(standby_utterance(
            "u2",
            "Orca",
            500,
            "Another misheard sentence",
            true,
            55_000,
        ));
        assert!(tracker
            .on_delete_key(DeleteKeyKind::Undo, Some(500), 56_000)
            .is_none());

        // Utterance after cooldown expires fires cleanly.
        tracker.record_finished_utterance(standby_utterance(
            "u3",
            "Orca",
            500,
            "Third misheard sentence",
            true,
            51_000 + AUTO_FLAG_COOLDOWN_MS + 100,
        ));
        let flag2 = tracker
            .on_delete_key(
                DeleteKeyKind::Undo,
                Some(500),
                51_000 + AUTO_FLAG_COOLDOWN_MS + 500,
            )
            .expect("Cmd+Z after cooldown should fire");
        assert_eq!(flag2.trigger, "auto_heavy_backspace");
        assert_eq!(flag2.undos, 1);
    }

    #[test]
    fn backspaces_after_already_submitted_dictation_are_ignored() {
        let mut tracker = DictationFrictionTracker::new();
        tracker.record_finished_utterance(TrackedDictationUtterance {
            key: "u-sent".to_string(),
            utterance_id: Some("utt-sent".to_string()),
            source: "live_dictation_auto_submit".to_string(),
            app_name: "Orca".to_string(),
            target_pid: Some(777),
            typed_text: "Run the unit tests please.".to_string(),
            auto_submit_expected: true,
            ended_at_ms: 10_000,
        });
        for i in 0..8 {
            assert!(tracker
                .on_delete_key(DeleteKeyKind::CharBackspace, Some(777), 10_200 + i * 80)
                .is_none());
        }
        assert!(tracker
            .on_delete_key(DeleteKeyKind::Undo, Some(777), 11_000)
            .is_none());
    }

    #[test]
    fn word_deletes_and_live_session_deletes_trigger_cleanly_and_preserve_dedup_on_finish() {
        let mut tracker = DictationFrictionTracker::new();
        assert!(tracker
            .observe_live_session_delete(
                "card-99",
                "Antigravity",
                Some(888),
                "Wrong transcription text here",
                DeleteKeyKind::WordOrLineDelete,
                Some(888),
                30_000,
            )
            .is_none());
        let flag = tracker
            .observe_live_session_delete(
                "card-99",
                "Antigravity",
                Some(888),
                "Wrong transcription text here",
                DeleteKeyKind::WordOrLineDelete,
                Some(888),
                30_300,
            )
            .expect("2 Option+Backspaces during active live dictation should trigger");
        assert_eq!(flag.trigger, "auto_heavy_backspace");
        assert_eq!(flag.word_deletes, 2);

        // When the same card finishes into idle standby 5s later, further backspaces do NOT re-flag it.
        tracker.record_finished_utterance(standby_utterance(
            "card-99",
            "Antigravity",
            888,
            "Wrong transcription text here",
            true,
            35_000,
        ));
        assert!(tracker
            .on_delete_key(DeleteKeyKind::Undo, Some(888), 35_500)
            .is_none());
    }
}
