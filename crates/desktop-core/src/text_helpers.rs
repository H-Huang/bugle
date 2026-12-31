//! Pure-Rust text, formatting, routing, and decision helpers used by `bugle-desktop`.

use chrono::{DateTime, Utc};
use shared_types::{
    ActiveWindowInfo, AgentTargetKind, AppSettings, HotkeyConfig, HudCard,
    SttConfig, SttProviderKind, TranscriptSegment,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveContextTransition {
    /// Same app/context (or transient missing granular key) — do nothing.
    Unchanged,
    /// Same app/PID just received its first granular context key from the background poller
    /// (`None -> Some(...)`) — enrich card metadata/subtitle in-place without splitting or
    /// resetting the Whisper audio window mid-sentence.
    EnrichInPlace,
    /// Genuine switch to a different app/PID or a different granular worktree/pane/channel/tab —
    /// seal the previous card and isolate the new context's audio & typing buffer.
    SwitchContext,
}

pub fn classify_live_context_transition(
    current_pid: Option<u32>,
    current_context_key: Option<&str>,
    latest_pid: Option<u32>,
    latest_context_key: Option<&str>,
) -> LiveContextTransition {
    let pid_changed = match (current_pid, latest_pid) {
        (Some(cur), Some(next)) => cur != next,
        _ => false,
    };
    if pid_changed {
        return LiveContextTransition::SwitchContext;
    }
    match (current_context_key, latest_context_key) {
        (Some(cur), Some(next)) if cur != next => LiveContextTransition::SwitchContext,
        (None, Some(_)) => LiveContextTransition::EnrichInPlace,
        _ => LiveContextTransition::Unchanged,
    }
}

pub fn replace_excerpt_in_text(full_text: &str, excerpt: &str, replacement: &str) -> String {
    let rep = replacement.trim();
    let exc = excerpt.trim();
    if rep.is_empty() {
        return full_text.trim().to_string();
    }
    if full_text.trim().is_empty() {
        return rep.to_string();
    }
    if exc.is_empty() {
        return full_text.trim().to_string();
    }
    if let Some(pos) = full_text.find(exc) {
        let mut out = String::with_capacity(full_text.len() + rep.len());
        out.push_str(&full_text[..pos]);
        out.push_str(rep);
        out.push_str(&full_text[pos + exc.len()..]);
        return out;
    }
    // Case-insensitive match mapped back to exact `full_text` byte boundaries so non-ASCII
    // characters whose lowercase changes UTF-8 byte length (e.g. `'İ'` -> `"i\u{307}"`) never
    // shift splice offsets.
    let lower_exc = exc.to_lowercase();
    let full_chars: Vec<(usize, char)> = full_text.char_indices().collect();
    for start_idx in 0..full_chars.len() {
        let mut folded = String::new();
        for end_idx in start_idx..full_chars.len() {
            for lc in full_chars[end_idx].1.to_lowercase() {
                folded.push(lc);
            }
            if folded == lower_exc {
                let byte_start = full_chars[start_idx].0;
                let byte_end = if end_idx + 1 < full_chars.len() {
                    full_chars[end_idx + 1].0
                } else {
                    full_text.len()
                };
                let mut out = String::with_capacity(full_text.len() + rep.len());
                out.push_str(&full_text[..byte_start]);
                out.push_str(rep);
                out.push_str(&full_text[byte_end..]);
                return out;
            }
            if folded.len() >= lower_exc.len() || !lower_exc.starts_with(&folded) {
                break;
            }
        }
    }
    full_text.trim().to_string()
}

pub fn extract_correction_terms(excerpt: &str, corrected: &str) -> Vec<String> {
    let mut terms: Vec<String> = Vec::new();
    let clean_corr = corrected.trim();
    let clean_exc = excerpt.trim();
    if clean_corr.len() >= 2
        && clean_corr.len() <= 40
        && !clean_corr.eq_ignore_ascii_case(clean_exc)
    {
        terms.push(clean_corr.to_string());
    }
    for tok in clean_corr.split_whitespace() {
        let stripped = tok.trim_matches(|c: char| {
            !c.is_alphanumeric() && c != '-' && c != '_' && c != '.' && c != '+'
        });
        if stripped.len() >= 2
            && stripped.len() <= 40
            && !terms.iter().any(|t| t.eq_ignore_ascii_case(stripped))
        {
            terms.push(stripped.to_string());
        }
    }
    terms
}

pub fn normalize_base_segment_id(segment_id: &str) -> &str {
    segment_id
        .split_once(":phrase")
        .map(|(base, _)| base)
        .unwrap_or(segment_id)
}

pub fn format_window_context_display(win: &ActiveWindowInfo) -> String {
    let app_name = win.app_name.trim();
    let app_display = if app_name.is_empty() {
        "focused app"
    } else {
        app_name
    };
    if let Some(ctx) = win
        .context_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if !ctx.eq_ignore_ascii_case(app_display) {
            return format!("{app_display} · {ctx}");
        }
    }
    let title = win.window_title.trim();
    if !title.is_empty() && !title.eq_ignore_ascii_case(app_display) {
        return format!("{app_display} · {title}");
    }
    app_display.to_string()
}

pub fn format_focused_paste_payload(prompt_text: &str) -> String {
    prompt_text.trim().to_string()
}

pub fn resolve_preset(
    settings: &AppSettings,
    preset_override: Option<&str>,
) -> (String, String, String) {
    let target_id = preset_override.unwrap_or(&settings.active_preset_id);
    if let Some(p) = settings.presets.iter().find(|p| p.id == target_id) {
        (
            p.name.clone(),
            p.system_prompt.clone(),
            p.default_user_prompt.clone(),
        )
    } else {
        (
            "HUD Assistant".to_string(),
            "You are a concise, real-time on-screen assistant.".to_string(),
            "Explain or answer what is currently on my screen.".to_string(),
        )
    }
}

pub fn format_transcript_for_prompt(transcripts: &[TranscriptSegment], max_chars: usize) -> String {
    if transcripts.is_empty() {
        return String::new();
    }
    let mut kept_rev: Vec<String> = Vec::with_capacity(transcripts.len());
    let mut used = 0usize;
    for t in transcripts.iter().rev() {
        let who = t.display_speaker();
        let line = format!("- **{who}:** {}", t.text.trim());
        let line_len = line.len() + 1;
        if used + line_len > max_chars && !kept_rev.is_empty() {
            break;
        }
        used += line_len;
        kept_rev.push(line);
    }
    kept_rev.reverse();
    kept_rev.join("\n")
}

pub fn format_flagged_excerpts(flagged: &[String]) -> Option<String> {
    let items: Vec<String> = flagged
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .enumerate()
        .map(|(i, s)| format!("{}. \"{}\"", i + 1, s))
        .collect();
    if items.is_empty() {
        None
    } else {
        Some(items.join("\n"))
    }
}

pub fn should_use_record_qa_prompt(
    target_kind: &AgentTargetKind,
    in_call: bool,
    has_call_transcript: bool,
    preset_override: Option<&str>,
    has_explicit_prompt: bool,
) -> bool {
    *target_kind == AgentTargetKind::DirectVlm
        && in_call
        && has_call_transcript
        && preset_override.is_none()
        && has_explicit_prompt
}

pub fn resolve_vad_call_session_id(
    call_mic_active: bool,
    segment_epoch: u64,
    mic_draining_until_epoch: u64,
    active_or_draining_session_id: Option<u64>,
) -> Option<u64> {
    if call_mic_active
        || (mic_draining_until_epoch > 0 && segment_epoch <= mic_draining_until_epoch)
    {
        active_or_draining_session_id
    } else {
        None
    }
}

pub fn should_abort_mic_on_call_mode_start(
    allow_auto_mic: bool,
    call_mic_default_on: bool,
) -> bool {
    allow_auto_mic && call_mic_default_on
}

pub fn is_self_hud_window(win: &ActiveWindowInfo, self_pid: u32) -> bool {
    if win.pid == Some(self_pid) {
        return true;
    }
    shared_types::brand::is_self_app_name(&win.app_name)
}

pub fn resolve_voice_start_target(
    raw_win: ActiveWindowInfo,
    cached_external: Option<ActiveWindowInfo>,
    self_pid: u32,
    call_mode_active: bool,
) -> (ActiveWindowInfo, bool) {
    if !is_self_hud_window(&raw_win, self_pid) {
        return (raw_win, false);
    }
    let raw_editable = raw_win.focused_element_editable.unwrap_or(false);
    // When voice is triggered while Computer HUD itself is focused on the Transcript page
    // or inside a HUD text input (e.g. PromptBar), route to Ask HUD instead of hijacking
    // focus to an external app or deadlocking trying to OS-dictate into ourselves.
    let force_ask_hud = call_mode_active || raw_editable;
    let effective_win = cached_external
        .filter(|w| !is_self_hud_window(w, self_pid))
        .unwrap_or(raw_win);
    (effective_win, force_ask_hud)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AskKeywordStripOutcome {
    Unchanged(String),
    Stripped {
        prompt: String,
        matched_keyword: String,
    },
    EmptyAfterStrip {
        matched_keyword: String,
    },
}

pub fn active_ask_send_keyword(stt: &SttConfig) -> Option<String> {
    if !stt.ask_send_keyword_enabled {
        return None;
    }
    let spec = stt.ask_send_keyword.trim();
    if spec.is_empty() {
        return None;
    }
    dictation_core::primary_send_keyword(spec).map(|_| spec.to_string())
}

/// Returns true when the post-pass audio tail is quiet enough to immediately execute a
/// trailing spoken command (`"submit"`, `"send it"`, `"flag bug"`). Dual-model pause-polish
/// passes already require >= 800ms of silence plus `!resumed_speech`, so they are inherently
/// quiet-tailed even if steady background fan hum lifts the processed RMS above `speech_gate`.
pub fn post_pass_tail_is_quiet(
    was_pause_polish: bool,
    pcm_slice: &[f32],
    quiet_samples: usize,
    speech_gate: f32,
) -> bool {
    if was_pause_polish {
        return true;
    }
    let tail_start = pcm_slice.len().saturating_sub(quiet_samples);
    pcm_slice.len() >= quiet_samples
        && dictation_core::compute_rms(&pcm_slice[tail_start..]) < speech_gate
}

pub fn apply_ask_send_keyword_strip(transcript: &str, stt: &SttConfig) -> AskKeywordStripOutcome {
    let Some(keyword_spec) = active_ask_send_keyword(stt) else {
        return AskKeywordStripOutcome::Unchanged(transcript.to_string());
    };
    match dictation_core::match_trailing_send_keyword(transcript, &keyword_spec) {
        Some(m) if m.stripped_prompt.is_empty() => AskKeywordStripOutcome::EmptyAfterStrip {
            matched_keyword: m.matched_keyword,
        },
        Some(m) => AskKeywordStripOutcome::Stripped {
            prompt: m.stripped_prompt,
            matched_keyword: m.matched_keyword,
        },
        None => AskKeywordStripOutcome::Unchanged(transcript.to_string()),
    }
}

pub fn should_trigger_ask_keyword_submit(
    keyword_match: &dictation_core::TrailingKeywordMatch,
    sample_count: usize,
    tail_window_samples: usize,
    had_prior_speech: bool,
    tail_is_quiet: bool,
) -> bool {
    let has_prompt_before_keyword = !keyword_match.stripped_prompt.is_empty()
        || (sample_count > tail_window_samples && had_prior_speech);
    has_prompt_before_keyword && tail_is_quiet
}

pub fn format_hotkey_label_for_platform(spec: &str) -> String {
    let raw = spec.trim();
    if raw.is_empty() {
        return String::new();
    }
    let is_mac = cfg!(target_os = "macos");
    let parts: Vec<String> = raw
        .split('+')
        .map(|part| {
            let trimmed = part.trim();
            let lower = trimmed.to_ascii_lowercase();
            if is_mac {
                match lower.as_str() {
                    "commandorcontrol" | "cmdorctrl" | "command" | "cmd" | "super" => {
                        "⌘".to_string()
                    }
                    "control" | "ctrl" => "⌃".to_string(),
                    "alt" | "option" => "⌥".to_string(),
                    "shift" => "⇧".to_string(),
                    "space" => "Space".to_string(),
                    "enter" | "return" => "↩".to_string(),
                    "slash" => "/".to_string(),
                    _ if trimmed.len() == 1 => trimmed.to_ascii_uppercase(),
                    _ => trimmed.to_string(),
                }
            } else {
                match lower.as_str() {
                    "commandorcontrol" | "cmdorctrl" | "control" | "ctrl" => "Ctrl".to_string(),
                    "command" | "cmd" | "super" => "Super".to_string(),
                    "alt" | "option" => "Alt".to_string(),
                    "shift" => "Shift".to_string(),
                    "space" => "Space".to_string(),
                    "enter" | "return" => "Enter".to_string(),
                    "slash" => "/".to_string(),
                    _ if trimmed.len() == 1 => trimmed.to_ascii_uppercase(),
                    _ => trimmed.to_string(),
                }
            }
        })
        .collect();
    if is_mac {
        parts.join("")
    } else {
        parts.join("+")
    }
}

pub fn combine_ask_amend_prompt(prefix: Option<&str>, current: &str) -> String {
    let cur = current.trim();
    let Some(pre) = prefix.map(str::trim).filter(|s| !s.is_empty()) else {
        return cur.to_string();
    };
    if cur.is_empty() {
        return pre.to_string();
    }
    let pre_low = pre.to_ascii_lowercase();
    let cur_low = cur.to_ascii_lowercase();
    if cur_low.starts_with(&pre_low) {
        return cur.to_string();
    }
    format!("{pre} {cur}")
}

pub fn is_live_call_suppressing_auto_send(
    call_mic_active: bool,
    focused_is_meeting: bool,
) -> bool {
    call_mic_active || focused_is_meeting
}

pub fn format_ask_card_hint(
    stt: &SttConfig,
    hotkeys: &HotkeyConfig,
    ask_display: &str,
) -> String {
    let send_key = format_hotkey_label_for_platform(&hotkeys.send_ask);
    let ptt_key = format_hotkey_label_for_platform(&hotkeys.push_to_talk);
    let kw_options = active_ask_send_keyword(stt)
        .and_then(|spec| dictation_core::format_send_keyword_options(&spec, 2));
    if stt.ask_auto_send_enabled && stt.provider == SttProviderKind::LocalWhisper {
        return match (kw_options, !send_key.is_empty()) {
            (Some(kw), true) => format!(
                "Listening about {ask_display} · auto-sends on pause, {send_key}, or say {kw}"
            ),
            (Some(kw), false) => format!(
                "Listening about {ask_display} · auto-sends on pause or say {kw}"
            ),
            (None, true) => format!(
                "Listening about {ask_display} · auto-sends on pause (or {send_key})"
            ),
            (None, false) => format!("Listening about {ask_display} · auto-sends on pause"),
        };
    }
    match (kw_options, !send_key.is_empty()) {
        (Some(kw), true) => {
            format!("Listening about {ask_display} · press {send_key} or say {kw} to send")
        }
        (Some(kw), false) => {
            format!("Listening about {ask_display} · say {kw} or tap {ptt_key} to send")
        }
        (None, true) => {
            format!("Listening about {ask_display} · press {send_key} or tap {ptt_key} to send")
        }
        (None, false) => format!("Listening about {ask_display} · tap {ptt_key} to send"),
    }
}

pub fn format_ask_listening_message(
    stt: &SttConfig,
    hotkeys: &HotkeyConfig,
    ask_app_label: &str,
    toggled: bool,
    clicked_mic: bool,
) -> String {
    let send_key = format_hotkey_label_for_platform(&hotkeys.send_ask);
    let ptt_key = format_hotkey_label_for_platform(&hotkeys.push_to_talk);
    let send_hint = if !send_key.is_empty() {
        format!("press {send_key}")
    } else {
        format!("tap {ptt_key}")
    };
    let kw_options = active_ask_send_keyword(stt)
        .and_then(|spec| dictation_core::format_send_keyword_options(&spec, 2));
    let can_auto_stop = stt.provider == SttProviderKind::LocalWhisper;
    if stt.ask_auto_send_enabled && can_auto_stop {
        let suffix = match kw_options {
            Some(kw) => format!("auto-sends on pause, {send_hint}, or say {kw}"),
            None => format!("auto-sends on pause ({send_hint} to send now)"),
        };
        if !ask_app_label.is_empty() {
            return format!("Ask HUD ({ask_app_label}) — {suffix}");
        }
        return format!("Ask HUD — {suffix}");
    }
    if let Some(kw) = kw_options.filter(|_| can_auto_stop) {
        if !ask_app_label.is_empty() {
            return format!(
                "Ask HUD ({ask_app_label}) — {send_hint} or say {kw} to send"
            );
        }
        return format!("Ask HUD — {send_hint} or say {kw} to send");
    }
    if clicked_mic {
        if !ask_app_label.is_empty() {
            format!("Ask HUD ({ask_app_label}) — {send_hint} or click Send")
        } else {
            format!("Ask HUD — {send_hint} or click Send")
        }
    } else if !ask_app_label.is_empty() {
        if toggled {
            format!("Ask HUD ({ask_app_label}) — {send_hint} or tap {ptt_key} to send")
        } else {
            format!("Ask HUD ({ask_app_label}) — release, {send_hint}, or tap {ptt_key}")
        }
    } else if toggled {
        format!("Ask HUD — {send_hint} or tap {ptt_key} to send")
    } else {
        format!("Ask HUD — {send_hint}, release, or tap {ptt_key} to send")
    }
}

pub fn is_stt_noise(text: &str) -> bool {
    dictation_core::is_stt_noise_with_profile(text, dictation_core::SttNoiseProfile::DesktopGeneral)
}

pub fn looks_like_call_question(text: &str) -> bool {
    let lower = text.trim().to_lowercase();
    if lower.is_empty() {
        return false;
    }
    if lower.contains('?') {
        return true;
    }
    const CUES: &[&str] = &[
        "what ",
        "what's ",
        "whats ",
        "how ",
        "how's ",
        "why ",
        "when ",
        "where ",
        "which ",
        "who ",
        "can you ",
        "could you ",
        "would you ",
        "do you ",
        "did you ",
        "have you ",
        "are you ",
        "tell me ",
        "explain ",
        "walk me through",
        "thoughts on",
        "what do you think",
        "any questions",
        "does that make sense",
        "how would you",
        "why did you",
    ];
    CUES.iter().any(|cue| lower.contains(cue))
}

pub fn should_auto_trigger_call_copilot(
    latest_text: &str,
    words_since_ai: usize,
    last_ai_at: Option<DateTime<Utc>>,
    now: DateTime<Utc>,
) -> bool {
    let elapsed_secs = last_ai_at
        .map(|prev| (now - prev).num_seconds())
        .unwrap_or(999);
    if elapsed_secs < 12 {
        return false;
    }
    let word_count = latest_text.split_whitespace().count();
    if looks_like_call_question(latest_text) && word_count >= 4 {
        return true;
    }
    words_since_ai >= 30 && elapsed_secs >= 22
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallInspectLensSpec {
    pub normalized: &'static str,
    pub label: &'static str,
    pub instruction: &'static str,
    pub system_prompt: &'static str,
    pub fast_text_only: bool,
    pub context_before: usize,
    pub context_after: usize,
    pub fallback_recent: usize,
    pub max_tokens_cap: Option<u32>,
}

pub fn resolve_call_inspect_lens(lens: &str) -> CallInspectLensSpec {
    const DEEP_DIVE_SYSTEM_PROMPT: &str = "You are a sharp, real-time Call Deep-Dive Reader inside a floating desktop HUD. The user clicked a specific part of their live call transcript to read more about it in a dedicated pop-up section while the call continues. Explain concepts, references, jargon, implications, and tactics clearly and accurately in crisp scannable markdown. Avoid filler intros or apologies; jump straight into high-signal information.";
    const FAST_DEFINE_SYSTEM_PROMPT: &str = "You are an ultra-fast live-conversation term explainer inside a floating desktop HUD. The user highlighted an unfamiliar term or phrase while talking. Give an accurate, plain-English 3-bullet card scannable in under 5 seconds. No preamble, no filler, no extra headings.";

    match lens {
        "define" => CallInspectLensSpec {
            normalized: "define",
            label: "Quick Define",
            instruction: "Define the focused term or phrase below using the immediate surrounding conversation for context.\nRespond with ONLY this exact 3-bullet card (no intro, no outro, no extra headings):\n1. **What it is:** 1 plain-English sentence explaining the term or concept.\n2. **Why it matters here:** 1 concise bullet on the tradeoff, implication, or role in this conversation.\n3. **Natural follow-up:** 1 smart, natural thing I can say or ask out loud right now.",
            system_prompt: FAST_DEFINE_SYSTEM_PROMPT,
            fast_text_only: true,
            context_before: 2,
            context_after: 2,
            fallback_recent: 4,
            max_tokens_cap: Some(280),
        },
        "critique" => CallInspectLensSpec {
            normalized: "critique",
            label: "Critique",
            instruction: "Critically evaluate the focused transcript excerpt below—stress-test the reasoning, claims, and framing using the surrounding call context and visible screen.\nFormat clearly in scannable markdown:\n### Core Claim & Strengths\n- 1-2 bullets summarizing what is solid or well-founded\n### Weaknesses, Gaps & Counterarguments\n- 2-3 sharp, concrete critiques (flawed logic, missing evidence, edge cases, or better alternatives)\n### How to Push Back Constructively\n- 1-2 concise ways to challenge or sharpen this point live",
            system_prompt: DEEP_DIVE_SYSTEM_PROMPT,
            fast_text_only: false,
            context_before: 6,
            context_after: 4,
            fallback_recent: 16,
            max_tokens_cap: None,
        },
        "reply" => CallInspectLensSpec {
            normalized: "reply",
            label: "How to Reply",
            instruction: "Help me respond directly to the focused transcript excerpt below, taking the surrounding call context and visible screen into account.\nFormat clearly in scannable markdown:\n### What You Can Say\n- 2-3 natural, directly speakable talking points\n### Concise One-Liner\n- One crisp sentence if I only have 5 seconds\n### Tone & Framing Tip\n- 1 short tactical note on nuance or what to emphasize",
            system_prompt: DEEP_DIVE_SYSTEM_PROMPT,
            fast_text_only: false,
            context_before: 6,
            context_after: 4,
            fallback_recent: 16,
            max_tokens_cap: None,
        },
        "questions" => CallInspectLensSpec {
            normalized: "questions",
            label: "Follow-up Questions",
            instruction: "Suggest the sharpest follow-up questions I can ask specifically about the focused transcript excerpt below.\nFormat clearly in scannable markdown:\n### Clarifying Questions\n- 2-3 direct questions to nail down specifics, definitions, or expectations\n### Deeper Technical / Strategic Probes\n- 2-3 thoughtful questions that uncover trade-offs, edge cases, or hidden constraints",
            system_prompt: DEEP_DIVE_SYSTEM_PROMPT,
            fast_text_only: false,
            context_before: 6,
            context_after: 4,
            fallback_recent: 16,
            max_tokens_cap: None,
        },
        "risks" => CallInspectLensSpec {
            normalized: "risks",
            label: "Risks & Fact-Check",
            instruction: "Critically examine the focused transcript excerpt below for assumptions, edge cases, blind spots, or claims worth verifying.\nFormat clearly in scannable markdown:\n### Hidden Assumptions & Trade-offs\n- 2-3 crisp bullets\n### Things to Verify / Watch Out For\n- 2-3 concrete checks, potential pitfalls, or counter-considerations",
            system_prompt: DEEP_DIVE_SYSTEM_PROMPT,
            fast_text_only: false,
            context_before: 6,
            context_after: 4,
            fallback_recent: 16,
            max_tokens_cap: None,
        },
        "custom" => CallInspectLensSpec {
            normalized: "custom",
            label: "Custom Deep Dive",
            instruction: "Answer my specific question about the focused transcript excerpt below, grounded in the surrounding call context and visible screen. Be direct, thorough yet easy to scan during a live call.",
            system_prompt: DEEP_DIVE_SYSTEM_PROMPT,
            fast_text_only: false,
            context_before: 6,
            context_after: 4,
            fallback_recent: 16,
            max_tokens_cap: None,
        },
        _ => CallInspectLensSpec {
            normalized: "explain",
            label: "Deep Dive",
            instruction: "Give me a clear, helpful deep-dive explanation of the focused transcript excerpt below so I can quickly read and understand every detail during the call.\nFormat clearly in scannable markdown:\n### What This Means\n- Plain-English explanation of the point, concept, or reference\n### Key Concepts & Background\n- Break down any jargon, acronyms, architecture, or implicit context mentioned (omit if self-explanatory)\n### Why It Matters in This Call\n- 1-2 bullets tying it to the surrounding conversation and visible screen",
            system_prompt: DEEP_DIVE_SYSTEM_PROMPT,
            fast_text_only: false,
            context_before: 6,
            context_after: 4,
            fallback_recent: 16,
            max_tokens_cap: None,
        },
    }
}

pub fn is_record_conversation_card(card: &HudCard) -> bool {
    if card.source.starts_with("call-inspect:") {
        return false;
    }
    card.source.starts_with("call:")
        || card
            .metadata
            .get("targetMode")
            .and_then(|v| v.as_str())
            == Some("call")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PttPressAction {
    StartDictation,
    StopActiveDictation,
    ToggleAlwaysOnMute,
    ToggleMeetingMic,
    IgnoreWhileHeld,
}

/// Identifies the active video, podcast, media player, or meeting source driving system audio so
/// switching browser tabs to a different video automatically isolates speakers in the diarizer
/// instead of merging the new video's speaker into the previous video's speaker cluster.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaSourceScope {
    /// Stable normalized scope key (e.g. `"youtube:dQw4w9WgXcQ"`, `"vimeo:123456"`).
    pub key: String,
    /// Optional human-readable video/source label for logs and UI context.
    pub label: Option<String>,
}

fn is_browser_app(app_lower: &str) -> bool {
    matches!(
        app_lower,
        "google chrome"
            | "google chrome canary"
            | "chrome"
            | "chromium"
            | "arc"
            | "safari"
            | "brave browser"
            | "brave"
            | "microsoft edge"
            | "edge"
            | "firefox"
            | "vivaldi"
            | "opera"
            | "orion"
            | "dia"
            | "zen"
            | "zen browser"
            | "comet"
    )
}

fn normalize_scope_token(s: &str) -> String {
    let mut out = String::with_capacity(s.len().min(96));
    let mut prev_sep = true;
    for ch in s.trim().chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_sep = false;
        } else if !prev_sep && !out.is_empty() {
            out.push('-');
            prev_sep = true;
        }
        if out.len() >= 96 {
            break;
        }
    }
    out.trim_matches('-').to_string()
}

fn strip_leading_notification_count(title: &str) -> &str {
    let t = title.trim();
    if let Some(rest) = t.strip_prefix('(') {
        if let Some((digits, after)) = rest.split_once(')') {
            if !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) {
                return after.trim_start();
            }
        }
    }
    t
}

fn strip_browser_title_suffix(title: &str) -> &str {
    let mut t = strip_leading_notification_count(title);
    for suffix in [
        " - Google Chrome",
        " - Google Chrome Canary",
        " - Chromium",
        " - Arc",
        " - Brave",
        " - Brave Browser",
        " - Microsoft Edge",
        " - Mozilla Firefox",
        " — Mozilla Firefox",
        " - Firefox",
        " - Safari",
        " - Vivaldi",
        " - Opera",
        " - Orion",
    ] {
        if let Some(stripped) = t.strip_suffix(suffix) {
            t = stripped.trim();
            break;
        }
        // Also handle multi-profile Chromium titles like `"Messenger call - Google Chrome - Work"`.
        if let Some(idx) = t.rfind(suffix) {
            let after = &t[idx + suffix.len()..];
            if let Some(profile) = after.strip_prefix(" - ") {
                if !profile.is_empty() && !profile.contains(" - ") && idx > 0 {
                    t = t[..idx].trim();
                    break;
                }
            }
        }
    }
    t
}

fn parse_url_parts(raw_url: &str) -> Option<(String, &str, Option<&str>)> {
    let trimmed = raw_url.trim();
    let without_scheme = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))?;
    let before_hash = without_scheme.split('#').next().unwrap_or(without_scheme);
    let (host_and_path, query) = match before_hash.split_once('?') {
        Some((hp, q)) => (hp, Some(q)),
        None => (before_hash, None),
    };
    let (host_raw, path) = match host_and_path.split_once('/') {
        Some((h, p)) => (h, p),
        None => (host_and_path, ""),
    };
    let host_no_port = host_raw.split(':').next().unwrap_or(host_raw);
    let mut host = host_no_port.trim().to_ascii_lowercase();
    for prefix in ["www.", "m.", "mobile."] {
        if let Some(rest) = host.strip_prefix(prefix) {
            host = rest.to_string();
            break;
        }
    }
    if host.is_empty() {
        return None;
    }
    Some((host, path.trim_matches('/'), query))
}

fn query_param<'a>(query: Option<&'a str>, key: &str) -> Option<&'a str> {
    for pair in query?.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k.eq_ignore_ascii_case(key) && !v.trim().is_empty() {
                return Some(v.trim());
            }
        }
    }
    None
}

fn clean_media_label(raw: &str) -> Option<String> {
    let mut t = strip_browser_title_suffix(raw);
    for site_suffix in [
        " - YouTube",
        " - YouTube Music",
        " - Vimeo",
        " on Vimeo",
        " - Twitch",
        " - Netflix",
        " - Loom",
        " - Bilibili",
        " - Coursera",
        " - Udemy",
        " | Spotify",
        " - Spotify",
        " - Kick",
        " - Dailymotion",
        " - Rumble",
        " - TikTok",
        " - Google Meet",
    ] {
        if let Some(stripped) = t.strip_suffix(site_suffix) {
            t = stripped.trim();
            break;
        }
    }
    if t.is_empty() {
        None
    } else {
        Some(t.to_string())
    }
}

/// Extracts a stable media/video/meeting scope key from the focused window when the user is
/// viewing a video tab, native media player, or meeting. Returns `None` for non-media apps
/// (Computer HUD, IDEs, chat, docs, regular web pages) so clicking HUD or switching to a coding
/// window while a video plays in the background never falsely splits the speaker.
pub fn extract_media_source_scope(win: &ActiveWindowInfo) -> Option<MediaSourceScope> {
    let app = win.app_name.trim();
    let app_lower = app.to_ascii_lowercase();
    if app_lower.is_empty() || shared_types::brand::contains_self_app_name(app) {
        return None;
    }

    let clean_title = strip_browser_title_suffix(&win.window_title);

    // 1. Browser tabs: URL-based detection first (exact video/episode/meeting identity),
    //    falling back to video-site title suffix when Automation URL isn't available.
    if is_browser_app(&app_lower) {
        if let Some((host, path, query)) = win.url.as_deref().and_then(parse_url_parts) {
            // YouTube / YouTube Music / youtu.be
            if host == "youtu.be" {
                let vid = path.split('/').next().unwrap_or("").trim();
                if !vid.is_empty() {
                    return Some(MediaSourceScope {
                        key: format!("youtube:{vid}"),
                        label: clean_media_label(clean_title),
                    });
                }
                return None;
            }
            if host == "youtube.com" || host == "music.youtube.com" {
                let vid = if path == "watch" {
                    query_param(query, "v")
                } else if let Some(rest) = path
                    .strip_prefix("shorts/")
                    .or_else(|| path.strip_prefix("live/"))
                    .or_else(|| path.strip_prefix("embed/"))
                {
                    rest.split('/').next().filter(|s| !s.is_empty())
                } else {
                    None
                };
                return vid.map(|id| MediaSourceScope {
                    key: format!("youtube:{id}"),
                    label: clean_media_label(clean_title),
                });
            }

            // Browser-hosted meetings
            if host == "meet.google.com"
                || host.ends_with(".zoom.us")
                || host == "zoom.us"
                || host == "teams.microsoft.com"
                || host == "whereby.com"
                || host.ends_with(".webex.com")
                || ((host == "messenger.com" || host == "facebook.com")
                    && (path.starts_with("groupcall/") || path.starts_with("call/")))
                || (host == "discord.com" && path.starts_with("channels/"))
            {
                let norm_path = normalize_scope_token(path);
                let key = if norm_path.is_empty() {
                    format!("meeting:{host}")
                } else {
                    format!("meeting:{host}:{norm_path}")
                };
                return Some(MediaSourceScope {
                    key,
                    label: clean_media_label(clean_title),
                });
            }

            // Other video / streaming / course / podcast platforms (require a non-empty path
            // so visiting a homepage doesn't clobber an active video in another tab).
            let is_media_host = matches!(
                host.as_str(),
                "vimeo.com"
                    | "player.vimeo.com"
                    | "twitch.tv"
                    | "loom.com"
                    | "netflix.com"
                    | "primevideo.com"
                    | "disneyplus.com"
                    | "hulu.com"
                    | "tv.apple.com"
                    | "max.com"
                    | "play.max.com"
                    | "bilibili.com"
                    | "coursera.org"
                    | "udemy.com"
                    | "edx.org"
                    | "khanacademy.org"
                    | "ted.com"
                    | "tiktok.com"
                    | "kick.com"
                    | "dailymotion.com"
                    | "rumble.com"
                    | "open.spotify.com"
                    | "soundcloud.com"
                    | "podcasts.apple.com"
                    | "play.pocketcasts.com"
                    | "overcast.fm"
                    | "masterclass.com"
                    | "pluralsight.com"
                    | "frontendmasters.com"
                    | "egghead.io"
                    | "wistia.com"
                    | "vidyard.com"
            ) || host.ends_with(".panopto.com")
                || host.ends_with(".echo360.org")
                || (host == "linkedin.com" && path.starts_with("learning/"))
                || ((host == "x.com" || host == "twitter.com")
                    && (path.contains("/status/") || path.starts_with("i/broadcasts/")))
                || (host == "reddit.com" && path.contains("/comments/"));

            if is_media_host && !path.is_empty() {
                let norm_path = normalize_scope_token(path);
                let extra_id = query_param(query, "v")
                    .or_else(|| query_param(query, "id"))
                    .or_else(|| query_param(query, "watch"))
                    .map(normalize_scope_token)
                    .filter(|s| !s.is_empty());
                let key = match extra_id {
                    Some(id) => format!("video:{host}:{norm_path}:{id}"),
                    None => format!("video:{host}:{norm_path}"),
                };
                return Some(MediaSourceScope {
                    key,
                    label: clean_media_label(clean_title),
                });
            }

            // URL was fetched and it's NOT a media/meeting site (e.g. GitHub, Docs, Gmail) ->
            // keep the current active media scope intact!
            return None;
        }

        // Title-only fallback when browser URL couldn't be fetched (e.g. Automation permission off).
        for (site_key, suffix) in [
            ("youtube", " - YouTube"),
            ("youtube", " - YouTube Music"),
            ("vimeo", " - Vimeo"),
            ("vimeo", " on Vimeo"),
            ("twitch", " - Twitch"),
            ("netflix", " - Netflix"),
            ("loom", " - Loom"),
            ("bilibili", " - Bilibili"),
            ("coursera", " - Coursera"),
            ("udemy", " - Udemy"),
            ("spotify", " | Spotify"),
            ("spotify", " - Spotify"),
            ("kick", " - Kick"),
            ("dailymotion", " - Dailymotion"),
            ("rumble", " - Rumble"),
            ("tiktok", " - TikTok"),
            ("meeting", " - Google Meet"),
            ("meeting", " | Microsoft Teams"),
        ] {
            if let Some(prefix) = clean_title.strip_suffix(suffix) {
                let trimmed = prefix.trim();
                let norm = normalize_scope_token(trimmed);
                if !norm.is_empty() {
                    return Some(MediaSourceScope {
                        key: format!("{site_key}-title:{norm}"),
                        label: Some(trimmed.to_string()),
                    });
                }
            }
        }
        let title_low = clean_title.to_ascii_lowercase();
        if title_low == "messenger call"
            || title_low.ends_with(" - messenger call")
            || title_low.ends_with(" | messenger call")
            || title_low.starts_with("messenger call ")
        {
            let norm = normalize_scope_token(clean_title);
            if !norm.is_empty() {
                return Some(MediaSourceScope {
                    key: format!("meeting:messenger:{norm}"),
                    label: Some(clean_title.to_string()),
                });
            }
        }
        return None;
    }

    // 2. Native meeting apps
    if matches!(
        app_lower.as_str(),
        "zoom.us" | "zoom" | "facetime" | "microsoft teams" | "webex" | "cisco webex meetings"
    ) {
        let norm_app = normalize_scope_token(&app_lower);
        let norm_title = normalize_scope_token(clean_title);
        let key = if norm_title.is_empty() || norm_title == norm_app {
            format!("meeting:{norm_app}")
        } else {
            format!("meeting:{norm_app}:{norm_title}")
        };
        return Some(MediaSourceScope {
            key,
            label: (!clean_title.is_empty()).then(|| clean_title.to_string()),
        });
    }

    // 3. Native media players (VLC, QuickTime Player, IINA, Spotify, Podcasts, TV, mpv)
    if matches!(
        app_lower.as_str(),
        "vlc"
            | "quicktime player"
            | "iina"
            | "elmedia player"
            | "spotify"
            | "music"
            | "podcasts"
            | "tv"
            | "mpv"
    ) {
        let norm_app = normalize_scope_token(&app_lower);
        let norm_title = normalize_scope_token(clean_title);
        if !norm_title.is_empty() && norm_title != norm_app {
            return Some(MediaSourceScope {
                key: format!("media:{norm_app}:{norm_title}"),
                label: Some(clean_title.to_string()),
            });
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;
    use serde_json::json;
    use shared_types::{HudCardStatus, TranscriptSource, TranscriptSpeaker};

    #[test]
    fn detects_call_questions_and_respects_cooldown() {
        assert!(looks_like_call_question("How would you scale this service?"));
        assert!(looks_like_call_question(
            "Can you walk me through your caching strategy"
        ));
        assert!(looks_like_call_question(
            "Tell me about a time you handled an outage"
        ));
        assert!(!looks_like_call_question("Okay sounds good let's move on."));

        let now = Utc::now();
        assert!(!should_auto_trigger_call_copilot(
            "How would you handle backpressure here?",
            10,
            Some(now - Duration::seconds(5)),
            now
        ));
        assert!(should_auto_trigger_call_copilot(
            "How would you handle backpressure here?",
            10,
            Some(now - Duration::seconds(15)),
            now
        ));
        assert!(should_auto_trigger_call_copilot(
            "We migrated our billing pipeline to event sourcing last quarter.",
            32,
            Some(now - Duration::seconds(25)),
            now
        ));
    }

    #[test]
    fn formats_focused_paste_payload_cleanly() {
        let out = format_focused_paste_payload("  Fix this null check  ");
        assert_eq!(out, "Fix this null check");
        assert!(!out.contains("[Screen Context"));
    }

    #[test]
    fn normalize_base_segment_id_strips_phrase_suffix() {
        assert_eq!(
            normalize_base_segment_id("abc-123:phrase:9f2a"),
            "abc-123"
        );
        assert_eq!(normalize_base_segment_id("abc-123:phrase"), "abc-123");
        assert_eq!(normalize_base_segment_id("abc-123"), "abc-123");
    }

    #[test]
    fn initial_granular_enrichment_on_same_pid_enriches_in_place_without_splitting_sentence() {
        assert_eq!(
            classify_live_context_transition(Some(9354), None, Some(9354), Some("orca:pane-1")),
            LiveContextTransition::EnrichInPlace
        );
        assert_eq!(
            classify_live_context_transition(Some(9354), Some("orca:pane-1"), Some(9354), None),
            LiveContextTransition::Unchanged
        );
        assert_eq!(
            classify_live_context_transition(
                Some(9354),
                Some("orca:pane-1"),
                Some(9354),
                Some("orca:pane-1")
            ),
            LiveContextTransition::Unchanged
        );
        assert_eq!(
            classify_live_context_transition(
                Some(9354),
                Some("orca:pane-1"),
                Some(9354),
                Some("orca:pane-2")
            ),
            LiveContextTransition::SwitchContext
        );
        assert_eq!(
            classify_live_context_transition(Some(9354), None, Some(1234), Some("slack:general")),
            LiveContextTransition::SwitchContext
        );
        assert_eq!(
            classify_live_context_transition(Some(9354), None, Some(1234), None),
            LiveContextTransition::SwitchContext
        );
    }

    #[test]
    fn record_conversation_cards_are_isolated_from_activity_log_and_inspect_cards() {
        let auto_card = HudCard::new(
            "Call Copilot · Live Answer",
            Some("What is the latency budget?".into()),
            "Target <150ms.",
            "call:auto",
            HudCardStatus::Done,
        );
        let followup_card = HudCard::new(
            "Call Copilot · gemini",
            Some("What did they say about timelines?".into()),
            "Next Tuesday.",
            "call:manual",
            HudCardStatus::Done,
        );
        let mut legacy_meta_card = HudCard::new(
            "Call Copilot",
            None,
            "Answer",
            "manual",
            HudCardStatus::Done,
        );
        legacy_meta_card.metadata = json!({ "targetMode": "call" });
        let inspect_card = HudCard::new(
            "Explain",
            None,
            "Deep dive",
            "call-inspect:seg-1:explain",
            HudCardStatus::Done,
        );
        let context_switch = HudCard::new(
            "Context Switch",
            None,
            "Switched to Orca",
            "context-switch",
            HudCardStatus::Done,
        );
        let dictation_card = HudCard::new(
            "Dictated to App",
            None,
            "Hello world",
            "live-dictation",
            HudCardStatus::Done,
        );

        assert!(is_record_conversation_card(&auto_card));
        assert!(is_record_conversation_card(&followup_card));
        assert!(is_record_conversation_card(&legacy_meta_card));
        assert!(!is_record_conversation_card(&inspect_card));
        assert!(!is_record_conversation_card(&context_switch));
        assert!(!is_record_conversation_card(&dictation_card));
    }

    #[test]
    fn format_transcript_and_flagged_excerpts_prioritize_recent_lines_and_clean_flags() {
        let segs = vec![
            TranscriptSegment::new(
                TranscriptSpeaker::System,
                TranscriptSource::SystemAudio,
                "Old intro line that should be dropped when cap is tiny".to_string(),
            ),
            TranscriptSegment::new(
                TranscriptSpeaker::User,
                TranscriptSource::Vad,
                "Question about latency".to_string(),
            ),
            TranscriptSegment::new(
                TranscriptSpeaker::System,
                TranscriptSource::SystemAudio,
                "p99 is 45ms".to_string(),
            ),
        ];
        let trimmed = format_transcript_for_prompt(&segs, 60);
        assert!(!trimmed.contains("Old intro line"));
        assert!(trimmed.contains("- **You:** Question about latency"));
        assert!(trimmed.contains("- **Them:** p99 is 45ms"));

        let empty_flags = format_flagged_excerpts(&["   ".to_string(), "".to_string()]);
        assert!(empty_flags.is_none());

        let flags = format_flagged_excerpts(&[
            "Them: p99 is 45ms".to_string(),
            "  ".to_string(),
            "You: Question about latency".to_string(),
        ])
        .expect("should format non-empty flags");
        assert!(flags.contains("1. \"Them: p99 is 45ms\""));
        assert!(flags.contains("2. \"You: Question about latency\""));
    }

    #[test]
    fn resolve_call_inspect_define_lens_uses_fast_three_bullet_spec() {
        let define = resolve_call_inspect_lens("define");
        assert_eq!(define.normalized, "define");
        assert_eq!(define.label, "Quick Define");
        assert!(define.fast_text_only);
        assert_eq!(define.context_before, 2);
        assert_eq!(define.context_after, 2);
        assert_eq!(define.max_tokens_cap, Some(280));
        assert!(define.instruction.contains("What it is:"));
        assert!(define.instruction.contains("Why it matters here:"));
        assert!(define.instruction.contains("Natural follow-up:"));

        let explain = resolve_call_inspect_lens("explain");
        assert_eq!(explain.normalized, "explain");
        assert!(!explain.fast_text_only);
        assert_eq!(explain.max_tokens_cap, None);

        let unknown = resolve_call_inspect_lens("unknown-lens");
        assert_eq!(unknown.normalized, "explain");
        assert!(!unknown.fast_text_only);
    }

    #[test]
    fn hands_free_vad_and_live_dictation_coexist_with_dashcam_system_audio() {
        assert_eq!(resolve_vad_call_session_id(false, 10, 0, Some(42)), None);
        assert_eq!(resolve_vad_call_session_id(true, 10, 0, Some(42)), Some(42));
        assert_eq!(resolve_vad_call_session_id(true, 10, 0, None), None);
        assert_eq!(resolve_vad_call_session_id(false, 10, 10, Some(42)), Some(42));
        assert_eq!(resolve_vad_call_session_id(false, 9, 10, Some(42)), Some(42));
        assert_eq!(resolve_vad_call_session_id(false, 11, 10, Some(42)), None);

        assert!(!should_abort_mic_on_call_mode_start(false, true));
        assert!(!should_abort_mic_on_call_mode_start(false, false));
        assert!(!should_abort_mic_on_call_mode_start(true, false));
        assert!(should_abort_mic_on_call_mode_start(true, true));
    }

    #[test]
    fn ask_send_keyword_stripping_trigger_guards_and_hints_behave_cleanly() {
        let mut stt = SttConfig::default();
        assert!(stt.ask_send_keyword_enabled);
        assert_eq!(stt.ask_send_keyword, "submit, send, send it");

        assert_eq!(
            apply_ask_send_keyword_strip("Run the unit tests, submit.", &stt),
            AskKeywordStripOutcome::Stripped {
                prompt: "Run the unit tests".to_string(),
                matched_keyword: "submit".to_string(),
            }
        );

        assert_eq!(
            apply_ask_send_keyword_strip("Run the unit tests, send.", &stt),
            AskKeywordStripOutcome::Stripped {
                prompt: "Run the unit tests".to_string(),
                matched_keyword: "send".to_string(),
            }
        );

        assert_eq!(
            apply_ask_send_keyword_strip("What is causing this error, send it.", &stt),
            AskKeywordStripOutcome::Stripped {
                prompt: "What is causing this error".to_string(),
                matched_keyword: "send it".to_string(),
            }
        );

        assert_eq!(
            apply_ask_send_keyword_strip("Send it!", &stt),
            AskKeywordStripOutcome::EmptyAfterStrip {
                matched_keyword: "send it".to_string(),
            }
        );

        assert_eq!(
            apply_ask_send_keyword_strip("How do I send it to the backend?", &stt),
            AskKeywordStripOutcome::Unchanged("How do I send it to the backend?".to_string())
        );

        stt.ask_send_keyword_enabled = false;
        assert_eq!(
            apply_ask_send_keyword_strip("Explain this, send it.", &stt),
            AskKeywordStripOutcome::Unchanged("Explain this, send it.".to_string())
        );
        let hotkeys = shared_types::HotkeyConfig::default();
        let disabled_msg =
            format_ask_listening_message(&stt, &hotkeys, "Google Chrome", true, false);
        assert!(!disabled_msg.contains("say \""));
        let send_label = format_hotkey_label_for_platform(&hotkeys.send_ask);
        assert!(disabled_msg.contains(&send_label));

        stt.ask_send_keyword_enabled = true;
        stt.ask_send_keyword = "over, submit".to_string();
        let enabled_msg =
            format_ask_listening_message(&stt, &hotkeys, "Google Chrome", true, false);
        assert!(enabled_msg.contains("say \"over\" or \"submit\""));
        assert!(enabled_msg.contains(&send_label));
        let card_hint = format_ask_card_hint(&stt, &hotkeys, "Google Chrome");
        assert!(card_hint.contains("say \"over\" or \"submit\""));
        assert!(card_hint.contains("auto-sends on pause"));

        stt.ask_auto_send_enabled = false;
        let manual_hint = format_ask_card_hint(&stt, &hotkeys, "Google Chrome");
        assert!(!manual_hint.contains("auto-sends"));
        assert!(manual_hint.contains("say \"over\" or \"submit\""));

        stt.ask_send_keyword = "submit, send, send it".to_string();
        let default_hint = format_ask_card_hint(&stt, &hotkeys, "Google Chrome");
        assert!(default_hint.contains("say \"submit\" or \"send\""));

        assert_eq!(
            combine_ask_amend_prompt(Some("What am I looking at?"), "Specifically the top chart."),
            "What am I looking at? Specifically the top chart."
        );
        assert_eq!(
            combine_ask_amend_prompt(
                Some("What am I looking at"),
                "what am I looking at on the left?"
            ),
            "what am I looking at on the left?"
        );
        assert_eq!(
            combine_ask_amend_prompt(None, "  Explain this error  "),
            "Explain this error"
        );
        assert!(card_hint.contains(&send_label));
        assert_eq!(
            apply_ask_send_keyword_strip("Summarize this tab submit.", &stt),
            AskKeywordStripOutcome::Stripped {
                prompt: "Summarize this tab".to_string(),
                matched_keyword: "submit".to_string(),
            }
        );

        let with_prompt = dictation_core::TrailingKeywordMatch {
            stripped_prompt: "Summarize this".into(),
            matched_keyword: "over".into(),
        };
        assert!(!should_trigger_ask_keyword_submit(
            &with_prompt,
            32_000,
            96_000,
            true,
            false
        ));
        assert!(should_trigger_ask_keyword_submit(
            &with_prompt,
            32_000,
            96_000,
            true,
            true
        ));

        let empty_in_tail = dictation_core::TrailingKeywordMatch {
            stripped_prompt: String::new(),
            matched_keyword: "over".into(),
        };
        assert!(!should_trigger_ask_keyword_submit(
            &empty_in_tail,
            32_000,
            96_000,
            true,
            true
        ));
        assert!(should_trigger_ask_keyword_submit(
            &empty_in_tail,
            160_000,
            96_000,
            true,
            true
        ));
    }

    #[test]
    fn post_pass_tail_is_quiet_honors_pause_polish_and_streaming_rms_gate() {
        let noisy_tail = vec![0.03f32; 4_000];
        let quiet_tail = vec![0.001f32; 4_000];
        let short_quiet = vec![0.001f32; 1_000];

        assert!(post_pass_tail_is_quiet(true, &noisy_tail, 4_000, 0.015));
        assert!(post_pass_tail_is_quiet(true, &short_quiet, 4_000, 0.015));

        assert!(!post_pass_tail_is_quiet(false, &noisy_tail, 4_000, 0.015));
        assert!(!post_pass_tail_is_quiet(false, &short_quiet, 4_000, 0.015));
        assert!(post_pass_tail_is_quiet(false, &quiet_tail, 4_000, 0.015));
    }

    #[test]
    fn replace_excerpt_and_extract_correction_terms_preserve_context() {
        let matched_text = "Today we build a Tory desktop app.";
        let fixed = replace_excerpt_in_text(matched_text, "tory", "Tauri");
        assert_eq!(fixed, "Today we build a Tauri desktop app.");

        let terms = extract_correction_terms("Tory", "Tauri");
        assert_eq!(terms, vec!["Tauri".to_string()]);
    }

    #[test]
    fn extract_media_source_scope_detects_chrome_video_tab_switches_without_false_splits() {
        let yt_a = ActiveWindowInfo {
            app_name: "Google Chrome".into(),
            window_title: "(2) How GPUs Work - YouTube - Google Chrome".into(),
            url: Some("https://www.youtube.com/watch?v=abc123XYZ&t=42s".into()),
            ..Default::default()
        };
        let yt_a_later = ActiveWindowInfo {
            app_name: "Google Chrome".into(),
            window_title: "How GPUs Work - YouTube - Google Chrome".into(),
            url: Some("https://www.youtube.com/watch?v=abc123XYZ&t=180s".into()),
            ..Default::default()
        };
        let yt_b = ActiveWindowInfo {
            app_name: "Google Chrome".into(),
            window_title: "Rust Async Deep Dive - YouTube - Google Chrome".into(),
            url: Some("https://www.youtube.com/watch?v=def456UVW".into()),
            ..Default::default()
        };
        let yt_b_no_url = ActiveWindowInfo {
            app_name: "Google Chrome".into(),
            window_title: "(1) Rust Async Deep Dive - YouTube - Google Chrome".into(),
            url: None,
            ..Default::default()
        };
        let yt_home = ActiveWindowInfo {
            app_name: "Google Chrome".into(),
            window_title: "YouTube - Google Chrome".into(),
            url: Some("https://www.youtube.com/".into()),
            ..Default::default()
        };
        let github_tab = ActiveWindowInfo {
            app_name: "Google Chrome".into(),
            window_title: "PR #42 - GitHub - Google Chrome".into(),
            url: Some("https://github.com/org/repo/pull/42".into()),
            ..Default::default()
        };
        let hud = ActiveWindowInfo {
            app_name: "Computer HUD".into(),
            window_title: "Computer HUD".into(),
            ..Default::default()
        };
        let orca = ActiveWindowInfo {
            app_name: "Orca".into(),
            window_title: "computer-hud".into(),
            ..Default::default()
        };

        let scope_a = extract_media_source_scope(&yt_a).expect("Video A should produce scope");
        let scope_a_later =
            extract_media_source_scope(&yt_a_later).expect("Same video at later timestamp");
        let scope_b = extract_media_source_scope(&yt_b).expect("Video B should produce scope");
        let scope_b_title =
            extract_media_source_scope(&yt_b_no_url).expect("Title fallback should work without URL");

        assert_eq!(scope_a.key, "youtube:abc123XYZ");
        assert_eq!(scope_a.key, scope_a_later.key);
        assert_eq!(scope_a.label.as_deref(), Some("How GPUs Work"));
        assert_eq!(scope_b.key, "youtube:def456UVW");
        assert_ne!(scope_a.key, scope_b.key);
        assert_eq!(scope_b_title.key, "youtube-title:rust-async-deep-dive");
        assert_eq!(scope_b_title.label.as_deref(), Some("Rust Async Deep Dive"));

        // Non-video tabs and non-media apps return None so background video speaker isn't split.
        assert!(extract_media_source_scope(&yt_home).is_none());
        assert!(extract_media_source_scope(&github_tab).is_none());
        assert!(extract_media_source_scope(&hud).is_none());
        assert!(extract_media_source_scope(&orca).is_none());
    }

    #[test]
    fn replace_excerpt_handles_unicode_case_fold_byte_length_changes() {
        // `'İ'` (U+0130, 2 UTF-8 bytes) lowercases to `"i\u{307}"` (3 UTF-8 bytes),
        // which previously shifted ASCII match offsets and corrupted the replacement.
        assert_eq!(
            replace_excerpt_in_text("İstanbul hello world", "HELLO", "HI"),
            "İstanbul HI world"
        );
        assert_eq!(
            replace_excerpt_in_text("İstanbul is great", "i\u{307}stanbul", "Ankara"),
            "Ankara is great"
        );
    }

    #[test]
    fn extract_media_source_scope_recognizes_messenger_calls_and_multi_profile_chrome_without_matching_text_chat() {
        let messenger_url = ActiveWindowInfo {
            app_name: "Google Chrome".into(),
            window_title: "Messenger call - Google Chrome - Alex".into(),
            url: Some("https://www.messenger.com/groupcall/ROOM:123456/".into()),
            ..Default::default()
        };
        let messenger_title_only = ActiveWindowInfo {
            app_name: "Google Chrome".into(),
            window_title: "Messenger call - Google Chrome - Alex".into(),
            url: None,
            ..Default::default()
        };
        let messenger_chat = ActiveWindowInfo {
            app_name: "Google Chrome".into(),
            window_title: "Messenger - Google Chrome - Alex".into(),
            url: Some("https://www.messenger.com/t/987654321".into()),
            ..Default::default()
        };

        let url_scope = extract_media_source_scope(&messenger_url)
            .expect("Messenger groupcall URL must produce meeting scope");
        assert!(
            url_scope.key.starts_with("meeting:messenger.com:groupcall-"),
            "unexpected key: {}",
            url_scope.key
        );
        assert_eq!(url_scope.label.as_deref(), Some("Messenger call"));

        let title_scope = extract_media_source_scope(&messenger_title_only)
            .expect("Messenger call title fallback must produce meeting scope");
        assert_eq!(title_scope.key, "meeting:messenger:messenger-call");
        assert_eq!(title_scope.label.as_deref(), Some("Messenger call"));

        assert!(
            extract_media_source_scope(&messenger_chat).is_none(),
            "regular Messenger text chat must NOT be treated as a call"
        );
    }
}
