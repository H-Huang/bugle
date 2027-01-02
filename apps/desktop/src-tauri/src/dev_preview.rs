//! Dev-only 1-click visual preview triggers for Settings → Developer.
//!
//! Lets developers visually inspect live HUD cards, Smart Turn countdown rings,
//! Dictation Style comparisons, Attention Queue items, Anchor Pill popovers, and
//! 2-speaker Call/Record Mode transcripts on demand — strictly disabled in release
//! builds and never persisting to `memory.db`, `dev-recorder`, or `settings.json`.

use chrono::{Duration, Utc};
use shared_types::{
    AttentionFocusTarget, AttentionItem, AttentionPriority, HudActionKind, HudActionStyle, HudCard,
    HudCardAction, HudCardStatus, HudEvent, TranscriptSegment, TranscriptSource, TranscriptSpeaker,
};
use tauri::{AppHandle, State};
use uuid::Uuid;

use crate::AppState;

pub const DEV_PREVIEW_CARD_PREFIX: &str = "dev-preview-";
pub const DEV_PREVIEW_ATTENTION_PREFIX: &str = "dev-preview:";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevPreviewScenario {
    DictationSmartTurn,
    DictationStylesCompare,
    AttentionQueue,
    AnchorPill,
    CallTranscript,
    AskHudCard,
}

impl DevPreviewScenario {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "dictation_smart_turn" | "dictationsmartturn" | "smart_turn" => {
                Ok(Self::DictationSmartTurn)
            }
            "dictation_styles_compare" | "dictationstylescompare" | "styles" => {
                Ok(Self::DictationStylesCompare)
            }
            "attention_queue" | "attentionqueue" | "attention" => Ok(Self::AttentionQueue),
            "anchor_pill" | "anchorpill" | "anchor" => Ok(Self::AnchorPill),
            "call_transcript" | "calltranscript" | "call" => Ok(Self::CallTranscript),
            "ask_hud_card" | "askhudcard" | "ask" => Ok(Self::AskHudCard),
            other => Err(format!("unknown dev preview scenario `{other}`")),
        }
    }
}

pub(crate) fn build_styles_compare_markdown(
    remove_filler_words: bool,
    custom_vocabulary: &[String],
) -> String {
    let sample_chat = "Um, sounds good.";
    let sample_doc =
        "First check the logs. Second run the tests. New paragraph looks good to ship.";
    let sample_code = "Open cargo dot toml and main dot rs and check dot env.";

    let base = dictation_core::DictationTextPipeline::with_adaptive_vocabulary(
        remove_filler_words,
        custom_vocabulary,
        &[],
        &[],
        &[],
    );
    let off_code = base
        .clone()
        .with_style(dictation_core::DictationStyle::Standard)
        .apply_final(sample_code);
    let casual_chat = base
        .clone()
        .with_style(dictation_core::DictationStyle::Casual)
        .apply_final(sample_chat);
    let structured_doc = base
        .clone()
        .with_style(dictation_core::DictationStyle::Structured)
        .apply_final(sample_doc);
    let code_literal = base
        .with_style(dictation_core::DictationStyle::CodeLiteral)
        .apply_final(sample_code);

    format!(
        "Live preview of Bugle's deterministic 0 ms dictation styles:\n\n\
        - **Off (Pure):** `{off_code}`\n\
        - **Casual (Slack / Messages):** `{casual_chat}`\n\
        - **Code-Literal (Orca / IDEs):** `{code_literal}`\n\
        - **Structured (Mail / Docs):**\n\n{structured_doc}"
    )
}

#[tauri::command]
pub async fn trigger_dev_preview(
    app: AppHandle,
    state: State<'_, AppState>,
    scenario: String,
) -> Result<String, String> {
    if !cfg!(debug_assertions) {
        return Err("Visual preview triggers are only available in dev builds.".to_string());
    }
    let parsed = DevPreviewScenario::parse(&scenario)?;
    let st = state.inner().clone();

    match parsed {
        DevPreviewScenario::DictationSmartTurn => {
            let card_id = format!("{DEV_PREVIEW_CARD_PREFIX}dictation");
            let now = Utc::now();
            let now_ms = now.timestamp_millis();
            let total_ms: u64 = 2800;
            let mut card = HudCard::new(
                "Dictating · Orca (Preview)",
                Some("Code-Literal · Smart Turn countdown".to_string()),
                "Open Cargo.toml and bump the workspace version.",
                "live-dictation",
                HudCardStatus::Streaming,
            );
            card.id = card_id.clone();
            card.metadata = serde_json::json!({
                "devPreview": true,
                "autoSendTotalMs": total_ms,
                "autoSendStartedAtMs": now_ms,
                "targetApp": "Orca",
            });
            st.upsert_card(card);

            let st_done = st.clone();
            let card_id_done = card_id.clone();
            tokio::spawn(async move {
                tokio::time::sleep(std::time::Duration::from_millis(total_ms)).await;
                st_done.finish_card_with_details(
                    &card_id_done,
                    HudCardStatus::Done,
                    Some("Open Cargo.toml and bump the workspace version.".to_string()),
                    Some("✓ Sent to Orca on switch (Preview)".to_string()),
                    Some(serde_json::json!({
                        "devPreview": true,
                        "targetApp": "Orca",
                    })),
                    true,
                );
            });
            Ok("Triggered live Dictation + Smart Turn countdown preview.".to_string())
        }

        DevPreviewScenario::DictationStylesCompare => {
            let (remove_fillers, custom_vocab) = {
                let s = st.settings.read();
                (s.stt.remove_filler_words, s.stt.custom_vocabulary.clone())
            };
            let md = build_styles_compare_markdown(remove_fillers, &custom_vocab);
            let mut card = HudCard::new(
                "Dictation Style Presets (Preview)",
                Some("Off · Casual · Structured · Code-Literal".to_string()),
                md,
                "ask",
                HudCardStatus::Done,
            );
            card.id = format!("{DEV_PREVIEW_CARD_PREFIX}styles");
            card.metadata = serde_json::json!({ "devPreview": true });
            st.upsert_card(card);
            Ok("Posted Dictation Style Presets comparison card.".to_string())
        }

        DevPreviewScenario::AttentionQueue => {
            let now = Utc::now();
            let expires = Some(now + Duration::minutes(15));
            let items = [
                AttentionItem {
                    id: Uuid::new_v4().to_string(),
                    dedupe_key: format!("{DEV_PREVIEW_ATTENTION_PREFIX}orca-approval"),
                    source_id: "dev-preview".to_string(),
                    source_label: "Orca".to_string(),
                    priority: AttentionPriority::Blocked,
                    reason: "approval".to_string(),
                    title: "Approval needed · acme-web / ENG-335".to_string(),
                    subtitle: Some("Orca · Preview".to_string()),
                    preview: "Approve running `cargo test --workspace` before committing?".to_string(),
                    focus_target: AttentionFocusTarget::FocusWindow {
                        app_name: "Orca".to_string(),
                        pid: None,
                        window_title_contains: Some("acme-web".to_string()),
                    },
                    auto_resolve: None,
                    snoozed_until: None,
                    created_at: now,
                    updated_at: now,
                    expires_at: expires,
                },
                AttentionItem {
                    id: Uuid::new_v4().to_string(),
                    dedupe_key: format!("{DEV_PREVIEW_ATTENTION_PREFIX}claude-question"),
                    source_id: "dev-preview".to_string(),
                    source_label: "Claude".to_string(),
                    priority: AttentionPriority::Urgent,
                    reason: "question".to_string(),
                    title: "Follow-up question · release-notes".to_string(),
                    subtitle: Some("Claude · Preview".to_string()),
                    preview: "Should we keep the legacy JSON field alias for v0.9 clients?"
                        .to_string(),
                    focus_target: AttentionFocusTarget::FocusWindow {
                        app_name: "Claude".to_string(),
                        pid: None,
                        window_title_contains: None,
                    },
                    auto_resolve: None,
                    snoozed_until: None,
                    created_at: now,
                    updated_at: now,
                    expires_at: expires,
                },
            ];
            {
                let mut q = st.attention_queue.write();
                for item in items {
                    q.upsert(item, now);
                }
            }
            crate::attention::emit_attention_snapshot_with_auto_advance(&st, None, false, None);
            Ok("Added 2 preview items to the Attention Queue.".to_string())
        }

        DevPreviewScenario::AnchorPill => {
            crate::anchor_pill::show_dev_preview_anchor_pill(&st, &app);
            Ok("Opened preview Anchor Pill popover beside the HUD.".to_string())
        }

        DevPreviewScenario::CallTranscript => {
            let mut remote = TranscriptSegment::new(
                TranscriptSpeaker::System,
                TranscriptSource::SystemAudio,
                "Alex: Should we ship the per-app style presets with Auto as the default?",
            );
            remote.id = Uuid::from_u128(0xde00_0000_0000_4000_8000_0000_0000_0001);
            remote.speaker_id = Some("dev_spk_1".to_string());
            remote.speaker_label = Some("Alex Rivera".to_string());
            remote.speaker_color = Some(0);

            let mut local = TranscriptSegment::new(
                TranscriptSpeaker::User,
                TranscriptSource::Vad,
                "Yes — Auto by default, plus an Off option for pure dictation and a live playground.",
            );
            local.id = Uuid::from_u128(0xde00_0000_0000_4000_8000_0000_0000_0002);
            local.speaker_id = Some("you".to_string());
            local.speaker_label = Some("You".to_string());

            let _ = st.events_tx.send(HudEvent::VoiceTranscribed(remote));
            let _ = st.events_tx.send(HudEvent::VoiceTranscribed(local));
            let _ = st.events_tx.send(HudEvent::CallTranscriptInterim {
                speaker: TranscriptSpeaker::System,
                text: "Sounds great, let's verify the latency numbers before tagging…".to_string(),
                latency_ms: Some(98),
            });

            let st_clear = st.clone();
            tokio::spawn(async move {
                tokio::time::sleep(std::time::Duration::from_millis(2400)).await;
                let _ = st_clear.events_tx.send(HudEvent::CallTranscriptInterim {
                    speaker: TranscriptSpeaker::System,
                    text: String::new(),
                    latency_ms: None,
                });
            });
            Ok("Emitted 2-speaker Call/Record transcript preview.".to_string())
        }

        DevPreviewScenario::AskHudCard => {
            let card_id = format!("{DEV_PREVIEW_CARD_PREFIX}ask");
            let mut card = HudCard::new(
                "Ask HUD · Streaming Answer (Preview)",
                Some("Acme Web · Code review".to_string()),
                "",
                "ask",
                HudCardStatus::Streaming,
            );
            card.id = card_id.clone();
            card.actions = vec![
                HudCardAction {
                    id: "copy".to_string(),
                    label: "Copy".to_string(),
                    style: HudActionStyle::Primary,
                    kind: HudActionKind::Copy,
                    payload: None,
                },
                HudCardAction {
                    id: "dismiss".to_string(),
                    label: "Dismiss".to_string(),
                    style: HudActionStyle::Secondary,
                    kind: HudActionKind::Dismiss,
                    payload: None,
                },
            ];
            card.metadata = serde_json::json!({ "devPreview": true });
            st.upsert_card(card);

            let chunks = [
                "### Summary\n",
                "- Per-app style resolution runs in **<1 ms** offline via `resolve_dictation_style_preset`.\n",
                "- Choosing **Off** bypasses all style rewrites for pure dictation.\n\n",
                "```rust\nlet style = resolve_dictation_style_preset(&win, &routing, hint);\nassert_eq!(style, DictationStylePreset::CodeLiteral);\n```",
            ];
            let st_stream = st.clone();
            let id_stream = card_id.clone();
            tokio::spawn(async move {
                for chunk in chunks {
                    tokio::time::sleep(std::time::Duration::from_millis(160)).await;
                    st_stream.append_card_delta(&id_stream, chunk);
                }
                st_stream.finish_card(&id_stream, HudCardStatus::Done, None);
            });
            Ok("Streamed Ask HUD preview answer card.".to_string())
        }
    }
}

pub(crate) fn clear_dev_preview_items_in_state(state: &AppState) -> usize {
    let mut removed = 0usize;

    let preview_card_ids: Vec<String> = {
        let mut guard = state.cards.write();
        let ids: Vec<String> = guard
            .iter()
            .filter(|c| c.id.starts_with(DEV_PREVIEW_CARD_PREFIX))
            .map(|c| c.id.clone())
            .collect();
        guard.retain(|c| !c.id.starts_with(DEV_PREVIEW_CARD_PREFIX));
        ids
    };
    removed += preview_card_ids.len();
    for card_id in preview_card_ids {
        let _ = state.events_tx.send(HudEvent::CardDismissed { card_id });
    }

    let removed_attention = {
        let mut q = state.attention_queue.write();
        q.remove_matching_with_action(
            |i| i.dedupe_key.starts_with(DEV_PREVIEW_ATTENTION_PREFIX),
            "dismissed",
            None,
        )
    };
    if removed_attention > 0 {
        removed += removed_attention;
        crate::attention::emit_attention_snapshot_with_auto_advance(state, None, false, None);
    }

    removed
}

#[tauri::command]
pub async fn clear_dev_previews(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<usize, String> {
    if !cfg!(debug_assertions) {
        return Err("Visual preview triggers are only available in dev builds.".to_string());
    }
    let mut removed = clear_dev_preview_items_in_state(state.inner());
    if crate::anchor_pill::hide_dev_preview_anchor_pill(state.inner(), &app) {
        removed += 1;
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_dev_preview_scenarios_and_rejects_unknown() {
        assert_eq!(
            DevPreviewScenario::parse("dictation_smart_turn").unwrap(),
            DevPreviewScenario::DictationSmartTurn
        );
        assert_eq!(
            DevPreviewScenario::parse("dictation_styles_compare").unwrap(),
            DevPreviewScenario::DictationStylesCompare
        );
        assert_eq!(
            DevPreviewScenario::parse("attention_queue").unwrap(),
            DevPreviewScenario::AttentionQueue
        );
        assert_eq!(
            DevPreviewScenario::parse("anchor_pill").unwrap(),
            DevPreviewScenario::AnchorPill
        );
        assert_eq!(
            DevPreviewScenario::parse("call_transcript").unwrap(),
            DevPreviewScenario::CallTranscript
        );
        assert_eq!(
            DevPreviewScenario::parse("ask_hud_card").unwrap(),
            DevPreviewScenario::AskHudCard
        );
        assert!(DevPreviewScenario::parse("nonexistent").is_err());
    }

    #[test]
    fn styles_compare_markdown_renders_all_four_presets_distinctly() {
        let md = build_styles_compare_markdown(true, &[]);
        assert!(md.contains("**Off (Pure):** `Open cargo dot toml and main dot rs and check dot env.`"));
        assert!(md.contains("**Casual (Slack / Messages):** `Sounds good`"));
        assert!(md.contains("**Code-Literal (Orca / IDEs):** `Open Cargo.toml and main.rs and check .env.`"));
        assert!(md.contains("1. Check the logs."));
        assert!(md.contains("2. Run the tests."));
    }
}
