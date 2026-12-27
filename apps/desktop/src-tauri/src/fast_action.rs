//! Single-step fast visual clicking & desktop actions for Computer HUD.
//!
//! Resolution order:
//! 1. Tier 1: Native macOS AX tree (~20-50 ms, 0 MB RAM)
//! 2. Tier 2: ScreenCaptureKit + Apple Vision OCR spatial boxes (~80-150 ms, 0 MB RAM)
//! 3. Tier 3 (optional): Configured VLM coordinate grounding fallback for icon-only targets

use crate::*;
use perception::{
    encode_jpeg_base64, execute_click_at, execute_scroll_at, is_ambiguous_match,
    is_bare_ui_control_candidate, is_risky_action_target, parse_fast_action_command,
    parse_vlm_grounding_json, probe_strict_ax_bare_command, resolve_visual_target_local,
    FastActionCommand, FastActionTier, MouseButtonKind, ResolvedVisualTarget, ScreenRect,
    AUTO_EXECUTE_MIN_CONFIDENCE, AUTO_ROUTE_MIN_CONFIDENCE,
};
use shared_types::ActiveWindowInfo;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

const MAX_PENDING_FAST_ACTION_CLICKS: usize = 32;
const PENDING_FAST_ACTION_CLICK_TTL: Duration = Duration::from_secs(300);

#[derive(Debug, Clone)]
struct PendingFastActionClick {
    target_pid: Option<u32>,
    x: f64,
    y: f64,
    button: MouseButtonKind,
    click_count: u8,
    label: String,
    created_at: Instant,
}

fn pending_clicks_store() -> &'static parking_lot::Mutex<Vec<(String, PendingFastActionClick)>> {
    static STORE: OnceLock<parking_lot::Mutex<Vec<(String, PendingFastActionClick)>>> =
        OnceLock::new();
    STORE.get_or_init(|| parking_lot::Mutex::new(Vec::new()))
}

fn register_pending_click(card_id: &str, click: PendingFastActionClick) {
    let now = Instant::now();
    let mut guard = pending_clicks_store().lock();
    guard.retain(|(id, entry)| {
        id != card_id && now.duration_since(entry.created_at) <= PENDING_FAST_ACTION_CLICK_TTL
    });
    if guard.len() >= MAX_PENDING_FAST_ACTION_CLICKS {
        let excess = guard.len() + 1 - MAX_PENDING_FAST_ACTION_CLICKS;
        guard.drain(0..excess);
    }
    guard.push((card_id.to_string(), click));
}

fn take_pending_click(card_id: &str) -> Option<PendingFastActionClick> {
    let now = Instant::now();
    let mut guard = pending_clicks_store().lock();
    guard.retain(|(_, entry)| now.duration_since(entry.created_at) <= PENDING_FAST_ACTION_CLICK_TTL);
    let pos = guard.iter().position(|(id, _)| id == card_id)?;
    Some(guard.remove(pos).1)
}

fn active_target_window(state: &AppState) -> Option<ActiveWindowInfo> {
    if let Some(win) = state.focused_window.read().clone() {
        if !win.app_name.trim().is_empty() {
            return Some(win);
        }
    }
    let fallback = inspect_focused_window_basic();
    if !fallback.app_name.trim().is_empty() {
        Some(fallback)
    } else {
        None
    }
}

fn window_rect(win: &ActiveWindowInfo) -> Option<ScreenRect> {
    if win.width > 0 && win.height > 0 {
        Some(ScreenRect {
            x: f64::from(win.x),
            y: f64::from(win.y),
            width: f64::from(win.width),
            height: f64::from(win.height),
        })
    } else {
        None
    }
}

fn click_verb(button: MouseButtonKind, click_count: u8) -> (&'static str, &'static str) {
    match (button, click_count) {
        (MouseButtonKind::Right, _) => ("Right-click", "Right-clicked"),
        (MouseButtonKind::Left, 2..) => ("Double-click", "Double-clicked"),
        _ => ("Click", "Clicked"),
    }
}

async fn try_vlm_grounding_fallback(
    state: &AppState,
    target_query: &str,
    app_name: &str,
    jpeg_bytes: &[u8],
    display_bounds: ScreenRect,
) -> Option<ResolvedVisualTarget> {
    if perception::is_secure_event_input_enabled()
        || state.focused_window_redaction.read().is_some()
    {
        return None;
    }
    let settings = state.settings.read().clone();
    let api_key = state
        .secrets
        .get_for_provider(&settings.primary_model.provider);
    let requires_key = matches!(
        settings.primary_model.provider,
        shared_types::ProviderKind::OpenAi
            | shared_types::ProviderKind::Anthropic
            | shared_types::ProviderKind::Gemini
    );
    if requires_key && api_key.as_deref().map(str::trim).unwrap_or("").is_empty() {
        return None;
    }

    let b64 = encode_jpeg_base64(jpeg_bytes);
    let msg = VisionMessage {
        system_prompt: "You are a precise desktop UI visual grounder. Given a screenshot and a target UI element description, return ONLY a single JSON object with normalized top-left coordinates (0.0 to 1.0): {\"found\": true, \"x\": 0.5, \"y\": 0.5, \"label\": \"short element label\", \"confidence\": 0.9}. If the element is not clearly visible, return {\"found\": false}. No markdown prose.".to_string(),
        user_text: format!(
            "Target app: {app_name}\nLocate the center of this UI element so we can click it: \"{target_query}\""
        ),
        image_base64: Some(b64),
        image_mime: "image/jpeg".to_string(),
    };

    let reply = tokio::time::timeout(
        Duration::from_secs(7),
        complete_once(&settings.primary_model, api_key.as_deref(), &msg),
    )
    .await
    .ok()?
    .ok()?;

    parse_vlm_grounding_json(&reply, display_bounds)
}

/// Conservative automatic unified Ask/Act router.
///
/// Returns `true` when the prompt was confidently routed to a local Fast Action (or a safe
/// 1-click Preview card), or `false` to fall straight through to normal Ask without side effects.
pub(crate) async fn try_auto_route_fast_action(state: &AppState, raw_prompt: &str) -> bool {
    let trimmed = raw_prompt.trim();
    if trimmed.is_empty() {
        return false;
    }

    let explicit_slash = trimmed.starts_with('/');

    // Tier A & B: Explicit slash command ("/click ...", "/find ...", "/scroll ...") or
    // explicit imperative verb ("click Submit", "double click README.md", "scroll down").
    if let Some(cmd) = parse_fast_action_command(trimmed) {
        return handle_fast_action_prompt(
            state.clone(),
            cmd,
            trimmed.to_string(),
            !explicit_slash,
            explicit_slash,
        )
        .await;
    }

    // Tier C: Ultra-conservative bare control match (e.g. "toggle sidebar").
    // 0 ms cost for questions/prose; ~25 ms live AX-only exact-match check for 2-4 word labels.
    if !is_bare_ui_control_candidate(trimmed) {
        return false;
    }

    let win = active_target_window(state);
    let app_name = win
        .as_ref()
        .map(|w| w.app_name.clone())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Active App".to_string());
    let target_pid = win.as_ref().and_then(|w| w.pid);
    let win_bounds = win.as_ref().and_then(window_rect);
    let query = trimmed.to_string();

    let strict_hit = tokio::task::spawn_blocking(move || {
        probe_strict_ax_bare_command(&query, target_pid, win_bounds)
    })
    .await
    .ok()
    .flatten();

    let Some(matched) = strict_hit else {
        return false;
    };

    let hit = matched.target;
    let risky = is_risky_action_target(&hit.label);
    let ambiguous = matched.duplicate_count > 1;
    let should_auto_execute = !risky && !ambiguous;

    let started = Instant::now();
    let executed = if should_auto_execute {
        let cx = hit.center_x;
        let cy = hit.center_y;
        tokio::task::spawn_blocking(move || {
            execute_click_at(target_pid, cx, cy, MouseButtonKind::Left, 1)
        })
        .await
        .unwrap_or(false)
    } else {
        false
    };
    let elapsed_ms = matched.elapsed_ms + started.elapsed().as_millis() as u64;

    let role_suffix = hit
        .role
        .as_deref()
        .map(|r| format!(" (`{r}`)"))
        .unwrap_or_default();

    let (title, status, md) = if executed {
        (
            format!("Fast Action · Clicked \"{}\"", hit.label),
            HudCardStatus::Done,
            format!(
                "Clicked **\"{}\"**{role_suffix} in **{app_name}** at `({:.0}, {:.0})`.\n\nAuto-routed via **AX Tree** exact match (100% · {elapsed_ms} ms).",
                hit.label, hit.center_x, hit.center_y
            ),
        )
    } else if should_auto_execute {
        (
            format!("Fast Action · Click failed for \"{}\"", hit.label),
            HudCardStatus::Error,
            format!(
                "Matched **\"{}\"**{role_suffix} at `({:.0}, {:.0})` via **AX Tree**, but OS click injection failed. Verify **Accessibility** permission is enabled for {}.",
                hit.label, hit.center_x, hit.center_y, shared_types::brand::APP_NAME
            ),
        )
    } else {
        let reason = if risky {
            "Destructive or side-effect control — confirm before clicking"
        } else {
            "Multiple matching controls found — confirm before clicking"
        };
        (
            format!("Fast Action · Click \"{}\"?", hit.label),
            HudCardStatus::Info,
            format!(
                "{reason}: matched **\"{}\"**{role_suffix} in **{app_name}** at `({:.0}, {:.0})` via **AX Tree** (100% · {elapsed_ms} ms).",
                hit.label, hit.center_x, hit.center_y
            ),
        )
    };

    let mut card = HudCard::new(title, Some(app_name.clone()), md, "fast-action", status);
    card.actions.clear();
    card.metadata = serde_json::json!({
        "appName": app_name,
        "pid": target_pid,
        "fastAction": {
            "kind": "click",
            "query": trimmed,
            "label": hit.label,
            "role": hit.role,
            "tier": hit.tier,
            "confidence": hit.confidence,
            "x": hit.center_x,
            "y": hit.center_y,
            "targetPid": target_pid,
            "appName": app_name,
            "button": MouseButtonKind::Left,
            "clickCount": 1,
            "executed": executed,
            "dryRun": !should_auto_execute,
            "elapsedMs": elapsed_ms,
            "axCount": matched.ax_element_count,
            "ocrCount": 0,
        }
    });
    if !executed {
        register_pending_click(
            &card.id,
            PendingFastActionClick {
                target_pid,
                x: hit.center_x,
                y: hit.center_y,
                button: MouseButtonKind::Left,
                click_count: 1,
                label: hit.label.clone(),
                created_at: Instant::now(),
            },
        );
    }
    state.upsert_card(card);
    true
}

pub(crate) async fn handle_fast_action_prompt(
    state: AppState,
    cmd: FastActionCommand,
    raw_prompt: String,
    fallback_to_ask_on_miss: bool,
    allow_vlm_fallback: bool,
) -> bool {
    let started = Instant::now();
    let win = active_target_window(&state);
    let privacy = state.settings.read().privacy.clone();
    let privacy_block_reason = if perception::is_secure_event_input_enabled() {
        Some("Secure Event Input active (password or protected field)".to_string())
    } else if let Some(reason) = state.focused_window_redaction.read().clone() {
        Some(reason)
    } else {
        win.as_ref()
            .and_then(|w| context_engine::PrivacyGuard::check(w, &privacy))
    };
    if let Some(reason) = privacy_block_reason {
        let mut card = HudCard::new(
            "Fast Action · Paused for privacy",
            None,
            format!("UI scanning and click/scroll automation are blocked while a protected window is active: {reason}"),
            "fast-action",
            HudCardStatus::Info,
        );
        card.actions.clear();
        state.upsert_card(card);
        return true;
    }
    let app_name = win
        .as_ref()
        .map(|w| w.app_name.clone())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Active App".to_string());
    let target_pid = win.as_ref().and_then(|w| w.pid);
    let win_bounds = win.as_ref().and_then(window_rect);

    match cmd {
        FastActionCommand::Scroll {
            delta_lines,
            dry_run,
        } => {
            let (cx, cy) = win_bounds
                .map(ScreenRect::center)
                .unwrap_or((640.0, 420.0));
            let dir_label = if delta_lines < 0 { "down" } else { "up" };
            let lines_abs = delta_lines.abs();
            let executed = if dry_run {
                false
            } else {
                tokio::task::spawn_blocking(move || execute_scroll_at(target_pid, cx, cy, delta_lines))
                    .await
                    .unwrap_or(false)
            };
            let elapsed_ms = started.elapsed().as_millis() as u64;
            let title = if executed {
                format!("Fast Action · Scrolled {dir_label}")
            } else if dry_run {
                format!("Fast Action · Scroll {dir_label} (Dry Run)")
            } else {
                "Fast Action · Scroll failed".to_string()
            };
            let md = if executed {
                format!(
                    "Scrolled **{dir_label} {lines_abs} lines** in **{app_name}** at `({cx:.0}, {cy:.0})` ({elapsed_ms} ms)."
                )
            } else if dry_run {
                format!(
                    "Would scroll **{dir_label} {lines_abs} lines** in **{app_name}** at `({cx:.0}, {cy:.0})`."
                )
            } else {
                format!("Could not post scroll event — verify **Accessibility** permission is granted for {}.", shared_types::brand::APP_NAME)
            };
            let mut card = HudCard::new(
                title,
                Some(app_name.clone()),
                md,
                "fast-action",
                if executed || dry_run {
                    HudCardStatus::Done
                } else {
                    HudCardStatus::Error
                },
            );
            card.actions.clear();
            card.metadata = serde_json::json!({
                "appName": app_name,
                "pid": target_pid,
                "fastAction": {
                    "kind": "scroll",
                    "query": raw_prompt,
                    "label": format!("Scroll {dir_label} {lines_abs}"),
                    "tier": "ax",
                    "confidence": 1.0,
                    "x": cx,
                    "y": cy,
                    "targetPid": target_pid,
                    "appName": app_name,
                    "executed": executed,
                    "dryRun": dry_run,
                    "elapsedMs": elapsed_ms,
                }
            });
            state.upsert_card(card);
            true
        }
        FastActionCommand::Click {
            target,
            button,
            click_count,
            dry_run,
        } => {
            let target_for_scan = target.clone();
            let local_res = tokio::task::spawn_blocking(move || {
                resolve_visual_target_local(
                    &target_for_scan,
                    target_pid,
                    win_bounds,
                    allow_vlm_fallback,
                )
            })
            .await;

            let Ok(local_res) = local_res else {
                if fallback_to_ask_on_miss {
                    return false;
                }
                let mut card = HudCard::new(
                    "Fast Action · Scan failed",
                    Some(app_name),
                    "Visual target lookup failed unexpectedly.",
                    "fast-action",
                    HudCardStatus::Error,
                );
                card.actions.clear();
                state.upsert_card(card);
                return true;
            };

            let mut best = local_res.best.clone();
            let needs_vlm_fallback = allow_vlm_fallback
                && best
                    .as_ref()
                    .map(|b| b.confidence < AUTO_ROUTE_MIN_CONFIDENCE)
                    .unwrap_or(true);
            if needs_vlm_fallback {
                if let (Some(jpeg), Some(dbounds)) =
                    (local_res.captured_jpeg.as_deref(), local_res.display_bounds)
                {
                    if let Some(vlm_hit) =
                        try_vlm_grounding_fallback(&state, &target, &app_name, jpeg, dbounds).await
                    {
                        let better = best
                            .as_ref()
                            .map(|prev| vlm_hit.confidence > prev.confidence)
                            .unwrap_or(true);
                        if better {
                            best = Some(vlm_hit);
                        }
                    }
                }
            }

            // Conservative fallback: for non-slash natural language (e.g. "click handler bug"),
            // if no strong on-screen match exists, hand the prompt back to normal Ask.
            if fallback_to_ask_on_miss
                && best
                    .as_ref()
                    .map(|b| b.confidence < AUTO_ROUTE_MIN_CONFIDENCE)
                    .unwrap_or(true)
            {
                return false;
            }

            let elapsed_ms = started.elapsed().as_millis() as u64;
            let (verb_base, verb_past) = click_verb(button, click_count);

            let Some(hit) = best else {
                let mut card = HudCard::new(
                    format!("Fast Action · Not found: \"{target}\""),
                    Some(app_name.clone()),
                    format!(
                        "No confident UI match for **\"{target}\"** in **{app_name}** ({elapsed_ms} ms).\n\n- Scanned **{}** AX elements and **{}** Vision OCR text boxes.\n- Tip: try `/find <visible text>` to inspect exact matches, or configure a VLM in Settings for unlabeled icons.",
                        local_res.ax_element_count, local_res.ocr_box_count
                    ),
                    "fast-action",
                    HudCardStatus::Info,
                );
                card.actions.clear();
                card.metadata = serde_json::json!({
                    "appName": app_name,
                    "pid": target_pid,
                });
                state.upsert_card(card);
                return true;
            };

            let risky = is_risky_action_target(&hit.label);
            let ambiguous = is_ambiguous_match(&hit, &local_res.alternatives);
            // Never auto-click coordinates returned by a remote/local VLM (Tier 3):
            // a prompt-injected screenshot could hijack VLM coordinates onto destructive UI.
            // Deterministic local AX (Tier 1) and Vision OCR (Tier 2) keep fast auto-click.
            let is_vlm_hit = hit.tier == FastActionTier::Vlm;
            let should_auto_execute = !dry_run
                && !risky
                && !ambiguous
                && !is_vlm_hit
                && hit.confidence >= AUTO_EXECUTE_MIN_CONFIDENCE;
            let executed = if should_auto_execute {
                let cx = hit.center_x;
                let cy = hit.center_y;
                tokio::task::spawn_blocking(move || {
                    execute_click_at(target_pid, cx, cy, button, click_count)
                })
                .await
                .unwrap_or(false)
            } else {
                false
            };

            let conf_pct = (hit.confidence * 100.0).round() as i32;
            let tier_name = hit.tier.display_name();
            let role_suffix = hit
                .role
                .as_deref()
                .map(|r| format!(" (`{r}`)"))
                .unwrap_or_default();

            let (title, status, md) = if executed {
                (
                    format!("Fast Action · {verb_past} \"{}\"", hit.label),
                    HudCardStatus::Done,
                    format!(
                        "{verb_past} **\"{}\"**{role_suffix} in **{app_name}** at `({:.0}, {:.0})`.\n\nMatched via **{tier_name}** ({conf_pct}% confidence · {elapsed_ms} ms).",
                        hit.label, hit.center_x, hit.center_y
                    ),
                )
            } else if should_auto_execute && !executed {
                (
                    format!("Fast Action · Click failed for \"{}\"", hit.label),
                    HudCardStatus::Error,
                    format!(
                        "Found **\"{}\"**{role_suffix} at `({:.0}, {:.0})` via **{tier_name}**, but OS click injection failed. Verify **Accessibility** permission is enabled for {}.",
                        hit.label, hit.center_x, hit.center_y, shared_types::brand::APP_NAME
                    ),
                )
            } else {
                let reason = if dry_run {
                    "Dry-run preview"
                } else if is_vlm_hit {
                    "Vision-model coordinate match — confirm before clicking"
                } else if risky {
                    "Destructive or side-effect control — confirm before clicking"
                } else if ambiguous {
                    "Multiple similar targets found — confirm before clicking"
                } else {
                    "Borderline confidence — confirm before clicking"
                };
                let mut body = format!(
                    "{reason}: matched **\"{}\"**{role_suffix} in **{app_name}** at `({:.0}, {:.0})` via **{tier_name}** ({conf_pct}% · {elapsed_ms} ms).",
                    hit.label, hit.center_x, hit.center_y
                );
                if !local_res.alternatives.is_empty() {
                    let alt_list: Vec<String> = local_res
                        .alternatives
                        .iter()
                        .take(3)
                        .map(|a| {
                            format!(
                                "`{}` ({}% @ {:.0},{:.0})",
                                a.label,
                                (a.confidence * 100.0).round() as i32,
                                a.center_x,
                                a.center_y
                            )
                        })
                        .collect();
                    body.push_str(&format!("\n\nOther candidates: {}", alt_list.join(" · ")));
                }
                (
                    format!("Fast Action · {verb_base} \"{}\"?", hit.label),
                    HudCardStatus::Info,
                    body,
                )
            };

            let mut card = HudCard::new(title, Some(app_name.clone()), md, "fast-action", status);
            card.actions.clear();
            card.metadata = serde_json::json!({
                "appName": app_name,
                "pid": target_pid,
                "fastAction": {
                    "kind": "click",
                    "query": raw_prompt,
                    "label": hit.label,
                    "role": hit.role,
                    "tier": hit.tier,
                    "confidence": hit.confidence,
                    "x": hit.center_x,
                    "y": hit.center_y,
                    "targetPid": target_pid,
                    "appName": app_name,
                    "button": button,
                    "clickCount": click_count,
                    "executed": executed,
                    "dryRun": dry_run,
                    "elapsedMs": elapsed_ms,
                    "axCount": local_res.ax_element_count,
                    "ocrCount": local_res.ocr_box_count,
                }
            });
            if !executed {
                register_pending_click(
                    &card.id,
                    PendingFastActionClick {
                        target_pid,
                        x: hit.center_x,
                        y: hit.center_y,
                        button,
                        click_count: click_count.clamp(1, 2),
                        label: hit.label.clone(),
                        created_at: Instant::now(),
                    },
                );
            }
            state.upsert_card(card);
            true
        }
    }
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_fast_action_click(
    state: State<'_, AppState>,
    card_id: String,
    _target_pid: Option<u32>,
    _x: f64,
    _y: f64,
    _button: Option<String>,
    _click_count: Option<u8>,
    _label: Option<String>,
) -> Result<bool, String> {
    if perception::is_secure_event_input_enabled()
        || state.focused_window_redaction.read().is_some()
    {
        return Err("Fast Action click blocked while a protected window or password field is active.".to_string());
    }
    let pending = take_pending_click(&card_id).ok_or_else(|| {
        "No pending Fast Action click target found for this card (expired or already executed)."
            .to_string()
    })?;
    let target_pid = pending.target_pid;
    let x = pending.x;
    let y = pending.y;
    let btn = pending.button;
    let count = pending.click_count.clamp(1, 2);
    let ok = tokio::task::spawn_blocking(move || execute_click_at(target_pid, x, y, btn, count))
        .await
        .map_err(|e| format!("click task failed: {e}"))?;

    if ok {
        let (_, verb_past) = click_verb(btn, count);
        let updated = {
            let mut cards = state.cards.write();
            if let Some(card) = cards.iter_mut().find(|c| c.id == card_id) {
                let display_label = if !pending.label.trim().is_empty() {
                    pending.label.clone()
                } else {
                    card.metadata
                        .get("fastAction")
                        .and_then(|fa| fa.get("label"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("target")
                        .to_string()
                };
                card.title = format!("Fast Action · {verb_past} \"{display_label}\"");
                card.status = HudCardStatus::Done;
                card.updated_at = Utc::now();
                if let Some(fa) = card
                    .metadata
                    .get_mut("fastAction")
                    .and_then(|v| v.as_object_mut())
                {
                    fa.insert("executed".to_string(), serde_json::Value::Bool(true));
                }
                Some(card.clone())
            } else {
                None
            }
        };
        if let Some(card) = updated {
            let _ = state.events_tx.send(HudEvent::CardUpserted(Box::new(card)));
        }
    }

    Ok(ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_fast_action_click_is_server_bound_and_single_use() {
        let id = format!("test-card-{}", uuid::Uuid::new_v4());
        assert!(take_pending_click(&id).is_none());

        register_pending_click(
            &id,
            PendingFastActionClick {
                target_pid: Some(4242),
                x: 320.5,
                y: 180.0,
                button: MouseButtonKind::Left,
                click_count: 1,
                label: "Submit".to_string(),
                created_at: Instant::now(),
            },
        );
        let taken = take_pending_click(&id).expect("expected registered pending click");
        assert_eq!(taken.target_pid, Some(4242));
        assert_eq!(taken.x, 320.5);
        assert_eq!(taken.y, 180.0);
        assert_eq!(taken.label, "Submit");
        // Single-use: cannot replay the same card_id
        assert!(take_pending_click(&id).is_none());
    }
}
