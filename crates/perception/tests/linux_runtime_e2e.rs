//! Real Linux runtime integration tests (X11 `MIT-SCREEN-SAVER`, `xdotool`, `xclip` primary
//! selection & clipboard, `check_permissions` diagnostics, and AT-SPI2 / PID guards).
//!
//! Run on Linux (or from macOS via `./scripts/test-linux-docker.sh e2e`) inside `xvfb-run` +
//! `dbus-run-session`. Compiled as a no-op on non-Linux hosts so macOS/Windows stay unaffected.

#![cfg(target_os = "linux")]

use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Duration;

fn has_display() -> bool {
    std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty())
}

fn command_exists(bin: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path_var).any(|dir| dir.join(bin).is_file())
}

/// Spawns `xclip` to own the given X11 selection (`"primary"` or `"clipboard"`).
/// `xclip` forks into the background to serve selection requests until another owner replaces it.
fn set_x11_selection(selection: &str, text: &str) -> bool {
    if !command_exists("xclip") {
        return false;
    }
    let Ok(mut child) = Command::new("xclip")
        .args(["-i", "-selection", selection])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    if let Some(mut stdin) = child.stdin.take() {
        if stdin.write_all(text.as_bytes()).is_err() {
            let _ = child.kill();
            let _ = child.wait();
            return false;
        }
        drop(stdin);
    }
    child.wait().map(|s| s.success()).unwrap_or(false)
}

fn read_x11_selection(selection: &str) -> Option<String> {
    if !command_exists("xclip") {
        return None;
    }
    let out = Command::new("xclip")
        .args(["-o", "-selection", selection])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn linux_check_permissions_reports_real_session_and_tools() {
    let perms = perception::check_permissions();
    assert_eq!(perms.platform, "linux");
    let details = perms
        .details
        .as_deref()
        .expect("Linux check_permissions must populate diagnostic details");

    assert!(
        details.contains("X11") || details.contains("Wayland"),
        "expected session type in details, got: {details}"
    );
    assert!(
        details.contains("AT-SPI2:"),
        "expected AT-SPI2 status in details, got: {details}"
    );

    if command_exists("xdotool") && std::env::var_os("WAYLAND_DISPLAY").is_none() {
        assert!(
            perms.accessibility,
            "accessibility should be true when xdotool is installed on X11 (details: {details})"
        );
        assert!(details.contains("typing: xdotool"), "got: {details}");
    }
}

#[test]
fn linux_x11_idle_time_queries_screensaver_and_resets_on_synthetic_input() {
    if !has_display() {
        eprintln!("skipping X11 idle test: DISPLAY is not set");
        return;
    }

    let first = perception::seconds_since_last_user_input()
        .expect("MIT-SCREEN-SAVER idle query must succeed under Xvfb/X11");
    assert!(
        first.is_finite() && first >= 0.0,
        "expected finite non-negative idle seconds, got {first}"
    );

    if command_exists("xdotool") {
        // Wait briefly so idle grows, then synthesize a harmless Shift key event via X11.
        std::thread::sleep(Duration::from_millis(250));
        let ok = Command::new("xdotool")
            .args(["key", "Shift_L"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        assert!(ok, "xdotool key Shift_L failed under Xvfb");

        let after = perception::seconds_since_last_user_input()
            .expect("idle query after xdotool must succeed");
        assert!(
            after < 0.25,
            "expected X11 idle timer to reset near 0s after input, got {after:.3}s"
        );
    }
}

#[test]
fn linux_primary_selection_highlight_to_ask_roundtrip_and_bounds() {
    if !has_display() || !command_exists("xclip") {
        eprintln!("skipping primary selection test: DISPLAY or xclip unavailable");
        return;
    }

    // Use a synthetic external PID (not 0 and not our own PID).
    let external_pid = std::process::id().saturating_add(1000);

    // 1. Valid selection -> trimmed text returned.
    assert!(set_x11_selection("primary", "  Rust lifetime elision  \n"));
    let sel = perception::inspect_selected_text(external_pid)
        .expect("expected inspect_selected_text to read X11 primary selection");
    assert_eq!(sel.text, "Rust lifetime elision");

    // 2. Self-PID and PID 0 are always ignored.
    assert!(perception::inspect_selected_text(0).is_none());
    assert!(perception::inspect_selected_text(std::process::id()).is_none());

    // 3. Too short (<2 chars) -> rejected cleanly.
    assert!(set_x11_selection("primary", "a"));
    assert!(perception::inspect_selected_text(external_pid).is_none());

    // 4. Too long (>420 chars) -> rejected cleanly.
    let too_long = "z".repeat(450);
    assert!(set_x11_selection("primary", &too_long));
    assert!(perception::inspect_selected_text(external_pid).is_none());
}

#[test]
fn linux_clipboard_copy_roundtrips_utf8_text() {
    if !has_display() || !command_exists("xclip") {
        eprintln!("skipping clipboard roundtrip test: DISPLAY or xclip unavailable");
        return;
    }

    let payload = "Computer HUD Linux UTF-8 check — café ✓";
    assert!(
        perception::copy_text_to_clipboard_native(payload),
        "copy_text_to_clipboard_native should succeed under Xvfb with xclip/arboard"
    );
    let read_back = read_x11_selection("clipboard")
        .expect("expected xclip to read clipboard after copy_text_to_clipboard_native");
    assert_eq!(read_back, payload);
}

#[test]
fn linux_pid_guards_and_nonexistent_window_actions_fail_safely() {
    // Self PID and PID 0 must never be reported as editable or activated.
    assert_eq!(perception::inspect_focused_element_editable(0), None);
    assert_eq!(
        perception::inspect_focused_element_editable(std::process::id()),
        None
    );
    assert!(!perception::activate_app_by_pid(None));
    assert!(!perception::activate_app_by_pid(Some(0)));
    assert!(!perception::activate_app_by_pid(Some(std::process::id())));

    // Nonexistent PID must cleanly return false for background submit without panicking.
    assert!(!perception::press_submit_key_in_app(
        Some(u32::MAX - 1),
        false,
        true
    ));
}
