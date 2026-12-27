//! Linux Accessibility (AT-SPI2 over D-Bus), X11/Wayland user-idle detection, and
//! primary-selection inspection.
//!
//! Pure classification & parsing helpers compile and run unit tests on all platforms so macOS
//! CI also protects Linux behavior from regressions; live D-Bus / X11 / CLI calls are gated
//! strictly behind `#[cfg(target_os = "linux")]`.

/// Official AT-SPI2 `AtspiStateType` bit positions (`atspi/atspi-constants.h`).
pub const ATSPI_STATE_ACTIVE: u32 = 1;
pub const ATSPI_STATE_EDITABLE: u32 = 7;
pub const ATSPI_STATE_FOCUSED: u32 = 12;
pub const ATSPI_STATE_READ_ONLY: u32 = 41;

/// Official AT-SPI2 `AtspiRole` numeric identifiers (`atspi/atspi-constants.h`).
pub const ATSPI_ROLE_PASSWORD_TEXT: u32 = 40;
pub const ATSPI_ROLE_TERMINAL: u32 = 60;
pub const ATSPI_ROLE_TEXT: u32 = 61;
pub const ATSPI_ROLE_ENTRY: u32 = 79;

/// Returns whether bit `state_bit` is set in an AT-SPI2 `GetState()` bitfield (`Vec<u32>`).
pub fn atspi_has_state(states: &[u32], state_bit: u32) -> bool {
    let word = (state_bit / 32) as usize;
    let bit = state_bit % 32;
    states
        .get(word)
        .is_some_and(|w| (*w & (1u32 << bit)) != 0)
}

/// Classifies an AT-SPI2 focused accessible `(role, states)` into whether it safely accepts
/// live voice typing. Matches macOS `hud_ax_element_editable_state` semantics:
/// - Always `false` for password fields (`ATSPI_ROLE_PASSWORD_TEXT`) and read-only controls.
/// - `true` for any element with `ATSPI_STATE_EDITABLE`, or `ATSPI_ROLE_TERMINAL` (Linux
///   terminals frequently omit `ATSPI_STATE_EDITABLE` while accepting direct keyboard input).
pub fn classify_atspi_editable(role: u32, states: &[u32]) -> bool {
    if role == ATSPI_ROLE_PASSWORD_TEXT {
        return false;
    }
    if atspi_has_state(states, ATSPI_STATE_READ_ONLY) {
        return false;
    }
    if atspi_has_state(states, ATSPI_STATE_EDITABLE) {
        return true;
    }
    role == ATSPI_ROLE_TERMINAL
}

/// Pure terminal-process detector used as a safe fallback on Linux when a pure terminal emulator
/// (e.g. `alacritty`, `kitty`, `ghostty`, `foot`) does not publish an AT-SPI2 accessibility tree.
/// Non-terminal apps (browsers, document viewers, password managers) are NEVER matched here.
pub fn is_known_linux_terminal_comm(comm: &str) -> bool {
    let low = comm.trim().to_ascii_lowercase();
    matches!(
        low.as_str(),
        "alacritty"
            | "kitty"
            | "ghostty"
            | "wezterm"
            | "wezterm-gui"
            | "foot"
            | "footclient"
            | "konsole"
            | "gnome-terminal"
            | "gnome-terminal-"
            | "kgx"
            | "tilix"
            | "terminator"
            | "xfce4-terminal"
            | "mate-terminal"
            | "lxterminal"
            | "qterminal"
            | "rio"
            | "warp-terminal"
            | "xterm"
            | "urxvt"
            | "st"
    )
}

/// Trims and validates a primary-selection string identically to macOS `inspect_selected_text`.
pub fn normalize_selected_text(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.len() < 2 || trimmed.len() > 420 {
        return None;
    }
    Some(trimmed.to_string())
}

/// Formats a concise, actionable Linux runtime diagnostic string for Settings / `PermissionStatus`.
pub fn format_linux_diagnostics(
    is_wayland: bool,
    input_tool: Option<&str>,
    clipboard_tool: Option<&str>,
    atspi_available: bool,
) -> String {
    let session = if is_wayland { "Wayland" } else { "X11" };
    let input_part = match input_tool {
        Some(tool) => format!("typing: {tool}"),
        None if is_wayland => "typing: missing (install wtype or ydotool)".to_string(),
        None => "typing: missing (install xdotool or ydotool)".to_string(),
    };
    let clip_part = match clipboard_tool {
        Some(tool) => format!("clipboard: {tool}"),
        None if is_wayland => "clipboard: arboard (optional: wl-clipboard)".to_string(),
        None => "clipboard: arboard (optional: xclip)".to_string(),
    };
    let a11y_part = if atspi_available {
        "AT-SPI2: ready"
    } else {
        "AT-SPI2: unavailable (enable desktop accessibility for Always-On input focus)"
    };
    format!("{session} · {input_part} · {clip_part} · {a11y_part}")
}

#[cfg(target_os = "linux")]
mod runtime {
    use super::*;
    use crate::window::SelectedTextInfo;
    use parking_lot::Mutex;
    use std::collections::{HashMap, VecDeque};
    use std::io::Read;
    use std::process::{Command, Stdio};
    use std::sync::OnceLock;
    use std::time::{Duration, Instant};

    #[derive(Debug, Clone)]
    struct CachedFocus {
        pid: u32,
        editable: bool,
        updated_at: Instant,
    }

    #[derive(Debug, Clone)]
    struct CachedBusAddr {
        addr: Option<String>,
        fetched_at: Instant,
    }

    static FOCUS_CACHE: OnceLock<Mutex<Option<CachedFocus>>> = OnceLock::new();
    static WATCHER_STARTED: OnceLock<()> = OnceLock::new();
    static ATSPI_BUS_ADDR: OnceLock<Mutex<Option<CachedBusAddr>>> = OnceLock::new();

    fn focus_cache() -> &'static Mutex<Option<CachedFocus>> {
        FOCUS_CACHE.get_or_init(|| Mutex::new(None))
    }

    fn resolve_atspi_bus_address() -> Option<String> {
        if let Ok(env_addr) = std::env::var("AT_SPI_BUS_ADDRESS") {
            let trimmed = env_addr.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        let cache = ATSPI_BUS_ADDR.get_or_init(|| Mutex::new(None));
        {
            let guard = cache.lock();
            if let Some(ref entry) = *guard {
                let ttl = if entry.addr.is_some() {
                    Duration::from_secs(60)
                } else {
                    Duration::from_secs(15)
                };
                if entry.fetched_at.elapsed() < ttl {
                    return entry.addr.clone();
                }
            }
        }
        let fetched = (|| -> Option<String> {
            let session = zbus::blocking::Connection::session().ok()?;
            let reply = session
                .call_method(
                    Some("org.a11y.Bus"),
                    "/org/a11y/bus",
                    Some("org.a11y.Bus"),
                    "GetAddress",
                    &(),
                )
                .ok()?;
            let addr: String = reply.body().deserialize().ok()?;
            let trimmed = addr.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        })();
        *cache.lock() = Some(CachedBusAddr {
            addr: fetched.clone(),
            fetched_at: Instant::now(),
        });
        fetched
    }

    fn connect_atspi_bus() -> Option<zbus::blocking::Connection> {
        let addr = resolve_atspi_bus_address()?;
        zbus::blocking::connection::Builder::address(addr.as_str())
            .ok()?
            .build()
            .ok()
    }

    pub fn is_atspi_available() -> bool {
        resolve_atspi_bus_address().is_some()
    }

    fn bus_name_pid(conn: &zbus::blocking::Connection, bus_name: &str) -> Option<u32> {
        let reply = conn
            .call_method(
                Some("org.freedesktop.DBus"),
                "/org/freedesktop/DBus",
                Some("org.freedesktop.DBus"),
                "GetConnectionUnixProcessID",
                &(bus_name,),
            )
            .ok()?;
        reply.body().deserialize::<u32>().ok()
    }

    fn query_accessible_role_and_states(
        conn: &zbus::blocking::Connection,
        bus_name: &str,
        obj_path: &str,
    ) -> Option<(u32, Vec<u32>)> {
        let role_reply = conn
            .call_method(
                Some(bus_name),
                obj_path,
                Some("org.a11y.atspi.Accessible"),
                "GetRole",
                &(),
            )
            .ok()?;
        let role: u32 = role_reply.body().deserialize().ok()?;

        let state_reply = conn
            .call_method(
                Some(bus_name),
                obj_path,
                Some("org.a11y.atspi.Accessible"),
                "GetState",
                &(),
            )
            .ok()?;
        let states: Vec<u32> = state_reply.body().deserialize().ok()?;
        Some((role, states))
    }

    fn parse_state_changed_focused(msg: &zbus::Message) -> Option<bool> {
        let body = msg.body();
        // Standard AT-SPI2 signature: `siiva{sv}`
        if let Ok((kind, detail1, _detail2, _any, _props)) = body.deserialize::<(
            String,
            i32,
            i32,
            zbus::zvariant::OwnedValue,
            HashMap<String, zbus::zvariant::OwnedValue>,
        )>() {
            if kind == "focused" {
                return Some(detail1 != 0);
            }
            return None;
        }
        // Legacy/Qt AT-SPI2 bridge signature: `siiv(so)`
        if let Ok((kind, detail1, _detail2, _any, _app)) = body.deserialize::<(
            String,
            i32,
            i32,
            zbus::zvariant::OwnedValue,
            (String, zbus::zvariant::OwnedObjectPath),
        )>() {
            if kind == "focused" {
                return Some(detail1 != 0);
            }
        }
        None
    }

    fn ensure_focus_watcher_started() {
        WATCHER_STARTED.get_or_init(|| {
            let _ = std::thread::Builder::new()
                .name("linux-atspi-focus".to_string())
                .spawn(|| {
                    let Some(conn) = connect_atspi_bus() else {
                        return;
                    };
                    // Ask the AT-SPI2 registry to forward focus state-change events.
                    let _ = conn.call_method(
                        Some("org.a11y.atspi.Registry"),
                        "/org/a11y/atspi/registry",
                        Some("org.a11y.atspi.Registry"),
                        "RegisterEvent",
                        &("object:state-changed:focused",),
                    );
                    let Ok(rule) = zbus::MatchRule::builder()
                        .msg_type(zbus::message::Type::Signal)
                        .interface("org.a11y.atspi.Event.Object")
                        .and_then(|b| b.member("StateChanged"))
                        .map(|b| b.build())
                    else {
                        return;
                    };
                    let Ok(iter) = zbus::blocking::MessageIterator::for_match_rule(
                        rule,
                        &conn,
                        Some(64),
                    ) else {
                        return;
                    };
                    for msg_res in iter {
                        let Ok(msg) = msg_res else {
                            continue;
                        };
                        if parse_state_changed_focused(&msg) != Some(true) {
                            continue;
                        }
                        let hdr = msg.header();
                        let Some(sender) = hdr.sender().map(|s| s.as_str().to_string()) else {
                            continue;
                        };
                        let Some(path) = hdr.path().map(|p| p.as_str().to_string()) else {
                            continue;
                        };
                        let Some(pid) = bus_name_pid(&conn, &sender) else {
                            continue;
                        };
                        if pid == 0 || pid == std::process::id() {
                            continue;
                        }
                        if let Some((role, states)) =
                            query_accessible_role_and_states(&conn, &sender, &path)
                        {
                            let editable = classify_atspi_editable(role, &states);
                            *focus_cache().lock() = Some(CachedFocus {
                                pid,
                                editable,
                                updated_at: Instant::now(),
                            });
                        }
                    }
                });
        });
    }

    fn find_app_accessible_for_pid(
        conn: &zbus::blocking::Connection,
        target_pid: u32,
    ) -> Option<(String, String)> {
        let reply = conn
            .call_method(
                Some("org.a11y.atspi.Registry"),
                "/org/a11y/atspi/accessible/root",
                Some("org.a11y.atspi.Accessible"),
                "GetChildren",
                &(),
            )
            .ok()?;
        let children: Vec<(String, zbus::zvariant::OwnedObjectPath)> =
            reply.body().deserialize().ok()?;
        for (bus_name, obj_path) in children {
            if bus_name_pid(conn, &bus_name) == Some(target_pid) {
                return Some((bus_name, obj_path.as_str().to_string()));
            }
        }
        None
    }

    fn query_focused_editable_direct(target_pid: u32) -> Option<bool> {
        let conn = connect_atspi_bus()?;
        let (app_bus, app_path) = find_app_accessible_for_pid(&conn, target_pid)?;
        let mut queue: VecDeque<(String, String)> = VecDeque::new();
        queue.push_back((app_bus, app_path));
        let mut visited = 0usize;
        const MAX_NODES: usize = 96;

        while let Some((bus, path)) = queue.pop_front() {
            if visited >= MAX_NODES {
                break;
            }
            visited += 1;

            if let Some((role, states)) = query_accessible_role_and_states(&conn, &bus, &path) {
                if atspi_has_state(&states, ATSPI_STATE_FOCUSED) {
                    return Some(classify_atspi_editable(role, &states));
                }
            }

            let Ok(reply) = conn.call_method(
                Some(bus.as_str()),
                path.as_str(),
                Some("org.a11y.atspi.Accessible"),
                "GetChildren",
                &(),
            ) else {
                continue;
            };
            let Ok(children) = reply
                .body()
                .deserialize::<Vec<(String, zbus::zvariant::OwnedObjectPath)>>()
            else {
                continue;
            };
            for (c_bus, c_path) in children.into_iter().take(24) {
                let effective_bus = if c_bus.is_empty() { bus.clone() } else { c_bus };
                queue.push_back((effective_bus, c_path.as_str().to_string()));
            }
        }
        None
    }

    fn proc_comm_for_pid(pid: u32) -> Option<String> {
        std::fs::read_to_string(format!("/proc/{pid}/comm"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }

    pub fn inspect_focused_element_editable(pid: u32) -> Option<bool> {
        if pid == 0 || pid == std::process::id() {
            return None;
        }
        ensure_focus_watcher_started();

        // 1. Fast path: recent event-driven AT-SPI2 focus notification for this PID.
        {
            let guard = focus_cache().lock();
            if let Some(ref cached) = *guard {
                if cached.pid == pid && cached.updated_at.elapsed() < Duration::from_secs(15) {
                    return Some(cached.editable);
                }
            }
        }

        // 2. Cold-start / cache-miss bounded AT-SPI2 tree probe.
        if let Some(editable) = query_focused_editable_direct(pid) {
            *focus_cache().lock() = Some(CachedFocus {
                pid,
                editable,
                updated_at: Instant::now(),
            });
            return Some(editable);
        }

        // 3. Safe terminal-only fallback when pure terminal emulators (alacritty/kitty/ghostty/foot)
        // don't expose AT-SPI2 trees.
        if proc_comm_for_pid(pid)
            .as_deref()
            .is_some_and(is_known_linux_terminal_comm)
        {
            return Some(true);
        }

        None
    }

    pub fn extract_window_ax_text(pid: u32, max_nodes: i32, max_chars: i32) -> Option<String> {
        if pid == 0 || pid == std::process::id() || max_nodes <= 0 || max_chars <= 0 {
            return None;
        }
        let conn = connect_atspi_bus()?;
        let (app_bus, app_path) = find_app_accessible_for_pid(&conn, pid)?;
        let node_budget = (max_nodes as usize).min(240);
        let char_budget = (max_chars as usize).min(8000);

        let mut queue: VecDeque<(String, String)> = VecDeque::new();
        queue.push_back((app_bus, app_path));
        let mut out = String::new();
        let mut visited = 0usize;

        while let Some((bus, path)) = queue.pop_front() {
            if visited >= node_budget || out.len() >= char_budget {
                break;
            }
            visited += 1;

            // Never inspect AT-SPI password text fields (`ATSPI_ROLE_PASSWORD_TEXT == 40`;
            // role 39 is `ATSPI_ROLE_PANEL`).
            if let Ok(role_reply) = conn.call_method(
                Some(bus.as_str()),
                path.as_str(),
                Some("org.a11y.atspi.Accessible"),
                "GetRole",
                &(),
            ) {
                if let Ok(role) = role_reply.body().deserialize::<u32>() {
                    if role == ATSPI_ROLE_PASSWORD_TEXT {
                        continue;
                    }
                }
            }

            if let Ok(name_reply) = conn.call_method(
                Some(bus.as_str()),
                path.as_str(),
                Some("org.freedesktop.DBus.Properties"),
                "Get",
                &("org.a11y.atspi.Accessible", "Name"),
            ) {
                if let Ok(val) = name_reply.body().deserialize::<zbus::zvariant::OwnedValue>() {
                    if let Ok(name) = String::try_from(val) {
                        let trimmed = name.trim();
                        if !trimmed.is_empty() {
                            if !out.is_empty() {
                                out.push('\n');
                            }
                            out.push_str(trimmed);
                        }
                    }
                }
            }

            if let Ok(reply) = conn.call_method(
                Some(bus.as_str()),
                path.as_str(),
                Some("org.a11y.atspi.Accessible"),
                "GetChildren",
                &(),
            ) {
                if let Ok(children) = reply
                    .body()
                    .deserialize::<Vec<(String, zbus::zvariant::OwnedObjectPath)>>()
                {
                    for (c_bus, c_path) in children.into_iter().take(24) {
                        let effective_bus = if c_bus.is_empty() { bus.clone() } else { c_bus };
                        queue.push_back((effective_bus, c_path.as_str().to_string()));
                    }
                }
            }
        }

        let trimmed = out.trim();
        if trimmed.is_empty() {
            None
        } else {
            let truncated: String = trimmed.chars().take(char_budget).collect();
            Some(truncated)
        }
    }

    fn run_cli_capture_with_timeout(bin: &str, args: &[&str], timeout_ms: u64) -> Option<String> {
        const MAX_STDOUT_BYTES: u64 = 256 * 1024;

        let mut child = Command::new(bin)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;

        // Drain stdout concurrently before polling `try_wait()` so selections >64 KB never
        // deadlock on a full OS pipe buffer.
        let stdout_pipe = child.stdout.take();
        let reader = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(out) = stdout_pipe {
                let _ = out.take(MAX_STDOUT_BYTES).read_to_end(&mut buf);
            }
            buf
        });

        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break st,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        let _ = reader.join();
                        return None;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = reader.join();
                    return None;
                }
            }
        };

        let bytes = reader.join().ok()?;
        if !status.success() {
            return None;
        }
        Some(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn inspect_selected_text(pid: u32) -> Option<SelectedTextInfo> {
        if pid == 0 || pid == std::process::id() {
            return None;
        }
        let is_wayland = std::env::var_os("WAYLAND_DISPLAY").is_some()
            || std::env::var("XDG_SESSION_TYPE")
                .map(|v| v.eq_ignore_ascii_case("wayland"))
                .unwrap_or(false);

        let raw = if is_wayland {
            run_cli_capture_with_timeout("wl-paste", &["--primary", "--no-newline"], 150)
                .or_else(|| {
                    run_cli_capture_with_timeout("xclip", &["-o", "-selection", "primary"], 150)
                })
        } else {
            run_cli_capture_with_timeout("xclip", &["-o", "-selection", "primary"], 150)
                .or_else(|| run_cli_capture_with_timeout("xsel", &["-o", "-p"], 150))
        }?;

        let text = normalize_selected_text(&raw)?;
        Some(SelectedTextInfo {
            text,
            ..Default::default()
        })
    }

    fn query_dbus_idle_ms() -> Option<u64> {
        let conn = zbus::blocking::Connection::session().ok()?;

        // 1. GNOME Mutter (Wayland + X11 GNOME): guaranteed milliseconds (`u64`).
        if let Ok(reply) = conn.call_method(
            Some("org.gnome.Mutter.IdleMonitor"),
            "/org/gnome/Mutter/IdleMonitor/Core",
            Some("org.gnome.Mutter.IdleMonitor"),
            "GetIdletime",
            &(),
        ) {
            if let Ok(ms) = reply.body().deserialize::<u64>() {
                return Some(ms);
            }
        }

        // 2. KDE Plasma / freedesktop ScreenSaver: milliseconds (`u32`).
        if let Ok(reply) = conn.call_method(
            Some("org.freedesktop.ScreenSaver"),
            "/ScreenSaver",
            Some("org.freedesktop.ScreenSaver"),
            "GetSessionIdleTime",
            &(),
        ) {
            if let Ok(ms) = reply.body().deserialize::<u32>() {
                return Some(ms as u64);
            }
        }

        None
    }

    fn query_x11_idle_ms() -> Option<u64> {
        use x11rb::connection::Connection;
        use x11rb::protocol::screensaver;

        let (conn, screen_num) = x11rb::connect(None).ok()?;
        let root = conn.setup().roots.get(screen_num)?.root;
        let info = screensaver::query_info(&conn, root).ok()?.reply().ok()?;
        Some(info.ms_since_user_input as u64)
    }

    pub fn seconds_since_last_user_input() -> Option<f64> {
        let is_wayland = std::env::var_os("WAYLAND_DISPLAY").is_some()
            || std::env::var("XDG_SESSION_TYPE")
                .map(|v| v.eq_ignore_ascii_case("wayland"))
                .unwrap_or(false);

        let ms = if is_wayland {
            query_dbus_idle_ms().or_else(query_x11_idle_ms)
        } else {
            query_x11_idle_ms().or_else(query_dbus_idle_ms)
        }?;

        Some((ms as f64) / 1000.0)
    }
}

#[cfg(target_os = "linux")]
pub use runtime::{
    extract_window_ax_text, inspect_focused_element_editable, inspect_selected_text,
    is_atspi_available, seconds_since_last_user_input,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_atspi_editable_matches_macos_safety_rules() {
        let editable_state = [1u32 << ATSPI_STATE_EDITABLE, 0u32];
        let focused_only = [1u32 << ATSPI_STATE_FOCUSED, 0u32];
        let editable_and_readonly = [
            1u32 << ATSPI_STATE_EDITABLE,
            1u32 << (ATSPI_STATE_READ_ONLY - 32),
        ];

        // Normal editable text input / contenteditable
        assert!(classify_atspi_editable(ATSPI_ROLE_ENTRY, &editable_state));
        assert!(classify_atspi_editable(ATSPI_ROLE_TEXT, &editable_state));

        // Password fields are NEVER armed even if ATSPI_STATE_EDITABLE is set
        assert!(!classify_atspi_editable(
            ATSPI_ROLE_PASSWORD_TEXT,
            &editable_state
        ));

        // Read-only inputs are NEVER armed
        assert!(!classify_atspi_editable(
            ATSPI_ROLE_ENTRY,
            &editable_and_readonly
        ));

        // Non-editable focused document/button stays in Standby
        assert!(!classify_atspi_editable(ATSPI_ROLE_TEXT, &focused_only));

        // Terminals accept direct typing even without ATSPI_STATE_EDITABLE
        assert!(classify_atspi_editable(ATSPI_ROLE_TERMINAL, &focused_only));
    }

    #[test]
    fn terminal_comm_fallback_matches_terminals_and_rejects_browsers() {
        assert!(is_known_linux_terminal_comm("alacritty"));
        assert!(is_known_linux_terminal_comm("kitty"));
        assert!(is_known_linux_terminal_comm("ghostty"));
        assert!(is_known_linux_terminal_comm("wezterm-gui"));
        assert!(is_known_linux_terminal_comm("gnome-terminal-"));
        assert!(!is_known_linux_terminal_comm("firefox"));
        assert!(!is_known_linux_terminal_comm("chrome"));
        assert!(!is_known_linux_terminal_comm("1password"));
    }

    #[test]
    fn normalize_selected_text_enforces_bounds() {
        assert_eq!(normalize_selected_text(" a "), None);
        assert_eq!(normalize_selected_text("  hi  ").as_deref(), Some("hi"));
        let long = "x".repeat(421);
        assert_eq!(normalize_selected_text(&long), None);
    }

    #[test]
    fn format_linux_diagnostics_reports_missing_and_present_tools() {
        let ready = format_linux_diagnostics(true, Some("wtype"), Some("wl-copy"), true);
        assert!(ready.contains("Wayland"));
        assert!(ready.contains("typing: wtype"));
        assert!(ready.contains("clipboard: wl-copy"));
        assert!(ready.contains("AT-SPI2: ready"));

        let missing = format_linux_diagnostics(false, None, None, false);
        assert!(missing.contains("X11"));
        assert!(missing.contains("install xdotool or ydotool"));
        assert!(missing.contains("AT-SPI2: unavailable"));
    }
}
