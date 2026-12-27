//! Persistent `"main"` HUD window position & bounds across app restarts.
//!
//! Previously, window position was stored only in WKWebView `localStorage`, which
//! is flushed asynchronously by WebKit, is origin-scoped (`localhost` in dev vs
//! `tauri://localhost` in bundles), and is frequently lost on `app.restart()`,
//! `SIGTERM`, or quick quits — causing the HUD to reopen at macOS's default cascade
//! position.
//!
//! This module persists `"main"` bounds atomically to `<config_dir>/<app_slug>/window-state.json`,
//! restores them synchronously in `tauri::Builder::setup()` (clamped safely onto
//! currently connected monitors), tracks live `WindowEvent::Moved` / `Resized`
//! events with a short debounce, and flushes synchronously on shutdown/restart.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::Result;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tauri::Manager;

const WINDOW_STATE_FILENAME: &str = "window-state.json";
const MOVE_SAVE_DEBOUNCE: Duration = Duration::from_millis(150);
const STARTUP_RESTORE_IGNORE_WINDOW: Duration = Duration::from_millis(350);
const COMPACT_HEIGHT_THRESHOLD: f64 = 180.0;
const MIN_VALID_WINDOW_WIDTH: f64 = 100.0;
const MIN_VALID_WINDOW_HEIGHT: f64 = 24.0;
const MINIMIZED_SENTINEL_COORD: f64 = -20_000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum WindowCoordSpace {
    /// Global logical screen points (macOS AppKit coordinate space — DPI-independent
    /// across mixed 1x/2x Retina monitors).
    Logical,
    /// Global physical virtual-desktop pixels (Windows / Linux).
    Physical,
}

fn platform_coord_space() -> WindowCoordSpace {
    #[cfg(target_os = "macos")]
    {
        WindowCoordSpace::Logical
    }
    #[cfg(not(target_os = "macos"))]
    {
        WindowCoordSpace::Physical
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SavedMainWindowBounds {
    #[serde(default = "platform_coord_space")]
    pub(crate) coord_space: WindowCoordSpace,
    pub(crate) x: f64,
    pub(crate) y: f64,
    pub(crate) width: f64,
    pub(crate) height: f64,
}

impl SavedMainWindowBounds {
    fn is_valid(&self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
            && self.width >= MIN_VALID_WINDOW_WIDTH
            && self.height >= MIN_VALID_WINDOW_HEIGHT
            && self.x > MINIMIZED_SENTINEL_COORD
            && self.y > MINIMIZED_SENTINEL_COORD
    }

    fn approx_eq(&self, other: &Self) -> bool {
        self.coord_space == other.coord_space
            && (self.x - other.x).abs() < 0.5
            && (self.y - other.y).abs() < 0.5
            && (self.width - other.width).abs() < 0.5
            && (self.height - other.height).abs() < 0.5
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MonitorRect {
    pub(crate) x: f64,
    pub(crate) y: f64,
    pub(crate) width: f64,
    pub(crate) height: f64,
}

impl MonitorRect {
    fn is_valid(&self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
            && self.width > 0.0
            && self.height > 0.0
    }

    fn contains(&self, px: f64, py: f64) -> bool {
        px >= self.x && px < self.x + self.width && py >= self.y && py < self.y + self.height
    }
}

/// Picks the best monitor for `saved` (falling back safely if an external monitor
/// was disconnected) and clamps `(x, y)` so the restored window of size
/// `(target_width, target_height)` stays fully visible.
///
/// If the last saved bounds came from a compact strip anchored on the right half
/// of its monitor, right-aligns the expanded window to preserve the right margin.
pub(crate) fn resolve_restore_position(
    saved: SavedMainWindowBounds,
    target_width: f64,
    target_height: f64,
    monitors: &[MonitorRect],
    fallback_monitor: Option<MonitorRect>,
) -> Option<(f64, f64)> {
    if !saved.is_valid()
        || !target_width.is_finite()
        || !target_height.is_finite()
        || target_width <= 0.0
        || target_height <= 0.0
    {
        return None;
    }

    let probe_x = saved.x + saved.width / 2.0;
    let probe_y = saved.y + (saved.height / 2.0).min(20.0);

    let picked = monitors
        .iter()
        .copied()
        .find(|m| m.is_valid() && m.contains(probe_x, probe_y))
        .or_else(|| fallback_monitor.filter(|m| m.is_valid()))
        .or_else(|| monitors.iter().copied().find(|m| m.is_valid()));

    let Some(mon) = picked else {
        return Some((saved.x, saved.y));
    };

    let was_compact_strip =
        saved.height < COMPACT_HEIGHT_THRESHOLD && saved.width + 1.0 < target_width;
    let anchor_right = was_compact_strip && probe_x > mon.x + mon.width / 2.0;
    let raw_x = if anchor_right {
        saved.x + saved.width - target_width
    } else {
        saved.x
    };

    let max_x = (mon.x + mon.width - target_width).max(mon.x);
    let max_y = (mon.y + mon.height - target_height).max(mon.y);
    let clamped_x = raw_x.clamp(mon.x, max_x);
    let clamped_y = saved.y.clamp(mon.y, max_y);

    Some((clamped_x, clamped_y))
}

pub(crate) fn window_state_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join(WINDOW_STATE_FILENAME)
}

pub(crate) fn load_main_window_bounds_from_path(path: &Path) -> Option<SavedMainWindowBounds> {
    let raw = std::fs::read_to_string(path).ok()?;
    let parsed: SavedMainWindowBounds = serde_json::from_str(&raw).ok()?;
    if parsed.is_valid() {
        Some(parsed)
    } else {
        None
    }
}

pub(crate) fn save_main_window_bounds_to_path(
    path: &Path,
    bounds: SavedMainWindowBounds,
) -> Result<()> {
    if !bounds.is_valid() {
        return Ok(());
    }
    let parent = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("window state path has no parent directory"))?;
    std::fs::create_dir_all(parent)?;
    let json = serde_json::to_string_pretty(&bounds)?;
    let tmp_path = parent.join(format!(".window-state-{}.json.tmp", uuid::Uuid::new_v4()));
    let write_res = (|| -> Result<()> {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp_path)?;
        file.write_all(json.as_bytes())?;
        file.sync_all()?;
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_res
}

#[derive(Default)]
struct WindowStateTracker {
    ignore_events_until: Option<Instant>,
    latest: Option<SavedMainWindowBounds>,
    last_persisted: Option<SavedMainWindowBounds>,
    save_generation: u64,
}

static WINDOW_STATE_TRACKER: OnceLock<Mutex<WindowStateTracker>> = OnceLock::new();
static WINDOW_STATE_IO_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn tracker() -> &'static Mutex<WindowStateTracker> {
    WINDOW_STATE_TRACKER.get_or_init(|| Mutex::new(WindowStateTracker::default()))
}

fn io_lock() -> &'static Mutex<()> {
    WINDOW_STATE_IO_LOCK.get_or_init(|| Mutex::new(()))
}

fn monitor_to_rect(mon: &tauri::Monitor) -> MonitorRect {
    let pos = mon.position();
    let size = mon.size();
    #[cfg(target_os = "macos")]
    {
        let scale = mon.scale_factor().max(0.5);
        MonitorRect {
            x: pos.x as f64 / scale,
            y: pos.y as f64 / scale,
            width: size.width as f64 / scale,
            height: size.height as f64 / scale,
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        MonitorRect {
            x: pos.x as f64,
            y: pos.y as f64,
            width: size.width as f64,
            height: size.height as f64,
        }
    }
}

fn bounds_from_pos_size(
    pos: tauri::PhysicalPosition<i32>,
    size: tauri::PhysicalSize<u32>,
    scale_factor: f64,
) -> Option<SavedMainWindowBounds> {
    #[cfg(target_os = "macos")]
    let bounds = {
        let scale = if scale_factor.is_finite() && scale_factor > 0.1 {
            scale_factor
        } else {
            1.0
        };
        SavedMainWindowBounds {
            coord_space: WindowCoordSpace::Logical,
            x: pos.x as f64 / scale,
            y: pos.y as f64 / scale,
            width: size.width as f64 / scale,
            height: size.height as f64 / scale,
        }
    };
    #[cfg(not(target_os = "macos"))]
    let bounds = {
        let _ = scale_factor;
        SavedMainWindowBounds {
            coord_space: WindowCoordSpace::Physical,
            x: pos.x as f64,
            y: pos.y as f64,
            width: size.width as f64,
            height: size.height as f64,
        }
    };
    bounds.is_valid().then_some(bounds)
}

fn read_webview_window_bounds(window: &tauri::WebviewWindow) -> Option<SavedMainWindowBounds> {
    let pos = window.outer_position().ok()?;
    let size = window.outer_size().ok()?;
    let scale = window.scale_factor().unwrap_or(1.0);
    bounds_from_pos_size(pos, size, scale)
}

fn read_window_bounds(window: &tauri::Window) -> Option<SavedMainWindowBounds> {
    let pos = window.outer_position().ok()?;
    let size = window.outer_size().ok()?;
    let scale = window.scale_factor().unwrap_or(1.0);
    bounds_from_pos_size(pos, size, scale)
}

/// Synchronously restores the `"main"` window to its last saved monitor and screen
/// coordinates during `tauri::Builder::setup()`.
pub(crate) fn restore_main_window_position(window: &tauri::WebviewWindow) {
    let path = window_state_path();
    let Some(saved) = load_main_window_bounds_from_path(&path) else {
        return;
    };
    if saved.coord_space != platform_coord_space() {
        return;
    }

    let size = match window.outer_size() {
        Ok(s) => s,
        Err(_) => return,
    };
    let scale = window.scale_factor().unwrap_or(1.0).max(0.5);
    #[cfg(target_os = "macos")]
    let (target_w, target_h) = (size.width as f64 / scale, size.height as f64 / scale);
    #[cfg(not(target_os = "macos"))]
    let (target_w, target_h) = {
        let _ = scale;
        (size.width as f64, size.height as f64)
    };

    let monitors: Vec<MonitorRect> = window
        .available_monitors()
        .unwrap_or_default()
        .iter()
        .map(monitor_to_rect)
        .collect();
    let fallback = window
        .current_monitor()
        .ok()
        .flatten()
        .or_else(|| window.primary_monitor().ok().flatten())
        .map(|m| monitor_to_rect(&m));

    let Some((x, y)) = resolve_restore_position(saved, target_w, target_h, &monitors, fallback)
    else {
        return;
    };

    {
        let mut st = tracker().lock();
        st.ignore_events_until = Some(Instant::now() + STARTUP_RESTORE_IGNORE_WINDOW);
        st.latest = Some(SavedMainWindowBounds {
            coord_space: platform_coord_space(),
            x,
            y,
            width: target_w,
            height: target_h,
        });
        st.last_persisted = Some(saved);
    }

    #[cfg(target_os = "macos")]
    let set_res = window.set_position(tauri::LogicalPosition::new(x, y));
    #[cfg(not(target_os = "macos"))]
    let set_res = window.set_position(tauri::PhysicalPosition::new(
        x.round() as i32,
        y.round() as i32,
    ));

    if let Err(err) = set_res {
        tracing::debug!(%err, x, y, "failed to restore main HUD window position");
    }
}

/// Records live `"main"` window `Moved` / `Resized` events and schedules a
/// debounced atomic write to `window-state.json`.
pub(crate) fn on_main_window_bounds_event(window: &tauri::Window) {
    let Some(bounds) = read_window_bounds(window) else {
        return;
    };

    let generation = {
        let mut st = tracker().lock();
        if let Some(until) = st.ignore_events_until {
            if Instant::now() < until {
                return;
            }
            st.ignore_events_until = None;
        }
        if st.latest.is_some_and(|prev| prev.approx_eq(&bounds)) {
            return;
        }
        st.latest = Some(bounds);
        st.save_generation = st.save_generation.wrapping_add(1);
        st.save_generation
    };

    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(MOVE_SAVE_DEBOUNCE).await;
        let to_save = {
            let st = tracker().lock();
            if st.save_generation != generation {
                return;
            }
            let Some(latest) = st.latest else {
                return;
            };
            if st.last_persisted.is_some_and(|p| p.approx_eq(&latest)) {
                return;
            }
            latest
        };

        let _ = tokio::task::spawn_blocking(move || {
            let _io = io_lock().lock();
            if tracker().lock().save_generation != generation {
                return;
            }
            let path = window_state_path();
            if let Err(err) = save_main_window_bounds_to_path(&path, to_save) {
                tracing::debug!(%err, "failed to persist window-state.json");
            } else {
                tracker().lock().last_persisted = Some(to_save);
            }
        })
        .await;
    });
}

/// Synchronously snapshots the live `"main"` window bounds (falling back to the
/// latest tracked bounds if the window has already closed) and writes
/// `window-state.json` atomically before process exit or `app.restart()`.
pub(crate) fn flush_main_window_bounds(app: &tauri::AppHandle) {
    let live_bounds = app
        .get_webview_window("main")
        .and_then(|win| read_webview_window_bounds(&win));

    let to_save = {
        let mut st = tracker().lock();
        if let Some(live) = live_bounds {
            st.latest = Some(live);
        }
        let Some(latest) = st.latest else {
            return;
        };
        st.save_generation = st.save_generation.wrapping_add(1);
        let path = window_state_path();
        if st.last_persisted.is_some_and(|p| p.approx_eq(&latest)) && path.exists() {
            return;
        }
        latest
    };

    let _io = io_lock().lock();
    let path = window_state_path();
    if let Err(err) = save_main_window_bounds_to_path(&path, to_save) {
        tracing::debug!(%err, "failed to flush window-state.json on shutdown");
    } else {
        tracker().lock().last_persisted = Some(to_save);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mon(x: f64, y: f64, width: f64, height: f64) -> MonitorRect {
        MonitorRect {
            x,
            y,
            width,
            height,
        }
    }

    fn bounds(x: f64, y: f64, width: f64, height: f64) -> SavedMainWindowBounds {
        SavedMainWindowBounds {
            coord_space: platform_coord_space(),
            x,
            y,
            width,
            height,
        }
    }

    #[test]
    fn restores_exact_expanded_position_on_same_monitor() {
        let monitors = [mon(0.0, 0.0, 1512.0, 982.0), mon(1512.0, 0.0, 1920.0, 1080.0)];
        let saved = bounds(2100.0, 140.0, 560.0, 720.0);

        let pos = resolve_restore_position(saved, 560.0, 720.0, &monitors, Some(monitors[0]))
            .expect("should resolve");
        assert_eq!(pos, (2100.0, 140.0));
    }

    #[test]
    fn preserves_right_margin_when_expanding_from_right_anchored_compact_pill() {
        let primary = mon(0.0, 0.0, 1512.0, 982.0);
        // Compact pill (248x44) placed with 64pt right margin: right edge = 1448.
        let saved = bounds(1200.0, 72.0, 248.0, 44.0);

        let pos = resolve_restore_position(saved, 560.0, 720.0, &[primary], Some(primary))
            .expect("should resolve");
        // Expanded width 560 aligned to right edge 1448 -> x = 888, y = 72.
        assert_eq!(pos, (888.0, 72.0));
    }

    #[test]
    fn clamps_to_fallback_monitor_when_external_display_is_disconnected() {
        let primary = mon(0.0, 0.0, 1512.0, 982.0);
        // Previously lived on external monitor at x=2400, now disconnected.
        let saved = bounds(2400.0, 900.0, 560.0, 720.0);

        let pos = resolve_restore_position(saved, 560.0, 720.0, &[primary], Some(primary))
            .expect("should resolve");
        assert_eq!(pos, (1512.0 - 560.0, 982.0 - 720.0));
    }

    #[test]
    fn handles_negative_left_secondary_monitor_coordinates() {
        let left_mon = mon(-1920.0, 0.0, 1920.0, 1080.0);
        let primary = mon(0.0, 0.0, 1512.0, 982.0);
        let saved = bounds(-1400.0, 120.0, 560.0, 720.0);

        let pos =
            resolve_restore_position(saved, 560.0, 720.0, &[left_mon, primary], Some(primary))
                .expect("should resolve");
        assert_eq!(pos, (-1400.0, 120.0));
    }

    #[test]
    fn rejects_invalid_or_minimized_sentinel_bounds() {
        let primary = mon(0.0, 0.0, 1512.0, 982.0);
        assert!(resolve_restore_position(
            bounds(-32000.0, -32000.0, 560.0, 720.0),
            560.0,
            720.0,
            &[primary],
            Some(primary),
        )
        .is_none());
        assert!(resolve_restore_position(
            bounds(100.0, 100.0, 0.0, 0.0),
            560.0,
            720.0,
            &[primary],
            Some(primary),
        )
        .is_none());
    }

    #[test]
    fn atomic_disk_save_and_load_roundtrip() {
        let tmp = std::env::temp_dir().join(format!(
            "hud-window-state-test-{}",
            uuid::Uuid::new_v4()
        ));
        let path = tmp.join("window-state.json");
        let saved = bounds(1680.5, 92.0, 560.0, 720.0);

        save_main_window_bounds_to_path(&path, saved).expect("save window state");
        let loaded = load_main_window_bounds_from_path(&path).expect("load window state");
        assert_eq!(loaded, saved);

        // Corrupt JSON fails gracefully without panicking.
        std::fs::write(&path, "{not valid json").expect("write corrupt file");
        assert!(load_main_window_bounds_from_path(&path).is_none());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
