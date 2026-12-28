use anyhow::{anyhow, Context, Result};
use base64::Engine;
use image::{DynamicImage, GenericImageView};
use shared_types::{ActiveWindowInfo, VisibleWindowInfo, WindowCaptureSelector};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static SNAPSHOT_SAVE_COUNT: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct CapturedFrame {
    pub width: u32,
    pub height: u32,
    pub mime_type: String,
    pub bytes: Vec<u8>,
    pub thumb_base64: Option<String>,
    pub image_hash: u64,
    pub saved_path: Option<String>,
}

impl CapturedFrame {
    pub fn to_base64(&self) -> String {
        base64::engine::general_purpose::STANDARD.encode(&self.bytes)
    }

    pub fn to_data_url(&self) -> String {
        format!("data:{};base64,{}", self.mime_type, self.to_base64())
    }
}

/// Result of a fast Tier-0 screen probe that computes a 64-bit dHash directly on the raw RGBA
/// buffer (~2µs) before paying for resizing, JPEG encoding, or disk writes.
#[derive(Debug, Clone)]
pub enum CaptureProbe {
    Unchanged {
        image_hash: u64,
        width: u32,
        height: u32,
    },
    Captured(CapturedFrame),
}

/// Outcome of a privacy-guarded targeted window capture across all displays.
#[derive(Debug, Clone)]
pub enum WindowCaptureOutcome {
    Captured {
        window: VisibleWindowInfo,
        frame: CapturedFrame,
    },
    Blocked {
        window: VisibleWindowInfo,
        reason: String,
    },
}

/// Screen-space geometry and OS window ID of a sensitive window to exclude from a full-display
/// capture (via ScreenCaptureKit `excludingWindows` on macOS and pixel-rect masking elsewhere).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ExcludedWindow {
    pub window_id: u32,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl ExcludedWindow {
    pub fn from_visible(win: &VisibleWindowInfo) -> Self {
        Self {
            window_id: win.window_id,
            x: win.x,
            y: win.y,
            width: win.width,
            height: win.height,
        }
    }
}

/// Masks sensitive windows in-place on an RGBA/BGRA display buffer by painting a dark solid
/// rectangle over each excluded window's bounds (handling HiDPI scaling and multi-monitor offsets).
#[allow(clippy::too_many_arguments)]
pub fn mask_excluded_window_rects(
    pixels: &mut [u8],
    frame_w: u32,
    frame_h: u32,
    stride: usize,
    display_x: i32,
    display_y: i32,
    display_w: u32,
    display_h: u32,
    excluded: &[ExcludedWindow],
) {
    if excluded.is_empty() || frame_w == 0 || frame_h == 0 || display_w == 0 || display_h == 0 {
        return;
    }
    let scale_x = frame_w as f64 / display_w as f64;
    let scale_y = frame_h as f64 / display_h as f64;
    let fill: [u8; 4] = [18, 18, 22, 255];

    for win in excluded {
        if win.width == 0 || win.height == 0 {
            continue;
        }
        let rel_x0 = (win.x as i64 - display_x as i64) as f64 * scale_x;
        let rel_y0 = (win.y as i64 - display_y as i64) as f64 * scale_y;
        let rel_x1 = (win.x as i64 - display_x as i64 + win.width as i64) as f64 * scale_x;
        let rel_y1 = (win.y as i64 - display_y as i64 + win.height as i64) as f64 * scale_y;

        let x0 = rel_x0.floor().clamp(0.0, frame_w as f64) as usize;
        let y0 = rel_y0.floor().clamp(0.0, frame_h as f64) as usize;
        let x1 = rel_x1.ceil().clamp(0.0, frame_w as f64) as usize;
        let y1 = rel_y1.ceil().clamp(0.0, frame_h as f64) as usize;
        if x0 >= x1 || y0 >= y1 {
            continue;
        }
        for row in y0..y1 {
            let row_start = row.saturating_mul(stride);
            let start = row_start.saturating_add(x0 * 4);
            let end = row_start.saturating_add(x1 * 4);
            if end <= pixels.len() {
                for px in pixels[start..end].as_chunks_mut::<4>().0 {
                    *px = fill;
                }
            }
        }
    }
}

fn is_system_chrome_or_self(app_name: &str, pid: u32) -> bool {
    if pid == std::process::id() {
        return true;
    }
    let lower = app_name.trim().to_lowercase();
    if lower.is_empty() {
        return true;
    }
    if shared_types::brand::is_self_app_name(&lower) {
        return true;
    }
    matches!(
        lower.as_str(),
        "window server"
            | "windowserver"
            | "dock"
            | "control center"
            | "controlcenter"
            | "notification center"
            | "notificationcenter"
            | "spotlight"
            | "systemuiserver"
            | "loginwindow"
    )
}

struct MonitorRectSnapshot {
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    name: Option<String>,
    is_primary: bool,
}

fn snapshot_monitors(monitors: &[xcap::Monitor]) -> Vec<MonitorRectSnapshot> {
    monitors
        .iter()
        .map(|m| MonitorRectSnapshot {
            x: m.x().unwrap_or(0),
            y: m.y().unwrap_or(0),
            width: m.width().unwrap_or(0) as i32,
            height: m.height().unwrap_or(0) as i32,
            name: m
                .name()
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            is_primary: m.is_primary().unwrap_or(false),
        })
        .collect()
}

fn monitor_for_rect(
    monitors: &[MonitorRectSnapshot],
    x: i32,
    y: i32,
    w: u32,
    h: u32,
) -> (Option<String>, bool) {
    if monitors.is_empty() {
        return (None, false);
    }
    let cx = x + (w as i32 / 2);
    let cy = y + (h as i32 / 2);
    let matched = monitors
        .iter()
        .find(|m| cx >= m.x && cx < m.x + m.width && cy >= m.y && cy < m.y + m.height)
        .or_else(|| monitors.iter().find(|m| m.is_primary))
        .unwrap_or(&monitors[0]);
    (matched.name.clone(), matched.is_primary)
}

fn visible_window_from_xcap(
    win: &xcap::Window,
    monitors: &[MonitorRectSnapshot],
    active_window: Option<&ActiveWindowInfo>,
) -> Option<VisibleWindowInfo> {
    if win.is_minimized().unwrap_or(false) {
        return None;
    }
    let width = win.width().unwrap_or(0);
    let height = win.height().unwrap_or(0);
    if width < 120 || height < 80 {
        return None;
    }
    let pid = win.pid().unwrap_or(0);
    let app_name = win.app_name().unwrap_or_default().trim().to_string();
    if is_system_chrome_or_self(&app_name, pid) {
        return None;
    }
    let window_title = win.title().unwrap_or_default().trim().to_string();
    let x = win.x().unwrap_or(0);
    let y = win.y().unwrap_or(0);
    let window_id = win.id().unwrap_or(0);
    let (display_name, is_primary_display) = monitor_for_rect(monitors, x, y, width, height);
    let (is_focused, bundle_id, url, is_private) = if let Some(aw) = active_window {
        let pid_matches = aw.pid.is_some_and(|p| p == pid);
        let app_matches = !aw.app_name.is_empty() && aw.app_name.eq_ignore_ascii_case(&app_name);
        let title_matches = aw.window_title.is_empty()
            || window_title.eq_ignore_ascii_case(&aw.window_title);
        let focused = (pid_matches || app_matches) && title_matches;
        let bundle_id = if pid_matches || app_matches {
            aw.bundle_id.clone()
        } else {
            None
        };
        let (url, is_private) = if focused {
            (aw.url.clone(), aw.is_private)
        } else {
            (None, false)
        };
        (focused, bundle_id, url, is_private)
    } else {
        (win.is_focused().unwrap_or(false), None, None, false)
    };
    #[cfg(target_os = "macos")]
    let bundle_id = bundle_id.or_else(|| crate::macos_ffi::macos_pid_bundle_id(pid));

    Some(VisibleWindowInfo {
        window_id,
        pid,
        app_name,
        bundle_id,
        window_title,
        url,
        x,
        y,
        width,
        height,
        display_name,
        is_primary_display,
        is_focused,
        is_private,
    })
}

#[cfg(target_os = "macos")]
fn list_visible_windows_macos(
    active_window: Option<&ActiveWindowInfo>,
) -> Option<Vec<VisibleWindowInfo>> {
    let raw_windows = crate::macos_ffi::macos_list_visible_windows()?;
    let raw_monitors = xcap::Monitor::all().unwrap_or_default();
    let monitors = snapshot_monitors(&raw_monitors);
    let mut out = Vec::with_capacity(raw_windows.len());
    let mut marked_focused = false;
    for win in raw_windows {
        if win.width < 120 || win.height < 80 {
            continue;
        }
        let app_name = win.app_name.trim().to_string();
        if is_system_chrome_or_self(&app_name, win.pid) {
            continue;
        }
        let window_title = win.window_title.trim().to_string();
        let (display_name, is_primary_display) =
            monitor_for_rect(&monitors, win.x, win.y, win.width, win.height);
        let (mut is_focused, bundle_id, url, is_private) = if let Some(aw) = active_window {
            let pid_matches = aw.pid.is_some_and(|p| p == win.pid);
            let app_matches = !aw.app_name.is_empty() && aw.app_name.eq_ignore_ascii_case(&app_name);
            let title_matches = aw.window_title.is_empty()
                || window_title.eq_ignore_ascii_case(&aw.window_title);
            let focused = (pid_matches || app_matches) && title_matches;
            let bundle_id = if pid_matches || app_matches {
                aw.bundle_id.clone().or(win.bundle_id)
            } else {
                win.bundle_id
            };
            let (url, is_private) = if focused {
                (aw.url.clone(), aw.is_private)
            } else {
                (None, false)
            };
            (focused, bundle_id, url, is_private)
        } else {
            (win.is_frontmost_app, win.bundle_id, None, false)
        };
        if is_focused {
            if marked_focused {
                is_focused = false;
            } else {
                marked_focused = true;
            }
        }
        out.push(VisibleWindowInfo {
            window_id: win.window_id,
            pid: win.pid,
            app_name,
            bundle_id,
            window_title,
            url,
            x: win.x,
            y: win.y,
            width: win.width,
            height: win.height,
            display_name,
            is_primary_display,
            is_focused,
            is_private,
        });
    }
    Some(out)
}

/// Lists non-minimized, non-self visible application windows across all connected displays
/// in front-to-back Z-order. Callers MUST filter through `PrivacyGuard` before exposing
/// results to external agents.
pub fn list_visible_windows(
    active_window: Option<&ActiveWindowInfo>,
) -> Result<Vec<VisibleWindowInfo>> {
    #[cfg(target_os = "macos")]
    if let Some(windows) = list_visible_windows_macos(active_window) {
        return Ok(windows);
    }

    let windows = xcap::Window::all().context("failed to enumerate windows via xcap")?;
    let raw_monitors = xcap::Monitor::all().unwrap_or_default();
    let monitors = snapshot_monitors(&raw_monitors);
    let mut out = Vec::new();
    let mut marked_focused = false;
    for win in &windows {
        if let Some(mut info) = visible_window_from_xcap(win, &monitors, active_window) {
            if info.is_focused {
                if marked_focused {
                    info.is_focused = false;
                } else {
                    marked_focused = true;
                }
            }
            out.push(info);
        }
    }
    Ok(out)
}

/// Selects the best matching window index for a `WindowCaptureSelector`.
/// - When `window_id` is provided, requires an exact match on `window_id`.
/// - Otherwise, every non-empty filter (`app_name`, `title`) must match case-insensitively,
///   and ties prefer exact matches, non-empty titles, and larger window area.
pub fn select_best_window_index(
    windows: &[VisibleWindowInfo],
    selector: &WindowCaptureSelector,
) -> Option<usize> {
    if let Some(target_id) = selector.window_id {
        return windows.iter().position(|w| w.window_id == target_id);
    }

    let app_needle = selector
        .app_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase);
    let title_needle = selector
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase);

    if app_needle.is_none() && title_needle.is_none() {
        return None;
    }

    let mut best: Option<(i64, usize)> = None;
    for (idx, win) in windows.iter().enumerate() {
        let app_lower = win.app_name.to_lowercase();
        let title_lower = win.window_title.to_lowercase();

        let mut score: i64 = 0;
        if let Some(ref an) = app_needle {
            if app_lower == *an {
                score += 600_000;
            } else if app_lower.contains(an.as_str()) {
                score += 400_000;
            } else {
                continue;
            }
        }
        if let Some(ref tn) = title_needle {
            if title_lower == *tn {
                score += 500_000;
            } else if title_lower.contains(tn.as_str()) {
                score += 300_000;
            } else {
                continue;
            }
        }

        if !win.window_title.is_empty() {
            score += 25_000;
        }
        let area = ((win.width as i64).saturating_mul(win.height as i64) / 64).min(200_000);
        score += area;
        // Slight front-to-back Z-order preference when areas are similar
        score -= (idx as i64).min(100) * 50;

        if best.as_ref().is_none_or(|(b, _)| score > *b) {
            best = Some((score, idx));
        }
    }

    best.map(|(_, idx)| idx)
}

pub trait ScreenCapturer: Send + Sync {
    fn capture_active(&self, active_window: Option<&ActiveWindowInfo>) -> Result<CapturedFrame>;

    /// Full-display capture that excludes any listed sensitive windows (via ScreenCaptureKit
    /// `excludingWindows` on macOS and pixel-rect masking on other platforms).
    fn capture_active_with_exclusions(
        &self,
        active_window: Option<&ActiveWindowInfo>,
        _excluded: &[ExcludedWindow],
    ) -> Result<CapturedFrame> {
        self.capture_active(active_window)
    }

    /// Fast Tier-0 probe: if `prev_hash` is `Some(h)` and the new frame's dHash is within
    /// `hash_threshold` bits, skips resizing, JPEG encoding, thumbnail generation, and disk I/O.
    fn capture_if_changed(
        &self,
        active_window: Option<&ActiveWindowInfo>,
        _prev_hash: Option<u64>,
        _hash_threshold: u32,
    ) -> Result<CaptureProbe> {
        Ok(CaptureProbe::Captured(self.capture_active(active_window)?))
    }

    /// Fast Tier-0 probe with sensitive-window exclusion.
    fn capture_if_changed_with_exclusions(
        &self,
        active_window: Option<&ActiveWindowInfo>,
        prev_hash: Option<u64>,
        hash_threshold: u32,
        _excluded: &[ExcludedWindow],
    ) -> Result<CaptureProbe> {
        self.capture_if_changed(active_window, prev_hash, hash_threshold)
    }
}

pub struct DefaultScreenCapturer {
    pub max_dimension: u32,
    pub jpeg_quality: u8,
    pub snapshot_dir: PathBuf,
    pub max_saved_files: usize,
}

impl Default for DefaultScreenCapturer {
    fn default() -> Self {
        let base = dirs::cache_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join(shared_types::brand::APP_SLUG)
            .join("snapshots");
        Self {
            max_dimension: 2048,
            jpeg_quality: 90,
            snapshot_dir: base,
            max_saved_files: 20,
        }
    }
}

fn select_monitor<'a>(
    monitors: &'a [xcap::Monitor],
    active_window: Option<&ActiveWindowInfo>,
) -> &'a xcap::Monitor {
    if let Some(win) = active_window {
        let cx = win.x + (win.width as i32 / 2);
        let cy = win.y + (win.height as i32 / 2);
        monitors
            .iter()
            .find(|m| {
                let mx = m.x().unwrap_or(0);
                let my = m.y().unwrap_or(0);
                let mw = m.width().unwrap_or(0) as i32;
                let mh = m.height().unwrap_or(0) as i32;
                cx >= mx && cx < mx + mw && cy >= my && cy < my + mh
            })
            .or_else(|| monitors.iter().find(|m| m.is_primary().unwrap_or(false)))
            .unwrap_or(&monitors[0])
    } else {
        monitors
            .iter()
            .find(|m| m.is_primary().unwrap_or(false))
            .unwrap_or(&monitors[0])
    }
}

fn create_private_dir_all(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

fn write_private_bytes_inner(path: &Path, bytes: &[u8], create_new: bool) -> std::io::Result<()> {
    use std::io::Write;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true);
    if create_new {
        opts.create_new(true);
    } else {
        opts.create(true).truncate(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(path)?;
    f.write_all(bytes)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

fn write_private_bytes(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    write_private_bytes_inner(path, bytes, false)
}

fn write_private_new_bytes(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    write_private_bytes_inner(path, bytes, true)
}

impl DefaultScreenCapturer {
    pub fn new(snapshot_dir: PathBuf) -> Self {
        Self {
            snapshot_dir,
            ..Self::default()
        }
    }

    fn save_snapshot(&self, bytes: &[u8]) -> Option<String> {
        if let Err(err) = create_private_dir_all(&self.snapshot_dir) {
            tracing::warn!(%err, "failed to create snapshot directory");
            return None;
        }
        let seq = SNAPSHOT_SAVE_COUNT.fetch_add(1, Ordering::Relaxed);
        let filename = format!("snap-{}-{seq}.jpg", chrono::Utc::now().timestamp_millis());
        let path = self.snapshot_dir.join(filename);
        if let Err(err) = write_private_new_bytes(&path, bytes) {
            tracing::warn!(%err, "failed to persist screenshot");
            return None;
        }
        // Atomically update "latest.jpg" pointer via hard-link + rename (50% less disk I/O),
        // falling back to a temp write on filesystems that don't support hard links.
        let latest = self.snapshot_dir.join("latest.jpg");
        let latest_tmp = self
            .snapshot_dir
            .join(format!(".latest-{}.jpg.tmp", uuid::Uuid::new_v4()));
        let linked = std::fs::hard_link(&path, &latest_tmp)
            .or_else(|_| write_private_bytes(&latest_tmp, bytes));
        if linked.is_ok() && std::fs::rename(&latest_tmp, &latest).is_err() {
            let _ = std::fs::remove_file(&latest_tmp);
        }
        if seq.is_multiple_of(16) {
            prune_old_files(&self.snapshot_dir, self.max_saved_files);
        }
        Some(path.to_string_lossy().into_owned())
    }

    fn encode_captured_pixels(
        &self,
        pixels: &[u8],
        orig_w: u32,
        orig_h: u32,
        row_stride: usize,
        is_bgra: bool,
        image_hash: u64,
    ) -> Result<CapturedFrame> {
        #[cfg(target_os = "macos")]
        if self.max_dimension == 0 || (orig_w <= self.max_dimension && orig_h <= self.max_dimension) {
            if let Some(bytes) = crate::macos_ffi::macos_encode_strided_rgba_jpeg(
                pixels,
                orig_w,
                orig_h,
                row_stride,
                is_bgra,
                self.jpeg_quality,
            ) {
                let thumb_base64 = encode_thumbnail_base64_from_strided(
                    pixels,
                    orig_w,
                    orig_h,
                    4,
                    row_stride,
                    is_bgra,
                    380,
                    68,
                );
                let saved_path = self.save_snapshot(&bytes);
                return Ok(CapturedFrame {
                    width: orig_w,
                    height: orig_h,
                    mime_type: "image/jpeg".to_string(),
                    bytes,
                    thumb_base64,
                    image_hash,
                    saved_path,
                });
            }
        }

        let (rgb, width, height) = downsample_strided_pixels_to_rgb(
            pixels,
            orig_w,
            orig_h,
            4,
            row_stride,
            is_bgra,
            self.max_dimension,
        );
        let thumb_base64 = encode_thumbnail_base64_from_rgb(&rgb, width, height, 380, 68);
        let bytes = encode_rgb_jpeg(&rgb, width, height, self.jpeg_quality)?;
        let saved_path = self.save_snapshot(&bytes);

        Ok(CapturedFrame {
            width,
            height,
            mime_type: "image/jpeg".to_string(),
            bytes,
            thumb_base64,
            image_hash,
            saved_path,
        })
    }

    fn find_target_window(
        target_pid: Option<u32>,
        app_name_hint: Option<&str>,
        title_hint: Option<&str>,
    ) -> Result<xcap::Window> {
        let windows = xcap::Window::all().context("failed to enumerate windows via xcap")?;
        let app_hint_lower = app_name_hint
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);
        let title_hint_lower = title_hint
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);

        let mut best: Option<(i64, xcap::Window)> = None;
        for win in windows {
            if win.is_minimized().unwrap_or(false) {
                continue;
            }
            let w = win.width().unwrap_or(0);
            let h = win.height().unwrap_or(0);
            if w < 80 || h < 80 {
                continue;
            }

            let pid_match = target_pid.is_some_and(|p| win.pid().ok() == Some(p));
            let win_app = win.app_name().unwrap_or_default().to_lowercase();
            let win_title = win.title().unwrap_or_default().to_lowercase();
            let app_match = app_hint_lower
                .as_deref()
                .is_some_and(|h| !win_app.is_empty() && (win_app == h || win_app.contains(h)));

            if !pid_match && !app_match {
                continue;
            }

            let mut score: i64 = 0;
            if pid_match {
                score += 1_000_000;
            }
            if app_match {
                score += 500_000;
            }
            if let Some(th) = title_hint_lower.as_deref() {
                if !win_title.is_empty() && (win_title == th || win_title.contains(th)) {
                    score += 250_000;
                }
            }
            // Prefer the main window over small helper popovers/toolbars of the same app
            let area = (w as i64).saturating_mul(h as i64).min(200_000);
            score += area;

            if best.as_ref().is_none_or(|(b, _)| score > *b) {
                best = Some((score, win));
            }
        }

        best.map(|(_, chosen)| chosen)
            .ok_or_else(|| anyhow!("target window not found for capture"))
    }

    fn save_window_snapshot(&self, bytes: &[u8]) -> Option<String> {
        if let Err(err) = create_private_dir_all(&self.snapshot_dir) {
            tracing::warn!(%err, "failed to create snapshot directory");
            return None;
        }
        let filename = format!("win-{}.jpg", chrono::Utc::now().timestamp_millis());
        let path = self.snapshot_dir.join(filename);
        if let Err(err) = write_private_bytes(&path, bytes) {
            tracing::warn!(%err, "failed to persist targeted window screenshot");
            return None;
        }
        prune_old_files_with_prefix(&self.snapshot_dir, "win-", 24);
        Some(path.to_string_lossy().into_owned())
    }

    #[cfg(target_os = "macos")]
    fn find_target_window_macos(
        target_pid: Option<u32>,
        app_name_hint: Option<&str>,
        title_hint: Option<&str>,
    ) -> Option<crate::macos_ffi::NativeMacosVisibleWindow> {
        let windows = crate::macos_ffi::macos_list_visible_windows()?;
        let app_hint_lower = app_name_hint
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);
        let title_hint_lower = title_hint
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);

        let mut best: Option<(i64, crate::macos_ffi::NativeMacosVisibleWindow)> = None;
        for win in windows {
            if win.width < 80 || win.height < 80 {
                continue;
            }
            let pid_match = target_pid.is_some_and(|p| win.pid == p);
            let win_app = win.app_name.to_lowercase();
            let win_title = win.window_title.to_lowercase();
            let app_match = app_hint_lower
                .as_deref()
                .is_some_and(|h| !win_app.is_empty() && (win_app == h || win_app.contains(h)));

            if !pid_match && !app_match {
                continue;
            }

            let mut score: i64 = 0;
            if pid_match {
                score += 1_000_000;
            }
            if app_match {
                score += 500_000;
            }
            if let Some(th) = title_hint_lower.as_deref() {
                if !win_title.is_empty() && (win_title == th || win_title.contains(th)) {
                    score += 250_000;
                }
            }
            let area = (win.width as i64).saturating_mul(win.height as i64).min(200_000);
            score += area;

            if best.as_ref().is_none_or(|(b, _)| score > *b) {
                best = Some((score, win));
            }
        }
        best.map(|(_, chosen)| chosen)
    }

    /// Captures a specific visible window across any connected display using `selector`
    /// (`windowId`, `appName`, and/or `title`), evaluating `privacy_check(&window_info)`
    /// **before** reading a single pixel. Does not steal keyboard focus or overwrite `latest.jpg`.
    pub fn capture_window_by_selector_guarded<F>(
        &self,
        selector: &WindowCaptureSelector,
        active_window: Option<&ActiveWindowInfo>,
        privacy_check: F,
    ) -> Result<WindowCaptureOutcome>
    where
        F: FnOnce(&VisibleWindowInfo) -> Option<String>,
    {
        #[cfg(target_os = "macos")]
        {
            if let Some(infos) = list_visible_windows_macos(active_window) {
                let Some(best_idx) = select_best_window_index(&infos, selector) else {
                    return Err(anyhow!(
                        "no visible window matched selector (windowId={:?}, appName={:?}, title={:?})",
                        selector.window_id,
                        selector.app_name,
                        selector.title
                    ));
                };
                let window_info = infos[best_idx].clone();
                if let Some(reason) = privacy_check(&window_info) {
                    return Ok(WindowCaptureOutcome::Blocked {
                        window: window_info,
                        reason,
                    });
                }
                if let Some(frame) =
                    crate::macos_ffi::macos_capture_window_bgra(window_info.window_id, self.max_dimension)
                {
                    let raw = frame.as_bytes();
                    let w = frame.width();
                    let h = frame.height();
                    let stride = frame.bytes_per_row();
                    let is_bgra = frame.is_bgra();
                    let image_hash = compute_dhash_strided_pixels(raw, w, h, 4, stride, is_bgra);
                    let (rgb, width, height) = downsample_strided_pixels_to_rgb(
                        raw,
                        w,
                        h,
                        4,
                        stride,
                        is_bgra,
                        self.max_dimension,
                    );
                    let thumb_base64 = encode_thumbnail_base64_from_rgb(&rgb, width, height, 380, 68);
                    let bytes = encode_rgb_jpeg(&rgb, width, height, self.jpeg_quality)?;
                    let saved_path = self.save_window_snapshot(&bytes);

                    return Ok(WindowCaptureOutcome::Captured {
                        window: window_info,
                        frame: CapturedFrame {
                            width,
                            height,
                            mime_type: "image/jpeg".to_string(),
                            bytes,
                            thumb_base64,
                            image_hash,
                            saved_path,
                        },
                    });
                }
                // Native ScreenCaptureKit single-window capture failed; fall back to xcap by exact ID.
                let raw_windows =
                    xcap::Window::all().context("failed to enumerate windows via xcap")?;
                let chosen = raw_windows
                    .into_iter()
                    .find(|w| w.id().ok() == Some(window_info.window_id))
                    .ok_or_else(|| {
                        anyhow!(
                            "selected windowId {} disappeared before capture",
                            window_info.window_id
                        )
                    })?;
                let rgba = chosen
                    .capture_image()
                    .context("failed to capture selected window image")?;
                let (orig_w, orig_h) = rgba.dimensions();
                let raw = rgba.as_raw();
                let stride = orig_w as usize * 4;
                let image_hash =
                    compute_dhash_strided_pixels(raw, orig_w, orig_h, 4, stride, false);
                let (rgb, width, height) = downsample_strided_pixels_to_rgb(
                    raw,
                    orig_w,
                    orig_h,
                    4,
                    stride,
                    false,
                    self.max_dimension,
                );
                let thumb_base64 = encode_thumbnail_base64_from_rgb(&rgb, width, height, 380, 68);
                let bytes = encode_rgb_jpeg(&rgb, width, height, self.jpeg_quality)?;
                let saved_path = self.save_window_snapshot(&bytes);

                return Ok(WindowCaptureOutcome::Captured {
                    window: window_info,
                    frame: CapturedFrame {
                        width,
                        height,
                        mime_type: "image/jpeg".to_string(),
                        bytes,
                        thumb_base64,
                        image_hash,
                        saved_path,
                    },
                });
            }
        }

        let raw_windows = xcap::Window::all().context("failed to enumerate windows via xcap")?;
        let raw_monitors = xcap::Monitor::all().unwrap_or_default();
        let monitors = snapshot_monitors(&raw_monitors);
        let mut candidates: Vec<(VisibleWindowInfo, xcap::Window)> = Vec::new();
        for win in raw_windows {
            if let Some(info) = visible_window_from_xcap(&win, &monitors, active_window) {
                candidates.push((info, win));
            }
        }

        let infos: Vec<VisibleWindowInfo> = candidates.iter().map(|(i, _)| i.clone()).collect();
        let Some(best_idx) = select_best_window_index(&infos, selector) else {
            return Err(anyhow!(
                "no visible window matched selector (windowId={:?}, appName={:?}, title={:?})",
                selector.window_id,
                selector.app_name,
                selector.title
            ));
        };

        let (window_info, chosen) = candidates.swap_remove(best_idx);
        if let Some(reason) = privacy_check(&window_info) {
            return Ok(WindowCaptureOutcome::Blocked {
                window: window_info,
                reason,
            });
        }

        let rgba = chosen
            .capture_image()
            .context("failed to capture selected window image")?;
        let (orig_w, orig_h) = rgba.dimensions();
        let raw = rgba.as_raw();
        let stride = orig_w as usize * 4;
        let image_hash = compute_dhash_strided_pixels(raw, orig_w, orig_h, 4, stride, false);
        let (rgb, width, height) = downsample_strided_pixels_to_rgb(
            raw,
            orig_w,
            orig_h,
            4,
            stride,
            false,
            self.max_dimension,
        );
        let thumb_base64 = encode_thumbnail_base64_from_rgb(&rgb, width, height, 380, 68);
        let bytes = encode_rgb_jpeg(&rgb, width, height, self.jpeg_quality)?;
        let saved_path = self.save_window_snapshot(&bytes);

        Ok(WindowCaptureOutcome::Captured {
            window: window_info,
            frame: CapturedFrame {
                width,
                height,
                mime_type: "image/jpeg".to_string(),
                bytes,
                thumb_base64,
                image_hash,
                saved_path,
            },
        })
    }

    /// Capture a single specific window cropped to its bounds (works for focused apps,
    /// recent background windows like Chrome behind Orca, and Computer HUD itself).
    pub fn capture_target_window(
        &self,
        target_pid: Option<u32>,
        app_name_hint: Option<&str>,
        title_hint: Option<&str>,
    ) -> Result<CapturedFrame> {
        self.capture_target_window_guarded(target_pid, app_name_hint, title_hint, |_, _| true)?
            .ok_or_else(|| anyhow!("target window rejected by capture guard"))
    }

    /// Like `capture_target_window`, but evaluates `allow(live_app_name, live_title)` on the
    /// matched window *before* capturing pixels. Returns `Ok(None)` when `allow` returns
    /// `false` (e.g. PrivacyGuard rejected a background window that navigated to a sensitive page).
    pub fn capture_target_window_guarded<F>(
        &self,
        target_pid: Option<u32>,
        app_name_hint: Option<&str>,
        title_hint: Option<&str>,
        allow: F,
    ) -> Result<Option<CapturedFrame>>
    where
        F: FnOnce(&str, &str) -> bool,
    {
        #[cfg(target_os = "macos")]
        if let Some(win) = Self::find_target_window_macos(target_pid, app_name_hint, title_hint) {
            if !allow(&win.app_name, &win.window_title) {
                return Ok(None);
            }
            if let Some(frame) =
                crate::macos_ffi::macos_capture_window_bgra(win.window_id, self.max_dimension)
            {
                let raw = frame.as_bytes();
                let w = frame.width();
                let h = frame.height();
                let stride = frame.bytes_per_row();
                let is_bgra = frame.is_bgra();
                let image_hash = compute_dhash_strided_pixels(raw, w, h, 4, stride, is_bgra);
                return self
                    .encode_captured_pixels(raw, w, h, stride, is_bgra, image_hash)
                    .map(Some);
            }
            let raw_windows =
                xcap::Window::all().context("failed to enumerate windows via xcap")?;
            let chosen = raw_windows
                .into_iter()
                .find(|w| w.id().ok() == Some(win.window_id))
                .ok_or_else(|| anyhow!("target window not found for capture"))?;
            let rgba = chosen
                .capture_image()
                .context("failed to capture target window image")?;
            let (orig_w, orig_h) = rgba.dimensions();
            let raw = rgba.as_raw();
            let stride = orig_w as usize * 4;
            let image_hash = compute_dhash_strided_pixels(raw, orig_w, orig_h, 4, stride, false);
            return self
                .encode_captured_pixels(raw, orig_w, orig_h, stride, false, image_hash)
                .map(Some);
        }

        let chosen = Self::find_target_window(target_pid, app_name_hint, title_hint)?;
        let live_app = chosen.app_name().unwrap_or_default();
        let live_title = chosen.title().unwrap_or_default();
        if !allow(&live_app, &live_title) {
            return Ok(None);
        }
        let rgba = chosen
            .capture_image()
            .context("failed to capture target window image")?;
        let (orig_w, orig_h) = rgba.dimensions();
        let raw = rgba.as_raw();
        let stride = orig_w as usize * 4;
        let image_hash = compute_dhash_strided_pixels(raw, orig_w, orig_h, 4, stride, false);
        self.encode_captured_pixels(raw, orig_w, orig_h, stride, false, image_hash)
            .map(Some)
    }

    /// Privacy-guarded pure-in-memory target window capture for on-demand OCR.
    /// Evaluates `allow(live_app, live_title)` on the matched window before reading pixels
    /// and NEVER falls back to capturing the full display if window capture fails or is blocked.
    pub fn capture_target_window_jpeg_in_memory_guarded<F>(
        &self,
        target_pid: Option<u32>,
        app_name_hint: Option<&str>,
        title_hint: Option<&str>,
        mut allow: F,
    ) -> Result<Option<Vec<u8>>>
    where
        F: FnMut(&str, &str) -> bool,
    {
        #[cfg(target_os = "macos")]
        if let Some(win) = Self::find_target_window_macos(target_pid, app_name_hint, title_hint) {
            if !allow(&win.app_name, &win.window_title) {
                return Ok(None);
            }
            if let Some(frame) =
                crate::macos_ffi::macos_capture_window_bgra(win.window_id, self.max_dimension)
            {
                let raw = frame.as_bytes();
                let w = frame.width();
                let h = frame.height();
                let stride = frame.bytes_per_row();
                let is_bgra = frame.is_bgra();
                if self.max_dimension == 0 || (w <= self.max_dimension && h <= self.max_dimension) {
                    if let Some(bytes) = crate::macos_ffi::macos_encode_strided_rgba_jpeg(
                        raw,
                        w,
                        h,
                        stride,
                        is_bgra,
                        self.jpeg_quality,
                    ) {
                        return Ok(Some(bytes));
                    }
                }
                let (rgb, width, height) = downsample_strided_pixels_to_rgb(
                    raw,
                    w,
                    h,
                    4,
                    stride,
                    is_bgra,
                    self.max_dimension,
                );
                return encode_rgb_jpeg(&rgb, width, height, self.jpeg_quality).map(Some);
            }
        }

        let chosen = Self::find_target_window(target_pid, app_name_hint, title_hint)?;
        let live_app = chosen.app_name().unwrap_or_default();
        let live_title = chosen.title().unwrap_or_default();
        if !allow(&live_app, &live_title) {
            return Ok(None);
        }
        let rgba = chosen
            .capture_image()
            .context("failed to capture target window image for OCR")?;
        let (orig_w, orig_h) = rgba.dimensions();
        let raw = rgba.as_raw();
        let stride = orig_w as usize * 4;
        let (rgb, width, height) = downsample_strided_pixels_to_rgb(
            raw,
            orig_w,
            orig_h,
            4,
            stride,
            false,
            self.max_dimension,
        );
        encode_rgb_jpeg(&rgb, width, height, self.jpeg_quality).map(Some)
    }

    /// Lightweight pure-in-memory window capture for on-demand OCR (e.g. Anchor Pill browser
    /// page summarization). Skips thumbnail generation and never writes to disk or clobbers
    /// `latest.jpg`.
    pub fn capture_target_window_jpeg_in_memory(
        &self,
        target_pid: Option<u32>,
        app_name_hint: Option<&str>,
        title_hint: Option<&str>,
        active_window: Option<&ActiveWindowInfo>,
    ) -> Result<Vec<u8>> {
        if let Ok(chosen) = Self::find_target_window(target_pid, app_name_hint, title_hint) {
            if let Ok(rgba) = chosen.capture_image() {
                let (orig_w, orig_h) = rgba.dimensions();
                let raw = rgba.as_raw();
                let stride = orig_w as usize * 4;
                let (rgb, width, height) = downsample_strided_pixels_to_rgb(
                    raw,
                    orig_w,
                    orig_h,
                    4,
                    stride,
                    false,
                    self.max_dimension,
                );
                return encode_rgb_jpeg(&rgb, width, height, self.jpeg_quality);
            }
        }

        #[cfg(target_os = "macos")]
        if let Some(frame) = crate::macos_ffi::macos_capture_display_bgra(
            active_window_center(active_window),
            self.max_dimension,
        ) {
            if self.max_dimension == 0
                || (frame.width() <= self.max_dimension && frame.height() <= self.max_dimension)
            {
                if let Some(bytes) = crate::macos_ffi::macos_encode_strided_rgba_jpeg(
                    frame.as_bytes(),
                    frame.width(),
                    frame.height(),
                    frame.bytes_per_row(),
                    frame.is_bgra(),
                    self.jpeg_quality,
                ) {
                    return Ok(bytes);
                }
            }
            let (rgb, width, height) = downsample_strided_pixels_to_rgb(
                frame.as_bytes(),
                frame.width(),
                frame.height(),
                4,
                frame.bytes_per_row(),
                frame.is_bgra(),
                self.max_dimension,
            );
            return encode_rgb_jpeg(&rgb, width, height, self.jpeg_quality);
        }

        let monitors = xcap::Monitor::all().context("failed to enumerate displays via xcap")?;
        if monitors.is_empty() {
            return Err(anyhow!("no displays found"));
        }
        let chosen = select_monitor(&monitors, active_window);
        let rgba = chosen
            .capture_image()
            .context("failed to capture display image for OCR")?;
        let (orig_w, orig_h) = rgba.dimensions();
        let (rgb, width, height) = downsample_strided_pixels_to_rgb(
            rgba.as_raw(),
            orig_w,
            orig_h,
            4,
            orig_w as usize * 4,
            false,
            self.max_dimension,
        );
        encode_rgb_jpeg(&rgb, width, height, self.jpeg_quality)
    }
}

#[cfg(target_os = "macos")]
fn active_window_center(active_window: Option<&ActiveWindowInfo>) -> Option<(f64, f64)> {
    active_window.filter(|w| w.width > 0 && w.height > 0).map(|w| {
        (
            w.x as f64 + (w.width as f64 * 0.5),
            w.y as f64 + (w.height as f64 * 0.5),
        )
    })
}

impl ScreenCapturer for DefaultScreenCapturer {
    fn capture_active(&self, active_window: Option<&ActiveWindowInfo>) -> Result<CapturedFrame> {
        self.capture_active_with_exclusions(active_window, &[])
    }

    fn capture_active_with_exclusions(
        &self,
        active_window: Option<&ActiveWindowInfo>,
        excluded: &[ExcludedWindow],
    ) -> Result<CapturedFrame> {
        #[cfg(target_os = "macos")]
        {
            let excluded_ids: Vec<u32> = excluded
                .iter()
                .map(|w| w.window_id)
                .filter(|&id| id != 0)
                .collect();
            if let Some(frame) = crate::macos_ffi::macos_capture_display_bgra_excluding(
                active_window_center(active_window),
                self.max_dimension,
                &excluded_ids,
            ) {
                let raw = frame.as_bytes();
                let orig_w = frame.width();
                let orig_h = frame.height();
                let stride = frame.bytes_per_row();
                let is_bgra = frame.is_bgra();
                let image_hash =
                    compute_dhash_strided_pixels(raw, orig_w, orig_h, 4, stride, is_bgra);
                return self
                    .encode_captured_pixels(raw, orig_w, orig_h, stride, is_bgra, image_hash);
            }
        }

        let monitors = xcap::Monitor::all().context("failed to enumerate displays via xcap")?;
        if monitors.is_empty() {
            return Err(anyhow!("no displays found"));
        }
        let chosen = select_monitor(&monitors, active_window);
        let mut rgba = chosen
            .capture_image()
            .context("failed to capture display image (check Screen Recording permission)")?;
        let (orig_w, orig_h) = rgba.dimensions();
        let stride = orig_w as usize * 4;
        if !excluded.is_empty() {
            let mx = chosen.x().unwrap_or(0);
            let my = chosen.y().unwrap_or(0);
            let mw = chosen.width().unwrap_or(orig_w);
            let mh = chosen.height().unwrap_or(orig_h);
            mask_excluded_window_rects(
                rgba.as_mut(),
                orig_w,
                orig_h,
                stride,
                mx,
                my,
                mw,
                mh,
                excluded,
            );
        }
        let raw = rgba.as_raw();
        let image_hash = compute_dhash_strided_pixels(raw, orig_w, orig_h, 4, stride, false);
        self.encode_captured_pixels(raw, orig_w, orig_h, stride, false, image_hash)
    }

    fn capture_if_changed(
        &self,
        active_window: Option<&ActiveWindowInfo>,
        prev_hash: Option<u64>,
        hash_threshold: u32,
    ) -> Result<CaptureProbe> {
        self.capture_if_changed_with_exclusions(active_window, prev_hash, hash_threshold, &[])
    }

    fn capture_if_changed_with_exclusions(
        &self,
        active_window: Option<&ActiveWindowInfo>,
        prev_hash: Option<u64>,
        hash_threshold: u32,
        excluded: &[ExcludedWindow],
    ) -> Result<CaptureProbe> {
        #[cfg(target_os = "macos")]
        {
            const TIER0_PROBE_MAX_DIM: u32 = 128;
            let center = active_window_center(active_window);
            let excluded_ids: Vec<u32> = excluded
                .iter()
                .map(|w| w.window_id)
                .filter(|&id| id != 0)
                .collect();

            // Fast Tier-0 change probe: capture a tiny 128px GPU-downscaled frame (~64 KB vs
            // ~10.5 MB full-res) whenever we have a prior hash so unchanged background polls avoid
            // allocating/copying full 2048px BGRA buffers just to sample 144 dHash pixels.
            let mut probe_hash_override: Option<u64> = None;
            if let Some(prev) = prev_hash {
                if self.max_dimension > TIER0_PROBE_MAX_DIM {
                    if let Some(probe) = crate::macos_ffi::macos_capture_display_bgra_excluding(
                        center,
                        TIER0_PROBE_MAX_DIM,
                        &excluded_ids,
                    ) {
                        let p_hash = compute_dhash_strided_pixels(
                            probe.as_bytes(),
                            probe.width(),
                            probe.height(),
                            4,
                            probe.bytes_per_row(),
                            probe.is_bgra(),
                        );
                        if hamming_distance(prev, p_hash) < hash_threshold {
                            return Ok(CaptureProbe::Unchanged {
                                image_hash: p_hash,
                                width: probe.orig_width(),
                                height: probe.orig_height(),
                            });
                        }
                        // Store the 128px probe hash on the captured snapshot so subsequent
                        // 128px Tier-0 probes compare against an identically scaled hash (0 drift).
                        probe_hash_override = Some(p_hash);
                    }
                }
            }

            if let Some(frame) = crate::macos_ffi::macos_capture_display_bgra_excluding(
                center,
                self.max_dimension,
                &excluded_ids,
            ) {
                let raw = frame.as_bytes();
                let w = frame.width();
                let h = frame.height();
                let orig_w = frame.orig_width();
                let orig_h = frame.orig_height();
                let stride = frame.bytes_per_row();
                let is_bgra = frame.is_bgra();
                let image_hash = probe_hash_override.unwrap_or_else(|| {
                    compute_dhash_strided_pixels(raw, w, h, 4, stride, is_bgra)
                });

                if probe_hash_override.is_none() {
                    if let Some(prev) = prev_hash {
                        if hamming_distance(prev, image_hash) < hash_threshold {
                            return Ok(CaptureProbe::Unchanged {
                                image_hash,
                                width: orig_w,
                                height: orig_h,
                            });
                        }
                    }
                }

                let captured =
                    self.encode_captured_pixels(raw, w, h, stride, is_bgra, image_hash)?;
                return Ok(CaptureProbe::Captured(captured));
            }
        }

        let monitors = xcap::Monitor::all().context("failed to enumerate displays via xcap")?;
        if monitors.is_empty() {
            return Err(anyhow!("no displays found"));
        }
        let chosen = select_monitor(&monitors, active_window);
        let mut rgba = chosen
            .capture_image()
            .context("failed to capture display image (check Screen Recording permission)")?;
        let (orig_w, orig_h) = rgba.dimensions();
        let stride = orig_w as usize * 4;
        if !excluded.is_empty() {
            let mx = chosen.x().unwrap_or(0);
            let my = chosen.y().unwrap_or(0);
            let mw = chosen.width().unwrap_or(orig_w);
            let mh = chosen.height().unwrap_or(orig_h);
            mask_excluded_window_rects(
                rgba.as_mut(),
                orig_w,
                orig_h,
                stride,
                mx,
                my,
                mw,
                mh,
                excluded,
            );
        }
        let raw = rgba.as_raw();
        let image_hash = compute_dhash_strided_pixels(raw, orig_w, orig_h, 4, stride, false);

        if let Some(prev) = prev_hash {
            if hamming_distance(prev, image_hash) < hash_threshold {
                return Ok(CaptureProbe::Unchanged {
                    image_hash,
                    width: orig_w,
                    height: orig_h,
                });
            }
        }

        let frame = self.encode_captured_pixels(raw, orig_w, orig_h, stride, false, image_hash)?;
        Ok(CaptureProbe::Captured(frame))
    }
}

/// Fast screenshot capture of the active display as PNG bytes for direct clipboard image paste.
/// Uses single-pass integer BGRA/RGBA->RGB downsampling and fast PNG compression for crisp text.
pub fn capture_screen_png(
    active_window: Option<&ActiveWindowInfo>,
    max_dimension: u32,
) -> Result<(Vec<u8>, u32, u32, Option<String>)> {
    capture_screen_png_excluding(active_window, max_dimension, &[])
}

pub fn capture_screen_png_excluding(
    active_window: Option<&ActiveWindowInfo>,
    max_dimension: u32,
    excluded: &[ExcludedWindow],
) -> Result<(Vec<u8>, u32, u32, Option<String>)> {
    #[cfg(target_os = "macos")]
    let macos_rgb = {
        let excluded_ids: Vec<u32> = excluded
            .iter()
            .map(|w| w.window_id)
            .filter(|&id| id != 0)
            .collect();
        crate::macos_ffi::macos_capture_display_bgra_excluding(
            active_window_center(active_window),
            max_dimension,
            &excluded_ids,
        )
        .map(|frame| {
            downsample_strided_pixels_to_rgb(
                frame.as_bytes(),
                frame.width(),
                frame.height(),
                4,
                frame.bytes_per_row(),
                frame.is_bgra(),
                max_dimension,
            )
        })
    };
    #[cfg(not(target_os = "macos"))]
    let macos_rgb: Option<(Vec<u8>, u32, u32)> = None;

    let (rgb, width, height) = if let Some(res) = macos_rgb {
        res
    } else {
        let monitors = xcap::Monitor::all().context("failed to enumerate displays via xcap")?;
        if monitors.is_empty() {
            return Err(anyhow!("no displays found"));
        }
        let chosen = select_monitor(&monitors, active_window);
        let mut rgba = chosen
            .capture_image()
            .context("failed to capture display image (check Screen Recording permission)")?;
        let (orig_w, orig_h) = rgba.dimensions();
        if !excluded.is_empty() {
            let mx = chosen.x().unwrap_or(0);
            let my = chosen.y().unwrap_or(0);
            let mw = chosen.width().unwrap_or(orig_w);
            let mh = chosen.height().unwrap_or(orig_h);
            mask_excluded_window_rects(
                rgba.as_mut(),
                orig_w,
                orig_h,
                orig_w as usize * 4,
                mx,
                my,
                mw,
                mh,
                excluded,
            );
        }
        downsample_pixels_to_rgb(rgba.as_raw(), orig_w, orig_h, 4, max_dimension)
    };

    let mut png_bytes = Vec::with_capacity((width as usize * height as usize) / 2);
    {
        use image::codecs::png::{CompressionType, FilterType as PngFilter, PngEncoder};
        use image::ImageEncoder;
        let encoder = PngEncoder::new_with_quality(
            &mut png_bytes,
            CompressionType::Fast,
            PngFilter::Sub,
        );
        encoder
            .write_image(&rgb, width, height, image::ExtendedColorType::Rgb8)
            .context("failed to encode screenshot PNG")?;
    }

    let snapshot_dir = dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(shared_types::brand::APP_SLUG)
        .join("snapshots");
    let saved_path = if create_private_dir_all(&snapshot_dir).is_ok() {
        let latest = snapshot_dir.join("latest.png");
        let latest_tmp = snapshot_dir.join(format!(".latest-{}.png.tmp", uuid::Uuid::new_v4()));
        if write_private_bytes(&latest_tmp, &png_bytes).is_ok()
            && std::fs::rename(&latest_tmp, &latest).is_ok()
        {
            Some(latest.to_string_lossy().into_owned())
        } else {
            let _ = std::fs::remove_file(&latest_tmp);
            None
        }
    } else {
        None
    };

    Ok((png_bytes, width, height, saved_path))
}

/// Ultra-fast live preview capture: grabs the active display and downsamples directly
/// BGRA/RGBA->440px RGB via integer bilinear interpolation (zero intermediate full-res copies,
/// no disk I/O, no full-res encode, no OCR).
pub fn capture_fast_preview(active_window: Option<&ActiveWindowInfo>) -> Result<(String, u32, u32)> {
    capture_fast_preview_excluding(active_window, &[])
}

pub fn capture_fast_preview_excluding(
    active_window: Option<&ActiveWindowInfo>,
    excluded: &[ExcludedWindow],
) -> Result<(String, u32, u32)> {
    #[cfg(target_os = "macos")]
    {
        let excluded_ids: Vec<u32> = excluded
            .iter()
            .map(|w| w.window_id)
            .filter(|&id| id != 0)
            .collect();
        if let Some(frame) = crate::macos_ffi::macos_capture_display_bgra_excluding(
            active_window_center(active_window),
            440,
            &excluded_ids,
        ) {
            let orig_w = frame.orig_width();
            let orig_h = frame.orig_height();
            let (thumb_rgb, tw, th) = downsample_strided_pixels_to_rgb(
                frame.as_bytes(),
                frame.width(),
                frame.height(),
                4,
                frame.bytes_per_row(),
                frame.is_bgra(),
                440,
            );
            let thumb_b64 = encode_rgb_jpeg_base64(&thumb_rgb, tw, th, 72)
                .ok_or_else(|| anyhow!("failed to encode preview thumbnail"))?;
            return Ok((thumb_b64, orig_w, orig_h));
        }
    }

    let monitors = xcap::Monitor::all().context("failed to enumerate displays via xcap")?;
    if monitors.is_empty() {
        return Err(anyhow!("no displays found"));
    }

    let chosen = select_monitor(&monitors, active_window);
    let mut rgba = chosen
        .capture_image()
        .context("failed to capture display image (check Screen Recording permission)")?;
    let (orig_w, orig_h) = rgba.dimensions();
    if !excluded.is_empty() {
        let mx = chosen.x().unwrap_or(0);
        let my = chosen.y().unwrap_or(0);
        let mw = chosen.width().unwrap_or(orig_w);
        let mh = chosen.height().unwrap_or(orig_h);
        mask_excluded_window_rects(
            rgba.as_mut(),
            orig_w,
            orig_h,
            orig_w as usize * 4,
            mx,
            my,
            mw,
            mh,
            excluded,
        );
    }
    let (thumb_rgb, tw, th) = downsample_pixels_to_rgb(rgba.as_raw(), orig_w, orig_h, 4, 440);
    let thumb_b64 = encode_rgb_jpeg_base64(&thumb_rgb, tw, th, 72)
        .ok_or_else(|| anyhow!("failed to encode preview thumbnail"))?;
    Ok((thumb_b64, orig_w, orig_h))
}

fn encode_rgb_jpeg(rgb: &[u8], w: u32, h: u32, quality: u8) -> Result<Vec<u8>> {
    if w == 0 || h == 0 || rgb.len() < (w as usize) * (h as usize) * 3 {
        return Err(anyhow!("invalid RGB buffer for JPEG encoding"));
    }
    #[cfg(target_os = "macos")]
    if let Some(bytes) = crate::macos_ffi::macos_encode_rgb_jpeg(rgb, w, h, quality) {
        return Ok(bytes);
    }

    let mut cursor = Cursor::new(Vec::with_capacity((w as usize * h as usize) / 4));
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut cursor, quality);
    encoder
        .encode(rgb, w, h, image::ExtendedColorType::Rgb8)
        .context("failed to encode screenshot JPEG")?;
    Ok(cursor.into_inner())
}

fn encode_rgb_jpeg_base64(rgb: &[u8], w: u32, h: u32, quality: u8) -> Option<String> {
    let bytes = encode_rgb_jpeg(rgb, w, h, quality).ok()?;
    Some(base64::engine::general_purpose::STANDARD.encode(bytes))
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn encode_thumbnail_base64_from_strided(
    pixels: &[u8],
    w: u32,
    h: u32,
    bpp: usize,
    row_stride: usize,
    is_bgra: bool,
    max_dim: u32,
    quality: u8,
) -> Option<String> {
    if w == 0 || h == 0 {
        return None;
    }
    if (max_dim == 0 || (w <= max_dim && h <= max_dim)) && bpp == 4 {
        if let Some(bytes) = crate::macos_ffi::macos_encode_strided_rgba_jpeg(
            pixels, w, h, row_stride, is_bgra, quality,
        ) {
            return Some(base64::engine::general_purpose::STANDARD.encode(bytes));
        }
    }
    let (thumb_rgb, tw, th) =
        downsample_strided_pixels_to_rgb(pixels, w, h, bpp, row_stride, is_bgra, max_dim);
    encode_rgb_jpeg_base64(&thumb_rgb, tw, th, quality)
}

fn encode_thumbnail_base64_from_rgb(
    rgb: &[u8],
    w: u32,
    h: u32,
    max_dim: u32,
    quality: u8,
) -> Option<String> {
    if w == 0 || h == 0 {
        return None;
    }
    if max_dim == 0 || (w <= max_dim && h <= max_dim) {
        return encode_rgb_jpeg_base64(rgb, w, h, quality);
    }
    let (thumb_rgb, tw, th) = downsample_pixels_to_rgb(rgb, w, h, 3, max_dim);
    encode_rgb_jpeg_base64(&thumb_rgb, tw, th, quality)
}

/// Single-pass integer bilinear downsampler converting packed RGB (`bpp=3`) or RGBA (`bpp=4`)
/// directly into packed RGB24 (`Vec<u8>`) with zero float math and zero intermediate buffers.
pub fn downsample_pixels_to_rgb(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    bpp: usize,
    max_dim: u32,
) -> (Vec<u8>, u32, u32) {
    downsample_strided_pixels_to_rgb(src, src_w, src_h, bpp, src_w as usize * bpp, false, max_dim)
}

/// Stride- and channel-order-aware single-pass integer bilinear downsampler supporting both
/// RGB/RGBA (`is_bgra = false`) and native macOS CGImage BGRA (`is_bgra = true`) with padded rows.
pub fn downsample_strided_pixels_to_rgb(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    bpp: usize,
    src_stride: usize,
    is_bgra: bool,
    max_dim: u32,
) -> (Vec<u8>, u32, u32) {
    if src_w == 0 || src_h == 0 || (bpp != 3 && bpp != 4) {
        return (Vec::new(), 0, 0);
    }
    let sw = src_w as usize;
    let sh = src_h as usize;
    let min_row = sw * bpp;
    if src_stride < min_row {
        return (Vec::new(), 0, 0);
    }
    let required = (sh - 1) * src_stride + min_row;
    if src.len() < required {
        return (Vec::new(), 0, 0);
    }

    let (r_off, g_off, b_off) = if is_bgra { (2, 1, 0) } else { (0, 1, 2) };

    if max_dim == 0 || (src_w <= max_dim && src_h <= max_dim) {
        if bpp == 3 && !is_bgra && src_stride == min_row {
            return (src[..sw * sh * 3].to_vec(), src_w, src_h);
        }
        let mut out = vec![0u8; sw * sh * 3];
        match (bpp, is_bgra) {
            (4, true) => {
                for y in 0..sh {
                    let row = &src[y * src_stride..y * src_stride + min_row];
                    let dst_row = &mut out[y * sw * 3..(y + 1) * sw * 3];
                    for (dst, px) in dst_row.as_chunks_mut::<3>().0.iter_mut().zip(row.as_chunks::<4>().0) {
                        dst[0] = px[2];
                        dst[1] = px[1];
                        dst[2] = px[0];
                    }
                }
            }
            (4, false) => {
                for y in 0..sh {
                    let row = &src[y * src_stride..y * src_stride + min_row];
                    let dst_row = &mut out[y * sw * 3..(y + 1) * sw * 3];
                    for (dst, px) in dst_row.as_chunks_mut::<3>().0.iter_mut().zip(row.as_chunks::<4>().0) {
                        dst[0] = px[0];
                        dst[1] = px[1];
                        dst[2] = px[2];
                    }
                }
            }
            (_, true) => {
                for y in 0..sh {
                    let row = &src[y * src_stride..y * src_stride + min_row];
                    let dst_row = &mut out[y * sw * 3..(y + 1) * sw * 3];
                    for (dst, px) in dst_row.as_chunks_mut::<3>().0.iter_mut().zip(row.as_chunks::<3>().0) {
                        dst[0] = px[2];
                        dst[1] = px[1];
                        dst[2] = px[0];
                    }
                }
            }
            (_, false) => {
                for y in 0..sh {
                    let row = &src[y * src_stride..y * src_stride + min_row];
                    let dst_row = &mut out[y * sw * 3..(y + 1) * sw * 3];
                    dst_row.copy_from_slice(row);
                }
            }
        }
        return (out, src_w, src_h);
    }

    let (dst_w, dst_h) = if src_w >= src_h {
        let h = ((src_h as u64 * max_dim as u64 + (src_w as u64 / 2)) / src_w as u64).max(1) as u32;
        (max_dim, h)
    } else {
        let w = ((src_w as u64 * max_dim as u64 + (src_h as u64 / 2)) / src_h as u64).max(1) as u32;
        (w, max_dim)
    };

    let dw = dst_w as usize;
    let dh = dst_h as usize;

    // Precompute column byte offsets and 8-bit fixed-point horizontal weights [0..=256].
    let mut x_table: Vec<(usize, usize, u32)> = Vec::with_capacity(dw);
    for dx in 0..dw {
        // Center-aligned coordinate mapping: ((dx + 0.5) * sw / dw) - 0.5 in 8-bit fixed point.
        let num = (2 * dx + 1) as u64 * sw as u64 * 128;
        let scaled = num / dw as u64;
        let pos_fp = scaled.saturating_sub(128).min(((sw - 1) as u64) * 256);
        let x0 = (pos_fp >> 8) as usize;
        let x1 = (x0 + 1).min(sw - 1);
        let fx = (pos_fp & 0xFF) as u32;
        x_table.push((x0 * bpp, x1 * bpp, fx));
    }

    let mut out = vec![0u8; dw * dh * 3];
    for dy in 0..dh {
        let num = (2 * dy + 1) as u64 * sh as u64 * 128;
        let scaled = num / dh as u64;
        let pos_fp = scaled.saturating_sub(128).min(((sh - 1) as u64) * 256);
        let y0 = (pos_fp >> 8) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = (pos_fp & 0xFF) as u32;
        let inv_fy = 256 - fy;

        let row0 = &src[y0 * src_stride..y0 * src_stride + min_row];
        let row1 = &src[y1 * src_stride..y1 * src_stride + min_row];
        let dst_row = &mut out[dy * dw * 3..(dy + 1) * dw * 3];

        for (dx, &(ox0, ox1, fx)) in x_table.iter().enumerate() {
            let inv_fx = 256 - fx;
            let w00 = inv_fx * inv_fy;
            let w10 = fx * inv_fy;
            let w01 = inv_fx * fy;
            let w11 = fx * fy;

            let r = (row0[ox0 + r_off] as u32 * w00
                + row0[ox1 + r_off] as u32 * w10
                + row1[ox0 + r_off] as u32 * w01
                + row1[ox1 + r_off] as u32 * w11
                + 32768)
                >> 16;
            let g = (row0[ox0 + g_off] as u32 * w00
                + row0[ox1 + g_off] as u32 * w10
                + row1[ox0 + g_off] as u32 * w01
                + row1[ox1 + g_off] as u32 * w11
                + 32768)
                >> 16;
            let b = (row0[ox0 + b_off] as u32 * w00
                + row0[ox1 + b_off] as u32 * w10
                + row1[ox0 + b_off] as u32 * w01
                + row1[ox1 + b_off] as u32 * w11
                + 32768)
                >> 16;

            let o = dx * 3;
            dst_row[o] = r as u8;
            dst_row[o + 1] = g as u8;
            dst_row[o + 2] = b as u8;
        }
    }

    (out, dst_w, dst_h)
}

/// Encodes a compact JPEG thumbnail suitable for rendering live "What I See" previews in the HUD.
pub fn encode_thumbnail_base64(img: &DynamicImage, max_dim: u32, quality: u8) -> Option<String> {
    let (w, h) = img.dimensions();
    match img {
        DynamicImage::ImageRgb8(buf) => {
            encode_thumbnail_base64_from_rgb(buf.as_raw(), w, h, max_dim, quality)
        }
        DynamicImage::ImageRgba8(buf) => {
            let (rgb, tw, th) = downsample_pixels_to_rgb(buf.as_raw(), w, h, 4, max_dim);
            encode_rgb_jpeg_base64(&rgb, tw, th, quality)
        }
        _ => {
            let rgb = img.to_rgb8();
            encode_thumbnail_base64_from_rgb(rgb.as_raw(), w, h, max_dim, quality)
        }
    }
}

/// Computes a 64-bit difference hash (dHash) directly from packed RGB (`bpp=3`) or RGBA (`bpp=4`)
/// pixel bytes by sampling a 2x2 sub-grid inside each of the 9x8 cells (~2µs on 5K frames,
/// ~10,000x faster than resizing the full image).
pub fn compute_dhash_pixels(pixels: &[u8], width: u32, height: u32, bpp: usize) -> u64 {
    compute_dhash_strided_pixels(pixels, width, height, bpp, width as usize * bpp, false)
}

/// Stride- and channel-order-aware 64-bit dHash supporting padded BGRA framebuffers directly.
pub fn compute_dhash_strided_pixels(
    pixels: &[u8],
    width: u32,
    height: u32,
    bpp: usize,
    row_stride: usize,
    is_bgra: bool,
) -> u64 {
    if width == 0 || height == 0 || (bpp != 3 && bpp != 4) {
        return 0;
    }
    let w = width as usize;
    let h = height as usize;
    let min_row = w * bpp;
    if row_stride < min_row {
        return 0;
    }
    let required = (h - 1) * row_stride + min_row;
    if pixels.len() < required {
        return 0;
    }

    let (r_off, g_off, b_off) = if is_bgra { (2, 1, 0) } else { (0, 1, 2) };
    let mut grid = [0u16; 9 * 8];
    for gy in 0..8usize {
        let y_a = ((gy * 4 + 1) * h / 32).min(h - 1);
        let y_b = ((gy * 4 + 3) * h / 32).min(h - 1);
        let row_a = &pixels[y_a * row_stride..y_a * row_stride + min_row];
        let row_b = &pixels[y_b * row_stride..y_b * row_stride + min_row];

        for gx in 0..9usize {
            let x_a = ((gx * 4 + 1) * w / 36).min(w - 1) * bpp;
            let x_b = ((gx * 4 + 3) * w / 36).min(w - 1) * bpp;

            let l0 = (77u32 * row_a[x_a + r_off] as u32
                + 150u32 * row_a[x_a + g_off] as u32
                + 29u32 * row_a[x_a + b_off] as u32)
                >> 8;
            let l1 = (77u32 * row_a[x_b + r_off] as u32
                + 150u32 * row_a[x_b + g_off] as u32
                + 29u32 * row_a[x_b + b_off] as u32)
                >> 8;
            let l2 = (77u32 * row_b[x_a + r_off] as u32
                + 150u32 * row_b[x_a + g_off] as u32
                + 29u32 * row_b[x_a + b_off] as u32)
                >> 8;
            let l3 = (77u32 * row_b[x_b + r_off] as u32
                + 150u32 * row_b[x_b + g_off] as u32
                + 29u32 * row_b[x_b + b_off] as u32)
                >> 8;

            grid[gy * 9 + gx] = ((l0 + l1 + l2 + l3) >> 2) as u16;
        }
    }

    let mut hash: u64 = 0;
    let mut bit = 0;
    for y in 0..8usize {
        for x in 0..8usize {
            if grid[y * 9 + x] > grid[y * 9 + x + 1] {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}

/// Computes a 64-bit difference hash (dHash) over a 9x8 grayscale downsample.
/// Fast (~2µs) and robust to minor compression or subpixel jitter.
pub fn compute_dhash(img: &DynamicImage) -> u64 {
    let (w, h) = img.dimensions();
    match img {
        DynamicImage::ImageRgb8(buf) => compute_dhash_pixels(buf.as_raw(), w, h, 3),
        DynamicImage::ImageRgba8(buf) => compute_dhash_pixels(buf.as_raw(), w, h, 4),
        _ => {
            let rgb = img.to_rgb8();
            compute_dhash_pixels(rgb.as_raw(), w, h, 3)
        }
    }
}

pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

fn prune_old_files(dir: &Path, keep: usize) {
    prune_old_files_with_prefix(dir, "snap-", keep);
}

fn prune_old_files_with_prefix(dir: &Path, prefix: &str, keep: usize) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<(PathBuf, std::time::SystemTime)> = entries
        .flatten()
        .filter_map(|e| {
            let path = e.path();
            let name = path.file_name()?.to_string_lossy();
            if !name.starts_with(prefix) || !name.ends_with(".jpg") {
                return None;
            }
            let modified = e.metadata().ok()?.modified().ok()?;
            Some((path, modified))
        })
        .collect();

    if files.len() <= keep {
        return;
    }
    files.sort_by_key(|(_, m)| *m);
    let to_remove = files.len() - keep;
    for (path, _) in files.into_iter().take(to_remove) {
        let _ = std::fs::remove_file(path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};

    #[test]
    fn dhash_identical_images_have_zero_distance() {
        let img1 = DynamicImage::ImageRgb8(ImageBuffer::from_fn(64, 64, |x, y| {
            Rgb([(x * 4) as u8, (y * 4) as u8, 128])
        }));
        let img2 = img1.clone();
        assert_eq!(hamming_distance(compute_dhash(&img1), compute_dhash(&img2)), 0);
    }

    #[test]
    fn dhash_inverted_gradient_has_large_distance() {
        let img1 = DynamicImage::ImageRgb8(ImageBuffer::from_fn(64, 64, |x, _| {
            Rgb([(x * 4) as u8, (x * 4) as u8, (x * 4) as u8])
        }));
        let img2 = DynamicImage::ImageRgb8(ImageBuffer::from_fn(64, 64, |x, _| {
            let v = 255 - (x * 4) as u8;
            Rgb([v, v, v])
        }));
        assert!(hamming_distance(compute_dhash(&img1), compute_dhash(&img2)) >= 32);
    }

    #[test]
    fn thumbnail_encoder_produces_valid_base64_jpeg() {
        let img = DynamicImage::ImageRgb8(ImageBuffer::from_fn(800, 600, |x, y| {
            Rgb([(x % 256) as u8, (y % 256) as u8, 90])
        }));
        let b64 = encode_thumbnail_base64(&img, 380, 68).expect("thumbnail encoded");
        let raw = base64::engine::general_purpose::STANDARD
            .decode(&b64)
            .expect("valid base64");
        assert!(raw.len() > 2 && raw[0] == 0xFF && raw[1] == 0xD8);
    }

    #[test]
    fn downsample_rgba_preserves_aspect_and_flat_color() {
        let w = 1920u32;
        let h = 1080u32;
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for px in rgba.as_chunks_mut::<4>().0 {
            px[0] = 42;
            px[1] = 128;
            px[2] = 210;
            px[3] = 255;
        }
        let (rgb, dw, dh) = downsample_pixels_to_rgb(&rgba, w, h, 4, 480);
        assert_eq!((dw, dh), (480, 270));
        assert_eq!(rgb.len(), (dw * dh * 3) as usize);
        assert_eq!(&rgb[0..3], &[42, 128, 210]);
        assert_eq!(&rgb[rgb.len() - 3..], &[42, 128, 210]);
    }

    #[test]
    fn strided_bgra_dhash_and_downsample_match_packed_rgba() {
        let w = 137u32;
        let h = 91u32;
        let row_pad = 32usize;
        let stride = w as usize * 4 + row_pad;
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        let mut bgra = vec![0xAAu8; h as usize * stride];

        for y in 0..h as usize {
            for x in 0..w as usize {
                let r = ((x * 3 + y * 5) % 256) as u8;
                let g = ((x * 7 + y * 2) % 256) as u8;
                let b = ((x * 11 + y * 13) % 256) as u8;
                let ro = (y * w as usize + x) * 4;
                rgba[ro] = r;
                rgba[ro + 1] = g;
                rgba[ro + 2] = b;
                rgba[ro + 3] = 255;

                let bo = y * stride + x * 4;
                bgra[bo] = b;
                bgra[bo + 1] = g;
                bgra[bo + 2] = r;
                bgra[bo + 3] = 255;
            }
        }

        let h_rgba = compute_dhash_pixels(&rgba, w, h, 4);
        let h_bgra = compute_dhash_strided_pixels(&bgra, w, h, 4, stride, true);
        assert_eq!(h_rgba, h_bgra);

        let (rgb_a, wa, ha) = downsample_pixels_to_rgb(&rgba, w, h, 4, 64);
        let (rgb_b, wb, hb) = downsample_strided_pixels_to_rgb(&bgra, w, h, 4, stride, true, 64);
        assert_eq!((wa, ha), (wb, hb));
        assert_eq!(rgb_a, rgb_b);

        // Also test non-downscaled copy path (max_dim > w, h)
        let (rgb_full_a, wfa, hfa) = downsample_pixels_to_rgb(&rgba, w, h, 4, 0);
        let (rgb_full_b, wfb, hfb) =
            downsample_strided_pixels_to_rgb(&bgra, w, h, 4, stride, true, 0);
        assert_eq!((wfa, hfa), (wfb, hfb));
        assert_eq!(rgb_full_a, rgb_full_b);
    }

    #[test]
    fn select_best_window_matches_by_id_app_and_title() {
        let windows = vec![
            VisibleWindowInfo {
                window_id: 101,
                pid: 10,
                app_name: "Orca".into(),
                window_title: "computer-hud".into(),
                width: 1920,
                height: 1000,
                is_focused: true,
                ..Default::default()
            },
            VisibleWindowInfo {
                window_id: 202,
                pid: 20,
                app_name: "Google Chrome".into(),
                window_title: "Docs — Astro".into(),
                width: 900,
                height: 700,
                ..Default::default()
            },
            VisibleWindowInfo {
                window_id: 203,
                pid: 20,
                app_name: "Google Chrome".into(),
                window_title: "Computer HUD — Open-Source Landing Page".into(),
                width: 1440,
                height: 900,
                ..Default::default()
            },
        ];

        // Exact windowId match
        let by_id = WindowCaptureSelector {
            window_id: Some(202),
            ..Default::default()
        };
        assert_eq!(select_best_window_index(&windows, &by_id), Some(1));

        // Unknown windowId never falls back to another window
        let missing_id = WindowCaptureSelector {
            window_id: Some(999),
            app_name: Some("Google Chrome".into()),
            ..Default::default()
        };
        assert_eq!(select_best_window_index(&windows, &missing_id), None);

        // App-only match picks largest main Chrome window
        let by_app = WindowCaptureSelector {
            app_name: Some("chrome".into()),
            ..Default::default()
        };
        assert_eq!(select_best_window_index(&windows, &by_app), Some(2));

        // Combined app + title match narrows to the exact tab/window
        let by_both = WindowCaptureSelector {
            app_name: Some("chrome".into()),
            title: Some("astro".into()),
            ..Default::default()
        };
        assert_eq!(select_best_window_index(&windows, &by_both), Some(1));

        // Title-only match works across apps
        let by_title = WindowCaptureSelector {
            title: Some("landing page".into()),
            ..Default::default()
        };
        assert_eq!(select_best_window_index(&windows, &by_title), Some(2));

        // Non-matching combined filter returns None
        let no_match = WindowCaptureSelector {
            app_name: Some("Safari".into()),
            title: Some("landing page".into()),
            ..Default::default()
        };
        assert_eq!(select_best_window_index(&windows, &no_match), None);
    }

    #[test]
    #[ignore = "release performance benchmark"]
    fn bench_capture_hot_paths() {
        use std::hint::black_box;
        use std::time::Instant;

        // 5K Retina RGBA frame (5120x2880x4 = ~59 MB)
        let w = 5120u32;
        let h = 2880u32;
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for (i, chunk) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            chunk[0] = (i % 251) as u8;
            chunk[1] = ((i / 7) % 251) as u8;
            chunk[2] = ((i / 13) % 251) as u8;
            chunk[3] = 255;
        }
        let dyn_img = DynamicImage::ImageRgba8(
            image::RgbaImage::from_raw(w, h, rgba.clone()).expect("5k rgba"),
        );

        // 1. dHash: old DynamicImage::resize_exact(9, 8, Triangle) vs new compute_dhash_pixels
        let old_dhash_iters = 5u32;
        let t0 = Instant::now();
        let mut acc_old = 0u64;
        for _ in 0..old_dhash_iters {
            let small = dyn_img.resize_exact(9, 8, image::imageops::FilterType::Triangle).to_luma8();
            let mut hash = 0u64;
            for y in 0..8 {
                for x in 0..8 {
                    if small.get_pixel(x, y)[0] > small.get_pixel(x + 1, y)[0] {
                        hash |= 1u64 << (y * 8 + x);
                    }
                }
            }
            acc_old ^= black_box(hash);
        }
        let old_dhash_us = t0.elapsed().as_secs_f64() * 1e6 / old_dhash_iters as f64;

        let new_dhash_iters = 10_000u32;
        let t1 = Instant::now();
        let mut acc_new = 0u64;
        for _ in 0..new_dhash_iters {
            acc_new ^= black_box(compute_dhash_pixels(&rgba, w, h, 4));
        }
        let new_dhash_us = t1.elapsed().as_secs_f64() * 1e6 / new_dhash_iters as f64;
        println!(
            "BENCH dHash 5K RGBA: old={old_dhash_us:.1}us new={new_dhash_us:.3}us speedup={:.1}x (acc={acc_old:x}/{acc_new:x})",
            old_dhash_us / new_dhash_us.max(1e-6)
        );

        // 2. Downsample 5K RGBA -> 1280x720 RGB: old resize(Triangle)+to_rgb8 vs downsample_pixels_to_rgb
        let ds_iters = 5u32;
        let t2 = Instant::now();
        let mut len_old = 0usize;
        for _ in 0..ds_iters {
            let resized = dyn_img
                .resize(1280, 1280, image::imageops::FilterType::Triangle)
                .to_rgb8();
            len_old += black_box(resized.as_raw().len());
        }
        let old_ds_ms = t2.elapsed().as_secs_f64() * 1e3 / ds_iters as f64;

        let t3 = Instant::now();
        let mut len_new = 0usize;
        for _ in 0..ds_iters {
            let (rgb, _, _) = downsample_pixels_to_rgb(&rgba, w, h, 4, 1280);
            len_new += black_box(rgb.len());
        }
        let new_ds_ms = t3.elapsed().as_secs_f64() * 1e3 / ds_iters as f64;
        println!(
            "BENCH Downsample 5K->1280 RGB: old={old_ds_ms:.2}ms new={new_ds_ms:.2}ms speedup={:.1}x (lens={len_old}/{len_new})",
            old_ds_ms / new_ds_ms.max(1e-6)
        );
    }

    #[test]
    fn mask_excluded_window_rects_handles_hidpi_and_offset_display() {
        // Simulated 2x Retina display at logical (-100, 0, 20x10) => framebuffer 40x20.
        let (fw, fh) = (40u32, 20u32);
        let mut pixels = vec![200u8; (fw * fh * 4) as usize];
        let excluded = [ExcludedWindow {
            window_id: 42,
            x: -95, // logical offset +5 => pixel x=10
            y: 2,   // logical offset +2 => pixel y=4
            width: 5,  // pixel x=10..20
            height: 4, // pixel y=4..12
        }];
        mask_excluded_window_rects(
            &mut pixels,
            fw,
            fh,
            fw as usize * 4,
            -100,
            0,
            20,
            10,
            &excluded,
        );
        let px_at = |x: usize, y: usize| -> [u8; 4] {
            let idx = (y * fw as usize + x) * 4;
            [pixels[idx], pixels[idx + 1], pixels[idx + 2], pixels[idx + 3]]
        };
        assert_eq!(px_at(10, 4), [18, 18, 22, 255]);
        assert_eq!(px_at(19, 11), [18, 18, 22, 255]);
        assert_eq!(px_at(9, 4), [200, 200, 200, 200]);
        assert_eq!(px_at(20, 11), [200, 200, 200, 200]);
        assert_eq!(px_at(15, 12), [200, 200, 200, 200]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "live macOS WindowServer benchmark"]
    fn bench_macos_list_visible_windows() {
        use std::time::Instant;

        let t_old = Instant::now();
        let xcap_wins = xcap::Window::all().expect("xcap::Window::all");
        let raw_monitors = xcap::Monitor::all().unwrap_or_default();
        let monitors = snapshot_monitors(&raw_monitors);
        let old_list: Vec<VisibleWindowInfo> = xcap_wins
            .iter()
            .filter_map(|w| visible_window_from_xcap(w, &monitors, None))
            .collect();
        let old_ms = t_old.elapsed().as_secs_f64() * 1000.0;

        let t_new = Instant::now();
        let new_list = list_visible_windows(None).expect("list_visible_windows");
        let new_ms = t_new.elapsed().as_secs_f64() * 1000.0;

        let t_raw = Instant::now();
        let raw_native = crate::macos_ffi::macos_list_visible_windows().unwrap_or_default();
        let raw_ms = t_raw.elapsed().as_secs_f64() * 1000.0;

        let t_mon = Instant::now();
        let raw_m = xcap::Monitor::all().unwrap_or_default();
        let _ = snapshot_monitors(&raw_m);
        let mon_ms = t_mon.elapsed().as_secs_f64() * 1000.0;

        let t_warm = Instant::now();
        for _ in 0..5 {
            let _ = list_visible_windows(None).expect("warm list_visible_windows");
        }
        let warm_avg_ms = t_warm.elapsed().as_secs_f64() * 1000.0 / 5.0;

        println!(
            "BENCH list_visible_windows: old_xcap={old_ms:.2}ms ({} wins) new_cold={new_ms:.2}ms ({} wins) warm_avg={warm_avg_ms:.2}ms (raw_native={raw_ms:.2}ms [{}], monitors={mon_ms:.2}ms) speedup={:.1}x",
            old_list.len(),
            new_list.len(),
            raw_native.len(),
            old_ms / warm_avg_ms.max(0.01)
        );
        assert!(
            warm_avg_ms < old_ms,
            "native single-pass list_visible_windows ({warm_avg_ms:.2}ms) should be faster than xcap ({old_ms:.2}ms)"
        );
    }

    #[test]
    fn save_window_snapshot_sets_private_perms_and_prunes_old_files() {
        let dir = std::env::temp_dir().join(format!(
            "hud-win-snapshot-test-{}",
            uuid::Uuid::new_v4()
        ));
        let capturer = DefaultScreenCapturer::new(dir.clone());

        // Pre-seed 30 older win-*.jpg files and one unrelated file.
        create_private_dir_all(&dir).expect("create private dir");
        for i in 0..30u64 {
            let p = dir.join(format!("win-{:010}.jpg", 1_000_000 + i));
            std::fs::write(&p, b"old").expect("write old snapshot");
        }
        let unrelated = dir.join("latest.jpg");
        std::fs::write(&unrelated, b"keep").expect("write unrelated");

        let saved = capturer
            .save_window_snapshot(b"fresh-jpeg-bytes")
            .expect("save_window_snapshot");
        let saved_path = PathBuf::from(&saved);
        assert!(saved_path.exists());
        assert!(unrelated.exists(), "unrelated files must not be pruned");

        let win_count = std::fs::read_dir(&dir)
            .expect("read_dir")
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with("win-"))
            .count();
        assert_eq!(win_count, 24, "win-*.jpg snapshots should be capped at 24");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let file_mode = std::fs::metadata(&saved_path)
                .expect("metadata")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(file_mode, 0o600, "window snapshot file should be 0600");
            let dir_mode = std::fs::metadata(&dir)
                .expect("dir metadata")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(dir_mode, 0o700, "snapshot dir should be 0700");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_strided_rgba_and_bgra_jpeg_preserve_channel_order() {
        let w = 64u32;
        let h = 48u32;
        let stride = (w as usize * 4) + 32; // extra row padding bytes
        // Distinct asymmetric RGB(220, 40, 15) so any R/B swap fails loudly.
        let mut bgra = vec![0u8; stride * h as usize];
        let mut rgba = vec![0u8; stride * h as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let off = y * stride + x * 4;
                bgra[off] = 15;
                bgra[off + 1] = 40;
                bgra[off + 2] = 220;
                bgra[off + 3] = 255;

                rgba[off] = 220;
                rgba[off + 1] = 40;
                rgba[off + 2] = 15;
                rgba[off + 3] = 255;
            }
        }
        for (label, buf, is_bgra) in [("bgra", &bgra, true), ("rgba", &rgba, false)] {
            let jpeg = crate::macos_ffi::macos_encode_strided_rgba_jpeg(
                buf, w, h, stride, is_bgra, 95,
            )
            .unwrap_or_else(|| panic!("{label} JPEG encode failed"));
            let decoded = image::load_from_memory(&jpeg)
                .unwrap_or_else(|e| panic!("{label} decode failed: {e}"))
                .to_rgb8();
            assert_eq!(decoded.dimensions(), (w, h));
            let px = decoded.get_pixel(w / 2, h / 2);
            assert!(
                px[0] > 195 && px[1] < 65 && px[2] < 40,
                "{label} channel order wrong: got RGB=({}, {}, {})",
                px[0],
                px[1],
                px[2]
            );
        }
    }

    #[test]
    fn mask_excluded_window_rects_avoids_i32_overflow() {
        let mut pixels = vec![255u8; 4 * 4 * 4];
        let excluded = [ExcludedWindow {
            window_id: 99,
            x: i32::MAX - 10,
            y: 0,
            width: 500,
            height: 4,
        }];
        mask_excluded_window_rects(&mut pixels, 4, 4, 16, i32::MAX - 10, 0, 4, 4, &excluded);
        assert_eq!(&pixels[0..4], &[18, 18, 22, 255]);
    }

    #[test]
    fn save_snapshot_rapid_same_ms_calls_produce_unique_files_without_truncating_latest() {
        let dir = std::env::temp_dir().join(format!(
            "bugle-snap-unique-{}",
            uuid::Uuid::new_v4()
        ));
        let capturer = DefaultScreenCapturer::new(dir.clone());
        let p1 = capturer.save_snapshot(b"frame-one-bytes").unwrap();
        let p2 = capturer.save_snapshot(b"frame-two-bytes").unwrap();
        assert_ne!(p1, p2, "rapid snapshots must not collide on filename");
        assert_eq!(std::fs::read(&p1).unwrap(), b"frame-one-bytes");
        assert_eq!(std::fs::read(&p2).unwrap(), b"frame-two-bytes");
        assert_eq!(
            std::fs::read(dir.join("latest.jpg")).unwrap(),
            b"frame-two-bytes"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
