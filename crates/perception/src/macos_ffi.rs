#[cfg(target_os = "macos")]
use std::ffi::{c_char, c_int, c_void, CStr, CString};

#[cfg(target_os = "macos")]
pub type MacosAudioPcmCb = extern "C" fn(
    samples: *const f32,
    count: usize,
    sample_rate: u32,
    channels: u16,
    ctx: *mut c_void,
);

#[cfg(target_os = "macos")]
pub type MacosInteractionCb = extern "C" fn(kind: u32, x: f64, y: f64);

#[cfg(target_os = "macos")]
#[repr(C)]
struct HudMacosRawFrame {
    data: *const u8,
    data_len: usize,
    width: u32,
    height: u32,
    orig_width: u32,
    orig_height: u32,
    bytes_per_row: usize,
    is_bgra: bool,
    cf_data: *const c_void,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct HudMacosStealthReport {
    pub main_window_sharing_none: bool,
    pub all_app_windows_sharing_none: bool,
    pub dock_and_menu_hidden: bool,
    pub cg_onscreen_window_count: u32,
    pub cg_unprotected_window_count: u32,
    pub sck_checked: bool,
    pub sck_hidden: bool,
}

#[cfg(target_os = "macos")]
extern "C" {
    fn hud_free_string(ptr: *mut c_char);
    fn hud_free_bytes(ptr: *mut u8);
    fn hud_macos_is_secure_input_enabled() -> bool;
    fn hud_macos_interface_style_is_dark() -> i32;
    fn hud_macos_pid_bundle_id(pid: i32) -> *mut c_char;
    fn hud_configure_macos_window(
        ns_window_ptr: *mut c_void,
        exclude_from_capture: bool,
        all_spaces: bool,
    );
    fn hud_configure_macos_anchor_window(ns_window_ptr: *mut c_void, exclude_from_capture: bool);
    fn hud_show_macos_anchor_window(
        ns_window_ptr: *mut c_void,
        ax_x: f64,
        ax_y: f64,
        w: f64,
        h: f64,
        show_now: bool,
    );
    fn hud_set_macos_dock_icon_png(bytes: *const u8, len: usize);
    fn hud_verify_macos_stealth(
        ns_window_ptr: *mut c_void,
        out_report: *mut HudMacosStealthReport,
    );
    fn hud_check_screen_recording_permission() -> bool;
    fn hud_request_screen_recording_permission() -> bool;
    fn hud_check_accessibility_permission() -> bool;
    fn hud_request_accessibility_permission() -> bool;
    fn hud_check_microphone_permission() -> bool;
    fn hud_request_microphone_permission();
    fn hud_vision_ocr_image_bytes(bytes: *const u8, len: usize) -> *mut c_char;
    fn hud_vision_ocr_boxes_image_bytes(bytes: *const u8, len: usize) -> *mut c_char;
    fn hud_macos_display_bounds_for_point(
        has_point: bool,
        cx: f64,
        cy: f64,
        out_x: *mut f64,
        out_y: *mut f64,
        out_w: *mut f64,
        out_h: *mut f64,
    ) -> bool;
    fn hud_macos_focused_window(self_pid: i32) -> *mut c_char;
    fn hud_macos_computer_activity(self_pid: i32) -> *mut c_char;
    fn hud_macos_capture_display_bgra_excluding(
        has_point: bool,
        cx: f64,
        cy: f64,
        max_dim: u32,
        excluded_window_ids: *const u32,
        excluded_count: usize,
        out_frame: *mut HudMacosRawFrame,
    ) -> bool;
    fn hud_macos_list_app_windows(owner_substring: *const c_char) -> *mut c_char;
    fn hud_macos_list_visible_windows(self_pid: i32) -> *mut c_char;
    fn hud_macos_capture_window_bgra(
        window_id: u32,
        max_dim: u32,
        out_frame: *mut HudMacosRawFrame,
    ) -> bool;
    fn hud_macos_free_bgra_frame(cf_data: *const c_void);
    fn hud_macos_encode_rgb_jpeg(
        rgb: *const u8,
        width: u32,
        height: u32,
        quality: f32,
        out_len: *mut usize,
    ) -> *mut u8;
    fn hud_macos_encode_strided_rgba_jpeg(
        pixels: *const u8,
        width: u32,
        height: u32,
        bytes_per_row: usize,
        is_bgra: bool,
        quality: f32,
        out_len: *mut usize,
    ) -> *mut u8;
    #[cfg(test)]
    fn hud_ax_web_area_search_role_priority(role: *const c_char) -> i32;
    fn hud_ax_extract_focused_window(pid: i32, max_nodes: c_int, max_chars: c_int) -> *mut c_char;
    fn hud_ax_extract_window_by_id(
        pid: i32,
        window_id: u32,
        title_hint: *const c_char,
        max_nodes: c_int,
        max_chars: c_int,
        timeout_ms: c_int,
    ) -> *mut c_char;
    fn hud_ax_extract_app_windows(
        pid: i32,
        max_nodes_per_window: c_int,
        max_chars_per_window: c_int,
    ) -> *mut c_char;
    fn hud_ax_list_interactive_elements(pid: i32, max_nodes: c_int) -> *mut c_char;
    fn hud_ax_focused_context(pid: i32) -> *mut c_char;
    fn hud_ax_is_focused_element_editable(pid: i32) -> i32;
    fn hud_ax_selected_text(pid: i32) -> *mut c_char;
    fn hud_ax_canvas_terminal_selection_surface(
        pid: i32,
        down_x: f64,
        down_y: f64,
        up_x: f64,
        up_y: f64,
    ) -> bool;
    fn hud_macos_copy_selected_text_from_pid(target_pid: i32) -> *mut c_char;
    fn hud_macos_last_selection_gesture(
        out_down_x: *mut f64,
        out_down_y: *mut f64,
        out_up_x: *mut f64,
        out_up_y: *mut f64,
        out_click_count: *mut i32,
    ) -> bool;
    fn hud_ax_element_at_position(ax_x: f64, ax_y: f64, self_pid: i32) -> *mut c_char;
    fn hud_ax_text_at_position(ax_x: f64, ax_y: f64, self_pid: i32) -> *mut c_char;
    fn hud_macos_start_interaction_monitor(self_pid: i32, cb: MacosInteractionCb);
    fn hud_macos_speech_transcribe_wav(
        wav_path: *const c_char,
        locale_id: *const c_char,
    ) -> *mut c_char;
    fn hud_macos_activate_pid(target_pid: i32) -> bool;
    fn hud_macos_focus_window_by_title(target_pid: i32, title_contains: *const c_char) -> bool;
    fn hud_macos_paste_to_pid(target_pid: i32, press_enter: bool) -> bool;
    fn hud_macos_click_point(
        target_pid: i32,
        x: f64,
        y: f64,
        button: i32,
        click_count: i32,
    ) -> bool;
    fn hud_macos_scroll_at_point(target_pid: i32, x: f64, y: f64, delta_y: i32) -> bool;
    fn hud_macos_press_submit_key_to_pid(
        target_pid: i32,
        use_cmd_enter: bool,
        background_only: bool,
    ) -> bool;
    fn hud_macos_type_text_to_pid(target_pid: i32, utf8_text: *const c_char) -> bool;
    fn hud_macos_replace_tail_to_pid(
        target_pid: i32,
        backspace_count: u32,
        utf8_text: *const c_char,
    ) -> bool;
    fn hud_macos_seconds_since_last_user_input() -> f64;
    fn hud_macos_seconds_since_last_keyboard_or_scroll() -> f64;
    fn hud_macos_cursor_ax_position(out_x: *mut f64, out_y: *mut f64) -> bool;
    fn hud_macos_copy_text_to_clipboard(utf8_bytes: *const u8, len: usize) -> bool;
    fn hud_macos_copy_text_to_clipboard_transient(utf8_bytes: *const u8, len: usize) -> bool;
    fn hud_macos_system_audio_start(cb: MacosAudioPcmCb, ctx: *mut c_void) -> *mut c_char;
    fn hud_macos_system_audio_stop();
    fn hud_macos_system_audio_is_running() -> bool;
    fn hud_macos_system_audio_last_error() -> *mut c_char;
    fn hud_macos_system_audio_backend_name() -> *const c_char;
    fn hud_macos_coreml_speaker_load(model_path: *const c_char) -> *mut c_char;
    fn hud_macos_coreml_speaker_input_spec(
        out_rank: *mut i32,
        out_frames: *mut i32,
        out_bins: *mut i32,
    );
    fn hud_macos_coreml_speaker_embed(
        pcm: *const f32,
        pcm_len: usize,
        out_emb: *mut f32,
        max_out_len: usize,
    ) -> i32;
    fn hud_macos_coreml_speaker_embed_pcm_fbank(
        pcm: *const f32,
        pcm_len: usize,
        target_frames: usize,
        out_emb: *mut f32,
        max_out_len: usize,
    ) -> i32;
    fn hud_tts_speak_chunk(utf8_text: *const c_char, rate_multiplier: f32) -> bool;
    fn hud_tts_stop();
    fn hud_tts_is_speaking() -> bool;
    fn hud_tts_ms_since_last_speech() -> i64;
}

/// # Safety
/// `ns_window_ptr` must be a valid pointer to a live `NSWindow` instance (or null).
#[cfg(target_os = "macos")]
pub unsafe fn configure_macos_window(
    ns_window_ptr: *mut c_void,
    exclude_from_capture: bool,
    all_spaces: bool,
) {
    hud_configure_macos_window(ns_window_ptr, exclude_from_capture, all_spaces);
}

/// # Safety
/// `ns_window_ptr` must be a valid pointer to a live `NSWindow` instance (or null).
#[cfg(target_os = "macos")]
pub unsafe fn configure_macos_anchor_window(
    ns_window_ptr: *mut c_void,
    exclude_from_capture: bool,
) {
    hud_configure_macos_anchor_window(ns_window_ptr, exclude_from_capture);
}

/// # Safety
/// `ns_window_ptr` must be a valid pointer to a live `NSWindow` instance (or null).
#[cfg(target_os = "macos")]
pub unsafe fn show_macos_anchor_window(
    ns_window_ptr: *mut c_void,
    ax_x: f64,
    ax_y: f64,
    w: f64,
    h: f64,
    show_now: bool,
) {
    hud_show_macos_anchor_window(ns_window_ptr, ax_x, ax_y, w, h, show_now);
}

#[cfg(target_os = "macos")]
pub fn set_macos_dock_icon_png(png_bytes: &[u8]) {
    if png_bytes.is_empty() {
        return;
    }
    unsafe {
        hud_set_macos_dock_icon_png(png_bytes.as_ptr(), png_bytes.len());
    }
}

/// # Safety
/// `ns_window_ptr` must be a valid pointer to a live `NSWindow` instance (or null).
#[cfg(target_os = "macos")]
pub unsafe fn verify_macos_stealth(ns_window_ptr: *mut c_void) -> HudMacosStealthReport {
    let mut report = HudMacosStealthReport::default();
    hud_verify_macos_stealth(ns_window_ptr, &mut report);
    report
}

#[cfg(target_os = "macos")]
pub fn check_screen_recording() -> bool {
    unsafe { hud_check_screen_recording_permission() }
}

#[cfg(target_os = "macos")]
pub fn request_screen_recording() -> bool {
    unsafe { hud_request_screen_recording_permission() }
}

#[cfg(target_os = "macos")]
pub fn check_accessibility() -> bool {
    unsafe { hud_check_accessibility_permission() }
}

#[cfg(target_os = "macos")]
pub fn request_accessibility() -> bool {
    unsafe { hud_request_accessibility_permission() }
}

#[cfg(target_os = "macos")]
pub fn check_microphone() -> bool {
    unsafe { hud_check_microphone_permission() }
}

/// Fast (<10 µs) in-process macOS global appearance check (`Some(true)` = dark,
/// `Some(false)` = light, `None` = unavailable).
#[cfg(target_os = "macos")]
pub fn macos_interface_style_is_dark() -> Option<bool> {
    match unsafe { hud_macos_interface_style_is_dark() } {
        1 => Some(true),
        0 => Some(false),
        _ => None,
    }
}

#[cfg(target_os = "macos")]
pub fn request_microphone() {
    unsafe { hud_request_microphone_permission() }
}

#[cfg(target_os = "macos")]
static VISION_OCR_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(target_os = "macos")]
pub fn vision_ocr(image_bytes: &[u8]) -> Option<String> {
    if image_bytes.is_empty() {
        return None;
    }
    // Serialize Apple Vision OCR passes across background Dashcam, speculative prewarm,
    // and foreground Ask threads so concurrent `VNRecognizeTextRequest` calls never
    // saturate the Neural Engine/GPU and stall each other for 10+ seconds.
    let _ocr_guard = VISION_OCR_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    unsafe {
        let ptr = hud_vision_ocr_image_bytes(image_bytes.as_ptr(), image_bytes.len());
        if ptr.is_null() {
            return None;
        }
        let result = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        hud_free_string(ptr);
        if result.trim().is_empty() {
            None
        } else {
            Some(result)
        }
    }
}

#[cfg(target_os = "macos")]
pub fn macos_focused_window(self_pid: u32) -> Option<String> {
    unsafe {
        let ptr = hud_macos_focused_window(self_pid as i32);
        if ptr.is_null() {
            return None;
        }
        let result = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        hud_free_string(ptr);
        Some(result)
    }
}

#[cfg(target_os = "macos")]
pub fn macos_computer_activity_json() -> Option<String> {
    let self_pid = std::process::id() as i32;
    unsafe {
        let ptr = hud_macos_computer_activity(self_pid);
        if ptr.is_null() {
            return None;
        }
        let result = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        hud_free_string(ptr);
        if result.trim().is_empty() {
            None
        } else {
            Some(result)
        }
    }
}

/// Zero-copy owned view over a `CFDataRef` framebuffer returned by `CGDisplayCreateImage`.
#[cfg(target_os = "macos")]
pub struct MacosRawDisplayFrame {
    raw: HudMacosRawFrame,
}

#[cfg(target_os = "macos")]
impl MacosRawDisplayFrame {
    pub fn as_bytes(&self) -> &[u8] {
        if self.raw.data.is_null() || self.raw.data_len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.raw.data, self.raw.data_len) }
        }
    }

    pub fn width(&self) -> u32 {
        self.raw.width
    }

    pub fn height(&self) -> u32 {
        self.raw.height
    }

    pub fn orig_width(&self) -> u32 {
        self.raw.orig_width
    }

    pub fn orig_height(&self) -> u32 {
        self.raw.orig_height
    }

    pub fn bytes_per_row(&self) -> usize {
        self.raw.bytes_per_row
    }

    pub fn is_bgra(&self) -> bool {
        self.raw.is_bgra
    }
}

#[cfg(target_os = "macos")]
impl Drop for MacosRawDisplayFrame {
    fn drop(&mut self) {
        if !self.raw.cf_data.is_null() {
            unsafe {
                hud_macos_free_bgra_frame(self.raw.cf_data);
            }
            self.raw.cf_data = std::ptr::null();
        }
    }
}

#[cfg(target_os = "macos")]
pub fn macos_is_secure_input_enabled() -> bool {
    unsafe { hud_macos_is_secure_input_enabled() }
}

#[cfg(target_os = "macos")]
pub fn macos_pid_bundle_id(pid: u32) -> Option<String> {
    if pid == 0 {
        return None;
    }
    unsafe {
        let ptr = hud_macos_pid_bundle_id(pid as i32);
        if ptr.is_null() {
            return None;
        }
        let result = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        hud_free_string(ptr);
        if result.is_empty() {
            None
        } else {
            Some(result)
        }
    }
}

#[cfg(target_os = "macos")]
pub fn macos_capture_display_bgra(
    center: Option<(f64, f64)>,
    max_dim: u32,
) -> Option<MacosRawDisplayFrame> {
    macos_capture_display_bgra_excluding(center, max_dim, &[])
}

#[cfg(target_os = "macos")]
pub fn macos_capture_display_bgra_excluding(
    center: Option<(f64, f64)>,
    max_dim: u32,
    excluded_window_ids: &[u32],
) -> Option<MacosRawDisplayFrame> {
    let (has_point, cx, cy) = match center {
        Some((x, y)) => (true, x, y),
        None => (false, 0.0, 0.0),
    };
    let mut raw = HudMacosRawFrame {
        data: std::ptr::null(),
        data_len: 0,
        width: 0,
        height: 0,
        orig_width: 0,
        orig_height: 0,
        bytes_per_row: 0,
        is_bgra: false,
        cf_data: std::ptr::null(),
    };
    let (excl_ptr, excl_len) = if excluded_window_ids.is_empty() {
        (std::ptr::null(), 0)
    } else {
        (excluded_window_ids.as_ptr(), excluded_window_ids.len())
    };
    let ok = unsafe {
        hud_macos_capture_display_bgra_excluding(
            has_point, cx, cy, max_dim, excl_ptr, excl_len, &mut raw,
        )
    };
    if ok && !raw.data.is_null() && !raw.cf_data.is_null() && raw.width > 0 && raw.height > 0 {
        Some(MacosRawDisplayFrame { raw })
    } else {
        if !raw.cf_data.is_null() {
            unsafe { hud_macos_free_bgra_frame(raw.cf_data) };
        }
        None
    }
}

#[cfg(target_os = "macos")]
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeMacosVisibleWindow {
    pub window_id: u32,
    pub pid: u32,
    pub app_name: String,
    #[serde(default)]
    pub bundle_id: Option<String>,
    #[serde(default)]
    pub window_title: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub is_frontmost_app: bool,
}

#[cfg(target_os = "macos")]
pub fn macos_list_visible_windows() -> Option<Vec<NativeMacosVisibleWindow>> {
    let self_pid = std::process::id() as i32;
    let json_str = unsafe {
        let ptr = hud_macos_list_visible_windows(self_pid);
        if ptr.is_null() {
            return None;
        }
        let result = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        hud_free_string(ptr);
        result
    };
    serde_json::from_str::<Vec<NativeMacosVisibleWindow>>(&json_str).ok()
}

#[cfg(target_os = "macos")]
pub fn macos_list_app_windows(owner_substring: Option<&str>) -> Option<String> {
    let c_filter = owner_substring.and_then(|s| CString::new(s).ok());
    let ptr_arg = c_filter
        .as_ref()
        .map(|s| s.as_ptr())
        .unwrap_or(std::ptr::null());
    unsafe {
        let ptr = hud_macos_list_app_windows(ptr_arg);
        if ptr.is_null() {
            return None;
        }
        let result = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        hud_free_string(ptr);
        Some(result)
    }
}

#[cfg(target_os = "macos")]
pub fn macos_capture_window_bgra(
    window_id: u32,
    max_dim: u32,
) -> Option<MacosRawDisplayFrame> {
    if window_id == 0 {
        return None;
    }
    let mut raw = HudMacosRawFrame {
        data: std::ptr::null(),
        data_len: 0,
        width: 0,
        height: 0,
        orig_width: 0,
        orig_height: 0,
        bytes_per_row: 0,
        is_bgra: false,
        cf_data: std::ptr::null(),
    };
    let ok = unsafe { hud_macos_capture_window_bgra(window_id, max_dim, &mut raw) };
    if ok && !raw.data.is_null() && !raw.cf_data.is_null() && raw.width > 0 && raw.height > 0 {
        Some(MacosRawDisplayFrame { raw })
    } else {
        if !raw.cf_data.is_null() {
            unsafe { hud_macos_free_bgra_frame(raw.cf_data) };
        }
        None
    }
}

#[cfg(target_os = "macos")]
pub fn macos_encode_rgb_jpeg(rgb: &[u8], width: u32, height: u32, quality: u8) -> Option<Vec<u8>> {
    let expected = (width as usize).checked_mul(height as usize)?.checked_mul(3)?;
    if width == 0 || height == 0 || rgb.len() < expected {
        return None;
    }
    let mut out_len: usize = 0;
    let q = (quality as f32 / 100.0).clamp(0.1, 1.0);
    unsafe {
        let ptr = hud_macos_encode_rgb_jpeg(rgb.as_ptr(), width, height, q, &mut out_len);
        if ptr.is_null() || out_len == 0 {
            if !ptr.is_null() {
                hud_free_bytes(ptr);
            }
            return None;
        }
        let bytes = std::slice::from_raw_parts(ptr, out_len).to_vec();
        hud_free_bytes(ptr);
        Some(bytes)
    }
}

#[cfg(target_os = "macos")]
pub fn macos_encode_strided_rgba_jpeg(
    pixels: &[u8],
    width: u32,
    height: u32,
    bytes_per_row: usize,
    is_bgra: bool,
    quality: u8,
) -> Option<Vec<u8>> {
    let min_row = (width as usize).checked_mul(4)?;
    let expected = bytes_per_row.checked_mul(height as usize)?;
    if width == 0 || height == 0 || bytes_per_row < min_row || pixels.len() < expected {
        return None;
    }
    let mut out_len: usize = 0;
    let q = (quality as f32 / 100.0).clamp(0.1, 1.0);
    unsafe {
        let ptr = hud_macos_encode_strided_rgba_jpeg(
            pixels.as_ptr(),
            width,
            height,
            bytes_per_row,
            is_bgra,
            q,
            &mut out_len,
        );
        if ptr.is_null() || out_len == 0 {
            if !ptr.is_null() {
                hud_free_bytes(ptr);
            }
            return None;
        }
        let bytes = std::slice::from_raw_parts(ptr, out_len).to_vec();
        hud_free_bytes(ptr);
        Some(bytes)
    }
}

#[cfg(target_os = "macos")]
pub fn ax_extract_focused_window(pid: i32, max_nodes: i32, max_chars: i32) -> Option<String> {
    if pid <= 0 {
        return None;
    }
    unsafe {
        let ptr = hud_ax_extract_focused_window(pid, max_nodes as c_int, max_chars as c_int);
        if ptr.is_null() {
            return None;
        }
        let result = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        hud_free_string(ptr);
        Some(result)
    }
}

#[cfg(target_os = "macos")]
pub fn ax_extract_window_by_id(
    pid: i32,
    window_id: u32,
    title_hint: Option<&str>,
    max_nodes: i32,
    max_chars: i32,
    timeout_ms: i32,
) -> Option<String> {
    if pid <= 0 {
        return None;
    }
    let c_hint = title_hint
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| CString::new(s).ok());
    unsafe {
        let ptr = hud_ax_extract_window_by_id(
            pid,
            window_id,
            c_hint.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
            max_nodes as c_int,
            max_chars as c_int,
            timeout_ms as c_int,
        );
        if ptr.is_null() {
            return None;
        }
        let result = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        hud_free_string(ptr);
        Some(result)
    }
}

#[cfg(target_os = "macos")]
pub fn ax_extract_app_windows(
    pid: i32,
    max_nodes_per_window: i32,
    max_chars_per_window: i32,
) -> Option<String> {
    if pid <= 0 {
        return None;
    }
    unsafe {
        let ptr = hud_ax_extract_app_windows(
            pid,
            max_nodes_per_window as c_int,
            max_chars_per_window as c_int,
        );
        if ptr.is_null() {
            return None;
        }
        let result = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        hud_free_string(ptr);
        Some(result)
    }
}

#[cfg(target_os = "macos")]
pub fn ax_focused_context(pid: i32) -> Option<String> {
    if pid <= 0 {
        return None;
    }
    unsafe {
        let ptr = hud_ax_focused_context(pid);
        if ptr.is_null() {
            return None;
        }
        let result = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        hud_free_string(ptr);
        Some(result)
    }
}

#[cfg(target_os = "macos")]
pub fn ax_is_focused_element_editable(pid: i32) -> Option<bool> {
    if pid <= 0 {
        return None;
    }
    match unsafe { hud_ax_is_focused_element_editable(pid) } {
        1 => Some(true),
        0 => Some(false),
        _ => None,
    }
}

#[cfg(target_os = "macos")]
pub fn ax_selected_text(pid: i32) -> Option<String> {
    if pid <= 0 {
        return None;
    }
    unsafe {
        let ptr = hud_ax_selected_text(pid);
        if ptr.is_null() {
            return None;
        }
        let result = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        hud_free_string(ptr);
        if result.trim().is_empty() {
            None
        } else {
            Some(result)
        }
    }
}

#[cfg(target_os = "macos")]
pub fn ax_canvas_terminal_selection_surface(
    pid: i32,
    down_x: f64,
    down_y: f64,
    up_x: f64,
    up_y: f64,
) -> bool {
    if pid <= 0 {
        return false;
    }
    unsafe { hud_ax_canvas_terminal_selection_surface(pid, down_x, down_y, up_x, up_y) }
}

#[cfg(target_os = "macos")]
pub fn macos_copy_selected_text_from_pid(target_pid: i32) -> Option<String> {
    if target_pid <= 0 {
        return None;
    }
    unsafe {
        let ptr = hud_macos_copy_selected_text_from_pid(target_pid);
        if ptr.is_null() {
            return None;
        }
        let result = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        hud_free_string(ptr);
        if result.trim().is_empty() {
            None
        } else {
            Some(result)
        }
    }
}

#[cfg(target_os = "macos")]
pub fn macos_last_selection_gesture() -> Option<(f64, f64, f64, f64, i32)> {
    let mut down_x = 0.0f64;
    let mut down_y = 0.0f64;
    let mut up_x = 0.0f64;
    let mut up_y = 0.0f64;
    let mut click_count = 0i32;
    let ok = unsafe {
        hud_macos_last_selection_gesture(
            &mut down_x,
            &mut down_y,
            &mut up_x,
            &mut up_y,
            &mut click_count,
        )
    };
    if ok
        && down_x.is_finite()
        && down_y.is_finite()
        && up_x.is_finite()
        && up_y.is_finite()
    {
        Some((down_x, down_y, up_x, up_y, click_count))
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
pub fn ax_element_at_position(ax_x: f64, ax_y: f64, self_pid: u32) -> Option<String> {
    unsafe {
        let ptr = hud_ax_element_at_position(ax_x, ax_y, self_pid as i32);
        if ptr.is_null() {
            return None;
        }
        let result = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        hud_free_string(ptr);
        if result.trim().is_empty() {
            None
        } else {
            Some(result)
        }
    }
}

#[cfg(target_os = "macos")]
pub fn ax_text_at_position(ax_x: f64, ax_y: f64, self_pid: u32) -> Option<String> {
    unsafe {
        let ptr = hud_ax_text_at_position(ax_x, ax_y, self_pid as i32);
        if ptr.is_null() {
            return None;
        }
        let result = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        hud_free_string(ptr);
        if result.trim().is_empty() {
            None
        } else {
            Some(result)
        }
    }
}

#[cfg(target_os = "macos")]
pub fn start_macos_interaction_monitor(self_pid: u32, cb: MacosInteractionCb) {
    unsafe {
        hud_macos_start_interaction_monitor(self_pid as i32, cb);
    }
}

#[cfg(target_os = "macos")]
pub fn macos_speech_transcribe_wav(wav_path: &str, locale: &str) -> anyhow::Result<String> {
    let c_path = CString::new(wav_path)?;
    let normalized_locale = if locale.trim().is_empty() || locale.eq_ignore_ascii_case("en") {
        "en-US"
    } else {
        locale.trim()
    };
    let c_locale = CString::new(normalized_locale)?;

    let raw_json = unsafe {
        let ptr = hud_macos_speech_transcribe_wav(c_path.as_ptr(), c_locale.as_ptr());
        if ptr.is_null() {
            return Err(anyhow::anyhow!(
                "macOS Speech Recognizer returned an empty response"
            ));
        }
        let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        hud_free_string(ptr);
        s
    };

    let parsed: serde_json::Value = serde_json::from_str(&raw_json)
        .map_err(|e| anyhow::anyhow!("failed to parse Speech Recognizer response: {e}"))?;
    if parsed.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
        Ok(parsed
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string())
    } else {
        let err = parsed
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("macOS Speech Recognition failed");
        Err(anyhow::anyhow!("{err}"))
    }
}

#[cfg(target_os = "macos")]
pub fn macos_activate_pid(target_pid: i32) -> bool {
    if target_pid <= 0 {
        return false;
    }
    unsafe { hud_macos_activate_pid(target_pid) }
}

#[cfg(target_os = "macos")]
pub fn macos_focus_window_by_title(target_pid: i32, title_contains: &str) -> bool {
    if target_pid <= 0 {
        return false;
    }
    let trimmed = title_contains.trim();
    if trimmed.is_empty() {
        return macos_activate_pid(target_pid);
    }
    let Ok(c_title) = CString::new(trimmed) else {
        return false;
    };
    unsafe { hud_macos_focus_window_by_title(target_pid, c_title.as_ptr()) }
}

#[cfg(target_os = "macos")]
pub fn macos_paste_to_pid(target_pid: i32, press_enter: bool) -> bool {
    unsafe { hud_macos_paste_to_pid(target_pid, press_enter) }
}

#[cfg(target_os = "macos")]
pub fn macos_press_submit_key_to_pid(
    target_pid: i32,
    use_cmd_enter: bool,
    background_only: bool,
) -> bool {
    unsafe { hud_macos_press_submit_key_to_pid(target_pid, use_cmd_enter, background_only) }
}

#[cfg(target_os = "macos")]
pub fn macos_type_text_to_pid(target_pid: i32, text: &str) -> bool {
    if text.is_empty() {
        return true;
    }
    let Ok(c_text) = CString::new(text) else {
        return false;
    };
    unsafe { hud_macos_type_text_to_pid(target_pid, c_text.as_ptr()) }
}

#[cfg(target_os = "macos")]
pub fn macos_replace_tail_to_pid(target_pid: i32, backspace_count: u32, text: &str) -> bool {
    if backspace_count == 0 && text.is_empty() {
        return true;
    }
    let Ok(c_text) = CString::new(text) else {
        return false;
    };
    unsafe { hud_macos_replace_tail_to_pid(target_pid, backspace_count, c_text.as_ptr()) }
}

#[cfg(target_os = "macos")]
pub fn macos_seconds_since_last_user_input() -> Option<f64> {
    let secs = unsafe { hud_macos_seconds_since_last_user_input() };
    if secs.is_finite() && secs >= 0.0 {
        Some(secs)
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
pub fn macos_seconds_since_last_keyboard_or_scroll() -> Option<f64> {
    let secs = unsafe { hud_macos_seconds_since_last_keyboard_or_scroll() };
    if secs.is_finite() && secs >= 0.0 {
        Some(secs)
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
pub fn macos_cursor_ax_position() -> Option<(f64, f64)> {
    let mut x = 0.0f64;
    let mut y = 0.0f64;
    let ok = unsafe { hud_macos_cursor_ax_position(&mut x, &mut y) };
    if ok && x.is_finite() && y.is_finite() {
        Some((x, y))
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
pub fn macos_copy_text_to_clipboard(text: &str) -> bool {
    let bytes = text.as_bytes();
    unsafe { hud_macos_copy_text_to_clipboard(bytes.as_ptr(), bytes.len()) }
}

#[cfg(target_os = "macos")]
pub fn macos_copy_text_to_clipboard_transient(text: &str) -> bool {
    let bytes = text.as_bytes();
    unsafe { hud_macos_copy_text_to_clipboard_transient(bytes.as_ptr(), bytes.len()) }
}

/// # Safety
/// `ctx` must remain valid until `macos_system_audio_stop()` completes.
#[cfg(target_os = "macos")]
pub unsafe fn macos_system_audio_start(
    cb: MacosAudioPcmCb,
    ctx: *mut c_void,
) -> anyhow::Result<()> {
    let err_ptr = hud_macos_system_audio_start(cb, ctx);
    if err_ptr.is_null() {
        Ok(())
    } else {
        let msg = CStr::from_ptr(err_ptr).to_string_lossy().into_owned();
        hud_free_string(err_ptr);
        Err(anyhow::anyhow!("{msg}"))
    }
}

#[cfg(target_os = "macos")]
pub fn macos_system_audio_stop() {
    unsafe {
        hud_macos_system_audio_stop();
    }
}

#[cfg(target_os = "macos")]
pub fn macos_system_audio_is_running() -> bool {
    unsafe { hud_macos_system_audio_is_running() }
}

#[cfg(target_os = "macos")]
pub fn macos_system_audio_last_error() -> Option<String> {
    unsafe {
        let ptr = hud_macos_system_audio_last_error();
        if ptr.is_null() {
            None
        } else {
            let msg = CStr::from_ptr(ptr).to_string_lossy().into_owned();
            hud_free_string(ptr);
            Some(msg)
        }
    }
}

#[cfg(target_os = "macos")]
pub fn macos_system_audio_backend_name() -> &'static str {
    unsafe {
        let ptr = hud_macos_system_audio_backend_name();
        if ptr.is_null() {
            "CoreAudio Process Tap (macOS)"
        } else {
            CStr::from_ptr(ptr)
                .to_str()
                .unwrap_or("CoreAudio Process Tap (macOS)")
        }
    }
}

#[cfg(target_os = "macos")]
pub fn macos_coreml_speaker_load(model_path: &str) -> anyhow::Result<()> {
    let c_path = CString::new(model_path)?;
    unsafe {
        let err_ptr = hud_macos_coreml_speaker_load(c_path.as_ptr());
        if err_ptr.is_null() {
            Ok(())
        } else {
            let msg = CStr::from_ptr(err_ptr).to_string_lossy().into_owned();
            hud_free_string(err_ptr);
            Err(anyhow::anyhow!("{msg}"))
        }
    }
}

#[cfg(target_os = "macos")]
pub fn macos_coreml_speaker_input_spec() -> (i32, i32, i32) {
    let mut rank = 0i32;
    let mut frames = 0i32;
    let mut bins = 0i32;
    unsafe {
        hud_macos_coreml_speaker_input_spec(&mut rank, &mut frames, &mut bins);
    }
    (rank, frames, bins)
}

#[cfg(target_os = "macos")]
pub fn macos_coreml_speaker_embed_pcm_fbank(
    pcm_16k: &[f32],
    target_frames: usize,
) -> Option<Vec<f32>> {
    if pcm_16k.is_empty() {
        return None;
    }
    const MAX_DIM: usize = 1024;
    let mut buf = vec![0.0f32; MAX_DIM];
    let n = unsafe {
        hud_macos_coreml_speaker_embed_pcm_fbank(
            pcm_16k.as_ptr(),
            pcm_16k.len(),
            target_frames,
            buf.as_mut_ptr(),
            MAX_DIM,
        )
    };
    if n > 0 {
        buf.truncate(n as usize);
        Some(buf)
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
pub fn macos_coreml_speaker_embed(pcm_16k: &[f32]) -> Option<Vec<f32>> {
    if pcm_16k.is_empty() {
        return None;
    }
    const MAX_DIM: usize = 1024;
    let mut buf = vec![0.0f32; MAX_DIM];
    let n = unsafe {
        hud_macos_coreml_speaker_embed(pcm_16k.as_ptr(), pcm_16k.len(), buf.as_mut_ptr(), MAX_DIM)
    };
    if n > 0 {
        buf.truncate(n as usize);
        Some(buf)
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
pub fn tts_speak_chunk(text: &str, rate_multiplier: f32) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let Ok(cstr) = CString::new(trimmed.replace('\0', " ")) else {
        return false;
    };
    unsafe { hud_tts_speak_chunk(cstr.as_ptr(), rate_multiplier) }
}

#[cfg(target_os = "macos")]
pub fn tts_stop() {
    unsafe { hud_tts_stop() }
}

#[cfg(target_os = "macos")]
pub fn tts_is_speaking() -> bool {
    unsafe { hud_tts_is_speaking() }
}

#[cfg(target_os = "macos")]
pub fn tts_ms_since_last_speech() -> i64 {
    unsafe { hud_tts_ms_since_last_speech() }
}

#[cfg(target_os = "macos")]
pub fn vision_ocr_boxes(image_bytes: &[u8]) -> Option<String> {
    if image_bytes.is_empty() {
        return None;
    }
    let _ocr_guard = VISION_OCR_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    unsafe {
        let ptr = hud_vision_ocr_boxes_image_bytes(image_bytes.as_ptr(), image_bytes.len());
        if ptr.is_null() {
            return None;
        }
        let result = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        hud_free_string(ptr);
        if result.trim().is_empty() {
            None
        } else {
            Some(result)
        }
    }
}

#[cfg(target_os = "macos")]
pub fn display_bounds_for_point(point: Option<(f64, f64)>) -> Option<(f64, f64, f64, f64)> {
    let (has_point, cx, cy) = match point {
        Some((x, y)) => (true, x, y),
        None => (false, 0.0, 0.0),
    };
    let (mut x, mut y, mut w, mut h) = (0.0, 0.0, 0.0, 0.0);
    let ok = unsafe {
        hud_macos_display_bounds_for_point(has_point, cx, cy, &mut x, &mut y, &mut w, &mut h)
    };
    if ok && w > 0.0 && h > 0.0 {
        Some((x, y, w, h))
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
pub fn ax_list_interactive_elements(pid: u32, max_nodes: i32) -> Option<String> {
    if pid == 0 {
        return None;
    }
    unsafe {
        let ptr = hud_ax_list_interactive_elements(pid as i32, max_nodes);
        if ptr.is_null() {
            return None;
        }
        let result = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        hud_free_string(ptr);
        if result.trim().is_empty() {
            None
        } else {
            Some(result)
        }
    }
}

#[cfg(target_os = "macos")]
pub fn macos_click_point(
    target_pid: Option<u32>,
    x: f64,
    y: f64,
    right_button: bool,
    click_count: u8,
) -> bool {
    let pid = target_pid.unwrap_or(0) as i32;
    let button = if right_button { 1 } else { 0 };
    let count = i32::from(click_count.clamp(1, 2));
    unsafe { hud_macos_click_point(pid, x, y, button, count) }
}

#[cfg(target_os = "macos")]
pub fn macos_scroll_at_point(target_pid: Option<u32>, x: f64, y: f64, delta_y: i32) -> bool {
    let pid = target_pid.unwrap_or(0) as i32;
    unsafe { hud_macos_scroll_at_point(pid, x, y, delta_y) }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use std::ptr;

    extern "C" {
        fn hud_ax_should_cache_manual_ax_result(
            probe_err: i32,
            settable: i32,
            set_err: i32,
        ) -> i32;
        fn hud_ax_should_cache_enhanced_ax_result(
            probe_err: i32,
            settable: i32,
            set_err: i32,
            verified_enabled: i32,
        ) -> i32;
        fn hud_ax_bundle_has_chromium_framework(bundle_path: *const c_char) -> i32;
        fn hud_ax_classify_editable_snapshot(
            role: *const c_char,
            subrole: *const c_char,
            ax_editable_attr: i32,
            ax_value_settable: i32,
            has_editable_ancestor: i32,
            editable_ancestor_role: *const c_char,
            editable_ancestor_subrole: *const c_char,
        ) -> i32;
    }

    const K_AX_ERROR_SUCCESS: i32 = 0;
    const K_AX_ERROR_FAILURE: i32 = -25200;
    const K_AX_ERROR_CANNOT_COMPLETE: i32 = -25204;
    const K_AX_ERROR_ATTRIBUTE_UNSUPPORTED: i32 = -25205;
    const K_AX_ERROR_API_DISABLED: i32 = -25211;

    fn classify(
        role: Option<&str>,
        subrole: Option<&str>,
        ax_editable_attr: Option<bool>,
        ax_value_settable: Option<bool>,
        editable_ancestor: Option<(Option<&str>, Option<&str>)>,
    ) -> i32 {
        let c_role = role.map(|s| CString::new(s).unwrap());
        let c_subrole = subrole.map(|s| CString::new(s).unwrap());
        let (has_anc, c_anc_role, c_anc_subrole) = match editable_ancestor {
            Some((r, sr)) => (
                1,
                r.map(|s| CString::new(s).unwrap()),
                sr.map(|s| CString::new(s).unwrap()),
            ),
            None => (0, None, None),
        };
        unsafe {
            hud_ax_classify_editable_snapshot(
                c_role.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                c_subrole.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                match ax_editable_attr {
                    Some(true) => 1,
                    Some(false) => 0,
                    None => -1,
                },
                match ax_value_settable {
                    Some(true) => 1,
                    Some(false) => 0,
                    None => -1,
                },
                has_anc,
                c_anc_role.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                c_anc_subrole.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            )
        }
    }

    #[test]
    fn manual_ax_cache_decision_caches_final_outcomes_and_retries_transient_failures() {
        unsafe {
            // Native AppKit / pure Chromium: attribute unsupported -> cache as no-op.
            assert_eq!(
                hud_ax_should_cache_manual_ax_result(
                    K_AX_ERROR_ATTRIBUTE_UNSUPPORTED,
                    0,
                    K_AX_ERROR_FAILURE
                ),
                1
            );
            // Electron app where AXManualAccessibility was settable and succeeded -> cache.
            assert_eq!(
                hud_ax_should_cache_manual_ax_result(
                    K_AX_ERROR_SUCCESS,
                    1,
                    K_AX_ERROR_SUCCESS
                ),
                1
            );
            // Attribute exists but is read-only/not settable -> cache.
            assert_eq!(
                hud_ax_should_cache_manual_ax_result(
                    K_AX_ERROR_SUCCESS,
                    0,
                    K_AX_ERROR_FAILURE
                ),
                1
            );
            // Electron app mid-launch: probe succeeded & settable, but set timed out -> MUST retry!
            assert_eq!(
                hud_ax_should_cache_manual_ax_result(
                    K_AX_ERROR_SUCCESS,
                    1,
                    K_AX_ERROR_CANNOT_COMPLETE
                ),
                0
            );
            // Probe itself timed out or Accessibility was temporarily disabled -> MUST retry!
            assert_eq!(
                hud_ax_should_cache_manual_ax_result(
                    K_AX_ERROR_CANNOT_COMPLETE,
                    0,
                    K_AX_ERROR_FAILURE
                ),
                0
            );
            assert_eq!(
                hud_ax_should_cache_manual_ax_result(
                    K_AX_ERROR_API_DISABLED,
                    0,
                    K_AX_ERROR_FAILURE
                ),
                0
            );
        }
    }

    #[test]
    fn enhanced_ax_cache_and_chromium_bundle_detector_cover_chromium_cef_and_guard_native_apps() {
        const K_AX_ERROR_NOT_IMPLEMENTED: i32 = -25208;
        unsafe {
            // Chromium async mode flip often returns -25208 / -25204 while flipping the attribute
            // to true on readback -> verified_enabled=1 must cache cleanly.
            assert_eq!(
                hud_ax_should_cache_enhanced_ax_result(
                    K_AX_ERROR_SUCCESS,
                    1,
                    K_AX_ERROR_NOT_IMPLEMENTED,
                    1
                ),
                1
            );
            // Genuine transient failure (readback still false) -> must retry on next poll.
            assert_eq!(
                hud_ax_should_cache_enhanced_ax_result(
                    K_AX_ERROR_SUCCESS,
                    1,
                    K_AX_ERROR_CANNOT_COMPLETE,
                    0
                ),
                0
            );
            // Clean success -> cache.
            assert_eq!(
                hud_ax_should_cache_enhanced_ax_result(
                    K_AX_ERROR_SUCCESS,
                    1,
                    K_AX_ERROR_SUCCESS,
                    1
                ),
                1
            );
            // Unsupported or read-only attribute -> cache as final.
            assert_eq!(
                hud_ax_should_cache_enhanced_ax_result(
                    K_AX_ERROR_ATTRIBUTE_UNSUPPORTED,
                    0,
                    K_AX_ERROR_FAILURE,
                    0
                ),
                1
            );
            assert_eq!(
                hud_ax_should_cache_enhanced_ax_result(
                    K_AX_ERROR_SUCCESS,
                    0,
                    K_AX_ERROR_FAILURE,
                    0
                ),
                1
            );

            // Null/empty/nonexistent bundle paths must safely return 0.
            assert_eq!(hud_ax_bundle_has_chromium_framework(ptr::null()), 0);
            let empty = CString::new("").unwrap();
            assert_eq!(hud_ax_bundle_has_chromium_framework(empty.as_ptr()), 0);
        }

        let tmp = std::env::temp_dir().join(format!(
            "hud-chromium-fw-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);

        // 1. Versioned Chromium framework (ChatGPT `Codex Framework.framework`, Chrome, Arc, Brave).
        let codex_app = tmp.join("ChatGPT.app");
        let codex_pak = codex_app.join(
            "Contents/Frameworks/Codex Framework.framework/Versions/Current/Resources/chrome_100_percent.pak",
        );
        std::fs::create_dir_all(codex_pak.parent().unwrap()).unwrap();
        std::fs::write(&codex_pak, b"pak").unwrap();
        let c_codex = CString::new(codex_app.to_string_lossy().as_ref()).unwrap();
        assert_eq!(
            unsafe { hud_ax_bundle_has_chromium_framework(c_codex.as_ptr()) },
            1
        );

        // 2. CEF framework (`Chromium Embedded Framework.framework`).
        let cef_app = tmp.join("CefClient.app");
        std::fs::create_dir_all(
            cef_app.join("Contents/Frameworks/Chromium Embedded Framework.framework"),
        )
        .unwrap();
        let c_cef = CString::new(cef_app.to_string_lossy().as_ref()).unwrap();
        assert_eq!(
            unsafe { hud_ax_bundle_has_chromium_framework(c_cef.as_ptr()) },
            1
        );

        // 3. Negative guard: native AppKit app with non-Chromium frameworks must return 0.
        let native_app = tmp.join("NativeNotes.app");
        std::fs::create_dir_all(native_app.join("Contents/Frameworks/Sparkle.framework")).unwrap();
        let c_native = CString::new(native_app.to_string_lossy().as_ref()).unwrap();
        assert_eq!(
            unsafe { hud_ax_bundle_has_chromium_framework(c_native.as_ptr()) },
            0
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn editable_classifier_handles_electron_and_web_contenteditable_ancestors() {
        // Deeply nested AXStaticText / AXGroup inside a ProseMirror / Lexical / TipTap
        // contenteditable composer (Claude Desktop, Antigravity, ChatGPT web, Slack, Notion).
        assert_eq!(
            classify(
                Some("AXGroup"),
                None,
                None,
                None,
                Some((Some("AXTextArea"), None)),
            ),
            1
        );
        assert_eq!(
            classify(
                Some("AXStaticText"),
                None,
                None,
                None,
                Some((Some("AXGroup"), None)),
            ),
            1
        );
        // Explicit AXEditable attribute exposed by Chromium/WebKit.
        assert_eq!(
            classify(Some("AXGroup"), None, Some(true), None, None),
            1
        );
        assert_eq!(
            classify(Some("AXGroup"), None, Some(false), None, Some((Some("AXTextArea"), None))),
            0
        );
    }

    #[test]
    fn editable_classifier_rejects_password_fields_and_non_text_controls() {
        // Password / secure fields must never arm voice typing, even if AXEditable is set.
        assert_eq!(
            classify(Some("AXSecureTextField"), None, Some(true), Some(true), None),
            0
        );
        assert_eq!(
            classify(Some("AXPasswordField"), None, Some(true), Some(true), None),
            0
        );
        assert_eq!(
            classify(
                Some("AXTextField"),
                Some("AXSecureTextField"),
                Some(true),
                Some(true),
                None,
            ),
            0
        );
        // Nested node whose AXEditableAncestor is a secure field must also be rejected.
        assert_eq!(
            classify(
                Some("AXStaticText"),
                None,
                None,
                None,
                Some((Some("AXTextField"), Some("AXSecureTextField"))),
            ),
            0
        );
        // Non-text controls must return 0 even inside a contenteditable host.
        for non_text in [
            "AXButton",
            "AXMenuItem",
            "AXPopUpButton",
            "AXSheet",
            "AXWindow",
            "AXApplication",
        ] {
            assert_eq!(
                classify(
                    Some(non_text),
                    None,
                    Some(true),
                    None,
                    Some((Some("AXTextArea"), None)),
                ),
                0,
                "non-text role {non_text} should never classify as editable"
            );
        }
    }

    #[test]
    fn editable_classifier_handles_readonly_vs_settable_text_roles_and_parent_walk_fallback() {
        // Native / Electron text area (e.g. Antigravity Message input after AXManualAccessibility=true).
        assert_eq!(
            classify(Some("AXTextArea"), None, None, Some(true), None),
            1
        );
        // Read-only AXTextArea (e.g. transcript viewer / disabled field) must return 0.
        assert_eq!(
            classify(Some("AXTextArea"), None, None, Some(false), None),
            0
        );
        // Unknown settable status on AXTextField defaults to editable (1).
        assert_eq!(
            classify(Some("AXTextField"), None, None, None, None),
            1
        );
        // Plain AXStaticText with no AXEditable and no AXEditableAncestor returns -1 so the
        // caller can run its bounded 3-hop parent walk.
        assert_eq!(
            classify(Some("AXStaticText"), None, None, None, None),
            -1
        );
    }

    #[test]
    fn web_area_role_priority_targets_web_areas_defers_tab_groups_and_skips_chrome() {
        let priority = |role: Option<&str>| -> i32 {
            let c_role = role.map(|s| CString::new(s).unwrap());
            unsafe {
                hud_ax_web_area_search_role_priority(
                    c_role.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                )
            }
        };

        assert_eq!(priority(Some("AXWebArea")), 2);
        for container in [
            "AXWindow",
            "AXGroup",
            "AXSplitGroup",
            "AXScrollArea",
            "AXLayoutArea",
            "AXSheet",
            "AXDrawer",
            "AXApplication",
        ] {
            assert_eq!(
                priority(Some(container)),
                1,
                "structural container {container} should be searched immediately"
            );
        }
        // Empty/missing role stays searchable as a container.
        assert_eq!(priority(None), 1);
        assert_eq!(priority(Some("")), 1);
        // AXTabGroup is deferred behind primary containers so Chrome's 30+ open tabs don't starve
        // the AXWebArea probe, while Safari's nested tab-group content is still found.
        assert_eq!(priority(Some("AXTabGroup")), 0);
        // Browser chrome & leaf roles must be skipped completely (-1).
        for skip in [
            "AXToolbar",
            "AXMenuBar",
            "AXButton",
            "AXRadioButton",
            "AXStaticText",
            "AXImage",
            "AXTextField",
            "AXOutline",
        ] {
            assert_eq!(
                priority(Some(skip)),
                -1,
                "chrome/leaf role {skip} must not be recursed during AXWebArea probe"
            );
        }
    }
}
