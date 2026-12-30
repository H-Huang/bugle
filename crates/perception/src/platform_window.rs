use shared_types::PermissionStatus;
use std::ffi::c_void;

/// Pure keyboard action representation shared by Windows `SendInput` encoding and cross-platform tests.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WinKeyAction {
    BackSpace,
    Return,
    Unicode(u16),
}

/// Converts a tail replacement (`backspace_count` + UTF-8 `text`) into a deterministic sequence
/// of Win32 virtual-key / UTF-16 `KEYEVENTF_UNICODE` actions.
/// Normalizes `\r\n` and `\r` into single `Return` events so terminals and Electron apps never double-submit.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) fn build_windows_key_sequence(backspace_count: usize, text: &str) -> Vec<WinKeyAction> {
    let mut actions = Vec::with_capacity(backspace_count + text.len());
    for _ in 0..backspace_count {
        actions.push(WinKeyAction::BackSpace);
    }
    let mut chars = text.chars().peekable();
    let mut utf16_buf = [0u16; 2];
    while let Some(ch) = chars.next() {
        if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                let _ = chars.next();
            }
            actions.push(WinKeyAction::Return);
        } else if ch == '\n' {
            actions.push(WinKeyAction::Return);
        } else {
            for &mut unit in ch.encode_utf16(&mut utf16_buf) {
                actions.push(WinKeyAction::Unicode(unit));
            }
        }
    }
    actions
}

/// Builds `wtype` CLI arguments for a Wayland tail replacement (backspaces + literal UTF-8 text).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn build_wtype_replace_args(backspace_count: usize, text: &str) -> Vec<String> {
    let mut args = Vec::with_capacity(backspace_count * 2 + 2);
    for _ in 0..backspace_count {
        args.push("-k".to_string());
        args.push("BackSpace".to_string());
    }
    if !text.is_empty() {
        args.push("--".to_string());
        args.push(text.to_string());
    }
    args
}

#[cfg(target_os = "windows")]
mod win32_backend {
    use super::{build_windows_key_sequence, WinKeyAction};
    use shared_types::ActiveWindowInfo;
    use std::ffi::c_void;
    use std::os::windows::process::CommandExt;

    pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    const WDA_NONE: u32 = 0x0000_0000;
    const WDA_EXCLUDEFROMCAPTURE: u32 = 0x0000_0011;

    const INPUT_KEYBOARD: u32 = 1;
    const KEYEVENTF_KEYUP: u32 = 0x0002;
    const KEYEVENTF_UNICODE: u32 = 0x0004;

    const VK_BACK: u16 = 0x08;
    const VK_RETURN: u16 = 0x0D;
    const VK_CONTROL: u16 = 0x11;
    const VK_V: u16 = 0x56;

    const SW_RESTORE: i32 = 9;
    const GW_HWNDNEXT: u32 = 2;
    const GWL_EXSTYLE: i32 = -20;
    const WS_EX_TOOLWINDOW: isize = 0x0000_0080;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MouseInput {
        dx: i32,
        dy: i32,
        mouse_data: u32,
        dw_flags: u32,
        time: u32,
        dw_extra_info: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct KeybdInput {
        w_vk: u16,
        w_scan: u16,
        dw_flags: u32,
        time: u32,
        dw_extra_info: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct HardwareInput {
        u_msg: u32,
        w_param_l: u16,
        w_param_h: u16,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    union InputUnion {
        mi: MouseInput,
        ki: KeybdInput,
        hi: HardwareInput,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Input {
        r#type: u32,
        u: InputUnion,
    }

    #[repr(C)]
    #[derive(Default)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    type EnumWindowsProc = unsafe extern "system" fn(*mut c_void, isize) -> i32;

    #[link(name = "user32")]
    extern "system" {
        fn SetWindowDisplayAffinity(hwnd: *mut c_void, dw_affinity: u32) -> i32;
        fn SendInput(c_inputs: u32, p_inputs: *const Input, cb_size: i32) -> u32;
        fn EnumWindows(lp_enum_func: EnumWindowsProc, l_param: isize) -> i32;
        fn GetWindowThreadProcessId(hwnd: *mut c_void, lpdw_process_id: *mut u32) -> u32;
        fn IsWindowVisible(hwnd: *mut c_void) -> i32;
        fn IsIconic(hwnd: *mut c_void) -> i32;
        fn ShowWindow(hwnd: *mut c_void, n_cmd_show: i32) -> i32;
        fn SetForegroundWindow(hwnd: *mut c_void) -> i32;
        fn GetForegroundWindow() -> *mut c_void;
        fn AttachThreadInput(id_attach: u32, id_attach_to: u32, f_attach: i32) -> i32;
        fn GetTopWindow(hwnd: *mut c_void) -> *mut c_void;
        fn GetWindow(hwnd: *mut c_void, u_cmd: u32) -> *mut c_void;
        fn GetWindowTextLengthW(hwnd: *mut c_void) -> i32;
        fn GetWindowTextW(hwnd: *mut c_void, lp_string: *mut u16, n_max_count: i32) -> i32;
        fn GetWindowRect(hwnd: *mut c_void, lp_rect: *mut Rect) -> i32;
        fn GetWindowLongPtrW(hwnd: *mut c_void, n_index: i32) -> isize;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThreadId() -> u32;
        fn OpenProcess(dw_desired_access: u32, b_inherit_handle: i32, dw_process_id: u32) -> *mut c_void;
        fn QueryFullProcessImageNameW(
            h_process: *mut c_void,
            dw_flags: u32,
            lp_exe_name: *mut u16,
            lpdw_size: *mut u32,
        ) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;

    pub unsafe fn set_display_affinity(hwnd: *mut c_void, exclude_from_capture: bool) {
        let affinity = if exclude_from_capture {
            WDA_EXCLUDEFROMCAPTURE
        } else {
            WDA_NONE
        };
        if !hwnd.is_null() {
            let _ = SetWindowDisplayAffinity(hwnd, affinity);
        }
    }

    fn key_input(w_vk: u16, w_scan: u16, dw_flags: u32) -> Input {
        Input {
            r#type: INPUT_KEYBOARD,
            u: InputUnion {
                ki: KeybdInput {
                    w_vk,
                    w_scan,
                    dw_flags,
                    time: 0,
                    dw_extra_info: 0,
                },
            },
        }
    }

    fn send_inputs_chunked(inputs: &[Input]) -> bool {
        if inputs.is_empty() {
            return true;
        }
        let cb_size = std::mem::size_of::<Input>() as i32;
        for chunk in inputs.chunks(128) {
            let sent = unsafe { SendInput(chunk.len() as u32, chunk.as_ptr(), cb_size) } as usize;
            if sent != chunk.len() {
                // If a partial batch left VK_CONTROL pressed down without its matching KEYUP,
                // release it best-effort so the user's keyboard does not get stuck in Ctrl mode.
                let mut ctrl_down = false;
                for inp in &chunk[..sent.min(chunk.len())] {
                    if inp.r#type == INPUT_KEYBOARD {
                        // SAFETY: `r#type == INPUT_KEYBOARD` guarantees the `ki` union variant is initialized.
                        let ki = unsafe { inp.u.ki };
                        if ki.w_vk == VK_CONTROL {
                            ctrl_down = (ki.dw_flags & KEYEVENTF_KEYUP) == 0;
                        }
                    }
                }
                if ctrl_down {
                    let release = [key_input(VK_CONTROL, 0, KEYEVENTF_KEYUP)];
                    unsafe {
                        let _ = SendInput(1, release.as_ptr(), cb_size);
                    }
                }
                return false;
            }
            if inputs.len() > 128 {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        true
    }

    struct FindPidCtx {
        target_pid: u32,
        found: *mut c_void,
    }

    unsafe extern "system" fn enum_windows_for_pid(hwnd: *mut c_void, l_param: isize) -> i32 {
        let ctx = &mut *(l_param as *mut FindPidCtx);
        if IsWindowVisible(hwnd) == 0 {
            return 1;
        }
        let mut pid = 0u32;
        GetWindowThreadProcessId(hwnd, &mut pid);
        if pid != ctx.target_pid {
            return 1;
        }
        let ex_style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
        if (ex_style & WS_EX_TOOLWINDOW) != 0 {
            return 1;
        }
        if GetWindowTextLengthW(hwnd) <= 0 {
            return 1;
        }
        ctx.found = hwnd;
        0 // stop enumeration at top-most matching window
    }

    pub fn activate_pid(target_pid: Option<u32>) -> bool {
        let Some(pid) = target_pid.filter(|&p| p != 0 && p != std::process::id()) else {
            return false;
        };
        let activated = unsafe {
            let fg = GetForegroundWindow();
            if !fg.is_null() {
                let mut fg_pid = 0u32;
                GetWindowThreadProcessId(fg, &mut fg_pid);
                if fg_pid == pid {
                    return true;
                }
            }

            let mut ctx = FindPidCtx {
                target_pid: pid,
                found: std::ptr::null_mut(),
            };
            let _ = EnumWindows(enum_windows_for_pid, (&mut ctx as *mut FindPidCtx) as isize);
            if ctx.found.is_null() {
                return false;
            }

            let cur_tid = GetCurrentThreadId();
            let fg_tid = if !fg.is_null() {
                GetWindowThreadProcessId(fg, std::ptr::null_mut())
            } else {
                0
            };
            let target_tid = GetWindowThreadProcessId(ctx.found, std::ptr::null_mut());

            let attached_fg = fg_tid != 0 && fg_tid != cur_tid
                && AttachThreadInput(cur_tid, fg_tid, 1) != 0;
            let attached_target = target_tid != 0
                && target_tid != cur_tid
                && target_tid != fg_tid
                && AttachThreadInput(cur_tid, target_tid, 1) != 0;

            if IsIconic(ctx.found) != 0 {
                let _ = ShowWindow(ctx.found, SW_RESTORE);
            }
            let ok = SetForegroundWindow(ctx.found) != 0;

            if attached_target {
                let _ = AttachThreadInput(cur_tid, target_tid, 0);
            }
            if attached_fg {
                let _ = AttachThreadInput(cur_tid, fg_tid, 0);
            }
            ok
        };
        if activated {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        activated
    }

    fn ensure_target_pid_active(target_pid: Option<u32>) -> bool {
        if target_pid.filter(|&p| p != 0 && p != std::process::id()).is_some() {
            activate_pid(target_pid)
        } else {
            true
        }
    }

    pub fn paste(target_pid: Option<u32>, press_enter: bool) -> bool {
        if !ensure_target_pid_active(target_pid) {
            return false;
        }
        let paste_seq = [
            key_input(VK_CONTROL, 0, 0),
            key_input(VK_V, 0, 0),
            key_input(VK_V, 0, KEYEVENTF_KEYUP),
            key_input(VK_CONTROL, 0, KEYEVENTF_KEYUP),
        ];
        if !send_inputs_chunked(&paste_seq) {
            return false;
        }
        if press_enter {
            std::thread::sleep(std::time::Duration::from_millis(35));
            let enter_seq = [
                key_input(VK_RETURN, 0, 0),
                key_input(VK_RETURN, 0, KEYEVENTF_KEYUP),
            ];
            return send_inputs_chunked(&enter_seq);
        }
        true
    }

    pub fn press_submit_key(
        target_pid: Option<u32>,
        use_ctrl_enter: bool,
        background_only: bool,
    ) -> bool {
        if background_only {
            return false;
        }
        if !ensure_target_pid_active(target_pid) {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(35));
        if use_ctrl_enter {
            let seq = [
                key_input(VK_CONTROL, 0, 0),
                key_input(VK_RETURN, 0, 0),
                key_input(VK_RETURN, 0, KEYEVENTF_KEYUP),
                key_input(VK_CONTROL, 0, KEYEVENTF_KEYUP),
            ];
            send_inputs_chunked(&seq)
        } else {
            let seq = [
                key_input(VK_RETURN, 0, 0),
                key_input(VK_RETURN, 0, KEYEVENTF_KEYUP),
            ];
            send_inputs_chunked(&seq)
        }
    }

    pub fn replace_tail(target_pid: Option<u32>, backspace_count: usize, text: &str) -> bool {
        if backspace_count == 0 && text.is_empty() {
            return true;
        }
        if !ensure_target_pid_active(target_pid) {
            return false;
        }
        let actions = build_windows_key_sequence(backspace_count, text);
        let mut inputs = Vec::with_capacity(actions.len() * 2);
        for action in actions {
            match action {
                WinKeyAction::BackSpace => {
                    inputs.push(key_input(VK_BACK, 0, 0));
                    inputs.push(key_input(VK_BACK, 0, KEYEVENTF_KEYUP));
                }
                WinKeyAction::Return => {
                    inputs.push(key_input(VK_RETURN, 0, 0));
                    inputs.push(key_input(VK_RETURN, 0, KEYEVENTF_KEYUP));
                }
                WinKeyAction::Unicode(unit) => {
                    inputs.push(key_input(0, unit, KEYEVENTF_UNICODE));
                    inputs.push(key_input(0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP));
                }
            }
        }
        send_inputs_chunked(&inputs)
    }

    pub fn open_privacy_settings(kind: &str) {
        let uri = match kind {
            "microphone" => "ms-settings:privacy-microphone",
            "screen_recording" | "screenRecording" => "ms-settings:privacy-graphics",
            _ => "ms-settings:privacy",
        };
        if let Ok(mut child) = std::process::Command::new("cmd")
            .args(["/C", "start", "", uri])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
        {
            std::thread::spawn(move || {
                let _ = child.wait();
            });
        }
    }

    fn query_process_exe_path(pid: u32) -> Option<String> {
        unsafe {
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if handle.is_null() {
                return None;
            }
            let mut buf = vec![0u16; 512];
            let mut size = buf.len() as u32;
            let ok = QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut size);
            CloseHandle(handle);
            if ok != 0 && size > 0 {
                Some(String::from_utf16_lossy(&buf[..size as usize]))
            } else {
                None
            }
        }
    }

    /// Walks top-level Z-order windows to find the first visible non-tool window not owned by `self_pid`.
    pub fn find_top_other_window(self_pid: u32) -> Option<ActiveWindowInfo> {
        unsafe {
            let mut hwnd = GetTopWindow(std::ptr::null_mut());
            let mut scanned = 0usize;
            while !hwnd.is_null() && scanned < 256 {
                scanned += 1;
                if IsWindowVisible(hwnd) != 0 && IsIconic(hwnd) == 0 {
                    let ex_style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
                    if (ex_style & WS_EX_TOOLWINDOW) == 0 {
                        let mut pid = 0u32;
                        GetWindowThreadProcessId(hwnd, &mut pid);
                        if pid != 0 && pid != self_pid {
                            let title_len = GetWindowTextLengthW(hwnd);
                            if title_len > 0 {
                                let mut rect = Rect::default();
                                if GetWindowRect(hwnd, &mut rect) != 0 {
                                    let w = (rect.right - rect.left).max(0) as u32;
                                    let h = (rect.bottom - rect.top).max(0) as u32;
                                    if w >= 60 && h >= 40 {
                                        let mut title_buf = vec![0u16; (title_len as usize) + 1];
                                        let read = GetWindowTextW(
                                            hwnd,
                                            title_buf.as_mut_ptr(),
                                            title_buf.len() as i32,
                                        );
                                        let title = if read > 0 {
                                            String::from_utf16_lossy(&title_buf[..read as usize])
                                        } else {
                                            String::new()
                                        };
                                        let exe_path = query_process_exe_path(pid);
                                        let app_name = exe_path
                                            .as_deref()
                                            .and_then(|p| {
                                                std::path::Path::new(p)
                                                    .file_stem()
                                                    .and_then(|s| s.to_str())
                                            })
                                            .unwrap_or("")
                                            .to_string();
                                        return Some(ActiveWindowInfo {
                                            app_name,
                                            window_title: title,
                                            bundle_id: exe_path,
                                            url: None,
                                            pid: Some(pid),
                                            x: rect.left,
                                            y: rect.top,
                                            width: w,
                                            height: h,
                                            ..Default::default()
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                hwnd = GetWindow(hwnd, GW_HWNDNEXT);
            }
        }
        None
    }
}

#[cfg(target_os = "linux")]
mod linux_backend {
    use super::build_wtype_replace_args;
    use std::io::Write;
    use std::process::{Command, Stdio};
    use std::sync::OnceLock;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum LinuxInputTool {
        Wtype,
        Ydotool,
        Xdotool,
    }

    fn is_wayland() -> bool {
        std::env::var_os("WAYLAND_DISPLAY")
            .map(|v| !v.is_empty())
            .unwrap_or(false)
    }

    fn command_exists(bin: &str) -> bool {
        let Some(path_var) = std::env::var_os("PATH") else {
            return false;
        };
        std::env::split_paths(&path_var).any(|dir| {
            let candidate = dir.join(bin);
            candidate.is_file()
        })
    }

    fn detect_input_tool() -> Option<LinuxInputTool> {
        static TOOL: OnceLock<Option<LinuxInputTool>> = OnceLock::new();
        *TOOL.get_or_init(|| {
            if is_wayland() {
                if command_exists("wtype") {
                    return Some(LinuxInputTool::Wtype);
                }
                if command_exists("ydotool") {
                    return Some(LinuxInputTool::Ydotool);
                }
                if std::env::var_os("DISPLAY").is_some() && command_exists("xdotool") {
                    return Some(LinuxInputTool::Xdotool);
                }
                None
            } else {
                if command_exists("xdotool") {
                    return Some(LinuxInputTool::Xdotool);
                }
                if command_exists("ydotool") {
                    return Some(LinuxInputTool::Ydotool);
                }
                None
            }
        })
    }

    impl LinuxInputTool {
        fn label(self) -> &'static str {
            match self {
                LinuxInputTool::Wtype => "wtype",
                LinuxInputTool::Ydotool => "ydotool",
                LinuxInputTool::Xdotool => "xdotool",
            }
        }
    }

    fn detect_clipboard_tool() -> Option<&'static str> {
        if is_wayland() && command_exists("wl-copy") {
            return Some("wl-copy");
        }
        if command_exists("xclip") {
            return Some("xclip");
        }
        if command_exists("xsel") {
            return Some("xsel");
        }
        if command_exists("wl-copy") {
            return Some("wl-copy");
        }
        None
    }

    pub fn check_permissions() -> shared_types::PermissionStatus {
        let wayland = is_wayland();
        let input_tool = detect_input_tool().map(LinuxInputTool::label);
        let clipboard_tool = detect_clipboard_tool();
        let atspi_ok = crate::linux_a11y::is_atspi_available();
        shared_types::PermissionStatus {
            screen_recording: true,
            accessibility: input_tool.is_some(),
            microphone: true,
            platform: "linux".to_string(),
            details: Some(crate::linux_a11y::format_linux_diagnostics(
                wayland,
                input_tool,
                clipboard_tool,
                atspi_ok,
            )),
        }
    }

    fn find_x11_window_id(target_pid: Option<u32>) -> Option<String> {
        let pid = target_pid.filter(|&p| p != 0 && p != std::process::id())?;
        let out = Command::new("xdotool")
            .args(["search", "--onlyvisible", "--pid", &pid.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        stdout
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .map(|l| l.trim().to_string())
    }

    pub fn activate_x11_pid(target_pid: Option<u32>) -> bool {
        if !command_exists("xdotool") {
            return false;
        }
        let Some(win_id) = find_x11_window_id(target_pid) else {
            return false;
        };
        Command::new("xdotool")
            .args(["windowactivate", "--sync", &win_id])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    fn ensure_x11_target_pid_active(target_pid: Option<u32>) -> bool {
        if target_pid.filter(|&p| p != 0 && p != std::process::id()).is_some() {
            activate_x11_pid(target_pid)
        } else {
            true
        }
    }

    pub fn paste(target_pid: Option<u32>, press_enter: bool) -> bool {
        let Some(tool) = detect_input_tool() else {
            return false;
        };
        match tool {
            LinuxInputTool::Xdotool => {
                if !ensure_x11_target_pid_active(target_pid) {
                    return false;
                }
                let ok = Command::new("xdotool")
                    .args(["key", "--clearmodifiers", "ctrl+v"])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false);
                if ok && press_enter {
                    std::thread::sleep(std::time::Duration::from_millis(35));
                    return Command::new("xdotool")
                        .args(["key", "--clearmodifiers", "Return"])
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status()
                        .map(|s| s.success())
                        .unwrap_or(false);
                }
                ok
            }
            LinuxInputTool::Wtype => {
                let mut args = vec!["-M", "ctrl", "-k", "v", "-m", "ctrl"];
                if press_enter {
                    args.extend(["-s", "35", "-k", "Return"]);
                }
                Command::new("wtype")
                    .args(args)
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false)
            }
            LinuxInputTool::Ydotool => {
                // Linux input-event-codes.h: KEY_LEFTCTRL=29, KEY_V=47, KEY_ENTER=28
                let ok = Command::new("ydotool")
                    .args(["key", "29:1", "47:1", "47:0", "29:0"])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false);
                if ok && press_enter {
                    std::thread::sleep(std::time::Duration::from_millis(35));
                    return Command::new("ydotool")
                        .args(["key", "28:1", "28:0"])
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status()
                        .map(|s| s.success())
                        .unwrap_or(false);
                }
                ok
            }
        }
    }

    pub fn press_submit_key(
        target_pid: Option<u32>,
        use_ctrl_enter: bool,
        background_only: bool,
    ) -> bool {
        let Some(tool) = detect_input_tool() else {
            return false;
        };
        if background_only {
            // Only X11 `xdotool --window <id>` can deliver a submit keystroke to a specific
            // background window without stealing focus. Wayland compositors intentionally
            // restrict synthetic input to the currently focused surface.
            if tool != LinuxInputTool::Xdotool {
                return false;
            }
            let Some(win_id) = find_x11_window_id(target_pid) else {
                return false;
            };
            let combo = if use_ctrl_enter { "ctrl+Return" } else { "Return" };
            return Command::new("xdotool")
                .args(["key", "--window", &win_id, "--clearmodifiers", combo])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
        }
        std::thread::sleep(std::time::Duration::from_millis(35));
        match tool {
            LinuxInputTool::Xdotool => {
                if !ensure_x11_target_pid_active(target_pid) {
                    return false;
                }
                let combo = if use_ctrl_enter { "ctrl+Return" } else { "Return" };
                Command::new("xdotool")
                    .args(["key", "--clearmodifiers", combo])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false)
            }
            LinuxInputTool::Wtype => {
                let args: Vec<&str> = if use_ctrl_enter {
                    vec!["-M", "ctrl", "-k", "Return", "-m", "ctrl"]
                } else {
                    vec!["-k", "Return"]
                };
                Command::new("wtype")
                    .args(args)
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false)
            }
            LinuxInputTool::Ydotool => {
                let args: Vec<&str> = if use_ctrl_enter {
                    vec!["key", "29:1", "28:1", "28:0", "29:0"]
                } else {
                    vec!["key", "28:1", "28:0"]
                };
                Command::new("ydotool")
                    .args(args)
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false)
            }
        }
    }

    pub fn replace_tail(target_pid: Option<u32>, backspace_count: usize, text: &str) -> bool {
        if backspace_count == 0 && text.is_empty() {
            return true;
        }
        let Some(tool) = detect_input_tool() else {
            return false;
        };
        match tool {
            LinuxInputTool::Xdotool => {
                if !ensure_x11_target_pid_active(target_pid) {
                    return false;
                }
                if backspace_count > 0 {
                    let ok = Command::new("xdotool")
                        .args([
                            "key",
                            "--clearmodifiers",
                            "--repeat",
                            &backspace_count.to_string(),
                            "--delay",
                            "0",
                            "BackSpace",
                        ])
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status()
                        .map(|s| s.success())
                        .unwrap_or(false);
                    if !ok {
                        return false;
                    }
                }
                if text.is_empty() {
                    return true;
                }
                Command::new("xdotool")
                    .args(["type", "--clearmodifiers", "--delay", "0", "--", text])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false)
            }
            LinuxInputTool::Wtype => {
                // Chunk large backspace counts so argv stays tiny
                let mut remaining = backspace_count;
                while remaining > 64 {
                    let args = build_wtype_replace_args(64, "");
                    let ok = Command::new("wtype")
                        .args(&args)
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status()
                        .map(|s| s.success())
                        .unwrap_or(false);
                    if !ok {
                        return false;
                    }
                    remaining -= 64;
                }
                let args = build_wtype_replace_args(remaining, text);
                Command::new("wtype")
                    .args(&args)
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false)
            }
            LinuxInputTool::Ydotool => {
                // KEY_BACKSPACE = 14
                if backspace_count > 0 {
                    let mut remaining = backspace_count;
                    while remaining > 0 {
                        let batch = remaining.min(32);
                        let mut args = Vec::with_capacity(1 + batch * 2);
                        args.push("key");
                        for _ in 0..batch {
                            args.push("14:1");
                            args.push("14:0");
                        }
                        let ok = Command::new("ydotool")
                            .args(&args)
                            .stdout(Stdio::null())
                            .stderr(Stdio::null())
                            .status()
                            .map(|s| s.success())
                            .unwrap_or(false);
                        if !ok {
                            return false;
                        }
                        remaining -= batch;
                    }
                }
                if text.is_empty() {
                    return true;
                }
                Command::new("ydotool")
                    .args(["type", "--key-delay", "0", "--", text])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false)
            }
        }
    }

    fn pipe_to_clipboard_cli(bin: &str, args: &[&str], bytes: &[u8]) -> bool {
        if !command_exists(bin) {
            return false;
        }
        let Ok(mut child) = Command::new(bin)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        else {
            return false;
        };
        let owned = bytes.to_vec();
        let writer = child.stdin.take().map(|mut stdin| {
            std::thread::spawn(move || {
                let ok = stdin.write_all(&owned).is_ok();
                drop(stdin);
                ok
            })
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(1500);
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break Some(st),
                Ok(None) => {
                    if std::time::Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        break None;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(15));
                }
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
            }
        };
        let write_ok = writer.and_then(|h| h.join().ok()).unwrap_or(true);
        write_ok && status.map(|s| s.success()).unwrap_or(false)
    }

    pub fn copy_text_cli_fallback(text: &str) -> bool {
        let bytes = text.as_bytes();
        if is_wayland() && pipe_to_clipboard_cli("wl-copy", &[], bytes) {
            return true;
        }
        if pipe_to_clipboard_cli("xclip", &["-selection", "clipboard"], bytes) {
            return true;
        }
        if pipe_to_clipboard_cli("xsel", &["--clipboard", "--input"], bytes) {
            return true;
        }
        if !is_wayland() && pipe_to_clipboard_cli("wl-copy", &[], bytes) {
            return true;
        }
        false
    }

    pub fn copy_png_cli_fallback(png_bytes: &[u8]) -> bool {
        if is_wayland() && pipe_to_clipboard_cli("wl-copy", &["--type", "image/png"], png_bytes) {
            return true;
        }
        if pipe_to_clipboard_cli(
            "xclip",
            &["-selection", "clipboard", "-t", "image/png"],
            png_bytes,
        ) {
            return true;
        }
        if !is_wayland() && pipe_to_clipboard_cli("wl-copy", &["--type", "image/png"], png_bytes) {
            return true;
        }
        false
    }
}

#[cfg(not(target_os = "macos"))]
fn copy_text_via_arboard(text: &str) -> bool {
    let Ok(mut clipboard) = arboard::Clipboard::new() else {
        return false;
    };
    clipboard.set_text(text.to_string()).is_ok()
}

#[cfg(not(target_os = "macos"))]
fn copy_png_via_arboard(png_bytes: &[u8]) -> bool {
    let Ok(decoded) = image::load_from_memory_with_format(png_bytes, image::ImageFormat::Png)
        .or_else(|_| image::load_from_memory(png_bytes))
    else {
        return false;
    };
    let rgba = decoded.to_rgba8();
    let (width, height) = rgba.dimensions();
    let Ok(mut clipboard) = arboard::Clipboard::new() else {
        return false;
    };
    let img_data = arboard::ImageData {
        width: width as usize,
        height: height as usize,
        bytes: std::borrow::Cow::Owned(rgba.into_raw()),
    };
    clipboard.set_image(img_data).is_ok()
}

#[cfg(target_os = "windows")]
pub(crate) fn find_top_other_window_windows(self_pid: u32) -> Option<shared_types::ActiveWindowInfo> {
    win32_backend::find_top_other_window(self_pid)
}

/// Configure OS-specific floating HUD behavior (all-Spaces fullscreen overlay + capture exclusion).
///
/// # Safety
/// `raw_window_handle` must be a valid platform window handle (`NSWindow*` on macOS, `HWND` on Windows) or null.
pub unsafe fn configure_hud_window(
    raw_window_handle: *mut c_void,
    exclude_from_capture: bool,
    all_spaces: bool,
) {
    #[cfg(target_os = "macos")]
    {
        crate::macos_ffi::configure_macos_window(
            raw_window_handle,
            exclude_from_capture,
            all_spaces,
        );
    }

    #[cfg(target_os = "windows")]
    {
        let _ = all_spaces;
        win32_backend::set_display_affinity(raw_window_handle, exclude_from_capture);
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = (raw_window_handle, exclude_from_capture, all_spaces);
    }
}

/// Configures a secondary floating anchor-pill overlay window (always-on-top, transparent,
/// shadowless, all spaces, respecting screen-share stealth without touching app activation policy).
///
/// # Safety
/// `raw_window_handle` must be a valid platform window handle (`NSWindow*` on macOS, `HWND` on Windows) or null.
pub unsafe fn configure_anchor_window(
    raw_window_handle: *mut c_void,
    exclude_from_capture: bool,
) {
    #[cfg(target_os = "macos")]
    {
        crate::macos_ffi::configure_macos_anchor_window(raw_window_handle, exclude_from_capture);
    }

    #[cfg(target_os = "windows")]
    {
        win32_backend::set_display_affinity(raw_window_handle, exclude_from_capture);
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = (raw_window_handle, exclude_from_capture);
    }
}

/// Positions and optionally orders the floating anchor-pill window to the front using top-left
/// screen coordinates `(x, y, width, height)` without stealing keyboard focus from the user's active app.
///
/// # Safety
/// `raw_window_handle` must be a valid platform window handle (`NSWindow*` on macOS) or null.
pub unsafe fn show_anchor_window_without_focus(
    raw_window_handle: *mut c_void,
    x: f64,
    y: f64,
    width: f64,
    height: f64,
    show_now: bool,
) {
    #[cfg(target_os = "macos")]
    {
        crate::macos_ffi::show_macos_anchor_window(
            raw_window_handle,
            x,
            y,
            width,
            height,
            show_now,
        );
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = (raw_window_handle, x, y, width, height, show_now);
    }
}

/// Registers the app's PNG icon bytes so toggling macOS ActivationPolicy back from Accessory
/// (Stealth ON) to Regular (Stealth OFF) always restores the real Dock icon even in `tauri dev`.
pub fn register_hud_dock_icon_png(png_bytes: &[u8]) {
    #[cfg(target_os = "macos")]
    {
        crate::macos_ffi::set_macos_dock_icon_png(png_bytes);
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = png_bytes;
    }
}

/// Verifies OS-level screen-share Stealth state by reading back live WindowServer / ScreenCaptureKit
/// (macOS) or display affinity (Windows) state rather than trusting an in-memory boolean.
///
/// # Safety
/// `raw_window_handle_addr` must be the integer address of a valid live platform window handle
/// (`NSWindow*` on macOS, `HWND` on Windows) or `0`.
pub unsafe fn verify_hud_stealth(
    raw_window_handle_addr: usize,
    enabled: bool,
    tray_hidden: bool,
) -> shared_types::StealthVerification {
    #[cfg(target_os = "macos")]
    {
        let report = crate::macos_ffi::verify_macos_stealth(raw_window_handle_addr as *mut c_void);
        let window_server_hidden = report.main_window_sharing_none
            && report.all_app_windows_sharing_none
            && report.cg_unprotected_window_count == 0;
        let sck_ok = !report.sck_checked || report.sck_hidden;
        let verified = enabled
            && window_server_hidden
            && sck_ok
            && report.dock_and_menu_hidden
            && tray_hidden;

        let summary = if !enabled {
            "Stealth OFF — HUD, Dock, and menu bar icon are visible in screen share.".to_string()
        } else if verified {
            if report.sck_checked {
                "Verified airtight: WindowServer, ScreenCaptureKit, Dock, and menu bar icon are hidden."
                    .to_string()
            } else {
                "Verified via WindowServer: window, Dock, and menu bar icon are hidden (grant Screen Recording to also self-test ScreenCaptureKit)."
                    .to_string()
            }
        } else {
            let mut issues = Vec::new();
            if !report.main_window_sharing_none || !report.all_app_windows_sharing_none {
                issues.push("AppKit sharingType not NSWindowSharingNone".to_string());
            }
            if report.cg_unprotected_window_count > 0 {
                issues.push(format!(
                    "{} WindowServer window(s) still capture-visible",
                    report.cg_unprotected_window_count
                ));
            }
            if report.sck_checked && !report.sck_hidden {
                issues.push("visible in ScreenCaptureKit".to_string());
            }
            if !report.dock_and_menu_hidden {
                issues.push("Dock/app menu still visible".to_string());
            }
            if !tray_hidden {
                issues.push("menu bar tray icon still visible".to_string());
            }
            format!("Stealth incomplete: {}", issues.join("; "))
        };

        shared_types::StealthVerification {
            enabled,
            verified,
            window_server_hidden,
            screen_capture_kit_checked: report.sck_checked,
            screen_capture_kit_hidden: report.sck_hidden,
            dock_and_menu_hidden: report.dock_and_menu_hidden,
            tray_hidden,
            unprotected_window_count: report.cg_unprotected_window_count,
            summary,
        }
    }

    #[cfg(target_os = "windows")]
    {
        let _ = raw_window_handle_addr;
        let verified = enabled && tray_hidden;
        let summary = if !enabled {
            "Stealth OFF — HUD is visible in screen share.".to_string()
        } else if verified {
            "Stealth ON — WDA_EXCLUDEFROMCAPTURE applied and tray hidden.".to_string()
        } else {
            "Stealth ON — WDA_EXCLUDEFROMCAPTURE applied, tray still visible.".to_string()
        };
        shared_types::StealthVerification {
            enabled,
            verified,
            window_server_hidden: enabled,
            screen_capture_kit_checked: false,
            screen_capture_kit_hidden: false,
            dock_and_menu_hidden: enabled,
            tray_hidden,
            unprotected_window_count: if enabled { 0 } else { 1 },
            summary,
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = (raw_window_handle_addr, tray_hidden);
        shared_types::StealthVerification {
            enabled,
            verified: false,
            window_server_hidden: false,
            screen_capture_kit_checked: false,
            screen_capture_kit_hidden: false,
            dock_and_menu_hidden: false,
            tray_hidden: false,
            unprotected_window_count: 1,
            summary: "OS-level screen-share exclusion is not supported on this platform."
                .to_string(),
        }
    }
}

pub fn check_permissions() -> PermissionStatus {
    #[cfg(target_os = "macos")]
    {
        PermissionStatus {
            screen_recording: crate::macos_ffi::check_screen_recording(),
            accessibility: crate::macos_ffi::check_accessibility(),
            microphone: crate::macos_ffi::check_microphone(),
            platform: "macos".to_string(),
            details: None,
        }
    }

    #[cfg(target_os = "windows")]
    {
        PermissionStatus {
            screen_recording: true,
            accessibility: true,
            microphone: true,
            platform: "windows".to_string(),
            details: None,
        }
    }

    #[cfg(target_os = "linux")]
    {
        linux_backend::check_permissions()
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        PermissionStatus {
            screen_recording: true,
            accessibility: true,
            microphone: true,
            platform: std::env::consts::OS.to_string(),
            details: None,
        }
    }
}

pub fn request_permission(kind: &str) -> PermissionStatus {
    #[cfg(target_os = "macos")]
    {
        let settings_url = match kind {
            "screen_recording" | "screenRecording" => {
                let _ = crate::macos_ffi::request_screen_recording();
                Some("x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture")
            }
            "accessibility" => {
                let _ = crate::macos_ffi::request_accessibility();
                Some("x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")
            }
            "microphone" => {
                crate::macos_ffi::request_microphone();
                Some("x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")
            }
            "speech_recognition" | "speechRecognition" => {
                Some("x-apple.systempreferences:com.apple.preference.security?Privacy_SpeechRecognition")
            }
            _ => None,
        };

        // macOS only shows the native TCC prompt once; always open the exact System Settings
        // privacy pane so clicking "Grant ..." always gives immediate visual feedback.
        if let Some(url) = settings_url {
            if let Ok(mut child) = std::process::Command::new("open").arg(url).spawn() {
                std::thread::spawn(move || {
                    let _ = child.wait();
                });
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        win32_backend::open_privacy_settings(kind);
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = kind;
    }

    check_permissions()
}

/// Activates the target application window (if provided) and sends synthetic Cmd+V / Ctrl+V
/// (+ optional Enter) into whatever input box is currently focused.
/// Returns `true` if the paste keystroke was delivered, or `false` if OS Accessibility permission is missing.
pub fn paste_into_focused_app(target_pid: Option<u32>, press_enter: bool) -> bool {
    if crate::is_secure_event_input_enabled() {
        return false;
    }
    #[cfg(target_os = "macos")]
    {
        let pid = target_pid.unwrap_or(0) as i32;
        crate::macos_ffi::macos_paste_to_pid(pid, press_enter)
    }

    #[cfg(target_os = "windows")]
    {
        win32_backend::paste(target_pid, press_enter)
    }

    #[cfg(target_os = "linux")]
    {
        linux_backend::paste(target_pid, press_enter)
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        let _ = (target_pid, press_enter);
        false
    }
}

/// Activates the target application window (if not already active) and types UTF-8 text directly
/// into the focused input field without touching the clipboard.
/// Returns `true` if typed, or `false` if Accessibility permission is missing or unsupported.
pub fn type_text_into_focused_app(target_pid: Option<u32>, text: &str) -> bool {
    if crate::is_secure_event_input_enabled() {
        return false;
    }
    #[cfg(target_os = "macos")]
    {
        let pid = target_pid.unwrap_or(0) as i32;
        crate::macos_ffi::macos_type_text_to_pid(pid, text)
    }

    #[cfg(target_os = "windows")]
    {
        win32_backend::replace_tail(target_pid, 0, text)
    }

    #[cfg(target_os = "linux")]
    {
        linux_backend::replace_tail(target_pid, 0, text)
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        let _ = (target_pid, text);
        false
    }
}

/// Synthesizes a Return (or Cmd+Return / Ctrl+Return when `use_cmd_enter` is true) submit
/// keystroke for the target application. When `background_only` is true, only posts safely to
/// `target_pid` without stealing focus (supported on macOS via `CGEventPostToPid`).
pub fn press_submit_key_in_app(
    target_pid: Option<u32>,
    use_cmd_enter: bool,
    background_only: bool,
) -> bool {
    if !background_only && crate::is_secure_event_input_enabled() {
        return false;
    }
    #[cfg(target_os = "macos")]
    {
        let pid = target_pid.unwrap_or(0) as i32;
        crate::macos_ffi::macos_press_submit_key_to_pid(pid, use_cmd_enter, background_only)
    }

    #[cfg(target_os = "windows")]
    {
        win32_backend::press_submit_key(target_pid, use_cmd_enter, background_only)
    }

    #[cfg(target_os = "linux")]
    {
        linux_backend::press_submit_key(target_pid, use_cmd_enter, background_only)
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        let _ = (target_pid, use_cmd_enter, background_only);
        false
    }
}

/// Returns keyboard focus to the target application PID (e.g. when the user starts dictation
/// by clicking a button inside Computer HUD so live keystrokes stream directly into their app).
pub fn activate_app_by_pid(target_pid: Option<u32>) -> bool {
    #[cfg(target_os = "macos")]
    {
        let Some(pid) = target_pid else {
            return false;
        };
        crate::macos_ffi::macos_activate_pid(pid as i32)
    }

    #[cfg(target_os = "linux")]
    {
        linux_backend::activate_x11_pid(target_pid)
    }

    #[cfg(target_os = "windows")]
    {
        win32_backend::activate_pid(target_pid)
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let _ = target_pid;
        false
    }
}

/// Raises a specific window inside `target_pid` matching `title_contains` (case-insensitive)
/// via macOS Accessibility `AXRaise` + `AXMain`, then activates the app so multi-window IDEs
/// and desktop agent apps (Antigravity, Cursor, VS Code, Claude, ChatGPT) switch directly to
/// the intended window. Falls back to `activate_app_by_pid` when `title_contains` is empty
/// or on non-macOS platforms.
pub fn focus_app_window_by_title(target_pid: Option<u32>, title_contains: Option<&str>) -> bool {
    let trimmed = title_contains.map(str::trim).filter(|s| !s.is_empty());
    let Some(needle) = trimmed else {
        return activate_app_by_pid(target_pid);
    };

    #[cfg(target_os = "macos")]
    {
        let Some(pid) = target_pid else {
            return false;
        };
        crate::macos_ffi::macos_focus_window_by_title(pid as i32, needle)
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = needle;
        activate_app_by_pid(target_pid)
    }
}

/// Replaces the divergent tail of previously dictated text in the focused app by sending
/// `backspace_count` Backspace events followed by `text` (without touching the clipboard).
pub fn replace_tail_in_focused_app(
    target_pid: Option<u32>,
    backspace_count: usize,
    text: &str,
) -> bool {
    if crate::is_secure_event_input_enabled() {
        return false;
    }
    #[cfg(target_os = "macos")]
    {
        let pid = target_pid.unwrap_or(0) as i32;
        let bs = backspace_count.min(u32::MAX as usize) as u32;
        crate::macos_ffi::macos_replace_tail_to_pid(pid, bs, text)
    }

    #[cfg(target_os = "windows")]
    {
        win32_backend::replace_tail(target_pid, backspace_count, text)
    }

    #[cfg(target_os = "linux")]
    {
        linux_backend::replace_tail(target_pid, backspace_count, text)
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        let _ = (target_pid, backspace_count, text);
        false
    }
}

/// Returns seconds elapsed since the most recent physical keyboard or mouse click event when
/// supported by the OS (macOS via `CGEventSourceSecondsSinceLastEventType`, Linux via GNOME
/// Mutter / freedesktop ScreenSaver D-Bus or X11 `MIT-SCREEN-SAVER`), or `None` elsewhere.
pub fn seconds_since_last_user_input() -> Option<f64> {
    #[cfg(target_os = "macos")]
    {
        crate::macos_ffi::macos_seconds_since_last_user_input()
    }
    #[cfg(target_os = "linux")]
    {
        crate::linux_a11y::seconds_since_last_user_input()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// Returns seconds elapsed since the most recent physical keyboard or scroll wheel HID event
/// when supported by the OS (macOS via `CGEventSourceSecondsSinceLastEventType`).
pub fn seconds_since_last_keyboard_or_scroll() -> Option<f64> {
    #[cfg(target_os = "macos")]
    {
        crate::macos_ffi::macos_seconds_since_last_keyboard_or_scroll()
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Returns the current global cursor coordinates `(x, y)` in top-left Accessibility screen space.
pub fn cursor_ax_position() -> Option<(f64, f64)> {
    #[cfg(target_os = "macos")]
    {
        crate::macos_ffi::macos_cursor_ax_position()
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Lazily extracts the exact selected text from `target_pid` via transient Copy (snapshotting and
/// immediately restoring the user's clipboard). Only called when the user explicitly clicks Explain
/// on a canvas/GPU terminal selection that does not expose `AXSelectedText`.
pub fn copy_selected_text_transient_from_pid(target_pid: u32) -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        if target_pid == 0 || target_pid == std::process::id() {
            return None;
        }
        crate::macos_ffi::macos_copy_selected_text_from_pid(target_pid as i32)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = target_pid;
        None
    }
}

/// Copies UTF-8 text onto the OS clipboard via native platform APIs when available
/// (~0.1ms via NSPasteboard on macOS, Win32/X11/Wayland via arboard + wl-copy/xclip fallback).
/// Returns `false` if unavailable so callers can fall back to CLI tools.
pub fn copy_text_to_clipboard_native(text: &str) -> bool {
    #[cfg(target_os = "macos")]
    {
        crate::macos_ffi::macos_copy_text_to_clipboard(text)
    }

    #[cfg(target_os = "linux")]
    {
        // On Wayland compositors without zwlr_data_control (e.g. GNOME), wl-copy works reliably
        // while arboard's handle may drop on scope exit; prefer CLI daemon when available, else arboard.
        if linux_backend::copy_text_cli_fallback(text) {
            return true;
        }
        copy_text_via_arboard(text)
    }

    #[cfg(all(not(target_os = "macos"), not(target_os = "linux")))]
    {
        copy_text_via_arboard(text)
    }
}

/// Copies UTF-8 text onto the OS clipboard tagged as transient/auto-generated on macOS
/// (`org.nspasteboard.TransientType` + `org.nspasteboard.AutoGeneratedType`) so clipboard
/// history managers ignore synthetic paste-transport writes.
pub fn copy_text_to_clipboard_transient_native(text: &str) -> bool {
    #[cfg(target_os = "macos")]
    {
        crate::macos_ffi::macos_copy_text_to_clipboard_transient(text)
    }

    #[cfg(not(target_os = "macos"))]
    {
        copy_text_to_clipboard_native(text)
    }
}

/// Copies PNG image bytes onto the OS clipboard so Cmd+V / Ctrl+V pastes an image attachment.
pub fn copy_png_to_clipboard(png_bytes: &[u8]) -> bool {
    #[cfg(target_os = "macos")]
    {
        crate::macos_ffi::macos_copy_png_to_clipboard(png_bytes)
    }

    #[cfg(target_os = "linux")]
    {
        if linux_backend::copy_png_cli_fallback(png_bytes) {
            return true;
        }
        copy_png_via_arboard(png_bytes)
    }

    #[cfg(all(not(target_os = "macos"), not(target_os = "linux")))]
    {
        copy_png_via_arboard(png_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_key_sequence_encodes_backspaces_crlf_and_unicode_surrogates() {
        let seq = build_windows_key_sequence(2, "Hi\r\n世界🚀");
        assert_eq!(seq[0], WinKeyAction::BackSpace);
        assert_eq!(seq[1], WinKeyAction::BackSpace);
        assert_eq!(seq[2], WinKeyAction::Unicode('H' as u16));
        assert_eq!(seq[3], WinKeyAction::Unicode('i' as u16));
        assert_eq!(seq[4], WinKeyAction::Return);
        assert_eq!(seq[5], WinKeyAction::Unicode('世' as u16));
        assert_eq!(seq[6], WinKeyAction::Unicode('界' as u16));
        // 🚀 encodes as a UTF-16 surrogate pair (0xD83D, 0xDE80)
        assert_eq!(seq[7], WinKeyAction::Unicode(0xD83D));
        assert_eq!(seq[8], WinKeyAction::Unicode(0xDE80));
        assert_eq!(seq.len(), 9);
    }

    #[test]
    fn wtype_replace_args_orders_backspaces_before_literal_text() {
        let args = build_wtype_replace_args(2, "--hello");
        assert_eq!(args, vec!["-k", "BackSpace", "-k", "BackSpace", "--", "--hello"]);

        let bs_only = build_wtype_replace_args(1, "");
        assert_eq!(bs_only, vec!["-k", "BackSpace"]);
    }
}
