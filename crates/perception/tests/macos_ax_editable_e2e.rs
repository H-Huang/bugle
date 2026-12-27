#![cfg(target_os = "macos")]

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const SWIFT_HARNESS: &str = r#"
import AppKit
import Foundation
import WebKit

final class HarnessDelegate: NSObject, NSApplicationDelegate, WKNavigationDelegate, NSTextFieldDelegate {
    var window: NSWindow!
    var textField: NSTextField!
    var secureField: NSSecureTextField!
    var button: NSButton!
    var webView: WKWebView!
    var webReady = false
    var submitCount = 0

    func control(_ control: NSControl, textView: NSTextView, doCommandBy commandSelector: Selector) -> Bool {
        if commandSelector == #selector(NSResponder.insertNewline(_:)) {
            submitCount += 1
            return true
        }
        return false
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let frame = NSRect(x: 80, y: 80, width: 420, height: 260)
        window = NSWindow(
            contentRect: frame,
            styleMask: [.titled, .closable],
            backing: .buffered,
            defer: false
        )
        window.title = "HUD AX Editable Test Harness"

        let content = window.contentView!
        textField = NSTextField(frame: NSRect(x: 20, y: 210, width: 380, height: 26))
        textField.stringValue = "hello"
        textField.delegate = self
        content.addSubview(textField)

        secureField = NSSecureTextField(frame: NSRect(x: 20, y: 174, width: 380, height: 26))
        secureField.stringValue = "secret"
        content.addSubview(secureField)

        button = NSButton(frame: NSRect(x: 20, y: 136, width: 140, height: 28))
        button.title = "Not Editable"
        content.addSubview(button)

        webView = WKWebView(frame: NSRect(x: 20, y: 16, width: 380, height: 110))
        webView.navigationDelegate = self
        content.addSubview(webView)
        webView.loadHTMLString(
            "<html><body><div id='ed' contenteditable='true' style='min-height:60px'><span>nested text</span></div></body></html>",
            baseURL: nil
        )

        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        emit("READY \(ProcessInfo.processInfo.processIdentifier)")
        startCommandLoop()
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        webReady = true
    }

    func emit(_ line: String) {
        FileHandle.standardOutput.write((line + "\n").data(using: .utf8)!)
    }

    func startCommandLoop() {
        DispatchQueue.global(qos: .userInitiated).async {
            while let line = readLine() {
                let cmd = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if cmd == "quit" {
                    DispatchQueue.main.async { NSApp.terminate(nil) }
                    return
                }
                DispatchQueue.main.async {
                    NSApp.activate(ignoringOtherApps: true)
                    self.window.makeKeyAndOrderFront(nil)
                    switch cmd {
                    case "focus_text":
                        self.window.makeFirstResponder(self.textField)
                        self.emit("OK focus_text")
                    case "clear_and_focus_text":
                        self.submitCount = 0
                        self.textField.stringValue = ""
                        self.window.makeFirstResponder(self.textField)
                        if let editor = self.window.fieldEditor(true, for: self.textField) {
                            editor.selectedRange = NSRange(location: 0, length: 0)
                        }
                        self.emit("OK clear_and_focus_text")
                    case "read_text":
                        let current = self.textField.currentEditor()?.string ?? self.textField.stringValue
                        let encoded = (try? JSONSerialization.data(withJSONObject: [current]))
                            .flatMap { String(data: $0, encoding: .utf8) } ?? "[\"\"]"
                        self.emit("TEXT \(encoded)")
                    case "read_submits":
                        self.emit("SUBMITS \(self.submitCount)")
                    case "focus_secure":
                        self.window.makeFirstResponder(self.secureField)
                        self.emit("OK focus_secure")
                    case "focus_button":
                        self.window.makeFirstResponder(self.button)
                        self.emit("OK focus_button")
                    case "focus_web_editable":
                        self.window.makeFirstResponder(self.webView)
                        self.webView.evaluateJavaScript(
                            "(() => { const el = document.getElementById('ed'); el.focus(); const range = document.createRange(); range.selectNodeContents(el.firstChild); const sel = window.getSelection(); sel.removeAllRanges(); sel.addRange(range); return true; })()"
                        ) { _, _ in
                            self.emit("OK focus_web_editable")
                        }
                    default:
                        self.emit("ERR unknown")
                    }
                }
            }
            DispatchQueue.main.async { NSApp.terminate(nil) }
        }
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let delegate = HarnessDelegate()
app.delegate = delegate
app.run()
"#;

fn poll_editable(pid: u32, expected: Option<bool>, timeout: Duration) -> Option<bool> {
    let deadline = Instant::now() + timeout;
    let mut last = None;
    while Instant::now() < deadline {
        last = perception::inspect_focused_element_editable(pid);
        if last == expected {
            return last;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    last
}

/// Real macOS Accessibility E2E test verifying `inspect_focused_element_editable` across:
/// - native `NSTextField` (`Some(true)`)
/// - native `NSSecureTextField` (`Some(false)`)
/// - non-text `NSButton` (`Some(false)`)
/// - `WKWebView` nested `contenteditable` editor (`Some(true)`)
///
/// Run explicitly with Accessibility permission granted to your terminal:
/// `CARGO_TARGET_DIR=target cargo test -p perception --test macos_ax_editable_e2e -- --ignored --nocapture`
#[test]
#[ignore = "requires macOS desktop session and Accessibility (TCC) permission"]
fn macos_ax_editable_detects_native_password_button_and_contenteditable() {
    let perms = perception::check_permissions();
    assert!(
        perms.accessibility,
        "Accessibility permission must be granted to run macos_ax_editable_e2e"
    );

    let script_path = std::env::temp_dir().join(format!(
        "hud_ax_editable_harness_{}.swift",
        std::process::id()
    ));
    std::fs::write(&script_path, SWIFT_HARNESS).expect("write swift harness");

    let mut child = Command::new("/usr/bin/swift")
        .arg(&script_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn swift harness");

    let mut stdin = child.stdin.take().expect("harness stdin");
    let stdout = child.stdout.take().expect("harness stdout");
    let mut reader = BufReader::new(stdout);

    let mut ready_line = String::new();
    reader
        .read_line(&mut ready_line)
        .expect("read READY line from harness");
    let pid: u32 = ready_line
        .trim()
        .strip_prefix("READY ")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("unexpected harness READY line: {ready_line:?}"));

    let run_case = |stdin: &mut std::process::ChildStdin,
                    reader: &mut BufReader<std::process::ChildStdout>,
                    cmd: &str,
                    expected: Option<bool>| {
        writeln!(stdin, "{cmd}").expect("send harness cmd");
        stdin.flush().expect("flush harness cmd");
        let mut ack = String::new();
        reader.read_line(&mut ack).expect("read harness ack");
        assert!(
            ack.starts_with("OK "),
            "harness rejected {cmd}: {ack:?}"
        );
        let actual = poll_editable(pid, expected, Duration::from_secs(3));
        assert_eq!(
            actual, expected,
            "inspect_focused_element_editable({pid}) for {cmd}"
        );
    };

    run_case(&mut stdin, &mut reader, "focus_text", Some(true));
    run_case(&mut stdin, &mut reader, "focus_secure", Some(false));
    run_case(&mut stdin, &mut reader, "focus_button", Some(false));
    run_case(&mut stdin, &mut reader, "focus_web_editable", Some(true));

    let _ = writeln!(stdin, "quit");
    let _ = stdin.flush();
    let _ = child.wait();
    let _ = std::fs::remove_file(&script_path);
}

fn send_harness_cmd(
    stdin: &mut std::process::ChildStdin,
    reader: &mut BufReader<std::process::ChildStdout>,
    cmd: &str,
) -> String {
    writeln!(stdin, "{cmd}").expect("send harness cmd");
    stdin.flush().expect("flush harness cmd");
    let mut line = String::new();
    reader.read_line(&mut line).expect("read harness reply");
    line.trim().to_string()
}

fn poll_harness_text(
    stdin: &mut std::process::ChildStdin,
    reader: &mut BufReader<std::process::ChildStdout>,
    expected: &str,
    timeout: Duration,
) -> String {
    let deadline = Instant::now() + timeout;
    let mut last = String::new();
    while Instant::now() < deadline {
        let raw = send_harness_cmd(stdin, reader, "read_text");
        if let Some(json_str) = raw.strip_prefix("TEXT ") {
            if let Ok(arr) = serde_json::from_str::<Vec<String>>(json_str) {
                if let Some(val) = arr.into_iter().next() {
                    last = val;
                    if last == expected {
                        return last;
                    }
                }
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    last
}

fn poll_harness_submits(
    stdin: &mut std::process::ChildStdin,
    reader: &mut BufReader<std::process::ChildStdout>,
    expected: usize,
    timeout: Duration,
) -> usize {
    let deadline = Instant::now() + timeout;
    let mut last = 0usize;
    while Instant::now() < deadline {
        let raw = send_harness_cmd(stdin, reader, "read_submits");
        if let Some(n) = raw.strip_prefix("SUBMITS ").and_then(|s| s.parse().ok()) {
            last = n;
            if last >= expected {
                return last;
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    last
}

/// Real macOS `CGEvent` keystroke, Unicode tail-replace, and background `CGEventPostToPid`
/// submit E2E test against an isolated AppKit `NSTextField` harness window.
///
/// Run explicitly with Accessibility permission granted to your terminal:
/// `CARGO_TARGET_DIR=target cargo test -p perception --test macos_ax_editable_e2e macos_live_cgevent_typing_tail_replace_unicode_and_submit_e2e -- --ignored --nocapture`
#[test]
#[ignore = "requires macOS desktop session and Accessibility (TCC) permission"]
fn macos_live_cgevent_typing_tail_replace_unicode_and_submit_e2e() {
    let perms = perception::check_permissions();
    assert!(
        perms.accessibility,
        "Accessibility permission must be granted to run macos_live_cgevent_typing_tail_replace_unicode_and_submit_e2e"
    );

    let script_path = std::env::temp_dir().join(format!(
        "hud_cgevent_actuation_harness_{}.swift",
        std::process::id()
    ));
    std::fs::write(&script_path, SWIFT_HARNESS).expect("write swift harness");

    let mut child = Command::new("/usr/bin/swift")
        .arg(&script_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn swift harness");

    let mut stdin = child.stdin.take().expect("harness stdin");
    let stdout = child.stdout.take().expect("harness stdout");
    let mut reader = BufReader::new(stdout);

    let mut ready_line = String::new();
    reader
        .read_line(&mut ready_line)
        .expect("read READY line from harness");
    let pid: u32 = ready_line
        .trim()
        .strip_prefix("READY ")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("unexpected harness READY line: {ready_line:?}"));

    let ack = send_harness_cmd(&mut stdin, &mut reader, "clear_and_focus_text");
    assert_eq!(ack, "OK clear_and_focus_text");
    assert_eq!(
        poll_editable(pid, Some(true), Duration::from_secs(3)),
        Some(true)
    );

    // 1. Live CGEvent typing into focused NSTextField
    assert!(
        perception::type_text_into_focused_app(Some(pid), "hello world"),
        "type_text_into_focused_app should succeed"
    );
    assert_eq!(
        poll_harness_text(&mut stdin, &mut reader, "hello world", Duration::from_secs(3)),
        "hello world"
    );

    // 2. Live tail-replace backspacing ASCII and injecting multi-byte emoji + CJK
    assert!(
        perception::replace_tail_in_focused_app(Some(pid), 5, "🚀 日本語"),
        "replace_tail_in_focused_app should succeed"
    );
    assert_eq!(
        poll_harness_text(&mut stdin, &mut reader, "hello 🚀 日本語", Duration::from_secs(3)),
        "hello 🚀 日本語"
    );

    // 3. Foreground Return submit
    assert!(
        perception::press_submit_key_in_app(Some(pid), false, false),
        "foreground press_submit_key_in_app should succeed"
    );
    assert_eq!(
        poll_harness_submits(&mut stdin, &mut reader, 1, Duration::from_secs(3)),
        1
    );

    // 4. Background-only PID-targeted submit (`CGEventPostToPid`)
    assert!(
        perception::press_submit_key_in_app(Some(pid), false, true),
        "background_only press_submit_key_in_app should succeed"
    );
    assert_eq!(
        poll_harness_submits(&mut stdin, &mut reader, 2, Duration::from_secs(3)),
        2
    );

    let _ = writeln!(stdin, "quit");
    let _ = stdin.flush();
    let _ = child.wait();
    let _ = std::fs::remove_file(&script_path);
}
