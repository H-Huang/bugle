import AppKit
import CoreGraphics
import Foundation
import GhostCursorCore

// MARK: - CLI Argument Parsing

struct CLIOptions {
    var command: String = "help"
    var positional: [String] = []
    var appName: String? = nil
    var windowId: UInt32? = nil
    var windowTitle: String? = nil
    var pid: Int32? = nil
    var windowIndex: Int? = nil
    var allWindows: Bool = false
    var live: Bool = false
    var previewOnly: Bool = false
    var allowRisky: Bool = false
    var seconds: Double = 3.0
    var secondsProvided: Bool = false
    var limit: Int = 80
    var noBorder: Bool = false

    var windowCriteria: WindowSelectionCriteria {
        WindowSelectionCriteria(
            appName: appName,
            windowId: windowId,
            windowTitle: windowTitle,
            pid: pid,
            windowIndex: windowIndex
        )
    }

    static func parse(_ args: [String]) -> CLIOptions {
        var opts = CLIOptions()
        guard args.count >= 2 else { return opts }
        opts.command = args[1].lowercased()
        var i = 2
        while i < args.count {
            let arg = args[i]
            switch arg {
            case "--app", "-a":
                if i + 1 < args.count {
                    opts.appName = args[i + 1]
                    i += 2
                    continue
                }
            case "--window-id", "-w":
                if i + 1 < args.count, let val = UInt32(args[i + 1]) {
                    opts.windowId = val
                    i += 2
                    continue
                }
            case "--window", "--title":
                if i + 1 < args.count {
                    opts.windowTitle = args[i + 1]
                    i += 2
                    continue
                }
            case "--pid":
                if i + 1 < args.count, let val = Int32(args[i + 1]) {
                    opts.pid = val
                    i += 2
                    continue
                }
            case "--index", "-i":
                if i + 1 < args.count, let val = Int(args[i + 1]) {
                    opts.windowIndex = val
                    i += 2
                    continue
                }
            case "--all-windows":
                opts.allWindows = true
            case "--seconds", "-s":
                if i + 1 < args.count, let val = Double(args[i + 1]) {
                    opts.seconds = max(0.3, min(30.0, val))
                    opts.secondsProvided = true
                    i += 2
                    continue
                }
            case "--limit", "-n":
                if i + 1 < args.count, let val = Int(args[i + 1]) {
                    opts.limit = max(1, min(400, val))
                    i += 2
                    continue
                }
            case "--live":
                opts.live = true
            case "--preview-only", "--dry-run":
                opts.previewOnly = true
            case "--allow-risky":
                opts.allowRisky = true
            case "--no-border":
                opts.noBorder = true
            case "--help", "-h":
                opts.command = "help"
            default:
                opts.positional.append(arg)
            }
            i += 1
        }
        return opts
    }
}

// MARK: - Sidecar Active Operation Tracking

private final class ActiveSidecarOperation {
    private let onCancel: (GhostAbortReason) -> Void
    private var completed = false

    init(onCancel: @escaping (GhostAbortReason) -> Void) {
        self.onCancel = onCancel
    }

    func markCompleted() {
        completed = true
    }

    func cancel(reason: GhostAbortReason) {
        guard !completed else { return }
        completed = true
        onCancel(reason)
    }
}

private func elapsedMs(since startNanos: UInt64) -> UInt64 {
    let now = DispatchTime.now().uptimeNanoseconds
    return now >= startNanos ? (now - startNanos) / 1_000_000 : 0
}

private func emitSidecarResponse(_ response: SidecarResponse) {
    let encoder = JSONEncoder()
    guard let data = try? encoder.encode(response),
          let line = String(data: data, encoding: .utf8) else {
        return
    }
    fputs(line + "\n", stdout)
    fflush(stdout)
}

private func resolveControl(
    in win: TargetAppWindow,
    controls: [AXControl],
    controlId: String?,
    target: String?
) -> AXControl? {
    if let cid = controlId?.trimmingCharacters(in: .whitespacesAndNewlines), !cid.isEmpty {
        if let exact = controls.first(where: { $0.toPayload(windowBounds: win.windowBounds).id == cid }) {
            return exact
        }
    }
    if let query = target?.trimmingCharacters(in: .whitespacesAndNewlines), !query.isEmpty {
        return AXEngine.matchControls(query: query, in: controls).first?.control
    }
    return nil
}

// MARK: - AppKit Runner

private func printUsage() {
    let text = """
    ghost-cursor — Standalone macOS Ghost Cursor & Background AX Sidecar

    Window Selectors (supported by windows, list, preview, click, demo):
      --app, -a <AppName>      Filter by application name (exact, then substring)
      --window-id, -w <wid>    Target an exact CGWindowID (unambiguous)
      --window <Title>         Filter by window title (exact, then substring)
      --pid <PID>              Filter by process ID (for duplicate app instances)
      --index, -i <1..N>       Select the Nth matched window from the list

    Usage:
      ghost-cursor windows [--app <AppName>] [--window <Title>] [--pid <PID>]
          List matching AX windows with stable window IDs, titles, bounds, and displays.

      ghost-cursor list [--app <AppName>] [--window-id <wid>] [--window <Title>] [--all-windows]
          List interactive AX controls in the target window (enables Electron/Chrome AX).
          When multiple windows match, prints a disambiguation header showing all siblings.

      ghost-cursor preview <target> [--app <AppName>] [--window-id <wid>] [--seconds 3.5] [--no-border]
          Glide ghost cursor + draw amber bounding-box around <target> without clicking
          or moving your real mouse.

      ghost-cursor click <target> [--app <AppName>] [--window-id <wid>] [--live] [--preview-only] [--allow-risky]
          Highlight <target> with pre-click anticipation (Esc, keypress, click, scroll,
          or mouse move > 42pt aborts!). Defaults to dry-run preview; pass --live to
          trigger background AXPress click without hijacking your physical cursor.
          Honors Bugle's preview-only (dry-run) setting in settings.json and --preview-only / --dry-run.

      ghost-cursor demo [--app <AppName>] [--window-id <wid>] [--no-border]
          Purely visual (zero clicks) walkthrough across up to 4 real buttons in the
          target window so you can evaluate the feel of the ghost cursor & window glow.

      ghost-cursor selftest
          Run built-in unit tests for multi-monitor coordinate conversion,
          window disambiguation, label scoring, risky/forbidden-control guards, and NDJSON codecs.

      ghost-cursor watch (alias: sidecar)
          Bidirectional NDJSON stdin/stdout sidecar protocol:
            {"id":"0","cmd":"list_windows","appName":"Google Chrome"}
            {"id":"1","cmd":"list_controls","appName":"Orca","windowId":4182}
            {"id":"2","cmd":"snapshot_ax","appName":"Orca","windowTitle":"computer-hud"}
            {"id":"3","cmd":"preview","appName":"Orca","windowId":4182,"target":"Toggle sidebar","durationMs":220,"holdMs":600}
            {"id":"4","cmd":"act","appName":"Orca","windowId":4182,"target":"Toggle sidebar","durationMs":220,"anticipationMs":380,"previewOnly":true}
            {"id":"5","cmd":"abort"}
            {"id":"6","cmd":"hide"}
          Legacy fire-and-forget overlay commands (move, highlight, border, pulse, quit) remain supported.
    """
    print(text)
}

private func runAppKit(_ body: @escaping (OverlayController, @escaping () -> Void) -> Void) -> Never {
    let app = NSApplication.shared
    app.setActivationPolicy(.accessory) // Never steals Dock focus or Cmd+Tab slot

    let overlay = OverlayController()
    let finish: () -> Void = {
        DispatchQueue.main.async {
            overlay.hideAll()
            app.terminate(nil)
        }
    }

    // Ensure Ctrl+C / SIGTERM always cleans up panels cleanly (no orphaned ghost cursors).
    signal(SIGINT, SIG_IGN)
    let sigIntSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
    sigIntSource.setEventHandler { finish() }
    sigIntSource.resume()

    signal(SIGTERM, SIG_IGN)
    let sigTermSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
    sigTermSource.setEventHandler { finish() }
    sigTermSource.resume()

    DispatchQueue.main.async {
        body(overlay, finish)
    }
    app.run()
    exit(0)
}

private func formatFrame(_ rect: CGRect) -> String {
    "(\(Int(rect.origin.x)), \(Int(rect.origin.y)), \(Int(rect.width))x\(Int(rect.height)))"
}

private func formatWindowLine(
    index: Int,
    win: TargetAppWindow,
    showAppName: Bool,
    showPid: Bool
) -> String {
    var cols: [String] = []
    cols.append("  [\(index)]")
    cols.append(win.windowId != 0 ? "wid=\(win.windowId)" : "wid=none")
    if showAppName {
        cols.append(win.appName)
    }
    if showPid {
        cols.append("pid=\(win.pid)")
    }
    if win.isFocused {
        cols.append("*focused")
    } else if win.isMinimized {
        cols.append("[minimized]")
    }
    let titleDisplay = win.windowTitle.isEmpty ? "(untitled)" : "\"\(String(win.windowTitle.prefix(48)))\""
    cols.append(titleDisplay)
    cols.append(formatFrame(win.windowBounds))
    cols.append("Display \(win.displayIndex)")
    return cols.joined(separator: "  ")
}

private func printWindowTable(
    _ windows: [TargetAppWindow],
    heading: String,
    forceShowAppName: Bool = false,
    toStderr: Bool = false
) {
    let uniqueApps = Set(windows.map(\.appName))
    let uniquePids = Set(windows.map(\.pid))
    let showAppName = forceShowAppName || uniqueApps.count > 1
    let showPid = uniquePids.count > 1

    let emit: (String) -> Void = { line in
        if toStderr {
            fputs(line + "\n", stderr)
        } else {
            print(line)
        }
    }

    emit(heading)
    for (idx, win) in windows.enumerated() {
        emit(formatWindowLine(index: idx + 1, win: win, showAppName: showAppName, showPid: showPid))
    }
}

private func describeSelector(_ opts: CLIOptions) -> String {
    var parts: [String] = []
    if let wid = opts.windowId { parts.append("--window-id \(wid)") }
    if let app = opts.appName { parts.append("--app \"\(app)\"") }
    if let title = opts.windowTitle { parts.append("--window \"\(title)\"") }
    if let pid = opts.pid { parts.append("--pid \(pid)") }
    if let idx = opts.windowIndex { parts.append("--index \(idx)") }
    return parts.isEmpty ? "frontmost app" : parts.joined(separator: " ")
}

private func requireAccessibilityPermission() {
    guard AXEngine.isTrusted() else {
        fputs("Error: macOS Accessibility permission is not granted for this terminal/binary.\n", stderr)
        fputs("Enable it in System Settings → Privacy & Security → Accessibility.\n", stderr)
        exit(2)
    }
}

private func requireTargetWindow(
    _ opts: CLIOptions,
    strictDisambiguation: Bool = true
) -> (window: TargetAppWindow, siblings: [TargetAppWindow]) {
    requireAccessibilityPermission()
    switch AXEngine.resolveTargetWindow(
        criteria: opts.windowCriteria,
        strictDisambiguation: strictDisambiguation
    ) {
    case .selected(let win, let siblings):
        return (win, siblings)
    case .ambiguous(let candidates):
        let uniquePids = Set(candidates.map(\.pid))
        let procNote = uniquePids.count > 1 ? " across \(uniquePids.count) processes" : ""
        printWindowTable(
            candidates,
            heading: "Error: Ambiguous target — matched \(candidates.count) windows\(procNote) for \(describeSelector(opts)):",
            toStderr: true
        )
        fputs("Re-run with --window-id <wid>, --window \"<title>\", or --index <n>.\n", stderr)
        exit(1)
    case .notFound:
        fputs("Error: Could not find matching AX window for \(describeSelector(opts)).\n", stderr)
        exit(1)
    }
}

private func printControlsForWindow(_ win: TargetAppWindow, limit: Int) {
    let scanStart = DispatchTime.now().uptimeNanoseconds
    let controls = AXEngine.listControls(in: win)
    let scanMs = elapsedMs(since: scanStart)
    let widTag = win.windowId != 0 ? " · wid=\(win.windowId)" : ""
    print("App: \(win.appName) (pid \(win.pid))\(widTag) · Window: \"\(win.windowTitle)\" · Frame: \(formatFrame(win.windowBounds)) · Display \(win.displayIndex)")
    print("Found \(controls.count) interactive AX controls in \(scanMs) ms:\n")
    for (idx, c) in controls.prefix(limit).enumerated() {
        let flags = [
            c.enabled ? "enabled" : "disabled",
            c.supportsPress ? "AXPress" : "no-AXPress",
            c.secure ? "SECURE" : nil,
            TargetMatcher.isRiskyLabel(c.label) ? "RISKY" : nil
        ].compactMap { $0 }.joined(separator: ",")
        let num = String(format: "%2d", idx + 1)
        let rolePad = c.role.padding(toLength: 18, withPad: " ", startingAt: 0)
        let labelPad = String(c.label.prefix(34)).padding(toLength: 34, withPad: " ", startingAt: 0)
        let coords = String(format: "(%4.0f, %4.0f) %3.0fx%-3.0f", c.center.x, c.center.y, c.bounds.width, c.bounds.height)
        print("  \(num). [\(rolePad)] \"\(labelPad)\" @ \(coords)  (\(flags))")
    }
    if controls.count > limit {
        print("\n… showing first \(limit) of \(controls.count) controls (pass --limit \(controls.count) to see all).")
    }
}

// MARK: - Main Entrypoint

let opts = CLIOptions.parse(CommandLine.arguments)

switch opts.command {
case "help":
    printUsage()
    exit(0)

case "selftest":
    func assertCheck(_ condition: @autoclosure () -> Bool, _ message: String) {
        if !condition() {
            fputs("FAIL: \(message)\n", stderr)
            exit(1)
        }
    }

    // 1. Primary & secondary negative-Y display Quartz -> AppKit conversion
    let primaryHeight: CGFloat = 982
    let p = ScreenCoordinates.quartzRectToAppKit(
        CGRect(x: 100, y: 20, width: 120, height: 32),
        primaryDisplayHeight: primaryHeight
    )
    assertCheck(abs(p.origin.x - 100) < 0.001 && abs(p.origin.y - 930) < 0.001, "primary display rect conversion")

    let sec = ScreenCoordinates.quartzRectToAppKit(
        CGRect(x: 1644, y: -651, width: 28, height: 28),
        primaryDisplayHeight: primaryHeight
    )
    assertCheck(abs(sec.origin.x - 1644) < 0.001 && abs(sec.origin.y - 1605) < 0.001, "secondary negative-Y display conversion")

    // 2. Cursor hotspot alignment
    let cf = ScreenCoordinates.cursorPanelFrameAppKit(
        quartzPoint: CGPoint(x: 500, y: 200),
        panelSize: CGSize(width: 280, height: 56),
        hotspotFromTopLeft: CGPoint(x: 6, y: 6),
        primaryDisplayHeight: 1000
    )
    assertCheck(abs(cf.origin.x - 494) < 0.001 && abs(cf.origin.y - 750) < 0.001, "cursor hotspot alignment")

    // 3. Label matcher & risky/forbidden-target guards
    assertCheck(abs(TargetMatcher.score(query: "toggle sidebar", candidate: "Toggle sidebar") - 1.0) < 0.001, "exact label match")
    assertCheck(TargetMatcher.score(query: "Toggle", candidate: "Toggle sidebar") > 0.85, "prefix label match")
    assertCheck(TargetMatcher.score(query: "unrelated", candidate: "Toggle sidebar") == 0.0, "unrelated label rejected")
    assertCheck(TargetMatcher.isRiskyLabel("Delete branch"), "risky: Delete branch")
    assertCheck(TargetMatcher.isRiskyLabel("Sign Out"), "risky: Sign Out")
    assertCheck(TargetMatcher.isRiskyLabel("Merge pull request"), "risky: Merge pull request")
    assertCheck(!TargetMatcher.isRiskyLabel("Toggle sidebar"), "safe: Toggle sidebar")
    assertCheck(!TargetMatcher.isRiskyLabel("New tab"), "safe: New tab")
    assertCheck(TargetMatcher.isForbiddenRole("AXSecureTextField"), "forbidden role: AXSecureTextField")
    assertCheck(!TargetMatcher.isForbiddenRole("AXButton"), "allowed role: AXButton")
    assertCheck(TargetMatcher.isForbiddenApp("System Settings"), "forbidden app: System Settings")
    assertCheck(TargetMatcher.isForbiddenApp("Keychain Access"), "forbidden app: Keychain Access")
    assertCheck(TargetMatcher.isForbiddenApp("1Password"), "forbidden app: 1Password")
    assertCheck(!TargetMatcher.isForbiddenApp("Orca"), "allowed app: Orca")

    // 4. Control fingerprinting quantization stability
    let winBounds = CGRect(x: 100, y: 50, width: 1200, height: 800)
    let fp1 = ControlFingerprint.make(
        role: "AXButton",
        label: "Toggle Sidebar",
        bounds: CGRect(x: 121, y: 71, width: 28, height: 28),
        windowBounds: winBounds
    )
    let fp2 = ControlFingerprint.make(
        role: "AXButton",
        label: "toggle sidebar",
        bounds: CGRect(x: 123, y: 73, width: 28, height: 28),
        windowBounds: winBounds
    )
    assertCheck(fp1 == fp2, "control fingerprint quantization stability")

    // 5. Bidirectional NDJSON request/response round-trip
    let reqJson = #"{"id":"req-42","cmd":"act","appName":"Orca","target":"Toggle sidebar","durationMs":220,"anticipationMs":380,"previewOnly":true}"#
    let decodedReq = try? JSONDecoder().decode(SidecarRequest.self, from: Data(reqJson.utf8))
    assertCheck(decodedReq?.id == "req-42" && decodedReq?.cmd == "act" && decodedReq?.previewOnly == true, "sidecar request decode")

    let sampleCtrl = GhostAxControlPayload(
        id: fp1,
        role: "AXButton",
        label: "Toggle sidebar",
        value: nil,
        bounds: GhostRectPayload(x: 121, y: 71, width: 28, height: 28),
        enabled: true,
        supportsPress: true,
        risky: false,
        secure: false
    )
    let sampleResp = SidecarResponse(
        id: "req-42",
        cmd: "act",
        ok: false,
        outcome: .humanAbort,
        abortReason: .userScrolled,
        error: "User scrolled",
        timing: GhostExecutionTiming(elapsedMs: 145, glideMs: 220, anticipationMs: 380),
        control: sampleCtrl
    )
    let encodedResp = try? JSONEncoder().encode(sampleResp)
    let decodedResp = encodedResp.flatMap { try? JSONDecoder().decode(SidecarResponse.self, from: $0) }
    assertCheck(
        decodedResp?.id == "req-42"
            && decodedResp?.outcome == .humanAbort
            && decodedResp?.abortReason == .userScrolled
            && decodedResp?.control?.id == fp1
            && decodedResp?.timing.elapsedMs == 145,
        "sidecar response round-trip"
    )

    // 6. Adaptive AX discovery helpers (subrole labels + visibility pruning)
    assertCheck(AXEngine.friendlySubroleLabel("AXCloseButton") == "Close Window", "close button subrole label")
    assertCheck(AXEngine.friendlySubroleLabel("AXFullScreenButton") == "Full Screen", "fullscreen button subrole label")
    assertCheck(TargetMatcher.isRiskyLabel("Close Window"), "risky: Close Window")
    let sampleWin = CGRect(x: 100, y: 100, width: 1200, height: 800)
    assertCheck(AXEngine.isVisibleInWindow(CGRect(x: 200, y: 200, width: 80, height: 28), windowBounds: sampleWin), "visible control inside window")
    assertCheck(!AXEngine.isVisibleInWindow(CGRect(x: 200, y: 1200, width: 80, height: 28), windowBounds: sampleWin), "scrolled-off control pruned")
    assertCheck(!AXEngine.isVisibleInWindow(CGRect(x: 200, y: 200, width: 0, height: 28), windowBounds: sampleWin), "zero-width control pruned")

    // 7. Multi-monitor display index & multi-window / duplicate-app disambiguation
    let screens = [
        CGRect(x: 0, y: 0, width: 1440, height: 900),
        CGRect(x: 1440, y: 0, width: 1920, height: 1080)
    ]
    assertCheck(
        ScreenCoordinates.displayIndex(forQuartzRect: CGRect(x: 50, y: 40, width: 1000, height: 700), screenFramesAppKit: screens, primaryDisplayHeight: 900) == 1,
        "displayIndex primary display"
    )
    assertCheck(
        ScreenCoordinates.displayIndex(forQuartzRect: CGRect(x: 1500, y: 40, width: 1200, height: 800), screenFramesAppKit: screens, primaryDisplayHeight: 900) == 2,
        "displayIndex secondary display"
    )

    let chrome1 = GhostAxWindowPayload(
        windowId: 4182,
        pid: 1001,
        appName: "Google Chrome",
        windowTitle: "GitHub - Pull Requests",
        bounds: GhostRectPayload(x: 0, y: 25, width: 1440, height: 875),
        displayIndex: 1,
        isFocused: true,
        isMinimized: false
    )
    let chrome2 = GhostAxWindowPayload(
        windowId: 4910,
        pid: 1001,
        appName: "Google Chrome",
        windowTitle: "localhost:5173 - Bugle",
        bounds: GhostRectPayload(x: 1440, y: 25, width: 1920, height: 1055),
        displayIndex: 2,
        isFocused: false,
        isMinimized: false
    )
    let ag1 = GhostAxWindowPayload(
        windowId: 7104,
        pid: 2001,
        appName: "Antigravity",
        windowTitle: "computer-hud",
        bounds: GhostRectPayload(x: 0, y: 25, width: 1440, height: 875),
        displayIndex: 1,
        isFocused: false,
        isMinimized: false
    )
    let ag2 = GhostAxWindowPayload(
        windowId: 7399,
        pid: 2002,
        appName: "Antigravity",
        windowTitle: "computer-hud",
        bounds: GhostRectPayload(x: 1440, y: 25, width: 1920, height: 1055),
        displayIndex: 2,
        isFocused: false,
        isMinimized: false
    )
    let allMockWindows = [chrome1, chrome2, ag1, ag2]

    // Two Chrome windows (same PID, one focused): list & strict default both select focused + keep siblings.
    if case .selected(let w, let siblings) = WindowSelector.select(
        from: allMockWindows,
        criteria: WindowSelectionCriteria(appName: "Google Chrome"),
        strictDisambiguation: false
    ) {
        assertCheck(w.windowId == 4182 && siblings.count == 2, "chrome multi-window list picks focused and preserves siblings")
    } else {
        assertCheck(false, "chrome multi-window list expected .selected")
    }

    // Exact windowId picks second Chrome window unambiguously.
    if case .selected(let w, let siblings) = WindowSelector.select(
        from: allMockWindows,
        criteria: WindowSelectionCriteria(windowId: 4910),
        strictDisambiguation: true
    ) {
        assertCheck(w.windowId == 4910 && siblings.count == 1, "windowId exact selection")
    } else {
        assertCheck(false, "windowId exact selection expected .selected")
    }

    // Unknown windowId fails closed instead of falling back.
    assertCheck(
        WindowSelector.select(
            from: allMockWindows,
            criteria: WindowSelectionCriteria(appName: "Google Chrome", windowId: 9999),
            strictDisambiguation: false
        ) == .notFound,
        "unknown windowId fails closed"
    )

    // Two Antigravity processes (different PIDs, neither frontmost): strict mode returns ambiguous, list picks first with siblings.
    if case .ambiguous(let cands) = WindowSelector.select(
        from: allMockWindows,
        criteria: WindowSelectionCriteria(appName: "Antigravity"),
        strictDisambiguation: true
    ) {
        assertCheck(cands.map(\.windowId) == [7104, 7399], "duplicate-PID apps strict mode returns ambiguous")
    } else {
        assertCheck(false, "duplicate-PID apps strict mode expected .ambiguous")
    }

    if case .selected(let w, let siblings) = WindowSelector.select(
        from: allMockWindows,
        criteria: WindowSelectionCriteria(appName: "Antigravity"),
        strictDisambiguation: false
    ) {
        assertCheck(w.windowId == 7104 && siblings.count == 2, "duplicate-PID apps list mode picks top window with siblings")
    } else {
        assertCheck(false, "duplicate-PID apps list mode expected .selected")
    }

    // Duplicate-PID disambiguation via --pid and --index.
    if case .selected(let w, _) = WindowSelector.select(
        from: allMockWindows,
        criteria: WindowSelectionCriteria(appName: "Antigravity", pid: 2002),
        strictDisambiguation: true
    ) {
        assertCheck(w.windowId == 7399, "pid disambiguation selects second process")
    } else {
        assertCheck(false, "pid disambiguation expected .selected")
    }

    if case .selected(let w, _) = WindowSelector.select(
        from: allMockWindows,
        criteria: WindowSelectionCriteria(appName: "Antigravity", windowIndex: 2),
        strictDisambiguation: true
    ) {
        assertCheck(w.windowId == 7399, "index disambiguation selects second window")
    } else {
        assertCheck(false, "index disambiguation expected .selected")
    }

    // Explicit --window title matching >1 window returns ambiguous even when one is focused.
    let sameTitleWindows = [
        chrome1,
        GhostAxWindowPayload(
            windowId: 4999,
            pid: 1001,
            appName: "Google Chrome",
            windowTitle: "GitHub - Issues",
            bounds: GhostRectPayload(x: 1440, y: 25, width: 1920, height: 1055),
            displayIndex: 2,
            isFocused: false,
            isMinimized: false
        )
    ]
    if case .ambiguous(let cands) = WindowSelector.select(
        from: sameTitleWindows,
        criteria: WindowSelectionCriteria(appName: "Google Chrome", windowTitle: "GitHub"),
        strictDisambiguation: true
    ) {
        assertCheck(cands.count == 2, "ambiguous explicit windowTitle filter returns ambiguous")
    } else {
        assertCheck(false, "ambiguous explicit windowTitle expected .ambiguous")
    }

    // NDJSON window selector request & ambiguous response round-trip.
    let winReqJson = #"{"id":"req-win","cmd":"list_controls","appName":"Google Chrome","windowId":4910,"windowTitle":"Bugle","pid":1001}"#
    let decodedWinReq = try? JSONDecoder().decode(SidecarRequest.self, from: Data(winReqJson.utf8))
    assertCheck(
        decodedWinReq?.windowId == 4910
            && decodedWinReq?.windowTitle == "Bugle"
            && decodedWinReq?.pid == 1001,
        "sidecar request window selector decode"
    )
    let ambigResp = SidecarResponse(
        id: "req-ambig",
        cmd: "act",
        ok: false,
        outcome: .ambiguousTarget,
        error: "Matched 2 windows",
        timing: GhostExecutionTiming(elapsedMs: 12),
        windows: [ag1, ag2]
    )
    let decodedAmbig = (try? JSONEncoder().encode(ambigResp)).flatMap {
        try? JSONDecoder().decode(SidecarResponse.self, from: $0)
    }
    assertCheck(
        decodedAmbig?.outcome == .ambiguousTarget
            && decodedAmbig?.windows?.count == 2
            && decodedAmbig?.windows?[1].windowId == 7399,
        "sidecar ambiguous response round-trip"
    )

    // 8. Bugle settings preview-only (dry-run) loader
    let tempSettingsURL = FileManager.default.temporaryDirectory
        .appendingPathComponent("ghost-cursor-selftest-\(UUID().uuidString).json")
    defer { try? FileManager.default.removeItem(at: tempSettingsURL) }
    let previewSettingsJSON = #"{"ghostCursor":{"enabled":true,"previewOnly":true}}"#
    try? Data(previewSettingsJSON.utf8).write(to: tempSettingsURL)
    assertCheck(
        BugleSettingsLoader.loadGhostCursorSettings(from: tempSettingsURL)?.previewOnly == true,
        "loads previewOnly=true from Bugle settings"
    )
    let liveSettingsJSON = #"{"ghostCursor":{"enabled":true,"previewOnly":false}}"#
    try? Data(liveSettingsJSON.utf8).write(to: tempSettingsURL)
    assertCheck(
        BugleSettingsLoader.loadGhostCursorSettings(from: tempSettingsURL)?.previewOnly == false,
        "loads previewOnly=false from Bugle settings"
    )

    print("ghost-cursor selftest: all 40 checks passed.")
    exit(0)

case "windows":
    requireAccessibilityPermission()
    let windows = AXEngine.listWindows(
        criteria: opts.windowCriteria,
        includeAllAppsWhenUnfiltered: true
    )
    guard !windows.isEmpty else {
        fputs("No matching AX windows found for \(describeSelector(opts)).\n", stderr)
        exit(1)
    }
    let uniquePids = Set(windows.map(\.pid))
    let procNote = uniquePids.count > 1 && opts.appName != nil ? " (\(uniquePids.count) processes)" : ""
    let filterLabel = opts.appName.map { " for \"\($0)\"" } ?? ""
    printWindowTable(
        windows,
        heading: "Found \(windows.count) window\(windows.count == 1 ? "" : "s")\(filterLabel)\(procNote):",
        forceShowAppName: opts.appName == nil
    )
    exit(0)

case "list":
    if opts.allWindows {
        requireAccessibilityPermission()
        let windows = AXEngine.listWindows(
            criteria: opts.windowCriteria,
            includeAllAppsWhenUnfiltered: false
        )
        guard !windows.isEmpty else {
            fputs("Error: Could not find matching AX window for \(describeSelector(opts)).\n", stderr)
            exit(1)
        }
        if windows.count > 1 {
            let uniquePids = Set(windows.map(\.pid))
            let procNote = uniquePids.count > 1 ? " (\(uniquePids.count) processes)" : ""
            let filterLabel = opts.appName.map { " for \"\($0)\"" } ?? ""
            printWindowTable(
                windows,
                heading: "Matched \(windows.count) windows\(filterLabel)\(procNote):"
            )
            print("")
        }
        for (idx, win) in windows.enumerated() {
            if idx > 0 { print("") }
            if windows.count > 1 {
                print("--- Window [\(idx + 1)/\(windows.count)] ---")
            }
            printControlsForWindow(win, limit: opts.limit)
        }
        exit(0)
    }

    let (win, siblings) = requireTargetWindow(opts, strictDisambiguation: false)
    if siblings.count > 1 {
        let uniquePids = Set(siblings.map(\.pid))
        let procNote = uniquePids.count > 1 ? " (\(uniquePids.count) processes)" : ""
        let filterLabel = opts.appName.map { " for \"\($0)\"" } ?? ""
        printWindowTable(
            siblings,
            heading: "Matched \(siblings.count) windows\(filterLabel)\(procNote):"
        )
        let selectedIdx = (siblings.firstIndex(where: { $0.toPayload() == win.toPayload() }) ?? 0) + 1
        let widHint = win.windowId != 0 ? " (wid=\(win.windowId))" : ""
        print("Showing controls for [\(selectedIdx)]\(widHint). Pass --window-id <wid>, --window \"<title>\", --index <n>, or --all-windows.\n")
    }
    printControlsForWindow(win, limit: opts.limit)
    exit(0)

case "preview":
    let query = opts.positional.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
    guard !query.isEmpty else {
        fputs("Usage: ghost-cursor preview <target> [--app <AppName>] [--window-id <wid>] [--seconds 3.5]\n", stderr)
        exit(1)
    }
    let (win, _) = requireTargetWindow(opts, strictDisambiguation: true)
    let controls = AXEngine.listControls(in: win)
    let matches = AXEngine.matchControls(query: query, in: controls)
    guard let top = matches.first else {
        fputs("No AX match for \"\(query)\" in \(win.appName) (wid=\(win.windowId), scanned \(controls.count) controls).\n", stderr)
        exit(1)
    }
    let ctrl = top.control
    let pct = Int((top.score * 100.0).rounded())
    print("Previewing \"\(ctrl.label)\" [\(ctrl.role)] in \(win.appName) (wid=\(win.windowId) \"\(win.windowTitle)\") @ (\(Int(ctrl.center.x)), \(Int(ctrl.center.y))) · \(pct)% confidence (no click)")

    runAppKit { overlay, finish in
        let ttl = opts.seconds + 0.5
        if !opts.noBorder {
            overlay.showWindowBorder(quartzWindowRect: win.windowBounds, tone: .amber, ttlSeconds: ttl)
        }
        overlay.highlightTarget(quartzRect: ctrl.bounds, tone: .amber, dashed: true, pulsing: true, ttlSeconds: ttl)
        overlay.moveCursor(
            to: ctrl.center,
            label: "Preview: \(ctrl.label)",
            tone: .amber,
            durationMs: 260,
            ttlSeconds: ttl
        )

        let monitor = HumanTakeoverMonitor()
        monitor.start(graceMs: 250) { reason in
            print("Dismissed early: \(reason.humanLabel)")
            finish()
        }

        DispatchQueue.main.asyncAfter(deadline: .now() + opts.seconds) {
            monitor.stop()
            finish()
        }
    }

case "click":
    let query = opts.positional.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
    guard !query.isEmpty else {
        fputs("Usage: ghost-cursor click <target> [--app <AppName>] [--window-id <wid>] [--live] [--allow-risky]\n", stderr)
        exit(1)
    }
    let (win, _) = requireTargetWindow(opts, strictDisambiguation: true)
    let controls = AXEngine.listControls(in: win)
    let matches = AXEngine.matchControls(query: query, in: controls)
    guard let top = matches.first else {
        fputs("No AX match for \"\(query)\" in \(win.appName) (wid=\(win.windowId), scanned \(controls.count) controls).\n", stderr)
        exit(1)
    }
    let ctrl = top.control
    let forbidden = ctrl.secure || TargetMatcher.isForbiddenApp(win.appName)
    let risky = TargetMatcher.isRiskyLabel(ctrl.label)
    let settingsPreviewOnly = BugleSettingsLoader.loadGhostCursorSettings()?.previewOnly ?? false
    let previewOnly = opts.previewOnly || settingsPreviewOnly
    let shouldClick = opts.live && !previewOnly && !forbidden && (!risky || opts.allowRisky)

    if forbidden {
        print("Safety guard: \"\(ctrl.label)\" in \(win.appName) is on a forbidden surface. Refusing click.")
    } else if opts.live && opts.previewOnly {
        print("Preview-only (dry-run) mode is enabled — downgrading --live to preview (no click).")
    } else if opts.live && settingsPreviewOnly {
        print("Preview-only (dry-run) mode is enabled in Bugle settings — downgrading --live to preview (no click).")
    } else if opts.live && risky && !opts.allowRisky {
        print("Safety guard: \"\(ctrl.label)\" looks destructive/side-effecting. Downgrading to preview (pass --allow-risky to override).")
    } else if !opts.live {
        print("Dry-run preview (pass --live to execute background AXPress click).")
    }

    runAppKit { overlay, finish in
        let tone: GhostTone = shouldClick ? .emerald : .amber
        let ttl = shouldClick ? 4.0 : max(4.0, opts.seconds + 0.8)
        if !opts.noBorder {
            overlay.showWindowBorder(quartzWindowRect: win.windowBounds, tone: tone, ttlSeconds: ttl)
        }
        overlay.highlightTarget(quartzRect: ctrl.bounds, tone: tone, dashed: !shouldClick, pulsing: true, ttlSeconds: ttl)
        overlay.moveCursor(
            to: ctrl.center,
            label: shouldClick ? "Clicking \"\(ctrl.label)\"" : "Preview: \(ctrl.label)",
            tone: tone,
            durationMs: 240,
            ttlSeconds: ttl
        )

        let monitor = HumanTakeoverMonitor()
        monitor.start(graceMs: shouldClick ? 0 : 250) { reason in
            print(shouldClick ? "ABORTED before click: \(reason.humanLabel)" : "Dismissed early: \(reason.humanLabel)")
            if shouldClick {
                overlay.highlightTarget(quartzRect: ctrl.bounds, tone: .rose, dashed: false, pulsing: false, ttlSeconds: 1.0)
                overlay.moveCursor(to: ctrl.center, label: "Paused: \(reason.humanLabel)", tone: .rose, durationMs: 60, ttlSeconds: 1.0)
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.65) {
                    finish()
                }
            } else {
                finish()
            }
        }

        if shouldClick {
            // Pre-click anticipation beat (~380 ms) so the human can see intent and abort if needed.
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.38) {
                if monitor.aborted { return }
                monitor.stop()

                guard AXEngine.verifyNotDrifted(ctrl) else {
                    print("ABORTED before click: target control moved or changed.")
                    overlay.moveCursor(to: ctrl.center, label: "Target moved", tone: .rose, durationMs: 60, ttlSeconds: 1.0)
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.8) { finish() }
                    return
                }
                let axOk = AXEngine.performBackgroundPress(ctrl)
                if axOk {
                    print("Background AXPress succeeded for \"\(ctrl.label)\" in \(win.appName) (physical cursor untouched).")
                    overlay.pulseClick(at: ctrl.center, tone: .emerald)
                    overlay.moveCursor(to: ctrl.center, label: "Clicked \"\(ctrl.label)\" (AX)", tone: .emerald, durationMs: 80, ttlSeconds: 1.4)
                } else {
                    print("AXPress unavailable on \"\(ctrl.label)\" — falling back to CGEvent click + cursor restore.")
                    let cgOk = AXEngine.performClickWithCursorRestore(targetPid: win.pid, at: ctrl.center)
                    if cgOk {
                        print("CGEvent click + cursor restore succeeded for \"\(ctrl.label)\" in \(win.appName).")
                        overlay.pulseClick(at: ctrl.center, tone: .emerald)
                        overlay.moveCursor(to: ctrl.center, label: "Clicked \"\(ctrl.label)\"", tone: .emerald, durationMs: 80, ttlSeconds: 1.4)
                    } else {
                        fputs("Click failed for \"\(ctrl.label)\".\n", stderr)
                        overlay.moveCursor(to: ctrl.center, label: "Click failed", tone: .rose, durationMs: 80, ttlSeconds: 1.4)
                    }
                }
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.0) {
                    finish()
                }
            }
        } else {
            DispatchQueue.main.asyncAfter(deadline: .now() + opts.seconds) {
                monitor.stop()
                finish()
            }
        }
    }

case "demo":
    let (win, _) = requireTargetWindow(opts, strictDisambiguation: true)
    let all = AXEngine.listControls(in: win).filter {
        $0.enabled && !$0.secure && $0.bounds.width >= 14 && $0.bounds.height >= 14 && !TargetMatcher.isRiskyLabel($0.label)
    }
    var tour: [AXControl] = []
    for c in all {
        let tooClose = tour.contains {
            hypot($0.center.x - c.center.x, $0.center.y - c.center.y) < 120
        }
        if !tooClose {
            tour.append(c)
        }
        if tour.count == 4 { break }
    }
    guard !tour.isEmpty else {
        fputs("No visible enabled AX controls found in \(win.appName) (wid=\(win.windowId)) to demo.\n", stderr)
        exit(1)
    }
    let stepSec = opts.secondsProvided ? max(1.0, opts.seconds) : 2.6
    let leadInSec = 0.55
    let totalSec = leadInSec + Double(tour.count) * stepSec + 0.6
    print("Running non-clicking visual demo on \(win.appName) (wid=\(win.windowId) \"\(win.windowTitle)\") across \(tour.count) real controls (~\(String(format: "%.1f", stepSec))s each; press Esc, click, scroll, or move mouse to stop):")
    for c in tour {
        print("  • \(c.label) [\(c.role)] @ (\(Int(c.center.x)), \(Int(c.center.y)))")
    }

    runAppKit { overlay, finish in
        let monitor = HumanTakeoverMonitor()
        // Short grace window so releasing Enter / settling your hand right after running the CLI
        // doesn't immediately abort the demo (Esc still stops instantly at t = 0).
        monitor.start(graceMs: 350) { reason in
            print("Demo stopped early by user: \(reason.humanLabel)")
            finish()
        }

        if !opts.noBorder {
            overlay.showWindowBorder(quartzWindowRect: win.windowBounds, tone: .sky, ttlSeconds: totalSec + 1.0)
        }

        let inspectHold = stepSec * 0.52
        for (idx, ctrl) in tour.enumerated() {
            let baseDelay = leadInSec + Double(idx) * stepSec
            DispatchQueue.main.asyncAfter(deadline: .now() + baseDelay) {
                if monitor.aborted { return }
                overlay.highlightTarget(quartzRect: ctrl.bounds, tone: .amber, dashed: true, pulsing: true, ttlSeconds: stepSec + 1.0)
                overlay.moveCursor(
                    to: ctrl.center,
                    label: "Inspecting: \(ctrl.label)",
                    tone: .amber,
                    durationMs: 480,
                    ttlSeconds: stepSec + 1.0
                )
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + baseDelay + inspectHold) {
                if monitor.aborted { return }
                overlay.highlightTarget(quartzRect: ctrl.bounds, tone: .emerald, dashed: false, pulsing: false, ttlSeconds: stepSec + 1.0)
                overlay.moveCursor(
                    to: ctrl.center,
                    label: "Simulated click: \(ctrl.label)",
                    tone: .emerald,
                    durationMs: 120,
                    ttlSeconds: stepSec + 1.0
                )
                overlay.pulseClick(at: ctrl.center, tone: .emerald)
            }
        }

        DispatchQueue.main.asyncAfter(deadline: .now() + totalSec) {
            monitor.stop()
            print("Demo complete — overlay cleaned up.")
            finish()
        }
    }

case "watch", "sidecar":
    runAppKit { overlay, finish in
        var activeOperation: ActiveSidecarOperation? = nil

        func handleRequestOnMain(_ msg: SidecarRequest) {
            let reqId = msg.id ?? ""
            let cmd = msg.cmd.lowercased()
            let startNanos = DispatchTime.now().uptimeNanoseconds

            func respond(
                ok: Bool,
                outcome: GhostActionOutcome,
                abortReason: GhostAbortReason? = nil,
                error: String? = nil,
                dispatchMethod: String? = nil,
                glideMs: UInt64 = 0,
                anticipationMs: UInt64 = 0,
                window: GhostAxWindowPayload? = nil,
                windows: [GhostAxWindowPayload]? = nil,
                snapshot: GhostAxSnapshotPayload? = nil,
                controls: [GhostAxControlPayload]? = nil,
                control: GhostAxControlPayload? = nil
            ) {
                emitSidecarResponse(
                    SidecarResponse(
                        id: reqId,
                        cmd: cmd,
                        ok: ok,
                        outcome: outcome,
                        abortReason: abortReason,
                        error: error,
                        dispatchMethod: dispatchMethod,
                        timing: GhostExecutionTiming(
                            elapsedMs: elapsedMs(since: startNanos),
                            glideMs: glideMs,
                            anticipationMs: anticipationMs
                        ),
                        window: window,
                        windows: windows,
                        snapshot: snapshot,
                        controls: controls,
                        control: control
                    )
                )
            }

            func requestCriteria() -> WindowSelectionCriteria {
                WindowSelectionCriteria(
                    appName: msg.appName,
                    windowId: msg.windowId,
                    windowTitle: msg.windowTitle,
                    pid: msg.pid
                )
            }

            func resolveSidecarWindow(
                strictDisambiguation: Bool = true
            ) -> (window: TargetAppWindow, siblings: [TargetAppWindow])? {
                switch AXEngine.resolveTargetWindow(
                    criteria: requestCriteria(),
                    strictDisambiguation: strictDisambiguation
                ) {
                case .selected(let win, let siblings):
                    return (win, siblings)
                case .ambiguous(let candidates):
                    respond(
                        ok: false,
                        outcome: .ambiguousTarget,
                        error: "Matched \(candidates.count) windows; specify windowId or windowTitle",
                        windows: candidates.map { $0.toPayload() }
                    )
                    return nil
                case .notFound:
                    respond(ok: false, outcome: .targetMissing, error: "Could not inspect AX window")
                    return nil
                }
            }

            switch cmd {
            case "list_windows":
                guard AXEngine.isTrusted() else {
                    respond(ok: false, outcome: .axError, error: "macOS Accessibility permission is not granted")
                    return
                }
                let matched = AXEngine.listWindows(
                    criteria: requestCriteria(),
                    includeAllAppsWhenUnfiltered: true
                )
                respond(ok: true, outcome: .ok, windows: matched.map { $0.toPayload() })

            case "list_controls":
                guard AXEngine.isTrusted() else {
                    respond(ok: false, outcome: .axError, error: "macOS Accessibility permission is not granted")
                    return
                }
                guard let (win, siblings) = resolveSidecarWindow(strictDisambiguation: true) else {
                    return
                }
                let maxNodes = msg.maxNodes ?? 4000
                let controls = AXEngine.listControls(in: win, maxNodes: maxNodes)
                let payloads = controls.map { $0.toPayload(windowBounds: win.windowBounds) }
                respond(
                    ok: true,
                    outcome: .ok,
                    window: win.toPayload(),
                    windows: siblings.count > 1 ? siblings.map { $0.toPayload() } : nil,
                    controls: payloads
                )

            case "snapshot_ax":
                guard AXEngine.isTrusted() else {
                    respond(ok: false, outcome: .axError, error: "macOS Accessibility permission is not granted")
                    return
                }
                guard let (win, siblings) = resolveSidecarWindow(strictDisambiguation: true) else {
                    return
                }
                let maxNodes = msg.maxNodes ?? 4000
                let snapshot = AXEngine.snapshotWindow(in: win, maxNodes: maxNodes)
                respond(
                    ok: true,
                    outcome: .ok,
                    window: win.toPayload(),
                    windows: siblings.count > 1 ? siblings.map { $0.toPayload() } : nil,
                    snapshot: snapshot
                )

            case "preview":
                activeOperation?.cancel(reason: .explicitAbort)
                activeOperation = nil

                guard AXEngine.isTrusted() else {
                    respond(ok: false, outcome: .axError, error: "macOS Accessibility permission is not granted")
                    return
                }
                guard let (win, _) = resolveSidecarWindow(strictDisambiguation: true) else {
                    return
                }
                let winPayload = win.toPayload()
                let controls = AXEngine.listControls(in: win, maxNodes: msg.maxNodes ?? 4000)
                guard let ctrl = resolveControl(
                    in: win,
                    controls: controls,
                    controlId: msg.controlId,
                    target: msg.target
                ) else {
                    respond(ok: false, outcome: .targetMissing, error: "Target control not found", window: winPayload)
                    return
                }

                let payload = ctrl.toPayload(windowBounds: win.windowBounds)
                let tone = GhostTone(rawValue: msg.tone ?? "amber") ?? .amber
                let glideMs = max(0, msg.durationMs ?? 220)
                let holdMs = max(0, msg.holdMs ?? 600)
                let ttl = msg.ttlSeconds ?? max(2.0, Double(glideMs + holdMs) / 1000.0 + 1.0)
                let pillLabel = msg.intent ?? "Preview: \(ctrl.label)"

                if msg.showBorder ?? true {
                    overlay.showWindowBorder(quartzWindowRect: win.windowBounds, tone: tone, ttlSeconds: ttl)
                }
                overlay.highlightTarget(quartzRect: ctrl.bounds, tone: tone, dashed: true, pulsing: true, ttlSeconds: ttl)
                overlay.moveCursor(to: ctrl.center, label: pillLabel, tone: tone, durationMs: glideMs, ttlSeconds: ttl)

                if holdMs == 0 {
                    respond(
                        ok: true,
                        outcome: .previewed,
                        glideMs: UInt64(glideMs),
                        anticipationMs: 0,
                        window: winPayload,
                        control: payload
                    )
                    return
                }

                let monitor = HumanTakeoverMonitor()
                var workItem: DispatchWorkItem?
                var opRef: ActiveSidecarOperation?

                func finishPreview(abortedBy reason: GhostAbortReason?) {
                    monitor.stop()
                    workItem?.cancel()
                    workItem = nil
                    opRef?.markCompleted()
                    if activeOperation === opRef {
                        activeOperation = nil
                    }
                    if let reason {
                        overlay.hideAll()
                        respond(
                            ok: false,
                            outcome: reason == .explicitAbort ? .aborted : .humanAbort,
                            abortReason: reason,
                            error: reason.humanLabel,
                            glideMs: UInt64(glideMs),
                            anticipationMs: UInt64(holdMs),
                            window: winPayload,
                            control: payload
                        )
                    } else {
                        if !(msg.keepVisible ?? false) {
                            overlay.hideAll()
                        }
                        respond(
                            ok: true,
                            outcome: .previewed,
                            glideMs: UInt64(glideMs),
                            anticipationMs: UInt64(holdMs),
                            window: winPayload,
                            control: payload
                        )
                    }
                }

                let op = ActiveSidecarOperation { reason in
                    finishPreview(abortedBy: reason)
                }
                opRef = op
                activeOperation = op

                monitor.start { reason in
                    op.cancel(reason: reason)
                }

                let item = DispatchWorkItem {
                    finishPreview(abortedBy: nil)
                }
                workItem = item
                let totalWaitSec = Double(glideMs + holdMs) / 1000.0
                DispatchQueue.main.asyncAfter(deadline: .now() + totalWaitSec, execute: item)

            case "act":
                activeOperation?.cancel(reason: .explicitAbort)
                activeOperation = nil

                guard AXEngine.isTrusted() else {
                    respond(ok: false, outcome: .axError, error: "macOS Accessibility permission is not granted")
                    return
                }
                guard let (win, _) = resolveSidecarWindow(strictDisambiguation: true) else {
                    return
                }
                let winPayload = win.toPayload()
                if TargetMatcher.isForbiddenApp(win.appName) {
                    respond(
                        ok: false,
                        outcome: .blockedForbidden,
                        error: "Actions are permanently blocked in \(win.appName)",
                        window: winPayload
                    )
                    return
                }
                let controls = AXEngine.listControls(in: win, maxNodes: msg.maxNodes ?? 4000)
                guard let ctrl = resolveControl(
                    in: win,
                    controls: controls,
                    controlId: msg.controlId,
                    target: msg.target
                ) else {
                    respond(ok: false, outcome: .targetMissing, error: "Target control not found", window: winPayload)
                    return
                }

                let payload = ctrl.toPayload(windowBounds: win.windowBounds)
                if ctrl.secure || TargetMatcher.isForbiddenRole(ctrl.role) {
                    respond(
                        ok: false,
                        outcome: .blockedForbidden,
                        error: "Actions on secure password fields are permanently blocked",
                        window: winPayload,
                        control: payload
                    )
                    return
                }

                let allowRisky = msg.allowRisky ?? false
                if payload.risky && !allowRisky {
                    respond(
                        ok: false,
                        outcome: .blockedRisky,
                        error: "Risky control \"\(ctrl.label)\" requires explicit confirmation",
                        window: winPayload,
                        control: payload
                    )
                    return
                }

                let previewOnly = msg.previewOnly ?? (BugleSettingsLoader.loadGhostCursorSettings()?.previewOnly ?? false)
                let glideMs = max(0, msg.durationMs ?? 220)
                let anticipationMs = max(0, msg.anticipationMs ?? 380)
                let ttl = msg.ttlSeconds ?? max(3.0, Double(glideMs + anticipationMs) / 1000.0 + 1.8)
                let tone: GhostTone = previewOnly ? .amber : .emerald
                let pillLabel = msg.intent ?? (previewOnly ? "Preview: \(ctrl.label)" : "Clicking \"\(ctrl.label)\"")

                if msg.showBorder ?? true {
                    overlay.showWindowBorder(quartzWindowRect: win.windowBounds, tone: tone, ttlSeconds: ttl)
                }
                overlay.highlightTarget(
                    quartzRect: ctrl.bounds,
                    tone: tone,
                    dashed: previewOnly,
                    pulsing: true,
                    ttlSeconds: ttl
                )
                overlay.moveCursor(to: ctrl.center, label: pillLabel, tone: tone, durationMs: glideMs, ttlSeconds: ttl)

                let monitor = HumanTakeoverMonitor()
                var workItem: DispatchWorkItem?
                var opRef: ActiveSidecarOperation?

                func abortAction(reason: GhostAbortReason) {
                    monitor.stop()
                    workItem?.cancel()
                    workItem = nil
                    opRef?.markCompleted()
                    if activeOperation === opRef {
                        activeOperation = nil
                    }
                    if reason == .explicitAbort {
                        overlay.hideAll()
                    } else {
                        overlay.highlightTarget(quartzRect: ctrl.bounds, tone: .rose, dashed: false, pulsing: false, ttlSeconds: 0.9)
                        overlay.moveCursor(to: ctrl.center, label: "Paused: \(reason.humanLabel)", tone: .rose, durationMs: 60, ttlSeconds: 0.9)
                    }
                    respond(
                        ok: false,
                        outcome: reason == .explicitAbort ? .aborted : .humanAbort,
                        abortReason: reason,
                        error: reason.humanLabel,
                        glideMs: UInt64(glideMs),
                        anticipationMs: UInt64(anticipationMs),
                        window: winPayload,
                        control: payload
                    )
                }

                let op = ActiveSidecarOperation { reason in
                    abortAction(reason: reason)
                }
                opRef = op
                activeOperation = op

                monitor.start { reason in
                    op.cancel(reason: reason)
                }

                let item = DispatchWorkItem {
                    guard !monitor.aborted else { return }
                    monitor.stop()
                    workItem = nil
                    opRef?.markCompleted()
                    if activeOperation === opRef {
                        activeOperation = nil
                    }

                    if previewOnly {
                        respond(
                            ok: true,
                            outcome: .previewOnly,
                            glideMs: UInt64(glideMs),
                            anticipationMs: UInt64(anticipationMs),
                            window: winPayload,
                            control: payload
                        )
                        return
                    }

                    // Pre-fire TOCTOU drift check immediately before dispatching AXPress.
                    guard AXEngine.verifyNotDrifted(ctrl) else {
                        overlay.highlightTarget(quartzRect: ctrl.bounds, tone: .rose, dashed: false, pulsing: false, ttlSeconds: 0.9)
                        overlay.moveCursor(to: ctrl.center, label: "Target moved", tone: .rose, durationMs: 60, ttlSeconds: 0.9)
                        respond(
                            ok: false,
                            outcome: .targetDrifted,
                            abortReason: .targetDrifted,
                            error: "Target control moved or changed before click",
                            glideMs: UInt64(glideMs),
                            anticipationMs: UInt64(anticipationMs),
                            window: winPayload,
                            control: payload
                        )
                        return
                    }

                    if AXEngine.performBackgroundPress(ctrl) {
                        overlay.pulseClick(at: ctrl.center, tone: .emerald)
                        overlay.moveCursor(to: ctrl.center, label: "Clicked \"\(ctrl.label)\"", tone: .emerald, durationMs: 80, ttlSeconds: 1.2)
                        respond(
                            ok: true,
                            outcome: .executed,
                            dispatchMethod: "ax_press",
                            glideMs: UInt64(glideMs),
                            anticipationMs: UInt64(anticipationMs),
                            window: winPayload,
                            control: payload
                        )
                        return
                    }

                    if msg.allowCgFallback ?? false,
                       AXEngine.performClickWithCursorRestore(targetPid: win.pid, at: ctrl.center) {
                        overlay.pulseClick(at: ctrl.center, tone: .emerald)
                        overlay.moveCursor(to: ctrl.center, label: "Clicked \"\(ctrl.label)\"", tone: .emerald, durationMs: 80, ttlSeconds: 1.2)
                        respond(
                            ok: true,
                            outcome: .executed,
                            dispatchMethod: "cg_event_restore",
                            glideMs: UInt64(glideMs),
                            anticipationMs: UInt64(anticipationMs),
                            window: winPayload,
                            control: payload
                        )
                        return
                    }

                    overlay.moveCursor(to: ctrl.center, label: "AXPress failed", tone: .rose, durationMs: 80, ttlSeconds: 1.2)
                    respond(
                        ok: false,
                        outcome: .axError,
                        error: "AXPress failed for \"\(ctrl.label)\"",
                        glideMs: UInt64(glideMs),
                        anticipationMs: UInt64(anticipationMs),
                        window: winPayload,
                        control: payload
                    )
                }
                workItem = item
                let waitSec = Double(glideMs + anticipationMs) / 1000.0
                DispatchQueue.main.asyncAfter(deadline: .now() + waitSec, execute: item)

            case "abort":
                activeOperation?.cancel(reason: .explicitAbort)
                activeOperation = nil
                overlay.hideAll()
                respond(
                    ok: true,
                    outcome: .aborted,
                    abortReason: .explicitAbort
                )

            case "hide":
                activeOperation?.cancel(reason: .explicitAbort)
                activeOperation = nil
                overlay.hideAll()
                if msg.id != nil {
                    respond(ok: true, outcome: .hidden)
                }

            // Legacy direct overlay commands (backward-compatible)
            case "move":
                let tone = GhostTone(rawValue: msg.tone ?? "emerald") ?? .emerald
                let ttl = msg.ttlSeconds ?? 6.0
                if let x = msg.x, let y = msg.y {
                    overlay.moveCursor(
                        to: CGPoint(x: x, y: y),
                        label: msg.label ?? "",
                        tone: tone,
                        durationMs: msg.durationMs ?? 200,
                        ttlSeconds: ttl
                    )
                    if msg.id != nil { respond(ok: true, outcome: .ok) }
                } else if msg.id != nil {
                    respond(ok: false, outcome: .invalidRequest, error: "Missing x/y coordinates")
                }

            case "highlight":
                let tone = GhostTone(rawValue: msg.tone ?? "emerald") ?? .emerald
                let ttl = msg.ttlSeconds ?? 6.0
                if let x = msg.x, let y = msg.y, let w = msg.w, let h = msg.h {
                    overlay.highlightTarget(
                        quartzRect: CGRect(x: x, y: y, width: w, height: h),
                        tone: tone,
                        dashed: msg.dashed ?? false,
                        pulsing: msg.pulsing ?? true,
                        ttlSeconds: ttl
                    )
                    if msg.id != nil { respond(ok: true, outcome: .ok) }
                } else if msg.id != nil {
                    respond(ok: false, outcome: .invalidRequest, error: "Missing x/y/w/h bounds")
                }

            case "border":
                let tone = GhostTone(rawValue: msg.tone ?? "emerald") ?? .emerald
                let ttl = msg.ttlSeconds ?? 6.0
                if let x = msg.x, let y = msg.y, let w = msg.w, let h = msg.h {
                    overlay.showWindowBorder(
                        quartzWindowRect: CGRect(x: x, y: y, width: w, height: h),
                        tone: tone,
                        ttlSeconds: ttl
                    )
                    if msg.id != nil { respond(ok: true, outcome: .ok) }
                } else if msg.id != nil {
                    respond(ok: false, outcome: .invalidRequest, error: "Missing x/y/w/h bounds")
                }

            case "pulse":
                let tone = GhostTone(rawValue: msg.tone ?? "emerald") ?? .emerald
                if let x = msg.x, let y = msg.y {
                    overlay.pulseClick(at: CGPoint(x: x, y: y), tone: tone)
                    if msg.id != nil { respond(ok: true, outcome: .ok) }
                } else if msg.id != nil {
                    respond(ok: false, outcome: .invalidRequest, error: "Missing x/y coordinates")
                }

            case "quit":
                activeOperation?.cancel(reason: .explicitAbort)
                activeOperation = nil
                if msg.id != nil {
                    respond(ok: true, outcome: .ok)
                }
                finish()

            default:
                if msg.id != nil {
                    respond(ok: false, outcome: .invalidRequest, error: "Unknown command: \(msg.cmd)")
                } else {
                    fputs("Unknown cmd: \(msg.cmd)\n", stderr)
                }
            }
        }

        DispatchQueue.global(qos: .userInteractive).async {
            let decoder = JSONDecoder()
            while let line = readLine() {
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.isEmpty { continue }
                guard let data = trimmed.data(using: .utf8),
                      let msg = try? decoder.decode(SidecarRequest.self, from: data)
                else {
                    DispatchQueue.main.async {
                        emitSidecarResponse(
                            SidecarResponse(
                                id: "",
                                cmd: "invalid",
                                ok: false,
                                outcome: .invalidRequest,
                                error: "Invalid NDJSON request",
                                timing: GhostExecutionTiming(elapsedMs: 0)
                            )
                        )
                    }
                    continue
                }

                DispatchQueue.main.async {
                    handleRequestOnMain(msg)
                }
            }
            DispatchQueue.main.async {
                activeOperation?.cancel(reason: .explicitAbort)
                activeOperation = nil
                finish()
            }
        }
    }

default:
    fputs("Unknown command: \(opts.command)\n\n", stderr)
    printUsage()
    exit(1)
}
