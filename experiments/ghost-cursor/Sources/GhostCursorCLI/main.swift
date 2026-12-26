import AppKit
import CoreGraphics
import Foundation
import GhostCursorCore

// MARK: - CLI Argument Parsing

struct CLIOptions {
    var command: String = "help"
    var positional: [String] = []
    var appName: String? = nil
    var live: Bool = false
    var allowRisky: Bool = false
    var seconds: Double = 3.0
    var noBorder: Bool = false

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
            case "--seconds", "-s":
                if i + 1 < args.count, let val = Double(args[i + 1]) {
                    opts.seconds = max(0.3, min(30.0, val))
                    i += 2
                    continue
                }
            case "--live":
                opts.live = true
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

// MARK: - NDJSON Watch Protocol

private struct WatchCommand: Decodable {
    let cmd: String
    let x: Double?
    let y: Double?
    let w: Double?
    let h: Double?
    let label: String?
    let tone: String?
    let durationMs: Int?
    let ttlSeconds: Double?
    let dashed: Bool?
    let pulsing: Bool?
}

// MARK: - AppKit Runner

private func printUsage() {
    let text = """
    ghost-cursor — Standalone macOS Ghost Cursor & Background AX Monitor (Prototype)

    Usage:
      ghost-cursor list [--app <AppName>]
          List interactive AX controls in the target window (enables Electron/Chrome AX).

      ghost-cursor preview <target> [--app <AppName>] [--seconds 3.5] [--no-border]
          Glide ghost cursor + draw amber bounding-box around <target> without clicking
          or moving your real mouse.

      ghost-cursor click <target> [--app <AppName>] [--live] [--allow-risky]
          Highlight <target> with pre-click anticipation (Esc or mouse move aborts!).
          Defaults to dry-run preview; pass --live to trigger background AXPress click
          without hijacking your physical cursor.

      ghost-cursor demo [--app <AppName>] [--no-border]
          Purely visual (zero clicks) walkthrough across up to 3 real buttons in the
          target window so you can evaluate the feel of the ghost cursor & window glow.

      ghost-cursor selftest
          Run built-in unit tests for multi-monitor coordinate conversion,
          label scoring, and risky-control guards (no Xcode required).

      ghost-cursor watch
          Read NDJSON overlay commands from stdin (one JSON object per line):
            {"cmd":"move","x":500,"y":300,"label":"Clicking Submit","tone":"emerald","durationMs":220}
            {"cmd":"highlight","x":460,"y":284,"w":80,"h":32,"tone":"amber","dashed":true}
            {"cmd":"border","x":100,"y":80,"w":1200,"h":800,"tone":"sky"}
            {"cmd":"pulse","x":500,"y":300,"tone":"emerald"}
            {"cmd":"hide"}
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

private func requireTargetWindow(_ opts: CLIOptions) -> TargetAppWindow {
    guard AXEngine.isTrusted() else {
        fputs("Error: macOS Accessibility permission is not granted for this terminal/binary.\n", stderr)
        fputs("Enable it in System Settings → Privacy & Security → Accessibility.\n", stderr)
        exit(2)
    }
    guard let win = AXEngine.resolveTargetWindow(appNameFilter: opts.appName) else {
        let name = opts.appName ?? "frontmost app"
        fputs("Error: Could not inspect AX window for \(name).\n", stderr)
        exit(1)
    }
    return win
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

    // 3. Label matcher & risky-target guards
    assertCheck(abs(TargetMatcher.score(query: "toggle sidebar", candidate: "Toggle sidebar") - 1.0) < 0.001, "exact label match")
    assertCheck(TargetMatcher.score(query: "Toggle", candidate: "Toggle sidebar") > 0.85, "prefix label match")
    assertCheck(TargetMatcher.score(query: "unrelated", candidate: "Toggle sidebar") == 0.0, "unrelated label rejected")
    assertCheck(TargetMatcher.isRiskyLabel("Delete branch"), "risky: Delete branch")
    assertCheck(TargetMatcher.isRiskyLabel("Sign Out"), "risky: Sign Out")
    assertCheck(TargetMatcher.isRiskyLabel("Merge pull request"), "risky: Merge pull request")
    assertCheck(!TargetMatcher.isRiskyLabel("Toggle sidebar"), "safe: Toggle sidebar")
    assertCheck(!TargetMatcher.isRiskyLabel("New tab"), "safe: New tab")

    print("ghost-cursor selftest: all 11 checks passed.")
    exit(0)

case "list":
    let win = requireTargetWindow(opts)
    let controls = AXEngine.listControls(in: win)
    print("App: \(win.appName) (pid \(win.pid)) · Window: \"\(win.windowTitle)\" · Frame: (\(Int(win.windowBounds.origin.x)), \(Int(win.windowBounds.origin.y)), \(Int(win.windowBounds.width))x\(Int(win.windowBounds.height)))")
    print("Found \(controls.count) interactive AX controls:\n")
    for (idx, c) in controls.prefix(60).enumerated() {
        let flags = [
            c.enabled ? "enabled" : "disabled",
            c.supportsPress ? "AXPress" : "no-AXPress",
            TargetMatcher.isRiskyLabel(c.label) ? "RISKY" : nil
        ].compactMap { $0 }.joined(separator: ",")
        let num = String(format: "%2d", idx + 1)
        let rolePad = c.role.padding(toLength: 18, withPad: " ", startingAt: 0)
        let labelPad = String(c.label.prefix(34)).padding(toLength: 34, withPad: " ", startingAt: 0)
        let coords = String(format: "(%4.0f, %4.0f) %3.0fx%-3.0f", c.center.x, c.center.y, c.bounds.width, c.bounds.height)
        print("  \(num). [\(rolePad)] \"\(labelPad)\" @ \(coords)  (\(flags))")
    }
    exit(0)

case "preview":
    let query = opts.positional.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
    guard !query.isEmpty else {
        fputs("Usage: ghost-cursor preview <target> [--app <AppName>] [--seconds 3.5]\n", stderr)
        exit(1)
    }
    let win = requireTargetWindow(opts)
    let controls = AXEngine.listControls(in: win)
    let matches = AXEngine.matchControls(query: query, in: controls)
    guard let top = matches.first else {
        fputs("No AX match for \"\(query)\" in \(win.appName) (scanned \(controls.count) controls).\n", stderr)
        exit(1)
    }
    let ctrl = top.control
    let pct = Int((top.score * 100.0).rounded())
    print("Previewing \"\(ctrl.label)\" [\(ctrl.role)] in \(win.appName) @ (\(Int(ctrl.center.x)), \(Int(ctrl.center.y))) · \(pct)% confidence (no click)")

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
        monitor.start { reason in
            print("Dismissed early: \(reason)")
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
        fputs("Usage: ghost-cursor click <target> [--app <AppName>] [--live] [--allow-risky]\n", stderr)
        exit(1)
    }
    let win = requireTargetWindow(opts)
    let controls = AXEngine.listControls(in: win)
    let matches = AXEngine.matchControls(query: query, in: controls)
    guard let top = matches.first else {
        fputs("No AX match for \"\(query)\" in \(win.appName) (scanned \(controls.count) controls).\n", stderr)
        exit(1)
    }
    let ctrl = top.control
    let risky = TargetMatcher.isRiskyLabel(ctrl.label)
    let shouldClick = opts.live && (!risky || opts.allowRisky)

    if opts.live && risky && !opts.allowRisky {
        print("Safety guard: \"\(ctrl.label)\" looks destructive/side-effecting. Downgrading to preview (pass --allow-risky to override).")
    } else if !opts.live {
        print("Dry-run preview (pass --live to execute background AXPress click).")
    }

    runAppKit { overlay, finish in
        let tone: GhostTone = shouldClick ? .emerald : .amber
        if !opts.noBorder {
            overlay.showWindowBorder(quartzWindowRect: win.windowBounds, tone: tone, ttlSeconds: 4.0)
        }
        overlay.highlightTarget(quartzRect: ctrl.bounds, tone: tone, dashed: !shouldClick, pulsing: true, ttlSeconds: 4.0)
        overlay.moveCursor(
            to: ctrl.center,
            label: shouldClick ? "Clicking \"\(ctrl.label)\"" : "Preview: \(ctrl.label)",
            tone: tone,
            durationMs: 240,
            ttlSeconds: 4.0
        )

        let monitor = HumanTakeoverMonitor()
        monitor.start { reason in
            print("ABORTED before click: \(reason)")
            overlay.highlightTarget(quartzRect: ctrl.bounds, tone: .rose, dashed: false, pulsing: false, ttlSeconds: 1.0)
            overlay.moveCursor(to: ctrl.center, label: "Paused: \(reason)", tone: .rose, durationMs: 60, ttlSeconds: 1.0)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.65) {
                finish()
            }
        }

        // Pre-click anticipation beat (~380 ms) so the human can see intent and abort if needed.
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.38) {
            if monitor.aborted { return }
            monitor.stop()

            if shouldClick {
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
            } else {
                DispatchQueue.main.asyncAfter(deadline: .now() + opts.seconds) {
                    finish()
                }
            }
        }
    }

case "demo":
    let win = requireTargetWindow(opts)
    let all = AXEngine.listControls(in: win).filter {
        $0.enabled && $0.bounds.width >= 14 && $0.bounds.height >= 14 && !TargetMatcher.isRiskyLabel($0.label)
    }
    // Pick up to 3 spatially separated controls for a clean visual tour (zero clicks!).
    var tour: [AXControl] = []
    for c in all {
        let tooClose = tour.contains {
            hypot($0.center.x - c.center.x, $0.center.y - c.center.y) < 120
        }
        if !tooClose {
            tour.append(c)
        }
        if tour.count == 3 { break }
    }
    guard !tour.isEmpty else {
        fputs("No visible enabled AX controls found in \(win.appName) to demo.\n", stderr)
        exit(1)
    }
    print("Running non-clicking visual demo on \(win.appName) across \(tour.count) real controls (press Esc or move mouse to stop):")
    for c in tour {
        print("  • \(c.label) [\(c.role)] @ (\(Int(c.center.x)), \(Int(c.center.y)))")
    }

    runAppKit { overlay, finish in
        let monitor = HumanTakeoverMonitor()
        monitor.start { reason in
            print("Demo stopped early by user: \(reason)")
            finish()
        }

        if !opts.noBorder {
            overlay.showWindowBorder(quartzWindowRect: win.windowBounds, tone: .sky, ttlSeconds: 10.0)
        }

        for (idx, ctrl) in tour.enumerated() {
            let baseDelay = Double(idx) * 1.45
            DispatchQueue.main.asyncAfter(deadline: .now() + baseDelay) {
                if monitor.aborted { return }
                overlay.highlightTarget(quartzRect: ctrl.bounds, tone: .amber, dashed: true, pulsing: true, ttlSeconds: 4.0)
                overlay.moveCursor(
                    to: ctrl.center,
                    label: "Inspecting: \(ctrl.label)",
                    tone: .amber,
                    durationMs: 320,
                    ttlSeconds: 4.0
                )
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + baseDelay + 0.72) {
                if monitor.aborted { return }
                overlay.highlightTarget(quartzRect: ctrl.bounds, tone: .emerald, dashed: false, pulsing: false, ttlSeconds: 4.0)
                overlay.moveCursor(
                    to: ctrl.center,
                    label: "Simulated click: \(ctrl.label)",
                    tone: .emerald,
                    durationMs: 80,
                    ttlSeconds: 4.0
                )
                overlay.pulseClick(at: ctrl.center, tone: .emerald)
            }
        }

        let endDelay = Double(tour.count) * 1.45 + 0.45
        DispatchQueue.main.asyncAfter(deadline: .now() + endDelay) {
            monitor.stop()
            print("Demo complete — overlay cleaned up.")
            finish()
        }
    }

case "watch":
    runAppKit { overlay, finish in
        DispatchQueue.global(qos: .userInteractive).async {
            let decoder = JSONDecoder()
            while let line = readLine() {
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.isEmpty { continue }
                guard let data = trimmed.data(using: .utf8),
                      let msg = try? decoder.decode(WatchCommand.self, from: data)
                else {
                    fputs("Invalid NDJSON command: \(trimmed)\n", stderr)
                    continue
                }
                let tone = GhostTone(rawValue: msg.tone ?? "emerald") ?? .emerald
                let ttl = msg.ttlSeconds ?? 6.0

                DispatchQueue.main.async {
                    switch msg.cmd.lowercased() {
                    case "move":
                        if let x = msg.x, let y = msg.y {
                            overlay.moveCursor(
                                to: CGPoint(x: x, y: y),
                                label: msg.label ?? "",
                                tone: tone,
                                durationMs: msg.durationMs ?? 200,
                                ttlSeconds: ttl
                            )
                        }
                    case "highlight":
                        if let x = msg.x, let y = msg.y, let w = msg.w, let h = msg.h {
                            overlay.highlightTarget(
                                quartzRect: CGRect(x: x, y: y, width: w, height: h),
                                tone: tone,
                                dashed: msg.dashed ?? false,
                                pulsing: msg.pulsing ?? true,
                                ttlSeconds: ttl
                            )
                        }
                    case "border":
                        if let x = msg.x, let y = msg.y, let w = msg.w, let h = msg.h {
                            overlay.showWindowBorder(
                                quartzWindowRect: CGRect(x: x, y: y, width: w, height: h),
                                tone: tone,
                                ttlSeconds: ttl
                            )
                        }
                    case "pulse":
                        if let x = msg.x, let y = msg.y {
                            overlay.pulseClick(at: CGPoint(x: x, y: y), tone: tone)
                        }
                    case "hide":
                        overlay.hideAll()
                    case "quit":
                        finish()
                    default:
                        fputs("Unknown cmd: \(msg.cmd)\n", stderr)
                    }
                }
            }
            finish()
        }
    }

default:
    fputs("Unknown command: \(opts.command)\n\n", stderr)
    printUsage()
    exit(1)
}
