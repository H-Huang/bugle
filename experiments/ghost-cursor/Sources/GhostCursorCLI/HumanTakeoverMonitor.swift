import AppKit
import CoreGraphics
import Foundation
import GhostCursorCore

/// Watches for immediate human takeover signals (`Esc`, any keypress, physical click,
/// scroll wheel, or moving the physical mouse more than `mouseAbortDistancePt`)
/// while a Ghost Cursor preview or action is in flight.
final class HumanTakeoverMonitor {
    private var keyMonitor: Any?
    private var mouseMonitor: Any?
    private var startMouseLocation: CGPoint?
    private let mouseAbortDistancePt: CGFloat
    private(set) var aborted: Bool = false
    private(set) var abortReason: GhostAbortReason?
    private var onAbort: ((GhostAbortReason) -> Void)?

    init(mouseAbortDistancePt: CGFloat = 42.0) {
        self.mouseAbortDistancePt = mouseAbortDistancePt
    }

    deinit {
        stop()
    }

    func start(graceMs: Int = 0, onAbort: @escaping (GhostAbortReason) -> Void) {
        stop()
        self.aborted = false
        self.abortReason = nil
        self.onAbort = onAbort
        self.startMouseLocation = NSEvent.mouseLocation
        let startNanos = DispatchTime.now().uptimeNanoseconds
        let graceNanos = UInt64(max(0, graceMs)) * 1_000_000
        let inGraceWindow: () -> Bool = {
            guard graceNanos > 0 else { return false }
            let now = DispatchTime.now().uptimeNanoseconds
            return now >= startNanos && (now - startNanos) < graceNanos
        }

        keyMonitor = NSEvent.addGlobalMonitorForEvents(matching: .keyDown) { [weak self] event in
            // keyCode 53 == Escape on macOS: ALWAYS yields immediate human takeover.
            if event.keyCode == 53 {
                self?.triggerAbort(.escPressed)
                return
            }
            if inGraceWindow() {
                return
            }
            self?.triggerAbort(.keyPressed)
        }

        mouseMonitor = NSEvent.addGlobalMonitorForEvents(
            matching: [.mouseMoved, .leftMouseDown, .rightMouseDown, .otherMouseDown, .scrollWheel]
        ) { [weak self] event in
            guard let self else { return }
            switch event.type {
            case .leftMouseDown, .rightMouseDown, .otherMouseDown:
                self.triggerAbort(.userClicked)
                return
            case .scrollWheel:
                if inGraceWindow() {
                    return
                }
                self.triggerAbort(.userScrolled)
                return
            default:
                break
            }
            if inGraceWindow() {
                // Re-baseline mouse position while user's hand settles right after pressing Enter.
                self.startMouseLocation = NSEvent.mouseLocation
                return
            }
            guard let origin = self.startMouseLocation else { return }
            let cur = NSEvent.mouseLocation
            let dist = hypot(cur.x - origin.x, cur.y - origin.y)
            if dist > self.mouseAbortDistancePt {
                self.triggerAbort(.mouseMoved)
            }
        }
    }

    private func triggerAbort(_ reason: GhostAbortReason) {
        guard !aborted else { return }
        aborted = true
        abortReason = reason
        let cb = onAbort
        stop()
        cb?(reason)
    }

    func stop() {
        if let km = keyMonitor {
            NSEvent.removeMonitor(km)
            keyMonitor = nil
        }
        if let mm = mouseMonitor {
            NSEvent.removeMonitor(mm)
            mouseMonitor = nil
        }
        onAbort = nil
    }
}
