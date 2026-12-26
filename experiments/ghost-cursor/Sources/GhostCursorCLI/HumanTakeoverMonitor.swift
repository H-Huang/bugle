import AppKit
import CoreGraphics
import Foundation

/// Watches for immediate human takeover signals (`Esc` key or moving the physical mouse
/// more than `mouseAbortDistancePt`) while an agent action is in its pre-click window.
final class HumanTakeoverMonitor {
    private var keyMonitor: Any?
    private var mouseMonitor: Any?
    private var startMouseLocation: CGPoint?
    private let mouseAbortDistancePt: CGFloat
    private(set) var aborted: Bool = false
    private(set) var abortReason: String?
    private var onAbort: ((String) -> Void)?

    init(mouseAbortDistancePt: CGFloat = 42.0) {
        self.mouseAbortDistancePt = mouseAbortDistancePt
    }

    deinit {
        stop()
    }

    func start(onAbort: @escaping (String) -> Void) {
        stop()
        self.aborted = false
        self.abortReason = nil
        self.onAbort = onAbort
        self.startMouseLocation = NSEvent.mouseLocation

        keyMonitor = NSEvent.addGlobalMonitorForEvents(matching: .keyDown) { [weak self] event in
            // keyCode 53 == Escape on macOS
            if event.keyCode == 53 {
                self?.triggerAbort("Esc pressed")
            }
        }

        mouseMonitor = NSEvent.addGlobalMonitorForEvents(matching: [.mouseMoved, .leftMouseDown, .rightMouseDown]) { [weak self] event in
            guard let self else { return }
            if event.type == .leftMouseDown || event.type == .rightMouseDown {
                self.triggerAbort("User clicked")
                return
            }
            guard let origin = self.startMouseLocation else { return }
            let cur = NSEvent.mouseLocation
            let dist = hypot(cur.x - origin.x, cur.y - origin.y)
            if dist >= self.mouseAbortDistancePt {
                self.triggerAbort("Mouse moved by user")
            }
        }
    }

    private func triggerAbort(_ reason: String) {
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
