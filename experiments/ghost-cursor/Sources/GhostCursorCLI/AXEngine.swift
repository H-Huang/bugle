import AppKit
import ApplicationServices
import CoreGraphics
import Foundation
import GhostCursorCore

struct AXControl {
    let role: String
    let label: String
    let value: String?
    let bounds: CGRect       // Quartz top-left logical coordinates
    let enabled: Bool
    let supportsPress: Bool
    let secure: Bool
    let element: AXUIElement

    var center: CGPoint {
        CGPoint(x: bounds.midX, y: bounds.midY)
    }

    func toPayload(windowBounds: CGRect) -> GhostAxControlPayload {
        let id = ControlFingerprint.make(
            role: role,
            label: label,
            bounds: bounds,
            windowBounds: windowBounds
        )
        return GhostAxControlPayload(
            id: id,
            role: role,
            label: label,
            value: secure ? nil : value,
            bounds: GhostRectPayload(bounds),
            enabled: enabled,
            supportsPress: secure ? false : supportsPress,
            risky: TargetMatcher.isRiskyLabel(label),
            secure: secure
        )
    }
}

struct TargetAppWindow {
    let pid: pid_t
    let appName: String
    let windowTitle: String
    let windowBounds: CGRect // Quartz top-left logical coordinates
    let windowElement: AXUIElement
}

enum AXEngine {
    static let clickableRoles: Set<String> = [
        "AXButton",
        "AXToolbarButton",
        "AXMenuItem",
        "AXMenuButton",
        "AXTab",
        "AXRadioButton",
        "AXCheckBox",
        "AXPopUpButton",
        "AXDisclosureTriangle",
        "AXLink",
        "AXComboBox",
        "AXSearchField",
        "AXTextField",
        "AXSecureTextField"
    ]

    static func isTrusted() -> Bool {
        AXIsProcessTrusted()
    }

    /// Resolve either an explicitly named app (`--app Orca`) or the currently frontmost app.
    static func resolveTargetWindow(appNameFilter: String?) -> TargetAppWindow? {
        let workspace = NSWorkspace.shared
        let selfPid = ProcessInfo.processInfo.processIdentifier

        let targetApp: NSRunningApplication?
        if let filter = appNameFilter?.trimmingCharacters(in: .whitespacesAndNewlines), !filter.isEmpty {
            let needle = filter.lowercased()
            let regularApps = workspace.runningApplications.filter {
                $0.processIdentifier != selfPid && $0.activationPolicy == .regular
            }
            targetApp = regularApps.first(where: {
                ($0.localizedName ?? "").lowercased() == needle
            }) ?? regularApps.first(where: {
                ($0.localizedName ?? "").lowercased().contains(needle)
            })
        } else {
            targetApp = workspace.frontmostApplication
        }

        guard let app = targetApp else { return nil }
        let pid = app.processIdentifier
        let appName = app.localizedName ?? "App(\(pid))"
        let axApp = AXUIElementCreateApplication(pid)

        // Enable accessibility trees for Electron & Chromium apps (Orca, Chrome, VS Code, Slack),
        // matching the pattern used by Codex's SkyComputerUseService.
        AXUIElementSetAttributeValue(axApp, "AXManualAccessibility" as CFString, kCFBooleanTrue)
        AXUIElementSetAttributeValue(axApp, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)

        var windowObj: CFTypeRef?
        let focusedStatus = AXUIElementCopyAttributeValue(
            axApp,
            kAXFocusedWindowAttribute as CFString,
            &windowObj
        )
        let windowEl: AXUIElement?
        if focusedStatus == .success, let obj = windowObj {
            windowEl = (obj as! AXUIElement)
        } else {
            var windowsObj: CFTypeRef?
            let listStatus = AXUIElementCopyAttributeValue(
                axApp,
                kAXWindowsAttribute as CFString,
                &windowsObj
            )
            if listStatus == .success, let list = windowsObj as? [AXUIElement], let first = list.first {
                windowEl = first
            } else {
                windowEl = nil
            }
        }

        guard let win = windowEl else { return nil }
        let title = copyStringAttr(win, kAXTitleAttribute as CFString) ?? ""
        let bounds = copyRect(win) ?? .zero
        return TargetAppWindow(
            pid: pid,
            appName: appName,
            windowTitle: title,
            windowBounds: bounds,
            windowElement: win
        )
    }

    /// Breadth-first enumerate interactive controls inside `target.windowElement`.
    static func listControls(in target: TargetAppWindow, maxNodes: Int = 550) -> [AXControl] {
        var results: [AXControl] = []
        var queue: [(AXUIElement, Int)] = [(target.windowElement, 0)]
        var visited = 0
        var head = 0
        let limit = max(1, min(maxNodes, 2000))

        while head < queue.count && visited < limit {
            let (node, depth) = queue[head]
            head += 1
            visited += 1

            let role = copyStringAttr(node, kAXRoleAttribute as CFString) ?? ""
            if clickableRoles.contains(role), let rect = copyRect(node), rect.width >= 4, rect.height >= 4 {
                let secure = TargetMatcher.isForbiddenRole(role)
                let label = primaryLabel(for: node, secure: secure)
                if !label.isEmpty || secure {
                    let enabled = copyBoolAttr(node, kAXEnabledAttribute as CFString) ?? true
                    let actions = secure ? [] : copyActionNames(node)
                    let supportsPress = !secure && actions.contains(kAXPressAction as String)
                    let value = secure ? nil : safeValueAttr(for: node, role: role)
                    results.append(
                        AXControl(
                            role: role,
                            label: label.isEmpty ? "Secure field" : label,
                            value: value,
                            bounds: rect,
                            enabled: enabled,
                            supportsPress: supportsPress,
                            secure: secure,
                            element: node
                        )
                    )
                }
            }

            if depth < 14 {
                for child in copyChildren(node) {
                    queue.append((child, depth + 1))
                }
            }
        }

        return results
    }

    /// Capture a full structured Accessibility snapshot for pre/post diffing.
    static func snapshotWindow(in target: TargetAppWindow, maxNodes: Int = 550) -> GhostAxSnapshotPayload {
        let controls = listControls(in: target, maxNodes: maxNodes)
        let focusedPayload = inspectFocusedControl(pid: target.pid, windowBounds: target.windowBounds)
        let nowMs = UInt64(Date().timeIntervalSince1970 * 1000.0)
        return GhostAxSnapshotPayload(
            pid: target.pid,
            appName: target.appName,
            windowTitle: target.windowTitle,
            windowBounds: GhostRectPayload(target.windowBounds),
            focusedControl: focusedPayload,
            controls: controls.map { $0.toPayload(windowBounds: target.windowBounds) },
            capturedAtMs: nowMs
        )
    }

    private static func inspectFocusedControl(pid: pid_t, windowBounds: CGRect) -> GhostAxControlPayload? {
        let axApp = AXUIElementCreateApplication(pid)
        var focusedObj: CFTypeRef?
        guard AXUIElementCopyAttributeValue(
            axApp,
            kAXFocusedUIElementAttribute as CFString,
            &focusedObj
        ) == .success, let obj = focusedObj else {
            return nil
        }
        let node = (obj as! AXUIElement)
        let role = copyStringAttr(node, kAXRoleAttribute as CFString) ?? ""
        guard !role.isEmpty, let rect = copyRect(node) else { return nil }
        let secure = TargetMatcher.isForbiddenRole(role)
        let label = primaryLabel(for: node, secure: secure)
        let enabled = copyBoolAttr(node, kAXEnabledAttribute as CFString) ?? true
        let supportsPress = !secure && copyActionNames(node).contains(kAXPressAction as String)
        let value = secure ? nil : safeValueAttr(for: node, role: role)
        let ctrl = AXControl(
            role: role,
            label: label.isEmpty ? role : label,
            value: value,
            bounds: rect,
            enabled: enabled,
            supportsPress: supportsPress,
            secure: secure,
            element: node
        )
        return ctrl.toPayload(windowBounds: windowBounds)
    }

    /// Rank controls against a natural-language query (prioritizing enabled clickable buttons).
    static func matchControls(query: String, in controls: [AXControl]) -> [(control: AXControl, score: Double)] {
        var ranked: [(AXControl, Double)] = []
        for ctrl in controls {
            let textScore = TargetMatcher.score(query: query, candidate: ctrl.label)
            if textScore < 0.55 { continue }
            var total = textScore
            switch ctrl.role {
            case "AXButton", "AXToolbarButton", "AXMenuItem", "AXMenuButton", "AXTab", "AXLink":
                total += 0.05
            case "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXDisclosureTriangle":
                total += 0.04
            default:
                break
            }
            if !ctrl.enabled {
                total -= 0.35
            }
            if total >= 0.55 {
                ranked.append((ctrl, total))
            }
        }
        ranked.sort { a, b in
            if a.1 != b.1 { return a.1 > b.1 }
            let areaA = a.0.bounds.width * a.0.bounds.height
            let areaB = b.0.bounds.width * b.0.bounds.height
            return areaA < areaB
        }
        return ranked.map { ($0.0, min(1.0, $0.1)) }
    }

    /// Re-verify role, label, enabled state, and bounds immediately before calling `AXPress`
    /// to guard against TOCTOU layout shifts, modals, or replaced controls.
    static func verifyNotDrifted(_ control: AXControl, maxDriftPt: CGFloat = 24.0) -> Bool {
        guard let role = copyStringAttr(control.element, kAXRoleAttribute as CFString),
              role == control.role else {
            return false
        }
        if TargetMatcher.isForbiddenRole(role) {
            return false
        }
        let enabled = copyBoolAttr(control.element, kAXEnabledAttribute as CFString) ?? true
        guard enabled else { return false }

        let currentLabel = primaryLabel(for: control.element, secure: false)
        if TargetMatcher.normalize(currentLabel) != TargetMatcher.normalize(control.label) {
            return false
        }
        guard let rect = copyRect(control.element), rect.width >= 4, rect.height >= 4 else {
            return false
        }
        let currentCenter = CGPoint(x: rect.midX, y: rect.midY)
        let drift = hypot(currentCenter.x - control.center.x, currentCenter.y - control.center.y)
        return drift <= maxDriftPt
    }

    /// Trigger a true background click via `AXUIElementPerformAction(kAXPressAction)` —
    /// never moves the user's physical mouse pointer or steals window focus.
    static func performBackgroundPress(_ control: AXControl) -> Bool {
        guard !control.secure else { return false }
        let status = AXUIElementPerformAction(control.element, kAXPressAction as CFString)
        return status == .success
    }

    /// Fallback click via `CGEventPost` that snapshots the user's physical cursor position
    /// beforehand and restores it right after clicking so the user's hand isn't displaced.
    static func performClickWithCursorRestore(targetPid: pid_t, at quartzPoint: CGPoint) -> Bool {
        let savedPos = CGEvent(source: nil)?.location
        if let app = NSRunningApplication(processIdentifier: targetPid), !app.isActive {
            app.activate()
            usleep(60_000)
        }
        guard let source = CGEventSource(stateID: .hidSystemState),
              let move = CGEvent(mouseEventSource: source, mouseType: .mouseMoved, mouseCursorPosition: quartzPoint, mouseButton: .left),
              let down = CGEvent(mouseEventSource: source, mouseType: .leftMouseDown, mouseCursorPosition: quartzPoint, mouseButton: .left),
              let up = CGEvent(mouseEventSource: source, mouseType: .leftMouseUp, mouseCursorPosition: quartzPoint, mouseButton: .left)
        else {
            return false
        }
        move.post(tap: .cghidEventTap)
        usleep(14_000)
        down.setIntegerValueField(.mouseEventClickState, value: 1)
        up.setIntegerValueField(.mouseEventClickState, value: 1)
        down.post(tap: .cghidEventTap)
        usleep(12_000)
        up.post(tap: .cghidEventTap)
        if let saved = savedPos {
            usleep(16_000)
            CGWarpMouseCursorPosition(saved)
        }
        return true
    }

    // MARK: - AX Attribute Helpers

    private static func copyStringAttr(_ el: AXUIElement, _ attr: CFString) -> String? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(el, attr, &value) == .success, let v = value else {
            return nil
        }
        if let s = v as? String {
            let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? nil : trimmed
        }
        return nil
    }

    private static func copyBoolAttr(_ el: AXUIElement, _ attr: CFString) -> Bool? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(el, attr, &value) == .success, let v = value else {
            return nil
        }
        return (v as? NSNumber)?.boolValue
    }

    private static func safeValueAttr(for el: AXUIElement, role: String) -> String? {
        if TargetMatcher.isForbiddenRole(role) {
            return nil
        }
        var raw: CFTypeRef?
        guard AXUIElementCopyAttributeValue(el, kAXValueAttribute as CFString, &raw) == .success,
              let v = raw else {
            return nil
        }
        if let s = v as? String {
            let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { return nil }
            return trimmed.count > 120 ? String(trimmed.prefix(120)) : trimmed
        }
        if let n = v as? NSNumber {
            return n.stringValue
        }
        return nil
    }

    private static func copyActionNames(_ el: AXUIElement) -> [String] {
        var names: CFArray?
        guard AXUIElementCopyActionNames(el, &names) == .success, let arr = names as? [String] else {
            return []
        }
        return arr
    }

    private static func copyChildren(_ el: AXUIElement) -> [AXUIElement] {
        var value: CFTypeRef?
        if AXUIElementCopyAttributeValue(el, kAXVisibleChildrenAttribute as CFString, &value) == .success,
           let list = value as? [AXUIElement], !list.isEmpty {
            return list
        }
        value = nil
        if AXUIElementCopyAttributeValue(el, kAXChildrenAttribute as CFString, &value) == .success,
           let list = value as? [AXUIElement] {
            return list
        }
        return []
    }

    private static func copyRect(_ el: AXUIElement) -> CGRect? {
        var posVal: CFTypeRef?
        var sizeVal: CFTypeRef?
        guard AXUIElementCopyAttributeValue(el, kAXPositionAttribute as CFString, &posVal) == .success,
              AXUIElementCopyAttributeValue(el, kAXSizeAttribute as CFString, &sizeVal) == .success,
              let p = posVal, let s = sizeVal
        else {
            return nil
        }
        var pt = CGPoint.zero
        var sz = CGSize.zero
        let okPos = AXValueGetValue(p as! AXValue, .cgPoint, &pt)
        let okSize = AXValueGetValue(s as! AXValue, .cgSize, &sz)
        guard okPos && okSize else { return nil }
        return CGRect(origin: pt, size: sz)
    }

    private static func primaryLabel(for el: AXUIElement, secure: Bool) -> String {
        var attrs: [CFString] = [
            kAXTitleAttribute as CFString,
            kAXDescriptionAttribute as CFString,
            kAXHelpAttribute as CFString
        ]
        if !secure {
            attrs.append(kAXValueAttribute as CFString)
        }
        for attr in attrs {
            if let s = copyStringAttr(el, attr), s.count <= 120 {
                return s
            }
        }
        return ""
    }
}
