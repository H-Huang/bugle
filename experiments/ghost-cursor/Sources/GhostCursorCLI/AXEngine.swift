import AppKit
import ApplicationServices
import CoreGraphics
import Foundation
import GhostCursorCore

struct AXControl {
    let role: String
    let label: String
    let bounds: CGRect       // Quartz top-left logical coordinates
    let enabled: Bool
    let supportsPress: Bool
    let element: AXUIElement

    var center: CGPoint {
        CGPoint(x: bounds.midX, y: bounds.midY)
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
        "AXTextField"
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

        while head < queue.count && visited < maxNodes {
            let (node, depth) = queue[head]
            head += 1
            visited += 1

            let role = copyStringAttr(node, kAXRoleAttribute as CFString) ?? ""
            if clickableRoles.contains(role), let rect = copyRect(node), rect.width >= 4, rect.height >= 4 {
                let label = primaryLabel(for: node)
                if !label.isEmpty {
                    let enabled = copyBoolAttr(node, kAXEnabledAttribute as CFString) ?? true
                    let actions = copyActionNames(node)
                    let supportsPress = actions.contains(kAXPressAction as String)
                    results.append(
                        AXControl(
                            role: role,
                            label: label,
                            bounds: rect,
                            enabled: enabled,
                            supportsPress: supportsPress,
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

    /// Trigger a true background click via `AXUIElementPerformAction(kAXPressAction)` —
    /// never moves the user's physical mouse pointer or steals window focus.
    static func performBackgroundPress(_ control: AXControl) -> Bool {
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

    private static func primaryLabel(for el: AXUIElement) -> String {
        for attr in [
            kAXTitleAttribute as CFString,
            kAXDescriptionAttribute as CFString,
            kAXHelpAttribute as CFString,
            kAXValueAttribute as CFString
        ] {
            if let s = copyStringAttr(el, attr), s.count <= 120 {
                return s
            }
        }
        return ""
    }
}
