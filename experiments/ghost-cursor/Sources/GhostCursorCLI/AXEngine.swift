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
        "AXMenuBarItem",
        "AXTab",
        "AXTabButton",
        "AXRadioButton",
        "AXCheckBox",
        "AXPopUpButton",
        "AXDisclosureTriangle",
        "AXLink",
        "AXComboBox",
        "AXSearchField",
        "AXTextField",
        "AXTextArea",
        "AXSecureTextField",
        "AXSegmentedControl",
        "AXSlider",
        "AXIncrementor"
    ]

    /// Roles that are leaf interactive controls: once recorded (with child-text label harvested),
    /// we do not need to walk their decorative inner spans/SVGs.
    private static let leafInteractiveRoles: Set<String> = [
        "AXButton",
        "AXToolbarButton",
        "AXMenuItem",
        "AXMenuButton",
        "AXMenuBarItem",
        "AXTab",
        "AXTabButton",
        "AXRadioButton",
        "AXCheckBox",
        "AXPopUpButton",
        "AXDisclosureTriangle",
        "AXLink",
        "AXComboBox",
        "AXSearchField",
        "AXTextField",
        "AXSecureTextField",
        "AXSlider",
        "AXIncrementor"
    ]

    /// Structural landmark roles that increment semantic depth. Pure layout wrappers
    /// (`AXGroup`, `AXGenericElement`, `AXUnknown`, `AXLayoutArea`) do NOT consume semantic
    /// depth so deep Electron/Chromium DOMs (20–40 wrapper layers) are traversed cleanly.
    private static let landmarkRoles: Set<String> = [
        "AXWindow",
        "AXScrollArea",
        "AXSplitGroup",
        "AXWebArea",
        "AXList",
        "AXOutline",
        "AXTable",
        "AXToolbar",
        "AXTabGroup",
        "AXSheet",
        "AXPopover",
        "AXDrawer"
    ]

    /// High-priority chrome & navigation roles explored before dense scrolling text bodies
    /// so giant chat transcripts never starve sidebars, toolbars, tabs, or model pickers.
    private static let highPriorityRoles: Set<String> = [
        "AXToolbar",
        "AXTabGroup",
        "AXNavigation",
        "AXOutline",
        "AXSplitGroup",
        "AXWebArea",
        "AXSheet",
        "AXPopover",
        "AXButton",
        "AXToolbarButton",
        "AXPopUpButton",
        "AXMenuButton",
        "AXTextField",
        "AXTextArea",
        "AXSearchField",
        "AXComboBox",
        "AXTab",
        "AXTabButton"
    ]

    /// Scrollable list/table containers where `AXVisibleChildren` accurately filters off-screen
    /// virtualized rows. For non-scroll containers (`AXWindow`, `AXWebArea`, `AXGroup`), we use
    /// `AXChildren` because Chromium often omits nested webview controls from `AXVisibleChildren`.
    private static let visibleChildrenPreferredRoles: Set<String> = [
        "AXScrollArea",
        "AXTable",
        "AXOutline",
        "AXList"
    ]

    private static let interactiveSubroles: Set<String> = [
        "AXCloseButton",
        "AXMinimizeButton",
        "AXZoomButton",
        "AXFullScreenButton",
        "AXTabButton",
        "AXSearchField",
        "AXSwitch",
        "AXToggle",
        "AXTextLink"
    ]

    private static let interactiveActions: Set<String> = [
        kAXPressAction as String,
        kAXShowMenuAction as String,
        kAXConfirmAction as String,
        "AXPick"
    ]

    static func friendlySubroleLabel(_ subrole: String?) -> String? {
        guard let subrole else { return nil }
        switch subrole {
        case "AXCloseButton": return "Close Window"
        case "AXMinimizeButton": return "Minimize Window"
        case "AXFullScreenButton": return "Full Screen"
        case "AXZoomButton": return "Zoom Window"
        default: return nil
        }
    }

    static func isVisibleInWindow(_ rect: CGRect, windowBounds: CGRect) -> Bool {
        guard rect.width > 0, rect.height > 0 else { return false }
        guard windowBounds.width > 20, windowBounds.height > 20 else { return true }
        return rect.intersects(windowBounds.insetBy(dx: -40, dy: -40))
    }

    private static func isOversizedContainer(_ rect: CGRect, windowBounds: CGRect) -> Bool {
        guard windowBounds.width > 40, windowBounds.height > 40 else { return false }
        return rect.width >= windowBounds.width * 0.90 && rect.height >= windowBounds.height * 0.80
    }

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

    /// Adaptive, capability-based, time-budgeted enumeration of visible interactive controls
    /// inside `target.windowElement`. Collapses transparent layout wrapper layers (`AXGroup`, etc.)
    /// so deep Electron/Chromium apps (Antigravity, VS Code, Orca, Slack) are discovered alongside
    /// native macOS window chrome without shallow hardcoded depth walls.
    static func listControls(
        in target: TargetAppWindow,
        maxNodes: Int = 4000,
        maxDurationMs: Int = 320
    ) -> [AXControl] {
        var attempt = scanControlsOnce(
            in: target,
            maxNodes: maxNodes,
            maxDurationMs: maxDurationMs
        )

        // Adaptive Electron/Chromium warm-up: if `AXManualAccessibility` just triggered an
        // asynchronous webview AX tree build, retry briefly only when an empty AXWebArea is seen
        // (native macOS apps pay 0 ms).
        var retries = 0
        while attempt.sawEmptyWebArea && retries < 4 {
            usleep(50_000)
            retries += 1
            attempt = scanControlsOnce(
                in: target,
                maxNodes: maxNodes,
                maxDurationMs: maxDurationMs
            )
        }
        return attempt.controls
    }

    private static func scanControlsOnce(
        in target: TargetAppWindow,
        maxNodes: Int,
        maxDurationMs: Int
    ) -> (controls: [AXControl], sawEmptyWebArea: Bool) {
        var results: [AXControl] = []
        collectWindowChromeButtons(in: target, into: &results)

        let startNanos = DispatchTime.now().uptimeNanoseconds
        let maxDurationNanos = UInt64(max(50, maxDurationMs)) * 1_000_000
        let nodeLimit = max(200, min(maxNodes, 8000))
        let maxControls = 400

        // Two-bucket BFS: window chrome, split panes, toolbars, sidebars/outlines, tabs, and
        // web areas are explored before dense scrollable message/text lists.
        var priorityQueue: [(AXUIElement, Int, Int)] = [(target.windowElement, 0, 0)]
        var normalQueue: [(AXUIElement, Int, Int)] = []
        var pHead = 0
        var nHead = 0
        var visited = 0
        var sawEmptyWebArea = false

        while (pHead < priorityQueue.count || nHead < normalQueue.count)
            && visited < nodeLimit
            && results.count < maxControls
        {
            if (visited & 15) == 0 {
                let nowNanos = DispatchTime.now().uptimeNanoseconds
                if nowNanos >= startNanos && (nowNanos - startNanos) >= maxDurationNanos {
                    break
                }
            }

            let node: AXUIElement
            let semanticDepth: Int
            let rawDepth: Int
            if pHead < priorityQueue.count {
                (node, semanticDepth, rawDepth) = priorityQueue[pHead]
                pHead += 1
            } else {
                (node, semanticDepth, rawDepth) = normalQueue[nHead]
                nHead += 1
            }
            visited += 1

            let role = copyStringAttr(node, kAXRoleAttribute as CFString) ?? ""
            let rect = copyRect(node)

            // Prune zero-size or completely off-screen subtrees (e.g. scrolled-away rows).
            if rawDepth > 0, let r = rect, !isVisibleInWindow(r, windowBounds: target.windowBounds) {
                continue
            }

            let secure = TargetMatcher.isForbiddenRole(role)
            let isKnownRole = clickableRoles.contains(role)
            let subrole = copyStringAttr(node, kAXSubroleAttribute as CFString)
            let isKnownSubrole = subrole.map { interactiveSubroles.contains($0) } ?? false

            let skipActionCheckForContainer =
                !isKnownRole && !isKnownSubrole
                && (role == "AXWindow" || role == "AXWebArea" || role == "AXScrollArea" || role == "AXSplitGroup")

            if let r = rect,
               r.width >= 4,
               r.height >= 4,
               !isOversizedContainer(r, windowBounds: target.windowBounds),
               !skipActionCheckForContainer
            {
                let largeGenericPanel = !isKnownRole && !isKnownSubrole && r.width > 650 && r.height > 200
                let actions = (secure || largeGenericPanel) ? [] : copyActionNames(node)
                let hasInteractiveAction = !secure && !largeGenericPanel && actions.contains(where: { interactiveActions.contains($0) })
                if isKnownRole || isKnownSubrole || hasInteractiveAction {
                    let label = primaryLabel(for: node, secure: secure, subrole: subrole)
                    if !label.isEmpty || secure {
                        let enabled = copyBoolAttr(node, kAXEnabledAttribute as CFString) ?? true
                        let supportsPress = !secure && actions.contains(kAXPressAction as String)
                        let value = secure ? nil : safeValueAttr(for: node, role: role)
                        let ctrl = AXControl(
                            role: role.isEmpty ? "AXUnknown" : role,
                            label: label.isEmpty ? "Secure field" : label,
                            value: value,
                            bounds: r,
                            enabled: enabled,
                            supportsPress: supportsPress,
                            secure: secure,
                            element: node
                        )
                        appendUniqueControl(ctrl, into: &results)
                    }
                }
            }

            if leafInteractiveRoles.contains(role) {
                continue
            }
            if rawDepth >= 80 || semanticDepth >= 24 {
                continue
            }

            let children = copyChildren(node, role: role)
            if role == "AXWebArea" && children.isEmpty {
                sawEmptyWebArea = true
            }
            if children.isEmpty {
                continue
            }

            let nextSemantic = landmarkRoles.contains(role) ? semanticDepth + 1 : semanticDepth
            let nextRaw = rawDepth + 1
            let isScrollContainer = visibleChildrenPreferredRoles.contains(role)
            let childSlice = isScrollContainer ? Array(children.prefix(140)) : children
            let enqueueHighPriority =
                rawDepth <= 3
                || highPriorityRoles.contains(role)
                || role == "AXWindow"

            if enqueueHighPriority {
                for child in childSlice {
                    priorityQueue.append((child, nextSemantic, nextRaw))
                }
            } else {
                for child in childSlice {
                    normalQueue.append((child, nextSemantic, nextRaw))
                }
            }
        }

        return (results, sawEmptyWebArea)
    }

    private static func collectWindowChromeButtons(
        in target: TargetAppWindow,
        into results: inout [AXControl]
    ) {
        let chromeAttrs: [(CFString, String)] = [
            (kAXCloseButtonAttribute as CFString, "Close Window"),
            (kAXMinimizeButtonAttribute as CFString, "Minimize Window"),
            ("AXFullScreenButton" as CFString, "Full Screen"),
            (kAXZoomButtonAttribute as CFString, "Zoom Window")
        ]
        for (attr, fallbackLabel) in chromeAttrs {
            var obj: CFTypeRef?
            guard AXUIElementCopyAttributeValue(target.windowElement, attr, &obj) == .success,
                  let raw = obj,
                  CFGetTypeID(raw) == AXUIElementGetTypeID()
            else {
                continue
            }
            let el = (raw as! AXUIElement)
            guard let rect = copyRect(el), rect.width >= 4, rect.height >= 4 else { continue }
            let role = copyStringAttr(el, kAXRoleAttribute as CFString) ?? "AXButton"
            let subrole = copyStringAttr(el, kAXSubroleAttribute as CFString)
            let extracted = primaryLabel(for: el, secure: false, subrole: subrole)
            let label = extracted.isEmpty ? fallbackLabel : extracted
            let enabled = copyBoolAttr(el, kAXEnabledAttribute as CFString) ?? true
            let actions = copyActionNames(el)
            let supportsPress = actions.contains(kAXPressAction as String)
            let ctrl = AXControl(
                role: role,
                label: label,
                value: nil,
                bounds: rect,
                enabled: enabled,
                supportsPress: supportsPress,
                secure: false,
                element: el
            )
            appendUniqueControl(ctrl, into: &results)
        }
    }

    private static func appendUniqueControl(_ candidate: AXControl, into results: inout [AXControl]) {
        let normLabel = TargetMatcher.normalize(candidate.label)
        let candidateSpecific = clickableRoles.contains(candidate.role)
        for idx in results.indices {
            let existing = results[idx]
            let samePos = abs(existing.center.x - candidate.center.x) <= 6
                && abs(existing.center.y - candidate.center.y) <= 6
                && abs(existing.bounds.width - candidate.bounds.width) <= 14
                && abs(existing.bounds.height - candidate.bounds.height) <= 14
            if samePos && TargetMatcher.normalize(existing.label) == normLabel {
                let existingSpecific = clickableRoles.contains(existing.role)
                if candidateSpecific && !existingSpecific {
                    results[idx] = candidate
                }
                return
            }
        }
        results.append(candidate)
    }

    /// Capture a full structured Accessibility snapshot for pre/post diffing.
    static func snapshotWindow(
        in target: TargetAppWindow,
        maxNodes: Int = 4000,
        maxDurationMs: Int = 320
    ) -> GhostAxSnapshotPayload {
        let controls = listControls(in: target, maxNodes: maxNodes, maxDurationMs: maxDurationMs)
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

    private static func copyChildren(_ el: AXUIElement, role: String = "") -> [AXUIElement] {
        var value: CFTypeRef?
        if visibleChildrenPreferredRoles.contains(role),
           AXUIElementCopyAttributeValue(el, kAXVisibleChildrenAttribute as CFString, &value) == .success,
           let list = value as? [AXUIElement], !list.isEmpty
        {
            return list
        }
        value = nil
        if AXUIElementCopyAttributeValue(el, kAXChildrenAttribute as CFString, &value) == .success,
           let list = value as? [AXUIElement]
        {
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

    private static func primaryLabel(
        for el: AXUIElement,
        secure: Bool,
        subrole: String? = nil
    ) -> String {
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
        if !secure {
            var titleElObj: CFTypeRef?
            if AXUIElementCopyAttributeValue(el, kAXTitleUIElementAttribute as CFString, &titleElObj) == .success,
               let raw = titleElObj,
               CFGetTypeID(raw) == AXUIElementGetTypeID()
            {
                let titleEl = (raw as! AXUIElement)
                for attr in [kAXTitleAttribute as CFString, kAXValueAttribute as CFString, kAXDescriptionAttribute as CFString] {
                    if let s = copyStringAttr(titleEl, attr), s.count <= 120 {
                        return s
                    }
                }
            }

            let resolvedSubrole = subrole ?? copyStringAttr(el, kAXSubroleAttribute as CFString)
            if let friendly = friendlySubroleLabel(resolvedSubrole) {
                return friendly
            }

            let childText = collectDescendantText(from: el, maxDepth: 4, maxNodes: 16)
            if !childText.isEmpty {
                return childText
            }
        }
        return ""
    }

    /// Harvest visible text from immediate descendant spans/static-text nodes (fixes React/Electron
    /// `<button><span>Projects</span></button>` where the outer button has an empty `AXTitle`).
    private static func collectDescendantText(
        from root: AXUIElement,
        maxDepth: Int,
        maxNodes: Int
    ) -> String {
        var parts: [String] = []
        var queue: [(AXUIElement, Int)] = copyChildren(root).map { ($0, 1) }
        var head = 0
        var visited = 0

        while head < queue.count && visited < maxNodes {
            let (node, depth) = queue[head]
            head += 1
            visited += 1

            let role = copyStringAttr(node, kAXRoleAttribute as CFString) ?? ""
            if TargetMatcher.isForbiddenRole(role) {
                continue
            }

            let textCandidate =
                copyStringAttr(node, kAXTitleAttribute as CFString)
                ?? copyStringAttr(node, kAXValueAttribute as CFString)
                ?? copyStringAttr(node, kAXDescriptionAttribute as CFString)

            if let t = textCandidate, !t.isEmpty, t.count <= 80 {
                if parts.last != t {
                    parts.append(t)
                }
                if parts.count >= 3 {
                    break
                }
            }

            if depth < maxDepth {
                for child in copyChildren(node) {
                    queue.append((child, depth + 1))
                }
            }
        }

        let joined = parts.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        if joined.count > 120 {
            return String(joined.prefix(120))
        }
        return joined
    }
}
