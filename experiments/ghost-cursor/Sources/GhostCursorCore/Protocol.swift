import CoreGraphics
import Foundation

/// Structured abort reasons reported when a Ghost Cursor preview or action is cancelled.
public enum GhostAbortReason: String, Codable, Sendable, Equatable {
    case escPressed = "esc_pressed"
    case keyPressed = "key_pressed"
    case userClicked = "user_clicked"
    case userScrolled = "user_scrolled"
    case mouseMoved = "mouse_moved"
    case explicitAbort = "explicit_abort"
    case targetDrifted = "target_drifted"

    public var humanLabel: String {
        switch self {
        case .escPressed: return "Esc pressed"
        case .keyPressed: return "Key pressed"
        case .userClicked: return "User clicked"
        case .userScrolled: return "User scrolled"
        case .mouseMoved: return "Mouse moved"
        case .explicitAbort: return "Aborted"
        case .targetDrifted: return "Target moved"
        }
    }
}

/// Outcome of a bidirectional sidecar request.
public enum GhostActionOutcome: String, Codable, Sendable, Equatable {
    case ok = "ok"
    case previewed = "previewed"
    case previewOnly = "preview_only"
    case executed = "executed"
    case humanAbort = "human_abort"
    case aborted = "aborted"
    case hidden = "hidden"
    case blockedRisky = "blocked_risky"
    case blockedForbidden = "blocked_forbidden"
    case targetMissing = "target_missing"
    case ambiguousTarget = "ambiguous_target"
    case targetDrifted = "target_drifted"
    case axError = "ax_error"
    case invalidRequest = "invalid_request"
}

/// Quartz top-left logical screen rectangle serialized in NDJSON payloads.
public struct GhostRectPayload: Codable, Sendable, Equatable {
    public let x: Double
    public let y: Double
    public let width: Double
    public let height: Double

    public init(x: Double, y: Double, width: Double, height: Double) {
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    }

    public init(_ rect: CGRect) {
        self.x = Double(rect.origin.x)
        self.y = Double(rect.origin.y)
        self.width = Double(rect.size.width)
        self.height = Double(rect.size.height)
    }

    public var cgRect: CGRect {
        CGRect(x: x, y: y, width: width, height: height)
    }
}

/// Serialized Accessibility control snapshot.
public struct GhostAxControlPayload: Codable, Sendable, Equatable {
    public let id: String
    public let role: String
    public let label: String
    public let value: String?
    public let bounds: GhostRectPayload
    public let enabled: Bool
    public let supportsPress: Bool
    public let risky: Bool
    public let secure: Bool

    public init(
        id: String,
        role: String,
        label: String,
        value: String?,
        bounds: GhostRectPayload,
        enabled: Bool,
        supportsPress: Bool,
        risky: Bool,
        secure: Bool
    ) {
        self.id = id
        self.role = role
        self.label = label
        self.value = value
        self.bounds = bounds
        self.enabled = enabled
        self.supportsPress = supportsPress
        self.risky = risky
        self.secure = secure
    }
}

/// Serialized Accessibility window metadata for multi-window / duplicate-app disambiguation.
public struct GhostAxWindowPayload: Codable, Sendable, Equatable {
    public let windowId: UInt32
    public let pid: Int32
    public let appName: String
    public let windowTitle: String
    public let bounds: GhostRectPayload
    public let displayIndex: Int
    public let isFocused: Bool
    public let isMinimized: Bool

    public init(
        windowId: UInt32,
        pid: Int32,
        appName: String,
        windowTitle: String,
        bounds: GhostRectPayload,
        displayIndex: Int,
        isFocused: Bool,
        isMinimized: Bool
    ) {
        self.windowId = windowId
        self.pid = pid
        self.appName = appName
        self.windowTitle = windowTitle
        self.bounds = bounds
        self.displayIndex = displayIndex
        self.isFocused = isFocused
        self.isMinimized = isMinimized
    }
}

/// Filter criteria for resolving a single target window among enumerated windows.
public struct WindowSelectionCriteria: Sendable, Equatable {
    public let appName: String?
    public let windowId: UInt32?
    public let windowTitle: String?
    public let pid: Int32?
    public let windowIndex: Int?

    public init(
        appName: String? = nil,
        windowId: UInt32? = nil,
        windowTitle: String? = nil,
        pid: Int32? = nil,
        windowIndex: Int? = nil
    ) {
        self.appName = appName
        self.windowId = windowId
        self.windowTitle = windowTitle
        self.pid = pid
        self.windowIndex = windowIndex
    }
}

/// Result of resolving a window against `WindowSelectionCriteria`.
public enum WindowSelectionResult: Equatable, Sendable {
    case selected(GhostAxWindowPayload, siblings: [GhostAxWindowPayload])
    case ambiguous([GhostAxWindowPayload])
    case notFound
}

/// Pure, deterministic window selector supporting duplicate app names and multi-window apps.
public enum WindowSelector {
    public static func filter(
        windows: [GhostAxWindowPayload],
        criteria: WindowSelectionCriteria
    ) -> [GhostAxWindowPayload] {
        if let wid = criteria.windowId, wid != 0 {
            return windows.filter { $0.windowId == wid }
        }

        var candidates = windows

        if let pid = criteria.pid {
            candidates = candidates.filter { $0.pid == pid }
        }

        if let rawApp = criteria.appName?.trimmingCharacters(in: .whitespacesAndNewlines),
           !rawApp.isEmpty
        {
            let needle = rawApp.lowercased()
            let exact = candidates.filter { $0.appName.lowercased() == needle }
            if !exact.isEmpty {
                candidates = exact
            } else {
                candidates = candidates.filter { $0.appName.lowercased().contains(needle) }
            }
        }

        if let rawTitle = criteria.windowTitle?.trimmingCharacters(in: .whitespacesAndNewlines),
           !rawTitle.isEmpty
        {
            let needle = rawTitle.lowercased()
            let exact = candidates.filter { $0.windowTitle.lowercased() == needle }
            if !exact.isEmpty {
                candidates = exact
            } else {
                candidates = candidates.filter { $0.windowTitle.lowercased().contains(needle) }
            }
        }

        // Preserve input order (front-to-back z-order), promoting focused and non-minimized windows.
        return candidates.enumerated().sorted { a, b in
            if a.element.isFocused != b.element.isFocused {
                return a.element.isFocused && !b.element.isFocused
            }
            if a.element.isMinimized != b.element.isMinimized {
                return !a.element.isMinimized && b.element.isMinimized
            }
            return a.offset < b.offset
        }.map(\.element)
    }

    public static func select(
        from windows: [GhostAxWindowPayload],
        criteria: WindowSelectionCriteria,
        strictDisambiguation: Bool
    ) -> WindowSelectionResult {
        let matched = filter(windows: windows, criteria: criteria)
        guard !matched.isEmpty else { return .notFound }

        if let idx = criteria.windowIndex {
            guard idx >= 1 && idx <= matched.count else { return .notFound }
            return .selected(matched[idx - 1], siblings: matched)
        }

        if matched.count == 1 {
            return .selected(matched[0], siblings: matched)
        }

        if !strictDisambiguation {
            return .selected(matched[0], siblings: matched)
        }

        let hasExplicitTitle = !(criteria.windowTitle?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        if hasExplicitTitle {
            return .ambiguous(matched)
        }

        let focusedMatches = matched.filter { $0.isFocused && !$0.isMinimized }
        if focusedMatches.count == 1 {
            return .selected(focusedMatches[0], siblings: matched)
        }

        return .ambiguous(matched)
    }
}

/// Serialized Accessibility window snapshot.
public struct GhostAxSnapshotPayload: Codable, Sendable, Equatable {
    public let windowId: UInt32?
    public let pid: Int32
    public let appName: String
    public let windowTitle: String
    public let windowBounds: GhostRectPayload
    public let focusedControl: GhostAxControlPayload?
    public let controls: [GhostAxControlPayload]
    public let capturedAtMs: UInt64

    public init(
        windowId: UInt32? = nil,
        pid: Int32,
        appName: String,
        windowTitle: String,
        windowBounds: GhostRectPayload,
        focusedControl: GhostAxControlPayload?,
        controls: [GhostAxControlPayload],
        capturedAtMs: UInt64
    ) {
        self.windowId = windowId
        self.pid = pid
        self.appName = appName
        self.windowTitle = windowTitle
        self.windowBounds = windowBounds
        self.focusedControl = focusedControl
        self.controls = controls
        self.capturedAtMs = capturedAtMs
    }
}

/// Execution timing breakdown returned by sidecar responses.
public struct GhostExecutionTiming: Codable, Sendable, Equatable {
    public let elapsedMs: UInt64
    public let glideMs: UInt64
    public let anticipationMs: UInt64

    public init(elapsedMs: UInt64, glideMs: UInt64 = 0, anticipationMs: UInt64 = 0) {
        self.elapsedMs = elapsedMs
        self.glideMs = glideMs
        self.anticipationMs = anticipationMs
    }
}

/// Incoming NDJSON sidecar request (supports both new RPC commands and legacy overlay commands).
public struct SidecarRequest: Codable, Sendable {
    public let id: String?
    public let cmd: String
    public let appName: String?
    public let windowId: UInt32?
    public let windowTitle: String?
    public let pid: Int32?
    public let target: String?
    public let controlId: String?
    public let intent: String?
    public let maxNodes: Int?
    public let durationMs: Int?
    public let anticipationMs: Int?
    public let holdMs: Int?
    public let ttlSeconds: Double?
    public let tone: String?
    public let previewOnly: Bool?
    public let allowRisky: Bool?
    public let allowCgFallback: Bool?
    public let showBorder: Bool?
    public let keepVisible: Bool?
    public let reason: String?

    // Legacy direct overlay coordinates (`move` / `highlight` / `border` / `pulse`)
    public let x: Double?
    public let y: Double?
    public let w: Double?
    public let h: Double?
    public let label: String?
    public let dashed: Bool?
    public let pulsing: Bool?
}

/// Outgoing NDJSON sidecar response.
public struct SidecarResponse: Codable, Sendable {
    public let id: String
    public let cmd: String
    public let ok: Bool
    public let outcome: GhostActionOutcome
    public let abortReason: GhostAbortReason?
    public let error: String?
    public let dispatchMethod: String?
    public let timing: GhostExecutionTiming
    public let window: GhostAxWindowPayload?
    public let windows: [GhostAxWindowPayload]?
    public let snapshot: GhostAxSnapshotPayload?
    public let controls: [GhostAxControlPayload]?
    public let control: GhostAxControlPayload?

    public init(
        id: String,
        cmd: String,
        ok: Bool,
        outcome: GhostActionOutcome,
        abortReason: GhostAbortReason? = nil,
        error: String? = nil,
        dispatchMethod: String? = nil,
        timing: GhostExecutionTiming,
        window: GhostAxWindowPayload? = nil,
        windows: [GhostAxWindowPayload]? = nil,
        snapshot: GhostAxSnapshotPayload? = nil,
        controls: [GhostAxControlPayload]? = nil,
        control: GhostAxControlPayload? = nil
    ) {
        self.id = id
        self.cmd = cmd
        self.ok = ok
        self.outcome = outcome
        self.abortReason = abortReason
        self.error = error
        self.dispatchMethod = dispatchMethod
        self.timing = timing
        self.window = window
        self.windows = windows
        self.snapshot = snapshot
        self.controls = controls
        self.control = control
    }
}

/// Subset of Bugle's `settings.json` (`ghostCursor` section) read by the standalone CLI/sidecar.
public struct BugleGhostCursorSettings: Codable, Sendable, Equatable {
    public let enabled: Bool?
    public let pacing: String?
    public let previewOnly: Bool?
    public let allowlistOnly: Bool?
    public let allowedApps: [String]?

    public init(
        enabled: Bool? = nil,
        pacing: String? = nil,
        previewOnly: Bool? = nil,
        allowlistOnly: Bool? = nil,
        allowedApps: [String]? = nil
    ) {
        self.enabled = enabled
        self.pacing = pacing
        self.previewOnly = previewOnly
        self.allowlistOnly = allowlistOnly
        self.allowedApps = allowedApps
    }
}

private struct BugleSettingsEnvelope: Codable {
    let ghostCursor: BugleGhostCursorSettings?
}

public enum BugleSettingsLoader {
    public static func defaultSettingsURL() -> URL? {
        if let envPath = ProcessInfo.processInfo.environment["BUGLE_SETTINGS_PATH"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !envPath.isEmpty
        {
            return URL(fileURLWithPath: envPath)
        }
        guard let appSupport = FileManager.default.urls(
            for: .applicationSupportDirectory,
            in: .userDomainMask
        ).first else {
            return nil
        }
        let primary = appSupport.appendingPathComponent("bugle/settings.json")
        if FileManager.default.fileExists(atPath: primary.path) {
            return primary
        }
        let legacy = appSupport.appendingPathComponent("computer-hud/settings.json")
        if FileManager.default.fileExists(atPath: legacy.path) {
            return legacy
        }
        return primary
    }

    public static func loadGhostCursorSettings(
        from url: URL? = defaultSettingsURL()
    ) -> BugleGhostCursorSettings? {
        guard let url,
              let data = try? Data(contentsOf: url),
              let envelope = try? JSONDecoder().decode(BugleSettingsEnvelope.self, from: data)
        else {
            return nil
        }
        return envelope.ghostCursor
    }
}

/// Stable deterministic fingerprint for an AX control relative to its window bounds.
public enum ControlFingerprint {
    public static func make(
        role: String,
        label: String,
        bounds: CGRect,
        windowBounds: CGRect
    ) -> String {
        let normLabel = TargetMatcher.normalize(label)
        let relX = Int(((bounds.origin.x - windowBounds.origin.x) / 8.0).rounded()) * 8
        let relY = Int(((bounds.origin.y - windowBounds.origin.y) / 8.0).rounded()) * 8
        return "\(role)|\(normLabel)|\(relX),\(relY)"
    }
}
