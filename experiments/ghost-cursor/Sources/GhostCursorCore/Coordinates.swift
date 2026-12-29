import CoreGraphics
import Foundation

/// Visual tone for ghost cursor / highlight overlays.
public enum GhostTone: String, Codable, Sendable {
    case emerald  // Active safe execution
    case amber    // Dry-run preview / risky confirmation
    case sky      // Observing / moving
    case rose     // Aborted / error
}

/// Pure multi-monitor coordinate helpers converting between:
/// - **Quartz / AX / CGEvent space**: top-left origin `(0, 0)` on the primary display,
///   `+y` downward (secondary displays above/left can have negative `y` or `x`).
/// - **AppKit `NSWindow` space**: bottom-left origin `(0, 0)` on the primary display,
///   `+y` upward (`appKitY = primaryDisplayHeight - quartzY - rectHeight`).
public enum ScreenCoordinates {
    /// Convert a Quartz top-left rect `(x, y, width, height)` to AppKit bottom-left coordinates.
    public static func quartzRectToAppKit(
        _ rect: CGRect,
        primaryDisplayHeight: CGFloat
    ) -> CGRect {
        let appKitY = primaryDisplayHeight - rect.origin.y - rect.size.height
        return CGRect(
            x: rect.origin.x,
            y: appKitY,
            width: rect.size.width,
            height: rect.size.height
        )
    }

    /// Convert a Quartz top-left point `(x, y)` to AppKit bottom-left coordinates.
    public static func quartzPointToAppKit(
        _ point: CGPoint,
        primaryDisplayHeight: CGFloat
    ) -> CGPoint {
        CGPoint(x: point.x, y: primaryDisplayHeight - point.y)
    }

    /// Compute the AppKit window frame for a cursor panel whose pointer hotspot sits at
    /// `(hotspotOffsetX, hotspotOffsetY)` measured from the panel's **top-left** corner.
    public static func cursorPanelFrameAppKit(
        quartzPoint: CGPoint,
        panelSize: CGSize,
        hotspotFromTopLeft: CGPoint,
        primaryDisplayHeight: CGFloat
    ) -> CGRect {
        let quartzRect = CGRect(
            x: quartzPoint.x - hotspotFromTopLeft.x,
            y: quartzPoint.y - hotspotFromTopLeft.y,
            width: panelSize.width,
            height: panelSize.height
        )
        return quartzRectToAppKit(quartzRect, primaryDisplayHeight: primaryDisplayHeight)
    }

    /// Returns the 1-based display index containing the largest area of `quartzRect`.
    public static func displayIndex(
        forQuartzRect quartzRect: CGRect,
        screenFramesAppKit: [CGRect],
        primaryDisplayHeight: CGFloat
    ) -> Int {
        guard !screenFramesAppKit.isEmpty else { return 1 }
        let appKitRect = quartzRectToAppKit(quartzRect, primaryDisplayHeight: primaryDisplayHeight)
        var bestIndex = 1
        var bestArea: CGFloat = -1
        for (idx, frame) in screenFramesAppKit.enumerated() {
            let intersection = frame.intersection(appKitRect)
            if !intersection.isNull {
                let area = intersection.width * intersection.height
                if area > bestArea {
                    bestArea = area
                    bestIndex = idx + 1
                }
            }
        }
        if bestArea > 0 {
            return bestIndex
        }
        let center = CGPoint(x: appKitRect.midX, y: appKitRect.midY)
        if let hit = screenFramesAppKit.firstIndex(where: { $0.contains(center) }) {
            return hit + 1
        }
        return 1
    }
}

/// Conservative label matching & risky-control classification shared by CLI and tests.
public enum TargetMatcher {
    public static func normalize(_ raw: String) -> String {
        var out = ""
        out.reserveCapacity(raw.count)
        var prevSpace = true
        for scalar in raw.unicodeScalars {
            if CharacterSet.alphanumerics.contains(scalar)
                || scalar == "#" || scalar == "+" || scalar == "." || scalar == "_" || scalar == "-"
            {
                out.append(String(scalar).lowercased())
                prevSpace = false
            } else if !prevSpace {
                out.append(" ")
                prevSpace = true
            }
        }
        return out.trimmingCharacters(in: .whitespaces)
    }

    /// Returns a normalized match score in `0.0 ... 1.0`.
    public static func score(query rawQuery: String, candidate rawCandidate: String) -> Double {
        let q = normalize(rawQuery)
        let c = normalize(rawCandidate)
        if q.isEmpty || c.isEmpty { return 0.0 }
        if q == c { return 1.0 }
        if c.hasPrefix(q + " ") {
            let ratio = min(1.0, Double(q.count) / Double(c.count))
            return 0.86 + 0.08 * ratio
        }
        if c.hasSuffix(" " + q) || c.contains(" " + q + " ") {
            let ratio = min(1.0, Double(q.count) / Double(c.count))
            return 0.82 + 0.08 * ratio
        }
        let qTokens = q.split(separator: " ").map(String.init)
        let cTokens = c.split(separator: " ").map(String.init)
        if !qTokens.isEmpty && !cTokens.isEmpty {
            var exact = 0
            var prefix = 0
            for qt in qTokens {
                if cTokens.contains(qt) {
                    exact += 1
                } else if qt.count >= 3 && cTokens.contains(where: { $0.hasPrefix(qt) }) {
                    prefix += 1
                }
            }
            if exact == qTokens.count {
                let density = min(1.0, Double(qTokens.count) / Double(cTokens.count))
                return 0.80 + 0.10 * density
            }
            if exact + prefix == qTokens.count {
                let density = min(1.0, Double(qTokens.count) / Double(cTokens.count))
                return 0.74 + 0.08 * density
            }
        }
        if q.count >= 4 && c.contains(q) {
            let ratio = min(1.0, Double(q.count) / Double(c.count))
            return 0.68 + 0.14 * ratio
        }
        return 0.0
    }

    private static let riskyTokens: Set<String> = [
        "delete", "remove", "destroy", "drop", "reset", "erase", "wipe", "clear",
        "format", "kill", "terminate", "quit", "shutdown", "restart", "logout",
        "send", "submit", "publish", "deploy", "merge", "pay", "buy", "purchase",
        "confirm", "approve", "archive", "unsubscribe", "revoke", "force",
        "discard", "uninstall"
    ]

    private static let riskyPhrases: [String] = [
        "sign out", "log out", "close window", "shut down", "empty trash"
    ]

    /// True if clicking this label could have destructive or external side effects.
    public static func isRiskyLabel(_ label: String) -> Bool {
        let norm = normalize(label)
        if norm.isEmpty { return false }
        let tokens = norm.split(separator: " ").map(String.init)
        if tokens.contains(where: { riskyTokens.contains($0) }) {
            return true
        }
        return riskyPhrases.contains(where: { norm.contains($0) })
    }

    private static let forbiddenApps: Set<String> = [
        "system settings",
        "system preferences",
        "keychain access",
        "securityagent",
        "coreservicesuiagent",
        "localauthenticationuiagent",
        "1password",
        "bitwarden",
        "dashlane",
        "keepassxc",
        "lastpass",
        "passwords"
    ]

    /// True if the AX role is a hard-blocked sensitive input (e.g. password field).
    public static func isForbiddenRole(_ role: String) -> Bool {
        role == "AXSecureTextField"
    }

    /// True if the application is a non-overridable system security or credential surface.
    public static func isForbiddenApp(_ appName: String) -> Bool {
        let norm = normalize(appName)
        if norm.isEmpty { return false }
        if forbiddenApps.contains(norm) {
            return true
        }
        return norm.contains("keychain")
            || norm.contains("securityagent")
            || norm.contains("1password")
            || norm.contains("system settings")
            || norm.contains("system preferences")
    }
}
