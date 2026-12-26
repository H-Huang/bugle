import AppKit
import CoreGraphics
import Foundation
import GhostCursorCore
import QuartzCore

private func toneColor(_ tone: GhostTone) -> NSColor {
    switch tone {
    case .emerald:
        return NSColor(calibratedRed: 0.16, green: 0.85, blue: 0.58, alpha: 1.0)
    case .amber:
        return NSColor(calibratedRed: 0.98, green: 0.72, blue: 0.18, alpha: 1.0)
    case .sky:
        return NSColor(calibratedRed: 0.28, green: 0.72, blue: 0.98, alpha: 1.0)
    case .rose:
        return NSColor(calibratedRed: 0.96, green: 0.34, blue: 0.45, alpha: 1.0)
    }
}

private func makeOverlayPanel(frame: CGRect) -> NSPanel {
    let panel = NSPanel(
        contentRect: frame,
        styleMask: [.borderless, .nonactivatingPanel],
        backing: .buffered,
        defer: false
    )
    panel.isOpaque = false
    panel.backgroundColor = .clear
    panel.hasShadow = false
    panel.ignoresMouseEvents = true
    panel.hidesOnDeactivate = false
    panel.canHide = false
    panel.level = .popUpMenu
    panel.collectionBehavior = [
        .canJoinAllSpaces,
        .fullScreenAuxiliary,
        .transient
    ]
    // Critical: exclude ghost cursor & highlight overlays from ScreenCaptureKit / VLM
    // screenshots and screen sharing (matches Computer HUD's NSWindowSharingNone stealth).
    panel.sharingType = .none
    return panel
}

// MARK: - Ghost Cursor View (Vector Pointer + Status Pill)

private final class GhostCursorView: NSView {
    private let pointerLayer = CAShapeLayer()
    private let dotLayer = CAShapeLayer()
    private let pillBg = NSVisualEffectView()
    private let pillBorderLayer = CAShapeLayer()
    private let labelField = NSTextField(labelWithString: "")

    /// Hotspot of the vector cursor tip measured from the **top-left** of this view.
    static let hotspotFromTopLeft = CGPoint(x: 6, y: 6)

    override var isFlipped: Bool { true }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.backgroundColor = NSColor.clear.cgColor

        // Vector arrow pointer tip at (6, 6) in flipped coordinates (top-left origin)
        let arrow = CGMutablePath()
        arrow.move(to: CGPoint(x: 6, y: 6))
        arrow.addLine(to: CGPoint(x: 6, y: 27))
        arrow.addLine(to: CGPoint(x: 12.2, y: 21.8))
        arrow.addLine(to: CGPoint(x: 16.5, y: 30.0))
        arrow.addLine(to: CGPoint(x: 19.6, y: 28.4))
        arrow.addLine(to: CGPoint(x: 15.3, y: 20.4))
        arrow.addLine(to: CGPoint(x: 22.8, y: 20.4))
        arrow.closeSubpath()

        pointerLayer.path = arrow
        pointerLayer.lineWidth = 1.6
        pointerLayer.strokeColor = NSColor.white.withAlphaComponent(0.95).cgColor
        pointerLayer.shadowColor = NSColor.black.cgColor
        pointerLayer.shadowOpacity = 0.45
        pointerLayer.shadowRadius = 4
        pointerLayer.shadowOffset = CGSize(width: 0, height: -1)
        layer?.addSublayer(pointerLayer)

        // Status pill positioned cleanly beside the cursor tail
        pillBg.wantsLayer = true
        pillBg.material = .hudWindow
        pillBg.blendingMode = .withinWindow
        pillBg.state = .active
        pillBg.layer?.cornerRadius = 11
        pillBg.layer?.masksToBounds = true
        pillBg.layer?.backgroundColor = NSColor(calibratedRed: 0.06, green: 0.09, blue: 0.14, alpha: 0.88).cgColor
        pillBg.layer?.borderWidth = 1.1
        addSubview(pillBg)

        dotLayer.path = CGPath(ellipseIn: CGRect(x: 0, y: 0, width: 6, height: 6), transform: nil)
        pillBg.layer?.addSublayer(dotLayer)

        labelField.font = NSFont.systemFont(ofSize: 11.5, weight: .semibold)
        labelField.textColor = NSColor.white.withAlphaComponent(0.96)
        labelField.lineBreakMode = .byTruncatingTail
        labelField.maximumNumberOfLines = 1
        pillBg.addSubview(labelField)

        apply(label: "", tone: .emerald)
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) not implemented")
    }

    func apply(label: String, tone: GhostTone) {
        let color = toneColor(tone)
        pointerLayer.fillColor = color.cgColor
        dotLayer.fillColor = color.cgColor
        pillBg.layer?.borderColor = color.withAlphaComponent(0.55).cgColor

        let trimmed = label.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            pillBg.isHidden = true
            return
        }
        pillBg.isHidden = false
        labelField.stringValue = trimmed
        labelField.sizeToFit()

        let textWidth = min(220, ceil(labelField.frame.width))
        let pillWidth = textWidth + 28
        let pillHeight: CGFloat = 24
        pillBg.frame = CGRect(x: 24, y: 18, width: pillWidth, height: pillHeight)
        dotLayer.frame = CGRect(x: 9, y: (pillHeight - 6) / 2, width: 6, height: 6)
        labelField.frame = CGRect(x: 20, y: 4, width: textWidth, height: 16)
    }
}

// MARK: - Highlight Box View (Glowing Target Outline or Window Perimeter Glow)

private final class HighlightBoxView: NSView {
    private let strokeLayer = CAShapeLayer()
    private let inset: CGFloat

    init(frame frameRect: NSRect, inset: CGFloat, cornerRadius: CGFloat, lineWidth: CGFloat) {
        self.inset = inset
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.backgroundColor = NSColor.clear.cgColor

        strokeLayer.fillColor = NSColor.clear.cgColor
        strokeLayer.lineWidth = lineWidth
        strokeLayer.shadowOpacity = 0.75
        strokeLayer.shadowRadius = 7
        strokeLayer.shadowOffset = .zero
        layer?.addSublayer(strokeLayer)
        updatePath(cornerRadius: cornerRadius)
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) not implemented")
    }

    func updatePath(cornerRadius: CGFloat) {
        let r = bounds.insetBy(dx: inset, dy: inset)
        strokeLayer.frame = bounds
        strokeLayer.path = CGPath(roundedRect: r, cornerWidth: cornerRadius, cornerHeight: cornerRadius, transform: nil)
    }

    func apply(tone: GhostTone, dashed: Bool, pulsing: Bool, fillAlpha: CGFloat = 0.10) {
        let color = toneColor(tone)
        strokeLayer.strokeColor = color.withAlphaComponent(0.92).cgColor
        strokeLayer.fillColor = color.withAlphaComponent(fillAlpha).cgColor
        strokeLayer.shadowColor = color.cgColor
        strokeLayer.lineDashPattern = dashed ? [6, 4] : nil
        strokeLayer.removeAnimation(forKey: "ghostPulse")

        if pulsing {
            let anim = CABasicAnimation(keyPath: "opacity")
            anim.fromValue = 1.0
            anim.toValue = 0.42
            anim.duration = 0.85
            anim.autoreverses = true
            anim.repeatCount = .infinity
            anim.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            strokeLayer.add(anim, forKey: "ghostPulse")
        }
    }
}

// MARK: - Click Ripple View

private final class ClickRippleView: NSView {
    private let ringLayer = CAShapeLayer()

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.backgroundColor = NSColor.clear.cgColor
        ringLayer.fillColor = NSColor.clear.cgColor
        ringLayer.lineWidth = 2.5
        layer?.addSublayer(ringLayer)
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) not implemented")
    }

    func trigger(tone: GhostTone) {
        let color = toneColor(tone)
        let center = CGPoint(x: bounds.midX, y: bounds.midY)
        let startRect = CGRect(x: center.x - 4, y: center.y - 4, width: 8, height: 8)
        let endRect = bounds.insetBy(dx: 4, dy: 4)

        ringLayer.strokeColor = color.cgColor
        ringLayer.fillColor = color.withAlphaComponent(0.22).cgColor
        ringLayer.path = CGPath(ellipseIn: endRect, transform: nil)

        let pathAnim = CABasicAnimation(keyPath: "path")
        pathAnim.fromValue = CGPath(ellipseIn: startRect, transform: nil)
        pathAnim.toValue = CGPath(ellipseIn: endRect, transform: nil)

        let fadeAnim = CABasicAnimation(keyPath: "opacity")
        fadeAnim.fromValue = 0.95
        fadeAnim.toValue = 0.0

        let group = CAAnimationGroup()
        group.animations = [pathAnim, fadeAnim]
        group.duration = 0.42
        group.timingFunction = CAMediaTimingFunction(name: .easeOut)
        group.fillMode = .forwards
        group.isRemovedOnCompletion = false
        ringLayer.add(group, forKey: "ripple")
    }
}

// MARK: - Overlay Controller (Main Thread, Guaranteed TTL Cleanup)

final class OverlayController {
    private let cursorPanel: NSPanel
    private let cursorView: GhostCursorView
    private var highlightPanel: NSPanel?
    private var borderPanel: NSPanel?
    private var ripplePanel: NSPanel?

    private var autoHideWorkItem: DispatchWorkItem?
    private let cursorPanelSize = CGSize(width: 280, height: 56)

    init() {
        let initialFrame = CGRect(origin: CGPoint(x: -500, y: -500), size: cursorPanelSize)
        self.cursorPanel = makeOverlayPanel(frame: initialFrame)
        self.cursorView = GhostCursorView(frame: CGRect(origin: .zero, size: cursorPanelSize))
        self.cursorPanel.contentView = cursorView
    }

    deinit {
        hideAll()
    }

    private func primaryDisplayHeight() -> CGFloat {
        // Primary display (origin 0,0 in both AppKit and Quartz) defines the Y-flip baseline.
        if let primary = NSScreen.screens.first(where: { $0.frame.origin == .zero }) {
            return primary.frame.height
        }
        return NSScreen.main?.frame.height ?? 900
    }

    private func scheduleAutoHide(ttlSeconds: Double) {
        autoHideWorkItem?.cancel()
        guard ttlSeconds > 0 else { return }
        let work = DispatchWorkItem { [weak self] in
            self?.hideAll()
        }
        autoHideWorkItem = work
        DispatchQueue.main.asyncAfter(deadline: .now() + ttlSeconds, execute: work)
    }

    /// Glide the ghost cursor smoothly to a Quartz top-left point `(x, y)` without touching
    /// the real system mouse pointer.
    func moveCursor(
        to quartzPoint: CGPoint,
        label: String,
        tone: GhostTone,
        durationMs: Int = 220,
        ttlSeconds: Double = 6.0
    ) {
        let targetFrame = ScreenCoordinates.cursorPanelFrameAppKit(
            quartzPoint: quartzPoint,
            panelSize: cursorPanelSize,
            hotspotFromTopLeft: GhostCursorView.hotspotFromTopLeft,
            primaryDisplayHeight: primaryDisplayHeight()
        )
        cursorView.apply(label: label, tone: tone)

        let wasVisible = cursorPanel.isVisible
        if !wasVisible {
            // Start slightly offset so first appearance glides in cleanly instead of teleporting.
            var startFrame = targetFrame
            startFrame.origin.x -= 28
            startFrame.origin.y += 18
            cursorPanel.setFrame(startFrame, display: false)
            cursorPanel.alphaValue = 0.0
            cursorPanel.orderFrontRegardless()
        }

        let dur = max(0.0, Double(durationMs) / 1000.0)
        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = dur
            ctx.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            cursorPanel.animator().setFrame(targetFrame, display: true)
            cursorPanel.animator().alphaValue = 1.0
        }

        scheduleAutoHide(ttlSeconds: ttlSeconds)
    }

    /// Draw a glowing target outline around a Quartz rect (e.g. an AX button's bounds).
    func highlightTarget(
        quartzRect: CGRect,
        tone: GhostTone,
        dashed: Bool = false,
        pulsing: Bool = true,
        ttlSeconds: Double = 6.0
    ) {
        let padded = quartzRect.insetBy(dx: -8, dy: -8)
        let appKitFrame = ScreenCoordinates.quartzRectToAppKit(
            padded,
            primaryDisplayHeight: primaryDisplayHeight()
        )

        highlightPanel?.orderOut(nil)
        let panel = makeOverlayPanel(frame: appKitFrame)
        let view = HighlightBoxView(
            frame: CGRect(origin: .zero, size: appKitFrame.size),
            inset: 5,
            cornerRadius: 8,
            lineWidth: 2.2
        )
        view.apply(tone: tone, dashed: dashed, pulsing: pulsing, fillAlpha: 0.12)
        panel.contentView = view
        panel.orderFrontRegardless()
        highlightPanel = panel

        scheduleAutoHide(ttlSeconds: ttlSeconds)
    }

    /// Draw a subtle pulsing perimeter glow around the target app window (Claude/Codex-inspired)
    /// strictly while an action is active.
    func showWindowBorder(
        quartzWindowRect: CGRect,
        tone: GhostTone,
        ttlSeconds: Double = 6.0
    ) {
        guard quartzWindowRect.width > 40, quartzWindowRect.height > 40 else { return }
        let appKitFrame = ScreenCoordinates.quartzRectToAppKit(
            quartzWindowRect,
            primaryDisplayHeight: primaryDisplayHeight()
        )

        borderPanel?.orderOut(nil)
        let panel = makeOverlayPanel(frame: appKitFrame)
        let view = HighlightBoxView(
            frame: CGRect(origin: .zero, size: appKitFrame.size),
            inset: 2,
            cornerRadius: 10,
            lineWidth: 3.0
        )
        view.apply(tone: tone, dashed: false, pulsing: true, fillAlpha: 0.0)
        panel.contentView = view
        panel.orderFrontRegardless()
        borderPanel = panel

        scheduleAutoHide(ttlSeconds: ttlSeconds)
    }

    /// Trigger an expanding click ripple centered on a Quartz point `(x, y)`.
    func pulseClick(at quartzPoint: CGPoint, tone: GhostTone) {
        let size: CGFloat = 56
        let quartzRect = CGRect(
            x: quartzPoint.x - size / 2,
            y: quartzPoint.y - size / 2,
            width: size,
            height: size
        )
        let appKitFrame = ScreenCoordinates.quartzRectToAppKit(
            quartzRect,
            primaryDisplayHeight: primaryDisplayHeight()
        )

        ripplePanel?.orderOut(nil)
        let panel = makeOverlayPanel(frame: appKitFrame)
        let view = ClickRippleView(frame: CGRect(origin: .zero, size: appKitFrame.size))
        panel.contentView = view
        panel.orderFrontRegardless()
        view.trigger(tone: tone)
        ripplePanel = panel

        DispatchQueue.main.asyncAfter(deadline: .now() + 0.48) { [weak self, weak panel] in
            panel?.orderOut(nil)
            if self?.ripplePanel === panel {
                self?.ripplePanel = nil
            }
        }
    }

    /// Immediately clear every overlay panel (guaranteed cleanup; prevents stale Codex-style cursors).
    func hideAll() {
        autoHideWorkItem?.cancel()
        autoHideWorkItem = nil
        cursorPanel.orderOut(nil)
        highlightPanel?.orderOut(nil)
        highlightPanel = nil
        borderPanel?.orderOut(nil)
        borderPanel = nil
        ripplePanel?.orderOut(nil)
        ripplePanel = nil
    }
}
