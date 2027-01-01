#!/usr/bin/env swift
// Generates Bugle's macOS DMG Finder background artwork:
//   - apps/desktop/src-tauri/icons/dmg-background.png    (660 x 400 @1x)
//   - apps/desktop/src-tauri/icons/dmg-background@2x.png (1320 x 800 @2x Retina)
//
// Finder always renders icon labels in dark/black text when a DMG window has a
// custom background image (in both macOS Light Mode and Dark Mode), so the
// canvas intentionally uses a clean frosted light palette that makes Bugle's
// dark midnight-navy icon and black Finder labels both read crisply.

import AppKit
import CoreGraphics
import Foundation

struct CanvasSpec {
    let widthPt: CGFloat = 660
    let heightPt: CGFloat = 400
    let appCenter = CGPoint(x: 180, y: 185)       // top-left Finder coords
    let appsCenter = CGPoint(x: 480, y: 185)      // top-left Finder coords
}

func rgba(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, _ a: CGFloat = 1.0) -> CGColor {
    CGColor(
        colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!,
        components: [r / 255.0, g / 255.0, b / 255.0, a]
    )!
}

func renderBackground(spec: CanvasSpec, scale: CGFloat, showUnsignedHint: Bool, outURL: URL) throws {
    let pxW = Int(spec.widthPt * scale)
    let pxH = Int(spec.heightPt * scale)

    guard let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: pxW,
        pixelsHigh: pxH,
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .calibratedRGB,
        bytesPerRow: 0,
        bitsPerPixel: 0
    ) else {
        throw NSError(domain: "dmg-bg", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate bitmap"])
    }
    rep.size = NSSize(width: spec.widthPt, height: spec.heightPt)

    NSGraphicsContext.saveGraphicsState()
    guard let nsCtx = NSGraphicsContext(bitmapImageRep: rep) else {
        throw NSError(domain: "dmg-bg", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to create graphics context"])
    }
    NSGraphicsContext.current = nsCtx
    let ctx = nsCtx.cgContext
    ctx.setAllowsAntialiasing(true)
    ctx.setShouldAntialias(true)

    let W = spec.widthPt
    let H = spec.heightPt
    // Convert top-left Finder coordinate y -> CoreGraphics bottom-left y
    let flipY: (CGFloat) -> CGFloat = { yTop in H - yTop }
    let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!

    // 1. Soft frosted pearl-to-ice vertical gradient
    if let bgGrad = CGGradient(
        colorsSpace: colorSpace,
        colors: [
            rgba(250, 252, 255, 1.0),
            rgba(241, 246, 252, 1.0),
            rgba(232, 240, 249, 1.0),
        ] as CFArray,
        locations: [0.0, 0.55, 1.0]
    ) {
        ctx.drawLinearGradient(
            bgGrad,
            start: CGPoint(x: W / 2, y: H),
            end: CGPoint(x: W / 2, y: 0),
            options: []
        )
    }

    // 2. Subtle Bugle sky-blue & emerald ambient radial glows
    let drawGlow: (CGPoint, CGFloat, CGColor) -> Void = { centerTop, radius, color in
        let c = CGPoint(x: centerTop.x, y: flipY(centerTop.y))
        let clear = color.copy(alpha: 0.0) ?? rgba(255, 255, 255, 0)
        if let grad = CGGradient(
            colorsSpace: colorSpace,
            colors: [color, clear] as CFArray,
            locations: [0.0, 1.0]
        ) {
            ctx.drawRadialGradient(
                grad,
                startCenter: c,
                startRadius: 0,
                endCenter: c,
                endRadius: radius,
                options: []
            )
        }
    }
    drawGlow(CGPoint(x: 185, y: 175), 210, rgba(56, 189, 248, 0.13))
    drawGlow(CGPoint(x: 495, y: 165), 210, rgba(52, 211, 153, 0.11))
    drawGlow(CGPoint(x: 330, y: 195), 140, rgba(14, 165, 233, 0.07))

    // 3. Subtle architectural HUD dot grid (faded near borders)
    let spacing: CGFloat = 24
    for gx in stride(from: spacing, to: W - spacing / 2, by: spacing) {
        for gy in stride(from: spacing, to: H - spacing / 2, by: spacing) {
            let nx = (gx - W / 2) / (W / 2)
            let ny = (gy - H / 2) / (H / 2)
            let dist = sqrt(nx * nx + ny * ny)
            let alpha = max(0.0, (1.0 - dist * 0.85)) * 0.16
            if alpha > 0.01 {
                ctx.setFillColor(rgba(100, 116, 139, alpha))
                ctx.fillEllipse(in: CGRect(x: gx - 0.8, y: flipY(gy) - 0.8, width: 1.6, height: 1.6))
            }
        }
    }

    // 4. Sleek 3pt top brand accent hairline (sky-blue -> emerald)
    ctx.saveGState()
    ctx.clip(to: CGRect(x: 0, y: H - 3, width: W, height: 3))
    if let barGrad = CGGradient(
        colorsSpace: colorSpace,
        colors: [
            rgba(14, 165, 233, 0.9),
            rgba(56, 189, 248, 0.95),
            rgba(52, 211, 153, 0.9),
        ] as CFArray,
        locations: [0.0, 0.5, 1.0]
    ) {
        ctx.drawLinearGradient(
            barGrad,
            start: CGPoint(x: 0, y: H - 1.5),
            end: CGPoint(x: W, y: H - 1.5),
            options: []
        )
    }
    ctx.restoreGState()

    // 5. Soft pedestal glow under Bugle.app (left)
    drawGlow(spec.appCenter, 78, rgba(255, 255, 255, 0.85))

    // 6. Subtle rounded dashed drop-zone around Applications icon + label (right)
    // Encloses both the 112pt folder icon (centered at y=185) and its Finder label below (~y=248..268)
    // so the dashed border never intersects the label text across macOS versions.
    let dropW: CGFloat = 148
    let dropH: CGFloat = 166
    let dropTopY: CGFloat = 116
    let dropRect = CGRect(
        x: spec.appsCenter.x - dropW / 2,
        y: flipY(dropTopY + dropH),
        width: dropW,
        height: dropH
    )
    let dropPath = CGPath(roundedRect: dropRect, cornerWidth: 26, cornerHeight: 26, transform: nil)
    ctx.saveGState()
    ctx.addPath(dropPath)
    ctx.setFillColor(rgba(255, 255, 255, 0.56))
    ctx.fillPath()
    ctx.addPath(dropPath)
    ctx.setStrokeColor(rgba(14, 165, 233, 0.36))
    ctx.setLineWidth(1.75)
    ctx.setLineDash(phase: 0, lengths: [6, 5])
    ctx.strokePath()
    ctx.restoreGState()

    // 7. Centered modern directional arrow between Bugle.app (180, 185) and Applications (480, 185)
    let arrowY = flipY(spec.appCenter.y)
    let arrowStartX: CGFloat = 282
    let arrowEndX: CGFloat = 378
    let headLen: CGFloat = 15
    let headHalfH: CGFloat = 14

    // Subtle frosted circular pill behind arrow center
    let badgeW: CGFloat = 128
    let badgeH: CGFloat = 52
    let badgeRect = CGRect(
        x: (W - badgeW) / 2,
        y: arrowY - badgeH / 2,
        width: badgeW,
        height: badgeH
    )
    let badgePath = CGPath(roundedRect: badgeRect, cornerWidth: badgeH / 2, cornerHeight: badgeH / 2, transform: nil)
    ctx.saveGState()
    ctx.setShadow(offset: CGSize(width: 0, height: -4), blur: 14, color: rgba(15, 23, 42, 0.08))
    ctx.addPath(badgePath)
    ctx.setFillColor(rgba(255, 255, 255, 0.78))
    ctx.fillPath()
    ctx.restoreGState()

    ctx.saveGState()
    ctx.addPath(badgePath)
    ctx.setStrokeColor(rgba(148, 163, 184, 0.28))
    ctx.setLineWidth(1.0)
    ctx.strokePath()
    ctx.restoreGState()

    // Gradient arrow shaft + chevron head
    let arrowPath = CGMutablePath()
    arrowPath.move(to: CGPoint(x: arrowStartX, y: arrowY))
    arrowPath.addLine(to: CGPoint(x: arrowEndX - 2, y: arrowY))
    arrowPath.move(to: CGPoint(x: arrowEndX - headLen, y: arrowY + headHalfH))
    arrowPath.addLine(to: CGPoint(x: arrowEndX, y: arrowY))
    arrowPath.addLine(to: CGPoint(x: arrowEndX - headLen, y: arrowY - headHalfH))

    ctx.saveGState()
    ctx.addPath(arrowPath)
    ctx.setLineWidth(4.0)
    ctx.setLineCap(.round)
    ctx.setLineJoin(.round)
    ctx.replacePathWithStrokedPath()
    ctx.clip()
    if let arrowGrad = CGGradient(
        colorsSpace: colorSpace,
        colors: [
            rgba(2, 132, 199, 1.0),
            rgba(14, 165, 233, 1.0),
            rgba(16, 185, 129, 1.0),
        ] as CFArray,
        locations: [0.0, 0.55, 1.0]
    ) {
        ctx.drawLinearGradient(
            arrowGrad,
            start: CGPoint(x: arrowStartX, y: arrowY),
            end: CGPoint(x: arrowEndX + 4, y: arrowY),
            options: []
        )
    }
    ctx.restoreGState()

    // 8. Typography: Header ("Install Bugle") & Footer ("Drag Bugle into Applications")
    let drawCenteredText: (String, CGFloat, NSFont, NSColor, CGFloat) -> Void = { text, yTop, font, color, kern in
        let para = NSMutableParagraphStyle()
        para.alignment = .center
        let attrs: [NSAttributedString.Key: Any] = [
            .font: font,
            .foregroundColor: color,
            .paragraphStyle: para,
            .kern: kern,
        ]
        let attrStr = NSAttributedString(string: text, attributes: attrs)
        let size = attrStr.size()
        let rect = CGRect(
            x: 0,
            y: flipY(yTop) - size.height / 2,
            width: W,
            height: size.height + 4
        )
        attrStr.draw(in: rect)
    }

    drawCenteredText(
        "Install Bugle",
        52,
        NSFont.systemFont(ofSize: 23, weight: .semibold),
        NSColor(srgbRed: 15 / 255.0, green: 23 / 255.0, blue: 42 / 255.0, alpha: 1.0),
        -0.4
    )

    drawCenteredText(
        "Drag Bugle into Applications",
        showUnsignedHint ? 316 : 344,
        NSFont.systemFont(ofSize: 13.5, weight: .medium),
        NSColor(srgbRed: 71 / 255.0, green: 85 / 255.0, blue: 105 / 255.0, alpha: 1.0),
        -0.1
    )

    if showUnsignedHint {
        let hintY: CGFloat = 356
        let labelAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: 11.5, weight: .regular),
            .foregroundColor: NSColor(srgbRed: 71 / 255.0, green: 85 / 255.0, blue: 105 / 255.0, alpha: 1.0),
        ]
        let codeAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 11.25, weight: .medium),
            .foregroundColor: NSColor(srgbRed: 15 / 255.0, green: 23 / 255.0, blue: 42 / 255.0, alpha: 1.0),
        ]
        let hintText = NSMutableAttributedString(string: "If macOS says \"damaged\", run in Terminal:  ", attributes: labelAttrs)
        hintText.append(NSAttributedString(string: "xattr -cr /Applications/Bugle.app", attributes: codeAttrs))

        let textSize = hintText.size()
        let padX: CGFloat = 14
        let pillW = textSize.width + padX * 2
        let pillH: CGFloat = 28
        let pillRect = CGRect(
            x: (W - pillW) / 2,
            y: flipY(hintY) - pillH / 2,
            width: pillW,
            height: pillH
        )
        let pillPath = CGPath(roundedRect: pillRect, cornerWidth: 9, cornerHeight: 9, transform: nil)

        ctx.saveGState()
        ctx.addPath(pillPath)
        ctx.setFillColor(rgba(255, 255, 255, 0.72))
        ctx.fillPath()
        ctx.addPath(pillPath)
        ctx.setStrokeColor(rgba(148, 163, 184, 0.34))
        ctx.setLineWidth(1.0)
        ctx.strokePath()
        ctx.restoreGState()

        let textRect = CGRect(
            x: pillRect.minX + padX,
            y: pillRect.midY - textSize.height / 2 - 0.5,
            width: textSize.width + 2,
            height: textSize.height + 2
        )
        hintText.draw(in: textRect)
    }

    NSGraphicsContext.restoreGraphicsState()

    guard let pngData = rep.representation(using: .png, properties: [:]) else {
        throw NSError(domain: "dmg-bg", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to encode PNG"])
    }
    try pngData.write(to: outURL)
}

let scriptURL = URL(fileURLWithPath: CommandLine.arguments[0]).standardizedFileURL
let rootURL = scriptURL.deletingLastPathComponent().deletingLastPathComponent()
var outDir = rootURL.appendingPathComponent("apps/desktop/src-tauri/icons", isDirectory: true)
var showUnsignedHint = true

var argIdx = 1
while argIdx < CommandLine.arguments.count {
    let arg = CommandLine.arguments[argIdx]
    if arg == "--signed" {
        showUnsignedHint = false
        argIdx += 1
    } else if arg == "--out-dir", argIdx + 1 < CommandLine.arguments.count {
        outDir = URL(fileURLWithPath: CommandLine.arguments[argIdx + 1], isDirectory: true)
        argIdx += 2
    } else {
        argIdx += 1
    }
}

let spec = CanvasSpec()
let out1x = outDir.appendingPathComponent("dmg-background.png")
let out2x = outDir.appendingPathComponent("dmg-background@2x.png")

try renderBackground(spec: spec, scale: 1.0, showUnsignedHint: showUnsignedHint, outURL: out1x)
try renderBackground(spec: spec, scale: 2.0, showUnsignedHint: showUnsignedHint, outURL: out2x)

print("Generated (\(showUnsignedHint ? "unsigned" : "signed")):")
print("  \(out1x.path) (660x400)")
print("  \(out2x.path) (1320x800)")
