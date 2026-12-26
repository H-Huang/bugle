// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "GhostCursor",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(name: "GhostCursorCore", targets: ["GhostCursorCore"]),
        .executable(name: "ghost-cursor", targets: ["ghost-cursor"])
    ],
    targets: [
        .target(
            name: "GhostCursorCore",
            path: "Sources/GhostCursorCore"
        ),
        .executableTarget(
            name: "ghost-cursor",
            dependencies: ["GhostCursorCore"],
            path: "Sources/GhostCursorCLI",
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("QuartzCore"),
                .linkedFramework("ApplicationServices"),
                .linkedFramework("CoreGraphics")
            ]
        )
    ]
)
