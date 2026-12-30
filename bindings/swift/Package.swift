// swift-tools-version: 5.9
import PackageDescription

// Minimal SwiftPM manifest exposing `NexEngine`.
// Wraps `NexEngine.swift` over the C ABI in `../../include/engine.h`.
// Consumers should expose `include/engine.h` via a module map or bridging
// header and link against the prebuilt `eng` library (or XCFramework).
let package = Package(
    name: "NexEngine",
    platforms: [
        .iOS(.v15),
        .macOS(.v12),
    ],
    products: [
        .library(
            name: "NexEngine",
            targets: ["NexEngine"]
        ),
    ],
    targets: [
        .target(
            name: "NexEngine",
            path: ".",
            exclude: ["Package.swift"],
            sources: ["NexEngine.swift"],
            cSettings: [
                .headerSearchPath("../../include"),
            ],
            linkerSettings: [
                .linkedLibrary("eng"),
            ]
        ),
    ]
)
