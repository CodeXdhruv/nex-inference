// swift-tools-version: 5.9
import PackageDescription

// `NexEngine.swift` over the C API in `../../include/engine.h`, which it sees as the module CEng.
// The linker of the program must find the prebuilt library, libeng.a (for example `-L ../../build`), and needs the
// C++ library (`-lc++`) and, unless it was built without Metal, the frameworks Metal and Foundation.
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
            dependencies: ["CEng"],
            path: ".",
            exclude: ["Package.swift", "CEng"],
            sources: ["NexEngine.swift"]
        ),
        .systemLibrary(name: "CEng", path: "CEng"),
    ]
)
