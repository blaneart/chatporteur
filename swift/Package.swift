// swift-tools-version: 6.1
// Pure Swift 6 + Metal native inference engine for Mistral 5 (NemoChonk-Nano-95B-A7B).
// Zero external dependencies: Foundation + Metal + Darwin + Accelerate only.

import PackageDescription

let package = Package(
    name: "Chatporteur",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "ChatporteurCore", targets: ["ChatporteurCore"]),
        .executable(name: "chatporteur-swift", targets: ["ChatporteurCLI"]),
        // Keep the original CLI command available to existing scripts.
        .executable(name: "mistral-fast-swift", targets: ["ChatporteurCLI"]),
        .library(name: "ChatporteurAppCore", targets: ["ChatporteurAppCore"]),
        .executable(name: "Chatporteur", targets: ["Chatporteur"]),
    ],
    targets: [
        // Tiny host tool that embeds the `.metal` files as Swift string literals at build time,
        // so the runtime never depends on resource-bundle lookup (works from `swift test`, the CLI,
        // copied binaries, and the SwiftUI app alike).
        .executableTarget(
            name: "ShaderEmbedder",
            path: "Sources/ShaderEmbedder"
        ),
        .plugin(
            name: "EmbedShadersPlugin",
            capability: .buildTool(),
            dependencies: ["ShaderEmbedder"]
        ),
        .target(
            name: "ChatporteurCore",
            exclude: ["Metal/MistralShaders.metal", "Metal/FP8CacheShaders.metal",
                      "Metal/VoxtralShaders.metal"],
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("Accelerate"),
                .linkedFramework("AudioToolbox"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("ImageIO"),
            ],
            plugins: ["EmbedShadersPlugin"]
        ),
        .executableTarget(
            name: "ChatporteurCLI",
            dependencies: ["ChatporteurCore"]
        ),
        .testTarget(
            name: "ChatporteurCoreTests",
            dependencies: ["ChatporteurCore"]
        ),
        // Testable, UI-free app logic: persistence, markdown, telemetry, inference backends, root state.
        .target(
            name: "ChatporteurAppCore",
            dependencies: ["ChatporteurCore"],
            linkerSettings: [.linkedFramework("AVFoundation")]
        ),
        // Native macOS SwiftUI chat app (packaged into dist/Chatporteur.app by Scripts/build_app.sh).
        .executableTarget(
            name: "Chatporteur",
            dependencies: ["ChatporteurAppCore"],
            linkerSettings: [.linkedFramework("AppKit"), .linkedFramework("SwiftUI")]
        ),
        .testTarget(
            name: "ChatporteurAppTests",
            dependencies: ["ChatporteurAppCore", "ChatporteurCore"]
        ),
    ]
)
