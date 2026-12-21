// swift-tools-version: 6.1
// Pure Swift 6 + Metal native inference engine for Mistral 5 (NemoChonk-Nano-95B-A7B).
// Zero external dependencies: Foundation + Metal + Darwin + Accelerate only.

import PackageDescription

let package = Package(
    name: "MistralFast",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "MistralFastCore", targets: ["MistralFastCore"]),
        .executable(name: "mistral-fast-swift", targets: ["MistralFastCLI"]),
        .library(name: "MistralFastAppCore", targets: ["MistralFastAppCore"]),
        .executable(name: "MistralFastMac", targets: ["MistralFastMac"]),
    ],
    targets: [
        // Tiny host tool that embeds `MistralShaders.metal` as a Swift string literal at build time,
        // so the runtime never depends on resource-bundle lookup (works from `swift test`, the CLI,
        // copied binaries, and the future SwiftUI app alike).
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
            name: "MistralFastCore",
            exclude: ["Metal/MistralShaders.metal"],
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("Accelerate"),
            ],
            plugins: ["EmbedShadersPlugin"]
        ),
        .executableTarget(
            name: "MistralFastCLI",
            dependencies: ["MistralFastCore"]
        ),
        .testTarget(
            name: "MistralFastCoreTests",
            dependencies: ["MistralFastCore"]
        ),
        // Testable, UI-free app logic: persistence, markdown, telemetry, inference backends, root state.
        .target(
            name: "MistralFastAppCore",
            dependencies: ["MistralFastCore"]
        ),
        // Native macOS SwiftUI chat app (packaged into dist/MistralFast.app by Scripts/build_app.sh).
        .executableTarget(
            name: "MistralFastMac",
            dependencies: ["MistralFastAppCore"],
            linkerSettings: [.linkedFramework("AppKit"), .linkedFramework("SwiftUI")]
        ),
        .testTarget(
            name: "MistralFastAppTests",
            dependencies: ["MistralFastAppCore", "MistralFastCore"]
        ),
    ]
)
