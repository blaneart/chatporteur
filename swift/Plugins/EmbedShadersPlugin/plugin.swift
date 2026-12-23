import Foundation
import PackagePlugin

/// Build-tool plugin: turns each shader file in `Sources/<Target>/Metal/` listed here into a generated Swift file
/// holding its source as a raw string literal (`MistralShaders.metal` -> `MistralShaderSource.source`).
@main
struct EmbedShadersPlugin: BuildToolPlugin {
    static let shaders = [
        (file: "MistralShaders", type: "MistralShaderSource"),
        (file: "FP8CacheShaders", type: "FP8CacheShaderSource"),
        (file: "VoxtralShaders", type: "VoxtralShaderSource"),
    ]

    func createBuildCommands(context: PluginContext, target: Target) throws -> [Command] {
        guard let module = target as? SourceModuleTarget else { return [] }
        let tool = try context.tool(named: "ShaderEmbedder")
        return Self.shaders.map { shader in
            let input = module.directoryURL.appending(path: "Metal/\(shader.file).metal")
            let output = context.pluginWorkDirectoryURL.appending(path: "\(shader.file)Source.swift")
            return .buildCommand(
                displayName: "Embedding \(shader.file).metal",
                executable: tool.url,
                arguments: [input.path(percentEncoded: false), output.path(percentEncoded: false), shader.type],
                inputFiles: [input],
                outputFiles: [output]
            )
        }
    }
}
