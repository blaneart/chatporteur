import Foundation
import PackagePlugin

/// Build-tool plugin: turns `Sources/<Target>/Metal/MistralShaders.metal` into a generated Swift file
/// (`MistralShadersSource.swift`) holding the shader source as a raw string literal.
@main
struct EmbedShadersPlugin: BuildToolPlugin {
    func createBuildCommands(context: PluginContext, target: Target) throws -> [Command] {
        guard let module = target as? SourceModuleTarget else { return [] }
        let input = module.directoryURL.appending(path: "Metal/MistralShaders.metal")
        let output = context.pluginWorkDirectoryURL.appending(path: "MistralShadersSource.swift")
        let tool = try context.tool(named: "ShaderEmbedder")
        return [
            .buildCommand(
                displayName: "Embedding MistralShaders.metal",
                executable: tool.url,
                arguments: [input.path(percentEncoded: false), output.path(percentEncoded: false)],
                inputFiles: [input],
                outputFiles: [output]
            ),
        ]
    }
}
