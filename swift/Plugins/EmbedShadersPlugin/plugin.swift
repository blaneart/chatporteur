import Foundation
import PackagePlugin

/// Build-tool plugin: turns each `Sources/<Target>/Metal/<Name>Shaders.metal` into a generated Swift file
/// (`<Name>ShadersSource.swift`) holding the shader source as a raw string literal.
@main
struct EmbedShadersPlugin: BuildToolPlugin {
    func createBuildCommands(context: PluginContext, target: Target) throws -> [Command] {
        guard let module = target as? SourceModuleTarget else { return [] }
        let tool = try context.tool(named: "ShaderEmbedder")
        return ["MistralShaders", "VoxtralShaders"].map { name in
            let input = module.directoryURL.appending(path: "Metal/\(name).metal")
            let output = context.pluginWorkDirectoryURL.appending(path: "\(name)Source.swift")
            return .buildCommand(
                displayName: "Embedding \(name).metal",
                executable: tool.url,
                arguments: [input.path(percentEncoded: false), output.path(percentEncoded: false)],
                inputFiles: [input],
                outputFiles: [output]
            )
        }
    }
}
