import Foundation
@testable import ChatporteurCore

/// `CHATPORTEUR_NANO` points tests at a checkpoint elsewhere, for example from a git worktree.
let testNanoModelDirectory = ProcessInfo.processInfo.environment["CHATPORTEUR_NANO"] ?? URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent().deletingLastPathComponent()
    .deletingLastPathComponent().deletingLastPathComponent()
    .appendingPathComponent("models/nemochonk-nano-oq2e").path

/// `CHATPORTEUR_FLASH` does the same for Flash.
let testFlashModelDirectory = ProcessInfo.processInfo.environment["CHATPORTEUR_FLASH"] ?? URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent().deletingLastPathComponent()
    .deletingLastPathComponent().deletingLastPathComponent()
    .appendingPathComponent("models/nemochonk-flash-oqh2").path

/// A manifest that lists one layer, for tests that only ask whether there is a pack.
func writeStubPack(to directory: String) throws {
    let layer = PackedLayer(layerIdx: 3, file: "layer_03.bin", numExperts: 1, recordBytes: 4096, payloadBytes: 4096,
                            mode: "affine", bits: 2, groupSize: 64, inputDims: 64, hiddenDims: 64, segments: [])
    try PackedManifest(layers: [3: layer]).save(directory: directory)
}
