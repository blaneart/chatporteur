import Foundation
import Metal
import XCTest
@testable import ChatporteurCore

final class ResidencyTests: XCTestCase {
    /// Releasing an engine must unpin every buffer it added to the residency set (no leaked weights).
    func testEngineDeinitReleasesResidency() throws {
        guard #available(macOS 15.0, *) else { throw XCTSkip("MTLResidencySet requires macOS 15") }
        let ctx = try MetalContext()   // private context: isolated from other tests' pins
        let before = ctx.residentAllocationCount
        let baseBytes = ctx.device.currentAllocatedSize
        var loadedBytes = 0
        try autoreleasepool {
            let cfg = MistralModelConfig.synthetic(pattern: "M-M*E", hidden: 256, vocab: 1024, experts: 16, topK: 2)
            let store = try SyntheticCheckpoint.build(config: cfg, context: ctx)
            var o = EngineOptions()
            o.maxContext = 256
            o.pinResidency = true
            var engine: MistralEngine? = try MistralEngine(config: cfg, weights: store, options: o, context: ctx)
            XCTAssertGreaterThan(ctx.residentAllocationCount, before)
            loadedBytes = ctx.device.currentAllocatedSize
            XCTAssertNotNil(engine)
            engine = nil
            XCTAssertEqual(ctx.residentAllocationCount, before, "engine deinit leaked residency allocations")
        }
        XCTAssertEqual(ctx.residentAllocationCount, before)
        let after = ctx.device.currentAllocatedSize
        XCTAssertLessThan(after, loadedBytes, "GPU allocations did not drop after release")
        XCTAssertLessThanOrEqual(after, baseBytes + (loadedBytes - baseBytes) / 4)
    }

    func testRemoveResidentAndClear() throws {
        guard #available(macOS 15.0, *) else { throw XCTSkip("MTLResidencySet requires macOS 15") }
        let ctx = try MetalContext()
        let a = try ctx.makeBuffer(length: 4096), b = try ctx.makeBuffer(length: 4096)
        ctx.makeResident([a, b])
        XCTAssertEqual(ctx.residentAllocationCount, 2)
        ctx.removeResident([a])
        XCTAssertEqual(ctx.residentAllocationCount, 1)
        ctx.clearResidency()
        XCTAssertEqual(ctx.residentAllocationCount, 0)
    }

    /// The app does this twice a second, also while a reply runs and around unloading.
    func testKeepingInMemoryChangesNothingAndSurvivesRelease() throws {
        let ctx = try MetalContext()
        let cfg = MistralModelConfig.synthetic()
        var o = EngineOptions()
        o.maxContext = 256
        o.lmHeadPasses = 4
        let engine = try MistralEngine(config: cfg, weights: SyntheticCheckpoint.build(config: cfg, context: ctx), options: o, context: ctx)
        XCTAssertEqual(engine.lastUse, -.infinity)
        var g = GenerationOptions(maxTokens: 40)
        g.stopOnEOS = false
        g.usePrefixCache = false
        let want = try engine.generateTokens(prompt: Array(1...20), options: g).tokens
        XCTAssertGreaterThan(engine.lastUse, 0)
        let stop = DispatchSemaphore(value: 0), done = expectation(description: "stopped")
        Thread.detachNewThread {
            while stop.wait(timeout: .now()) == .timedOut { engine.keepInMemory() }
            done.fulfill()
        }
        for _ in 0..<3 { XCTAssertEqual(try engine.generateTokens(prompt: Array(1...20), options: g).tokens, want) }
        engine.releaseResources()
        engine.keepInMemory()
        stop.signal()
        wait(for: [done], timeout: 5)
    }

    func testMakingRoomUnpinsJustEnoughAndNeverPinsReleasedBuffers() throws {
        let ctx = try MetalContext()
        let bufs = try (0..<4).map { _ in try ctx.makeBuffer(length: 1 << 20) }
        ctx.makeResident(bufs)
        ctx.makeRoom(bytes: 1)
        XCTAssertEqual(ctx.residentAllocationCount, 3)
        ctx.makeRoom(bytes: 1 << 20)
        XCTAssertEqual(ctx.residentAllocationCount, 3, "there is room already")
        ctx.makeRoom(bytes: (1 << 20) + 1)
        XCTAssertEqual(ctx.residentAllocationCount, 2)
        ctx.takeBackRoom()
        XCTAssertEqual(ctx.residentAllocationCount, 4)
        ctx.makeRoom(bytes: 2 << 20)
        ctx.removeResident(bufs)   // the model is unloaded during a dictation
        ctx.takeBackRoom()
        XCTAssertEqual(ctx.residentAllocationCount, 0)
    }
}
