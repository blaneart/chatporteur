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
}
