import XCTest
@testable import ChatporteurCore

final class PrefixStateProfileTests: XCTestCase {
    func testMathAndRoutingChangesInvalidatePrefixStateCompatibility() {
        let baseline = GenerationOptions()
        let profile = PrefixStateProfile(baseline)
        XCTAssertEqual(profile, PrefixStateProfile(baseline))

        var changed = baseline
        changed.fastHalfMath = true
        XCTAssertNotEqual(profile, PrefixStateProfile(changed))
        changed = baseline; changed.routerTopP = 0.75
        XCTAssertNotEqual(profile, PrefixStateProfile(changed))
        changed = baseline; changed.promptExpertFloor = 5
        let prior = PrefixStateProfile(changed)
        changed.promptExpertFloor = 10
        XCTAssertNotEqual(prior, PrefixStateProfile(changed))
        changed = baseline; changed.expertCacheBias = -1
        XCTAssertNotEqual(profile, PrefixStateProfile(changed))
        changed = baseline; changed.expertBlockBias = 2
        XCTAssertNotEqual(profile, PrefixStateProfile(changed))
        changed = baseline; changed.denseShadowGDPBits = 3
        XCTAssertNotEqual(profile, PrefixStateProfile(changed))
    }

    func testDecodeOnlyChangesKeepPrefixStateCompatible() {
        var changed = GenerationOptions()
        let baseline = PrefixStateProfile(changed)
        changed.maxTokens += 12
        changed.mtpDepthOverride = 6
        changed.temperature = 0.7
        changed.usePLD.toggle()
        changed.lowLatencyScheduling.toggle()
        XCTAssertEqual(baseline, PrefixStateProfile(changed))
    }
}
