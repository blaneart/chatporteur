import XCTest
@testable import ChatporteurCore

final class TelemetryMetricsTests: XCTestCase {
    func testDecodeThroughputExcludesPrefillProducedFirstToken() {
        var telemetry = TelemetrySnapshot()
        telemetry.generatedTokens = 1
        telemetry.decodeSeconds = 0.5
        XCTAssertEqual(telemetry.decodeTokenCount, 0)
        XCTAssertEqual(telemetry.decodeTokensPerSecond, 0)

        telemetry.generatedTokens = 6
        XCTAssertEqual(telemetry.decodeTokenCount, 5)
        XCTAssertEqual(telemetry.decodeTokensPerSecond, 10)
        telemetry.verifyRounds = 5
        XCTAssertEqual(telemetry.tokensPerRound, 1)
    }

    func testCacheMetricsSubtractionKeepsRequestDeltasAndCurrentCapacity() {
        var before = CacheMetrics()
        before.hits = 10; before.misses = 4; before.promotions = 2; before.evictions = 1
        before.residentExperts = 8; before.slots = 16
        var after = before
        after.hits = 17; after.misses = 9; after.promotions = 4; after.evictions = 3
        after.residentExperts = 10

        let delta = after - before
        XCTAssertEqual(delta.hits, 7)
        XCTAssertEqual(delta.misses, 5)
        XCTAssertEqual(delta.accesses, 12)
        XCTAssertEqual(delta.promotions, 2)
        XCTAssertEqual(delta.evictions, 2)
        XCTAssertEqual(delta.residentExperts, 10)
        XCTAssertEqual(delta.slots, 16)
    }
}
