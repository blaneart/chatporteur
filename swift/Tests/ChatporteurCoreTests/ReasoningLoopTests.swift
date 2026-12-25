import Foundation
import Synchronization
import XCTest
@testable import ChatporteurCore

/// Reasoning that goes round the same few drafts without ever repeating exactly.
final class ReasoningLoopTests: XCTestCase {
    /// Lengths at which the engine would close `tokens`, checked the way it checks them.
    private func hits(_ tokens: [Int], isNumber: (Int) -> Bool = { _ in false }) -> [Int] {
        stride(from: ReasoningLoopDetector.window, through: tokens.count, by: ReasoningLoopDetector.stride).filter {
            ReasoningLoopDetector.detect(tokens[..<$0], isNumber: isNumber)
        }
    }

    func testAlternatingDraftsAreALoop() {
        XCTAssertEqual(Self.poem.count, 1152)
        for n in 1...Self.poem.count {
            XCTAssertNil(LoopDetector.detect(Array(Self.poem[..<n])), "it is never an exact cycle")
        }
        XCTAssertEqual(hits(Self.poem), [1024, 1088, 1152])
    }

    func testRepetitionThatIsNotALoop() {
        let digits = 1000..<1010
        func number(_ n: Int) -> [Int] { String(n).map { digits.lowerBound + $0.wholeNumberValue! } }
        func rows(_ n: Int, _ row: (Int) -> [Int]) -> [Int] { (1...n).flatMap(row) }
        func copies(_ n: Int, _ part: [Int]) -> [Int] { Array(repeating: part, count: n).flatMap { $0 } }

        var cases: [String: [Int]] = [:]
        // | 17 | 0 | 0 | 0 | ...
        let zeros = copies(16, [124, 48])
        cases["table with row numbers"] = rows(120) { [124] + number($0) + zeros + [124, 10] }
        // 7 x 7 zero matrices with some words before each
        let matrix = copies(7, [91] + copies(7, [48, 44]) + [93, 10])
        cases["zero matrices"] = rows(20) { m in (0..<9).map { 2000 + 10 * m + $0 } + matrix }
        let separator = copies(40, [124, 45])
        cases["wide separators"] = rows(30) { [3000 + $0, 3100 + $0] + separator }
        // {"id": 17, "status": "pending", "retries": 0, ...}
        let before = Array(200..<205), after = Array(210..<236)
        cases["numbered records"] = rows(80) { before + number($0) + after }

        for (name, tokens) in cases {
            XCTAssertGreaterThan(tokens.count, 2 * ReasoningLoopDetector.window, name)
            XCTAssertEqual(hits(tokens, isNumber: digits.contains), [], name)
        }
        // The records are only spared because of their numbers.
        XCTAssertFalse(hits(cases["numbered records"]!).isEmpty)
    }

    /// Every reply saved with the benchmark results, reasoning and answer, stays far from the threshold.
    func testSavedRepliesAreNotLoops() throws {
        let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("benchmarks/results/final")
        let files = ["", "public"].flatMap { sub in
            ((try? FileManager.default.contentsOfDirectory(at: folder.appendingPathComponent(sub),
                                                           includingPropertiesForKeys: nil)) ?? [])
                .filter { $0.pathExtension == "jsonl" }
        }
        var replies: [(name: String, tokens: [Int])] = []
        for file in files {
            for line in try String(contentsOf: file, encoding: .utf8).split(separator: "\n") {
                let row = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
                let tokens = try XCTUnwrap(row["tokens"] as? [Int])
                replies.append(("\(file.lastPathComponent) \(row["id"] ?? "")", tokens))
            }
        }
        XCTAssertGreaterThanOrEqual(replies.count, 404)
        let long = replies.filter { $0.tokens.count >= ReasoningLoopDetector.window }
        XCTAssertGreaterThan(long.count, 50)
        // Runs on all cores: a debug build needs several seconds for these 300,000 tokens on one.
        let worst = Mutex<[(Double, String)]>([])
        DispatchQueue.concurrentPerform(iterations: long.count) { i in
            let (name, tokens) = long[i]
            var highest = 0.0
            for n in Swift.stride(from: ReasoningLoopDetector.window, through: tokens.count, by: ReasoningLoopDetector.stride) {
                highest = max(highest, ReasoningLoopDetector.coverage(tokens[..<n]))
            }
            worst.withLock { $0.append((highest, name)) }
        }
        let top = try XCTUnwrap(worst.withLock { $0.max { $0.0 < $1.0 } })
        print("Highest coverage in \(long.count) saved replies: \(top)")
        XCTAssertLessThan(top.0, ReasoningLoopDetector.minCoverage / 2, top.1)
    }

    /// The engine closes the block, and the model goes on with the answer.
    func testEngineClosesTheReasoning() throws {
        let start = 34, end = 35, support = HotSessionTests()
        var ids: [Int: Int] = [:]                                                   // to the ids of the tiny model
        for t in Self.poem where ids[t] == nil { ids[t] = 260 + ids.count }
        XCTAssertLessThan(260 + ids.count, HotSessionTests.cfg.vocabSize)
        // 100 tokens of ordinary reasoning first, so that the check has to wait for the loop to fill its window
        let script = [start] + (100..<200) + Self.poem.map { ids[$0]! }
        let length = try XCTUnwrap(stride(from: 1088, through: script.count, by: ReasoningLoopDetector.stride).first {
            ReasoningLoopDetector.detect(script[1..<$0], isNumber: { _ in false })
        })
        let e = try support.makeEngine(mtp: false, maxContext: 2048,
                                       tokenizer: try support.makeThinkTokenizer(thinkStartId: start, thinkEndId: end))
        for loopBreaker in [true, false] {
            e.testReply = Array(script.prefix(length))
            var o = GenerationOptions(maxTokens: length + 4, useMTP: false, stopOnEOS: false, loopBreaker: loopBreaker)
            o.usePLD = false
            o.usePrefixCache = false
            var answer = false
            let r = try e.generateTokens(prompt: [1, 7, 9, 11], options: o) { if case .content = $0 { answer = true } }
            XCTAssertEqual(Array(r.tokens.prefix(length)), Array(script.prefix(length)))
            XCTAssertEqual(r.tokens[length] == end, loopBreaker)
            XCTAssertEqual(r.telemetry.loopBreaks, loopBreaker ? 1 : 0)
            XCTAssertEqual(r.tokens.count, length + 4)
            XCTAssertEqual(answer, loopBreaker)
        }
    }

    /// Start of Nano's reasoning for "Write a two-line poem about my orange cat, who loves to sleep on a warm laptop."
    /// It wrote the same two poems in turn for 12,288 tokens, until the reasoning limit closed it.
    static let poem: [Int] = [
        1073, 2731, 14852, 1376, 3236, 1058, 1418, 19089, 1263, 4195, 20328, 43537, 3309, 3191, 53554, 11218,
        1044, 4577, 82516, 1376, 21666, 1517, 1263, 19114, 52680, 5254, 32909, 18567, 15473, 4195, 20328, 43537,
        1046, 32909, 1527, 38047, 1046, 40026, 1527, 1708, 1034, 21652, 53554, 11218, 1274, 51681, 1517, 1327,
        52680, 2929, 19114, 134593, 1480, 1065, 1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327, 20914,
        205240, 2473, 12041, 50056, 201234, 1063, 21904, 13395, 1046, 53910, 1708, 1034, 21652, 53554, 11218,
        1309, 5808, 1517, 1327, 52680, 2929, 19114, 134593, 1480, 1065, 1276, 43566, 1044, 21666, 1121, 21185,
        4313, 1327, 20914, 205240, 2473, 12041, 17744, 4171, 158030, 1046, 71457, 1708, 1034, 21652, 53554,
        11218, 1274, 51681, 1517, 1327, 52680, 2929, 19114, 134593, 1480, 1065, 1276, 43566, 1044, 21666, 1121,
        21185, 4313, 1327, 20914, 205240, 2473, 12041, 54003, 1527, 1708, 1034, 21652, 53554, 11218, 1309, 5808,
        1517, 1327, 52680, 2929, 19114, 134593, 1480, 1065, 1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327,
        20914, 205240, 2473, 12041, 50056, 2025, 4195, 13395, 3756, 1044, 1770, 8159, 1046, 53910, 62155, 1708,
        1034, 21652, 53554, 11218, 1274, 51681, 1517, 1327, 52680, 2929, 19114, 134593, 1480, 1065, 1276, 43566,
        1044, 21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 22055, 1418, 16137, 205240, 2473,
        1034, 85762, 1046, 61868, 1708, 1034, 21652, 53554, 11218, 1309, 5808, 1517, 1327, 52680, 2929, 19114,
        134593, 1480, 1065, 1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041,
        54003, 9846, 1708, 1034, 21652, 53554, 11218, 1274, 51681, 1517, 1327, 52680, 2929, 19114, 134593, 1480,
        1065, 1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 1073, 2731, 14644,
        158030, 1046, 53910, 1708, 1034, 21652, 53554, 11218, 1309, 5808, 1517, 1327, 52680, 2929, 19114,
        134593, 1480, 1065, 1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 4513,
        1369, 1073, 9420, 4413, 1398, 1263, 6349, 4195, 20328, 43537, 1708, 1034, 21652, 53554, 11218, 1274,
        51681, 1517, 1327, 52680, 2929, 19114, 134593, 1480, 1065, 1276, 43566, 1044, 21666, 1121, 21185, 4313,
        1327, 20914, 205240, 2473, 12041, 54003, 1527, 1708, 1034, 21652, 53554, 11218, 1309, 5808, 1517, 1327,
        52680, 2929, 19114, 134593, 1480, 1065, 1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327, 20914,
        205240, 2473, 12041, 1073, 11214, 129491, 1046, 32909, 9673, 5648, 4171, 1708, 1034, 21652, 53554,
        11218, 1309, 5808, 1517, 1327, 52680, 2929, 19114, 134593, 1480, 1065, 1276, 43566, 1044, 21666, 1121,
        21185, 4313, 1327, 20914, 205240, 2473, 12041, 168550, 2633, 2746, 9603, 1104, 2939, 1322, 1708, 1034,
        21652, 53554, 11218, 1274, 51681, 1517, 1327, 52680, 2929, 19114, 134593, 1480, 1065, 1276, 43566, 1044,
        21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 4513, 1369, 175247, 1708, 1034, 21652,
        53554, 11218, 1309, 5808, 1517, 1327, 52680, 2929, 19114, 134593, 1480, 1065, 1276, 43566, 1044, 21666,
        1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 1073, 2731, 13054, 13819, 1046, 1408, 9420, 15026,
        25817, 1708, 1034, 21652, 53554, 11218, 1274, 51681, 1517, 1327, 52680, 2929, 19114, 134593, 1480, 1065,
        1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 5993, 1460, 1913, 6349,
        1046, 1408, 9420, 2633, 1708, 1034, 21652, 53554, 11218, 1309, 5808, 1517, 1327, 52680, 2929, 19114,
        134593, 1480, 1065, 1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041,
        149734, 1044, 12957, 49771, 1708, 1034, 21652, 53554, 11218, 1309, 5808, 1517, 1327, 52680, 2929, 19114,
        134593, 1480, 1065, 1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 1073,
        2731, 5453, 1046, 73320, 1398, 43537, 1708, 1034, 21652, 53554, 11218, 1274, 51681, 1517, 1327, 52680,
        2929, 19114, 134593, 1480, 1065, 1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473,
        12041, 4513, 1369, 1073, 9420, 9846, 1708, 1034, 21652, 53554, 11218, 1309, 5808, 1517, 1327, 52680,
        2929, 19114, 134593, 1480, 1065, 1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473,
        12041, 5993, 1460, 146961, 5484, 1408, 6466, 39173, 1046, 1408, 9420, 17174, 4062, 8401, 1708, 1034,
        21652, 53554, 11218, 1309, 5808, 1517, 1327, 52680, 2929, 19114, 134593, 1480, 1065, 1276, 43566, 1044,
        21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 4513, 1369, 168550, 1708, 1034, 21652,
        53554, 11218, 1274, 51681, 1517, 1327, 52680, 2929, 19114, 134593, 1480, 1065, 1276, 43566, 1044, 21666,
        1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 1073, 2731, 214891, 18567, 1263, 2092, 43537, 1708,
        1034, 21652, 53554, 11218, 1309, 5808, 1517, 1327, 52680, 2929, 19114, 134593, 1480, 1065, 1276, 43566,
        1044, 21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 5993, 1460, 85762, 1046, 1408, 9420,
        23205, 1413, 9846, 1708, 1034, 21652, 53554, 11218, 1274, 51681, 1517, 1327, 52680, 2929, 19114, 134593,
        1480, 1065, 1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 1073, 4413,
        3223, 2083, 3790, 7402, 1320, 25403, 1046, 1408, 9420, 3827, 7231, 1263, 6349, 43537, 1708, 1034, 21652,
        53554, 11218, 1309, 5808, 1517, 1327, 52680, 2929, 19114, 134593, 1480, 1065, 1276, 43566, 1044, 21666,
        1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 4513, 1044, 1408, 2731, 1913, 43350, 1046, 1408,
        9420, 9846, 1708, 1034, 21652, 53554, 11218, 1274, 51681, 1517, 1327, 52680, 2929, 19114, 134593, 1480,
        1065, 1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 149734, 1044,
        12957, 1408, 3482, 2633, 1708, 1034, 21652, 53554, 11218, 1309, 5808, 1517, 1327, 52680, 2929, 19114,
        134593, 1480, 1065, 1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 1073,
        6466, 39173, 1320, 1263, 13819, 1046, 1408, 9420, 115484, 15026, 1263, 4062, 5648, 4171, 1708, 1034,
        21652, 53554, 11218, 1309, 5808, 1517, 1327, 52680, 2929, 19114, 134593, 1480, 1065, 1276, 43566, 1044,
        21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 4513, 1369, 1073, 9420, 9846, 1263, 43537,
        6702, 201234, 1708, 1034, 21652, 53554, 11218, 1274, 51681, 1517, 1327, 52680, 2929, 19114, 134593,
        1480, 1065, 1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 120784, 1046,
        1408, 2731, 1376, 5453, 1834, 24609, 1398, 8145, 12003, 1708, 6258, 1032, 1049, 1058, 1418, 21652,
        53554, 11218, 1309, 5808, 1517, 1327, 52680, 2929, 19114, 134593, 107225, 6258, 1032, 1050, 1058, 1418,
        1065, 1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 5993, 1460, 13665,
        1046, 29614, 1708, 6258, 1032, 1049, 1058, 1418, 21652, 53554, 11218, 1309, 5808, 1517, 1327, 52680,
        2929, 19114, 134593, 107225, 6258, 1032, 1050, 1058, 1418, 1065, 1276, 43566, 1044, 21666, 1121, 21185,
        4313, 1327, 20914, 205240, 2473, 12041, 1073, 11214, 129491, 1046, 1408, 9420, 2633, 1263, 17413, 4062,
        43537, 1708, 1034, 21652, 53554, 11218, 1274, 51681, 1517, 1327, 52680, 2929, 19114, 134593, 1480, 1065,
        1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 4513, 1369, 168550, 1408,
        3482, 7231, 1708, 1034, 21652, 53554, 11218, 1309, 5808, 1517, 1327, 52680, 2929, 19114, 134593, 1480,
        1065, 1276, 43566, 1044, 21666, 1121, 21185, 4313, 1327, 20914, 205240, 2473, 12041, 5993, 1460, 1913,
        54753, 1046, 1408, 9420, 4413, 1398, 1263, 9031, 4195, 20328, 43537, 1708, 1034, 21652, 53554, 11218,
        1309, 5808, 1517, 1327, 52680, 2929, 19114, 134593, 1480, 1065, 1276, 43566,
    ]
}
