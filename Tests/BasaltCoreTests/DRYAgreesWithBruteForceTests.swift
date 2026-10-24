import Foundation
import Testing

@testable import BasaltCore

/// `DRYPenalty.apply` finds every repeat length with one Z-algorithm pass over the reversed context, clamped to the breaker limit.
/// This compares it with the definition: the repeat length at a position is the longest common suffix of the context up to that
/// position and of the whole context. A Z pass with a clamp is easy to get subtly wrong, and none of the wrong versions looks wrong.
///
/// The reference records a candidate even when its repeat is zero long (`?? -1`, not `?? 0`), because llama.cpp does: at an allowed
/// length of zero it penalises every token that follows another by `multiplier`. The first version of this reference, and the
/// implementation, both discarded those, so they agreed with each other and not with llama.cpp. This is a definition-based check; the
/// independent oracle is `DRYLlamaOracleTests`.
@Suite("DRY's linear pass agrees with the brute-force definition")
struct DRYAgreesWithBruteForceTests {
    private struct Random {
        var state: UInt64
        mutating func below(_ bound: Int) -> Int {
            state ^= state << 13
            state ^= state >> 7
            state ^= state << 17
            return Int(state % UInt64(bound))
        }
    }

    private func expected(_ penalty: DRYPenalty, history: [Int], rowSize: Int, limit: Int) -> [Float] {
        var row = [Float](repeating: 0, count: rowSize)
        let context = Array(history.suffix(max(0, penalty.window ?? history.count)))
        let count = context.count
        guard (penalty.window ?? 1) > 0, penalty.multiplier != 0, penalty.base >= 1, count > penalty.allowedLength,
            limit >= penalty.allowedLength
        else { return row }
        var longest: [Int: Int] = [:]
        for position in 0 ..< count - 1 {
            var length = 0
            while length <= position, context[position - length] == context[count - 1 - length] { length += 1 }
            length = min(length, limit)
            if length >= penalty.allowedLength, (longest[context[position + 1]] ?? -1) < length {
                longest[context[position + 1]] = length
            }
        }
        let ceiling = penalty.base > 1.000001 ? Int(88.7228391 / logf(penalty.base)) : 0
        for (token, length) in longest where token < rowSize {
            var exponent = length - penalty.allowedLength
            if ceiling > 0, exponent > ceiling { exponent = ceiling }
            row[token] -= penalty.multiplier * powf(penalty.base, Float(exponent))
        }
        return row
    }

    @Test func `without breakers, over many small contexts`() {
        var random = Random(state: 0x9E37_79B9_7F4A_7C15)
        for _ in 0 ..< 20_000 {
            let alphabet = 2 + random.below(4)
            let history = (0 ..< random.below(40)).map { _ in random.below(alphabet) }
            let penalty = DRYPenalty(
                multiplier: 1 + Float(random.below(3)), base: 1.25 + Float(random.below(4)) * 0.5,
                allowedLength: random.below(4), window: random.below(3) == 0 ? nil : random.below(50) - 3)
            var row = [Float](repeating: 0, count: alphabet + 1)
            penalty.apply(to: &row, history: history)
            let context = Array(history.suffix(max(0, penalty.window ?? history.count)))
            #expect(
                row == expected(penalty, history: history, rowSize: alphabet + 1, limit: context.count),
                "\(history) \(penalty)")
        }
    }
}
