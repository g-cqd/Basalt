import func Foundation.logf
import func Foundation.sqrtf

extension SamplingConfiguration {
    /// Top-n-sigma: logits below `max - n * σ` become `-infinity`, where σ is the population standard deviation of the logits that
    /// are not already banned. A pure function of the row, so a draft and a target that see the same logits keep the same set.
    func maskedByStandardDeviation(_ logits: [Float]) -> [Float] {
        guard let topNSigma, topNSigma > 0, logits.count > 1 else { return logits }
        var largest = -Float.infinity
        var sum: Float = 0
        var candidates = 0
        for value in logits where value != -.infinity {
            largest = Swift.max(largest, value)
            sum += value
            candidates += 1
        }
        guard candidates > 0, largest.isFinite else { return logits }
        let mean = sum / Float(candidates)
        var squares: Float = 0
        for value in logits where value != -.infinity { squares += (value - mean) * (value - mean) }
        let floor = largest - topNSigma * sqrtf(squares / Float(candidates))
        return logits.map { $0 < floor ? -.infinity : $0 }
    }

    /// Locally typical sampling on a distribution that sums to one, leaving the survivors renormalised. Ties in typicality break by
    /// the lower identifier, so the result is reproducible; a token with no mass is never a candidate.
    func keepTypical(_ probabilities: inout [Float]) {
        guard let typicalP, typicalP > 0, typicalP < 1, probabilities.count > 1 else { return }
        var entropy: Float = 0
        for value in probabilities where value > 0 { entropy -= value * logf(value) }
        var scored: [(index: Int, score: Float)] = []
        scored.reserveCapacity(probabilities.count)
        for index in probabilities.indices where probabilities[index] > 0 {
            scored.append((index, abs(-logf(probabilities[index]) - entropy)))
        }
        scored.sort { $0.score == $1.score ? $0.index < $1.index : $0.score < $1.score }
        var cumulative: Float = 0
        var keep = scored.count
        for (rank, candidate) in scored.enumerated() {
            cumulative += probabilities[candidate.index]
            if cumulative > typicalP {
                keep = rank + 1
                break
            }
        }
        guard keep < scored.count else { return }
        var survivors = [Float](repeating: 0, count: probabilities.count)
        var total: Float = 0
        for candidate in scored[..<keep] {
            survivors[candidate.index] = probabilities[candidate.index]
            total += probabilities[candidate.index]
        }
        guard total > 0 else { return }
        for index in survivors.indices { survivors[index] /= total }
        probabilities = survivors
    }
}
