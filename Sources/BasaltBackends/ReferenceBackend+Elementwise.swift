public import BasaltCore

import func Foundation.cosf
import func Foundation.erff
import func Foundation.expf
import func Foundation.powf
import func Foundation.sinf
import func Foundation.tanhf

extension ReferenceBackend {
    public func rmsNorm(
        _ request: NormalisationRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let rowLength = request.rowLength
        let values = try Self.materialise(request.input)
        guard output.elementCount == values.count, output.dataType == .float32 else {
            throw EngineError.shapeMismatch(
                expected: [values.count], actual: [output.elementCount])
        }
        var gain: [Float]?
        if let source = request.gain { gain = try Self.materialise(source) }
        guard rowLength > 0 else { return }
        let epsilon = request.epsilon
        let rows = values.count / rowLength
        if AlBasaltBridge.isAvailable, rowLength <= 1_048_576, let gain, gain.count >= rowLength {
            var rowOut = [Float](repeating: 0, count: rowLength)
            var allOk = true
            for row in 0 ..< rows {
                let base = row * rowLength
                let slice = Array(values[base ..< (base + rowLength)])
                guard AlBasaltBridge.rmsNorm(input: slice, weights: gain, epsilon: epsilon, into: &rowOut) else {
                    allOk = false
                    break
                }
                output.withMutableSpan(of: Float.self) { destination in
                    for index in 0 ..< rowLength { destination[base + index] = rowOut[index] }
                }
            }
            if allOk { return }
        }

        output.withMutableSpan(of: Float.self) { destination in
            for row in 0 ..< (values.count / rowLength) {
                let base = row * rowLength
                var sumOfSquares: Float = 0
                for index in 0 ..< rowLength {
                    sumOfSquares += values[base + index] * values[base + index]
                }
                let scale = 1 / (sumOfSquares / Float(rowLength) + epsilon).squareRoot()
                for index in 0 ..< rowLength {
                    destination[base + index] =
                        values[base + index] * scale * (gain?[index] ?? 1)
                }
            }
        }
    }

    public func softmax(
        _ request: SoftmaxRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let rowLength = request.rowLength
        let values = try Self.materialise(request.input)
        guard output.elementCount == values.count, output.dataType == .float32 else {
            throw EngineError.shapeMismatch(
                expected: [values.count], actual: [output.elementCount])
        }
        guard rowLength > 0 else { return }
        let scale = request.scale
        let causalOffset = request.causalOffset
        let cap = request.softcap
        let reciprocal = cap.map { 1 / $0 } ?? 1

        @inline(__always)
        func score(_ raw: Float) -> Float {
            let scaled = raw * scale
            guard let cap else { return scaled }
            return cap * tanhf(scaled * reciprocal)
        }

        output.withMutableSpan(of: Float.self) { destination in
            for row in 0 ..< (values.count / rowLength) {
                let base = row * rowLength
                let limit = causalOffset.map { min(rowLength, row + $0 + 1) } ?? rowLength
                var maximum = -Float.infinity
                for index in 0 ..< limit {
                    maximum = max(maximum, score(values[base + index]))
                }
                var total: Float = 0
                for index in 0 ..< limit {
                    let weight = expf(score(values[base + index]) - maximum)
                    destination[base + index] = weight
                    total += weight
                }
                let normaliser = total > 0 ? 1 / total : 0
                for index in 0 ..< limit {
                    destination[base + index] *= normaliser
                }
                for index in limit ..< rowLength {
                    destination[base + index] = 0
                }
            }
        }
    }

    public func rotaryEmbedding(
        _ request: RotaryRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let values = try Self.materialise(request.input)
        guard output.elementCount == values.count, output.dataType == .float32 else {
            throw EngineError.shapeMismatch(
                expected: [values.count], actual: [output.elementCount])
        }
        let headDimension = request.headDimension
        let half = headDimension / 2
        let theta = request.theta
        let pairing = request.pairing
        let positions = request.positions
        let headCount = request.headCount
        let frequencies =
            request.inverseFrequencies
            ?? (0 ..< half).map { 1 / powf(theta, Float(2 * $0) / Float(headDimension)) }

        output.withMutableSpan(of: Float.self) { destination in
            for (positionIndex, position) in positions.enumerated() {
                for head in 0 ..< headCount {
                    let base = (positionIndex * headCount + head) * headDimension
                    for pair in 0 ..< half {
                        let angle = Float(position) * frequencies[pair]
                        let cosine = cosf(angle)
                        let sine = sinf(angle)
                        let (first, second) =
                            switch pairing {
                                case .interleaved: (base + 2 * pair, base + 2 * pair + 1)
                                case .halved: (base + pair, base + pair + half)
                            }
                        let x = values[first]
                        let y = values[second]
                        destination[first] = x * cosine - y * sine
                        destination[second] = x * sine + y * cosine
                    }
                }
            }
        }
    }

    public func activation(
        _ request: ActivationRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let values = try Self.materialise(request.input)
        guard output.elementCount == values.count, output.dataType == .float32 else {
            throw EngineError.shapeMismatch(
                expected: [values.count], actual: [output.elementCount])
        }
        var gate: [Float]?
        if let source = request.gate { gate = try Self.materialise(source) }
        let kind = request.kind

        output.withMutableSpan(of: Float.self) { destination in
            for index in 0 ..< values.count {
                let argument = gate?[index] ?? values[index]
                let activated = Self.apply(kind, argument)
                destination[index] = gate == nil ? activated : activated * values[index]
            }
        }
    }

    static func apply(_ kind: ActivationFunction, _ x: Float) -> Float {
        switch kind {
            case .silu: x / (1 + expf(-x))
            case .gelu: 0.5 * x * (1 + erff(x * 0.707_106_78))
            case .geluTanh:
                0.5 * x * (1 + tanhf(0.797_884_56 * (x + 0.044_715 * x * x * x)))
        }
    }
}
