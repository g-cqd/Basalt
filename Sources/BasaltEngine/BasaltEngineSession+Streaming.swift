import BasaltCore
import Foundation

extension BasaltEngineSession {
    // MARK: - Tool Calling Codec

    static func renderToolPrompt(_ tools: [ToolDefinitionWire]) -> String {
        var lines: [String] = [
            "You have access to the following tools. To call a tool, emit:",
            "<tool_call>{\"name\":\"<tool_name>\",\"arguments\":{...}}</tool_call>",
            "Available tools:"
        ]
        for tool in tools {
            let fn = tool.function
            let desc = fn.description ?? ""
            let params = fn.parameters?.jsonString() ?? "{}"
            lines.append("- \(fn.name): \(desc) parameters=\(params)")
        }
        return lines.joined(separator: "\n")
    }

    public static func extractToolCalls(from text: String) -> [ToolCallWire] {
        var calls: [ToolCallWire] = []
        var cursor = text.startIndex
        let openTag = "<tool_call>"
        let closeTag = "</tool_call>"
        var index = 0
        while let openRange = text.range(of: openTag, range: cursor ..< text.endIndex),
            let closeRange = text.range(of: closeTag, range: openRange.upperBound ..< text.endIndex)
        {
            let body = text[openRange.upperBound ..< closeRange.lowerBound]
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if let data = body.data(using: .utf8),
                let parsed = try? JSONDecoder().decode(ParsedToolInvocation.self, from: data)
            {
                let argsJSON = parsed.arguments?.jsonString() ?? "{}"
                calls.append(
                    ToolCallWire(
                        id: "call_\(index)_\(UUID().uuidString.prefix(8))",
                        type: "function",
                        function: ToolFunctionWire(name: parsed.name, arguments: argsJSON)))
                index += 1
            }
            cursor = closeRange.upperBound
        }
        return calls
    }

    public static func stripToolCallTags(from text: String) -> String {
        var result = text
        let openTag = "<tool_call>"
        let closeTag = "</tool_call>"
        while let openRange = result.range(of: openTag),
            let closeRange = result.range(of: closeTag, range: openRange.upperBound ..< result.endIndex)
        {
            result.removeSubrange(openRange.lowerBound ..< closeRange.upperBound)
        }
        return result.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private struct ParsedToolInvocation: Decodable {
        let name: String
        let arguments: RawJSONValue?
    }

    static func processEmittedToken(
        _ token: Int,
        tokenizer: GGUFTokenizer,
        stopStrings: [String],
        rawAccumulated: inout String,
        pendingUTF8: inout [UInt8],
        emittedTokens: inout [Int]
    ) -> (keepGoing: Bool, piece: String) {
        let raw = tokenizer.tokenBytes(of: token, skipSpecial: true)
        emittedTokens.append(token)
        if !raw.isEmpty { pendingUTF8.append(contentsOf: raw) }
        let boundary = completeUTF8PrefixLength(of: pendingUTF8)
        guard boundary > 0 else { return (true, "") }
        var piece = String(decoding: pendingUTF8[..<boundary], as: UTF8.self)
        pendingUTF8.removeFirst(boundary)
        if rawAccumulated.isEmpty, tokenizer.stripsLeadingSpaceOnDecode, piece.hasPrefix(" ") {
            piece = String(piece.dropFirst())
        }
        guard !piece.isEmpty else { return (true, "") }
        let previousLen = rawAccumulated.count
        rawAccumulated += piece
        for stop in stopStrings where !stop.isEmpty {
            if let range = rawAccumulated.range(of: stop) {
                let prefix = String(rawAccumulated[..<range.lowerBound])
                let delta = prefix.count > previousLen ? String(prefix.dropFirst(previousLen)) : ""
                rawAccumulated = prefix
                return (false, delta)
            }
        }
        return (true, piece)
    }

    private static func completeUTF8PrefixLength(of bytes: [UInt8]) -> Int {
        guard !bytes.isEmpty else { return 0 }
        let end = bytes.count
        let limit = Swift.max(0, end - 4)
        var index = end - 1
        while index >= limit {
            let b = bytes[index]
            if b & 0b1100_0000 == 0b1000_0000 {
                index -= 1
                continue
            }
            let expected: Int
            switch b {
                case 0x00 ... 0x7F: expected = 1
                case 0xC2 ... 0xDF: expected = 2
                case 0xE0 ... 0xEF: expected = 3
                case 0xF0 ... 0xF4: expected = 4
                default: return end
            }
            return index + expected <= end ? end : index
        }
        return end
    }

    /// `room`: tokens the slot's cache can still take after the prompt. A completion longer than that
    /// would overrun a cache that refuses to evict, so `maxTokens` is cut to it and ends as `length`.
    func buildGenerationOptions(
        for request: GenerationRequest, room: Int = .max
    ) -> GenerationOptions {
        let resolved = samplingDefaults.resolve(
            topK: request.topK, topP: request.topP, minP: request.minP)
        let policy: SamplingPolicy =
            request.temperature <= 0
            ? .greedy
            : .configured(
                SamplingConfiguration(
                    temperature: request.temperature, topK: resolved.topK, topP: resolved.topP,
                    minP: resolved.minP, typicalP: request.typicalP, topNSigma: request.topNSigma))
        let effectiveRepetition =
            request.repetitionPenalty != 1.0
            ? request.repetitionPenalty : samplingDefaults.repetitionPenalty
        let penalties = RepetitionPenalties(
            repetition: effectiveRepetition,
            frequency: request.frequencyPenalty,
            presence: request.presencePenalty)
        let dry =
            request.dryMultiplier > 0
            ? DRYPenalty(
                multiplier: request.dryMultiplier, base: request.dryBase,
                allowedLength: request.dryAllowedLength)
            : .none
        let bias = request.logitBias.isEmpty ? LogitBias.none : LogitBias(request.logitBias)
        return GenerationOptions(
            maximumTokens: Swift.min(request.maxTokens, Swift.max(1, room)), policy: policy,
            penalties: penalties,
            seed: request.seed, stopTokens: tokenizer.stopTokens, logitBias: bias, dry: dry)
    }

    func isGreedyUnmodified(_ options: GenerationOptions) -> Bool {
        guard case .greedy = options.policy else { return false }
        return !options.penalties.isActive && !options.logitBias.isActive && !options.dry.isActive
    }
}
