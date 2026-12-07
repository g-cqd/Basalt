import Foundation

/// Separates a reasoning model's streamed output into its reasoning and its answer, as the text arrives.
///
/// The tags arrive split across decode steps, so a piece ending in `</th` is held back until the next one
/// says whether it closes the block; nothing that could be part of a tag is released early. Newlines
/// next to the tags are dropped, as the templates strip them when they render a past turn: the
/// reasoning loses its leading and trailing newlines, the answer its leading ones.
///
/// One block, first: a model that writes anything other than whitespace before `<think>` is answering
/// without reasoning, and every later tag is answer text. Feeding the same text in any number of pieces
/// produces the same concatenated output.
public struct ReasoningSplitter: Sendable {
    public enum Phase: Sendable, Equatable {
        /// Nothing but whitespace yet, and the block may still open.
        case awaitingOpen
        case reasoning
        case answering
    }

    /// What one fed piece released.
    public struct Delta: Sendable, Equatable {
        public var reasoning: String
        public var content: String

        public init(reasoning: String = "", content: String = "") {
            self.reasoning = reasoning
            self.content = content
        }

        public var isEmpty: Bool { reasoning.isEmpty && content.isEmpty }
    }

    public let format: ReasoningFormat
    public private(set) var phase: Phase
    /// Text not yet released: leading whitespace, a possible tag prefix, or trailing newlines.
    private var pending = ""
    /// Whether the current segment has released nothing yet, so its leading newlines are still dropped.
    private var atSegmentStart = true

    /// `startsInsideReasoning` when the prompt ended inside an opened block (``ReasoningFormat/opensInPrompt``
    /// with thinking on): the model's output then has no opening tag.
    public init(format: ReasoningFormat, startsInsideReasoning: Bool) {
        self.format = format
        self.phase = startsInsideReasoning ? .reasoning : .awaitingOpen
    }

    /// Separates `text` in one call.
    public static func split(
        _ text: String, format: ReasoningFormat, startsInsideReasoning: Bool
    ) -> Delta {
        var splitter = ReasoningSplitter(format: format, startsInsideReasoning: startsInsideReasoning)
        var delta = splitter.feed(text)
        let tail = splitter.finish()
        delta.reasoning += tail.reasoning
        delta.content += tail.content
        return delta
    }

    public mutating func feed(_ text: String) -> Delta {
        pending += text
        var delta = Delta()
        while true {
            switch phase {
                case .awaitingOpen:
                    guard awaitOpen() else { return delta }
                case .reasoning:
                    guard reason(into: &delta) else { return delta }
                case .answering:
                    answer(into: &delta)
                    return delta
            }
        }
    }

    /// Releases whatever is held at the end of the output: an unclosed block's reasoning, a tag prefix
    /// that never completed.
    public mutating func finish() -> Delta {
        var delta = Delta()
        switch phase {
            case .awaitingOpen:
                let content = String(pending.drop { $0.isWhitespace })
                delta.content = content
            case .reasoning:
                if atSegmentStart { dropLeadingNewlines() }
                delta.reasoning = String(pending.reversed().drop { $0.isNewline }.reversed())
            case .answering:
                if atSegmentStart { dropLeadingNewlines() }
                delta.content = pending
        }
        pending = ""
        return delta
    }

    /// Whether the phase changed and the loop should look at `pending` again.
    private mutating func awaitOpen() -> Bool {
        let unindented = pending.drop { $0.isWhitespace }
        if unindented.hasPrefix(format.openTag) {
            pending = String(unindented.dropFirst(format.openTag.count))
            phase = .reasoning
            atSegmentStart = true
            return true
        }
        if unindented.isEmpty || format.openTag.hasPrefix(unindented) { return false }
        phase = .answering
        atSegmentStart = true
        return true
    }

    /// Whether the block closed and the loop should look at `pending` again.
    private mutating func reason(into delta: inout Delta) -> Bool {
        if atSegmentStart {
            dropLeadingNewlines()
            guard !pending.isEmpty else { return false }
            atSegmentStart = false
        }
        if let close = pending.range(of: format.closeTag) {
            let body = pending[..<close.lowerBound]
            delta.reasoning += String(body.reversed().drop { $0.isNewline }.reversed())
            pending = String(pending[close.upperBound...])
            phase = .answering
            atSegmentStart = true
            return true
        }
        let held = heldTail()
        delta.reasoning += String(pending.dropLast(held))
        pending = String(pending.suffix(held))
        return false
    }

    private mutating func answer(into delta: inout Delta) {
        if atSegmentStart {
            dropLeadingNewlines()
            guard !pending.isEmpty else { return }
            atSegmentStart = false
        }
        delta.content += pending
        pending = ""
    }

    /// Characters at the end of `pending` that a later piece could turn into the closing tag or into
    /// newlines the tag would strip: the longest suffix that is a proper prefix of the tag, and the run of
    /// newlines before it.
    private func heldTail() -> Int {
        let tag = Array(format.closeTag)
        let characters = Array(pending)
        var partial = 0
        for length in stride(from: Swift.min(tag.count - 1, characters.count), to: 0, by: -1)
        where Array(characters.suffix(length)) == Array(tag.prefix(length)) {
            partial = length
            break
        }
        var held = partial
        while held < characters.count, characters[characters.count - held - 1].isNewline {
            held += 1
        }
        return held
    }

    private mutating func dropLeadingNewlines() {
        pending = String(pending.drop { $0.isNewline })
    }
}
