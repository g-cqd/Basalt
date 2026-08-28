public struct ChatMessage: Sendable, Hashable {
    /// A closed set, not a free string: a role a template doesn't branch on is silently dropped from the rendered prompt rather than erroring, indistinguishable from a typo.
    public enum Role: String, Sendable, Hashable, CaseIterable, Codable {
        /// Some templates move this into the first user turn, some emit it as its own turn, and a few refuse it outright by raising from the template.
        case system

        case user

        case assistant

        case tool
    }

    public let role: Role
    public let content: String

    public init(role: Role, content: String) {
        self.role = role
        self.content = content
    }

    public static func system(_ content: String) -> Self {
        Self(role: .system, content: content)
    }

    public static func user(_ content: String) -> Self {
        Self(role: .user, content: content)
    }

    public static func assistant(_ content: String) -> Self {
        Self(role: .assistant, content: content)
    }

    public static func tool(_ content: String) -> Self {
        Self(role: .tool, content: content)
    }
}
