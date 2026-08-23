/// One turn of a conversation, as a chat template consumes it.
///
/// Two fields because that is what every template in circulation reads. The
/// wider shapes — tool calls, images, per-part content arrays — are deliberately
/// absent: modelling them would mean a `[String: Any]` reaching the Jinja
/// context, which is the dictionary-of-anything this package refuses everywhere
/// else, and no part of the engine can act on them yet.
public struct ChatMessage: Sendable, Hashable {
    /// Who is speaking.
    ///
    /// A closed set rather than a free string, because a role a template does
    /// not branch on is silently dropped from the prompt — the message simply
    /// does not appear — and a typo is indistinguishable from a model that
    /// ignored an instruction.
    public enum Role: String, Sendable, Hashable, CaseIterable, Codable {
        /// Standing instructions. Some templates move it into the first user
        /// turn, some emit it as its own turn, and a few refuse it outright by
        /// raising from the template.
        case system

        /// The person.
        case user

        /// The model.
        case assistant

        /// A tool's result, fed back for the model to read.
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
