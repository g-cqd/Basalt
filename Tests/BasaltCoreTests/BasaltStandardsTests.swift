import Foundation
import Testing

/// Mechanical source standards mirrored from Ask (`SourceStandardsTests`):
/// - Every `@unchecked Sendable` declaration in `Sources/` and `Tests/` must carry a `SAFETY:` justification.
/// - Legacy lock primitives (`NSLock`, `NSRecursiveLock`, `os_unfair_lock`) are banned in favor of `Synchronization.Mutex`.
@Suite("Basalt source standards")
struct BasaltStandardsTests {
    private static let repositoryRoot: URL = {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()  // BasaltCoreTests
            .deletingLastPathComponent()  // Tests
            .deletingLastPathComponent()  // repository root
    }()

    private static func swiftFiles(in subdir: String) -> [URL] {
        let dir = repositoryRoot.appendingPathComponent(subdir, isDirectory: true)
        guard
            let enumerator = FileManager.default.enumerator(
                at: dir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
        else { return [] }
        return enumerator.compactMap { $0 as? URL }
            .filter { $0.pathExtension == "swift" && !$0.lastPathComponent.hasPrefix("BasaltStandards") }
            .sorted { $0.path < $1.path }
    }

    private static func isComment(_ line: Substring) -> Bool {
        let trimmed = line.drop(while: { $0 == " " || $0 == "\t" })
        return trimmed.hasPrefix("//") || trimmed.hasPrefix("*") || trimmed.hasPrefix("/*")
    }

    private static func hasSafetyComment(_ lines: [Substring], at index: Int) -> Bool {
        if lines[index].contains("SAFETY:") { return true }
        var cursor = index - 1
        while cursor >= 0 {
            let trimmed = lines[cursor].drop(while: { $0 == " " || $0 == "\t" })
            if trimmed.hasPrefix("@") {
                cursor -= 1
                continue
            }
            guard isComment(lines[cursor]) else { break }
            if lines[cursor].contains("SAFETY:") { return true }
            cursor -= 1
        }
        return false
    }

    @Test func `every unchecked Sendable carries a SAFETY comment`() throws {
        var offenders: [String] = []
        for file in Self.swiftFiles(in: "Sources") + Self.swiftFiles(in: "Tests") {
            let lines = try String(contentsOf: file, encoding: .utf8)
                .split(separator: "\n", omittingEmptySubsequences: false)
            for (index, line) in lines.enumerated()
            where !Self.isComment(line) && line.contains("@unchecked Sendable") {
                if !Self.hasSafetyComment(lines, at: index) {
                    let rel = file.path.replacingOccurrences(of: Self.repositoryRoot.path + "/", with: "")
                    offenders.append("\(rel):\(index + 1)")
                }
            }
        }
        #expect(offenders.isEmpty, "Unannotated @unchecked Sendable: \(offenders)")
    }

    @Test(arguments: ["NSLock", "NSRecursiveLock", "os_unfair_lock"])
    func `legacy lock primitives are absent from shipped sources`(construct: String) throws {
        var offenders: [String] = []
        for file in Self.swiftFiles(in: "Sources") {
            let lines = try String(contentsOf: file, encoding: .utf8)
                .split(separator: "\n", omittingEmptySubsequences: false)
            for (index, line) in lines.enumerated() where !Self.isComment(line) && line.contains(construct) {
                let rel = file.path.replacingOccurrences(of: Self.repositoryRoot.path + "/", with: "")
                offenders.append("\(rel):\(index + 1)")
            }
        }
        #expect(offenders.isEmpty, "Banned construct \(construct): \(offenders)")
    }
}
