import Foundation

/// The documentation directory as the documentation law describes it, read from disk.
///
/// Located from this file's own path, so the tests run from any working directory and from a verification
/// worktree. Nothing here parses Markdown: front matter is the lines between the first two `---` fences, and
/// everything else is counted, because the law is about shape.
enum DocumentationLayout {
    static let root = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()  // BasaltDocumentationTests
        .deletingLastPathComponent()  // Tests
        .deletingLastPathComponent()  // basalt
        .appendingPathComponent("docs")

    static func files(in directory: String) -> [URL] {
        let url = root.appendingPathComponent(directory)
        let names = (try? FileManager.default.contentsOfDirectory(atPath: url.path)) ?? []
        return names.filter { $0.hasSuffix(".md") }.sorted().map { url.appendingPathComponent($0) }
    }

    static func text(of file: URL) -> String {
        (try? String(contentsOf: file, encoding: .utf8)) ?? ""
    }

    static func lineCount(of file: URL) -> Int {
        text(of: file).split(separator: "\n", omittingEmptySubsequences: false).count
    }

    /// `key: value` pairs between the first two `---` lines, or `nil` when the file has no front matter.
    static func frontMatter(of file: URL) -> [String: String]? {
        let lines = text(of: file).split(separator: "\n", omittingEmptySubsequences: false)
        guard lines.first == "---", let end = lines.dropFirst().firstIndex(of: "---") else { return nil }
        var fields: [String: String] = [:]
        for line in lines[1 ..< end] {
            guard let colon = line.firstIndex(of: ":") else { continue }
            let key = String(line[..<colon]).trimmingCharacters(in: .whitespaces)
            let value = String(line[line.index(after: colon)...]).trimmingCharacters(in: .whitespaces)
            fields[key] = value
        }
        return fields
    }

    /// The leading number of `0007-name.md`, or `nil` when the name does not follow `NNNN-words.md`.
    static func number(of file: URL) -> Int? {
        let name = file.lastPathComponent
        guard name.count > 5, let number = Int(name.prefix(4)), name.dropFirst(4).first == "-" else {
            return nil
        }
        return number
    }

    /// `7` as `0007`.
    static func padded(_ number: Int) -> String {
        let digits = String(number)
        return String(repeating: "0", count: max(4 - digits.count, 0)) + digits
    }

    /// The subdirectories of `docs/domain`, one per reconstructed specification.
    static func domainAreas() -> [String] {
        let url = root.appendingPathComponent("domain")
        let names = (try? FileManager.default.contentsOfDirectory(atPath: url.path)) ?? []
        return names.filter { !$0.hasPrefix(".") }.sorted()
    }

    /// One row of a claims table: the claim's number, its evidence, its verdict.
    struct ClaimRow {
        let claim: String
        let evidence: String
        let verdict: String
    }

    /// The rows of every table whose header is `| # | Claim | Evidence | Verdict |`.
    static func claimRows(of file: URL) -> [ClaimRow] {
        var rows: [ClaimRow] = []
        var inTable = false
        for line in text(of: file).split(separator: "\n", omittingEmptySubsequences: false) {
            let cells = line.split(separator: "|", omittingEmptySubsequences: false)
                .map {
                    $0.trimmingCharacters(in: .whitespaces)
                }
            guard line.hasPrefix("|"), cells.count >= 6 else {
                inTable = false
                continue
            }
            if cells[1] == "#", cells[2] == "Claim", cells[3] == "Evidence", cells[4] == "Verdict" {
                inTable = true
                continue
            }
            guard inTable, !cells[1].hasPrefix("-") else { continue }
            rows.append(ClaimRow(claim: cells[1], evidence: cells[3], verdict: cells[4]))
        }
        return rows
    }
}
