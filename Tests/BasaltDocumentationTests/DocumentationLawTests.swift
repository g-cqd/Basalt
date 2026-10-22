import Foundation
import Testing

/// The documentation law in `docs/WHITE-PAPER.md`, as tests. A rule nobody checks is a request.
@Suite("Documentation law")
struct DocumentationLawTests {
    typealias Layout = DocumentationLayout

    @Test func `the white paper is principles and stays under 200 lines`() {
        let paper = Layout.root.appendingPathComponent("WHITE-PAPER.md")
        #expect(FileManager.default.fileExists(atPath: paper.path))
        #expect(Layout.lineCount(of: paper) <= 200, "the white paper is capped; move history to the diary")
    }

    @Test func `a diary file stays under 256 lines`() {
        for file in Layout.files(in: "diary") {
            #expect(Layout.lineCount(of: file) <= 256, "\(file.lastPathComponent): roll over to a new file")
        }
    }

    @Test func `a diary file is named for its date and sequence`() {
        for file in Layout.files(in: "diary") {
            let name = file.lastPathComponent
            let matches = name.range(of: #"^\d{4}-\d{2}-\d{2}-\d{2}\.md$"#, options: .regularExpression)
            #expect(matches != nil, "\(name) is not YYYY-MM-DD-NN.md")
        }
    }

    @Test func `decisions and work items are numbered without gaps or repeats`() {
        for directory in ["adr", "roadmap"] {
            let numbers = Layout.files(in: directory).map { Layout.number(of: $0) }
            #expect(!numbers.contains(nil), "every file in \(directory) is named NNNN-words.md")
            let present = numbers.compactMap { $0 }
            #expect(Set(present).count == present.count, "a number is used twice in \(directory)")
            #expect(
                present == Array(1 ... present.count),
                "\(directory) numbers run 0001 upward without a gap: \(present)")
        }
    }

    @Test func `an ADR declares a status, and a superseded one says by what`() {
        let allowed: Set<String> = ["proposed", "accepted", "superseded"]
        for file in Layout.files(in: "adr") {
            let name = file.lastPathComponent
            guard let front = Layout.frontMatter(of: file) else {
                Issue.record("\(name) has no front matter")
                continue
            }
            #expect(allowed.contains(front["status"] ?? ""), "\(name): status \(front["status"] ?? "missing")")
            #expect(front["date"]?.isEmpty == false, "\(name) has no date")
            if front["status"] == "superseded" {
                #expect(front["superseded-by"]?.isEmpty == false, "\(name) is superseded and does not say by what")
            }
        }
    }

    @Test func `a roadmap entry declares a status, and a blocked one says what blocks it`() {
        let allowed: Set<String> = ["pending", "blocked", "done"]
        for file in Layout.files(in: "roadmap") {
            let name = file.lastPathComponent
            guard let front = Layout.frontMatter(of: file) else {
                Issue.record("\(name) has no front matter")
                continue
            }
            #expect(allowed.contains(front["status"] ?? ""), "\(name): status \(front["status"] ?? "missing")")
            if front["status"] == "blocked" {
                #expect(front["blocked-by"]?.isEmpty == false, "\(name) is blocked and does not say by what")
            }
        }
    }

    @Test func `an ADR or roadmap entry opens with its own number and a title`() {
        for directory in ["adr", "roadmap"] {
            for file in Layout.files(in: directory) {
                let heading = Layout.text(of: file).split(separator: "\n").first { $0.hasPrefix("# ") }
                let number = Layout.number(of: file).map { Layout.padded($0) } ?? "?"
                #expect(
                    heading?.hasPrefix("# \(number) ") == true,
                    "\(file.lastPathComponent) should open with '# \(number) — title'")
            }
        }
    }

    // MARK: - Reconstructed specifications

    static let verdicts: Set<String> = [
        "HARDWARE-VERIFIED", "OBSERVED", "REFERENCE-CHECKED", "INFERRED", "UNKNOWN"
    ]

    @Test func `a specification declares its status and what it was verified on, and numbers without gaps`() {
        for area in Layout.domainAreas() {
            let files = Layout.files(in: "domain/\(area)")
            #expect(!files.isEmpty, "domain/\(area) is empty")
            let numbers = files.map { Layout.number(of: $0) }
            #expect(!numbers.contains(nil), "every file in domain/\(area) is named NNNN-words.md")
            #expect(numbers.compactMap { $0 } == Array(1 ... files.count), "domain/\(area) numbers have a gap")
            for file in files {
                let name = "\(area)/\(file.lastPathComponent)"
                let front = Layout.frontMatter(of: file)
                #expect(["draft", "reviewed"].contains(front?["status"] ?? ""), "\(name): status")
                #expect(front?["verified-on"]?.isEmpty == false, "\(name) does not say what it was verified on")
                let number = Layout.number(of: file).map { Layout.padded($0) } ?? "?"
                let heading = Layout.text(of: file).split(separator: "\n").first { $0.hasPrefix("# ") }
                #expect(heading?.hasPrefix("# \(number) ") == true, "\(name) should open with '# \(number) title'")
            }
        }
    }

    @Test func `every claim of a specification carries a verdict from the closed vocabulary`() {
        for area in Layout.domainAreas() {
            for file in Layout.files(in: "domain/\(area)") {
                let name = "\(area)/\(file.lastPathComponent)"
                let rows = Layout.claimRows(of: file)
                #expect(!rows.isEmpty, "\(name) states no claims in a Claim / Evidence / Verdict table")
                for row in rows {
                    let verdict = row.verdict.trimmingCharacters(in: CharacterSet(charactersIn: "* "))
                    #expect(Self.verdicts.contains(verdict), "\(name): claim \(row.claim) has verdict '\(verdict)'")
                    #expect(
                        !row.evidence.trimmingCharacters(in: .whitespaces).isEmpty,
                        "\(name): claim \(row.claim) has no evidence")
                }
            }
        }
    }
}
