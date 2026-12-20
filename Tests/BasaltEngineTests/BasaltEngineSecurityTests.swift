import Foundation
import Testing

@testable import BasaltEngine

/// Security regression tests for `HuggingFaceModelPuller` and `BasaltModelRegistry`:
/// - Path traversal & encoded traversal rejection in specs and relative paths
/// - Cross-origin redirect token stripping & HTTPS downgrade refusal (`SafeRedirectDelegate`)
/// - Destination containment (rejects dotfiles / `..` / symlink escapes)
/// - `BasaltModelRegistry.discoverModels(in:)` refuses symlinks pointing outside the model directory
@Suite("BasaltEngine security boundaries")
struct BasaltEngineSecurityTests {
    @Test func `parseSpec rejects traversal, encoded traversal, dotfiles, and malformed repos`() throws {
        let ok = try HuggingFaceModelPuller.parseSpec("hf://Qwen/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q8_0.gguf")
        #expect(ok.repo == "Qwen/Qwen3-0.6B-GGUF")
        #expect(ok.file == "Qwen3-0.6B-Q8_0.gguf")

        for bad in [
            "../evil/repo",
            "owner/../evil",
            ".hidden/repo",
            "owner/repo:../../etc/passwd",
            "owner/repo:%2e%2e/secret.gguf",
            "owner/repo:.hidden.gguf",
            "owner/repo:/abs/model.gguf",
            "owner/repo:a\\b.gguf"
        ] {
            #expect(throws: HuggingFaceModelPuller.PullError.self, "should reject \(bad)") {
                _ = try HuggingFaceModelPuller.parseSpec(bad)
            }
        }
    }

    @Test func `SafeRedirectDelegate strips Authorization on cross-origin redirects and refuses HTTP downgrade`() {
        let origin = URL(string: "https://huggingface.co/owner/repo/resolve/main/model.gguf")!

        // Cross-origin HTTPS redirect (e.g. CDN/S3) MUST strip Authorization & Cookie.
        var cdnReq = URLRequest(url: URL(string: "https://cas-bridge.xethub.hf.co/blob/123")!)
        cdnReq.setValue("Bearer hf_secret_token", forHTTPHeaderField: "Authorization")
        cdnReq.setValue("session=secret", forHTTPHeaderField: "Cookie")
        cdnReq.setValue("bytes=0-", forHTTPHeaderField: "Range")
        let sanitized = HuggingFaceModelPuller.SafeRedirectDelegate.sanitizedRedirect(from: origin, to: cdnReq)
        #expect(sanitized != nil)
        #expect(sanitized?.value(forHTTPHeaderField: "Authorization") == nil)
        #expect(sanitized?.value(forHTTPHeaderField: "Cookie") == nil)
        #expect(sanitized?.value(forHTTPHeaderField: "Range") == "bytes=0-")

        // Same-origin HTTPS redirect preserves Authorization.
        var sameReq = URLRequest(url: URL(string: "https://huggingface.co/api/other")!)
        sameReq.setValue("Bearer hf_secret_token", forHTTPHeaderField: "Authorization")
        let sameOut = HuggingFaceModelPuller.SafeRedirectDelegate.sanitizedRedirect(from: origin, to: sameReq)
        #expect(sameOut?.value(forHTTPHeaderField: "Authorization") == "Bearer hf_secret_token")

        // HTTPS -> HTTP downgrade MUST be refused.
        let httpReq = URLRequest(url: URL(string: "http://huggingface.co/downgraded")!)
        #expect(HuggingFaceModelPuller.SafeRedirectDelegate.sanitizedRedirect(from: origin, to: httpReq) == nil)
    }

    @Test func `BasaltModelRegistry.discoverModels rejects symlinks escaping modelDirectory`() throws {
        let fm = FileManager.default
        let base = fm.temporaryDirectory.appendingPathComponent("basalt-sec-\(UUID().uuidString)", isDirectory: true)
        let modelsDir = base.appendingPathComponent("models", isDirectory: true)
        let outsideDir = base.appendingPathComponent("outside", isDirectory: true)
        defer { try? fm.removeItem(at: base) }
        try fm.createDirectory(at: modelsDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: outsideDir, withIntermediateDirectories: true)

        // Legitimate model inside modelsDir
        let safeModel = modelsDir.appendingPathComponent("safe.gguf")
        try Data("GGUF".utf8).write(to: safeModel)

        // Symlink inside modelsDir pointing to a file outside modelsDir
        let outsideModel = outsideDir.appendingPathComponent("secret.gguf")
        try Data("GGUF".utf8).write(to: outsideModel)
        let escapeLink = modelsDir.appendingPathComponent("escape.gguf")
        try fm.createSymbolicLink(at: escapeLink, withDestinationURL: outsideModel)

        let discovered = BasaltModelRegistry.discoverModels(in: modelsDir)
        #expect(discovered["safe"] != nil)
        #expect(discovered["escape"] == nil, "symlink escaping modelDirectory MUST be rejected")
    }
}
