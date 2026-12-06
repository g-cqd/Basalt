public import Foundation

/// Resolves, lists, and downloads GGUF checkpoints from Hugging Face Hub into a caller-chosen
/// directory (sandbox-safe: requires only the `com.apple.security.network.client` entitlement and
/// writes exclusively inside the destination directory you pass).
///
/// Supports specs like:
/// - `bartowski/SmolLM2-135M-Instruct-GGUF:SmolLM2-135M-Instruct-Q8_0.gguf`
/// - `Qwen/Qwen3-0.6B-GGUF` (auto-selects a preferred Q4_K_M / Q8_0 / first `.gguf` file)
/// - `hf://owner/repo[:file.gguf]`
public enum HuggingFaceModelPuller {
    /// Metadata for one GGUF checkpoint file advertised by a Hugging Face repository.
    public struct GGUFFileEntry: Sendable, Equatable, Hashable {
        public let path: String
        public let fileName: String
        public let sizeBytes: Int64
        public let quantisation: String?
        public let sha256: String?

        public init(
            path: String, fileName: String, sizeBytes: Int64,
            quantisation: String?, sha256: String?
        ) {
            self.path = path
            self.fileName = fileName
            self.sizeBytes = sizeBytes
            self.quantisation = quantisation
            self.sha256 = sha256
        }
    }

    /// Byte-level download progress snapshot delivered during `download(...)`.
    public struct DownloadProgress: Sendable, Equatable {
        public let bytesReceived: Int64
        public let totalBytes: Int64?
        public let resumedFromBytes: Int64

        public var fractionCompleted: Double? {
            guard let totalBytes, totalBytes > 0 else { return nil }
            return Swift.min(1.0, Double(bytesReceived) / Double(totalBytes))
        }
    }

    public struct PullResult: Sendable {
        public let repoID: String
        public let fileName: String
        public let localURL: URL
        public let wasCached: Bool
        public let byteCount: Int64
        public let sha256Verified: Bool

        public init(
            repoID: String, fileName: String, localURL: URL,
            wasCached: Bool, byteCount: Int64, sha256Verified: Bool = false
        ) {
            self.repoID = repoID
            self.fileName = fileName
            self.localURL = localURL
            self.wasCached = wasCached
            self.byteCount = byteCount
            self.sha256Verified = sha256Verified
        }
    }

    public enum PullError: Error, LocalizedError, Sendable {
        case invalidSpec(String)
        case noGGUFFileFound(repo: String)
        case httpFailure(statusCode: Int, url: String)
        case checksumMismatch(expected: String, actual: String)
        case cancelled

        public var errorDescription: String? {
            switch self {
                case .invalidSpec(let spec):
                    "Invalid model spec '\(spec)'. Expected 'owner/repo' or 'owner/repo:file.gguf'."
                case .noGGUFFileFound(let repo):
                    "No .gguf file found in Hugging Face repository '\(repo)'."
                case .httpFailure(let code, let url):
                    "HTTP \(code) while fetching \(url)"
                case .checksumMismatch(let expected, let actual):
                    "Downloaded file failed SHA-256 verification (expected \(expected.prefix(12))..., got \(actual.prefix(12))...)."
                case .cancelled:
                    "Download was cancelled."
            }
        }
    }

    /// Default CLI cache directory (`$BASALT_MODEL_CACHE` or `~/.cache/basalt/models`).
    /// Sandboxed apps should pass an explicit directory inside their app container instead.
    public static func cacheDirectory() -> URL {
        if let env = ProcessInfo.processInfo.environment["BASALT_MODEL_CACHE"], !env.isEmpty {
            return URL(fileURLWithPath: env, isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/basalt/models", isDirectory: true)
    }

    /// Parses `spec` into `(repoID, explicitFileName?)`.
    public static func parseSpec(_ raw: String) throws -> (repo: String, file: String?) {
        var cleaned = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if cleaned.hasPrefix("hf://") {
            cleaned = String(cleaned.dropFirst("hf://".count))
        }
        let parts = cleaned.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false)
        let repo = String(parts[0])
        let repoSegments = repo.split(separator: "/")
        guard repoSegments.count == 2, !repoSegments[0].isEmpty, !repoSegments[1].isEmpty else {
            throw PullError.invalidSpec(raw)
        }
        let file: String? =
            parts.count == 2 && !parts[1].isEmpty ? String(parts[1]) : nil
        return (repo, file)
    }

    /// Selects the preferred `.gguf` file from a repo file list when the caller didn't name one:
    /// prefers `Q4_K_M`, then `Q8_0`, then `Q4_0`, then the first `.gguf` file.
    public static func selectPreferredGGUF(from paths: [String], filter: String? = nil) -> String? {
        let ggufs = paths.filter { $0.lowercased().hasSuffix(".gguf") }.sorted()
        guard !ggufs.isEmpty else { return nil }
        if let filter, !filter.isEmpty {
            if let exact = ggufs.first(where: { $0 == filter || $0.hasSuffix("/\(filter)") }) {
                return exact
            }
            let lower = filter.lowercased()
            if let partial = ggufs.first(where: { $0.lowercased().contains(lower) }) {
                return partial
            }
        }
        for preferred in ["q4_k_m", "q8_0", "q4_0", "f16"] {
            if let hit = ggufs.first(where: { $0.lowercased().contains(preferred) }) {
                return hit
            }
        }
        return ggufs.first
    }

    /// Lists all `.gguf` files in a Hugging Face repository with file size, inferred quantisation,
    /// and LFS SHA-256 digest when published by Hub.
    public static func listGGUFFiles(
        repo: String,
        token: String? = nil,
        session: URLSession = .shared
    ) async throws -> [GGUFFileEntry] {
        let (cleanRepo, _) = try parseSpec(repo)
        guard let url = URL(string: "https://huggingface.co/api/models/\(cleanRepo)/tree/main") else {
            throw PullError.invalidSpec(repo)
        }
        var request = URLRequest(url: url)
        if let resolvedToken = resolveToken(token) {
            request.setValue("Bearer \(resolvedToken)", forHTTPHeaderField: "Authorization")
        }
        let (data, response) = try await session.data(for: request)
        if let http = response as? HTTPURLResponse, !(200 ..< 300).contains(http.statusCode) {
            throw PullError.httpFailure(statusCode: http.statusCode, url: url.absoluteString)
        }
        let entries = try JSONDecoder().decode([TreeEntry].self, from: data)
        return
            entries
            .filter { $0.path.lowercased().hasSuffix(".gguf") }
            .sorted { $0.path < $1.path }
            .map { entry in
                let fileName = URL(fileURLWithPath: entry.path).lastPathComponent
                let size = entry.lfs?.size ?? entry.size ?? 0
                return GGUFFileEntry(
                    path: entry.path,
                    fileName: fileName,
                    sizeBytes: size,
                    quantisation: inferQuantisation(from: fileName),
                    sha256: entry.lfs?.oid)
            }
    }

    private struct TreeEntry: Decodable {
        struct LFS: Decodable {
            let oid: String?
            let size: Int64?
        }
        let path: String
        let size: Int64?
        let lfs: LFS?
    }

    static func resolveToken(_ explicit: String?) -> String? {
        if let explicit, !explicit.isEmpty { return explicit }
        if let env = ProcessInfo.processInfo.environment["HF_TOKEN"], !env.isEmpty { return env }
        return nil
    }

    static func inferQuantisation(from fileName: String) -> String? {
        let upper = fileName.uppercased()
        let known = [
            "IQ4_XS", "IQ4_NL", "IQ3_XXS", "IQ3_S", "IQ2_XXS", "IQ2_XS", "IQ2_S",
            "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_0", "Q4_K_M", "Q4_K_S", "Q4_0",
            "Q3_K_M", "Q3_K_S", "Q2_K", "BF16", "F16", "FP16", "F32"
        ]
        for tag in known where upper.contains(tag) { return tag }
        return nil
    }
}
