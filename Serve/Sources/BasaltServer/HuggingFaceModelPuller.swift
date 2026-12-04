public import Foundation

/// Resolves and downloads GGUF checkpoints from Hugging Face Hub into `~/.cache/basalt/models`
/// (or `BASALT_MODEL_CACHE`), supporting specs like:
/// - `bartowski/SmolLM2-135M-Instruct-GGUF:SmolLM2-135M-Instruct-Q8_0.gguf`
/// - `Qwen/Qwen3-0.6B-GGUF` (auto-selects a preferred Q4_K_M / Q8_0 / first `.gguf` file via the HF tree API)
/// - `hf://owner/repo[:file.gguf]`
public enum HuggingFaceModelPuller {
    public struct PullResult: Sendable {
        public let repoID: String
        public let fileName: String
        public let localURL: URL
        public let wasCached: Bool
        public let byteCount: Int64
    }

    public enum PullError: Error, LocalizedError {
        case invalidSpec(String)
        case noGGUFFileFound(repo: String)
        case httpFailure(statusCode: Int, url: String)

        public var errorDescription: String? {
            switch self {
                case .invalidSpec(let spec):
                    "Invalid model spec '\(spec)'. Expected 'owner/repo' or 'owner/repo:file.gguf'."
                case .noGGUFFileFound(let repo):
                    "No .gguf file found in Hugging Face repository '\(repo)'."
                case .httpFailure(let code, let url):
                    "HTTP \(code) while fetching \(url)"
            }
        }
    }

    /// Default cache directory (`$BASALT_MODEL_CACHE` or `~/.cache/basalt/models`).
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

    /// Pulls `spec` from Hugging Face Hub into `cacheDir`, returning the local file URL.
    public static func pull(
        spec: String,
        cacheDir: URL = cacheDirectory(),
        onProgress: (@Sendable (String) -> Void)? = nil
    ) async throws -> PullResult {
        let (repo, requestedFile) = try parseSpec(spec)
        let fileName: String
        if let explicit = requestedFile, explicit.lowercased().hasSuffix(".gguf") {
            fileName = explicit
        } else {
            onProgress?("Listing GGUF files in \(repo)...")
            let files = try await listRepositoryFiles(repo: repo)
            guard let chosen = selectPreferredGGUF(from: files, filter: requestedFile) else {
                throw PullError.noGGUFFileFound(repo: repo)
            }
            fileName = chosen
        }

        let safeRepo = repo.replacingOccurrences(of: "/", with: "--")
        let destDir = cacheDir.appendingPathComponent(safeRepo, isDirectory: true)
        try FileManager.default.createDirectory(at: destDir, withIntermediateDirectories: true)
        let destURL = destDir.appendingPathComponent(
            URL(fileURLWithPath: fileName).lastPathComponent)

        if FileManager.default.fileExists(atPath: destURL.path),
            let attrs = try? FileManager.default.attributesOfItem(atPath: destURL.path),
            let size = attrs[.size] as? Int64, size > 0
        {
            return PullResult(
                repoID: repo, fileName: fileName, localURL: destURL,
                wasCached: true, byteCount: size)
        }

        let downloadURL = URL(
            string: "https://huggingface.co/\(repo)/resolve/main/\(fileName)")!
        onProgress?("Downloading \(downloadURL.absoluteString)...")
        var request = URLRequest(url: downloadURL)
        if let token = ProcessInfo.processInfo.environment["HF_TOKEN"], !token.isEmpty {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        let (tmpURL, response) = try await URLSession.shared.download(for: request)
        if let http = response as? HTTPURLResponse, !(200 ..< 300).contains(http.statusCode) {
            try? FileManager.default.removeItem(at: tmpURL)
            throw PullError.httpFailure(statusCode: http.statusCode, url: downloadURL.absoluteString)
        }
        if FileManager.default.fileExists(atPath: destURL.path) {
            try FileManager.default.removeItem(at: destURL)
        }
        try FileManager.default.moveItem(at: tmpURL, to: destURL)
        let attrs = try FileManager.default.attributesOfItem(atPath: destURL.path)
        let size = (attrs[.size] as? Int64) ?? 0
        return PullResult(
            repoID: repo, fileName: fileName, localURL: destURL,
            wasCached: false, byteCount: size)
    }

    private struct TreeEntry: Decodable {
        let path: String
    }

    private static func listRepositoryFiles(repo: String) async throws -> [String] {
        let url = URL(string: "https://huggingface.co/api/models/\(repo)/tree/main")!
        var request = URLRequest(url: url)
        if let token = ProcessInfo.processInfo.environment["HF_TOKEN"], !token.isEmpty {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        let (data, response) = try await URLSession.shared.data(for: request)
        if let http = response as? HTTPURLResponse, !(200 ..< 300).contains(http.statusCode) {
            throw PullError.httpFailure(statusCode: http.statusCode, url: url.absoluteString)
        }
        let entries = try JSONDecoder().decode([TreeEntry].self, from: data)
        return entries.map(\.path)
    }
}
