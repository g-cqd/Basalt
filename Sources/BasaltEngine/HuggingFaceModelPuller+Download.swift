import CryptoKit
public import Foundation

extension HuggingFaceModelPuller {
    /// Downloads a specific `.gguf` file into a caller-chosen `destinationDirectory` with:
    /// - Automatic HTTP `Range` resume via a sibling `.part` file inside `destinationDirectory`
    /// - Byte-level progress callbacks (`DownloadProgress`)
    /// - Native Swift `Task` cancellation (preserves `.part` for subsequent resume)
    /// - Optional SHA-256 integrity verification before atomic rename to final destination.
    public static func download(
        repo: String,
        filePath: String,
        to destinationDirectory: URL,
        token: String? = nil,
        expectedSHA256: String? = nil,
        verifyChecksum: Bool = true,
        session: URLSession = .shared,
        onProgress: (@Sendable (DownloadProgress) -> Void)? = nil
    ) async throws -> PullResult {
        let (cleanRepo, _) = try parseSpec(repo)
        try FileManager.default.createDirectory(
            at: destinationDirectory, withIntermediateDirectories: true)
        let localName = URL(fileURLWithPath: filePath).lastPathComponent
        let destURL = destinationDirectory.appendingPathComponent(localName)
        let partURL = destinationDirectory.appendingPathComponent(localName + ".part")

        if let cached = try checkCachedFile(
            destURL: destURL, repo: cleanRepo, filePath: filePath,
            expectedSHA256: expectedSHA256, verifyChecksum: verifyChecksum, onProgress: onProgress)
        {
            return cached
        }

        let downloadURL = try makeResolveURL(repo: cleanRepo, filePath: filePath)
        let existingPart = fileByteSize(at: partURL)
        let request = makeDownloadRequest(url: downloadURL, token: token, resumeOffset: existingPart)
        let (bytes, response) = try await session.bytes(for: request)
        let (resumed, expectedTotal) = try validateDownloadResponse(
            response, url: downloadURL, existingPart: existingPart, partURL: partURL)
        let written = try await streamBytesToDisk(
            bytes, partURL: partURL, startOffset: resumed ? existingPart : 0,
            expectedTotal: expectedTotal, onProgress: onProgress)
        let shaVerified = try verifyDownloadedFile(
            partURL: partURL, expectedSHA256: expectedSHA256, verifyChecksum: verifyChecksum)

        if FileManager.default.fileExists(atPath: destURL.path) {
            try FileManager.default.removeItem(at: destURL)
        }
        try FileManager.default.moveItem(at: partURL, to: destURL)
        return PullResult(
            repoID: cleanRepo, fileName: filePath, localURL: destURL,
            wasCached: false, byteCount: written, sha256Verified: shaVerified)
    }

    /// Convenience CLI pull helper: resolves `spec` (auto-selecting a preferred quant when omitted)
    /// and downloads into `cacheDir/<owner>--<repo>/`.
    public static func pull(
        spec: String,
        cacheDir: URL = cacheDirectory(),
        token: String? = nil,
        onProgress: (@Sendable (String) -> Void)? = nil
    ) async throws -> PullResult {
        let (repo, requestedFile) = try parseSpec(spec)
        onProgress?("Listing GGUF files in \(repo)...")
        let entries = try await listGGUFFiles(repo: repo, token: token)
        let chosenEntry: GGUFFileEntry?
        if let explicit = requestedFile, explicit.lowercased().hasSuffix(".gguf") {
            chosenEntry = entries.first { $0.path == explicit || $0.fileName == explicit }
        } else {
            guard
                let chosenPath = selectPreferredGGUF(
                    from: entries.map(\.path), filter: requestedFile)
            else {
                throw PullError.noGGUFFileFound(repo: repo)
            }
            chosenEntry = entries.first { $0.path == chosenPath }
        }

        let filePath = chosenEntry?.path ?? requestedFile ?? ""
        guard !filePath.isEmpty else { throw PullError.noGGUFFileFound(repo: repo) }
        let safeRepo = repo.replacingOccurrences(of: "/", with: "--")
        let destDir = cacheDir.appendingPathComponent(safeRepo, isDirectory: true)
        onProgress?("Downloading \(repo)/\(filePath)...")
        return try await download(
            repo: repo,
            filePath: filePath,
            to: destDir,
            token: token,
            expectedSHA256: chosenEntry?.sha256,
            verifyChecksum: true)
    }

    /// Computes the lowercase hexadecimal SHA-256 digest of a file on disk using streaming chunks.
    public static func computeSHA256(of url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while let data = try handle.read(upToCount: 1024 * 1024), !data.isEmpty {
            hasher.update(data: data)
        }
        let hexChars = Array("0123456789abcdef".utf8)
        var out: [UInt8] = []
        out.reserveCapacity(64)
        for byte in hasher.finalize() {
            out.append(hexChars[Int(byte >> 4)])
            out.append(hexChars[Int(byte & 0x0F)])
        }
        return String(decoding: out, as: UTF8.self)
    }

    private static func checkCachedFile(
        destURL: URL, repo: String, filePath: String,
        expectedSHA256: String?, verifyChecksum: Bool,
        onProgress: (@Sendable (DownloadProgress) -> Void)?
    ) throws -> PullResult? {
        let size = fileByteSize(at: destURL)
        guard size > 0 else { return nil }
        var verified = false
        if verifyChecksum, let expectedSHA256, !expectedSHA256.isEmpty {
            let actual = try computeSHA256(of: destURL)
            guard actual.lowercased() == expectedSHA256.lowercased() else {
                try? FileManager.default.removeItem(at: destURL)
                return nil
            }
            verified = true
        }
        onProgress?(DownloadProgress(bytesReceived: size, totalBytes: size, resumedFromBytes: size))
        return PullResult(
            repoID: repo, fileName: filePath, localURL: destURL,
            wasCached: true, byteCount: size, sha256Verified: verified)
    }

    private static func makeResolveURL(repo: String, filePath: String) throws -> URL {
        guard let encodedPath = filePath.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed),
            let url = URL(string: "https://huggingface.co/\(repo)/resolve/main/\(encodedPath)")
        else {
            throw PullError.invalidSpec("\(repo):\(filePath)")
        }
        return url
    }

    private static func makeDownloadRequest(url: URL, token: String?, resumeOffset: Int64) -> URLRequest {
        var request = URLRequest(url: url)
        if let resolvedToken = resolveToken(token) {
            request.setValue("Bearer \(resolvedToken)", forHTTPHeaderField: "Authorization")
        }
        if resumeOffset > 0 {
            request.setValue("bytes=\(resumeOffset)-", forHTTPHeaderField: "Range")
        }
        return request
    }

    private static func validateDownloadResponse(
        _ response: URLResponse, url: URL, existingPart: Int64, partURL: URL
    ) throws -> (resumed: Bool, expectedTotal: Int64?) {
        guard let http = response as? HTTPURLResponse else {
            throw PullError.httpFailure(statusCode: 0, url: url.absoluteString)
        }
        let resumed: Bool
        if http.statusCode == 206, existingPart > 0 {
            resumed = true
        } else if (200 ..< 300).contains(http.statusCode) {
            resumed = false
            if FileManager.default.fileExists(atPath: partURL.path) {
                try? FileManager.default.removeItem(at: partURL)
            }
        } else {
            throw PullError.httpFailure(statusCode: http.statusCode, url: url.absoluteString)
        }
        let base: Int64 = resumed ? existingPart : 0
        let total: Int64? =
            http.expectedContentLength > 0 ? (base + http.expectedContentLength) : nil
        return (resumed, total)
    }

    private static func streamBytesToDisk(
        _ bytes: URLSession.AsyncBytes, partURL: URL, startOffset: Int64, expectedTotal: Int64?,
        onProgress: (@Sendable (DownloadProgress) -> Void)?
    ) async throws -> Int64 {
        if startOffset == 0 { FileManager.default.createFile(atPath: partURL.path, contents: nil) }
        let handle = try FileHandle(forWritingTo: partURL)
        defer { try? handle.close() }
        if startOffset > 0 { try handle.seekToEnd() }

        var written = startOffset
        var chunk = Data()
        let flushSize = 256 * 1024
        chunk.reserveCapacity(flushSize)

        do {
            for try await byte in bytes {
                if Task.isCancelled { throw PullError.cancelled }
                chunk.append(byte)
                if chunk.count >= flushSize {
                    try handle.write(contentsOf: chunk)
                    written += Int64(chunk.count)
                    chunk.removeAll(keepingCapacity: true)
                    onProgress?(
                        DownloadProgress(
                            bytesReceived: written, totalBytes: expectedTotal,
                            resumedFromBytes: startOffset))
                }
            }
            if !chunk.isEmpty {
                try handle.write(contentsOf: chunk)
                written += Int64(chunk.count)
            }
        } catch is CancellationError {
            throw PullError.cancelled
        }

        try handle.synchronize()
        try handle.close()
        onProgress?(
            DownloadProgress(
                bytesReceived: written, totalBytes: expectedTotal ?? written,
                resumedFromBytes: startOffset))
        return written
    }

    private static func verifyDownloadedFile(
        partURL: URL, expectedSHA256: String?, verifyChecksum: Bool
    ) throws -> Bool {
        guard verifyChecksum, let expectedSHA256, !expectedSHA256.isEmpty else { return false }
        let actual = try computeSHA256(of: partURL)
        guard actual.lowercased() == expectedSHA256.lowercased() else {
            try? FileManager.default.removeItem(at: partURL)
            throw PullError.checksumMismatch(expected: expectedSHA256, actual: actual)
        }
        return true
    }

    private static func fileByteSize(at url: URL) -> Int64 {
        guard FileManager.default.fileExists(atPath: url.path),
            let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
            let size = attrs[.size] as? Int64
        else { return 0 }
        return size
    }
}
