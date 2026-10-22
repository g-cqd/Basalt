import Foundation
import Testing

/// Real model files this suite validates against.
///
/// Kept outside the repository — a 100 MB checkpoint has no place in git — and
/// discovered rather than required, so the suite still builds and mostly runs
/// on a machine that has not fetched them. A test that needs one skips with a
/// message naming the file, which is more useful than a green run that quietly
/// tested nothing.
enum ModelFixtures {
    /// Where the harness puts downloaded models.
    static let directory = URL(fileURLWithPath: "/tmp/basalt-models")

    /// Six quantisations of the same 135M model.
    ///
    /// Six of one model rather than one of six models on purpose: the tensors
    /// are the same weights at different bit rates, so dequantising each and
    /// comparing against the fp16 build validates every block layout against a
    /// known answer without needing llama.cpp in the loop.
    static func gguf(_ quantisation: String) -> URL {
        directory.appendingPathComponent("SmolLM2-135M-Instruct-\(quantisation).gguf")
    }

    static var allGGUFQuantisations: [String] {
        ["Q4_0", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "f16"]
    }

    /// A real Gemma, for the terms no llama-shaped checkpoint exercises.
    ///
    /// Gemma 1 rather than a later one because it is the only member of the
    /// family this runtime does not refuse: Gemma 2 and Gemma 3 attend over a
    /// sliding window, which is named and declined, and the Gemma 4 on this
    /// machine varies its head width by layer. What a Gemma 1 does exercise and
    /// nothing else here does is the `sqrt(d)` embedding scale, the
    /// tanh-approximated GeLU, the halved rotary pairing and multi-query
    /// attention at a head width of 256.
    static var gemma: URL {
        directory.appendingPathComponent("gemma-2b-it-q4_k_m.gguf")
    }

    /// An MLX 4-bit export, in the Hugging Face cache layout.
    static var mlxDirectory: URL? {
        let cache = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(
                ".cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots")
        guard
            let snapshots = try? FileManager.default.contentsOfDirectory(
                at: cache, includingPropertiesForKeys: nil)
        else { return nil }
        return snapshots.first {
            FileManager.default.fileExists(
                atPath: $0.appendingPathComponent("config.json").path)
        }
    }

    /// Skips the calling test unless `url` exists. A missing checkpoint cancels the test, naming the file, so a
    /// machine without the downloads runs green on everything else instead of red on what it cannot check.
    static func require(_ url: URL, _ comment: Comment) throws -> URL {
        guard FileManager.default.fileExists(atPath: url.path) else {
            try Test.cancel("fixture missing: \(url.path) — \(comment.description)")
        }
        return url
    }

    /// Skips the calling test unless an MLX checkpoint is in the Hugging Face cache.
    static func requireMLX(_ comment: Comment) throws -> URL {
        guard let directory = mlxDirectory else {
            try Test.cancel("fixture missing: an MLX checkpoint in the Hugging Face cache — \(comment.description)")
        }
        return directory
    }
}
