import BasaltCore
import BasaltFormats
import Foundation
import Testing

@testable import BasaltEngine

/// Qwen 3.5 exported by llama.cpp's current converter (fused `attn_qkv_gate` and `ssm_beta_alpha`) runs as the same
/// model exported with the projections apart. The two files differ only in that beta and alpha are Q8_0 in the fused
/// export and F32 in the other, so the answers are compared by likelihood, not required to match token for token.
@Suite("Fused linear-attention projections", .serialized)
struct FusedProjectionLayoutTests {
    static let fused = "/tmp/basalt-models/Qwen3.5-0.8B-Q8_0-ggml-org.gguf"
    static let apart = "/tmp/basalt-models/Qwen3.5-0.8B-Q8_0.gguf"

    @Test func `the fused tensors are offered under the separate names, with the separate shapes`() throws {
        guard FileManager.default.fileExists(atPath: Self.fused), FileManager.default.fileExists(atPath: Self.apart)
        else { return }
        let fused = try GGUFFormat.load(at: URL(fileURLWithPath: Self.fused))
        let apart = try GGUFFormat.load(at: URL(fileURLWithPath: Self.apart))
        for name in [
            "blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight"
        ] {
            #expect(try fused.descriptor(of: name).shape == apart.descriptor(of: name).shape, "\(name)")
        }
        // Q8_0 both sides: the qkv rows are the same bytes.
        #expect(try fused.view(of: "blk.0.attn_qkv.weight").bytes == apart.view(of: "blk.0.attn_qkv.weight").bytes)
        #expect(try fused.view(of: "blk.0.attn_gate.weight").bytes == apart.view(of: "blk.0.attn_gate.weight").bytes)
    }

    @Test func `the fused export answers as the separate one does`() async throws {
        guard FileManager.default.fileExists(atPath: Self.fused), FileManager.default.fileExists(atPath: Self.apart)
        else { return }
        let request = ChatGenerationRequest(
            messages: [(role: "user", content: "List the first five prime numbers.")], maxTokens: 24, temperature: 0,
            thinking: .disabled)
        let fused = try await BasaltEngineSession(
            modelPath: Self.fused, contextCapacity: 512, slotCount: 1, acceleratorMode: .metal)
        let apart = try await BasaltEngineSession(
            modelPath: Self.apart, contextCapacity: 512, slotCount: 1, acceleratorMode: .metal)
        let fusedAnswer = try await fused.generate(request)
        let apartAnswer = try await apart.generate(request)
        print("[fused] \(fusedAnswer.text.debugDescription) | apart \(apartAnswer.text.debugDescription)")
        #expect(!fusedAnswer.text.isEmpty)
        // The same continuation, read by both: their log-probabilities agree token by token, within what beta and
        // alpha's Q8_0 rounding moves.
        let byFused = try await fused.score(request, continuation: apartAnswer.text)
        let byApart = try await apart.score(request, continuation: apartAnswer.text)
        let largest = zip(byFused.logprobs, byApart.logprobs).map { abs($0 - $1) }.max() ?? .infinity
        let agree = zip(byFused.greedy, byApart.greedy).filter { $0 == $1 }.count
        print(
            "[fused] same continuation: largest log-probability difference \(largest), top choices agree \(agree)/\(byApart.greedy.count)"
        )
        #expect(byFused.tokens == byApart.tokens)
        #expect(largest < 0.1)
        #expect(agree == byApart.greedy.count)
    }
}
