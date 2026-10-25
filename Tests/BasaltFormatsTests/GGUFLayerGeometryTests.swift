import BasaltCore
import Foundation
import Testing

@testable import BasaltFormats

private func geometryMetadata(family: String = "llama", fields: [(String, MetadataValue)] = []) -> ModelMetadata {
    var metadata = ModelMetadata([
        ("general.architecture", .string(family)),
        ("\(family).block_count", .integer(2)),
        ("\(family).embedding_length", .integer(64)),
        ("\(family).attention.head_count", .integer(4)),
        ("\(family).attention.key_length", .integer(16))
    ])
    for (key, value) in fields { metadata["\(family).\(key)"] = value }
    return metadata
}

@Suite("GGUF layer geometry import")
struct GGUFLayerGeometryTests {
    @Test func `a binary GGUF layer array survives the complete loader`() throws {
        var writer = GGUFHeaderWriter.minimalLlama()
        let values = GGUFHeaderWriter.littleEndian(UInt32(2)) + GGUFHeaderWriter.littleEndian(UInt32(1))
        writer.pairs.append(
            GGUFHeaderWriter.array("llama.attention.head_count_kv", elementType: 4, count: 2, elements: values))
        let weights = try writer.withTemporaryFile { try GGUFFormat.load(at: $0) }
        #expect(weights.metadata["llama.attention.head_count_kv"]?.intArrayValue == [2, 1])
        #expect(weights.architecture.layerAttention?.map(\.keyValueHeadCount) == [2, 1])
        #expect(weights.tensorCount == 1)
    }

    @Test func `a binary nonuniform feed forward declaration cannot become the default`() throws {
        var writer = GGUFHeaderWriter.minimalLlama()
        let values = GGUFHeaderWriter.littleEndian(UInt32(32)) + GGUFHeaderWriter.littleEndian(UInt32(64))
        writer.pairs.append(
            GGUFHeaderWriter.array("llama.feed_forward_length", elementType: 4, count: 2, elements: values))
        #expect(throws: EngineError.self) {
            try writer.withTemporaryFile { try GGUFFormat.load(at: $0) }
        }
    }

    @Test func `uniform arrays are declarations not missing scalar keys`() throws {
        let architecture = try GGUFArchitecture.metadata(
            from: geometryMetadata(fields: [
                ("attention.head_count_kv", .array([.integer(2), .unsignedInteger(2)])),
                ("feed_forward_length", .array([.integer(48), .integer(48)]))
            ]))
        #expect(architecture.keyValueHeadCount == 2)
        #expect(architecture.feedForwardDimension == 48)
        #expect(architecture.layerAttention?.map(\.keyValueHeadCount) == [2, 2])
        let shape = try KeyValueCacheShape(architecture: architecture, capacity: 4, budgetBytes: 1024)
        #expect(shape.byteCount == 1024)
    }

    @Test func `different KV counts survive import and cannot execute as one uniform count`() throws {
        let architecture = try GGUFArchitecture.metadata(
            from: geometryMetadata(fields: [
                ("attention.head_count_kv", .array([.integer(2), .integer(1)]))
            ]))
        #expect(architecture.layerAttention?.map(\.keyValueHeadCount) == [2, 1])
        #expect(try architecture.attentionGeometry(atLayer: 1)?.keyValueHeadCount == 1)
        #expect(throws: EngineError.self) {
            try KeyValueCacheShape(architecture: architecture, capacity: 2, budgetBytes: 1024)
        }
    }

    @Test func `Gemma global and local declarations use the bool pattern and their own widths`() throws {
        let architecture = try GGUFArchitecture.metadata(
            from: geometryMetadata(
                family: "gemma4",
                fields: [
                    ("attention.head_count_kv", .array([.integer(2), .integer(1)])),
                    ("attention.key_length", .integer(8)), ("attention.value_length", .integer(8)),
                    ("attention.key_length_swa", .integer(4)), ("attention.value_length_swa", .integer(4)),
                    ("rope.dimension_count", .integer(8)), ("rope.dimension_count_swa", .integer(2)),
                    ("attention.sliding_window_pattern", .array([.boolean(true), .boolean(false)]))
                ]))
        #expect(architecture.layerAttention?.map(\.keyDimension) == [4, 8])
        #expect(architecture.layerAttention?.map(\.valueDimension) == [4, 8])
        #expect(architecture.layerAttention?.map(\.ropeDimension) == [2, 8])
        let plan = try KeyValueCachePlan(architecture: architecture, capacities: [3, 2], budgetBytes: 1024)
        #expect(plan.keyByteCount == 80)
        #expect(plan.valueByteCount == 80)
        #expect(plan.byteCount == 160)
        #expect(throws: EngineError.self) {
            try KeyValueCacheShape(architecture: architecture, capacity: 2, budgetBytes: 1024)
        }
    }

    @Test func `independent value widths survive when a layer array bounds materialization`() throws {
        let architecture = try GGUFArchitecture.metadata(
            from: geometryMetadata(fields: [
                ("attention.head_count_kv", .array([.integer(2), .integer(1)])),
                ("attention.key_length", .integer(8)), ("attention.value_length", .integer(6))
            ]))
        #expect(architecture.layerAttention?.map(\.valueDimension) == [6, 6])
        let plan = try KeyValueCachePlan(architecture: architecture, capacities: [3, 2], budgetBytes: 1024)
        #expect(plan.keyByteCount == 128)
        #expect(plan.valueByteCount == 96)
    }

    @Test(arguments: [
        ("attention.head_count_kv", MetadataValue.array([.integer(2)])),
        ("attention.head_count_kv", .array([.integer(2), .integer(2), .integer(2)])),
        ("attention.head_count_kv", .array([.integer(2), .float(2)])),
        ("attention.head_count_kv", .array([.integer(2), .unsignedInteger(.max)])),
        ("attention.head_count_kv", .string("2")),
        ("feed_forward_length", .array([.integer(32)])),
        ("feed_forward_length", .array([.integer(32), .boolean(true)])),
        ("feed_forward_length", .array([.integer(-1), .integer(-1)])),
        ("feed_forward_length", .float(32))
    ])
    func `present malformed values never become scalar defaults`(field: (String, MetadataValue)) {
        #expect(throws: EngineError.self) {
            try GGUFArchitecture.metadata(from: geometryMetadata(fields: [field]))
        }
    }

    /// llama.cpp's jamba, granite and kimi_linear converters write 0 for a layer without attention. That is a
    /// declaration this runtime does not execute, not a malformed shape: it is refused by feature, key and layer.
    @Test(arguments: [
        (MetadataValue.array([.integer(2), .integer(0)]), 1),
        (.array([.integer(0), .integer(2)]), 0),
        (.array([.unsignedInteger(2), .unsignedInteger(0)]), 1)
    ])
    func `a zero KV head count is refused as an attention free layer naming its key and layer`(
        declared: (MetadataValue, Int)
    ) {
        do {
            _ = try GGUFArchitecture.metadata(from: geometryMetadata(fields: [("attention.head_count_kv", declared.0)]))
            Issue.record("a layer without attention was accepted")
        } catch {
            guard case EngineError.unsupportedArchitecture(let feature, let detail) = error else {
                Issue.record("unexpected refusal: \(error)")
                return
            }
            #expect(feature == "attention-free layers")
            #expect(detail.contains("llama.attention.head_count_kv"))
            #expect(detail.contains("layer \(declared.1)"))
        }
    }

    @Test func `the first attention free layer is the one named`() {
        do {
            _ = try GGUFArchitecture.metadata(
                from: geometryMetadata(fields: [
                    ("block_count", .integer(4)),
                    ("attention.head_count_kv", .array([.integer(2), .integer(2), .integer(0), .integer(0)])),
                    ("feed_forward_length", .array([.integer(32), .integer(32), .integer(32), .integer(32)]))
                ]))
            Issue.record("a layer without attention was accepted")
        } catch {
            guard case EngineError.unsupportedArchitecture(_, let detail) = error else {
                Issue.record("unexpected refusal: \(error)")
                return
            }
            #expect(detail.contains("layer 2"))
            #expect(!detail.contains("layer 3"))
        }
    }

    @Test func `a zero in a declared draft entry is not a trunk layer without attention`() throws {
        let architecture = try GGUFArchitecture.metadata(
            from: geometryMetadata(fields: [
                ("block_count", .integer(3)), ("nextn_predict_layers", .integer(1)),
                ("attention.head_count_kv", .array([.integer(2), .integer(1), .integer(0)]))
            ]))
        #expect(architecture.layerAttention?.map(\.keyValueHeadCount) == [2, 1])
    }

    @Test(arguments: [-1, Int.min])
    func `a negative KV head count stays a malformed shape not an attention free layer`(count: Int) {
        do {
            _ = try GGUFArchitecture.metadata(
                from: geometryMetadata(fields: [
                    ("attention.head_count_kv", .array([.integer(2), .integer(Int64(count))]))
                ]))
            Issue.record("a negative head count was accepted")
        } catch {
            guard case EngineError.invalidShape = error else {
                Issue.record("unexpected refusal: \(error)")
                return
            }
        }
    }

    @Test func `nonuniform feed forward widths are refused by the feature still missing`() {
        do {
            _ = try GGUFArchitecture.metadata(
                from: geometryMetadata(fields: [
                    ("feed_forward_length", .array([.integer(32), .integer(64)]))
                ]))
            Issue.record("per-layer feed-forward widths were silently replaced")
        } catch {
            guard case EngineError.unsupportedArchitecture(let feature, _) = error else {
                Issue.record("unexpected refusal: \(error)")
                return
            }
            #expect(feature == "per-layer feed-forward widths")
        }
    }

    @Test func `declared draft entries are validated but do not become trunk layers`() throws {
        let architecture = try GGUFArchitecture.metadata(
            from: geometryMetadata(fields: [
                ("block_count", .integer(3)), ("nextn_predict_layers", .integer(1)),
                ("attention.head_count_kv", .array([.integer(2), .integer(1), .integer(4)])),
                ("feed_forward_length", .array([.integer(32), .integer(32), .integer(64)]))
            ]))
        #expect(architecture.layerCount == 2)
        #expect(architecture.feedForwardDimension == 32)
        #expect(architecture.layerAttention?.map(\.keyValueHeadCount) == [2, 1])
        #expect(throws: EngineError.self) {
            try GGUFArchitecture.metadata(
                from: geometryMetadata(fields: [
                    ("block_count", .integer(3)), ("nextn_predict_layers", .integer(1)),
                    ("attention.head_count_kv", .array([.integer(2), .integer(1)]))
                ]))
        }
    }

    @Test(arguments: [
        MetadataValue.array([.boolean(true)]),
        .array([.integer(1), .integer(2)]),
        .array([.boolean(true), .float(0)]),
        .integer(6)
    ])
    func `local width changes require an exact explicit typed pattern`(pattern: MetadataValue) {
        #expect(throws: EngineError.self) {
            try GGUFArchitecture.metadata(
                from: geometryMetadata(fields: [
                    ("attention.key_length_swa", .integer(8)),
                    ("attention.value_length_swa", .integer(8)),
                    ("rope.dimension_count_swa", .integer(8)),
                    ("attention.sliding_window_pattern", pattern)
                ]))
        }
    }

    @Test func `a missing local pattern is a refusal rather than guessed layer geometry`() {
        #expect(throws: EngineError.self) {
            try GGUFArchitecture.metadata(
                from: geometryMetadata(fields: [
                    ("attention.key_length_swa", .integer(8))
                ]))
        }
    }

    @Test func `huge layer counts are checked against the supplied array before allocation`() {
        #expect(throws: EngineError.self) {
            try GGUFArchitecture.metadata(
                from: geometryMetadata(fields: [
                    ("block_count", .integer(.max)),
                    ("attention.head_count_kv", .array([.integer(2), .integer(2)]))
                ]))
        }
    }
}

@Suite("GGUF architecture integer overflow refusal")
struct GGUFArchitectureIntegerOverflowTests {
    @Test func `draft layer arithmetic refuses a negative or impossible count without trapping`() {
        for counts: (Int64, Int64) in [(.min, 1), (2, -1), (2, 3)] {
            #expect(throws: EngineError.self) {
                try GGUFArchitecture.metadata(
                    from: geometryMetadata(fields: [
                        ("block_count", .integer(counts.0)), ("nextn_predict_layers", .integer(counts.1))
                    ]))
            }
        }
    }

    @Test func `a stated feed forward width does not evaluate an overflowing absent default`() throws {
        let architecture = try GGUFArchitecture.metadata(
            from: geometryMetadata(fields: [
                ("embedding_length", .integer(.max)), ("feed_forward_length", .integer(32))
            ]))
        #expect(architecture.feedForwardDimension == 32)
    }

    @Test func `an absent feed forward width has checked default arithmetic`() {
        #expect(throws: EngineError.self) {
            try GGUFArchitecture.metadata(
                from: geometryMetadata(fields: [
                    ("embedding_length", .integer(.max))
                ]))
        }
    }
}
