public import BasaltCore
public import CoreGraphics
public import Foundation
import ImageIO

/// Decodes PNG / JPEG / WebP / HEIC images from file URLs, raw data, or base64 data URIs
/// (`data:image/png;base64,...`) using Apple's native `ImageIO` + `CoreGraphics` into normalized
/// `PreprocessedImage` tensors ready for `VisionEncoder` — zero external image dependencies.
public enum ImageLoader {
    public static func load(
        fromData data: Data,
        for config: VisionConfiguration
    ) throws(EngineError) -> PreprocessedImage {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
            let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil)
        else {
            throw EngineError.malformedField("ImageLoader: unable to decode image data (\(data.count) bytes)")
        }
        return try preprocess(cgImage: cgImage, for: config)
    }

    public static func load(
        at url: URL,
        for config: VisionConfiguration
    ) throws(EngineError) -> PreprocessedImage {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw EngineError.unreadableFile(path: url.path, errno: Int32((error as NSError).code))
        }
        return try load(fromData: data, for: config)
    }

    /// Decodes a `data:image/...;base64,<b64>`, raw base64 string, or `file://` / local file path.
    public static func load(
        fromSource source: String,
        for config: VisionConfiguration
    ) throws(EngineError) -> PreprocessedImage {
        let trimmed = source.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("data:") {
            guard let comma = trimmed.firstIndex(of: ",") else {
                throw EngineError.malformedField("ImageLoader: malformed data URI")
            }
            let b64 = String(trimmed[trimmed.index(after: comma)...])
            guard let data = Data(base64Encoded: b64, options: .ignoreUnknownCharacters) else {
                throw EngineError.malformedField("ImageLoader: invalid base64 image payload")
            }
            return try load(fromData: data, for: config)
        }
        if trimmed.hasPrefix("file://"), let url = URL(string: trimmed) {
            return try load(at: url, for: config)
        }
        if FileManager.default.fileExists(atPath: trimmed) {
            return try load(at: URL(fileURLWithPath: trimmed), for: config)
        }
        if let data = Data(base64Encoded: trimmed, options: .ignoreUnknownCharacters), !data.isEmpty {
            return try load(fromData: data, for: config)
        }
        throw EngineError.malformedField("ImageLoader: unsupported image source '\(trimmed.prefix(64))'")
    }

    public static func preprocess(
        cgImage: CGImage,
        for config: VisionConfiguration
    ) throws(EngineError) -> PreprocessedImage {
        let targetW = config.imageSize
        let targetH = config.imageSize
        var rgba = [UInt8](repeating: 0, count: targetW * targetH * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        let rendered: Bool = rgba.withUnsafeMutableBytes { rawBuf in
            guard let base = rawBuf.baseAddress,
                let ctx = unsafe CGContext(
                    data: base,
                    width: targetW,
                    height: targetH,
                    bitsPerComponent: 8,
                    bytesPerRow: targetW * 4,
                    space: colorSpace,
                    bitmapInfo: bitmapInfo)
            else { return false }
            ctx.interpolationQuality = .high
            ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: targetW, height: targetH))
            return true
        }
        guard rendered else {
            throw EngineError.malformedField("ImageLoader: CoreGraphics rasterization failed")
        }
        return try PreprocessedImage.fromRGBABytes(
            rgba, sourceWidth: targetW, sourceHeight: targetH, bytesPerPixel: 4,
            targetWidth: targetW, targetHeight: targetH,
            mean: config.imageMean, std: config.imageStd)
    }
}
