import Foundation

#if canImport(CryptoKit)
    import CryptoKit
#endif

/// Cross-platform SHA-256 helper for `SSDPrefixCacheStore` (`BSKV v2` integrity MAC and cache keys):
/// prefers `AlBasaltBridge.sha256` (proved constant-time ARM64 `SHA256H`/`SHA256SU0` hardware SHA-256),
/// falling back to Apple `CryptoKit` on Apple platforms and a self-contained FIPS 180-4 implementation
/// on Linux so `BasaltCore` keeps zero extra package dependencies.
enum SSDPrefixSHA256 {
    static let digestByteCount = 32

    static func digest(_ data: Data) -> [UInt8] {
        if AlBasaltBridge.isAvailable, let hash = AlBasaltBridge.sha256(Array(data)) {
            return hash
        }
        #if canImport(CryptoKit)
            return Array(SHA256.hash(data: data))
        #else
            return pureSwiftSHA256(Array(data))
        #endif
    }

    static func hexKey(_ data: Data, prefixBytes: Int = 16) -> String {
        let hash = digest(data)
        let count = Swift.min(prefixBytes, hash.count)
        let hexChars: [UInt8] = Array("0123456789abcdef".utf8)
        var out: [UInt8] = []
        out.reserveCapacity(count * 2)
        for i in 0 ..< count {
            let b = hash[i]
            out.append(hexChars[Int(b >> 4)])
            out.append(hexChars[Int(b & 0x0F)])
        }
        return String(decoding: out, as: UTF8.self)
    }

    /// Constant-time 32-byte digest comparison.
    static func constantTimeEqual(_ lhs: [UInt8], _ rhs: [UInt8]) -> Bool {
        guard lhs.count == rhs.count else { return false }
        var diff: UInt8 = 0
        for i in 0 ..< lhs.count { diff |= lhs[i] ^ rhs[i] }
        return diff == 0
    }

    #if !canImport(CryptoKit)
        private static let k: [UInt32] = [
            0x428A_2F98, 0x7137_4491, 0xB5C0_FBCF, 0xE9B5_DBA5, 0x3956_C25B, 0x59F1_11F1,
            0x923F_82A4, 0xAB1C_5ED5, 0xD807_AA98, 0x1283_5B01, 0x2431_85BE, 0x550C_7DC3,
            0x72BE_5D74, 0x80DE_B1FE, 0x9BDC_06A7, 0xC19B_F174, 0xE49B_69C1, 0xEFBE_4786,
            0x0FC1_9DC6, 0x240C_A1CC, 0x2DE9_2C6F, 0x4A74_84AA, 0x5CB0_A9DC, 0x76F9_88DA,
            0x983E_5152, 0xA831_C66D, 0xB003_27C8, 0xBF59_7FC7, 0xC6E0_0BF3, 0xD5A7_9147,
            0x06CA_6351, 0x1429_2967, 0x27B7_0A85, 0x2E1B_2138, 0x4D2C_6DFC, 0x5338_0D13,
            0x650A_7354, 0x766A_0ABB, 0x81C2_C92E, 0x9272_2C85, 0xA2BF_E8A1, 0xA81A_664B,
            0xC24B_8B70, 0xC76C_51A3, 0xD192_E819, 0xD699_0624, 0xF40E_3585, 0x106A_A070,
            0x19A4_C116, 0x1E37_6C08, 0x2748_774C, 0x34B0_BCB5, 0x391C_0CB3, 0x4ED8_AA4A,
            0x5B9C_CA4F, 0x682E_6FF3, 0x748F_82EE, 0x78A5_636F, 0x84C8_7814, 0x8CC7_0208,
            0x90BE_FFFA, 0xA450_6CEB, 0xBEF9_A3F7, 0xC671_78F2
        ]

        private static func rotr(_ x: UInt32, _ n: UInt32) -> UInt32 { (x >> n) | (x << (32 - n)) }

        private static func pureSwiftSHA256(_ message: [UInt8]) -> [UInt8] {
            var h: [UInt32] = [
                0x6A09_E667, 0xBB67_AE85, 0x3C6E_F372, 0xA54F_F53A,
                0x510E_527F, 0x9B05_688C, 0x1F83_D9AB, 0x5BE0_CD19
            ]
            var padded = message
            let bitLen = UInt64(message.count) &* 8
            padded.append(0x80)
            while (padded.count % 64) != 56 { padded.append(0) }
            for shift in stride(from: 56, through: 0, by: -8) {
                padded.append(UInt8((bitLen >> shift) & 0xFF))
            }
            var w = [UInt32](repeating: 0, count: 64)
            for chunkStart in stride(from: 0, to: padded.count, by: 64) {
                for i in 0 ..< 16 {
                    let j = chunkStart + i * 4
                    w[i] =
                        (UInt32(padded[j]) << 24) | (UInt32(padded[j + 1]) << 16)
                        | (UInt32(padded[j + 2]) << 8) | UInt32(padded[j + 3])
                }
                for i in 16 ..< 64 {
                    let s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)
                    let s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10)
                    w[i] = w[i - 16] &+ s0 &+ w[i - 7] &+ s1
                }
                var (a, b, c, d, e, f, g, hh) = (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7])
                for i in 0 ..< 64 {
                    let s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
                    let ch = (e & f) ^ ((~e) & g)
                    let t1 = hh &+ s1 &+ ch &+ k[i] &+ w[i]
                    let s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
                    let maj = (a & b) ^ (a & c) ^ (b & c)
                    let t2 = s0 &+ maj
                    (hh, g, f, e, d, c, b, a) = (g, f, e, d &+ t1, c, b, a, t1 &+ t2)
                }
                h[0] &+= a
                h[1] &+= b
                h[2] &+= c
                h[3] &+= d
                h[4] &+= e
                h[5] &+= f
                h[6] &+= g
                h[7] &+= hh
            }
            var out: [UInt8] = []
            out.reserveCapacity(32)
            for word in h {
                out.append(UInt8((word >> 24) & 0xFF))
                out.append(UInt8((word >> 16) & 0xFF))
                out.append(UInt8((word >> 8) & 0xFF))
                out.append(UInt8(word & 0xFF))
            }
            return out
        }
    #endif
}
