import Foundation
import CoreGraphics

/// Mouth alignment: port of Auto-AVSR's geometry (Apache 2.0).
/// stable points -> similarity transform onto the canonical face
/// -> 256x256 warp -> 96x96 mouth patch -> centre-crop 88x88 -> normalise.
public struct MouthAligner {
    /// The four canonical points: right eye, left eye, nose tip, mouth centre
    /// (derived from Auto-AVSR's 20words_mean_face.npy).
    public static let stableReference: [SIMD2<Double>] = [
        [102.0739430570659, 94.27230352389712],
        [156.3613054162131, 93.57815605186966],
        [129.00373787023733, 135.90343028603127],
        [129.31337322587925, 157.82299634918854],
    ]

    public let windowMargin: Int
    public init(windowMargin: Int = 12) {
        self.windowMargin = windowMargin
    }

    /// Least-squares similarity transform (closed form, complex arithmetic).
    /// Returns (a, b, tx, ty) for p' = [a -b; b a] p + t.
    public static func similarity(src: [SIMD2<Double>], dst: [SIMD2<Double>]) -> (a: Double, b: Double, tx: Double, ty: Double)? {
        guard src.count == dst.count, src.count >= 2 else { return nil }
        let n = Double(src.count)
        let muS = src.reduce(SIMD2<Double>.zero, +) / n
        let muD = dst.reduce(SIMD2<Double>.zero, +) / n
        var zd: SIMD2<Double> = .zero   // sum d * conj(s)
        var denom: Double = 0
        for (s, d) in zip(src, dst) {
            let sz = s - muS
            let dz = d - muD
            zd += SIMD2(dz.x * sz.x + dz.y * sz.y, dz.y * sz.x - dz.x * sz.y)
            denom += sz.x * sz.x + sz.y * sz.y
        }
        guard denom > 1e-9 else { return nil }
        let a = zd.x / denom
        let b = zd.y / denom
        let ax = a * muS.x - b * muS.y
        let ay = b * muS.x + a * muS.y
        return (a, b, muD.x - ax, muD.y - ay)
    }

    public func warp(gray: GrayFrame, landmarks: [SIMD2<Double>]) -> (GrayFrame, [SIMD2<Double>])? {
        guard let t = Self.similarity(src: landmarks, dst: Self.stableReference) else { return nil }
        let (a, b, tx, ty) = t
        let det = a * a + b * b
        guard det > 1e-9 else { return nil }
        // inverse: p = A^-1 (p' - t), A^-1 = 1/det [a b; -b a]
        var out = [UInt8](repeating: 0, count: 256 * 256)
        for y in 0..<256 {
            for x in 0..<256 {
                let dx = Double(x) - tx
                let dy = Double(y) - ty
                let sx = (a * dx + b * dy) / det
                let sy = (-b * dx + a * dy) / det
                let v = gray.sampleBilinear(x: sx, y: sy)
                out[y * 256 + x] = v
            }
        }
        let warped = [SIMD2<Double>](landmarks.map { p in
            SIMD2(a * p.x - b * p.y + tx, b * p.x + a * p.y + ty)
        })
        return (GrayFrame(width: 256, height: 256, data: out), warped)
    }

    /// Cuts the 96x96 mouth patch around transformed landmark index 3.
    public func cutMouthPatch(_ warped: GrayFrame, transformed: [SIMD2<Double>]) -> [UInt8] {
        let centre = transformed[3]
        let half = 48
        let cx = Int(centre.x.rounded())
        let cy = Int(centre.y.rounded())
        var out = [UInt8](repeating: 0, count: 96 * 96)
        for y in 0..<96 {
            let sy = min(max(cy - half + y, 0), warped.height - 1)
            for x in 0..<96 {
                let sx = min(max(cx - half + x, 0), warped.width - 1)
                out[y * 96 + x] = warped.data[sy * warped.width + sx]
            }
        }
        return out
    }
}

public struct GrayFrame {
    public let width: Int
    public let height: Int
    public var data: [UInt8]

    public func sampleBilinear(x: Double, y: Double) -> UInt8 {
        let x0 = Int(floor(x)), y0 = Int(floor(y))
        let fx = x - Double(x0), fy = y - Double(y0)
        func at(_ xx: Int, _ yy: Int) -> Double {
            let cx = min(max(xx, 0), width - 1)
            let cy = min(max(yy, 0), height - 1)
            return Double(data[cy * width + cx])
        }
        let v = at(x0, y0) * (1 - fx) * (1 - fy)
            + at(x0 + 1, y0) * fx * (1 - fy)
            + at(x0, y0 + 1) * (1 - fx) * fy
            + at(x0 + 1, y0 + 1) * fx * fy
        return UInt8(min(max(v.rounded(), 0), 255))
    }
}

/// Incremental aligner with the reference +-6 frame smoothing window.
public final class StreamingAligner {
    struct Pending {
        let gray: GrayFrame
        let ts: Double
        var landmarks: [SIMD2<Double>]?
        let aperture: Double
    }

    let aligner: MouthAligner
    var pending: [Pending] = []
    var lastValid: [SIMD2<Double>]?
    /// Optional second-pass mouth-centre refinement on the warped face.
    public var mouthRefiner: ((GrayFrame, SIMD2<Double>) -> SIMD2<Double>?)?

    public init(aligner: MouthAligner) {
        self.aligner = aligner
    }

    public var margin: Int { aligner.windowMargin / 2 }

    public func push(gray: GrayFrame, ts: Double, landmarks: [SIMD2<Double>]?, aperture: Double) -> [(Double, [UInt8]?, Double)] {
        if let landmarks { lastValid = landmarks }
        pending.append(Pending(gray: gray, ts: ts, landmarks: landmarks, aperture: aperture))
        var out: [(Double, [UInt8]?, Double)] = []
        while pending.count > margin {
            out.append(emit(0))
            pending.removeFirst()
        }
        return out
    }

    public func flush() -> [(Double, [UInt8]?, Double)] {
        var out: [(Double, [UInt8]?, Double)] = []
        while !pending.isEmpty {
            out.append(emit(0))
            pending.removeFirst()
        }
        return out
    }

    private func emit(_ idx: Int) -> (Double, [UInt8]?, Double) {
        let item = pending[idx]
        let validBefore = pending[..<idx].filter { $0.landmarks != nil }.count
        let validAfter = pending[(idx + 1)...].filter { $0.landmarks != nil }.count
        let margin = min(self.margin, validBefore, validAfter)
        var acc = [SIMD2<Double>](repeating: .zero, count: 4)
        var n = 0.0
        for j in max(0, idx - margin)...min(pending.count - 1, idx + margin) {
            if let lm = pending[j].landmarks {
                for k in 0..<4 { acc[k] += lm[k] }
                n += 1
            }
        }
        guard n > 0 else { return (item.ts, nil, item.aperture) }
        var smoothed = acc.map { $0 / n }
        if let current = item.landmarks {
            let curMean = current.reduce(.zero, +) / 4
            let smMean = smoothed.reduce(.zero, +) / 4
            for k in 0..<4 { smoothed[k] += curMean - smMean }
        }
        guard let (warped, transformed) = aligner.warp(gray: item.gray, landmarks: smoothed) else {
            return (item.ts, nil, item.aperture)
        }
        var centre = transformed[3]
        if let mouthRefiner, let refined = mouthRefiner(warped, centre) {
            centre = refined
        }
        var adjusted = transformed
        adjusted[3] = centre
        return (item.ts, aligner.cutMouthPatch(warped, transformed: adjusted), item.aperture)
    }
}
