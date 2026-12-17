import Foundation
import Vision
import CoreGraphics

/// Refines the mouth centre on the already-warped canonical face.
///
/// After the first alignment pass the face is upright and normalized to
/// 256x256, so we can zoom 4x into the mouth region and run the landmarker
/// again - far more precise than landmarks measured on the original frame,
/// which is what matters for the final 96x96 crop.
public final class MouthRefiner {
    private let request = VNDetectFaceLandmarksRequest()
    private let zoom = 4
    private let radius = 64  // region half-size in canonical pixels

    public init() {}

    /// warped: 256x256 canonical face. expected: current mouth centre.
    /// Returns a corrected mouth centre, or nil when detection fails.
    public func refine(warped: GrayFrame, expected: SIMD2<Double>) -> SIMD2<Double>? {
        let x0 = min(max(Int(expected.x.rounded()) - radius, 0), warped.width - 2 * radius)
        let y0 = min(max(Int(expected.y.rounded()) - radius, 0), warped.height - 2 * radius)
        let side = 2 * radius

        guard let image = Self.makeImage(warped, x0: x0, y0: y0, side: side, zoom: zoom) else {
            return nil
        }
        let handler = VNImageRequestHandler(cgImage: image, options: [:])
        do {
            try handler.perform([request])
        } catch {
            return nil
        }
        guard let face = request.results?.first, let landmarks = face.landmarks else {
            return nil
        }
        let box = face.boundingBox
        let w = Double(image.width)
        let h = Double(image.height)

        func toPixels(_ points: [CGPoint]) -> [SIMD2<Double>] {
            points.map { p in
                SIMD2(
                    (box.origin.x + p.x * box.size.width) * w,
                    (1.0 - (box.origin.y + p.y * box.size.height)) * h
                )
            }
        }
        var all: [SIMD2<Double>] = []
        if let outer = landmarks.outerLips { all += toPixels(outer.normalizedPoints) }
        if let inner = landmarks.innerLips { all += toPixels(inner.normalizedPoints) }
        guard !all.isEmpty else { return nil }
        let centre = all.reduce(SIMD2<Double>.zero, +) / Double(all.count)
        // Back from zoomed crop pixels to canonical coordinates.
        return SIMD2(
            Double(x0) + centre.x / Double(zoom),
            Double(y0) + centre.y / Double(zoom)
        )
    }

    /// Builds an 8-bit grayscale CGImage of the region, upscaled by `zoom`
    /// with bilinear interpolation.
    static func makeImage(_ frame: GrayFrame, x0: Int, y0: Int, side: Int, zoom: Int) -> CGImage? {
        let outSide = side * zoom
        var pixels = [UInt8](repeating: 0, count: outSide * outSide)
        for y in 0..<outSide {
            let sy = Double(y) / Double(zoom) + Double(y0)
            for x in 0..<outSide {
                let sx = Double(x) / Double(zoom) + Double(x0)
                pixels[y * outSide + x] = frame.sampleBilinear(x: sx, y: sy)
            }
        }
        return pixels.withUnsafeBufferPointer { buf in
            CGContext(
                data: UnsafeMutableRawPointer(mutating: buf.baseAddress),
                width: outSide, height: outSide,
                bitsPerComponent: 8, bytesPerRow: outSide,
                space: CGColorSpaceCreateDeviceGray(),
                bitmapInfo: CGImageAlphaInfo.none.rawValue
            )?.makeImage()
        }
    }
}
