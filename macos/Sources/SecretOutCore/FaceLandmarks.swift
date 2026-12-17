import Foundation
import Vision
import CoreVideo

public struct FaceReading {
    /// Four stable points: image-left eye, image-right eye, nose tip, mouth centre.
    public var stable: [SIMD2<Double>]
    /// Mouth openness normalized by mouth width.
    public var aperture: Double
}

/// Face landmark detection with Apple's Vision framework.
public final class FaceTracker {
    private let request = VNDetectFaceLandmarksRequest()

    public init() {}

    public func process(_ pixelBuffer: CVPixelBuffer) -> FaceReading? {
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        do {
            try handler.perform([request])
        } catch {
            return nil
        }
        guard let results = request.results, !results.isEmpty else { return nil }
        // Largest face wins.
        let face = results.max { a, b in
            a.boundingBox.width * a.boundingBox.height < b.boundingBox.width * b.boundingBox.height
        }!
        guard let landmarks = face.landmarks else { return nil }
        let w = Double(CVPixelBufferGetWidth(pixelBuffer))
        let h = Double(CVPixelBufferGetHeight(pixelBuffer))
        let box = face.boundingBox

        func toPixels(_ point: CGPoint) -> SIMD2<Double> {
            let x = (box.origin.x + point.x * box.size.width) * w
            // Vision origin is bottom-left; flip y for image coordinates.
            let y = (1.0 - (box.origin.y + point.y * box.size.height)) * h
            return SIMD2(x, y)
        }

        func regionPoints(_ region: VNFaceLandmarkRegion2D?) -> [SIMD2<Double>] {
            guard let region else { return [] }
            return region.normalizedPoints.map(toPixels)
        }

        let leftEye = regionPoints(landmarks.leftEye)
        let rightEye = regionPoints(landmarks.rightEye)
        let outerLips = regionPoints(landmarks.outerLips)
        let innerLips = regionPoints(landmarks.innerLips)
        guard !leftEye.isEmpty, !rightEye.isEmpty, !outerLips.isEmpty else { return nil }

        var eyes = [mean(leftEye), mean(rightEye)]
        eyes.sort { $0.x < $1.x }

        let mouth = mean(outerLips)
        // The nose region's mean is the dlib-style nose centre (matches Auto-AVSR).
        let nosePoints = regionPoints(landmarks.nose)
        let noseTip = nosePoints.isEmpty
            ? ((eyes[0] + eyes[1]) / 2 + mouth) / 2
            : mean(nosePoints)

        var aperture = 0.0
        if !innerLips.isEmpty {
            let ys = innerLips.map(\.y)
            let xs = outerLips.map(\.x)
            let width = (xs.max() ?? 0) - (xs.min() ?? 0)
            if width > 1 {
                aperture = ((ys.max() ?? 0) - (ys.min() ?? 0)) / width
            }
        }
        return FaceReading(stable: [eyes[0], eyes[1], noseTip, mouth], aperture: aperture)
    }

    private func mean(_ points: [SIMD2<Double>]) -> SIMD2<Double> {
        points.isEmpty ? .zero : points.reduce(.zero, +) / Double(points.count)
    }
}

/// Converts a BGRA pixel buffer into a grayscale frame.
public func grayFrame(from pixelBuffer: CVPixelBuffer) -> GrayFrame {
    CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
    let w = CVPixelBufferGetWidth(pixelBuffer)
    let h = CVPixelBufferGetHeight(pixelBuffer)
    let stride = CVPixelBufferGetBytesPerRow(pixelBuffer)
    let base = CVPixelBufferGetBaseAddress(pixelBuffer)!.assumingMemoryBound(to: UInt8.self)
    var data = [UInt8](repeating: 0, count: w * h)
    for y in 0..<h {
        let row = base + y * stride
        for x in 0..<w {
            let b = Int(row[x * 4])
            let g = Int(row[x * 4 + 1])
            let r = Int(row[x * 4 + 2])
            // BT.601 luma, matching cv2.cvtColor(BGR2GRAY)
            data[y * w + x] = UInt8((r * 77 + g * 150 + b * 29) >> 8)
        }
    }
    return GrayFrame(width: w, height: h, data: data)
}
