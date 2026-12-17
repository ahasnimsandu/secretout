import Foundation
import Vision
import CoreVideo
import Accelerate

public struct FaceReading {
    /// Four stable points: image-left eye, image-right eye, nose tip, mouth centre.
    public var stable: [SIMD2<Double>]
    /// Mouth openness normalized by mouth width.
    public var aperture: Double
    /// Mouth width in pixels (camera-distance proxy).
    public var mouthWidth: Double
}

/// Face landmark detection with Apple's Vision framework.
///
/// When the mouth is small in the frame (cheap webcams, face far from the
/// camera), landmarks are re-detected on a 2x upscaled face crop for much
/// cleaner lip contours.
public final class FaceTracker {
    private let request = VNDetectFaceLandmarksRequest()
    private let upscale: CGFloat = 2.0
    private let minMouthWidth: CGFloat = 40
    public private(set) var refinements = 0

    public init() {}

    private struct Detection {
        var reading: FaceReading
        var box: CGRect      // pixels, top-left origin
        var mouthWidth: CGFloat
    }

    public func process(_ pixelBuffer: CVPixelBuffer) -> FaceReading? {
        guard let first = detect(pixelBuffer, scale: 1, offset: .zero) else { return nil }
        guard first.mouthWidth < minMouthWidth else { return first.reading }

        // Crop the face area with margin, upscale, re-detect, map back.
        let W = CGFloat(CVPixelBufferGetWidth(pixelBuffer))
        let H = CGFloat(CVPixelBufferGetHeight(pixelBuffer))
        let margin: CGFloat = 0.8
        var rect = first.box.insetBy(dx: -first.box.width * margin / 2, dy: -first.box.height * margin / 2)
        rect = rect.intersection(CGRect(x: 0, y: 0, width: W, height: H))
        guard rect.width >= 32, rect.height >= 32,
              let crop = Self.crop(pixelBuffer, to: rect),
              let big = Self.scale(crop, factor: upscale),
              let refined = detect(big, scale: Double(upscale), offset: rect.origin) else {
            return first.reading
        }
        refinements += 1
        return refined.reading
    }

    private func detect(_ pixelBuffer: CVPixelBuffer, scale: Double, offset: CGPoint) -> Detection? {
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        do {
            try handler.perform([request])
        } catch {
            return nil
        }
        guard let results = request.results, !results.isEmpty else { return nil }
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
            return SIMD2(x / scale + offset.x, y / scale + offset.y)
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
        let noseTip = nosePoints.isEmpty ? ((eyes[0] + eyes[1]) / 2 + mouth) / 2 : mean(nosePoints)

        var aperture = 0.0
        var mouthWidth: Double = 0
        if !innerLips.isEmpty {
            let xs = outerLips.map(\.x)
            mouthWidth = (xs.max() ?? 0) - (xs.min() ?? 0)
            let ys = innerLips.map(\.y)
            if mouthWidth > 1 {
                aperture = ((ys.max() ?? 0) - (ys.min() ?? 0)) / mouthWidth
            }
        }
        let boxPx = CGRect(
            x: box.origin.x * w / scale + offset.x,
            y: (1 - box.maxY) * h / scale + offset.y,
            width: box.width * w / scale,
            height: box.height * h / scale
        )
        return Detection(
            reading: FaceReading(stable: [eyes[0], eyes[1], noseTip, mouth], aperture: aperture, mouthWidth: mouthWidth),
            box: boxPx,
            mouthWidth: CGFloat(mouthWidth)
        )
    }

    private func mean(_ points: [SIMD2<Double>]) -> SIMD2<Double> {
        points.isEmpty ? .zero : points.reduce(.zero, +) / Double(points.count)
    }

    // -- pixel buffer helpers ------------------------------------------

    static func crop(_ buffer: CVPixelBuffer, to rect: CGRect) -> CVPixelBuffer? {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let x0 = Int(rect.origin.x), y0 = Int(rect.origin.y)
        let w = Int(rect.width), h = Int(rect.height)
        guard x0 >= 0, y0 >= 0, x0 + w <= CVPixelBufferGetWidth(buffer), y0 + h <= CVPixelBufferGetHeight(buffer) else {
            return nil
        }
        var out: CVPixelBuffer?
        let attrs = [kCVPixelBufferCGImageCompatibilityKey: true, kCVPixelBufferCGBitmapContextCompatibilityKey: true] as CFDictionary
        CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_32BGRA, attrs, &out)
        guard let out else { return nil }
        CVPixelBufferLockBaseAddress(out, [])
        defer { CVPixelBufferUnlockBaseAddress(out, []) }
        let src = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
        let srcStride = CVPixelBufferGetBytesPerRow(buffer)
        let dst = CVPixelBufferGetBaseAddress(out)!.assumingMemoryBound(to: UInt8.self)
        let dstStride = CVPixelBufferGetBytesPerRow(out)
        for row in 0..<h {
            memcpy(dst + row * dstStride, src + (y0 + row) * srcStride + x0 * 4, w * 4)
        }
        return out
    }

    static func scale(_ buffer: CVPixelBuffer, factor: CGFloat) -> CVPixelBuffer? {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let w = Int(CGFloat(CVPixelBufferGetWidth(buffer)) * factor)
        let h = Int(CGFloat(CVPixelBufferGetHeight(buffer)) * factor)
        var out: CVPixelBuffer?
        CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_32BGRA, nil, &out)
        guard let out else { return nil }
        CVPixelBufferLockBaseAddress(out, [])
        defer { CVPixelBufferUnlockBaseAddress(out, []) }

        var srcBuf = vImage_Buffer(
            data: CVPixelBufferGetBaseAddress(buffer),
            height: vImagePixelCount(CVPixelBufferGetHeight(buffer)),
            width: vImagePixelCount(CVPixelBufferGetWidth(buffer)),
            rowBytes: CVPixelBufferGetBytesPerRow(buffer)
        )
        var dstBuf = vImage_Buffer(
            data: CVPixelBufferGetBaseAddress(out),
            height: vImagePixelCount(h),
            width: vImagePixelCount(w),
            rowBytes: CVPixelBufferGetBytesPerRow(out)
        )
        guard vImageScale_ARGB8888(&srcBuf, &dstBuf, nil, vImage_Flags(kvImageHighQualityResampling)) == kvImageNoError else {
            return nil
        }
        return out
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
