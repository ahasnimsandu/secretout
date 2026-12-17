import Foundation

/// Visual speech recognition: mouth crops -> text.
public final class LipReader {
    let session: OrtSession
    public let vocab: [String]
    public let vocabSize: Int

    public init(modelPath: String, tokensPath: String, threads: Int32 = 0) {
        session = OrtSession(modelPath: modelPath, threads: threads)
        let data = try! Data(contentsOf: URL(fileURLWithPath: tokensPath))
        vocab = (try! JSONSerialization.jsonObject(with: data)) as! [String]
        vocabSize = vocab.count
    }

    /// crops: [T] grayscale 96x96 patches (row-major, UInt8).
    public func logProbs(crops: [[UInt8]], frames: Int) -> [Float] {
        // The exported position table covers 500 frames (20 s at 25 fps).
        let frames = min(frames, 500)
        // 96x96 -> centre 88x88 -> normalize.
        var input = [Float](repeating: 0, count: frames * 88 * 88)
        for t in 0..<frames {
            let patch = crops[t]
            for y in 0..<88 {
                for x in 0..<88 {
                    let src = (y + 4) * 96 + (x + 4)
                    let v = Float(patch[src]) / 255.0
                    input[t * 88 * 88 + y * 88 + x] = (v - 0.421) / 0.165
                }
            }
        }
        return session.run(input, frames: frames, vocab: vocabSize)
    }

    public func transcribe(crops: [[UInt8]]) -> String {
        guard !crops.isEmpty else { return "" }
        return decode(logProbs(crops: crops, frames: crops.count))
    }

    public func transcribeWithConfidence(crops: [[UInt8]]) -> (text: String, confidence: Float) {
        guard !crops.isEmpty else { return ("", 0) }
        return decodeWithConfidence(logProbs(crops: crops, frames: crops.count))
    }

    public func decode(_ logProbs: [Float]) -> String {
        decodeWithConfidence(logProbs).text
    }

    /// Greedy decode plus the weakest token probability (a confidence proxy).
    public func decodeWithConfidence(_ logProbs: [Float]) -> (text: String, confidence: Float) {
        let eos = vocabSize - 1
        var text = ""
        var prev: Int32 = -1
        var minProb: Float = 1
        for t in stride(from: 0, to: logProbs.count, by: vocabSize) {
            var maxV = -Float.infinity
            var bestIndex: Int32 = -1
            for i in 0..<vocabSize {
                let v = logProbs[t + i]
                if v > maxV { maxV = v; bestIndex = Int32(i) }
            }
            var denom: Float = 0
            for i in 0..<vocabSize { denom += expf(logProbs[t + i] - maxV) }
            let prob = 1 / denom
            if bestIndex != prev && bestIndex != 0 && Int(bestIndex) != eos {
                text += vocab[Int(bestIndex)]
                minProb = min(minProb, prob)
            }
            prev = bestIndex
        }
        return (text.replacingOccurrences(of: "▁", with: " ").trimmingCharacters(in: .whitespaces), minProb)
    }

    /// Mean probability of the argmax path on non-blank frames.
    public func confidence(_ logProbs: [Float]) -> Float {
        var sum: Float = 0
        var n = 0
        for t in stride(from: 0, to: logProbs.count, by: vocabSize) {
            var maxV = -Float.infinity
            for i in 0..<vocabSize {
                maxV = max(maxV, logProbs[t + i])
            }
            var denom: Float = 0
            for i in 0..<vocabSize {
                denom += expf(logProbs[t + i] - maxV)
            }
            let prob = 1 / denom
            // non-blank = argmax != 0; recompute cheaply
            var arg: Int32 = 0
            var best = -Float.infinity
            for i in 0..<vocabSize where logProbs[t + i] > best {
                best = logProbs[t + i]
                arg = Int32(i)
            }
            if arg != 0 {
                sum += prob
                n += 1
            }
        }
        return n > 0 ? sum / Float(n) : 0
    }

    /// Best reading among cheap input variants (TTA), chosen by confidence.
    public func transcribeWithTTA(crops: [[UInt8]], confidentEnough: Float = 0.72) -> (text: String, confidence: Float, variant: String) {
        var variants: [(String, [[UInt8]])] = [("identity", crops)]
        let first = logProbs(crops: crops, frames: crops.count)
        var best = (decode(first), confidence(first), "identity")
        if best.1 >= confidentEnough {
            return best
        }
        variants.append(("hflip", crops.map { row in
            var flipped = [UInt8](repeating: 0, count: 96 * 96)
            for y in 0..<96 {
                for x in 0..<96 {
                    flipped[y * 96 + x] = row[y * 96 + (95 - x)]
                }
            }
            return flipped
        }))
        variants.append(("clahe", crops.map { Self.clahe($0) }))
        variants.append(("sharpen", crops.map { Self.sharpen($0) }))
        for (name, variantCrops) in variants.dropFirst() {
            let lp = logProbs(crops: variantCrops, frames: variantCrops.count)
            let conf = confidence(lp)
            if conf > best.1 {
                best = (decode(lp), conf, name)
            }
        }
        return best
    }

    // -- preprocessing variants ----------------------------------------

    static func clahe(_ patch: [UInt8]) -> [UInt8] {
        // Global histogram equalisation is a good stand-in for CLAHE here.
        var hist = [Int](repeating: 0, count: 256)
        for v in patch { hist[Int(v)] += 1 }
        var cdf = [Int](repeating: 0, count: 256)
        var acc = 0
        for i in 0..<256 {
            acc += hist[i]
            cdf[i] = acc
        }
        let total = max(1, acc)
        return patch.map { v in
            UInt8(clamping: cdf[Int(v)] * 255 / total)
        }
    }

    static func sharpen(_ patch: [UInt8]) -> [UInt8] {
        var out = patch
        for y in 1..<95 {
            for x in 1..<95 {
                let i = y * 96 + x
                let blur = (Int(patch[i - 96]) + Int(patch[i + 96]) + Int(patch[i - 1]) + Int(patch[i + 1]) + 4 * Int(patch[i])) / 8
                out[i] = UInt8(clamping: Int(patch[i]) * 2 - blur)
            }
        }
        return out
    }
}
