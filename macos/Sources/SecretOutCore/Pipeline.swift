import Foundation
import CoreVideo

/// End-to-end live pipeline: camera frame -> face -> alignment -> segmentation
/// -> async VSR decoding.
public final class LipPipeline {
    public struct Config {
        public var onThreshold: Double = 0.012
        public var offThreshold: Double = 0.005
        public var minOpen: Double = 0.4
        public var maxSegment: Double = 10
        public var hangover: Double = 0.35
        public var partialInterval: Double = 0.8
        public var useTTA = true
        public var refineMouth = true
        public var threads: Int32 = 0
        public init() {}
    }

    private let tracker = FaceTracker()
    private let aligner = MouthAligner()
    private let stream: StreamingAligner
    private let segmenter: SpeechSegmenter
    private let reader: LipReader
    private let decodeQueue = DispatchQueue(label: "secretout.decode")
    private let config: Config
    private var lastPartialTs: Double = -1e9
    private var partialQueued = false
    private var faceSeen = false
    private var lastAperture: Double = 0

    /// Called on the decode queue with each finalized sentence and its confidence.
    public var onFinal: ((String, Float) -> Void)?
    /// Called on the decode queue with in-progress text while someone speaks.
    public var onPartial: ((String) -> Void)?
    /// Called per processed frame with the latest mouth patch (on the caller's thread).
    public var onMouthPatch: (([UInt8]?) -> Void)?
    /// Called per processed frame with speech-activity state (caller's thread).
    public var onActivity: ((_ speaking: Bool, _ activity: Double, _ faceFound: Bool) -> Void)?
    /// Called per processed frame with a camera-setup hint, or nil when fine.
    public var onQuality: ((String?) -> Void)?
    /// Called on the decode queue after each inference with the elapsed time.
    public var onInferenceTime: ((Double) -> Void)?

    public init(modelPath: String, tokensPath: String, config: Config = Config()) {
        self.config = config
        let aligner = MouthAligner()
        self.stream = StreamingAligner(aligner: aligner)
        if config.refineMouth {
            let refiner = MouthRefiner()
            self.stream.mouthRefiner = { warped, expected in
                refiner.refine(warped: warped, expected: expected)
            }
        }
        self.segmenter = SpeechSegmenter(
            onThreshold: config.onThreshold,
            offThreshold: config.offThreshold,
            minOpen: config.minOpen,
            hangover: config.hangover,
            maxSegment: config.maxSegment
        )
        self.reader = LipReader(modelPath: modelPath, tokensPath: tokensPath, threads: config.threads)
    }

    public func process(_ pixelBuffer: CVPixelBuffer, ts: Double) {
        let reading = tracker.process(pixelBuffer)
        faceSeen = reading != nil
        if let reading { lastAperture = reading.aperture }
        let gray = grayFrame(from: pixelBuffer)
        let stable = reading?.stable
        // Hold the last aperture through detection dropouts: an open mouth
        // should not end a segment just because the face was briefly lost.
        let aperture = reading?.aperture ?? lastAperture
        var latestPatch: [UInt8]?
        for (aTs, patch, aAperture) in stream.push(gray: gray, ts: ts, landmarks: stable, aperture: aperture) {
            guard let patch else { continue }
            latestPatch = patch
            if let seg = segmenter.update(ts: aTs, aperture: aAperture, patch: patch) {
                submitFinal(seg)
            }
            onMouthPatch?(patch)
        }
        maybePartial(ts)
        onActivity?(segmenter.speaking, segmenter.activity, faceSeen)
        onQuality?(qualityHint(reading: reading, patch: latestPatch))
    }

    /// Actionable hints for bad camera setups - the dominant real-world
    /// accuracy factor.
    private func qualityHint(reading: FaceReading?, patch: [UInt8]?) -> String? {
        guard let reading else { return nil }
        if reading.mouthWidth < 45 { return "Move closer to the camera" }
        if let patch {
            let n = Double(patch.count)
            let mean = patch.reduce(0) { $0 + Double($1) } / n
            let variance = patch.reduce(0) { $0 + pow(Double($1) - mean, 2) } / n
            let std = variance.squareRoot()
            if mean < 40 { return "Too dark - add light" }
            if mean > 225 { return "Too bright - avoid strong backlight" }
            if std < 16 { return "Low contrast - clean the lens or add light" }
        }
        return nil
    }

    private func submitFinal(_ segment: (Double, Double)) {
        let (patches, stamps) = segmenter.slice(start: segment.0, end: segment.1)
        guard patches.count >= 5 else { return }
        let crops = resampleTo25fps(patches: patches, stamps: stamps)
        guard crops.count >= 15 else { return }
        decodeQueue.async { [weak self] in
            guard let self else { return }
            let start = Date()
            let result: (text: String, confidence: Float)
            if self.config.useTTA {
                let best = self.reader.transcribeWithTTA(crops: crops)
                result = (best.text, best.confidence)
            } else {
                result = self.reader.transcribeWithConfidence(crops: crops)
            }
            self.onInferenceTime?(Date().timeIntervalSince(start))
            if !result.text.isEmpty { self.onFinal?(result.text, result.confidence) }
        }
    }

    private func maybePartial(_ ts: Double) {
        guard config.partialInterval > 0, segmenter.speaking, !partialQueued else { return }
        guard ts - lastPartialTs >= config.partialInterval else { return }
        guard let snap = segmenter.snapshot() else { return }
        let (patches, stamps) = segmenter.slice(start: snap.0, end: snap.1)
        guard patches.count >= 20 else { return }
        let crops = resampleTo25fps(patches: patches, stamps: stamps)
        guard crops.count >= 15 else { return }
        lastPartialTs = ts
        partialQueued = true
        decodeQueue.async { [weak self] in
            guard let self else { return }
            let text = self.reader.transcribe(crops: crops)
            self.partialQueued = false
            if !text.isEmpty { self.onPartial?(text) }
        }
    }

    /// Flushes open segments and waits for pending decodes.
    public func finish() {
        for (aTs, patch, aperture) in stream.flush() {
            if let patch, let seg = segmenter.update(ts: aTs, aperture: aperture, patch: patch) {
                submitFinal(seg)
            }
        }
        if let seg = segmenter.flush() {
            submitFinal(seg)
        }
        decodeQueue.sync {}
    }
}
