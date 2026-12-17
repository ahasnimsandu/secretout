import Foundation

/// Detects speaking turns from lip motion (port of the Python segmenter).
public final class SpeechSegmenter {
    public var onThreshold: Double
    public var offThreshold: Double
    public var minOpen: Double
    public var minSpeech: Double
    public var hangover: Double
    public var maxSegment: Double
    public var preroll: Double
    public var postroll: Double

    private struct Item {
        let ts: Double
        let patch: [UInt8]
    }

    private var buffer: [Item] = []
    private var historySec: Double
    private var calibrationSec: Double = 3.0
    private var minRange: Double = 0.008
    private var calib: [(Double, Double)] = []
    private var prevOpen: Double?
    private var deltas: [(Double, Double)] = []
    private var activityWindow: Double
    public private(set) var activity: Double = 0
    public private(set) var openness: Double = 0
    public private(set) var speaking = false
    private var segStart: Double = 0
    private var lastActive: Double = 0
    private var maxOpenInSeg: Double = 0
    private var lastTs: Double = 0

    public init(
        historySec: Double = 15,
        activityWindow: Double = 0.30,
        onThreshold: Double = 0.12,
        offThreshold: Double = 0.045,
        minOpen: Double = 0.4,
        minSpeech: Double = 0.30,
        hangover: Double = 0.35,
        preroll: Double = 0.40,
        postroll: Double = 0.25,
        maxSegment: Double = 10
    ) {
        self.historySec = historySec
        self.activityWindow = activityWindow
        self.onThreshold = onThreshold
        self.offThreshold = offThreshold
        self.minOpen = minOpen
        self.minSpeech = minSpeech
        self.hangover = hangover
        self.preroll = preroll
        self.postroll = postroll
        self.maxSegment = maxSegment
    }

    /// Feeds one aligned frame. Returns a finished (start, end) segment.
    public func update(ts: Double, aperture: Double, patch: [UInt8]) -> (Double, Double)? {
        lastTs = ts
        buffer.append(Item(ts: ts, patch: patch))
        while let first = buffer.first, ts - first.ts > historySec {
            buffer.removeFirst()
        }
        // Local dynamic range -> scale-invariant openness.
        calib.append((ts, aperture))
        while let first = calib.first, ts - first.0 > calibrationSec {
            calib.removeFirst()
        }
        let values = calib.map(\.1).sorted()
        var low = 0.0
        var high = 1.0
        if values.count >= 8 {
            low = values[Int(Double(values.count - 1) * 0.10)]
            high = values[Int(Double(values.count - 1) * 0.90)]
        }
        let span = high - low
        openness = span < minRange ? 0 : min(max((aperture - low) / span, 0), 1.5)

        let delta = prevOpen.map { abs(openness - $0) } ?? 0
        prevOpen = openness
        deltas.append((ts, delta))
        while let first = deltas.first, ts - first.0 > activityWindow {
            deltas.removeFirst()
        }
        activity = deltas.isEmpty ? 0 : deltas.map(\.1).reduce(0, +) / Double(deltas.count)

        if !speaking {
            if activity > onThreshold && openness > minOpen {
                speaking = true
                segStart = ts
                lastActive = ts
                maxOpenInSeg = openness
            }
            return nil
        }
        maxOpenInSeg = max(maxOpenInSeg, openness)
        if activity > offThreshold || openness > minOpen {
            lastActive = ts
        }
        let longEnough = ts - segStart >= maxSegment
        let quiet = ts - lastActive >= hangover
        if longEnough || quiet {
            return close(ts)
        }
        return nil
    }

    private func close(_ ts: Double) -> (Double, Double)? {
        let start = max(segStart - preroll, buffer.first?.ts ?? segStart)
        let end = min(lastActive + postroll, ts)
        let duration = lastActive - segStart
        speaking = false
        guard duration >= minSpeech, maxOpenInSeg >= minOpen else { return nil }
        return (start, end)
    }

    /// Force-closes whatever is open (end of stream).
    public func flush() -> (Double, Double)? {
        speaking ? close(lastTs) : nil
    }

    /// Buffered patches with timestamps inside [start, end].
    public func slice(start: Double, end: Double) -> ([[UInt8]], [Double]) {
        var patches: [[UInt8]] = []
        var stamps: [Double] = []
        for item in buffer where item.ts >= start - 1e-6 && item.ts <= end + 1e-6 {
            patches.append(item.patch)
            stamps.append(item.ts)
        }
        return (patches, stamps)
    }

    /// Current in-progress segment for partial decoding.
    public func snapshot() -> (Double, Double)? {
        guard speaking else { return nil }
        let start = max(segStart - preroll, buffer.first?.ts ?? segStart)
        return (start, lastTs)
    }
}

/// Resamples a variable-rate crop sequence onto a fixed 25 fps grid.
public func resampleTo25fps(patches: [[UInt8]], stamps: [Double]) -> [[UInt8]] {
    guard patches.count >= 2 else { return patches }
    var out: [[UInt8]] = []
    var t = stamps[0]
    while t < stamps[stamps.count - 1] {
        var best = 0
        var bestDist = Double.infinity
        for (i, s) in stamps.enumerated() {
            let d = abs(s - t)
            if d < bestDist {
                bestDist = d
                best = i
            }
        }
        out.append(patches[best])
        t += 1.0 / 25.0
    }
    return out
}
