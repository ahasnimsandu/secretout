import AVFoundation
import CoreImage
import SwiftUI
import SecretOutCore

/// Owns the camera session and drives the lip-reading pipeline.
final class CameraController: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    struct TranscriptLine: Identifiable {
        let id = UUID()
        let text: String
        let confidence: Float
    }

    @Published var running = false
    @Published var transcript: [TranscriptLine] = []
    @Published var partial = ""
    @Published var speaking = false
    @Published var activity: Double = 0
    @Published var faceFound = false
    @Published var inferenceMs: Double?
    @Published var mouthImage: CGImage?
    @Published var speakAloud = false
    @Published var qualityHint: String?
    @Published var status = "ready"

    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "secretout.camera")
    private var pipeline: LipPipeline?
    private var startTime = Date()
    private let synthesizer = AVSpeechSynthesizer()

    override init() {
        super.init()
    }

    private func locateModel() -> (String, String)? {
        if let onnx = Bundle.main.url(forResource: "lipread_ctc.int8", withExtension: "onnx"),
           let tokens = Bundle.main.url(forResource: "tokens", withExtension: "json") {
            return (onnx.path, tokens.path)
        }
        // Development fallback: models/ next to the package.
        let fm = FileManager.default
        for base in [fm.currentDirectoryPath, Bundle.main.bundlePath] {
            let onnx = base + "/models/lipread_ctc.int8.onnx"
            let tokens = base + "/models/tokens.json"
            if fm.fileExists(atPath: onnx) && fm.fileExists(atPath: tokens) {
                return (onnx, tokens)
            }
        }
        // macOS/../models relative to the executable inside macos/.build
        let exec = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
        var dir = exec
        for _ in 0..<6 {
            let onnx = dir.appendingPathComponent("models/lipread_ctc.int8.onnx").path
            let tokens = dir.appendingPathComponent("models/tokens.json").path
            if fm.fileExists(atPath: onnx) && fm.fileExists(atPath: tokens) {
                return (onnx, tokens)
            }
            dir = dir.deletingLastPathComponent()
        }
        return nil
    }

    func start() {
        guard AVCaptureDevice.authorizationStatus(for: .video) == .authorized ||
              AVCaptureDevice.authorizationStatus(for: .video) == .notDetermined else {
            status = "camera access denied - enable it in System Settings"
            return
        }
        guard let (onnx, tokens) = locateModel() else {
            status = "model files not found"
            return
        }
        let config = LipPipeline.Config()
        pipeline = LipPipeline(modelPath: onnx, tokensPath: tokens, config: config)
        pipeline?.onFinal = { [weak self] text, confidence in
            DispatchQueue.main.async {
                guard let self else { return }
                self.transcript.append(TranscriptLine(text: text, confidence: confidence))
                self.partial = ""
                if self.speakAloud {
                    let utterance = AVSpeechUtterance(string: text)
                    utterance.voice = AVSpeechSynthesisVoice(language: "en-US")
                    self.synthesizer.speak(utterance)
                }
            }
        }
        pipeline?.onPartial = { [weak self] text in
            DispatchQueue.main.async { self?.partial = text }
        }
        pipeline?.onInferenceTime = { [weak self] seconds in
            DispatchQueue.main.async { self?.inferenceMs = seconds * 1000 }
        }
        pipeline?.onActivity = { [weak self] speaking, activity, faceFound in
            DispatchQueue.main.async {
                self?.speaking = speaking
                self?.activity = activity
                self?.faceFound = faceFound
            }
        }
        pipeline?.onQuality = { [weak self] hint in
            DispatchQueue.main.async { self?.qualityHint = hint }
        }
        pipeline?.onMouthPatch = { [weak self] patch in
            guard let patch else { return }
            let image = Self.grayImage(patch, width: 96, height: 96)
            DispatchQueue.main.async { self?.mouthImage = image }
        }
        configureSession()
        startTime = Date()
        status = "running"
        running = true
        queue.async { self.session.startRunning() }
    }

    private func configureSession() {
        session.beginConfiguration()
        session.sessionPreset = .high
        for input in session.inputs { session.removeInput(input) }
        for output in session.outputs { session.removeOutput(output) }
        if let device = AVCaptureDevice.default(for: .video),
           let input = try? AVCaptureDeviceInput(device: device),
           session.canAddInput(input) {
            session.addInput(input)
        }
        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        if session.canAddOutput(output) {
            session.addOutput(output)
        }
        session.commitConfiguration()
    }

    func stop() {
        queue.async {
            self.session.stopRunning()
            self.pipeline?.finish()
            DispatchQueue.main.async {
                self.running = false
                self.status = "stopped"
            }
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let buffer = CMSampleBufferGetImageBuffer(sampleBuffer), let pipeline else { return }
        let ts = Date().timeIntervalSince(startTime)
        pipeline.process(buffer, ts: ts)
    }

    func clearTranscript() {
        transcript.removeAll()
        partial = ""
    }

    func transcriptText() -> String {
        transcript.map(\.text).joined(separator: "\n")
    }

    func copyTranscript() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(transcriptText(), forType: .string)
    }

    func saveTranscript() {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "secretout-transcript.txt"
        panel.allowedContentTypes = [.plainText]
        if panel.runModal() == .OK, let url = panel.url {
            try? transcriptText().write(to: url, atomically: true, encoding: .utf8)
        }
    }

    /// Builds a CGImage from a grayscale patch for the mouth preview.
    static func grayImage(_ data: [UInt8], width: Int, height: Int) -> CGImage? {
        var scaled = [UInt8](repeating: 0, count: width * height * 4)
        for i in 0..<(width * height) {
            let v = data[i]
            scaled[i * 4] = v
            scaled[i * 4 + 1] = v
            scaled[i * 4 + 2] = v
            scaled[i * 4 + 3] = 255
        }
        return scaled.withUnsafeBufferPointer { buf in
            CGContext(
                data: UnsafeMutableRawPointer(mutating: buf.baseAddress),
                width: width, height: height,
                bitsPerComponent: 8, bytesPerRow: width * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            )?.makeImage()
        }
    }
}
