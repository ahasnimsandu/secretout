import Foundation
import AVFoundation
import SecretOutCore

// Headless transcription of a video file, for testing and automation:
//   secretout-cli --video talk.mp4 [--models models] [--no-tta]

struct Options {
    var video: String?
    var models = "models"
    var useTTA = true
    var maxSegment = 10.0
    var hangover = 0.35
    var dumpCrops: String?
}

var opts = Options()
var args = Array(CommandLine.arguments.dropFirst())
while !args.isEmpty {
    switch args.removeFirst() {
    case "--video": opts.video = args.removeFirst()
    case "--models": opts.models = args.removeFirst()
    case "--no-tta": opts.useTTA = false
    case "--max-segment": opts.maxSegment = Double(args.removeFirst()) ?? 10
    case "--hangover": opts.hangover = Double(args.removeFirst()) ?? 0.35
    case "--dump-crops": opts.dumpCrops = args.removeFirst()
    default:
        FileHandle.standardError.write("unknown option\n".data(using: .utf8)!)
        exit(2)
    }
}
guard let video = opts.video else {
    print("usage: secretout-cli --video <file> [--models dir] [--no-tta]")
    exit(2)
}

let modelPath = opts.models + "/lipread_ctc.int8.onnx"
let tokensPath = opts.models + "/tokens.json"
let asset = AVURLAsset(url: URL(fileURLWithPath: video))
guard let track = asset.tracks(withMediaType: .video).first else {
    print("no video track in \(video)")
    exit(1)
}
let reader = try AVAssetReader(asset: asset)
let output = AVAssetReaderTrackOutput(
    track: track,
    outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
)
reader.add(output)
reader.startReading()

var config = LipPipeline.Config()
config.useTTA = opts.useTTA
config.maxSegment = opts.maxSegment
config.hangover = opts.hangover
config.partialInterval = 0
let pipeline = LipPipeline(modelPath: modelPath, tokensPath: tokensPath, config: config)
var lineCount = 0
pipeline.onFinal = { text, _ in
    lineCount += 1
    print("[\(lineCount)] \(text)")
    fflush(stdout)
}
var dumpHandle: FileHandle?
if let dumpCrops = opts.dumpCrops {
    FileManager.default.createFile(atPath: dumpCrops, contents: nil)
    dumpHandle = FileHandle(forWritingAtPath: dumpCrops)
    pipeline.onMouthPatch = { patch in
        if let patch { dumpHandle?.write(Data(patch)) }
    }
}

let fps = track.nominalFrameRate > 0 ? Double(track.nominalFrameRate) : 25
var index = 0
while let sample = output.copyNextSampleBuffer() {
    guard let buffer = CMSampleBufferGetImageBuffer(sample) else { continue }
    pipeline.process(buffer, ts: Double(index) / fps)
    index += 1
}
pipeline.finish()
if lineCount == 0 { print("no speech segments detected") }
