import COnnxRuntime
import Foundation

/// Thin wrapper around the ONNX Runtime C API.
public final class OrtEnv {
    public static let shared = OrtEnv()

    public let api: UnsafePointer<OrtApi>
    let env: OpaquePointer

    private init() {
        guard let base = OrtGetApiBase(), let api = base.pointee.GetApi(UInt32(ORT_API_VERSION)) else {
            fatalError("ONNX Runtime API unavailable")
        }
        self.api = api
        var env: OpaquePointer?
        check(api.pointee.CreateEnv(ORT_LOGGING_LEVEL_WARNING, "secretout", &env))
        self.env = env!
    }
}

@inline(__always)
func check(_ status: OrtStatusPtr?) {
    guard let status else { return }
    let api = OrtEnv.shared.api
    let message = api.pointee.GetErrorMessage(status).map { String(cString: $0) } ?? "unknown"
    api.pointee.ReleaseStatus(status)
    fatalError("ONNX Runtime error: \(message)")
}

public final class OrtSession {
    let session: OpaquePointer
    let memoryInfo: OpaquePointer
    let inputName: String
    let outputName: String

    public init(modelPath: String, threads: Int32 = 0) {
        let api = OrtEnv.shared.api
        var options: OpaquePointer?
        check(api.pointee.CreateSessionOptions(&options))
        defer { api.pointee.ReleaseSessionOptions(options) }
        if threads > 0 {
            check(api.pointee.SetIntraOpNumThreads(options, threads))
        }
        var session: OpaquePointer?
        modelPath.withCString { path in
            check(api.pointee.CreateSession(OrtEnv.shared.env, path, options, &session))
        }
        self.session = session!
        var memInfo: OpaquePointer?
        check(api.pointee.CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memInfo))
        self.memoryInfo = memInfo!
        self.inputName = "video"
        self.outputName = "log_probs"
    }

    deinit {
        let api = OrtEnv.shared.api
        api.pointee.ReleaseMemoryInfo(memoryInfo)
        api.pointee.ReleaseSession(session)
    }

    /// Runs the VSR model on normalized input [1, 1, T, 88, 88], returns [T, vocab].
    public func run(_ input: [Float], frames: Int, vocab: Int) -> [Float] {
        let api = OrtEnv.shared.api
        var shape: [Int64] = [1, 1, Int64(frames), 88, 88]
        var tensor: OpaquePointer?
        input.withUnsafeBufferPointer { buffer in
            check(api.pointee.CreateTensorWithDataAsOrtValue(
                memoryInfo,
                UnsafeMutableRawPointer(mutating: buffer.baseAddress),
                buffer.count * MemoryLayout<Float>.size,
                &shape,
                shape.count,
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                &tensor
            ))
        }
        defer { api.pointee.ReleaseValue(tensor) }
        var output: OpaquePointer?
        inputName.withCString { inName in
            outputName.withCString { outName in
                var inputNames: [UnsafePointer<CChar>?] = [inName]
                var outputNames: [UnsafePointer<CChar>?] = [outName]
                var inputs: [OpaquePointer?] = [tensor]
                var outputs: [OpaquePointer?] = [nil]
                check(api.pointee.Run(
                    session, nil,
                    &inputNames, &inputs, 1,
                    &outputNames, 1, &outputs
                ))
                output = outputs[0]
            }
        }
        defer { api.pointee.ReleaseValue(output) }
        var info: OpaquePointer?
        check(api.pointee.GetTensorTypeAndShape(output, &info))
        defer { api.pointee.ReleaseTensorTypeAndShapeInfo(info) }
        var count = 0
        check(api.pointee.GetTensorShapeElementCount(info, &count))
        var raw: UnsafeMutableRawPointer?
        check(api.pointee.GetTensorMutableData(output, &raw))
        let floats = raw!.assumingMemoryBound(to: Float.self)
        return Array(UnsafeBufferPointer(start: floats, count: count))
    }
}
