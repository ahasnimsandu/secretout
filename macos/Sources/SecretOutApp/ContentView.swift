import SwiftUI

struct ContentView: View {
    @ObservedObject var camera: CameraController

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 16) {
                cameraPane
                transcriptPane
            }
            .padding(16)
            Divider()
            statusBar
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    // -- camera ----------------------------------------------------------

    private var cameraPane: some View {
        ZStack(alignment: .bottomTrailing) {
            RoundedRectangle(cornerRadius: 12)
                .fill(Color.black)
            CameraPreview(session: camera.session)
                .clipShape(RoundedRectangle(cornerRadius: 12))
            if !camera.running {
                VStack(spacing: 14) {
                    Image(systemName: "mouth")
                        .font(.system(size: 52))
                        .foregroundStyle(.white.opacity(0.8))
                    Text("SecretOut reads your lips")
                        .font(.title3.weight(.semibold))
                        .foregroundStyle(.white)
                    Button {
                        camera.start()
                    } label: {
                        Label("Start listening", systemImage: "video.fill")
                            .padding(.horizontal, 8)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            if let mouth = camera.mouthImage {
                VStack {
                    HStack {
                        Spacer()
                        Image(decorative: mouth, scale: 1)
                            .resizable()
                            .frame(width: 96, height: 96)
                            .overlay(Rectangle().stroke(.white.opacity(0.5), lineWidth: 1))
                            .padding(10)
                    }
                    Spacer()
                }
            }
        }
        .frame(minWidth: 420, minHeight: 320)
    }

    // -- transcript --------------------------------------------------------

    private var transcriptPane: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Transcript")
                    .font(.headline)
                Spacer()
                Toggle(isOn: $camera.speakAloud) {
                    Label("Speak", systemImage: "speaker.wave.2")
                }
                .toggleStyle(.switch)
                .controlSize(.small)
            }
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(camera.transcript) { line in
                            Text(line.text)
                                .font(.system(.body, design: .monospaced))
                                .foregroundStyle(line.confidence >= 0.5 ? Color.primary : Color.secondary)
                                .italic(line.confidence < 0.5)
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        if !camera.partial.isEmpty {
                            Text(camera.partial)
                                .font(.system(.body, design: .monospaced))
                                .foregroundStyle(.orange)
                        }
                        Color.clear.frame(height: 1).id("bottom")
                    }
                }
                .onChange(of: camera.transcript.count) {
                    proxy.scrollTo("bottom", anchor: .bottom)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            HStack(spacing: 8) {
                Button {
                    if camera.running { camera.stop() } else { camera.start() }
                } label: {
                    Label(camera.running ? "Stop" : "Start",
                          systemImage: camera.running ? "stop.fill" : "mic.fill")
                }
                Button("Clear") { camera.clearTranscript() }
                    .disabled(camera.transcript.isEmpty)
                Button("Copy") { camera.copyTranscript() }
                    .disabled(camera.transcript.isEmpty)
                Button("Save") { camera.saveTranscript() }
                    .disabled(camera.transcript.isEmpty)
                Spacer()
            }
        }
        .padding(14)
        .frame(minWidth: 360, maxWidth: .infinity)
        .background(RoundedRectangle(cornerRadius: 12).fill(Color(nsColor: .controlBackgroundColor)))
    }

    // -- status ------------------------------------------------------------

    private var statusBar: some View {
        HStack(spacing: 18) {
            Label(camera.faceFound ? "face" : "no face",
                  systemImage: "face.smiling")
                .foregroundStyle(camera.faceFound ? .green : .secondary)
            Label(camera.speaking ? "speaking" : "listening",
                  systemImage: camera.speaking ? "waveform" : "ear")
                .foregroundStyle(camera.speaking ? .red : .secondary)
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule().fill(.quaternary)
                    Capsule()
                        .fill(camera.activity > 0.12 ? Color.green : Color.secondary)
                        .frame(width: geo.size.width * min(1, camera.activity / 0.36))
                }
            }
            .frame(width: 160, height: 8)
            if let ms = camera.inferenceMs {
                Text(String(format: "inference %.0f ms", ms))
                    .foregroundStyle(.secondary)
            }
            if let hint = camera.qualityHint {
                Label(hint, systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.orange)
            }
            Spacer()
            Text(camera.status)
                .foregroundStyle(.secondary)
        }
        .font(.callout)
        .padding(.horizontal, 18)
        .padding(.vertical, 10)
    }
}
