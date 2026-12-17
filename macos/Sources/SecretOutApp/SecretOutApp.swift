import SwiftUI
import AVFoundation

@main
struct SecretOutApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate
    @StateObject private var camera = CameraController()

    var body: some Scene {
        WindowGroup("SecretOut") {
            ContentView(camera: camera)
        }
        .windowStyle(.titleBar)
        .defaultSize(width: 1000, height: 620)
        .commands {
            CommandGroup(replacing: .saveItem) {
                Button("Save Transcript") { camera.saveTranscript() }
                    .keyboardShortcut("s")
                Button("Copy Transcript") { camera.copyTranscript() }
                    .keyboardShortcut("c", modifiers: [.command, .shift])
                Button("Clear Transcript") { camera.clearTranscript() }
                    .keyboardShortcut("k")
            }
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.activate(ignoringOtherApps: true)
        AVCaptureDevice.requestAccess(for: .video) { _ in }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}
