#!/bin/bash
# Builds dist/SecretOut.app - a self-contained macOS app with the models bundled.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> building (release)"
cd macos
swift build --build-system native -c release 2>&1 | grep -E "error|Build complete" || true
BIN_DIR=.build/arm64-apple-macosx/release
cd ..

echo "==> assembling app bundle"
APP=dist/SecretOut.app
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

cp "macos/$BIN_DIR/SecretOut" "$APP/Contents/MacOS/SecretOut"
cp macos/Info.plist "$APP/Contents/Info.plist"
cp macos/AppIcon.icns "$APP/Contents/Resources/AppIcon.icns"

# Bundle the ONNX Runtime dylibs next to the executable (rpath @executable_path).
ORT=vendor/onnxruntime-osx-arm64-1.32.0/lib
cp -L "$ORT/libonnxruntime.1.32.0.dylib" "$APP/Contents/MacOS/libonnxruntime.1.32.0.dylib"
ln -sf libonnxruntime.1.32.0.dylib "$APP/Contents/MacOS/libonnxruntime.1.dylib"
ln -sf libonnxruntime.1.dylib "$APP/Contents/MacOS/libonnxruntime.dylib"

# Everything the model needs lives inside the app.
cp models/lipread_ctc.int8.onnx "$APP/Contents/Resources/"
cp models/tokens.json "$APP/Contents/Resources/"

echo "==> signing (ad-hoc)"
codesign --force --deep --sign - "$APP"

echo "==> done: $APP ($(du -sh "$APP" | cut -f1))"
