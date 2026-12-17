# SecretOut

Live lip-reading transcription: point your webcam at your face, and the app
reads your lips and prints text as you speak - no microphone needed.

Two implementations live here:

- **`macos/`** - the native macOS app (SwiftUI + Apple Vision + ONNX Runtime),
  shipped as `SecretOut.app` with the model bundled inside.
- **`lipspeak/`** - a Python reference pipeline used for research and
  accuracy evaluation (MediaPipe + onnxruntime).

## How it works

```
webcam -> face landmarks -> 4 stable points (eyes, nose, mouth)
       -> similarity transform to canonical face (Auto-AVSR geometry)
       -> 88x88 grayscale mouth crops at 25 fps
       -> mouth-motion speech segmentation -> CTC visual-speech model (ONNX)
       -> greedy CTC decode -> rolling transcript
```

- **Mouth alignment**: port of Auto-AVSR's preprocessing geometry
  (Apache 2.0), using the canonical mean face from the same project.
- **VSR model**: int8 ONNX export of Auto-AVSR `LRS3_V_WER19.1`
  (visual-only, English, ~28.5% WER with greedy CTC on LRS3), mirrored at
  `eschmechel/auto-avsr-lrs3-vsr-int8-onnx` on Hugging Face.
- **Face landmarks**: Apple Vision on macOS, MediaPipe in the Python pipeline.

## Accuracy features (low-quality cameras)

- **Scale-adaptive segmentation**: lip-opening thresholds auto-calibrate to
  each camera instead of using fixed pixel values (blurry webcams attenuate
  lip motion by ~7x).
- **Small-face refinement**: when the mouth is tiny in the frame, landmarks
  are re-detected on an upscaled face crop.
- **Upscale-retry detection**: missed detections are retried on an upscaled
  frame.
- **Confidence-scored TTA**: if a first reading is not confident, mirrored /
  contrast-equalised / sharpened variants are tried and the most confident
  reading wins.
- **Exact 25 fps resampling** regardless of camera frame rate.

## macOS app

Requirements: macOS 14+, Xcode command line tools, and the model files in
`models/` (see *Model files* below).

```bash
bash scripts/build_app.sh     # builds dist/SecretOut.app (self-contained)
open dist/SecretOut.app
```

The app bundles the ONNX model, tokenizer and runtime - nothing is downloaded
at runtime, nothing leaves your machine. First launch asks for camera access
(System Settings > Privacy & Security > Camera).

App features: live camera preview with mouth-crop preview, in-progress and
final transcripts, optional spoken playback of finished sentences (macOS
text-to-speech), save/copy transcript, auto or manual recording.

## Python reference pipeline

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py --download      # fetch the model files into models/
python run.py                 # live camera
python run.py --video talk.mp4 # offline transcription
python -m unittest discover -s tests
```

## Model files

`models/` is not checked into git. Fetch it with:

- Python: `python run.py --download`
- macOS app only: download these two files into `models/`:
  - https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/lipread_ctc.int8.onnx
  - https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/tokens.json

## Evaluation

`scripts/evaluate.py` measures WER against Whisper ground truth on a video,
including a degraded 320x240 "cheap webcam" condition:

| condition | WER |
|---|---|
| clean video | ~61% |
| clean + TTA | ~61% |
| degraded, before fixes | 100% (no output) |
| degraded, after fixes | transcribed (high WER - see below) |

The LRS3 benchmark numbers (~28%) are for studio-quality TED/BBC footage;
real-world webcams are much harder. Treat SecretOut as an assistive tool.

## Accuracy in the real world - honestly

The model's LRS3 benchmark (~28% WER) is studio TED/BBC footage. On ordinary
webcam video we measured 60-75% WER. Experiments that did **not** move the
needle (documented so nobody repeats them): CTC beam search with a word
unigram LM, crop-shift log-prob ensembling, contrast variants. The errors are
model-capability limited, not alignment limited.

What does help, and is built in:

- a good camera setup (the app now shows live hints: move closer / add light /
  low contrast)
- confidence marking: low-confidence lines are shown gray + italic instead of
  being silently committed
- scale-adaptive segmentation, small-face refinement and upscale-retry
  detection (see above)

To go significantly beyond this you need a bigger VSR model (AV-HuBERT large,
VSP-LLM...) trained on far more data - these are GB-scale downloads.

## Limitations

- English only; the model was trained on TED/BBC-style footage.
- Lip reading is inherently ambiguous - many sounds look identical on the lips.
- The model weights derive from LRS3 training data: **research and
  non-commercial use only**.
