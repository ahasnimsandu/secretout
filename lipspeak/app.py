"""Live camera and video-file modes."""

from __future__ import annotations

import argparse
import os
import queue
import subprocess
import sys
import time
from datetime import datetime

import cv2
import numpy as np

from .align import MouthAligner, StreamingAligner, resample_to_25fps
from .camera import Camera
from .enhance import RefinedFaceTracker, transcribe_chunked, transcribe_with_tta
from .face import FaceTracker, mouth_aperture, stable_points
from .model import LipReader
from .segmenter import SpeechSegmenter
from .ui import draw_overlay
from .worker import InferenceWorker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MEAN_FACE = os.path.join(ROOT, "assets", "20words_mean_face.npy")
DEFAULT_ONNX = os.path.join(ROOT, "models", "lipread_ctc.int8.onnx")
DEFAULT_TOKENS = os.path.join(ROOT, "models", "tokens.json")
DEFAULT_FACE_TASK = os.path.join(ROOT, "models", "face_landmarker.task")
TRANSCRIPT_DIR = os.path.join(ROOT, "transcripts")


def build_parser():
    p = argparse.ArgumentParser(
        prog="lipspeak",
        description="Live lip-reading transcription from a camera feed.",
    )
    p.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--video", default=None, help="transcribe a video file instead of the camera")
    p.add_argument("--mode", choices=["auto", "manual"], default="auto",
                   help="auto: segment by lip motion; manual: space toggles recording")
    p.add_argument("--speak", action="store_true", help="speak finished sentences aloud (macOS say)")
    p.add_argument("--no-window", action="store_true", help="headless: only print the transcript")
    p.add_argument("--dump-crops", default=None, help="write aligned mouth crops to this directory")
    p.add_argument("--save", default=None, help="transcript output path (default: transcripts/<time>.txt)")
    p.add_argument("--threads", type=int, default=0, help="onnxruntime CPU threads (0 = default)")
    # Segmentation knobs.
    p.add_argument("--on-threshold", type=float, default=0.012)
    p.add_argument("--off-threshold", type=float, default=0.005)
    p.add_argument("--min-open", type=float, default=0.04)
    p.add_argument("--max-segment", type=float, default=10.0)
    p.add_argument("--partial-interval", type=float, default=0.8,
                   help="seconds between partial decodes while speaking (0 disables)")
    p.add_argument("--no-tta", action="store_true",
                   help="disable confidence-scored test-time augmentation")
    p.add_argument("--no-refine", action="store_true",
                   help="disable re-detection of small faces on upscaled crops")
    p.add_argument("--download", action="store_true",
                   help="download the model weights into models/ and exit")
    # Path overrides (defaults live in models/ and assets/).
    p.add_argument("--onnx", default=None, help=argparse.SUPPRESS)
    p.add_argument("--tokens", default=None, help=argparse.SUPPRESS)
    p.add_argument("--face-task", default=None, help=argparse.SUPPRESS)
    p.add_argument("--mean-face", default=None, help=argparse.SUPPRESS)
    return p


class App:
    def __init__(self, args):
        self.args = args
        self.reader = LipReader(args.onnx or DEFAULT_ONNX, args.tokens or DEFAULT_TOKENS, args.threads)
        task_path = args.face_task or DEFAULT_FACE_TASK
        if args.no_refine:
            self.tracker = FaceTracker(task_path, video_mode=True)
        else:
            self.tracker = RefinedFaceTracker(
                lambda video_mode: FaceTracker(task_path, video_mode=video_mode, min_confidence=0.3)
            )
        self.aligner = MouthAligner(args.mean_face or DEFAULT_MEAN_FACE)
        self.stream = StreamingAligner(self.aligner)
        self.segmenter = SpeechSegmenter(
            on_threshold=args.on_threshold,
            off_threshold=args.off_threshold,
            min_open=args.min_open,
            max_segment=args.max_segment,
            auto=args.mode == "auto",
        )

        def final_fn(crops):
            if args.no_tta:
                return transcribe_chunked(self.reader, crops)
            text, _, _ = transcribe_with_tta(self.reader, crops)
            return text

        self.worker = InferenceWorker(self.reader, final_fn=final_fn)
        self.finals: list[str] = []
        self.partial = ""
        self.seg_id = 0
        self.submitted = 0
        self.received = 0
        self.inference_ms = None
        self.last_partial_ts = -1e9
        self.last_patch = None
        self.dump_dir = args.dump_crops
        self.dump_idx = 0
        if self.dump_dir:
            os.makedirs(self.dump_dir, exist_ok=True)

    # -- shared frame handling -----------------------------------------

    def on_aligned(self, ts, patch, aperture):
        """Feed one aligned mouth crop into segmentation. Returns final segment."""
        if patch is None:
            return None
        if self.dump_dir:
            cv2.imwrite(os.path.join(self.dump_dir, f"{self.dump_idx:06d}.png"), patch)
            self.dump_idx += 1
        self.last_patch = patch
        return self.segmenter.update(ts, aperture, patch)

    def submit_segment(self, segment):
        start, end = segment
        items, stamps = self.segmenter.slice_items(start, end)
        if len(items) < 5:
            return
        crops = resample_to_25fps(np.stack(items), stamps)
        if len(crops) < 15:
            return
        self.worker.submit_final(self.seg_id, crops)
        self.submitted += 1
        self.seg_id += 1

    def drain_results(self):
        while True:
            try:
                kind, _, text, dur = self.worker.results.get_nowait()
            except queue.Empty:
                return
            self.inference_ms = dur * 1000.0
            if kind == "final":
                self.received += 1
            if not text:
                continue
            if kind == "final":
                self.finals.append(sentence_case(text))
                self.partial = ""
                print(f"[{len(self.finals)}] {sentence_case(text)}", flush=True)
                if self.args.speak:
                    subprocess.Popen(["/usr/bin/say", sentence_case(text)])
            else:
                self.partial = text

    def maybe_partial(self, ts):
        if self.args.partial_interval <= 0 or not self.segmenter.speaking:
            return
        if ts - self.last_partial_ts < self.args.partial_interval:
            return
        snap = self.segmenter.snapshot(ts)
        if not snap:
            return
        items, stamps = self.segmenter.slice_items(*snap)
        if len(items) < 20:
            return
        crops = resample_to_25fps(np.stack(items), stamps)
        if len(crops) >= 15:
            self.worker.submit_partial(crops)
            self.last_partial_ts = ts

    def save_transcript(self):
        path = self.args.save
        if path is None:
            os.makedirs(TRANSCRIPT_DIR, exist_ok=True)
            path = os.path.join(TRANSCRIPT_DIR, datetime.now().strftime("%Y%m%d-%H%M%S") + ".txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.finals) + ("\n" if self.finals else ""))
        print(f"saved transcript to {path}")
        return path

    # -- live camera mode ----------------------------------------------

    def run_live(self):
        cam = Camera(self.args.camera, self.args.width, self.args.height)
        t0 = time.monotonic()
        last_count = 0
        fps_smooth = 0.0
        ts = 0.0
        show = not self.args.no_window
        try:
            while True:
                got = cam.read_latest(last_count)
                if got is None:
                    time.sleep(0.002)
                    if show:
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord("q"):
                            break
                    continue
                frame, ts_wall, last_count = got
                ts = ts_wall - t0
                dt = ts - getattr(self, "_last_ts", ts)
                self._last_ts = ts
                if dt > 0:
                    fps_smooth = 0.9 * fps_smooth + 0.1 * (1.0 / dt) if fps_smooth else 1.0 / dt

                landmarks = self.tracker.process(frame, int(ts * 1000))
                if landmarks is not None:
                    stable = stable_points(landmarks)
                    aperture = mouth_aperture(landmarks)
                else:
                    stable, aperture = None, 0.0

                for a_ts, patch, a_ap in self.stream.push(frame, ts, stable, aperture):
                    seg = self.on_aligned(a_ts, patch, a_ap)
                    if seg:
                        self.submit_segment(seg)
                self.maybe_partial(ts)
                self.drain_results()

                if show:
                    view = draw_overlay(
                        frame,
                        patch=self.last_patch,
                        speaking=self.segmenter.speaking or self.segmenter.manual_recording,
                        activity=self.segmenter.activity,
                        threshold=self.args.on_threshold,
                        face_found=landmarks is not None,
                        fps=fps_smooth,
                        final_lines=self.finals,
                        partial=self.partial,
                        mode=self.args.mode,
                        recording=self.segmenter.manual_recording,
                        inference_ms=self.inference_ms,
                    )
                    cv2.imshow("LipSpeak - live lip reading", view)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    elif key == ord("c"):
                        self.finals.clear()
                        self.partial = ""
                    elif key == ord("s"):
                        self.save_transcript()
                    elif key == ord("t"):
                        self.segmenter.auto = not self.segmenter.auto
                        self.args.mode = "auto" if self.segmenter.auto else "manual"
                        print(f"mode: {self.args.mode}")
                    elif key == ord(" "):
                        seg = self.segmenter.toggle_manual(ts)
                        if seg:
                            self.submit_segment(seg)
                    elif key in (ord("+"), ord("=")):
                        self.segmenter.on_threshold *= 1.2
                    elif key == ord("-"):
                        self.segmenter.on_threshold /= 1.2
        finally:
            for a_ts, patch, a_ap in self.stream.flush():
                seg = self.on_aligned(a_ts, patch, a_ap)
                if seg:
                    self.submit_segment(seg)
            tail = self.segmenter.flush(ts)
            if tail:
                self.submit_segment(tail)
            self._wait_pending()
            self.worker.stop()
            cam.close()
            if show:
                cv2.destroyAllWindows()
        if self.finals:
            self.save_transcript()

    def _wait_pending(self):
        """Wait until every submitted segment has been decoded."""
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and self.received < self.submitted:
            self.drain_results()
            time.sleep(0.05)
        self.drain_results()

    # -- video file mode ------------------------------------------------

    def run_video(self, path):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            sys.exit(f"could not open video {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        t = 0.0
        ts = 0.0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                ts = t / fps
                t += 1
                landmarks = self.tracker.process(frame, int(ts * 1000))
                if landmarks is not None:
                    stable = stable_points(landmarks)
                    aperture = mouth_aperture(landmarks)
                else:
                    stable, aperture = None, 0.0
                for a_ts, patch, a_ap in self.stream.push(frame, ts, stable, aperture):
                    seg = self.on_aligned(a_ts, patch, a_ap)
                    if seg:
                        self.submit_segment(seg)
                self.drain_results()
        finally:
            cap.release()
            for a_ts, patch, a_ap in self.stream.flush():
                seg = self.on_aligned(a_ts, patch, a_ap)
                if seg:
                    self.submit_segment(seg)
            tail = self.segmenter.flush(ts)
            if tail:
                self.submit_segment(tail)
            self._wait_pending()
            self.worker.stop()
        if self.finals:
            self.save_transcript()
        else:
            print("no speech segments detected")


def sentence_case(text: str) -> str:
    text = text.strip().lower()
    if not text:
        return text
    out = text[0].upper() + text[1:]
    for i, ch in enumerate(out[:-1]):
        if ch in ".?!" and out[i + 1] == " ":
            out = out[: i + 2] + out[i + 2].upper() + out[i + 3:]
    return out


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.download:
        from .download import download

        download(os.path.join(ROOT, "models"))
        return
    for path, label in [
        (DEFAULT_ONNX, "VSR model"),
        (DEFAULT_TOKENS, "tokenizer"),
        (DEFAULT_FACE_TASK, "face landmarker"),
        (DEFAULT_MEAN_FACE, "mean face"),
    ]:
        if not os.path.exists(path):
            sys.exit(
                f"missing {label}: {path}\nRun: python run.py --download   (or see README)"
            )
    app = App(args)
    try:
        if args.video:
            app.run_video(args.video)
        else:
            app.run_live()
    except KeyboardInterrupt:
        pass
    finally:
        app.tracker.close()


if __name__ == "__main__":
    main()
