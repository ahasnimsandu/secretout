"""Accuracy helpers: confidence-scored TTA, preprocessing variants, chunking.

The VSR model's greedy CTC output can be improved for low-quality cameras by
trying cheap input variants and keeping the most confident reading, instead of
trusting a single pass:

  - identity       : plain aligned crops
  - hflip          : mirrored crops (standard TTA for faces)
  - clahe          : local contrast equalisation (dim / uneven lighting)
  - sharpen        : unsharp mask (soft / out-of-focus webcams)

Variants are only tried when the identity pass is not already very confident,
so the common case stays real-time.
"""

from __future__ import annotations

import numpy as np
import cv2

from .align import to_model_input

BLANK = 0


def ctc_confidence(log_probs: np.ndarray) -> float:
    """Mean probability of the argmax path, restricted to non-blank frames."""
    probs = np.exp(log_probs - log_probs.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    best = probs.max(axis=-1)
    ids = probs.argmax(axis=-1)
    non_blank = best[ids != BLANK]
    if len(non_blank) == 0:
        return float(best.mean()) if len(best) else 0.0
    return float(non_blank.mean())


def _clahe(crops: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    return np.stack([clahe.apply(p) for p in crops])


def _sharpen(crops: np.ndarray) -> np.ndarray:
    blur = np.stack([cv2.GaussianBlur(p, (0, 0), 1.2) for p in crops])
    sharp = crops.astype(np.float32) + 1.0 * (crops.astype(np.float32) - blur)
    return np.clip(sharp, 0, 255).astype(np.uint8)


VARIANTS = {
    "identity": lambda c: c,
    "hflip": lambda c: c[:, :, ::-1],
    "clahe": _clahe,
    "sharpen": _sharpen,
}


def transcribe_with_tta(
    reader,
    crops96: np.ndarray,
    try_variants: bool = True,
    confident_enough: float = 0.72,
):
    """Returns (text, confidence, variant_name).

    Always runs the identity pass. If it is not confident and try_variants is
    set, also tries hflip, clahe and sharpen and keeps the best reading.
    """
    order = ["identity"]
    if try_variants:
        order += ["hflip", "clahe", "sharpen"]

    best = ("", -1.0, "identity")
    for name in order:
        crops = VARIANTS[name](crops96)
        log_probs = reader.log_probs(crops)
        conf = ctc_confidence(log_probs)
        text = reader.decode(log_probs)
        if conf > best[1]:
            best = (text, conf, name)
        if name == "identity" and conf >= confident_enough:
            break
    return best


def transcribe_chunked(reader, crops96: np.ndarray, max_frames: int = 480, overlap: int = 20):
    """Decode arbitrarily long sequences in overlapping chunks and stitch.

    The split point inside each overlap is placed at the lowest-confidence
    frame so the join lands on a likely word boundary.
    """
    if len(crops96) <= max_frames:
        return reader.transcribe(crops96)

    texts, start = [], 0
    while start < len(crops96):
        end = min(start + max_frames, len(crops96))
        chunk = crops96[start:end]
        if end - start > overlap * 2 and start > 0:
            # refine the start of this chunk to the best cut inside the overlap
            probe = crops96[max(0, start - overlap): start + overlap]
            log_probs = reader.log_probs(probe)
            m = log_probs.max(-1, keepdims=True)
            probs = np.exp(log_probs - m)
            probs /= probs.sum(-1, keepdims=True)
            conf = probs.max(-1)
            cut = max(0, start - overlap) + int(np.argmin(conf))
            chunk = crops96[cut:end]
        text = reader.transcribe(chunk)
        if text:
            texts.append(text)
        if end >= len(crops96):
            break
        start = end
    # naive stitch: drop a repeated prefix from the previous chunk's tail
    out = ""
    for t in texts:
        words = t.split()
        if out:
            tail = out.split()[-3:]
            for k in range(min(3, len(words))):
                if words[: k + 1] == tail[len(tail) - (k + 1):]:
                    words = words[k + 1:]
        out = f"{out} {' '.join(words)}".strip()
    return out


class RefinedFaceTracker:
    """Wraps FaceTracker and re-detects small faces on an upscaled crop.

    A mouth that is only a few dozen pixels wide in the raw frame is the main
    source of bad crops on cheap webcams; running the landmarker again on a
    2x-upscaled face region gives noticeably cleaner lip contours.
    """

    def __init__(self, tracker_factory, min_mouth_width: float = 64.0, upscale: float = 2.0):
        self.base = tracker_factory(video_mode=True)
        self.refiner = tracker_factory(video_mode=False)  # IMAGE mode for crops
        self.min_mouth_width = min_mouth_width
        self.upscale = upscale
        self.refinements = 0

    def process(self, frame, timestamp_ms):
        landmarks = self.base.process(frame, timestamp_ms)
        if landmarks is None:
            # Retry detection on an upscaled frame (small / blurry faces).
            big = cv2.resize(
                frame, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LANCZOS4
            )
            fine = self.refiner.process(big, 0)
            if fine is None:
                return None
            self.refinements += 1
            return fine / 1.5
        mouth_w = float(np.linalg.norm(landmarks[61] - landmarks[291]))
        if mouth_w >= self.min_mouth_width:
            return landmarks
        # Crop around the face with margin, upscale, re-detect, map back.
        x0, y0 = landmarks.min(axis=0)
        x1, y1 = landmarks.max(axis=0)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(x1 - x0, y1 - y0) * 0.75 + 16
        H, W = frame.shape[:2]
        lx, rx = int(max(0, cx - half)), int(min(W, cx + half))
        ty, by = int(max(0, cy - half)), int(min(H, cy + half))
        if rx - lx < 32 or by - ty < 32:
            return landmarks
        crop = frame[ty:by, lx:rx]
        big = cv2.resize(
            crop, None, fx=self.upscale, fy=self.upscale, interpolation=cv2.INTER_LANCZOS4
        )
        fine = self.refiner.process(big, 0)
        if fine is None:
            return landmarks
        fine = fine / self.upscale + np.array([lx, ty], dtype=np.float64)
        self.refinements += 1
        return fine

    def close(self):
        self.base.close()
        self.refiner.close()
