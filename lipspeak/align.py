"""Mouth alignment pipeline, ported from Auto-AVSR's MediaPipe preprocessing.

Original code: Copyright 2023 Imperial College London (Pingchuan Ma),
Apache 2.0. This port keeps the same geometry so that crops match what the
VSR model was trained on:

  face video -> four stable points (eye centres, nose tip, mouth centre)
  -> similarity transform onto the 256x256 mean face
  -> 96x96 mouth patch -> centre-crop 88x88 -> normalize.
"""

from __future__ import annotations

import numpy as np
import cv2

CROP_WIDTH = 96
CROP_HEIGHT = 96
WINDOW_MARGIN = 12  # +-6 frames of landmark smoothing at 25 fps
MODEL_SIZE = 88

# Pixel normalization used by the VSR model.
PIXEL_MEAN = 0.421
PIXEL_STD = 0.165


class MouthAligner:
    """Aligns frames of one face track and cuts mouth patches."""

    def __init__(
        self,
        mean_face_path: str,
        crop_width: int = CROP_WIDTH,
        crop_height: int = CROP_HEIGHT,
        window_margin: int = WINDOW_MARGIN,
    ):
        self.reference = np.load(mean_face_path)
        self.crop_width = crop_width
        self.crop_height = crop_height
        self.window_margin = window_margin
        # Target coordinates on the 256x256 canonical face.
        stable_reference = np.vstack(
            [
                np.mean(self.reference[36:42], axis=0),  # right eye centre
                np.mean(self.reference[42:48], axis=0),  # left eye centre
                np.mean(self.reference[31:36], axis=0),  # nose tip
                np.mean(self.reference[48:68], axis=0),  # mouth centre
            ]
        )
        self.stable_reference = stable_reference

    def align_sequence(self, frames, landmarks):
        """frames: list of BGR uint8 images. landmarks: list of (4, 2) or None.

        Returns uint8 array [T, 96, 96] grayscale mouth patches, or None when
        the face is not usable at all.
        """
        landmarks = self._interpolate_landmarks(landmarks)
        if landmarks is None:
            return None
        patches = []
        for idx, frame in enumerate(frames):
            lm = self._smoothed(landmarks, idx)
            warped, warped_lm = self._warp(frame, lm)
            if warped is None:
                return None
            patch = self._cut_patch(
                warped,
                warped_lm[3:4],
                self.crop_height // 2,
                self.crop_width // 2,
            )
            patches.append(patch)
        return np.stack(patches)

    # -- internals -----------------------------------------------------

    def _interpolate_landmarks(self, landmarks):
        landmarks = [None if lm is None else np.asarray(lm, dtype=np.float64) for lm in landmarks]
        valid = [i for i, lm in enumerate(landmarks) if lm is not None]
        if not valid:
            return None
        for a, b in zip(valid, valid[1:]):
            if b - a > 1:
                start, stop = landmarks[a], landmarks[b]
                for idx in range(1, b - a):
                    landmarks[a + idx] = start + idx / float(b - a) * (stop - start)
        # Fill head/tail with the nearest valid landmark.
        landmarks[: valid[0]] = [landmarks[valid[0]]] * valid[0]
        landmarks[valid[-1]:] = [landmarks[valid[-1]]] * (len(landmarks) - valid[-1])
        return landmarks

    def _smoothed(self, landmarks, idx):
        margin = min(self.window_margin // 2, idx, len(landmarks) - 1 - idx)
        window = landmarks[idx - margin : idx + margin + 1]
        smoothed = np.mean(window, axis=0)
        # Keep the current frame's mean offset after smoothing.
        smoothed += landmarks[idx].mean(axis=0) - smoothed.mean(axis=0)
        return smoothed

    def _warp(self, frame, landmarks):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        transform, _ = cv2.estimateAffinePartial2D(
            landmarks, self.stable_reference, method=cv2.LMEDS
        )
        if transform is None:
            return None, None
        warped = cv2.warpAffine(
            gray,
            transform,
            dsize=(256, 256),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        warped_lm = np.matmul(landmarks, transform[:, :2].T) + transform[:, 2]
        return warped, warped_lm

    def _cut_patch(self, img, landmarks, height, width):
        cx, cy = np.mean(landmarks, axis=0)
        y0 = int(round(cy - height))
        y1 = int(round(cy + height))
        x0 = int(round(cx - width))
        x1 = int(round(cx + width))
        # Clamp coordinates instead of raising, so a slightly off-centre face
        # still yields a fixed-size patch (edge pixels are replicated).
        ys = np.clip(np.arange(y0, y1), 0, img.shape[0] - 1)
        xs = np.clip(np.arange(x0, x1), 0, img.shape[1] - 1)
        return img[np.ix_(ys, xs)]


class StreamingAligner:
    """Incremental version of MouthAligner for live frames.

    The reference smoothing looks +-6 frames around each frame, so output is
    delayed by `margin` frames; call `flush()` to drain the tail.
    """

    def __init__(self, aligner: MouthAligner):
        self.aligner = aligner
        self.margin = aligner.window_margin // 2
        self.pending = []  # (frame, ts, landmarks or None, aperture, last_valid)
        self.last_valid = None

    def push(self, frame, ts, landmarks, aperture):
        if landmarks is not None:
            self.last_valid = landmarks
        self.pending.append([frame, ts, landmarks, aperture])
        out = []
        while len(self.pending) > self.margin:
            out.append(self._emit(0))
            self.pending.pop(0)
        return out

    def flush(self):
        out = []
        while self.pending:
            out.append(self._emit(0))
            self.pending.pop(0)
        return out

    def _emit(self, idx):
        frame, ts, landmarks, aperture = self.pending[idx]
        margin = min(
            self.margin,
            sum(1 for p in self.pending[:idx] if p[2] is not None),
            sum(1 for p in self.pending[idx + 1:] if p[2] is not None),
        )
        # Nearest valid landmarks around this frame (hold when missing).
        window = []
        for j in range(max(0, idx - margin), min(len(self.pending), idx + margin + 1)):
            lm = self.pending[j][2]
            if lm is not None:
                window.append(lm)
        if not window:
            return ts, None, aperture
        smoothed = np.mean(np.stack(window), axis=0)
        if landmarks is not None:
            smoothed += landmarks.mean(axis=0) - smoothed.mean(axis=0)
        warped, warped_lm = self.aligner._warp(frame, smoothed)
        if warped is None:
            return ts, None, aperture
        patch = self.aligner._cut_patch(
            warped,
            warped_lm[3:4],
            self.aligner.crop_height // 2,
            self.aligner.crop_width // 2,
        )
        return ts, patch, aperture


def resample_to_25fps(crops, timestamps, fps=25.0):
    """Resample a variable-rate crop sequence onto a fixed 25 fps grid.

    crops: [T, H, W] uint8, timestamps: [T] seconds, ascending.
    """
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if len(crops) < 2:
        return crops
    grid = np.arange(timestamps[0], timestamps[-1], 1.0 / fps)
    idx = np.searchsorted(timestamps, grid)
    idx = np.clip(idx, 1, len(timestamps) - 1)
    left, right = idx - 1, idx
    choose_left = (grid - timestamps[left]) <= (timestamps[right] - grid)
    nearest = np.where(choose_left, left, right)
    return crops[nearest]


def to_model_input(crops96):
    """96x96 uint8 -> float32 [T, 88, 88] normalized for the VSR model."""
    out = []
    for patch in crops96:
        h, w = patch.shape[:2]
        top = (h - MODEL_SIZE) // 2
        left = (w - MODEL_SIZE) // 2
        center = patch[top : top + MODEL_SIZE, left : left + MODEL_SIZE]
        if center.shape != (MODEL_SIZE, MODEL_SIZE):
            center = cv2.resize(patch, (MODEL_SIZE, MODEL_SIZE))
        out.append(center.astype(np.float32) / 255.0)
    x = np.stack(out)
    return (x - PIXEL_MEAN) / PIXEL_STD
