"""Face landmark tracking with MediaPipe FaceLandmarker (Tasks API)."""

from __future__ import annotations

import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# Face Mesh landmark groups (478-point model).
R_EYE = [33, 133, 159, 145, 160, 158, 144, 153]
L_EYE = [362, 263, 386, 374, 387, 385, 373, 380]
NOSE_TIP = 1
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185,
              40, 39, 37, 0, 267, 269, 270, 409]
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191,
              80, 81, 82, 13, 312, 311, 310, 415]
UPPER_LIP_INNER, LOWER_LIP_INNER = 13, 14
MOUTH_LEFT, MOUTH_RIGHT = 61, 291


class FaceTracker:
    """Wraps FaceLandmarker, returning pixel landmarks for the first face."""

    def __init__(self, task_path: str, video_mode: bool = True, min_confidence: float = 0.5):
        self.video_mode = video_mode
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=task_path),
            running_mode=(
                mp_vision.RunningMode.VIDEO
                if video_mode
                else mp_vision.RunningMode.IMAGE
            ),
            num_faces=1,
            min_face_detection_confidence=min_confidence,
            min_face_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    def process(self, frame_bgr, timestamp_ms: int):
        """Returns (478, 2) float array in pixels, or None when no face."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.video_mode:
            result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        else:
            result = self.landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        return np.array(
            [[p.x * w, p.y * h] for p in result.face_landmarks[0]], dtype=np.float64
        )

    def close(self):
        self.landmarker.close()


def stable_points(landmarks) -> np.ndarray:
    """Four points used by Auto-AVSR alignment: eyes, nose tip, mouth centre.

    The image-left eye comes first, matching the dlib 68-point convention the
    mean face was built with (the subject's right eye appears image-left).
    """
    eyes = [landmarks[R_EYE].mean(axis=0), landmarks[L_EYE].mean(axis=0)]
    eyes.sort(key=lambda p: p[0])
    nose = landmarks[NOSE_TIP]
    mouth = np.vstack([landmarks[LIPS_OUTER], landmarks[LIPS_INNER]]).mean(axis=0)
    return np.stack([eyes[0], eyes[1], nose, mouth])


def mouth_aperture(landmarks) -> float:
    """Mouth openness normalized by mouth width (unitless, ~0.0 closed)."""
    width = np.linalg.norm(landmarks[MOUTH_LEFT] - landmarks[MOUTH_RIGHT])
    if width < 1e-3:
        return 0.0
    height = np.linalg.norm(
        landmarks[UPPER_LIP_INNER] - landmarks[LOWER_LIP_INNER]
    )
    return float(height / width)
