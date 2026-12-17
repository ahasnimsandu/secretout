"""Threaded webcam capture that never blocks the UI."""

from __future__ import annotations

import threading
import time

import cv2


class Camera:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: int = 30):
        backend = cv2.CAP_AVFOUNDATION if hasattr(cv2, "CAP_AVFOUNDATION") else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = cv2.VideoCapture(index)  # fall back to the default backend
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera {index}. On macOS grant camera access to "
                "your terminal app in System Settings > Privacy & Security > Camera."
            )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self._frame = None
        self._ts = None
        self._count = 0
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self._lock:
                self._frame = frame
                self._ts = time.monotonic()
                self._count += 1
        self.cap.release()

    def read_latest(self, last_count: int):
        """Returns (frame, ts, count) if a new frame arrived, else None."""
        with self._lock:
            if self._count != last_count and self._frame is not None:
                return self._frame.copy(), self._ts, self._count
        return None

    @property
    def frame_count(self) -> int:
        with self._lock:
            return self._count

    def close(self):
        self._running = False
        self._thread.join(timeout=1.0)
