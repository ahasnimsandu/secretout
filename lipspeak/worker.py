"""Background inference so the camera loop never blocks."""

from __future__ import annotations

import queue
import threading
import time

from .model import LipReader


class InferenceWorker:
    def __init__(self, reader: LipReader, final_fn=None):
        self.reader = reader
        self.final_fn = final_fn or reader.transcribe
        self.final_q: queue.Queue = queue.Queue()
        self.results: queue.Queue = queue.Queue()
        self._partial = None
        self._partial_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit_final(self, seg_id: int, crops):
        self.final_q.put((seg_id, crops))

    def submit_partial(self, crops):
        with self._partial_lock:
            self._partial = crops  # latest wins

    def _loop(self):
        while not self._stop.is_set():
            try:
                seg_id, crops = self.final_q.get(timeout=0.05)
            except queue.Empty:
                with self._partial_lock:
                    crops, self._partial = self._partial, None
                if crops is not None:
                    t0 = time.perf_counter()
                    text = self.reader.transcribe(crops)
                    self.results.put(("partial", None, text, time.perf_counter() - t0))
                continue
            t0 = time.perf_counter()
            text = self.final_fn(crops)
            self.results.put(("final", seg_id, text, time.perf_counter() - t0))

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2.0)
