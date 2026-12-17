"""Mouth-motion based speech segmentation for the live feed.

The detector is scale-adaptive: instead of fixed thresholds on the raw lip
opening (which shrink by ~7x on blurry, low-resolution webcams), it tracks the
local dynamic range of the aperture and works in normalized units. A mouth
that barely moves is treated as silence no matter what the absolute scale is.
"""

from __future__ import annotations

from collections import deque

import numpy as np


class SpeechSegmenter:
    """Detects speaking turns from lip motion with hysteresis.

    Feed frames with `update(ts, aperture, item)`; items are kept in a ring
    buffer so a segment can include pre-roll context. When a segment ends,
    `update` returns (start_ts, end_ts) and the caller can pull buffered items
    with `slice_items`.
    """

    def __init__(
        self,
        history_sec: float = 15.0,
        calibration_sec: float = 3.0,
        activity_window: float = 0.30,
        on_threshold: float = 0.12,   # normalized units (0..1 openness)
        off_threshold: float = 0.045,
        min_range: float = 0.008,     # aperture range below this = silence
        min_open: float = 0.4,        # normalized openness needed to start
        min_speech: float = 0.30,
        hangover: float = 0.35,
        preroll: float = 0.40,
        postroll: float = 0.25,
        max_segment: float = 10.0,
        auto: bool = True,
    ):
        self.history_sec = history_sec
        self.calibration_sec = calibration_sec
        self.activity_window = activity_window
        self.on_threshold = on_threshold
        self.off_threshold = off_threshold
        self.min_range = min_range
        self.min_open = min_open
        self.min_speech = min_speech
        self.hangover = hangover
        self.preroll = preroll
        self.postroll = postroll
        self.max_segment = max_segment
        self.auto = auto

        self.buffer = deque()        # (ts, aperture, item)
        self.calib = deque()         # (ts, aperture)
        self.prev_open = None
        self.deltas = deque()        # (ts, |d openness|)
        self.speaking = False
        self.seg_start = 0.0
        self.last_active = 0.0
        self.max_open_in_seg = 0.0
        self.activity = 0.0
        self.openness = 0.0

        # Manual (push-to-talk) state.
        self.manual_recording = False

    # -- auto segmentation ---------------------------------------------

    def update(self, ts: float, aperture: float, item):
        """Returns (start_ts, end_ts) when a speech segment just ended."""
        self.buffer.append((ts, aperture, item))
        while self.buffer and ts - self.buffer[0][0] > self.history_sec:
            self.buffer.popleft()

        # Local dynamic range -> scale-invariant openness.
        self.calib.append((ts, aperture))
        while self.calib and ts - self.calib[0][0] > self.calibration_sec:
            self.calib.popleft()
        values = [a for _, a in self.calib]
        low, high = (np.percentile(values, [10, 90]) if len(values) >= 8 else (0.0, 1.0))
        span = high - low
        if span < self.min_range:
            self.openness = 0.0
        else:
            self.openness = float(np.clip((aperture - low) / span, 0.0, 1.5))

        delta = 0.0 if self.prev_open is None else abs(self.openness - self.prev_open)
        self.prev_open = self.openness
        self.deltas.append((ts, delta))
        while self.deltas and ts - self.deltas[0][0] > self.activity_window:
            self.deltas.popleft()
        self.activity = float(np.mean([d for _, d in self.deltas])) if self.deltas else 0.0

        finished = None
        if self.auto:
            if not self.speaking:
                if self.activity > self.on_threshold and self.openness > self.min_open:
                    self.speaking = True
                    self.seg_start = ts
                    self.last_active = ts
                    self.max_open_in_seg = self.openness
            else:
                self.max_open_in_seg = max(self.max_open_in_seg, self.openness)
                if self.activity > self.off_threshold or self.openness > self.min_open:
                    self.last_active = ts
                long_enough = ts - self.seg_start >= self.max_segment
                quiet = ts - self.last_active >= self.hangover
                if long_enough or quiet:
                    finished = self._close(ts)
        return finished

    def _close(self, ts):
        start = max(self.seg_start - self.preroll, self.buffer[0][0] if self.buffer else self.seg_start)
        end = min(self.last_active + self.postroll, ts)
        duration = self.last_active - self.seg_start
        self.speaking = False
        if duration < self.min_speech or self.max_open_in_seg < self.min_open:
            return None
        return (start, end)

    # -- manual mode ----------------------------------------------------

    def flush(self, ts: float):
        """Force-close whatever is open (end of stream)."""
        if self.speaking:
            return self._close(ts)
        if self.manual_recording:
            self.manual_recording = False
            start = max(self.seg_start - self.preroll, self.buffer[0][0] if self.buffer else self.seg_start)
            if ts - self.seg_start >= self.min_speech:
                return (start, ts)
        return None

    def toggle_manual(self, ts: float):
        """Press-to-toggle recording. Returns a segment when stopping."""
        if not self.manual_recording:
            self.manual_recording = True
            self.seg_start = ts
            return None
        self.manual_recording = False
        start = max(self.seg_start - self.preroll, self.buffer[0][0] if self.buffer else self.seg_start)
        end = ts
        if end - self.seg_start < self.min_speech:
            return None
        return (start, end)

    # -- buffer access ---------------------------------------------------

    def slice_items(self, start_ts: float, end_ts: float):
        """Buffered items with timestamps in [start, end]: (items, timestamps)."""
        items, stamps = [], []
        for ts, _, item in self.buffer:
            if start_ts - 1e-6 <= ts <= end_ts + 1e-6:
                items.append(item)
                stamps.append(ts)
        return items, stamps

    def snapshot(self, ts: float):
        """Current in-progress segment (for partial decoding)."""
        if not self.speaking:
            return None
        start = max(self.seg_start - self.preroll, self.buffer[0][0] if self.buffer else self.seg_start)
        return (start, ts)
