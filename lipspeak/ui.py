"""OpenCV overlay UI for the live view."""

from __future__ import annotations

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (245, 245, 245)
GREY = (170, 170, 170)
GREEN = (120, 220, 120)
YELLOW = (80, 210, 250)
RED = (80, 80, 235)
PANEL = (24, 24, 24)


def wrap(text: str, width: int):
    words, lines, line = text.split(), [], ""
    for w in words:
        candidate = f"{line} {w}".strip()
        if len(candidate) <= width:
            line = candidate
        else:
            if line:
                lines.append(line)
            line = w
    if line:
        lines.append(line)
    return lines


def draw_overlay(
    frame,
    *,
    patch=None,
    speaking=False,
    activity=0.0,
    threshold=0.012,
    face_found=True,
    fps=0.0,
    final_lines=None,
    partial="",
    mode="auto",
    recording=False,
    inference_ms=None,
):
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # Mouth preview (top-left), 96x96 scaled 2x.
    x0, y0 = 14, 14
    if patch is not None:
        preview = cv2.resize(patch, (192, 192), interpolation=cv2.INTER_NEAREST)
        preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
        canvas[y0 : y0 + 192, x0 : x0 + 192] = preview
        cv2.rectangle(canvas, (x0, y0), (x0 + 192, y0 + 192), GREY, 1)

    # Status block.
    sx = x0 + 210
    status = "FACE" if face_found else "NO FACE"
    color = GREEN if face_found else RED
    cv2.putText(canvas, status, (sx, 40), FONT, 0.8, color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"{fps:4.1f} fps", (sx, 72), FONT, 0.6, GREY, 1, cv2.LINE_AA)
    label = "SPEAKING" if speaking else ("LISTENING" if mode == "auto" else "MANUAL")
    if recording:
        label = "REC"
    cv2.putText(canvas, label, (sx, 104), FONT, 0.7,
                RED if (speaking or recording) else GREY, 2, cv2.LINE_AA)
    if inference_ms is not None:
        cv2.putText(canvas, f"infer {inference_ms:.0f} ms", (sx, 136), FONT, 0.5, GREY, 1, cv2.LINE_AA)

    # Activity meter.
    mx, my, mw = sx, 150, 260
    cv2.rectangle(canvas, (mx, my), (mx + mw, my + 14), PANEL, -1)
    ratio = min(1.0, activity / max(threshold * 3.0, 1e-6))
    cv2.rectangle(canvas, (mx, my), (mx + int(mw * ratio), my + 14), GREEN if ratio > 0.33 else GREY, -1)
    tick = mx + int(mw * min(1.0, threshold / max(threshold * 3.0, 1e-6)))
    cv2.line(canvas, (tick, my - 3), (tick, my + 17), RED, 1)

    # Transcript panel at the bottom.
    panel_h = 170
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, h - panel_h), (w, h), PANEL, -1)
    canvas = cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0)

    lines = (final_lines or [])[-4:]
    char_w = max(20, int(w / 14))
    y = h - panel_h + 30
    wrapped = []
    for line in lines:
        wrapped.extend(wrap(line, char_w))
    for line in wrapped[-(panel_h // 28 - 2):]:
        cv2.putText(canvas, line, (18, y), FONT, 0.72, WHITE, 2, cv2.LINE_AA)
        y += 30
    if partial:
        for line in wrap(partial, char_w)[-2:]:
            cv2.putText(canvas, line, (18, y), FONT, 0.72, YELLOW, 2, cv2.LINE_AA)
            y += 30

    help_text = "q quit   c clear   s save   t auto/manual   space record   +/- threshold"
    cv2.putText(canvas, help_text, (18, h - 12), FONT, 0.5, GREY, 1, cv2.LINE_AA)
    return canvas
