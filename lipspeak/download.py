"""Fetches the model weights into models/."""

from __future__ import annotations

import os
import sys
import time
import urllib.request

FILES = {
    "lipread_ctc.int8.onnx": (
        "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/lipread_ctc.int8.onnx",
        203357712,
    ),
    "tokens.json": (
        "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/tokens.json",
        78452,
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
        3123625,
    ),
}


def _download(url: str, dest: str, expected: int | None = None, retries: int = 20):
    for attempt in range(1, retries + 1):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if expected is not None and have >= expected:
            return
        req = urllib.request.Request(url)
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "ab") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
        except Exception as exc:  # noqa: BLE001 - network flakiness
            print(f"  attempt {attempt} interrupted ({exc}); resuming...", file=sys.stderr)
            time.sleep(1.5)
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    if expected is not None and have < expected:
        raise RuntimeError(f"could not download {url} ({have}/{expected} bytes)")


def download(models_dir: str):
    os.makedirs(models_dir, exist_ok=True)
    for name, (url, expected) in FILES.items():
        dest = os.path.join(models_dir, name)
        if os.path.exists(dest) and os.path.getsize(dest) >= expected:
            print(f"{name}: already present")
            continue
        print(f"{name}: downloading...")
        _download(url, dest, expected)
        print(f"{name}: {os.path.getsize(dest)} bytes")
