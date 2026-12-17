#!/usr/bin/env python3
"""Objective evaluation of lip-reading accuracy.

Ground truth comes from Whisper (audio ASR) on the same clip; we then compare
the lip-reading transcript's word error rate (WER) across pipeline settings
and camera-quality conditions.

Usage:
    python scripts/evaluate.py test_data/obama25.mp4
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, ".venv314", "bin", "python")
WHISPER = os.path.join(ROOT, "models", "ggml-base.en.bin")
CLI = "whisper-cli"


def words(text: str):
    text = text.lower()
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return text.split()


def wer(ref: str, hyp: str) -> float:
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(
                d[j] + 1,               # deletion
                d[j - 1] + 1,           # insertion
                prev + (r[i - 1] != h[j - 1]),  # substitution
            )
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def ground_truth(video: str) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "audio.wav")
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-ar", "16000", "-ac", "1", wav],
            check=True,
        )
        out = subprocess.run(
            [CLI, "-m", WHISPER, "-f", wav, "-nt", "-np", "-l", "en"],
            check=True, capture_output=True, text=True,
        ).stdout
    return out.strip()


def lip_read(video: str, extra=()) -> str:
    out = subprocess.run(
        [PY, os.path.join(ROOT, "run.py"), "--video", video, "--save", os.devnull, *extra],
        check=True, capture_output=True, text=True, cwd=ROOT,
    ).stdout
    lines = [m.group(1) for m in re.finditer(r"^\[\d+\] (.+)$", out, flags=re.M)]
    return " ".join(lines)


def degrade(video: str) -> str:
    """Simulate a cheap 320x240 webcam with soft focus."""
    dst = os.path.join(ROOT, "test_data", "degraded.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", video,
         "-vf", "scale=320:240,gblur=sigma=0.7,scale=640:480",
         "-c:a", "copy", dst],
        check=True,
    )
    return dst


def main(video: str):
    if not os.path.exists(WHISPER):
        sys.exit(f"missing whisper model: {WHISPER}")
    gt = ground_truth(video)
    print(f"ground truth (whisper): {gt}\n")
    degraded = degrade(video)
    rows = []
    for label, path in [("clean", video), ("degraded 320x240", degraded)]:
        for cfg, flags in [("baseline", ["--no-tta"]), ("tta", [])]:
            hyp = lip_read(path, flags)
            rows.append((label, cfg, wer(gt, hyp), hyp))
    print(f"{'condition':<20}{'config':<12}{'WER':>7}")
    for cond, cfg, w, _ in rows:
        print(f"{cond:<20}{cfg:<12}{w:>6.1%}")
    print()
    for cond, cfg, w, hyp in rows:
        print(f"[{cond} / {cfg}] {hyp}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "test_data", "obama25.mp4"))
