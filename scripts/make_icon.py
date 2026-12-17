#!/usr/bin/env python3
"""Generates the SecretOut app icon (lips on a dark gradient) as an .iconset."""
import os

import cv2
import numpy as np

REF = np.load("assets/20words_mean_face.npy")
SIZE = 1024


def render(size: int) -> np.ndarray:
    img = np.zeros((SIZE, SIZE, 4), dtype=np.uint8)
    # Rounded-square background with a vertical gradient.
    radius = int(SIZE * 0.22)
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    cv2.rectangle(mask, (0, 0), (SIZE, SIZE), 255, -1)
    # dark navy -> deep violet gradient
    top = np.array([40, 28, 16])
    bottom = np.array([92, 36, 74])
    for y in range(SIZE):
        f = y / SIZE
        img[y, :, :3] = (top * (1 - f) + bottom * f).astype(np.uint8)
    img[:, :, 3] = mask
    # Rounded corners.
    corner = np.zeros((SIZE, SIZE), dtype=np.uint8)
    cv2.rectangle(corner, (0, 0), (SIZE, SIZE), 255, -1)
    for cx, cy in [(0, 0), (SIZE, 0), (0, SIZE), (SIZE, SIZE)]:
        cv2.circle(corner, (cx, cy), radius, 255, -1)
    img[:, :, 3] = np.minimum(img[:, :, 3], corner)

    # Lips from the canonical mean face, scaled up and centred.
    outer = REF[48:60] * (SIZE / 256) * 0.82
    inner = REF[60:68] * (SIZE / 256) * 0.82
    cy_shift = SIZE / 2 - REF[48:68, 1].mean() * (SIZE / 256) * 0.82
    cx_shift = SIZE / 2 - REF[48:68, 0].mean() * (SIZE / 256) * 0.82
    shift = np.array([cx_shift, cy_shift])
    outer = (outer + shift).astype(np.int32)
    inner = (inner + shift).astype(np.int32)

    overlay = img.copy()
    cv2.fillPoly(overlay, [outer], (125, 90, 255, 255), lineType=cv2.LINE_AA)
    img = cv2.addWeighted(overlay, 0.95, img, 0.05, 0)
    # Mouth opening.
    cv2.fillPoly(img, [inner], (30, 20, 14, 255), lineType=cv2.LINE_AA)
    # Highlight on the upper lip.
    cv2.polylines(img, [outer], True, (180, 150, 255, 255), 4, cv2.LINE_AA)

    out = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return out


def main():
    out_dir = "macos/AppIcon.iconset"
    os.makedirs(out_dir, exist_ok=True)
    for base in (16, 32, 128, 256, 512):
        img = render(base)
        cv2.imwrite(os.path.join(out_dir, f"icon_{base}x{base}.png"),
                    cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA))
        img2 = render(base * 2)
        cv2.imwrite(os.path.join(out_dir, f"icon_{base}x{base}@2x.png"),
                    cv2.cvtColor(img2, cv2.COLOR_RGBA2BGRA))
    print("iconset written to", out_dir)


if __name__ == "__main__":
    main()
