"""Input crops of the frame branches (pure functions of decoded frames).

A frame is resized to width 540, padded by reflection to height 800 if shorter,
cut to the central 448 x 800 window and converted to RGB; five 224 x 224 crops
are taken from it (left, centre, right in the middle row, centre top and bottom).
"""

from __future__ import annotations

import cv2
import numpy as np

WIDTH = 540
WINDOW_H, WINDOW_W, WINDOW_X = 800, 448, 46
CROP = 224
CROP_ORIGINS = ((60, 112), (288, 112), (516, 112), (288, 0), (288, 224))   # (y, x)


def window_540(frame: np.ndarray) -> np.ndarray:
    """BGR frame -> RGB window [800, 448, 3] of the width-540 frame."""
    h, w = frame.shape[:2]
    scale = WIDTH / w
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    frame = cv2.resize(frame, (WIDTH, int(round(h * scale))), interpolation=interp)
    height = frame.shape[0]
    if height < WINDOW_H:
        top = (WINDOW_H - height) // 2
        frame = cv2.copyMakeBorder(frame, top, WINDOW_H - height - top, 0, 0, cv2.BORDER_REFLECT101)
        height = WINDOW_H
    y0 = (height - WINDOW_H) // 2
    return frame[y0:y0 + WINDOW_H, WINDOW_X:WINDOW_X + WINDOW_W, ::-1]


def five_crops(window: np.ndarray) -> list[np.ndarray]:
    return [window[y:y + CROP, x:x + CROP] for y, x in CROP_ORIGINS]


def clip_crops(frames: list[np.ndarray]) -> np.ndarray:
    """[frames * 5, 224, 224, 3] uint8 RGB, frame-major as in the research runs."""
    return np.ascontiguousarray(np.stack([c for f in frames for c in five_crops(window_540(f))]))
