"""Five 224-pixel crops of the central 448 x 800 window of a frame resized to width 540."""

from __future__ import annotations

import cv2
import numpy as np

WIDTH = 540
WINDOW_H, WINDOW_W, WINDOW_X = 800, 448, 46
CROP = 224
CROP_ORIGINS = ((60, 112), (288, 112), (516, 112), (288, 0), (288, 224))


def window_540(frame: np.ndarray) -> np.ndarray:
    """RGB window [800, 448, 3] of a BGR frame, padded by reflection when shorter."""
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
    """Crops of all frames, frame-major, as uint8 [5 * frames, 224, 224, 3]."""
    return np.ascontiguousarray(np.stack([c for f in frames for c in five_crops(window_540(f))]))
