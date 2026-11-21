"""Video decoding with OpenCV; sources above 45 fps are read at half rate."""

from __future__ import annotations

from typing import Iterator

import cv2
import numpy as np

DEFAULT_FPS = 30.0
HALVE_ABOVE_FPS = 45.0


def frame_step(fps: float) -> int:
    return 2 if fps > HALVE_ABOVE_FPS else 1


def working_size(h: int, w: int, width: int | None, max_width: int | None) -> tuple[int, int] | None:
    """Target (width, height) with an even height, or None to keep the frame size."""
    target = width or (max_width if (max_width and w > max_width) else None)
    if not target or w == target:
        return None
    return target, int(round(h * target / w / 2)) * 2


def iter_frames(path: str, width: int | None = None, max_seconds: float | None = None,
                max_width: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (source frame index, BGR frame at working size)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
    step = frame_step(fps)
    limit = int(max_seconds * fps / step) if max_seconds else 10 ** 9
    index = kept = 0
    try:
        while kept < limit:
            ok, frame = cap.read()
            if not ok:
                break
            if index % step == 0:
                size = working_size(*frame.shape[:2], width, max_width)
                if size is not None:
                    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                yield index, frame
                kept += 1
            index += 1
    finally:
        cap.release()


def read_frames(path: str, width: int | None = None, max_seconds: float | None = None,
                max_width: int | None = None) -> list[tuple[int, np.ndarray]]:
    return list(iter_frames(path, width, max_seconds, max_width))


def video_info(path: str) -> dict:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
    info = dict(fps=fps, fps_eff=fps / frame_step(fps), w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return info


def frame_count(path: str) -> int:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def even_indices(n_frames: int, count: int = 12) -> list[int]:
    """Evenly spaced frame indices with both ends of the clip excluded."""
    return np.linspace(0, n_frames - 1, count + 2).round().astype(int)[1:-1].tolist()


def sample_frames(path: str, count: int = 12) -> list[np.ndarray] | None:
    """Evenly spaced BGR frames at native size, or None when the clip is shorter than count."""
    n = frame_count(path)
    if n < count:
        return None
    wanted = set(even_indices(n, count))
    cap = cv2.VideoCapture(str(path))
    out = []
    for index in range(max(wanted) + 1):
        if index in wanted:
            ok, frame = cap.read()
            if not ok:
                break
            out.append(frame)
        elif not cap.grab():
            break
    cap.release()
    return out if len(out) == count else None


def read_span(path: str, start: int, count: int) -> tuple[list[np.ndarray], float, int]:
    """Consecutive BGR frames from start, the source fps and the total frame count."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out, index = [], 0
    while len(out) < count:
        ok, frame = cap.read()
        if not ok:
            break
        if index >= start:
            out.append(frame)
        index += 1
    cap.release()
    return out, fps, total
