"""DWPose whole-body keypoints with ONNX Runtime (YOLOX-L person boxes + RTMPose
``dw-ll_ucoco_384``), ported from the DWPose ONNX inference code (Apache-2.0).

``extract_pose`` tracks one person through the working frames of a clip: the
largest box of the first frame with a detection, then the box nearest to the
previous one. The first 23 keypoints (body + feet, COCO-WholeBody order) are kept.
"""

from __future__ import annotations

import os
from functools import lru_cache

import cv2
import numpy as np

from ai_eve.data.video import iter_frames, video_info

N_KP = 23
DET_INPUT = (640, 640)
POSE_MEAN = np.array([123.675, 116.28, 103.53])
POSE_STD = np.array([58.395, 57.12, 57.375])


# ---------------------------------------------------------------- detector (pure parts)
def nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> list[int]:
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        w = np.maximum(0.0, np.minimum(x2[i], x2[order[1:]]) - np.maximum(x1[i], x1[order[1:]]) + 1)
        h = np.maximum(0.0, np.minimum(y2[i], y2[order[1:]]) - np.maximum(y1[i], y1[order[1:]]) + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thr)[0] + 1]
    return keep


def multiclass_nms(boxes, scores, nms_thr, score_thr):
    dets = []
    for c in range(scores.shape[1]):
        mask = scores[:, c] > score_thr
        if mask.sum() == 0:
            continue
        s, b = scores[mask, c], boxes[mask]
        keep = nms(b, s, nms_thr)
        if keep:
            dets.append(np.concatenate([b[keep], s[keep, None], np.ones((len(keep), 1)) * c], 1))
    return np.concatenate(dets, 0) if dets else None


def yolox_decode(outputs: np.ndarray, img_size=DET_INPUT) -> np.ndarray:
    grids, strides = [], []
    for stride in (8, 16, 32):
        hs, ws = img_size[0] // stride, img_size[1] // stride
        xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
        grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
        grids.append(grid)
        strides.append(np.full((*grid.shape[:2], 1), stride))
    grids, strides = np.concatenate(grids, 1), np.concatenate(strides, 1)
    outputs[..., :2] = (outputs[..., :2] + grids) * strides
    outputs[..., 2:4] = np.exp(outputs[..., 2:4]) * strides
    return outputs


def letterbox(img: np.ndarray, size=DET_INPUT) -> tuple[np.ndarray, float]:
    padded = np.ones((size[0], size[1], 3), dtype=np.uint8) * 114
    r = min(size[0] / img.shape[0], size[1] / img.shape[1])
    resized = cv2.resize(img, (int(img.shape[1] * r), int(img.shape[0] * r)),
                         interpolation=cv2.INTER_LINEAR).astype(np.uint8)
    padded[:int(img.shape[0] * r), :int(img.shape[1] * r)] = resized
    return np.ascontiguousarray(padded.transpose(2, 0, 1), dtype=np.float32), r


def person_boxes(predictions: np.ndarray, ratio: float) -> np.ndarray:
    """Decoded YOLOX predictions [N, 85] -> person boxes xyxy with score > 0.3."""
    boxes, scores = predictions[:, :4], predictions[:, 4:5] * predictions[:, 5:]
    xyxy = np.ones_like(boxes)
    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.
    xyxy /= ratio
    dets = multiclass_nms(xyxy, scores, nms_thr=0.45, score_thr=0.1)
    if dets is None:
        return np.array([])
    keep = [s and c for s, c in zip(dets[:, 4] > 0.3, dets[:, 5] == 0)]
    return dets[:, :4][keep]


def inference_detector(session, img: np.ndarray) -> np.ndarray:
    x, ratio = letterbox(img)
    out = session.run(None, {session.get_inputs()[0].name: x[None]})
    return person_boxes(yolox_decode(out[0])[0], ratio)


# ---------------------------------------------------------------- pose model (pure parts)
def bbox_center_scale(bbox: np.ndarray, padding: float = 1.25):
    x1, y1, x2, y2 = bbox
    return np.array([x1 + x2, y1 + y2]) * 0.5, np.array([x2 - x1, y2 - y1]) * padding


def fix_aspect(scale: np.ndarray, aspect: float) -> np.ndarray:
    w, h = scale
    return np.array([w, w / aspect]) if w > h * aspect else np.array([h * aspect, h])


def warp_matrix(center: np.ndarray, scale: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Affine map of the box (rotation 0) onto the model input of size (w, h)."""
    dst_w, dst_h = size
    src = np.zeros((3, 2), dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)
    src[0] = center
    src[1] = center + np.array([0., scale[0] * -0.5])
    d = src[0] - src[1]
    src[2] = src[1] + np.r_[-d[1], d[0]]
    dst[0] = [dst_w * 0.5, dst_h * 0.5]
    dst[1] = dst[0] + np.array([0., dst_w * -0.5])
    d = dst[0] - dst[1]
    dst[2] = dst[1] + np.r_[-d[1], d[0]]
    return cv2.getAffineTransform(np.float32(src), np.float32(dst))


def pose_input(img: np.ndarray, bbox: np.ndarray, size: tuple[int, int]):
    """(normalised crop [h, w, 3] float64, center, scale) of one box."""
    center, scale = bbox_center_scale(np.asarray(bbox, dtype=float))
    scale = fix_aspect(scale, size[0] / size[1])
    crop = cv2.warpAffine(img, warp_matrix(center, scale, size), (int(size[0]), int(size[1])),
                          flags=cv2.INTER_LINEAR)
    return (crop - POSE_MEAN) / POSE_STD, center, scale


def simcc_decode(simcc_x: np.ndarray, simcc_y: np.ndarray, split_ratio: float = 2.0):
    """SimCC maxima -> (keypoints [N, K, 2] in input pixels, scores [N, K])."""
    N, K, _ = simcc_x.shape
    sx, sy = simcc_x.reshape(N * K, -1), simcc_y.reshape(N * K, -1)
    locs = np.stack((np.argmax(sx, 1), np.argmax(sy, 1)), -1).astype(np.float32)
    vx, vy = np.amax(sx, 1), np.amax(sy, 1)
    vals = np.where(vx > vy, vy, vx)
    locs[vals <= 0.] = -1
    return locs.reshape(N, K, 2) / split_ratio, vals.reshape(N, K)


def inference_pose(session, bbox: np.ndarray, img: np.ndarray):
    """Keypoints [K, 2] in image pixels and scores [K] of the person in ``bbox``."""
    h, w = session.get_inputs()[0].shape[2:]
    size = (w, h)
    crop, center, scale = pose_input(img, bbox, size)
    names = [o.name for o in session.get_outputs()]
    simcc_x, simcc_y = session.run(names, {session.get_inputs()[0].name: [crop.transpose(2, 0, 1)]})
    kps, scores = simcc_decode(simcc_x, simcc_y)
    return kps[0] / size * scale + center - scale / 2, scores[0]


# ---------------------------------------------------------------- tracking (pure)
def pick_box(boxes: np.ndarray, prev: np.ndarray | None) -> np.ndarray:
    """Largest box when nothing is tracked yet, else the box whose centre is nearest."""
    if prev is None:
        return boxes[int(((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).argmax())]
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    return boxes[int(np.linalg.norm(centres - (prev[:2] + prev[2:]) / 2, axis=1).argmin())]


# ---------------------------------------------------------------- sessions and clips (side effects)
@lru_cache(maxsize=4)
def load_sessions(model_dir: str, gpu_gb: float = 2.4, device_id: int = 0):
    """(detector, pose) ONNX Runtime sessions; CUDA when available, else CPU."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    providers = ['CPUExecutionProvider']
    if 'CUDAExecutionProvider' in ort.get_available_providers():
        providers.insert(0, ('CUDAExecutionProvider',
                             {'device_id': device_id, 'gpu_mem_limit': int(gpu_gb * 1024 ** 3)}))
    det = ort.InferenceSession(os.path.join(model_dir, 'yolox_l.onnx'), options, providers=providers)
    pose = ort.InferenceSession(os.path.join(model_dir, 'dw-ll_ucoco_384.onnx'), options, providers=providers)
    return det, pose


def track_frames(det, pose, frames) -> tuple[list[np.ndarray], list[int], tuple[int, int] | None]:
    """frames: iterable of (index, BGR frame) -> (keypoints per frame [23, 3], indices, (H, W)).
    A frame without a detection gets zeros."""
    kps, fidx, prev, size = [], [], None, None
    for i, frame in frames:
        size = frame.shape[:2]
        fidx.append(i)
        boxes = np.asarray(inference_detector(det, frame)).reshape(-1, 4)
        if len(boxes) == 0:
            kps.append(np.zeros((N_KP, 3), np.float32))
            continue
        prev = pick_box(boxes, prev)
        kk, ss = inference_pose(pose, prev, frame)
        kps.append(np.concatenate([kk[:N_KP], ss[:N_KP, None]], 1).astype(np.float32))
    return kps, fidx, size


def extract_pose(video_path: str, width: int | None = 540, max_seconds: float | None = 20, *,
                 model_dir: str, sessions=None) -> dict:
    """DWPose track of a clip: dict(kp=[T, 23, 3] float32, fidx=[T], fps_eff, H, W).

    ``sessions`` = load_sessions(model_dir) can be passed to reuse them."""
    det, pose = sessions or load_sessions(str(model_dir))
    kps, fidx, size = track_frames(det, pose, iter_frames(video_path, width, max_seconds))
    if not kps:
        return dict(kp=np.zeros((0, N_KP, 3), np.float32), fidx=np.zeros(0, int),
                    fps_eff=video_info(video_path)['fps_eff'], H=0, W=0)
    return dict(kp=np.stack(kps), fidx=np.array(fidx), fps_eff=video_info(video_path)['fps_eff'],
                H=size[0], W=size[1])


def save_pose(path: str, pose: dict) -> None:
    tmp = f'{path}.{os.getpid()}.tmp.npz'
    np.savez(tmp, **pose)
    os.replace(tmp, path)


def load_pose(path: str) -> dict:
    with np.load(path) as z:
        return dict(kp=z['kp'], fidx=z['fidx'], fps_eff=float(z['fps_eff']), H=int(z['H']), W=int(z['W']))
