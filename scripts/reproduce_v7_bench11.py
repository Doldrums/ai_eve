#!/usr/bin/env python3
"""Score a test batch with the frozen version 7 from its videos and print the headline numbers."""

from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ai_eve.data import clips as C
from ai_eve.data.paths import load_paths, resolve
from ai_eve.v7 import model as v7
from ai_eve.v7 import rhythm as RH

POSE_WIDTH, POSE_SECONDS, MIN_POSE_FRAMES = 540, 20, 20
CACHES = ('frames', 'dino', 'pose', 'blur', 'rhythm', 'tmp')


def log(*parts):
    print(time.strftime('%H:%M:%S'), *parts, flush=True)


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def write_npz(path: Path, **arrays) -> None:
    tmp = path.with_suffix(f'.{os.getpid()}.tmp.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def frames_stage(rows, work: Path, cfg: dict) -> None:
    from ai_eve.data.crops import clip_crops
    from ai_eve.data.video import sample_frames
    from ai_eve.v7.frames import dinov2_feature, load_dinov2, load_resnets, resnet_score

    todo = [(k, p) for k, p in rows if not (work / 'frames' / f'{k}.json').exists()]
    if not todo:
        return
    nets = load_resnets([str(Path(cfg['weights']) / f'resnet50_s{s}.pt') for s in range(3)])
    dino = load_dinov2(cfg['dinov2_model'])
    for key, path in todo:
        frames = sample_frames(path)
        if frames is not None:
            crops = clip_crops(frames)
            np.save(work / 'dino' / f'{key}.npy', dinov2_feature(dino, crops))
        write_json(work / 'frames' / f'{key}.json', resnet_score(nets, crops) if frames is not None else None)


def pose_stage(rows, work: Path, cfg: dict) -> None:
    from ai_eve.features.pose import extract_pose, load_sessions, save_pose

    sessions = None
    for key, path in rows:
        target = work / 'pose' / f'{key}.npz'
        if target.exists() or target.with_suffix('.skip').exists():
            continue
        if sessions is None:
            sessions = load_sessions(cfg['dwpose_dir'])
            if 'CUDAExecutionProvider' not in sessions[0].get_providers():
                log('warning: DWPose runs on the CPU; its keypoints differ from the frozen CUDA run')
        try:
            pose = extract_pose(path, POSE_WIDTH, POSE_SECONDS, model_dir=cfg['dwpose_dir'], sessions=sessions)
        except Exception as exc:
            log('pose failed', key, repr(exc)[:200])
            continue
        if len(pose['kp']) < MIN_POSE_FRAMES:
            target.with_suffix('.skip').write_text(f'{len(pose["kp"])} frames')
        else:
            save_pose(str(target), pose)


def blur_clip(job) -> None:
    import cv2

    from ai_eve.data.video import iter_frames
    from ai_eve.features.blur import measure_blur
    from ai_eve.features.pose import load_pose

    key, path, work = job
    target, pose_file = work / 'blur' / f'{key}.json', work / 'pose' / f'{key}.npz'
    if target.exists() or not pose_file.exists():
        return
    cv2.setNumThreads(1)
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for _, f in iter_frames(path, POSE_WIDTH, POSE_SECONDS)]
    write_json(target, measure_blur(gray, load_pose(str(pose_file))) if gray else {})


def blur_stage(rows, work: Path, cfg: dict) -> None:
    with ProcessPoolExecutor(cfg['cpus'], mp_context=mp.get_context('spawn')) as pool:
        list(pool.map(blur_clip, [(k, p, work) for k, p in rows], chunksize=1))


def rhythm_stage(rows, work: Path, cfg: dict) -> None:
    jobs = [(k, p, s) for k, p in rows for s in RH.SEGMENTS
            if not any((work / 'rhythm' / f'{k}.{s}.{ext}').exists() for ext in ('npz', 'skip'))]
    if not jobs:
        return
    vae = RH.load_vae(cfg['wan_vae_dir'])
    for key, path, seg in jobs:
        target = work / 'rhythm' / f'{key}.{seg}.npz'
        try:
            record, reason = RH.scan_segment(vae, path, seg, cfg['ffmpeg'], str(work / 'tmp'))
        except Exception as exc:
            log('rhythm failed', key, seg, repr(exc)[:200])
            continue
        if record is None:
            target.with_suffix('.skip').write_text(reason)
        else:
            write_npz(target, **record)


def in_processes(stage, rows, work: Path, cfg: dict, n: int) -> None:
    ctx = mp.get_context('spawn')
    procs = [ctx.Process(target=stage, args=(rows[k::n], work, cfg)) for k in range(n)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode for p in procs):
        raise SystemExit(f'{stage.__name__}: a worker failed')


def compute(rows, work: Path, cfg: dict, workers: int) -> None:
    for name in CACHES:
        (work / name).mkdir(parents=True, exist_ok=True)
    for stage, parallel in ((frames_stage, False), (pose_stage, True), (blur_stage, False), (rhythm_stage, True)):
        log(stage.__name__)
        if parallel and workers > 1:
            in_processes(stage, rows, work, cfg, workers)
        else:
            stage(rows, work, cfg)


def clip_inputs(key: str, work: Path) -> dict:
    frames = read_json(work / 'frames' / f'{key}.json')
    dino = work / 'dino' / f'{key}.npy'
    tables = [work / 'rhythm' / f'{key}.{s}.npz' for s in RH.SEGMENTS]
    return dict(resnet=frames['s'] if frames else None,
                dino=np.load(dino).astype(np.float32) if dino.exists() else None,
                blur=read_json(work / 'blur' / f'{key}.json') or {},
                rhythm=RH.aggregate([np.load(t)['E'] for t in tables if t.exists()]))


def score(keys: list[str], work: Path, weights: Path) -> tuple[dict, dict]:
    inputs = {k: clip_inputs(k, work) for k in keys}
    keys = [k for k in keys if inputs[k]['resnet'] is not None and inputs[k]['dino'] is not None]
    dino = v7.probe_scores(v7.load_probe(str(weights / 'probe_v7.pt')), np.stack([inputs[k]['dino'] for k in keys]))
    rows = {k: v7.feature_row(inputs[k]['resnet'], inputs[k]['blur'], inputs[k]['rhythm'], d) for k, d in zip(keys, dino)}
    fusion = v7.load_fusion(str(weights / 'fusion_v7.json'))
    return dict(zip(keys, fusion.score([rows[k] for k in keys]).tolist())), rows


def auc_ci(pos, neg, n_boot: int = 2000):
    from sklearn.metrics import roc_auc_score

    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    rng = np.random.default_rng(0)
    boots = [roc_auc_score(y, np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_boot)]
    return roc_auc_score(y, np.r_[pos, neg]), np.quantile(boots, .025), np.quantile(boots, .975)


def counts(scores, t1: float, t5: float) -> str:
    s = np.asarray(scores)
    return f'{(s > t1).sum()}/{(s > t5).sum()}/{len(s)}'


def by_account(keys: list[str], S: dict) -> dict:
    groups = collections.defaultdict(list)
    for k in keys:
        groups[C.account(k)].append(S[k])
    return dict(sorted(groups.items()))


def report(S: dict, X: dict, split: C.Split, t1: float, t5: float, n_clips: int) -> list[str]:
    ai, live = np.array([S[k] for k in split.ai]), np.array([S[k] for k in split.live])
    ai_accounts, live_accounts = by_account(split.ai, S), by_account(split.live, S)
    worst = max((np.mean(np.array(v) > t5), a) for a, v in live_accounts.items() if len(v) >= 7)
    headline = split.ai + split.live
    lines = [
        f'Thresholds T1 {t1:.3f}, T5 {t5:.3f}. AI clips with a TikTok AI label {len(ai)}; '
        f'live clips {len(live)} of {len(live_accounts)} accounts; clips without frames {n_clips - len(S)}.',
        f'Missing signals (median used): blur {sum(not np.isfinite(X[k][1]) for k in headline)}, '
        f'rhythm {sum(not np.isfinite(X[k][5]) for k in headline)}.',
        '',
        '- AUC %.3f [%.3f, %.3f]' % auc_ci(ai, live),
        f'- AI clips above T1: {(ai > t1).sum()} of {len(ai)} = {100 * np.mean(ai > t1):.0f} %; '
        f'above T5: {(ai > t5).sum()} = {100 * np.mean(ai > t5):.0f} %',
        f'- live above T1: {(live > t1).sum()} of {len(live)} = {100 * np.mean(live > t1):.1f} %; '
        f'above T5: {(live > t5).sum()} = {100 * np.mean(live > t5):.1f} %; '
        f'largest share of one account above T5: {worst[1]} {100 * worst[0]:.0f} %',
        '- AI accounts (above T1 / above T5 / clips): ' + '; '.join(f'{a} {counts(v, t1, t5)}' for a, v in ai_accounts.items()),
        '- live accounts (above T1 / above T5 / clips): ' + '; '.join(f'{a} {counts(v, t1, t5)}' for a, v in live_accounts.items()),
    ]
    for name, keys in (('AI clips without a label', split.ai_unlabelled), ('secondary AI accounts', split.ai_secondary)):
        if keys:
            lines.append(f'- {name} (above T1 / above T5 / clips): {counts([S[k] for k in keys], t1, t5)}')
    return lines


def parse_args(argv):
    weights = os.environ.get('AI_EVE_WEIGHTS')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--list', required=True, help='tab-separated key and video path; keep.json, roles.json '
                    'and pages/ lie in the same directory')
    ap.add_argument('--weights', default=str(Path(weights) / 'v7') if weights else None,
                    required=not weights, help='version 7 weights (default: $AI_EVE_WEIGHTS/v7)')
    ap.add_argument('--workers', type=int, default=4, help='pose and rhythm processes sharing the GPU')
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    paths = load_paths()
    clip_list, weights = Path(args.list), Path(args.weights)
    work = resolve(paths.work_dir) / 'v7' / clip_list.stem
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
    cfg = dict(weights=str(weights), dinov2_model=paths.dinov2_model, dwpose_dir=str(resolve(paths.dwpose_dir)),
               wan_vae_dir=str(resolve(paths.wan_vae_dir)), ffmpeg=str(resolve(paths.ffmpeg)), cpus=cpus)
    rows = C.read_clip_list(str(clip_list))
    keys = [k for k, _ in rows]
    compute(rows, work, cfg, args.workers)

    S, X = score(keys, work, weights)
    t1, t5 = v7.load_thresholds(str(weights / 'thresholds_camera_only.json'))
    labels = {k: C.page_label(str(clip_list.parent / 'pages'), C.video_id(k)) for k in keys}
    secondary, test_live = C.load_batch_roles(str(clip_list.parent))
    split = C.headline_split(list(S), labels, secondary, test_live)
    lines = report(S, X, split, t1, t5, len(keys))
    print('\n'.join(lines), flush=True)
    write_json(work / 'result.json', dict(S=S, X=X, labels=labels, report=lines))
    return 0


if __name__ == '__main__':
    sys.exit(main())
