#!/usr/bin/env python3
"""Reproduce the frozen version-7 test on benchmark batch 11 from the videos.

Every input is computed and cached under <work-dir> (resumable): frames/<key>.json
(ResNet-50 score), dino/<key>.npy (DINOv2-L layer 12), pose/<key>.npz (DWPose),
blur/<key>.json, rhythm/<key>.<seg>.npz (Wan VAE error tables). --reuse-cached reads
the research runs' features instead. The headline follows runs/b11/RESULT.md: AI =
clips of the AI accounts with TikTok's AI label, secondary accounts apart; live =
unlabelled clips of the test live accounts. Needs one GPU.

    PYTHONPATH=src python scripts/reproduce_v7_bench11.py [--weights DIR] [--list TSV] [--reuse-cached]
"""

from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

from ai_eve.data import clips as C
from ai_eve.data.paths import load_paths
from ai_eve.v7 import model as v7
from ai_eve.v7 import rhythm as RH

STAGES = ('frames', 'pose', 'blur', 'rhythm')
POSE_WIDTH, POSE_SECONDS, MIN_POSE_FRAMES = 540, 20, 20
DINO_LAYER_ROW = 3          # row of layer 12 in the research layer sweep (4, 8, 10, 12, 14, 16, 20)


def log(*parts):
    print(time.strftime('%H:%M:%S'), *parts, flush=True)


def atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


# ---------------------------------------------------------------- stage workers
def frames_worker(rows, work: Path, cfg: dict) -> None:
    from ai_eve.data.crops import clip_crops
    from ai_eve.data.video import sample_frames
    from ai_eve.v7.frames import dinov2_feature, load_dinov2, load_resnets, resnet_score

    todo = [(k, p) for k, p in rows if not (work / 'frames' / f'{k}.json').exists()]
    if not todo:
        return
    nets = load_resnets([str(Path(cfg['weights']) / f'det4g_final_s{s}.pt') for s in range(3)])
    dino = load_dinov2(cfg['dinov2_model'])
    for i, (key, path) in enumerate(todo):
        frames = sample_frames(path)
        if frames is None:
            atomic_json(work / 'frames' / f'{key}.json', None)
            continue
        crops = clip_crops(frames)
        np.save(work / 'dino' / f'{key}.npy', dinov2_feature(dino, crops))
        atomic_json(work / 'frames' / f'{key}.json', resnet_score(nets, crops))
        if i % 25 == 0:
            log('frames', i, len(todo))


def pose_worker(rows, work: Path, cfg: dict) -> None:
    from ai_eve.features.pose import extract_pose, load_sessions, save_pose

    sessions = None
    for i, (key, path) in enumerate(rows):
        target = work / 'pose' / f'{key}.npz'
        if target.exists() or target.with_suffix('.skip').exists():
            continue
        sessions = sessions or load_sessions(cfg['dwpose_dir'])
        try:
            pose = extract_pose(path, POSE_WIDTH, POSE_SECONDS, model_dir=cfg['dwpose_dir'], sessions=sessions)
        except Exception as exc:  # noqa: BLE001 - a broken file must not stop the batch
            log('pose ERR', key, repr(exc)[:200])
            continue
        if len(pose['kp']) < MIN_POSE_FRAMES:
            target.with_suffix('.skip').write_text(f'short {len(pose["kp"])}')
            continue
        save_pose(str(target), pose)
        if i % 10 == 0:
            log('pose', i, len(rows))


def blur_one(job) -> str:
    import cv2

    from ai_eve.data.video import iter_frames
    from ai_eve.features.blur import measure_blur
    from ai_eve.features.pose import load_pose

    key, path, work = job
    target, pose_file = Path(work) / 'blur' / f'{key}.json', Path(work) / 'pose' / f'{key}.npz'
    if target.exists() or not pose_file.exists():
        return key
    cv2.setNumThreads(1)
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for _, f in iter_frames(path, POSE_WIDTH, POSE_SECONDS)]
    atomic_json(target, measure_blur(gray, load_pose(str(pose_file))) if gray else {})
    return key


def rhythm_worker(rows, work: Path, cfg: dict) -> None:
    jobs = [(k, p, s) for k, p in rows for s in RH.SEGMENTS
            if not (work / 'rhythm' / f'{k}.{s}.npz').exists() and not (work / 'rhythm' / f'{k}.{s}.skip').exists()]
    if not jobs:
        return
    vae = RH.load_vae(cfg['wan_vae_dir'])
    for i, (key, path, seg) in enumerate(jobs):
        target = work / 'rhythm' / f'{key}.{seg}.npz'
        try:
            rec, why = RH.scan_segment(vae, path, seg, cfg['ffmpeg'], str(work / 'tmp'))
        except Exception as exc:  # noqa: BLE001
            log('rhythm ERR', key, seg, repr(exc)[:200])
            continue
        if rec is None:
            target.with_suffix('.skip').write_text(why)
            continue
        tmp = target.with_suffix(f'.{os.getpid()}.tmp.npz')
        np.savez(tmp, **rec)
        os.replace(tmp, target)
        if i % 10 == 0:
            log('rhythm', i, len(jobs))


WORKERS = dict(frames=frames_worker, pose=pose_worker, rhythm=rhythm_worker)


def run_sharded(stage: str, rows, work: Path, cfg: dict, n: int) -> None:
    """n processes sharing the GPU, each with its own models; rows split round-robin."""
    if n <= 1:
        WORKERS[stage](rows, work, cfg)
        return
    ctx = mp.get_context('spawn')
    procs = [ctx.Process(target=WORKERS[stage], args=([r for i, r in enumerate(rows) if i % n == k], work, cfg))
             for k in range(n)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode for p in procs):
        raise SystemExit(f'{stage}: worker exit codes {[p.exitcode for p in procs]}')


def compute(rows, work: Path, cfg: dict, stages: list[str], workers: int, cpu: int) -> None:
    for d in ('frames', 'dino', 'pose', 'blur', 'rhythm', 'tmp'):
        (work / d).mkdir(parents=True, exist_ok=True)
    for stage in stages:
        log('stage', stage, 'clips', len(rows))
        if stage == 'frames':
            run_sharded(stage, rows, work, cfg, 1)
        elif stage == 'blur':
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max(1, cpu)) as ex:
                list(ex.map(blur_one, [(k, p, str(work)) for k, p in rows], chunksize=1))
        else:
            run_sharded(stage, rows, work, cfg, workers)


# ---------------------------------------------------------------- inputs and scores
def gather(keys: list[str], work: Path, legacy, reuse: bool) -> dict:
    """{key: dict(det, dino, blur, rhythm)}; det or dino None when the clip has no frames."""
    det_legacy = load_json(Path(legacy.resnet)) if reuse else None
    out = {}
    for k in keys:
        if reuse:
            d = (det_legacy or {}).get(k)
            f = Path(legacy.dino) / f'{k}.npy'
            dino = np.load(f).astype(np.float32)[DINO_LAYER_ROW] if f.exists() else None
            blur = load_json(Path(legacy.blur) / f'{k}.json') or {}
            tables = [Path(legacy.rhythm) / f'feed.{k}.m23.{s}.c480.npz' for s in RH.SEGMENTS]
        else:
            d = load_json(work / 'frames' / f'{k}.json')
            f = work / 'dino' / f'{k}.npy'
            dino = np.load(f).astype(np.float32) if f.exists() else None
            blur = load_json(work / 'blur' / f'{k}.json') or {}
            tables = [work / 'rhythm' / f'{k}.{s}.npz' for s in RH.SEGMENTS]
        out[k] = dict(det=d['s'] if d else None, dino=dino, blur=blur,
                      rhythm=RH.aggregate([np.load(t)['E'] for t in tables if t.exists()]))
    return out


def score_all(inputs: dict, probe: list, fusion: v7.Fusion) -> tuple[dict, dict]:
    keys = [k for k, v in inputs.items() if v['det'] is not None and v['dino'] is not None]
    if not keys:
        return {}, {}
    dn = v7.probe_scores(probe, np.stack([inputs[k]['dino'] for k in keys]))
    rows = {k: v7.feature_row(inputs[k]['det'], inputs[k]['blur'], inputs[k]['rhythm'], d) for k, d in zip(keys, dn)}
    return dict(zip(keys, fusion.score([rows[k] for k in keys]).tolist())), rows


# ---------------------------------------------------------------- report
def auc_ci(pos, neg, n_boot: int = 2000):
    from sklearn.metrics import roc_auc_score

    pos, neg = np.asarray(pos), np.asarray(neg)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    rng = np.random.default_rng(0)
    boots = [roc_auc_score(y, np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_boot)]
    return roc_auc_score(y, np.r_[pos, neg]), np.quantile(boots, .025), np.quantile(boots, .975)


def above(scores, t1, t5) -> str:
    s = np.asarray(scores)
    return f'{(s > t1).sum()}/{(s > t5).sum()}/{len(s)}'


def report(S: dict, X: dict, split: C.Split, t1: float, t5: float, n_all: int) -> list[str]:
    ps, ls = np.array([S[k] for k in split.ai]), np.array([S[k] for k in split.live])
    by_live, by_ai = collections.defaultdict(list), collections.defaultdict(list)
    for k in split.live:
        by_live[C.account(k)].append(S[k])
    for k in split.ai:
        by_ai[C.account(k)].append(S[k])
    share = max((np.mean(np.array(v) > t5), acc) for acc, v in by_live.items() if len(v) >= 7)
    headline = split.ai + split.live
    out = [f'Thresholds T1 {t1:.3f}, T5 {t5:.3f}. AI clips with a TikTok AI label {len(ps)} '
           f'(without a label, apart: {len(split.ai_unlabelled)}); live clips {len(ls)} of {len(by_live)} accounts.',
           'Missing signals (median used): blur %d, rhythm %d. Clips left out for missing frames: %d' % (
               sum(not np.isfinite(X[k][1]) for k in headline), sum(not np.isfinite(X[k][5]) for k in headline),
               n_all - len(S)),
           '', '- AUC %.3f [%.3f, %.3f]' % auc_ci(ps, ls),
           '- AI clips above T1: %d of %d = %.0f %%; above T5: %d = %.0f %%' % (
               (ps > t1).sum(), len(ps), 100 * np.mean(ps > t1), (ps > t5).sum(), 100 * np.mean(ps > t5)),
           '- live above T1: %d of %d = %.1f %%; above T5: %d = %.1f %%; largest share of one account above T5: %s %.0f %%'
           % ((ls > t1).sum(), len(ls), 100 * np.mean(ls > t1), (ls > t5).sum(), 100 * np.mean(ls > t5), share[1],
              100 * share[0]),
           '- AI accounts (above T1 / above T5 / clips): ' + '; '.join(f'{a} {above(v, t1, t5)}' for a, v in sorted(by_ai.items())),
           '- live accounts (above T1 / above T5 / clips): ' + '; '.join(f'{a} {above(v, t1, t5)}' for a, v in sorted(by_live.items()))]
    for tag, qs in (('AI-account clips without a TikTok label', split.ai_unlabelled),
                    ('secondary AI accounts (avatarconia), apart', split.ai_secondary)):
        if qs:
            out.append(f'- {tag}: above T1 / above T5 / clips {above([S[k] for k in qs], t1, t5)}')
    return out


def compare(S: dict, reference: dict, t1: float) -> str:
    common = [k for k in S if k in reference]
    if not common:
        return 'frozen research run: no common clips'
    d = np.abs([S[k] - reference[k] for k in common])
    flips = sum((S[k] > t1) != (reference[k] > t1) for k in common)
    return (f'vs the frozen research run: {len(common)} clips, max |score diff| {d.max():.3g}, '
            f'mean {d.mean():.3g}, decisions at T1 changed {flips}')


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    paths = load_paths()
    env_weights = os.environ.get('AI_EVE_WEIGHTS')
    default_weights = Path(env_weights) / 'v7' if env_weights else paths.weights_v7
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', default=str(default_weights), help='directory with the v7 weights')
    ap.add_argument('--list', default=str(paths.bench11.clip_list), help='clip list: key <tab> video path')
    ap.add_argument('--work-dir', default=str(paths.work_dir / 'v7_bench11'))
    ap.add_argument('--reuse-cached', action='store_true', help="read the research runs' features")
    ap.add_argument('--stages', default=','.join(STAGES))
    ap.add_argument('--workers', type=int, default=4, help='processes sharing the GPU (pose, rhythm)')
    ap.add_argument('--cpu', type=int, default=16, help='processes of the blur stage')
    ap.add_argument('--check-pickle', action='store_true', help='compare fusion_v7.json with fusion_v7.pkl')
    args = ap.parse_args(argv)

    weights = Path(args.weights)
    missing = [f for f in ('probe_v7.pt', 'fusion_v7.json', 'thresholds_camera_only.json') if not (weights / f).exists()]
    if missing:
        ap.error(f'weights directory {weights} lacks {missing}')
    stages = [s for s in args.stages.split(',') if s]
    if set(stages) - set(STAGES):
        ap.error(f'unknown stages {sorted(set(stages) - set(STAGES))}')

    rows = C.read_clip_list(args.list)
    keys, work = [k for k, _ in rows], Path(args.work_dir)
    if not args.reuse_cached:
        cfg = dict(weights=str(weights), dinov2_model=os.path.expanduser(paths.dinov2_model),
                   dwpose_dir=str(paths.dwpose_dir), wan_vae_dir=str(paths.wan_vae_dir), ffmpeg=str(paths.ffmpeg))
        compute(rows, work, cfg, stages, args.workers, args.cpu)

    inputs = gather(keys, work, paths.legacy, args.reuse_cached)
    probe = v7.load_probe(str(weights / 'probe_v7.pt'))
    fusion = v7.load_fusion(str(weights / 'fusion_v7.json'))
    t1, t5 = v7.load_thresholds(str(weights / 'thresholds_camera_only.json'))
    S, X = score_all(inputs, probe, fusion)
    if args.check_pickle:
        _, meta = v7.fusion_from_pickle(str(weights / 'fusion_v7.pkl'))
        ks = list(X)
        diff = np.abs(v7.research_score(meta, [X[k] for k in ks]) - fusion.score([X[k] for k in ks])).max()
        log(f'fusion_v7.json vs fusion_v7.pkl: max |score diff| {diff:.3g}')

    labels = {k: C.page_label(str(paths.bench11.pages), C.video_id(k)) for k in keys}
    secondary, test_live = C.load_bench_meta(str(paths.bench11.keep), str(paths.bench11.roles))
    split = C.headline_split([k for k in keys if k in S], labels, secondary, test_live)
    source = 'cached research features' if args.reuse_cached else 'features computed from video'
    lines = [f'# Version 7 on {Path(args.list).name} ({source})', ''] + report(S, X, split, t1, t5, len(keys))
    reference = load_json(Path(paths.bench11.reference))
    if reference and 'S' in reference:
        lines += ['', compare(S, reference['S'], t1)]
    print('\n'.join(lines), flush=True)
    work.mkdir(parents=True, exist_ok=True)
    atomic_json(work / ('result_cached.json' if args.reuse_cached else 'result.json'),
                dict(S=S, X=X, labels=labels, t1=t1, t5=t5, report=lines))
    return 0


if __name__ == '__main__':
    sys.exit(main())
