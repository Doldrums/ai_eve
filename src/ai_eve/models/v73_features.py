"""Per-clip inputs of version 7.3, computed for the clips of a list that lack them.

Stages, in order (each resumable, each writes where training and scoring read):
  dinov3   DINOv3-L blocks [5, 2048]             -> inputs.dinov3_dir/<key>.npy
  vjepa    V-JEPA 2 layers [3, 1024]              -> inputs.vjepa_dir/<key>.npy
  pose     DWPose track (width 540, 20 s)         -> inputs.pose_dir/<key>.npz
  blur     blur statistics from the pose track    -> inputs.blur_out/<key>.json
  tokens   MTVCrafter token bank                  -> latents.tokens_dir/<kind>__<key>.npz
  latents  family features of the new token files -> latents.tokens_dir/_clipfeat_ext.npz
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from .v73_config import expand

STAGES = ('dinov3', 'vjepa', 'pose', 'blur', 'tokens', 'latents')
POSE_WIDTH, POSE_SECONDS = 540, 20


def log(*parts):
    print(time.strftime('%H:%M:%S'), *parts, flush=True)


def _atomic_npy(path, array):
    tmp = path.parent / f'{path.stem}.{os.getpid()}.tmp.npy'
    np.save(tmp, array)
    tmp.replace(path)


def _missing(rows, out_dir, suffix):
    out_dir.mkdir(parents=True, exist_ok=True)
    return [r for r in rows if not (out_dir / f'{r[0]}{suffix}').exists()]


def _free_gpu():
    import gc

    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


def run_dinov3(rows, cfg, device):
    from ..data.crops import clip_crops
    from ..data.video import sample_frames
    from ..features import dinov3 as D

    out_dir = expand(cfg.inputs.dinov3_dir)
    todo = _missing(rows, out_dir, '.npy')
    log(f'dinov3: {len(todo)} clips to do')
    if not todo:
        return
    net = D.load_dinov3(device=device)
    for row in todo:
        frames = sample_frames(row[1])
        feature = D.dinov3_feature(net, clip_crops(frames), device) if frames else None
        if feature is None:
            log('dinov3 skip', row[0])
        else:
            _atomic_npy(out_dir / f'{row[0]}.npy', feature)
    del net
    _free_gpu()


def run_vjepa(rows, cfg, device):
    import imageio_ffmpeg

    from ..features import vjepa as V

    out_dir = expand(cfg.inputs.vjepa_dir)
    todo = _missing(rows, out_dir, '.npy')
    log(f'vjepa: {len(todo)} clips to do')
    if not todo:
        return
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    net, processor = V.load_vjepa(device=device)
    for row in todo:
        try:
            feature = V.vjepa_feature(net, processor, V.read_clip(row[1], ffmpeg), device)
        except (ValueError, OSError, RuntimeError) as error:
            log('vjepa skip', row[0], repr(error)[:200])
            continue
        if feature is not None:
            _atomic_npy(out_dir / f'{row[0]}.npy', feature)
    del net
    _free_gpu()


def run_pose(rows, cfg, device):
    from ..features import pose as P

    out_dir = expand(cfg.inputs.pose_dir)
    todo = _missing(rows, out_dir, '.npz')
    log(f'pose: {len(todo)} clips to do')
    if not todo:
        return
    sessions = P.load_sessions(str(expand(cfg.inputs.dwpose_models)))
    for row in todo:
        try:
            track = P.extract_pose(row[1], POSE_WIDTH, POSE_SECONDS, model_dir='', sessions=sessions)
        except (OSError, RuntimeError, ValueError) as error:
            log('pose skip', row[0], repr(error)[:200])
            continue
        P.save_pose(str(out_dir / f'{row[0]}.npz'), track)


def blur_record(job):
    """(key, video path, pose npz) -> (key, blur record or {} without a measurement)."""
    import cv2

    from ..data.video import read_frames
    from ..features import blur as B
    from ..features.pose import load_pose

    key, path, pose_path = job
    try:
        pose = load_pose(pose_path)
        gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for _, f in read_frames(path, POSE_WIDTH, POSE_SECONDS)]
        return key, B.measure_blur(gray, pose) if gray else {}
    except (OSError, ValueError, KeyError) as error:
        return key, {'error': repr(error)[:200]}


def run_blur(rows, cfg, workers):
    from concurrent.futures import ProcessPoolExecutor

    from .v73_inputs import BlurTable

    out_dir = expand(cfg.inputs.blur_out)
    known = BlurTable(cfg.inputs)
    pose_dir = expand(cfg.inputs.pose_dir)
    todo = [(r[0], r[1], str(pose_dir / f'{r[0]}.npz')) for r in _missing(rows, out_dir, '.json')
            if np.isnan(known.get(r[0])).all() and (pose_dir / f'{r[0]}.npz').exists()]
    log(f'blur: {len(todo)} clips to do')
    with ProcessPoolExecutor(workers) as pool:
        for key, record in pool.map(blur_record, todo, chunksize=4):
            if record:
                tmp = out_dir / f'{key}.{os.getpid()}.tmp'
                tmp.write_text(json.dumps(record), encoding='utf-8')
                tmp.replace(out_dir / f'{key}.json')


def token_kind(row):
    """Bank kind of a training row: 'ai' for label 1, 'live' otherwise."""
    return 'ai' if str(row[2]) == '1' else 'live'


def run_tokens(rows, cfg, device):
    from ..latents import mtv_bank as MB
    from ..latents.tokens import write_record
    from .v73_inputs import LatentTable

    tb = cfg.token_bank
    out_dir = expand(cfg.inputs.latents.tokens_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    known = LatentTable(cfg.inputs.latents, cfg.gate)
    todo = [r for r in rows if r[0] not in known
            and not (out_dir / f'{token_kind(r)}__{r[0]}.npz').exists()
            and not (out_dir / f'{token_kind(r)}__{r[0]}.skip').exists()]
    log(f'tokens: {len(todo)} clips to do')
    if not todo:
        return
    cwd = os.getcwd()
    bank = MB.load(expand(tb.repo), expand(tb.weights), device)
    os.chdir(cwd)
    recorder = MB.Recorder(bank['pipe'].transformer, tb.blocks)
    for row in todo:
        name = f'{token_kind(row)}__{row[0]}'
        try:
            frames = MB.load_clip(row[1])
            if len(frames) < MB.N_FRAMES:
                (out_dir / f'{name}.skip').touch()
                continue
            record = MB.clip_tokens(bank, recorder, frames, row[0], tb, cache=str(out_dir / 'smpl' / f'{name}.pkl'))
            write_record(out_dir / f'{name}.npz', **record)
        except (RuntimeError, OSError, ValueError, AssertionError) as error:
            log('tokens error', name, repr(error)[:300])
            _free_gpu()
    del bank, recorder
    _free_gpu()


def run_latents(cfg, device):
    """Family features of every token file in the token directory (rewritten when files were added)."""
    from ..latents import clipfeat as CF
    from ..latents.sae import load_sae
    from ..latents.stages import bank_motion, clipfeat_ext, load_families
    from ..latents.tokens import bank_files

    lat = cfg.inputs.latents
    out_dir = expand(lat.tokens_dir)
    files = sorted(p for p in out_dir.glob('*.npz') if not p.name.startswith('_'))
    target = out_dir / '_clipfeat_ext.npz'
    if not files or (target.exists() and target.stat().st_mtime >= max(p.stat().st_mtime for p in files)):
        log('latents: up to date')
        return
    with open(expand(lat.bank_listing), encoding='utf-8') as handle:
        listing = json.load(handle)
    edges = CF.motion_edges(bank_motion(bank_files(expand(lat.bank_dir), listing=listing)),
                            cfg.families.motion_bins)
    model, mu, sd = load_sae(expand(lat.sae), cfg.sae.k, device)
    feat, keys = clipfeat_ext(out_dir, model, mu, sd, cfg.token_bank.block,
                              load_families(expand(lat.families_json)), edges, device)
    log(f'latents: features of {len(keys)} token files {feat.shape}')


def run(rows, cfg, stages=STAGES, device='cuda', workers=16):
    """Compute the missing inputs of ``rows`` for the chosen stages, in pipeline order."""
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise ValueError(f'unknown stages {sorted(unknown)}; choose from {STAGES}')
    for stage in STAGES:
        if stage not in stages:
            continue
        if stage == 'dinov3':
            run_dinov3(rows, cfg, device)
        elif stage == 'vjepa':
            run_vjepa(rows, cfg, device)
        elif stage == 'pose':
            run_pose(rows, cfg, device)
        elif stage == 'blur':
            run_blur(rows, cfg, workers)
        elif stage == 'tokens':
            run_tokens(rows, cfg, device)
        else:
            run_latents(cfg, device)
