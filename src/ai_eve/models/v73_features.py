"""Computation of the per-clip inputs of version 7.3 that a clip list still lacks."""

from __future__ import annotations

import gc
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .v73_config import expand
from .v73_inputs import LatentTable, write_json
from .v73_run import log

POSE_WIDTH, POSE_SECONDS = 540, 20


def missing(rows, directory, suffix):
    directory.mkdir(parents=True, exist_ok=True)
    return [r for r in rows if not (directory / f'{r[0]}{suffix}').exists()]


def save_array(path, array):
    tmp = path.parent / f'{path.stem}.{os.getpid()}.tmp.npy'
    np.save(tmp, array)
    tmp.replace(path)


def release_gpu():
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def dinov3_stage(rows, cfg):
    from ..data.crops import clip_crops
    from ..data.video import sample_frames
    from ..features import dinov3

    directory = expand(cfg.inputs.dinov3)
    todo = missing(rows, directory, '.npy')
    log(f'DINOv3: {len(todo)} clips')
    if todo:
        net = dinov3.load_dinov3()
        for key, path, *_ in todo:
            frames = sample_frames(path)
            feature = dinov3.dinov3_feature(net, clip_crops(frames)) if frames else None
            if feature is not None:
                save_array(directory / f'{key}.npy', feature)
        del net
        release_gpu()


def vjepa_stage(rows, cfg):
    import imageio_ffmpeg

    from ..features import vjepa

    directory = expand(cfg.inputs.vjepa)
    todo = missing(rows, directory, '.npy')
    log(f'V-JEPA 2: {len(todo)} clips')
    if todo:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        net, processor = vjepa.load_vjepa()
        for key, path, *_ in todo:
            try:
                feature = vjepa.vjepa_feature(net, processor, vjepa.read_clip(path, ffmpeg))
            except (ValueError, OSError, RuntimeError) as error:
                log('V-JEPA 2 skips', key, repr(error)[:200])
                continue
            if feature is not None:
                save_array(directory / f'{key}.npy', feature)
        del net
        release_gpu()


def pose_stage(rows, cfg):
    from ..features import pose

    directory = expand(cfg.inputs.pose)
    todo = missing(rows, directory, '.npz')
    log(f'DWPose: {len(todo)} clips')
    if todo:
        sessions = pose.load_sessions(str(expand(cfg.inputs.dwpose)))
        for key, path, *_ in todo:
            track = pose.extract_pose(path, POSE_WIDTH, POSE_SECONDS, model_dir='', sessions=sessions)
            pose.save_pose(str(directory / f'{key}.npz'), track)


def blur_of(job):
    import cv2

    from ..data.video import read_frames
    from ..features.blur import measure_blur
    from ..features.pose import load_pose

    key, path, pose_path = job
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for _, f in read_frames(path, POSE_WIDTH, POSE_SECONDS)]
    return key, measure_blur(gray, load_pose(pose_path)) if gray else {}


def blur_stage(rows, cfg, workers=16):
    directory = expand(cfg.inputs.blur)
    poses = expand(cfg.inputs.pose)
    todo = [(r[0], r[1], str(poses / f'{r[0]}.npz')) for r in missing(rows, directory, '.json')
            if (poses / f'{r[0]}.npz').exists()]
    log(f'blur: {len(todo)} clips')
    with ProcessPoolExecutor(workers) as pool:
        for key, record in pool.map(blur_of, todo, chunksize=4):
            write_json(directory / f'{key}.json', record)


def token_name(row):
    return f"{'ai' if str(row[2]) == '1' else 'live'}__{row[0]}"


def tokens_stage(rows, cfg):
    from ..latents import mtv_bank
    from ..latents.tokens import write_record

    directory = expand(cfg.latents.tokens)
    directory.mkdir(parents=True, exist_ok=True)
    known = LatentTable(cfg.latents, cfg.gate)
    todo = [r for r in rows if r[0] not in known and not (directory / f'{token_name(r)}.npz').exists()
            and not (directory / f'{token_name(r)}.skip').exists()]
    log(f'MTVCrafter tokens: {len(todo)} clips')
    if not todo:
        return
    bank = mtv_bank.load(expand(cfg.token_bank.repo), expand(cfg.token_bank.weights))
    recorder = mtv_bank.Recorder(bank['pipe'].transformer, cfg.token_bank.block)
    for row in todo:
        name = token_name(row)
        frames = mtv_bank.load_clip(row[1])
        if len(frames) < mtv_bank.N_FRAMES:
            (directory / f'{name}.skip').touch()
            continue
        try:
            record = mtv_bank.clip_tokens(bank, recorder, frames, row[0], cfg.token_bank,
                                          cache=directory / 'smpl' / f'{name}.pkl')
        except RuntimeError as error:
            log('MTVCrafter skips', name, repr(error)[:200])
            continue
        write_record(directory / f'{name}.npz', **record)
    del bank, recorder
    release_gpu()


def token_features_stage(cfg):
    from ..latents.stages import token_features

    directory = expand(cfg.latents.tokens)
    target = expand(cfg.latents.token_features)
    files = sorted(directory.glob('*.npz'))
    if files and (not target.exists() or target.stat().st_mtime < max(f.stat().st_mtime for f in files)):
        token_features(files, cfg.latents, cfg.sae.k, cfg.token_bank.block, target)
        log(f'latent family features of {len(files)} clips -> {target}')


def compute(rows, cfg):
    """Every missing input of ``rows``, stage after stage."""
    dinov3_stage(rows, cfg)
    vjepa_stage(rows, cfg)
    pose_stage(rows, cfg)
    blur_stage(rows, cfg)
    tokens_stage(rows, cfg)
    token_features_stage(cfg)
