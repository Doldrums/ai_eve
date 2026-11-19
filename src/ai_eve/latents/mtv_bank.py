"""MTVCrafter-7B token bank (GPU): transformer block outputs for any clip, read without generating.

A clip V is fed as a real clip with self-conditioning: motion tokens are the NLF
SMPL joints of V itself, the character image is V's last frame, frames are resized
and centre-cropped to 480 x 720 at 24 fps (49 frames). At step ``step`` of the
50-step DPM schedule the transformer sees ``sqrt(abar) x0(V) + sqrt(1 - abar) eps``
(``eps`` = the pipeline's initial noise for seed ``seed``), conditional branch only,
and the outputs of ``blocks`` are recorded at the tokens chosen by
:func:`ai_eve.latents.tokens.select_tokens`.

Needs the MTVCrafter repository (``models``, ``nlf_l_multi_0.3.2.torchscript``,
``data/mean.npy``, ``data/std.npy``) and its weights directory (``CogVideoX-5b``,
``MTVCrafter/MV-DiT/CogVideoX``, ``MTVCrafter/4DMoT``).
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
import tempfile

import numpy as np

from .tokens import latent_frame_motion, select_tokens, token_labels, token_motion

HEIGHT, WIDTH, N_FRAMES, FPS = 720, 480, 49, 24


def load(repo, weights, device='cuda'):
    """Pipeline, motion VQ-VAE, NLF and joint statistics of MTVCrafter-7B."""
    import torch

    sys.path.insert(0, str(repo))
    os.chdir(repo)
    from models import Decoder, Encoder, MTVCrafterPipeline7B, SMPL_VQVAE, VectorQuantizer

    pipe = MTVCrafterPipeline7B.from_pretrained(
        model_path=f'{weights}/CogVideoX-5b', transformer_model_path=f'{weights}/MTVCrafter/MV-DiT/CogVideoX',
        torch_dtype=torch.bfloat16, scheduler_type='dpm').to(device)
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    pipe.set_progress_bar_config(disable=True)
    vq = SMPL_VQVAE(
        Encoder(in_channels=3, mid_channels=[128, 512], out_channels=3072, downsample_time=[2, 2],
                downsample_joint=[1, 1]),
        Decoder(in_channels=3072, mid_channels=[512, 128], out_channels=3, upsample_rate=2.0,
                frame_upsample_rate=[2.0, 2.0], joint_upsample_rate=[1.0, 1.0]),
        VectorQuantizer(nb_code=8192, code_dim=3072, is_train=False)).to(device)
    state = torch.load(f'{weights}/MTVCrafter/4DMoT/mp_rank_00_model_states.pt', map_location='cpu')
    vq.load_state_dict(state['module'], strict=True)
    vq.eval()
    nlf = torch.jit.load(f'{repo}/nlf_l_multi_0.3.2.torchscript').to(device).eval()
    return dict(pipe=pipe, vq=vq, nlf=nlf, gm=np.load(f'{repo}/data/mean.npy'),
                gs=np.load(f'{repo}/data/std.npy'), dev=device)


def read_frames(path, n=None):
    import decord

    reader = decord.VideoReader(str(path))
    m = len(reader) if n is None else min(n, len(reader))
    return reader.get_batch(list(range(m))).asnumpy(), float(reader.get_avg_fps())


def load_clip(path, ffmpeg=None):
    """First 49 RGB frames at 24 fps (other rates resampled through a lossless x264 file)."""
    frames, fps = read_frames(path)
    if abs(fps - FPS) > 0.5:
        if ffmpeg is None:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = f'{tmpdir}/in24.mp4'
            subprocess.run([ffmpeg, '-v', 'error', '-y', '-i', str(path), '-vf', f'fps={FPS}',
                            '-frames:v', str(N_FRAMES), '-c:v', 'libx264', '-qp', '0', '-an', tmp], check=True)
            frames, _ = read_frames(tmp)
    return frames[:N_FRAMES]


def fit(x):
    """uint8 [F, h, w, 3] -> uint8 tensor [F, 3, 720, 480]: resize to cover, centre crop."""
    import torch
    from torchvision.transforms import InterpolationMode, functional as F

    h0, w0 = x.shape[1:3]
    if HEIGHT / h0 < WIDTH / w0:
        nh, nw = int(round(WIDTH / w0 * h0)), WIDTH
    else:
        nh, nw = HEIGHT, int(round(HEIGHT / h0 * w0))
    t = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).contiguous()
    t = F.resize(t, (nh, nw), InterpolationMode.BILINEAR, antialias=True)
    return F.crop(t, (nh - HEIGHT) // 2, (nw - WIDTH) // 2, HEIGHT, WIDTH)


def interpolate_missing(raw):
    """[F, 24, 3] joints with frames where nobody was found linearly interpolated; (joints, n missing)."""
    ok = np.array([r is not None for r in raw])
    if not ok.any():
        raise RuntimeError('NLF found nobody')
    joints = np.zeros((len(raw), 24, 3), np.float32)
    joints[ok] = np.stack([r for r in raw if r is not None])
    ii = np.arange(len(raw))
    flat = np.stack([np.interp(ii, ii[ok], joints[ok][:, c // 3, c % 3]) for c in range(72)], 1)
    return flat.reshape(len(raw), 24, 3).astype(np.float32), int((~ok).sum())


def nlf_joints(bank, frames, cache=None):
    """NLF 3D joints of the first detected person per frame (BGR input, as the repository)."""
    import torch

    if cache and os.path.exists(cache):
        with open(cache, 'rb') as handle:
            raw = pickle.load(handle)['raw']
    else:
        raw = []
        with torch.inference_mode():
            for i in range(0, len(frames), 8):
                x = torch.from_numpy(np.ascontiguousarray(frames[i:i + 8, :, :, ::-1]))
                x = x.to(bank['dev']).permute(0, 3, 1, 2)
                for q in bank['nlf'].detect_smpl_batched(x)['joints3d_nonparam']:
                    raw.append(q[0].float().cpu().numpy() if len(q) else None)
        if cache:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            with open(cache, 'wb') as handle:
                pickle.dump(dict(raw=raw, h=frames.shape[1], w=frames.shape[2]), handle)
    return interpolate_missing(raw)


def prep(bank, frames, ref_rgb, joints):
    """Video and reference in [-1, 1] ([49, 3, H, W]), motion tokens and the VQ loss."""
    import torch

    inp = fit(frames).float() / 127.5 - 1
    ref = fit(ref_rgb[None]).float().repeat(N_FRAMES, 1, 1, 1) / 127.5 - 1
    with torch.no_grad():
        z = torch.tensor((joints - bank['gm']) / bank['gs']).unsqueeze(0).to(bank['dev'])
        tok, vq_loss = bank['vq'](z, return_vq=True)
    return inp, ref, tok, float(vq_loss)


def encode(bank, x, sample_seed=None):
    """[49, 3, H, W] -> latents [13, 16, H/8, W/8]: video = mode x scaling factor;
    reference (``sample_seed``) = an unscaled sample with the global RNG seeded, as the pipeline."""
    import torch

    vae = bank['pipe'].vae
    with torch.no_grad():
        dist = vae.encode(x.permute(1, 0, 2, 3)[None].to(bank['dev'], vae.dtype)).latent_dist
        if sample_seed is not None:
            torch.manual_seed(sample_seed)
            return dist.sample()[0].permute(1, 0, 2, 3).float()
        return (dist.mode() * vae.config.scaling_factor)[0].permute(1, 0, 2, 3).float()


class Recorder:
    """Forward hooks on transformer blocks; outputs are kept only while ``on``."""

    def __init__(self, transformer, blocks):
        self.on, self.out = False, {}
        for b in blocks:
            transformer.transformer_blocks[b].register_forward_hook(self._hook(b))

    def _hook(self, b):
        def hook(module, args, output):
            if self.on:
                self.out[b] = output[-1].detach()
        return hook


def clip_tokens(bank, recorder, frames, key, cfg, cache=None):
    """Bank record of one clip (49 RGB frames): tokens of ``cfg.blocks`` at ``cfg.step``.

    ``cfg`` is the ``token_bank`` configuration; ``cache`` keeps the NLF joints of the clip.
    """
    import cv2
    import torch
    from diffusers.utils.torch_utils import randn_tensor

    pipe, dev = bank['pipe'], bank['dev']
    joints, missing = nlf_joints(bank, frames, cache)
    inp, ref, tok, vq_loss = prep(bank, frames, frames[-1], joints)
    x0 = encode(bank, inp).to(dev)
    ref_latent = encode(bank, ref, sample_seed=cfg.seed).to(dev)
    n_lat, _, lh, lw = x0.shape
    gh, gw = lh // 2, lw // 2
    eps = randn_tensor((1, n_lat, 16, lh, lw), generator=torch.Generator(device=dev).manual_seed(cfg.seed),
                       device=torch.device(dev), dtype=pipe.vae.dtype)[0].float()
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in fit(frames).permute(0, 2, 3, 1).numpy()])
    motion = token_motion(latent_frame_motion(gray)[:n_lat], gh, gw)
    sel = select_tokens(motion, cfg.tokens, key)
    pipe.scheduler.set_timesteps(cfg.n_steps, device=dev)
    t = pipe.scheduler.timesteps[cfg.step]
    abar = float(pipe.scheduler.alphas_cumprod[int(t)])
    x = abar ** 0.5 * x0 + (1 - abar) ** 0.5 * eps
    image_rope = pipe._prepare_rotary_positional_embeddings(HEIGHT, WIDTH, n_lat, dev, dtype=pipe.vae.dtype)
    motion_rope = pipe._prepare_motion_embeddings(n_lat, FPS, bank['gm'], bank['gs'], dev, dtype=pipe.vae.dtype)
    hidden = torch.cat([x, ref_latent], 1)[None].to(pipe.vae.dtype)
    recorder.on, recorder.out = True, {}
    with torch.no_grad():
        pipe.transformer(hidden_states=hidden, timestep=t.expand(1).long(), image_rotary_emb=image_rope,
                         motion_rotary_emb=motion_rope, motion_emb=tok.to(hidden.dtype), return_dict=False)
    recorder.on = False
    index = torch.tensor(sel, device=dev)
    out = []
    for b in cfg.blocks:
        h = recorder.out[b][0] if recorder.out[b].dim() == 3 else recorder.out[b]
        assert h.shape[0] == n_lat * gh * gw, (h.shape, n_lat * gh * gw)
        out.append(h[index].float().cpu().numpy())
    return dict(tok=np.stack(out), lab=token_labels(sel, motion, gh, gw), grid=np.array((n_lat, gh, gw)),
                blocks=np.array(cfg.blocks), vq_loss=vq_loss, frames_without_pose=missing)
