"""MTVCrafter-7B transformer tokens of a real clip fed back at one denoising step."""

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

    cwd = os.getcwd()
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
    nlf = torch.jit.load(f'{repo}/nlf_l_multi_0.3.2.torchscript').to(device).eval()
    bank = dict(pipe=pipe, vq=vq.eval(), nlf=nlf, gm=np.load(f'{repo}/data/mean.npy'),
                gs=np.load(f'{repo}/data/std.npy'), dev=device)
    os.chdir(cwd)
    return bank


def read_frames(path):
    import decord

    reader = decord.VideoReader(str(path))
    return reader.get_batch(list(range(len(reader)))).asnumpy(), float(reader.get_avg_fps())


def load_clip(path):
    """First 49 RGB frames at 24 fps."""
    frames, fps = read_frames(path)
    if abs(fps - FPS) > 0.5:
        import imageio_ffmpeg

        with tempfile.TemporaryDirectory() as tmpdir:
            resampled = f'{tmpdir}/clip.mp4'
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-y', '-i', str(path), '-vf', f'fps={FPS}',
                            '-frames:v', str(N_FRAMES), '-c:v', 'libx264', '-qp', '0', '-an', resampled], check=True)
            frames, _ = read_frames(resampled)
    return frames[:N_FRAMES]


def fit(frames):
    """uint8 frames resized to cover 720 x 480 and centre-cropped, as a [F, 3, H, W] tensor."""
    import torch
    from torchvision.transforms import InterpolationMode, functional as F

    h0, w0 = frames.shape[1:3]
    if HEIGHT / h0 < WIDTH / w0:
        nh, nw = int(round(WIDTH / w0 * h0)), WIDTH
    else:
        nh, nw = HEIGHT, int(round(HEIGHT / h0 * w0))
    t = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).contiguous()
    t = F.resize(t, (nh, nw), InterpolationMode.BILINEAR, antialias=True)
    return F.crop(t, (nh - HEIGHT) // 2, (nw - WIDTH) // 2, HEIGHT, WIDTH)


def interpolate_missing(raw):
    """Joints with frames where nobody was found interpolated linearly, and how many there were."""
    found = np.array([r is not None for r in raw])
    if not found.any():
        raise RuntimeError('NLF found nobody')
    joints = np.zeros((len(raw), 24, 3), np.float32)
    joints[found] = np.stack([r for r in raw if r is not None])
    t = np.arange(len(raw))
    flat = np.stack([np.interp(t, t[found], joints[found][:, c // 3, c % 3]) for c in range(72)], 1)
    return flat.reshape(len(raw), 24, 3).astype(np.float32), int((~found).sum())


def detect_joints(bank, frames):
    import torch

    raw = []
    with torch.inference_mode():
        for i in range(0, len(frames), 8):
            x = torch.from_numpy(np.ascontiguousarray(frames[i:i + 8, :, :, ::-1])).to(bank['dev']).permute(0, 3, 1, 2)
            for people in bank['nlf'].detect_smpl_batched(x)['joints3d_nonparam']:
                raw.append(people[0].float().cpu().numpy() if len(people) else None)
    return raw


def nlf_joints(bank, frames, cache):
    """NLF joints of the first person in every frame, cached per clip."""
    if cache.exists():
        with open(cache, 'rb') as handle:
            raw = pickle.load(handle)['raw']
    else:
        raw = detect_joints(bank, frames)
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, 'wb') as handle:
            pickle.dump(dict(raw=raw, h=frames.shape[1], w=frames.shape[2]), handle)
    return interpolate_missing(raw)


def prep(bank, frames, joints):
    """Video and reference image in [-1, 1], motion tokens and the VQ loss."""
    import torch

    video = fit(frames).float() / 127.5 - 1
    reference = fit(frames[-1][None]).float().repeat(N_FRAMES, 1, 1, 1) / 127.5 - 1
    with torch.no_grad():
        z = torch.tensor((joints - bank['gm']) / bank['gs']).unsqueeze(0).to(bank['dev'])
        tokens, vq_loss = bank['vq'](z, return_vq=True)
    return video, reference, tokens, float(vq_loss)


def encode(bank, x, sample_seed=None):
    """VAE latents [13, 16, H/8, W/8]: scaled mode for the video, a seeded unscaled sample for the reference."""
    import torch

    vae = bank['pipe'].vae
    with torch.no_grad():
        dist = vae.encode(x.permute(1, 0, 2, 3)[None].to(bank['dev'], vae.dtype)).latent_dist
        if sample_seed is not None:
            torch.manual_seed(sample_seed)
            return dist.sample()[0].permute(1, 0, 2, 3).float()
        return (dist.mode() * vae.config.scaling_factor)[0].permute(1, 0, 2, 3).float()


class Recorder:
    """Keeps the output of one transformer block while switched on."""

    def __init__(self, transformer, block):
        self.on, self.output = False, None
        transformer.transformer_blocks[block].register_forward_hook(self.hook)

    def hook(self, module, args, output):
        if self.on:
            self.output = output[-1].detach()


def noised_input(bank, x0, reference, cfg):
    import torch
    from diffusers.utils.torch_utils import randn_tensor

    pipe, dev = bank['pipe'], bank['dev']
    n_lat, _, lh, lw = x0.shape
    eps = randn_tensor((1, n_lat, 16, lh, lw), generator=torch.Generator(device=dev).manual_seed(cfg.seed),
                       device=torch.device(dev), dtype=pipe.vae.dtype)[0].float()
    pipe.scheduler.set_timesteps(cfg.n_steps, device=dev)
    t = pipe.scheduler.timesteps[cfg.step]
    abar = float(pipe.scheduler.alphas_cumprod[int(t)])
    x = abar ** 0.5 * x0 + (1 - abar) ** 0.5 * eps
    return torch.cat([x, reference], 1)[None].to(pipe.vae.dtype), t


def clip_tokens(bank, recorder, frames, key, cfg, cache):
    """Token record of one clip of 49 RGB frames at block ``cfg.block`` and step ``cfg.step``."""
    import cv2
    import torch

    pipe, dev = bank['pipe'], bank['dev']
    joints, missing = nlf_joints(bank, frames, cache)
    video, reference, motion_tokens, vq_loss = prep(bank, frames, joints)
    x0 = encode(bank, video).to(dev)
    n_lat, _, lh, lw = x0.shape
    gh, gw = lh // 2, lw // 2
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in fit(frames).permute(0, 2, 3, 1).numpy()])
    motion = token_motion(latent_frame_motion(gray)[:n_lat], gh, gw)
    sel = select_tokens(motion, cfg.tokens, key)
    hidden, t = noised_input(bank, x0, encode(bank, reference, sample_seed=cfg.seed).to(dev), cfg)
    recorder.on = True
    with torch.no_grad():
        pipe.transformer(
            hidden_states=hidden, timestep=t.expand(1).long(), motion_emb=motion_tokens.to(hidden.dtype),
            image_rotary_emb=pipe._prepare_rotary_positional_embeddings(HEIGHT, WIDTH, n_lat, dev, dtype=pipe.vae.dtype),
            motion_rotary_emb=pipe._prepare_motion_embeddings(n_lat, FPS, bank['gm'], bank['gs'], dev,
                                                              dtype=pipe.vae.dtype),
            return_dict=False)
    recorder.on = False
    output = recorder.output[0] if recorder.output.dim() == 3 else recorder.output
    tokens = output[torch.tensor(sel, device=dev)].float().cpu().numpy()
    return dict(tok=tokens[None], lab=token_labels(sel, motion, gh, gw), grid=np.array((n_lat, gh, gw)),
                blocks=np.array([cfg.block]), vq_loss=vq_loss, frames_without_pose=missing)
