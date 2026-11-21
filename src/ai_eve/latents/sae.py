"""TopK sparse autoencoder over standardised generator tokens."""

from __future__ import annotations

import numpy as np
import torch


class TopKSAE(torch.nn.Module):

    def __init__(self, d, n_latents, k):
        super().__init__()
        self.k = k
        self.enc = torch.nn.Linear(d, n_latents)
        self.dec = torch.nn.Linear(n_latents, d, bias=False)
        self.b = torch.nn.Parameter(torch.zeros(d))
        with torch.no_grad():
            self.dec.weight.data = torch.nn.functional.normalize(torch.randn(d, n_latents), dim=0)
            self.enc.weight.data = self.dec.weight.data.T.clone()

    def code(self, x):
        z = self.enc(x - self.b)
        values, index = z.topk(self.k, dim=-1)
        return torch.zeros_like(z).scatter_(-1, index, torch.relu(values))

    def forward(self, x):
        a = self.code(x)
        return self.dec(a) + self.b, a


def standardisation(x, eps=1e-3):
    x = np.asarray(x, np.float32)
    return x.mean(0), x.std(0) + eps


def train_sae(x, cfg, device='cuda', log=None, log_every=5000):
    """SAE fitted on standardised tokens with unit-norm decoder columns."""
    xt = torch.as_tensor(np.asarray(x, np.float32), device=device)
    torch.manual_seed(cfg.seed)
    model = TopKSAE(xt.shape[1], cfg.n_latents, cfg.k).to(device)
    optimiser = torch.optim.Adam(model.parameters(), cfg.lr)
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    for step in range(cfg.steps):
        batch = xt[torch.randint(0, len(xt), (cfg.batch,), device=device, generator=generator)]
        recon, _ = model(batch)
        loss = ((recon - batch) ** 2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        with torch.no_grad():
            model.dec.weight.data = torch.nn.functional.normalize(model.dec.weight.data, dim=0)
        if log and step % log_every == 0:
            with torch.no_grad():
                dead = (model.code(xt[::11]).sum(0) == 0).float().mean().item()
            log(f'step {step}: loss {loss.item():.4f}, FVE {1 - loss.item() / batch.var(0).mean().item():.3f}, '
                f'dead {dead:.3f}')
    return model.eval()


def save_sae(path, model, mu, sd):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(dict(state=model.state_dict(), mu=np.asarray(mu), sd=np.asarray(sd)), tmp)
    tmp.replace(path)


def load_sae(path, k, device='cuda'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    n_latents, d = checkpoint['state']['enc.weight'].shape
    model = TopKSAE(d, n_latents, k)
    model.load_state_dict(checkpoint['state'])
    return model.to(device).eval(), np.asarray(checkpoint['mu']), np.asarray(checkpoint['sd'])


def topk_codes(model, tokens, mu, sd, device='cuda'):
    """Standardised tokens rounded to float16, and their top-k latent ids and activations."""
    with torch.no_grad():
        x = (torch.as_tensor(np.asarray(tokens, np.float32), device=device)
             - torch.as_tensor(mu, device=device)) / torch.as_tensor(sd, device=device)
        values, index = model.code(x).topk(model.k, dim=-1)
    return x.half().float().cpu().numpy(), index.int().cpu().numpy(), values.float().cpu().numpy()
