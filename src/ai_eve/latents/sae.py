"""TopK sparse autoencoder over generator tokens.

The encoder keeps the ``k`` largest pre-activations of every token (ReLU applied),
the decoder columns are kept at unit norm after every step, and tokens are
standardised per channel with the bank mean and standard deviation. A checkpoint
is ``{'state', 'mu', 'sd'}`` as in the research runs, so either side can read it.
"""

from __future__ import annotations

import numpy as np
import torch


class TopKSAE(torch.nn.Module):
    """``enc`` -> top-k ReLU code -> ``dec`` (no bias) + pre-bias ``b``."""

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
    """Per-channel mean and standard deviation (+ ``eps``) of the bank tokens."""
    x = np.asarray(x, np.float32)
    return x.mean(0), x.std(0) + eps


def train_sae(x, n_latents, k, steps, batch, lr, seed=0, device='cuda', log=None, log_every=5000):
    """Fit a TopK SAE on standardised tokens ``x`` [n, d] (random batches with replacement).

    ``log(step, loss, fve, dead)`` is called every ``log_every`` steps.
    """
    xt = torch.as_tensor(np.asarray(x, np.float32), device=device)
    torch.manual_seed(seed)
    model = TopKSAE(xt.shape[1], n_latents, k).to(device)
    opt = torch.optim.Adam(model.parameters(), lr)
    generator = torch.Generator(device=device).manual_seed(seed)
    for step in range(steps):
        idx = torch.randint(0, len(xt), (batch,), device=device, generator=generator)
        xb = xt[idx]
        recon, _ = model(xb)
        loss = ((recon - xb) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            model.dec.weight.data = torch.nn.functional.normalize(model.dec.weight.data, dim=0)
        if log is not None and step % log_every == 0:
            with torch.no_grad():
                dead = (model.code(xt[::11]).sum(0) == 0).float().mean().item()
            log(step, loss.item(), 1 - loss.item() / xb.var(0).mean().item(), dead)
    return model.eval()


def save_sae(path, model, mu, sd):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(dict(state=model.state_dict(), mu=np.asarray(mu), sd=np.asarray(sd)), tmp)
    tmp.replace(path)


def load_sae(path, k, device='cuda'):
    """(model, mu, sd) of a checkpoint; sizes are read from the stored weights."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    n_latents, d = ck['state']['enc.weight'].shape
    model = TopKSAE(d, n_latents, k)
    model.load_state_dict(ck['state'])
    return model.to(device).eval(), np.asarray(ck['mu']), np.asarray(ck['sd'])


def topk_codes(model, tokens, mu, sd, device='cuda'):
    """Standardised tokens (float16-rounded, as stored by the research bank) and their
    top-k latent ids and values: (x [n, d] float32, idx [n, k] int32, val [n, k] float32)."""
    with torch.no_grad():
        x = (torch.as_tensor(np.asarray(tokens, np.float32), device=device)
             - torch.as_tensor(mu, device=device)) / torch.as_tensor(sd, device=device)
        values, index = model.code(x).topk(model.k, dim=-1)
    return (x.half().float().cpu().numpy(), index.int().cpu().numpy(),
            values.float().cpu().numpy())


def dense_codes(model, tokens, mu, sd, device='cuda'):
    """Full [n, n_latents] code of raw tokens (for new clips)."""
    with torch.no_grad():
        x = (torch.as_tensor(np.asarray(tokens, np.float32), device=device)
             - torch.as_tensor(mu, device=device)) / torch.as_tensor(sd, device=device)
        return model.code(x).float().cpu().numpy()
