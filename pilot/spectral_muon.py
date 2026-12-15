"""Muon with an optional linear spectral interpolation, scaled like vanilla Muon.

For a momentum matrix M = U diag(s) V^T, the linear-interpolation update is

    (1 - alpha) * M / ||M||_F + alpha * NewtonSchulz(M),

i.e. singular values map to (1 - alpha) * s / ||s|| + alpha, the transform
that won the paired spectral confirmation at alpha = 0.25. alpha = 1 is
vanilla Muon (see the scale note below). Newton-Schulz replaces the exact SVD used in the confirmation,
so the cost is the same as Muon's.

Every update block, in both arms, is renormalized to Frobenius norm
sqrt(min(rows, cols)) and then multiplied by sqrt(max(rows, cols)), so its
entries have RMS exactly 1 before the learning rate. With the SVD backend,
alpha=1 is exactly train_gpt2.py's Muon. With Newton-Schulz (the default),
whose singular values land roughly in [0.5, 1.5] rather than at 1, alpha=1 is
train_gpt2.py's Muon up to a per-block, per-step scalar near 1: same direction,
step size pinned to RMS 1. Both arms get identical treatment and the pilot
tunes the lr per arm, so this does not bias the comparison. The earlier spectral and adaptive
experiments omitted the sqrt(max(rows, cols)) factor, which made their matrix
updates 20-55x smaller than vanilla Muon's at the same learning rate.
"""
import math

import torch


def zeropower_via_svd(G, steps=None):
    U, S, Vh = torch.linalg.svd(G.to(torch.promote_types(G.dtype, torch.float32)),
                                full_matrices=False)
    return (U @ Vh).to(G.dtype)


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """Quintic Newton-Schulz iteration from the modded-nanogpt Muon record."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() / (G.norm() + eps)
    if G.size(0) > G.size(1):
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = A @ X
        X = a * X + b * B + c * A @ B
    if G.size(0) > G.size(1):
        X = X.T
    return X.to(G.dtype)


zeropower_backends = dict(svd=zeropower_via_svd, newtonschulz5=zeropower_via_newtonschulz5)


def spectral_update(G, alpha, zeropower, steps, eps=1e-7):
    """Return the interpolated block with Frobenius norm sqrt(min(G.shape))."""
    work = torch.promote_types(G.dtype, torch.float32)
    G = G.to(work)
    if G.norm() <= eps:
        return torch.zeros_like(G)
    O = zeropower(G, steps=steps).to(work)
    if alpha == 1:
        update = O
    else:
        update = (1 - alpha) * (G / G.norm()) + alpha * O
    norm = update.norm()
    if norm <= eps:
        return torch.zeros_like(update)
    return update * (math.sqrt(min(G.shape)) / norm)


class SpectralMuon(torch.optim.Optimizer):
    """Nesterov-momentum Muon with linear spectral interpolation.

    QKV matrices of shape (3n, n) are split into three n x n blocks, as in
    train_gpt2.py. All ranks compute the same update from DDP-synchronized
    gradients, so no extra communication is needed.
    """

    def __init__(self, params, lr, momentum=0.95, nesterov=True, alpha=1.0,
                 backend="newtonschulz5", backend_steps=5):
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        if backend not in zeropower_backends:
            raise ValueError(f"unknown backend {backend!r}")
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, alpha=alpha,
                        backend=backend, backend_steps=backend_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            zeropower = zeropower_backends[group["backend"]]
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(group["momentum"]).add_(g)
                if group["nesterov"]:
                    g = g.add(buf, alpha=group["momentum"])
                else:
                    g = buf
                blocks = g.split(g.size(1)) if g.size(0) == 3 * g.size(1) else (g,)
                update = torch.cat([
                    spectral_update(block, group["alpha"], zeropower, group["backend_steps"])
                    * math.sqrt(max(block.shape))
                    for block in blocks
                ])
                p.data.add_(update.to(p.dtype), alpha=-group["lr"])
