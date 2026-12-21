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

ADAPTIVE = "adaptive"


def parse_alpha(text):
    """Return ADAPTIVE or a finite nonnegative float alpha."""
    if text == ADAPTIVE:
        return ADAPTIVE
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise ValueError("alpha must be finite and nonnegative, or 'adaptive'")
    return value


def polynomial_fractional_power(x, gram, exponent, degree=32, spectral_floor=0.01):
    """Approximate x (gram + spectral_floor**2 I)**((exponent - 1) / 2).

    Numerically identical to alpha_sweep/train_gpt2_cond_muon.py (formatting only).
    """
    nodes = torch.arange(degree + 1, device=x.device, dtype=x.dtype)
    theta = math.pi * (nodes + 0.5) / (degree + 1)
    samples = ((theta.cos() + 1) * 0.5 + spectral_floor**2).pow((exponent - 1) / 2)
    coefficients = (2.0 / (degree + 1)) * (
        torch.cos(nodes[:, None] * theta[None, :]) @ samples
    )
    coefficients[0] *= 0.5
    b1 = torch.zeros_like(x)
    b2 = torch.zeros_like(x)
    for k in range(degree, 0, -1):
        b0 = 2 * (2 * (gram @ b1) - b1) - b2 + coefficients[k] * x
        b2, b1 = b1, b0
    return 2 * (gram @ b1) - b1 - b2 + coefficients[0] * x


def adaptive_update(G, kappa0, eps=1e-7):
    """The original condition-number-adaptive transform, at Frobenius sqrt(min(G.shape)).

    Same as the adaptive branch of moment_fractional_power in
    alpha_sweep/train_gpt2_cond_muon.py: a log-normal condition number from the
    spectral moments m2, m4 of the Frobenius-normalized block gives
    alpha = 0 if kappa <= kappa0 else 1 - log(kappa0) / log(kappa), and a
    degree-32 Chebyshev polynomial applies sigma -> sigma**(1 - alpha).
    Returns (update, alpha).
    """
    work = torch.promote_types(G.dtype, torch.float32)
    x = G.to(work)
    norm = x.norm()
    if norm <= eps:
        return torch.zeros_like(x), x.new_zeros(())
    x = x / norm
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    gram = x @ x.T
    rank_bound = min(G.shape)
    m2 = gram.diagonal().sum() / rank_bound
    m4 = gram.square().sum() / rank_bound
    ratio = (m4 / m2.square().clamp_min(torch.finfo(m2.dtype).tiny)).clamp_min(1)
    log_kappa = 1.64485 * ratio.log().sqrt()
    log_kappa0 = math.log(kappa0)
    alpha = torch.where(
        log_kappa <= log_kappa0,
        torch.zeros_like(log_kappa),
        (1 - log_kappa0 / log_kappa.clamp_min(log_kappa0)).clamp(0, 1),
    )
    result = polynomial_fractional_power(x, gram, 1 - alpha)
    if transposed:
        result = result.T
    result_norm = result.norm()
    if result_norm <= eps:
        return torch.zeros_like(result), alpha
    return result * (math.sqrt(rank_bound) / result_norm), alpha


SCALES = ("rms", "muon")


def spectral_update(G, alpha, zeropower, steps, eps=1e-7, scale="rms"):
    """Return the interpolated block.

    scale="rms" (the pilot's default) renormalizes the block to Frobenius norm
    sqrt(min(G.shape)). scale="muon" returns the raw zeropower output, exactly as
    train_gpt2.py's Muon does; it is defined only for alpha == 1.
    """
    check_alpha_and_scale(alpha, scale)
    work = torch.promote_types(G.dtype, torch.float32)
    G = G.to(work)
    if scale == "muon":
        return zeropower(G, steps=steps).to(work)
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


def check_alpha_and_scale(alpha, scale):
    if scale not in SCALES:
        raise ValueError(f"unknown scale {scale!r}")
    if alpha == ADAPTIVE:
        if scale != "rms":
            raise ValueError('alpha="adaptive" is defined only for scale="rms"')
        return
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative, or 'adaptive'")
    if scale not in SCALES:
        raise ValueError(f"unknown scale {scale!r}")
    if scale == "muon" and alpha != 1:
        raise ValueError('scale="muon" is defined only for alpha == 1')


class SpectralMuon(torch.optim.Optimizer):
    """Nesterov-momentum Muon with linear spectral interpolation or adaptive alpha.

    alpha="adaptive" replaces Newton-Schulz with the original
    condition-number-adaptive power transform (see adaptive_update), keeping
    the same momentum, QKV split, renormalization and sqrt(max) scale.

    QKV matrices of shape (3n, n) are split into three n x n blocks, as in
    train_gpt2.py. All ranks compute the same update from DDP-synchronized
    gradients, so no extra communication is needed. scale="muon" (alpha=1 only)
    is train_gpt2.py's Muon exactly, Newton-Schulz backend included.
    """

    def __init__(self, params, lr, momentum=0.95, nesterov=True, alpha=1.0,
                 backend="newtonschulz5", backend_steps=5, scale="rms", kappa0=10.0):
        check_alpha_and_scale(alpha, scale)
        if kappa0 <= 1:
            raise ValueError("kappa0 must be greater than 1")
        if backend not in zeropower_backends:
            raise ValueError(f"unknown backend {backend!r}")
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, alpha=alpha,
                        backend=backend, backend_steps=backend_steps, scale=scale,
                        kappa0=kappa0)
        super().__init__(params, defaults)
        self.last_alphas = []  # adaptive alphas from the latest step, one per block

    def set_transform(self, alpha, scale):
        """Change alpha and scale mid-run; the momentum buffers are kept."""
        check_alpha_and_scale(alpha, scale)
        for group in self.param_groups:
            group["alpha"] = alpha
            group["scale"] = scale

    @torch.no_grad()
    def step(self):
        self.last_alphas = []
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
                parts = []
                for block in blocks:
                    if group["alpha"] == ADAPTIVE:
                        part, alpha = adaptive_update(block, group["kappa0"])
                        self.last_alphas.append(alpha)
                    else:
                        part = spectral_update(block, group["alpha"], zeropower,
                                               group["backend_steps"], scale=group["scale"])
                    parts.append(part * math.sqrt(max(block.shape)))
                update = torch.cat(parts)
                p.data.add_(update.to(p.dtype), alpha=-group["lr"])
