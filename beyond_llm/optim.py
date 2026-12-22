"""Muon and its variants behind one optimizer, for the non-LLM benchmarks in beyond_llm/.

Every arm runs Muon's Nesterov momentum on 2D weights (4D conv kernels are flattened to
(out, in*k*k)) and differs only in how the momentum block M becomes an update U:

    muon      U = NS5(M), the raw Newton-Schulz output, exactly as train_gpt2.py's Muon.
    rms1      U = NS5(M) rescaled to Frobenius norm sqrt(min(m, n)) (entries of RMS 1 after the
              sqrt(max) scale): the step-size control from starved/.
    interp    U = (1 - a) M/||M||_F + a NS5(M), rescaled like rms1 (pilot/, a = 0.25 by default).
    adaptive  U = NS5(M) re-weighted by (sigma/sigma_max)^(1 - alpha), alpha from the block's exact
              condition number (rebuild/); keeps NS5(M)'s Frobenius norm, so alpha = 1 is Muon.
    normuon   U = NS5(M) divided row-wise by sqrt(EMA of the row mean of NS5(M)^2) (NorMuon,
              Li et al. 2025, arXiv:2510.05491), rescaled like rms1. The paper's 0.2 factor is
              absorbed by the tuned lr.

The update is then multiplied by sqrt(max(m, n)) of the block (scale='sqrt_max', train_gpt2.py)
or by 1 (scale='none', the airbench CIFAR recipe, which normalizes the weights instead).
A parameter group with split_qkv=True splits (3n, n) matrices into three n x n blocks, as
train_gpt2.py does for attention; nothing is split by shape alone.

The functions are copies of pilot/spectral_muon.py and rebuild/train_rebuilt.py (which are
scripts, not importable modules); tests/test_beyond_llm.py checks them against the originals.
"""
import math

import torch

VARIANTS = ("muon", "rms1", "interp", "adaptive", "normuon")
SCALES = ("sqrt_max", "none")


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """Quintic Newton-Schulz iteration of the modded-nanogpt Muon record (train_gpt2.py)."""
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


def to_frobenius(u, target, eps=1e-7):
    """u rescaled to Frobenius norm `target` (zeros stay zeros)."""
    norm = u.norm()
    if norm <= eps:
        return torch.zeros_like(u)
    return u * (target / norm)


def interp_update(G, alpha, steps, eps=1e-7):
    """pilot/spectral_muon.spectral_update with scale='rms': Frobenius norm sqrt(min(G.shape))."""
    G = G.float()
    if G.norm() <= eps:
        return torch.zeros_like(G)
    O = zeropower_via_newtonschulz5(G, steps).float()
    update = O if alpha == 1 else (1 - alpha) * (G / G.norm()) + alpha * O
    return to_frobenius(update, math.sqrt(min(G.shape)), eps)


def alpha_from_kappa(kappa, kappa0):
    """rebuild/: alpha = 0 below kappa0, else 1 - log(kappa0) / log(kappa)."""
    if not kappa > kappa0:
        return 0.0
    return min(1.0, max(0.0, 1.0 - math.log(kappa0) / math.log(kappa)))


def exact_kappa(g, upper_q=0.95, lower_q=0.05):
    """rebuild/: robust condition number sigma_95% / sigma_5% from an exact float64 eigensolve."""
    x = g.double()
    if x.size(0) > x.size(1):
        x = x.T
    lam = torch.linalg.eigvalsh(x @ x.T).clamp_min(0)
    sigma = lam.sqrt()
    lo = torch.quantile(sigma, lower_q)
    hi = torch.quantile(sigma, upper_q)
    return float(hi / lo.clamp_min(torch.finfo(torch.float64).tiny))


def spectral_reweight_eigh(g, o, exponent, eps=1e-7, dtype=torch.float64):
    """rebuild/: o re-weighted by (G G^T)^exponent with G's Gram normalized to spectrum [0, 1];
    keeps o's Frobenius norm. dtype=float32 is an option for GPUs with slow float64; if the
    float32 eigensolve fails to converge, that one call is redone in float64."""
    x = g.to(dtype)
    x = x / x.norm().clamp_min(eps)
    if x.size(0) > x.size(1):
        x = x.T
    try:
        lam, vecs = torch.linalg.eigh(x @ x.T)
    except torch.linalg.LinAlgError:
        if x.dtype == torch.float64:
            raise
        x = x.double()
        lam, vecs = torch.linalg.eigh(x @ x.T)
    lam = (lam / lam[-1].clamp_min(eps)).clamp(0, 1)
    weights = lam.pow(exponent)
    reweight = ((vecs * weights) @ vecs.T).float()
    y = o.float()
    transposed = y.size(0) > y.size(1)
    if transposed:
        y = y.T
    result = reweight @ y
    result = result * (y.norm() / result.norm().clamp_min(eps))
    if transposed:
        result = result.T
    return result.to(o.dtype)


class MuonVariant(torch.optim.Optimizer):
    """One of VARIANTS on 2D (or flattened 4D) parameters. See the module docstring.

    Per-group options: lr, momentum, nesterov, ns_steps, scale, split_qkv, normalize_weights
    (airbench: rescale each weight to Frobenius norm sqrt(rows) before the step).
    Optimizer-wide: variant, alpha (interp), kappa0 / kappa_every / eigh_dtype (adaptive),
    beta2 / eps (normuon). Set .diag_rows to a list to collect (param, block, step, kappa, alpha)
    rows; with log_kappa=True every arm logs kappa every kappa_every steps (adaptive always does).
    """

    def __init__(self, params, lr, variant="muon", momentum=0.95, nesterov=True, ns_steps=5,
                 scale="sqrt_max", split_qkv=False, normalize_weights=False, alpha=0.25,
                 kappa0=10.0, kappa_every=25, eigh_dtype=torch.float64, beta2=0.95, eps=1e-8,
                 log_kappa=False):
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
        if scale not in SCALES:
            raise ValueError(f"unknown scale {scale!r}; expected one of {SCALES}")
        if not 0 <= alpha <= 1 or kappa0 <= 1 or kappa_every < 1 or not 0 <= beta2 < 1:
            raise ValueError("need 0 <= alpha <= 1, kappa0 > 1, kappa_every >= 1, 0 <= beta2 < 1")
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        scale=scale, split_qkv=split_qkv, normalize_weights=normalize_weights)
        super().__init__(params, defaults)
        self.variant = variant
        self.alpha = alpha
        self.kappa0 = kappa0
        self.kappa_every = kappa_every
        self.eigh_dtype = eigh_dtype
        self.beta2 = beta2
        self.eps = eps
        self.log_kappa = log_kappa
        self.diag_rows = None
        self.param_names = {}  # id(param) -> name, for diag_rows; filled by the caller

    def _refresh_due(self, state):
        return (state["step"] - 1) % self.kappa_every == 0

    def _log(self, p, i, state, kappa, alpha):
        if self.diag_rows is not None:
            self.diag_rows.append(dict(param=self.param_names.get(id(p)), shape=list(p.shape),
                                       block=i, step=state["step"],
                                       kappa=kappa, alpha=alpha))

    def _block_update(self, p, state, i, g, steps):
        """Update for one 2D block g; adaptive returns NS norm, others Frobenius sqrt(min)."""
        v = self.variant
        if g.norm() == 0:
            # e.g. LoRA A at step 1 (B = 0): every arm's update is zero; don't let adaptive cache an
            # alpha or log a kappa computed from an all-zero block
            return torch.zeros_like(g, dtype=torch.float32)
        if v == "interp":
            if self.log_kappa and self._refresh_due(state):
                self._log(p, i, state, exact_kappa(g), None)
            return interp_update(g, self.alpha, steps)
        o = zeropower_via_newtonschulz5(g, steps).float()
        if v == "adaptive":
            alphas = state.setdefault("alphas", {})
            if self._refresh_due(state) or i not in alphas:
                kappa = exact_kappa(g)
                alphas[i] = alpha_from_kappa(kappa, self.kappa0)
                self._log(p, i, state, kappa, alphas[i])
            if alphas[i] == 1.0:
                return o
            return spectral_reweight_eigh(g, o, (1 - alphas[i]) / 2, dtype=self.eigh_dtype)
        if self.log_kappa and self._refresh_due(state):
            self._log(p, i, state, exact_kappa(g), None)
        if v == "rms1":
            return to_frobenius(o, math.sqrt(min(g.shape)))
        return o  # muon, and normuon before its row normalization

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad)
                state["step"] = state.get("step", 0) + 1
                buf = state["momentum_buffer"]
                buf.mul_(group["momentum"]).add_(p.grad)
                g = p.grad.add(buf, alpha=group["momentum"]) if group["nesterov"] else buf
                g = g.reshape(len(g), -1)
                split = group["split_qkv"] and g.size(0) == 3 * g.size(1)
                blocks = g.split(g.size(1)) if split else (g,)
                u = torch.cat([self._block_update(p, state, i, b, group["ns_steps"])
                               for i, b in enumerate(blocks)])
                if self.variant == "normuon":
                    sq = u.float().square().mean(dim=1)
                    if "v" not in state:
                        state["v"] = torch.zeros_like(sq)
                    state["v"].mul_(self.beta2).add_(sq, alpha=1 - self.beta2)
                    u = u / (state["v"].sqrt() + self.eps)[:, None]
                    u = to_frobenius(u, math.sqrt(len(blocks) * min(blocks[0].shape)))
                block_rows, block_cols = blocks[0].shape
                factor = max(block_rows, block_cols) ** 0.5 if group["scale"] == "sqrt_max" else 1.0
                if group["normalize_weights"]:
                    p.data.mul_(len(p.data) ** 0.5 / p.data.norm().clamp_min(1e-12))
                p.data.add_(u.view_as(p).to(p.dtype), alpha=-group["lr"] * factor)
        return loss
