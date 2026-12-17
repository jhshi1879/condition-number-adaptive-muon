"""CPU check of the rebuilt transform and kappa estimator against an exact SVD.

Uses the singular-value spectra of live momentum blocks saved by the diagnostics run
(diagnostics/results/gpu_exp4_attempt1_partial/exp4_adaptive_wd1800/spectra_step*.pt). Each
spectrum is put on random singular vectors with the block's real shape, then:
  - kappa: exact sigma95/sigma5 (new) vs the recorded moment proxy (old), and the alpha each gives;
  - transform: the rebuilt update at that alpha vs its target U diag(s_NS(sigma) (sigma/sigma_max)^(1-alpha)) V^T
    (cosine, and the mean gain on the weakest 10% of directions relative to the target);
  - the recorded polynomial's output at the same alpha against the same target, for comparison.
Writes rebuild/results/offline_check.json.

Usage: python rebuild/offline_check.py [--steps 500,2000] [--blocks-every 1]
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests.test_adaptive_diag import DIAG, load_defs  # noqa: E402

R = load_defs("rebuild/train_rebuilt.py", {
    "zeropower_via_newtonschulz5", "chebyshev_power_coefficients", "apply_chebyshev",
    "normalized_gram", "spectral_reweight", "alpha_from_kappa", "exact_kappa",
})
SPECTRA = ROOT / "diagnostics/results/gpu_exp4_attempt1_partial/exp4_adaptive_wd1800"


def block_shape(name):
    if "c_fc" in name:
        return 3072, 768
    if "mlp.c_proj" in name:
        return 768, 3072
    return 768, 768


def check_block(name, sigma, gen):
    rows, cols = block_shape(name)
    s = sigma.double()
    r = s.numel()
    U, _ = torch.linalg.qr(torch.randn(rows, r, dtype=torch.float64, generator=gen))
    V, _ = torch.linalg.qr(torch.randn(cols, r, dtype=torch.float64, generator=gen))
    g = ((U * s) @ V.T).float()
    kappa = R["exact_kappa"](g)
    alpha = R["alpha_from_kappa"](kappa, 10.0)
    log_k_old, alpha_old = DIAG["moment_kappa_alpha"](*_wide_gram(g), 10.0)
    o = R["zeropower_via_newtonschulz5"](g, steps=5)
    ns_gain = ((U.T @ o.double()) * V.T).sum(1)
    q = 1 - alpha
    target_gain = ns_gain * (s / s[0]).pow(q)
    target = (U * target_gain) @ V.T
    if alpha < 1:
        c = R["chebyshev_power_coefficients"](q / 2, 32).float()
        out = R["spectral_reweight"](g, o, c).double()
    else:
        out = o.double()
    old, *_ = DIAG["moment_fractional_power"](g, 10.0, 1e-7, alpha)
    old = old.double()
    k = max(1, r // 10)

    def stats(m):
        gain = ((U.T @ m) * V.T).sum(1)
        cos = float((m * target).sum() / (m.norm() * target.norm()))
        tail = float((gain / gain.norm())[-k:].mean() / (target_gain / target_gain.norm())[-k:].mean())
        return cos, tail

    cos_new, tail_new = stats(out)
    cos_old, tail_old = stats(old)
    return dict(block=name, kappa_exact_95_5=kappa, kappa_moment_proxy=math.exp(float(log_k_old)),
                alpha_new=alpha, alpha_old=float(alpha_old),
                cos_new_vs_target=cos_new, tail10_new=tail_new,
                cos_recorded_poly_vs_target=cos_old, tail10_recorded_poly=tail_old,
                rms_ratio_new_vs_muon=float(out.norm() / o.double().norm()))


def _wide_gram(g):
    x = g.float() / g.norm()
    if x.size(0) > x.size(1):
        x = x.T
    return x, x @ x.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="500,2000")
    ap.add_argument("--blocks-every", type=int, default=1)
    args = ap.parse_args()
    gen = torch.Generator().manual_seed(0)
    rows = []
    for step in [int(v) for v in args.steps.split(",")]:
        spectra = torch.load(SPECTRA / f"spectra_step{step:06d}.pt")
        for name in list(spectra)[::args.blocks_every]:
            row = dict(step=step, **check_block(name, spectra[name]["sigma"], gen))
            rows.append(row)
            print(json.dumps(row), flush=True)
    keys = ["kappa_exact_95_5", "kappa_moment_proxy", "alpha_new", "alpha_old", "cos_new_vs_target",
            "tail10_new", "cos_recorded_poly_vs_target", "tail10_recorded_poly"]
    summary = {k: statistics.median(r[k] for r in rows) for k in keys}
    summary["kappa_ratio_exact_over_proxy_median"] = statistics.median(
        r["kappa_exact_95_5"] / r["kappa_moment_proxy"] for r in rows)
    summary["n_blocks"] = len(rows)
    out = ROOT / "rebuild/results/offline_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(summary=summary, rows=rows), indent=1, allow_nan=False))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
