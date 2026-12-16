"""CPU checks of the adaptive transform (Experiments 1 and 2, no training needed).

1. Scalar gain curves: the gain the degree-32 Chebyshev polynomial applies to a singular value
   sigma of the Frobenius-normalized block, against the ideal sigma**(1-alpha) and the
   regularized sigma*(sigma**2+0.01**2)**(-alpha/2) it is meant to approximate.
2. One update step at alpha=1 versus vanilla Muon's Newton-Schulz output and the exact polar
   factor, on matrices of the 124M model's shapes with log-normal spectra.

Usage: python diagnostics/offline_checks.py --out diagnostics/results/offline
"""
import argparse
import ast
import json
import math
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def load_defs(path, names):
    source = (ROOT / path).read_text()
    body = [n for n in ast.parse(source).body
            if isinstance(n, (ast.FunctionDef, ast.Assign)) and (
                getattr(n, "name", None) in names
                or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in names for t in n.targets)))]
    for node in body:
        if hasattr(node, "decorator_list"):
            node.decorator_list = []
    ns = dict(torch=torch, math=math)
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns)
    return ns


REC = load_defs("train_gpt2_cond_muon.py", {"polynomial_fractional_power", "moment_fractional_power"})
MUON = load_defs("train_gpt2.py", {"zeropower_via_newtonschulz5"})
FLOOR = 0.01


def gain_curves(alphas=(0.25, 0.5, 0.75, 1.0)):
    sigma = torch.logspace(-4, 0, 400, dtype=torch.float32)
    x = torch.diag(sigma)
    gram = torch.diag(sigma.square())
    rows = []
    out = dict(sigma=sigma.tolist(), alphas={})
    for a in alphas:
        poly = torch.diagonal(REC["polynomial_fractional_power"](x, gram, 1 - a)).double()
        s = sigma.double()
        ideal = s.pow(1 - a)
        reg = s * (s.square() + FLOOR**2).pow(-a / 2)
        out["alphas"][str(a)] = dict(poly=poly.tolist(), ideal=ideal.tolist(), regularized=reg.tolist())
        for probe in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0):
            i = int(torch.argmin((sigma - probe).abs()))
            rows.append(dict(alpha=a, sigma=float(sigma[i]), poly=float(poly[i]),
                             regularized=float(reg[i]), ideal=float(ideal[i]),
                             poly_over_regularized=float(poly[i] / reg[i])))
    return out, rows


def lognormal_matrix(rows, cols, s, gen):
    r = min(rows, cols)
    U, _ = torch.linalg.qr(torch.randn(rows, r, generator=gen, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(cols, r, generator=gen, dtype=torch.float64))
    sig = torch.exp(s * torch.randn(r, generator=gen, dtype=torch.float64))
    return ((U * sig) @ V.T).float()


def alpha_one_step(shapes=((768, 768), (3072, 768), (768, 3072)), log_sds=(0.5, 1.0, 1.5, 2.0)):
    gen = torch.Generator().manual_seed(0)
    rows = []
    for (m, n) in shapes:
        for s in log_sds:
            g = lognormal_matrix(m, n, s, gen)
            U, S, Vh = torch.linalg.svd(g.double(), full_matrices=False)
            polar = U @ Vh
            r = min(m, n)
            # recorded optimizer at alpha=1: polynomial, then Frobenius sqrt(r) rescale, lr applied later
            x = g / g.norm()
            xt = x.T if m > n else x
            gram = xt @ xt.T
            poly = REC["polynomial_fractional_power"](xt, gram, 0.0)
            poly = (poly.T if m > n else poly).double()
            ns = MUON["zeropower_via_newtonschulz5"](g, steps=5).double()
            def cos(a, b):
                return float((a * b).sum() / (a.norm() * b.norm()))
            poly_gain = ((U.T @ poly) * Vh).sum(1)
            ns_gain = ((U.T @ ns) * Vh).sum(1)
            rows.append(dict(
                shape=f"{m}x{n}", log_sd=s, kappa_exact=float(S[0] / S[-1]),
                frac_sigma_below_floor=float(((S / S.norm()) < FLOOR).double().mean()),
                cos_poly_polar=cos(poly, polar), cos_ns5_polar=cos(ns, polar), cos_poly_ns5=cos(poly, ns),
                poly_gain_min=float(poly_gain.min()), poly_gain_median=float(poly_gain.median()),
                ns5_gain_min=float(ns_gain.min()), ns5_gain_median=float(ns_gain.median()),
                # step RMS relative to Muon's (lr * sqrt(max) * NS5): recorded = lr * sqrt(r) / sqrt(mn)
                recorded_step_rms_over_muon=float((r**0.5 / (m * n) ** 0.5) / (ns.norm() * max(m, n) ** 0.5 / (m * n) ** 0.5)),
            ))
    return rows


def plot(curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
    for ax, (a, c) in zip(axes, curves["alphas"].items()):
        ax.loglog(curves["sigma"], c["ideal"], label=r"ideal $\sigma^{1-\alpha}$", color="#888888", ls="--")
        ax.loglog(curves["sigma"], c["regularized"], label="regularized (floor 0.01)", color="#3b6fb6")
        ax.loglog(curves["sigma"], [abs(v) for v in c["poly"]], label="degree-32 polynomial |gain|", color="#d1495b")
        ax.axvline(FLOOR, color="#bbbbbb", lw=0.8)
        ax.set_title(rf"$\alpha$={a}")
        ax.set_xlabel(r"singular value $\sigma$ of normalized block")
    axes[0].set_ylabel("applied gain")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="diagnostics/results/offline")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    curves, probes = gain_curves()
    steps = alpha_one_step()
    (out / "gain_probes.json").write_text(json.dumps(probes, indent=1, allow_nan=False))
    (out / "alpha1_step_check.json").write_text(json.dumps(steps, indent=1, allow_nan=False))
    plot(curves, out / "polynomial_gain_curves.png")
    for r in probes:
        print(r)
    for r in steps:
        print(r)


if __name__ == "__main__":
    main()
