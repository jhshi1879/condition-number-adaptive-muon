"""Summarize the GPU diagnostics (Experiments 1-4) into tables and figures.

Reads diagnostics/results/gpu/logs/ (published by the H100 pod) and the recorded A100 logs.
Usage: python diagnostics/analyze_results.py
"""
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GPU = ROOT / "diagnostics/results/gpu"  # H100 SXM pod: all GPU experiments
# Experiments 2-4 ran on the H100 SXM. A complete run would be published under gpu/logs/;
# otherwise use the incomplete run that stopped at step ~4,850 (flat folder layout).
EXP4_COMPLETE = (GPU / "logs/exp4_adaptive_wd1800.txt").exists()
EXP4_ROOT = GPU / "logs" if EXP4_COMPLETE else ROOT / "diagnostics/results/gpu_exp4_attempt1_partial"
OUT = ROOT / "diagnostics/results/figures"

VAL = re.compile(r"^step:(\d+)/(\d+) val_loss:([\d.]+) train_time:(\d+)ms step_avg:([\d.na]+)ms")
RECORDED = {
    "Muon (A100, recorded)": ROOT / "submission/muon-full/training.log",
    "Adaptive, warmdown 10 (A100, recorded)": ROOT / "speedruns/results/official-a100-local-only-2egh1dtmbp1mql/adaptive-muon/training.log",
}
MATRIX_KIND = [("attn.c_attn.weight[0]", "Q"), ("attn.c_attn.weight[1]", "K"), ("attn.c_attn.weight[2]", "V"),
               ("attn.c_proj.weight", "attn out"), ("mlp.c_fc.weight", "MLP in"), ("mlp.c_proj.weight", "MLP out")]
COLORS = ["#3b6fb6", "#d1495b", "#edae49", "#00798c", "#66a182", "#8d6a9f"]


def shown(name):
    """Legend text in the report's notation (summary.json keeps the original run names)."""
    name = re.sub(r"\bAdaptive(?![-\w])", "Adaptive-Moment", name)  # leaves Adaptive-Exact etc. alone
    return name.replace("Fixed alpha=0.9375", "Power-0.9375")


def exp4_dir(run):
    return EXP4_ROOT / run


def exp4_log():
    return EXP4_ROOT / "exp4_adaptive_wd1800.txt"


def val_curve(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        m = VAL.match(line)
        if m:
            rows.append((int(m[1]), float(m[3]), int(m[4]), m[5]))
    return rows


def find_muon_log():
    """train_gpt2.py writes logs/<uuid>.txt; it is the only log without a named run."""
    named = {"smoke", "exp1_alpha1_recorded", "exp1_alpha1_muoncompat", "exp4_adaptive_wd1800", "extra_adaptive_muoncompat"}
    cands = [p for p in glob.glob(str(GPU / "logs/*.txt")) if Path(p).stem not in named]
    assert len(cands) == 1, cands
    return Path(cands[0])


def kind(block):
    for key, name in MATRIX_KIND:
        if block.endswith(key) or (key.endswith("weight") and block.endswith(key + "[0]")):
            return name
    return "other"


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def final(rows):
    step, loss, t, avg = rows[-1]
    return dict(step=step, val_loss=loss, train_time_ms=t, step_avg_ms=float(avg))


def exp1(summary):
    runs = {"Vanilla Muon (train_gpt2.py)": find_muon_log(),
            "Adaptive code, alpha=1, as recorded": GPU / "logs/exp1_alpha1_recorded.txt",
            "Adaptive code, alpha=1, Muon momentum + scale": GPU / "logs/exp1_alpha1_muoncompat.txt"}
    fig, ax = plt.subplots(figsize=(6, 3.6))
    summary["exp1"] = {}
    for (name, path), c in zip(runs.items(), COLORS):
        rows = val_curve(path)
        summary["exp1"][name] = dict(final(rows), curve=[(s, l) for s, l, *_ in rows])
        ax.plot([r[0] for r in rows[1:]], [r[1] for r in rows[1:]], marker="o", ms=3, label=shown(name), color=c)
    for name, run in (("alpha1_recorded", "exp1_alpha1_recorded"), ("alpha1_muoncompat", "exp1_alpha1_muoncompat")):
        svd = load_jsonl(GPU / f"logs/{run}/svd_diagnostics.jsonl")
        med = lambda k: float(np.nanmedian([r[k] for r in svd if r[k] is not None]))
        summary["exp1"][f"svd_{name}"] = dict(
            cos_poly_vs_polar_median=med("cos_poly_vs_polar"), frac_sigma_below_floor_median=med("frac_sigma_below_floor"),
            poly_fro_over_sqrt_r_median=med("poly_fro_over_sqrt_r"), steps=sorted({r["step"] for r in svd}))
    ax.set_xlabel("step"); ax.set_ylabel("validation loss"); ax.set_title("Exp. 1: is fixed alpha=1 vanilla Muon? (500 steps, 124M)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / "exp1_alpha1_vs_muon.png", dpi=150)


def exp4(summary):
    rows = val_curve(exp4_log())
    summary["exp4"] = {"Adaptive, warmdown 1800 (H100, this run)": final(rows)}
    fig, ax = plt.subplots(figsize=(6, 3.6))
    partial = "" if rows[-1][0] == 6200 else f", stopped at step {rows[-1][0]}"
    ax.plot([r[0] for r in rows[1:]], [r[1] for r in rows[1:]], label=shown(f"Adaptive, warmdown 1800 (H100, new{partial})"), color=COLORS[1])
    ax.axvline(4400, color="#bbbbbb", lw=0.8, ls=":")
    ax.text(4420, 4.5, "step 4,400: 1,800-step warmdown starts\n(Muon and the new run)", fontsize=6, color="#777777")
    for (name, path), c in zip(RECORDED.items(), [COLORS[0], "#999999"]):
        rec = val_curve(path)
        summary["exp4"][name] = final(rec)
        ax.plot([r[0] for r in rec[1:]], [r[1] for r in rec[1:]], label=shown(name), color=c, ls="--" if "Adaptive" in name else "-")
    ax.set_ylim(3.1, 4.6); ax.set_xlabel("step"); ax.set_ylabel("validation loss")
    ax.set_title("Exp. 4: Adaptive-Moment with Muon's 1,800-step warmdown")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / "exp4_matched_warmdown.png", dpi=150)
    new, muon = summary["exp4"]["Adaptive, warmdown 1800 (H100, this run)"]["val_loss"], summary["exp4"]["Muon (A100, recorded)"]["val_loss"]
    old = summary["exp4"]["Adaptive, warmdown 10 (A100, recorded)"]["val_loss"]
    summary["exp4"]["gap_vs_muon_pct"] = dict(new=100 * (new / muon - 1), recorded_warmdown10=100 * (old / muon - 1))


def exp3(summary, run="exp4_adaptive_wd1800"):
    rows = load_jsonl(exp4_dir(run) / "diagnostics.jsonl")
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[kind(r["block"])][r["step"]].append((r["alpha"], r["log_kappa_hat"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    summary["exp3"] = {}
    for (k, steps), c in zip(sorted(by.items()), COLORS):
        xs = sorted(steps)
        a = np.array([np.mean([v[0] for v in steps[s]]) for s in xs])
        lo = np.array([np.min([v[0] for v in steps[s]]) for s in xs])
        hi = np.array([np.max([v[0] for v in steps[s]]) for s in xs])
        lk = np.array([np.mean([v[1] for v in steps[s]]) for s in xs])
        axes[0].plot(xs, a, color=c, label=k); axes[0].fill_between(xs, lo, hi, color=c, alpha=0.15)
        axes[1].plot(xs, np.exp(lk), color=c, label=k)
        summary["exp3"][k] = dict(alpha_mean=float(a.mean()), alpha_first=float(a[0]), alpha_last=float(a[-1]),
                                  alpha_min=float(lo.min()), alpha_max=float(hi.max()),
                                  kappa_hat_mean=float(np.exp(lk).mean()))
    axes[1].axhline(10, color="#999999", ls=":", lw=1, label=r"$\kappa_0=10$")
    axes[0].set_ylabel(r"$\alpha$ (mean over 12 layers; band = min-max)"); axes[1].set_ylabel(r"$\hat\kappa$ (mean over layers)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("step"); ax.legend(fontsize=7, ncol=2)
    fig.suptitle(f"Exp. 3: per-layer alpha and kappa-hat during the Adaptive-Moment run (steps 1-{max(r['step'] for r in rows):,})", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "exp3_alpha_kappa_per_layer.png", dpi=150)
    # per-layer heatmap of alpha over time, one panel per matrix kind
    layers = sorted({int(r["block"].split(".")[0]) for r in rows})
    fig, axes = plt.subplots(1, len(MATRIX_KIND), figsize=(15, 3), sharey=True)
    for ax, (key, name) in zip(axes, MATRIX_KIND):
        sel = [r for r in rows if kind(r["block"]) == name]
        xs = sorted({r["step"] for r in sel})
        grid = np.full((len(layers), len(xs)), np.nan)
        idx = {s: j for j, s in enumerate(xs)}
        for r in sel:
            grid[int(r["block"].split(".")[0]), idx[r["step"]]] = r["alpha"]
        im = ax.imshow(grid, aspect="auto", vmin=0, vmax=1, cmap="viridis", extent=[xs[0], xs[-1], len(layers) - 0.5, -0.5])
        ax.set_title(name, fontsize=9); ax.set_xlabel("step")
    axes[0].set_ylabel("layer")
    fig.colorbar(im, ax=axes, label=r"$\alpha$", fraction=0.02)
    fig.savefig(OUT / "exp3_alpha_heatmap.png", dpi=150, bbox_inches="tight")


def exp2(summary, run="exp4_adaptive_wd1800"):
    rows = load_jsonl(exp4_dir(run) / "svd_diagnostics.jsonl")
    def arr(key):
        return np.array([r[key] if r[key] is not None else np.nan for r in rows], dtype=float)
    lkh, lkp, lke = arr("log_kappa_hat"), arr("log_kappa_p95_p5"), arr("log_kappa_exact")
    ah, ap, ae = arr("alpha_hat"), arr("alpha_from_p95_p5"), arr("alpha_from_exact")
    err_pr, err_pi, err_ri = arr("rel_err_poly_vs_regularized"), arr("rel_err_poly_vs_ideal"), arr("rel_err_regularized_vs_ideal")
    floor = arr("frac_sigma_below_floor")
    steps = np.array([r["step"] for r in rows])
    summary["exp2"] = dict(
        n_blocks_x_steps=len(rows),
        log_kappa_hat_over_p95p5_median=float(np.nanmedian(lkh / lkp)),
        kappa_hat_median=float(np.exp(np.nanmedian(lkh))), kappa_p95p5_median=float(np.exp(np.nanmedian(lkp))),
        kappa_exact_median=float(np.exp(np.nanmedian(lke))),
        alpha_hat_median=float(np.nanmedian(ah)), alpha_from_p95p5_median=float(np.nanmedian(ap)),
        alpha_from_exact_median=float(np.nanmedian(ae)),
        alpha_gap_p95p5_median=float(np.nanmedian(ap - ah)),
        frac_sigma_below_floor_median=float(np.nanmedian(floor)),
        rel_err_poly_vs_regularized_median=float(np.nanmedian(err_pr)),
        rel_err_poly_vs_ideal_median=float(np.nanmedian(err_pi)),
        rel_err_regularized_vs_ideal_median=float(np.nanmedian(err_ri)),
        cos_poly_vs_ideal_median=float(np.nanmedian(arr("cos_poly_vs_ideal"))),
        tail10_gain_ratio_median=float(np.nanmedian(arr("tail10_gain_ratio"))),
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    sc = axes[0].scatter(np.exp(lkp), np.exp(lkh), c=steps, s=6, cmap="viridis")
    lim = [1, max(np.nanmax(np.exp(lkp)), np.nanmax(np.exp(lkh))) * 1.2]
    axes[0].plot(lim, lim, color="#999999", ls="--", lw=1); axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel(r"exact $\sigma_{95\%}/\sigma_{5\%}$"); axes[0].set_ylabel(r"moment estimate $\hat\kappa$")
    axes[0].set_title("Estimator vs exact SVD (each dot: block x step)", fontsize=9)
    fig.colorbar(sc, ax=axes[0], label="step")
    axes[1].scatter(ap, ah, s=6, color=COLORS[0], label="target: from exact p95/p5")
    axes[1].scatter(ae, ah, s=6, color=COLORS[1], alpha=0.5, label="target: from exact max/min")
    axes[1].plot([0, 1], [0, 1], color="#999999", ls="--", lw=1)
    axes[1].set_xlabel(r"$\alpha$ the rule would pick with exact $\kappa$"); axes[1].set_ylabel(r"$\alpha$ actually used")
    axes[1].legend(fontsize=7); axes[1].set_title("Chosen alpha vs exact-SVD alpha", fontsize=9)
    us = sorted(set(steps))
    for vals, name, c in ((err_pr, "polynomial vs regularized target (approximation)", COLORS[0]),
                          (err_ri, "regularized vs ideal (spectral floor)", COLORS[2]),
                          (err_pi, "polynomial vs ideal (total)", COLORS[1])):
        med = [np.nanmedian(vals[steps == s]) for s in us]
        axes[2].plot(us, med, marker="o", ms=3, label=shown(name), color=c)
    axes[2].set_xlabel("step"); axes[2].set_ylabel("relative Frobenius error (median over blocks)")
    axes[2].legend(fontsize=7); axes[2].set_title("Transform error vs exact SVD", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "exp2_estimator_and_polynomial_vs_svd.png", dpi=150)
    spectra_plot(run)


def spectra_plot(run):
    import torch
    files = sorted(glob.glob(str(exp4_dir(run) / "spectra_step*.pt")))
    if not files:
        return
    rows = load_jsonl(exp4_dir(run) / "svd_diagnostics.jsonl")
    alpha_of = {(r["step"], r["block"]): r["alpha_hat"] for r in rows}
    picks = [files[0], files[len(files) // 2], files[-1]]
    blocks = ["5.mlp.c_fc.weight[0]", "5.attn.c_attn.weight[0]"]
    fig, axes = plt.subplots(len(blocks), len(picks), figsize=(13, 6.4))
    for j, f in enumerate(picks):
        step = int(re.search(r"step(\d+)", f)[1])
        spectra = torch.load(f)
        for i, b in enumerate(blocks):
            ax = axes[i, j]
            s = spectra[b]["sigma"].double().numpy(); g = spectra[b]["poly_gain"].double().numpy()
            a = alpha_of[(step, b)]
            ideal = s ** (1 - a)
            k = np.arange(1, len(s) + 1)
            ax.loglog(k, s / np.linalg.norm(s), color="#999999", label=r"input $\sigma_i$ (normalized)")
            ax.loglog(k, ideal / np.linalg.norm(ideal), color=COLORS[0], label=rf"target $\sigma_i^{{1-\alpha}}$, $\alpha$={a:.2f}")
            ax.loglog(k, np.abs(g) / np.linalg.norm(g), color=COLORS[1], label="polynomial output gain")
            ax.set_title(f"{b}, step {step}", fontsize=8); ax.set_xlabel("singular-value index")
            ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(OUT / "exp2_spectra_examples.png", dpi=150)


SPEEDRUNS = {
    "AdamW (9,536 steps)": ROOT / "speedruns/results/adamw-muon-a100-1vic4wzozm10lh/adamw/training.log",
    "Muon (paired with AdamW)": ROOT / "speedruns/results/adamw-muon-a100-1vic4wzozm10lh/muon/training.log",
    "Muon (submission/muon-full)": ROOT / "submission/muon-full/training.log",
    "Adaptive, warmdown 10 (recorded)": ROOT / "speedruns/results/official-a100-local-only-2egh1dtmbp1mql/adaptive-muon/training.log",
    "Fixed alpha=0.9375 (speedrun)": ROOT / "speedruns/results/official-a100-local-only-2egh1dtmbp1mql/fixed-alpha/training.log",
    "Fixed alpha=0.9375 (submission/fixed-alpha)": ROOT / "submission/fixed-alpha/training.log",
    "Adaptive, warmdown 1,800 (new, H100)": None,  # resolved by exp4_log()
}


def speedruns(summary):
    """All 124M speedrun-setting runs: validation loss by step and by logged training time."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    colors = ["#222222", "#3b6fb6", "#7fa7dc", "#d1495b", "#00798c", "#66a182", "#edae49"]
    summary["speedruns"] = {}
    for (name, path), c in zip(SPEEDRUNS.items(), colors):
        rows = val_curve(path or exp4_log())
        summary["speedruns"][name] = final(rows)
        ls = "--" if "new" in name else "-"
        steps = [r[0] for r in rows[1:]]; loss = [r[1] for r in rows[1:]]; hours = [r[2] / 3.6e6 for r in rows[1:]]
        note = f" (stopped at step {steps[-1]})" if "new" in name and steps[-1] < 6200 else ""
        axes[0].plot(steps, loss, color=c, ls=ls, lw=1.6 if "new" in name else 1.2, label=f"{shown(name)}: {loss[-1]:.4f}{note}")
        axes[1].plot(hours, loss, color=c, ls=ls, lw=1.6 if "new" in name else 1.2)
    axes[0].set_ylim(3.15, 4.6); axes[0].set_xlabel("step"); axes[0].set_ylabel("validation loss")
    axes[1].set_xlabel("logged training time (h; hosts differ)")
    axes[0].legend(fontsize=7, title="final val loss", title_fontsize=7)
    fig.suptitle("124M speedrun setting: every recorded run (single unseeded runs; A100 unless noted)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "speedruns_all_models.png", dpi=150)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for fn in (exp1, exp3, exp2, exp4, speedruns):
        try:
            fn(summary)
        except FileNotFoundError as e:  # only absent data is tolerated; real bugs raise
            summary.setdefault("missing", []).append(f"{fn.__name__}: {e!r}")
    (ROOT / "diagnostics/results/summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False))
    print(json.dumps({k: v for k, v in summary.items()}, indent=1)[:6000])


if __name__ == "__main__":
    main()
