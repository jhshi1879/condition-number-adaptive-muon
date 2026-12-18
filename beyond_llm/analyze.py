"""Summarize beyond_llm sweep results: lr grids, held-out comparisons vs Muon, KD control, figures.

    python -m beyond_llm.analyze --out beyond_llm/results/run1

Writes OUT/summary.json, OUT/report.md and OUT/figures/{lr_curves,forest}.png. "Gain" is signed so
that positive means better than Muon (higher accuracy, lower RMSE); intervals are paired by seed,
95% Student t.
"""
import argparse
import glob
import importlib
import json
import math
import os
from statistics import mean, stdev

from beyond_llm import common

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def task_module(key):
    return importlib.import_module(f"beyond_llm.tasks.{key.split('-')[0]}")


def load(out):
    trials = {}
    for path in glob.glob(os.path.join(out, "*", "*", "*", "*.json")):
        rec = common.read_json(path)
        trials.setdefault(rec["task"], []).append(rec)
    return trials


def verdict(g):
    """The plan's decision rule: a win only if the whole 95% interval is above zero."""
    if g is None:
        return "—"
    if g.get("diverged"):
        return "loss (diverged)"
    if g["lower"] is None:
        return "n=1"
    return "win" if g["lower"] > 0 else ("loss" if g["upper"] < 0 else "tie")


def paired(task, a, b):
    """Seed-paired gain of a over b (positive = a better) with a 95% t-interval.

    A diverged seed of `a` (test None) makes the comparison a loss, not a missing row."""
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    if any(a[s] is None for s in seeds):
        return dict(n=len(seeds), mean=None, lower=None, upper=None, diffs=None, diverged=True)
    if any(b[s] is None for s in seeds):
        return None
    sign = 1 if task.HIGHER_IS_BETTER else -1
    d = [sign * (a[s] - b[s]) for s in seeds]
    m = mean(d)
    if len(d) < 2:
        return dict(n=len(d), mean=m, lower=None, upper=None, diffs=d)
    half = T975[len(d) - 1] * stdev(d) / math.sqrt(len(d))
    return dict(n=len(d), mean=m, lower=m - half, upper=m + half, diffs=d)


def summarize_task(key, recs, out_dir):
    task = task_module(key)
    out = dict(metric=task.METRIC, higher_is_better=task.HIGHER_IS_BETTER, grid={}, best_lr={},
               heldout={}, vs_muon={}, control={}, diag={})
    for r in recs:
        if r["stage"] == "tune":
            cell = out["grid"].setdefault(r["arm"], {}).setdefault(f"{r['lr']:.6g}", dict(vals=[], diverged=0))
            cell["vals"].append(r["val"])
            cell["diverged"] += bool(r["diverged"])
    for arm, cells in out["grid"].items():
        for cell in cells.values():
            ok = [v for v in cell["vals"] if v is not None]
            cell["mean"] = mean(ok) if len(ok) == len(cell["vals"]) else None
    best_path = os.path.join(out_dir, key, "best_lr.json")
    if os.path.exists(best_path):
        out["best_lr"] = common.read_json(best_path)
    by_arm = {}
    for r in recs:
        if r["stage"] in ("heldout", "control"):
            by_arm.setdefault(r["stage"], {}).setdefault(r["arm"], {})[r["seed"]] = r
    for arm, seeds in by_arm.get("heldout", {}).items():
        tests = [seeds[s]["test"] for s in sorted(seeds)]
        ok = [t for t in tests if t is not None]
        out["heldout"][arm] = dict(lr=next(iter(seeds.values()))["lr"], tests=tests,
                                   mean=mean(ok) if ok else None, sd=stdev(ok) if len(ok) > 1 else None,
                                   seconds=mean(seeds[s]["seconds"] for s in seeds))
        diags = [seeds[s]["diag"] for s in sorted(seeds) if seeds[s].get("diag")]
        if diags:
            alphas = [v["mean_alpha"] for d in diags for v in d.values() if v["mean_alpha"] is not None]
            kappas = sorted(v["median_kappa"] for d in diags for v in d.values() if v["median_kappa"] is not None)
            out["diag"][arm] = dict(mean_alpha=mean(alphas) if alphas else None,
                                    median_kappa=kappas[len(kappas) // 2] if kappas else None,
                                    layers=diags[0])
    muon = {s: r["test"] for s, r in by_arm.get("heldout", {}).get("muon", {}).items()}
    for arm, seeds in by_arm.get("heldout", {}).items():
        if arm != "muon" and muon:
            out["vs_muon"][arm] = paired(task, {s: r["test"] for s, r in seeds.items()}, muon)
    for arm, seeds in by_arm.get("control", {}).items():
        kd = {s: r["test"] for s, r in by_arm.get("heldout", {}).get(arm, {}).items()}
        ce = {s: r["test"] for s, r in seeds.items()}
        out["control"][arm] = dict(ce_tests=[ce[s] for s in sorted(ce)], kd_gain=paired(task, kd, ce))
    return out


def fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def report(summary):
    lines = ["# Muon variants beyond LLM training: results", "",
             "Gain = variant minus Muon on the held-out seeds' test metric, signed so positive is better "
             "(higher accuracy, lower RMSE); 95% t-interval paired by seed.", ""]
    for key, s in summary.items():
        lines += [f"## {key} ({s['metric']})", "", "| arm | best lr | held-out test (per seed) | mean | gain vs Muon [95% CI] | verdict | s/run |",
                  "|---|---:|---|---:|---|---|---:|"]
        for arm in common.ARMS:
            h = s["heldout"].get(arm)
            if not h:
                continue
            g = s["vs_muon"].get(arm)
            gain = "—" if arm == "muon" or not g or g["mean"] is None else (
                f"{g['mean']:+.4f} [{fmt(g['lower'])}, {fmt(g['upper'])}]")
            lines.append(f"| {arm} | {h['lr']:.3g} | {', '.join(fmt(t) for t in h['tests'])} | {fmt(h['mean'])} "
                         f"| {gain} | {'—' if arm == 'muon' else verdict(g)} | {h['seconds']:.0f} |")
        lines += ["", "Validation grid (mean over tuning seeds; — = diverged):", "",
                  "| arm | lr: metric |", "|---|---|"]
        for arm, cells in s["grid"].items():
            row = ", ".join(f"{lr}: {fmt(c['mean'])}" for lr, c in sorted(cells.items(), key=lambda kv: float(kv[0])))
            lines.append(f"| {arm} | {row} |")
        if s["control"]:
            lines += ["", "KD vs cross-entropy only (same lr, same seeds):", ""]
            for arm, c in s["control"].items():
                g = c["kd_gain"]
                lines.append(f"- {arm}: CE-only {', '.join(fmt(t) for t in c['ce_tests'])}; KD gain "
                             + ("—" if not g else f"{g['mean']:+.4f} [{fmt(g['lower'])}, {fmt(g['upper'])}]"))
        if s["diag"]:
            lines += ["", "Spectra on held-out runs: " + "; ".join(
                f"{arm}: median κ {fmt(d['median_kappa'], 1)}, mean α {fmt(d['mean_alpha'], 2)}"
                for arm, d in s["diag"].items())]
        lines.append("")
    return "\n".join(lines)


def figures(summary, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    colors = dict(baseline="#7f7f7f", muon="#1f77b4", rms1="#9467bd", interp="#2ca02c",
                  adaptive="#d62728", normuon="#ff7f0e")
    keys = list(summary)
    cols = min(3, len(keys)) or 1
    rows = -(-len(keys) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.4 * rows), squeeze=False)
    for ax, key in zip(axes.flat, keys):
        s = summary[key]
        for arm, cells in s["grid"].items():
            pts = sorted((float(lr), c["mean"]) for lr, c in cells.items() if c["mean"] is not None)
            if pts:
                ax.plot(*zip(*pts), "o-", color=colors[arm], label=arm, ms=3)
        ax.set_xscale("log")
        ax.set_title(key, fontsize=9)
        ax.set_xlabel("matrix lr")
        ax.set_ylabel(f"val {s['metric']}")
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "lr_curves.png"), dpi=150)
    plt.close(fig)

    gains = [(key, arm, g) for key, s in summary.items() for arm, g in s["vs_muon"].items()
             if g and g["mean"] is not None]
    if not gains:
        return
    fig, ax = plt.subplots(figsize=(6, 0.28 * len(gains) + 1))
    for i, (key, arm, g) in enumerate(gains):
        lo = g["lower"] if g["lower"] is not None else g["mean"]
        hi = g["upper"] if g["upper"] is not None else g["mean"]
        ax.errorbar(g["mean"], i, xerr=[[g["mean"] - lo], [hi - g["mean"]]], fmt="o", color=colors[arm], ms=4)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(gains)), [f"{k} · {a}" for k, a, _ in gains], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("gain vs Muon (positive = better), held-out test")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "forest.png"), dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="beyond_llm/results/run1")
    args = parser.parse_args(argv)
    trials = load(args.out)
    summary = {key: summarize_task(key, recs, args.out) for key, recs in sorted(trials.items())}
    common.write_json(os.path.join(args.out, "summary.json"), summary)
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write(report(summary))
    figures(summary, os.path.join(args.out, "figures"))
    print(json.dumps({k: {a: g and round(g["mean"], 4) for a, g in s["vs_muon"].items()}
                      for k, s in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
