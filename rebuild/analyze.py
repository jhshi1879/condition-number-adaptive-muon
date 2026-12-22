"""Summarize the rebuilt-adaptive GPU runs: rebuild/results/summary.json and figures.

Reads rebuild/results/gpu/*.stdout (validation lines) and logs/*/alpha_kappa.jsonl copies in
rebuild/results/gpu/alpha_kappa/<run>.jsonl. Usage: python rebuild/analyze.py
"""
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GPU = ROOT / "results" / "gpu"
FIG = ROOT / "results" / "figures"
VAL = re.compile(r"^step:(\d+)/(\d+) val_loss:([\d.]+) train_time:(\d+)ms step_avg:([\d.na]+)ms")
NAME = re.compile(r"^(?P<arm>muon|alpha1|adapt|fixed[\d.]+)_lr(?P<lr>[\d.]+)_s(?P<seed>\d+)(?P<hw>_a100)?(?P<tag>\.partial)?$")


def parse(path):
    curve, step_avg = [], None
    for line in path.read_text().splitlines():
        m = VAL.match(line)
        if m:
            curve.append((int(m[1]), float(m[3])))
            if m[5] != "nan":
                step_avg = float(m[5])
    return curve, step_avg


TRAIN = re.compile(r"^step:(\d+)/\d+ train_loss:([\d.]+) ")


def train_losses(path):
    out = {}
    for line in path.read_text().splitlines():
        m = TRAIN.match(line)
        if m:
            out[int(m[1])] = float(m[2])
    return out


def equivalence():
    """Per-step train-loss agreement with Muon (seed 0, lr x1) of rebuilt alpha=1 and of a repeat of
    Muon itself (GPU nondeterminism), over all steps and over the steps the (cut-short) repeat reached."""
    names = ("muon_lr1_s0", "alpha1_lr1_s0", "muon_lr1_s0_repeat.partial")
    if not all((GPU / f"{k}.stdout").exists() for k in names):
        return None
    base = train_losses(GPU / "muon_lr1_s0.stdout")
    others = {k: train_losses(GPU / f"{k}.stdout") for k in names[1:]}
    repeat_steps = set(others["muon_lr1_s0_repeat.partial"])
    result = {}
    for name, o in others.items():
        for label, steps in (("all", set(o)), ("repeat_steps", repeat_steps & set(o))):
            common = sorted(set(base) & steps)
            diffs = [abs(base[k] - o[k]) for k in common]
            result[f"{name}:{label}"] = dict(steps_compared=len(common), max_abs_diff=max(diffs),
                                             mean_abs_diff=statistics.mean(diffs))
    return result


def main():
    runs = {}
    for f in sorted(GPU.glob("*.stdout")):
        m = NAME.match(f.stem)
        curve, step_avg = parse(f)
        if not m or not curve or curve[-1][0] != 500:
            print(f"skip {f.stem} (unfinished or unnamed)")
            continue
        runs[f.stem] = dict(arm=m["arm"], lr_mult=float(m["lr"]), seed=int(m["seed"]), tag=m["tag"],
                            gpu="A100 SXM" if m["hw"] else "H100 SXM",
                            final_val=curve[-1][1], step_avg_ms=step_avg, curve=curve)
    grid = defaultdict(list)
    for name, r in runs.items():
        if not r["tag"]:
            grid[(r["arm"], r["lr_mult"])].append(r["final_val"])
    table = [dict(arm=a, lr_mult=lr, n=len(v), mean=statistics.mean(v), values=v)
             for (a, lr), v in sorted(grid.items())]
    best = {}  # by seed-0 loss (the sweep), then the held-out seeds at that lr
    for name, r in runs.items():
        if r["arm"] in ("muon", "adapt") and r["seed"] == 0 and not r["tag"]:
            if r["arm"] not in best or r["final_val"] < best[r["arm"]]["seed0"]:
                best[r["arm"]] = dict(lr_mult=r["lr_mult"], seed0=r["final_val"])
    paired = []
    for seed in sorted({r["seed"] for r in runs.values()}):
        vals = {}
        for r in runs.values():
            if r["arm"] in best and r["lr_mult"] == best[r["arm"]]["lr_mult"] and r["seed"] == seed and not r["tag"]:
                vals[r["arm"]] = (r["final_val"], r["gpu"])
        if len(vals) == 2:
            paired.append(dict(seed=seed, gpu=vals["muon"][1], muon=vals["muon"][0], adapt=vals["adapt"][0],
                               diff=vals["adapt"][0] - vals["muon"][0]))
    alpha = {}
    for f in sorted((GPU / "alpha_kappa").glob("*.jsonl")):
        rows = [json.loads(line) for line in f.read_text().splitlines()]
        by_type = defaultdict(list)
        for row in rows:
            kind = ("attn.qkv" if "c_attn" in row["block"] else "attn.out" if "attn.c_proj" in row["block"]
                    else "mlp.fc" if "c_fc" in row["block"] else "mlp.proj")
            by_type[kind].append(row["alpha"])
        alpha[f.stem] = dict(mean_alpha=statistics.mean(r["alpha"] for r in rows),
                             mean_alpha_by_type={k: statistics.mean(v) for k, v in by_type.items()},
                             median_kappa=statistics.median(r["kappa"] for r in rows if r["kappa"]))
    diffs = [p["diff"] for p in paired]
    T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}  # two-sided 95% t quantiles for small n
    paired_ci = None
    if 2 <= len(diffs) <= len(T975) + 1:
        half = T975[len(diffs) - 1] * statistics.stdev(diffs) / len(diffs) ** 0.5
        paired_ci = dict(n=len(diffs), mean=statistics.mean(diffs), lower=statistics.mean(diffs) - half,
                         upper=statistics.mean(diffs) + half)
    summary = dict(runs={k: {kk: vv for kk, vv in v.items() if kk != "curve"} for k, v in runs.items()},
                   grid=table, best=best, paired=paired, paired_ci=paired_ci, alpha=alpha, equivalence=equivalence())
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False))
    print(json.dumps(dict(best=best, paired=paired, paired_ci=paired_ci, equivalence=summary["equivalence"]), indent=1))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; no figures")
        return
    FIG.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    colors = dict(muon="#1f6feb", alpha1="#8250df", adapt="#d1242f")
    names = dict(muon="Muon", alpha1="Adaptive-Exact, fixed alpha=1", adapt="Adaptive-Exact")
    for name, r in sorted(runs.items()):
        if r["seed"] != 0 or r["tag"] or r["arm"] not in colors:
            continue
        steps, vals = zip(*r["curve"][1:])
        ls = {0.25: ":", 0.5: "--", 1.0: "-", 2.0: "-.", 4.0: (0, (1, 3))}.get(r["lr_mult"], "-")
        marker = "x" if r["arm"] == "alpha1" else None
        ax1.plot(steps, vals, linestyle=ls, marker=marker, color=colors[r["arm"]],
                 label=f"{names[r['arm']]} lr×{r['lr_mult']:g}")
    ax1.set_xlabel("step"); ax1.set_ylabel("validation loss"); ax1.set_title("Seed 0 validation curves")
    ax1.legend(fontsize=7)
    for arm in ("muon", "adapt"):
        pts = sorted((r["lr_mult"], r["final_val"]) for r in runs.values()
                     if r["arm"] == arm and r["seed"] == 0 and not r["tag"])
        ax2.plot(*zip(*pts), "o-", color=colors[arm], label=f"{names[arm]} (seed 0)")
        held = [(r["lr_mult"], r["final_val"]) for r in runs.values() if r["arm"] == arm and r["seed"] > 0]
        if held:
            ax2.plot(*zip(*held), "s", mfc="none", color=colors[arm], label=f"{names[arm]} (held-out seeds 1-2)")
    ax2.set_xscale("log", base=2); ax2.set_xlabel("matrix lr multiplier"); ax2.set_ylabel("final val loss @500")
    ax2.set_title("LR sweep"); ax2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "rebuild_lr_sweep.png", dpi=130)
    print("wrote", FIG / "rebuild_lr_sweep.png")
    ak = GPU / "alpha_kappa" / "adapt_lr0.5_s0.jsonl"
    if ak.exists():
        rows = [json.loads(line) for line in ak.read_text().splitlines()]
        by = defaultdict(lambda: defaultdict(list))
        for row in rows:
            kind = ("attn Q/K/V" if "c_attn" in row["block"] else "attn out" if "attn.c_proj" in row["block"]
                    else "MLP in" if "c_fc" in row["block"] else "MLP out")
            by[kind][row["step"]].append(row["alpha"])
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for kind, steps in sorted(by.items()):
            xs = sorted(steps)
            ax.plot(xs, [statistics.mean(steps[x]) for x in xs], "o-", ms=3, label=kind)
        ax.set_xlabel("step"); ax.set_ylabel("mean alpha (exact kappa)"); ax.set_ylim(0, 1)
        ax.set_title("Adaptive-Exact, lr x0.5: alpha by block type"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(FIG / "rebuild_alpha_by_type.png", dpi=130)


if __name__ == "__main__":
    main()
