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
NAME = re.compile(r"^(?P<arm>muon|alpha1|adapt|fixed[\d.]+)_lr(?P<lr>[\d.]+)_s(?P<seed>\d+)(?P<tag>_\w+)?$")


def parse(path):
    curve, step_avg = [], None
    for line in path.read_text().splitlines():
        m = VAL.match(line)
        if m:
            curve.append((int(m[1]), float(m[3])))
            if m[5] != "nan":
                step_avg = float(m[5])
    return curve, step_avg


def main():
    runs = {}
    for f in sorted(GPU.glob("*.stdout")):
        m = NAME.match(f.stem)
        curve, step_avg = parse(f)
        if not m or not curve or curve[-1][0] != 500:
            print(f"skip {f.stem} (unfinished or unnamed)")
            continue
        runs[f.stem] = dict(arm=m["arm"], lr_mult=float(m["lr"]), seed=int(m["seed"]), tag=m["tag"],
                            final_val=curve[-1][1], step_avg_ms=step_avg, curve=curve)
    grid = defaultdict(list)
    for name, r in runs.items():
        if not r["tag"]:
            grid[(r["arm"], r["lr_mult"])].append(r["final_val"])
    table = [dict(arm=a, lr_mult=lr, n=len(v), mean=statistics.mean(v), values=v)
             for (a, lr), v in sorted(grid.items())]
    best = {}
    for row in table:
        if row["arm"] in ("muon", "adapt") and (row["arm"] not in best or row["mean"] < best[row["arm"]]["mean"]):
            best[row["arm"]] = row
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
    summary = dict(runs={k: {kk: vv for kk, vv in v.items() if kk != "curve"} for k, v in runs.items()},
                   grid=table, best=best, alpha=alpha)
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False))
    print(json.dumps(dict(grid=table, best=best, alpha=alpha), indent=1))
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
    for name, r in sorted(runs.items()):
        if r["seed"] != 0 or r["tag"] or r["arm"] not in colors:
            continue
        steps, vals = zip(*r["curve"][1:])
        ls = {0.25: ":", 0.5: "--", 1.0: "-", 2.0: "-."}.get(r["lr_mult"], "-")
        ax1.plot(steps, vals, ls, color=colors[r["arm"]], label=f"{r['arm']} lr×{r['lr_mult']:g}")
    ax1.set_xlabel("step"); ax1.set_ylabel("validation loss"); ax1.set_title("Seed 0 validation curves")
    ax1.legend(fontsize=7)
    for arm in ("muon", "adapt"):
        rows = [r for r in table if r["arm"] == arm]
        ax2.plot([r["lr_mult"] for r in rows], [r["mean"] for r in rows], "o-", color=colors[arm], label=arm)
    ax2.set_xscale("log", base=2); ax2.set_xlabel("matrix lr multiplier"); ax2.set_ylabel("final val loss @500")
    ax2.set_title("LR sweep (mean over seeds run)"); ax2.legend()
    fig.tight_layout(); fig.savefig(FIG / "rebuild_lr_sweep.png", dpi=130)
    print("wrote", FIG / "rebuild_lr_sweep.png")


if __name__ == "__main__":
    main()
