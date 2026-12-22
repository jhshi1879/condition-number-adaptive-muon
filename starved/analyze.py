"""Figures for the starved-step experiment, from summary.json and val_curves.json.

Usage: python starved/analyze.py starved/results/run1
Writes <run>/figures/{lowlr_loss_vs_lr,paired_differences,late_curves}.png.
"""
import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1-4 of the dataviz reference palette (validated, light surface).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
ARM_COLOR = {"muon": COLORS[0], "rms1": COLORS[1], "a0.25": COLORS[2]}
TEXT, MUTED = "#191919", "#666666"
# Report names for the arms (the result files keep the code names muon, rms1, a0.25).
NAME = {"muon": "Muon", "rms1": "Muon-RMS", "a0.25": "Interp-0.25"}
LATE_NAME = {"muon": "Muon throughout", "switch250-a0.25": "Interp-0.25 from step 250",
             "switch375-a0.25": "Interp-0.25 from step 375", "switch250-rms1": "Muon-RMS from step 250"}


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def lowlr_figure(summary, out):
    low = summary["lowlr"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    muon = {float(k): v for k, v in low["muon_curve"].items()}
    lrs = sorted(muon)
    ax.plot(lrs, [muon[lr] for lr in lrs], "-o", color=ARM_COLOR["muon"], lw=2, ms=6,
            label=NAME["muon"])
    for arm, label in (("rms1", NAME["rms1"]), ("a0.25", NAME["a0.25"])):
        xs = [r["lr"] for r in low["rows"]]
        ax.plot(xs, [r[arm]["mean"] for r in low["rows"]], "-o", color=ARM_COLOR[arm], lw=2,
                ms=6, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(lrs)
    ax.set_xticklabels([f"{lr:.2g}" for lr in lrs])
    ax.minorticks_off()
    ax.set_xlabel("matrix learning rate", color=TEXT)
    ax.set_ylabel("final validation loss (mean of seeds)", color=TEXT)
    ax.set_title("Low learning rate, 500 steps", color=TEXT, loc="left")
    style(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "lowlr_loss_vs_lr.png", dpi=160)
    plt.close(fig)


def comparisons(summary):
    rows = []
    for r in summary["lowlr"]["rows"]:
        rows.append((f"low lr {r['lr']:g}: Interp-0.25 - Muon", r["a0.25_vs_muon"]))
        rows.append((f"low lr {r['lr']:g}: Muon-RMS - Muon", r["rms1_vs_muon"]))
    b = summary["lowlr"]["a0.25_best_vs_tuned_muon"]
    rows.append((f"best Interp-0.25 ({b['candidate_lr']:g}) - tuned Muon ({b['muon_lr']:g})", b["paired"]))
    for arm, e in summary["late"].items():
        if "vs_muon" in e:
            rows.append((f"late: {LATE_NAME.get(arm, arm)} - Muon", e["vs_muon"]))
    for r in summary["finetune"]["rows"]:
        rows.append((f"finetune {r['lr']:g}: Interp-0.25 - Muon", r["a0.25_vs_muon"]))
    rows.append(("finetune best Interp-0.25 - best Muon", summary["finetune"]["a0.25_best_vs_muon_best"]))
    return [(name, p) for name, p in rows if p["mean"] is not None and p["lower"] is not None]


def forest_figure(summary, out):
    rows = comparisons(summary)
    fig, ax = plt.subplots(figsize=(7.4, 0.32 * len(rows) + 1.2))
    for i, (name, p) in enumerate(reversed(rows)):
        color = COLORS[1] if "Muon-RMS" in name else COLORS[2] if "Interp" in name else COLORS[3]
        ax.plot([p["lower"], p["upper"]], [i, i], color=color, lw=2)
        ax.plot(p["mean"], i, "o", color=color, ms=6)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([name for name, _ in reversed(rows)], color=TEXT, fontsize=8)
    ax.set_xlabel("paired difference in final validation loss (negative: arm better than Muon)",
                  color=TEXT, fontsize=9)
    ax.set_title("Arm minus Muon, mean and 95% t-interval", color=TEXT, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "paired_differences.png", dpi=160)
    plt.close(fig)


def late_figure(summary, curves, out):
    lr = summary["late_lr"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    seeds = summary["config"]["seeds"]
    for color, arm in zip(COLORS, summary["late"]):
        per_seed = [{int(k): v for k, v in (curves.get(f"late/{arm}-lr-{lr:g}-seed-{s}") or {}).items()}
                    for s in seeds]
        if not all(per_seed):
            print(f"late_curves: skipping {arm}, a seed has no curve")
            continue
        # a diverged seed's curve stops early: plot only steps every seed reached
        steps = sorted(set.intersection(*(set(c) for c in per_seed)))
        steps = [s for s in steps if s >= 200]
        name = LATE_NAME.get(arm, arm)
        label = name if all(500 in c for c in per_seed) else f"{name} (a seed diverged)"
        ax.plot(steps, [statistics.mean(c[s] for c in per_seed) for s in steps], "-o", color=color,
                lw=2, ms=4, label=label)
    for step in (250, 375):
        ax.axvline(step, color=MUTED, lw=0.8, ls="--")
    ax.set_xlabel("step (warmdown starts at 250)", color=TEXT)
    ax.set_ylabel("validation loss (mean of seeds)", color=TEXT)
    ax.set_title(f"Late training, 250-step warmdown, lr {lr:g}", color=TEXT, loc="left")
    style(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "late_curves.png", dpi=160)
    plt.close(fig)


def main(run):
    run = Path(run)
    summary = json.loads((run / "summary.json").read_text())
    curves = json.loads((run / "val_curves.json").read_text())
    out = run / "figures"
    out.mkdir(exist_ok=True)
    lowlr_figure(summary, out)
    forest_figure(summary, out)
    late_figure(summary, curves, out)
    print("wrote", *sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Figures for the starved-step experiment")
    parser.add_argument("run", type=Path, help="output directory of run_starved.py")
    main(parser.parse_args().run)
