"""Figure and LaTeX table for the report's "Beyond LLM training" section, from results/run1/summary.json.

Writes submission/final/followup_figures/beyond_gains.png and submission/final/beyond_table.tex.
Usage: python beyond_llm/paper_assets.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "beyond_llm/results/run1"
OUT_FIG = ROOT / "submission/final/followup_figures/beyond_gains.png"
OUT_TEX = ROOT / "submission/final/beyond_table.tex"

# task key -> (label, baseline optimizer, scale to report: 100 = percentage points, 1 = raw units)
TASKS = {
    "cifar10": ("CIFAR-10, airbench net, 8 ep.", "SGD", 100),
    "imagenet64": ("ImageNet $64^2$, ResNet-18, 16 ep.", "SGD", 100),
    "finetune-cub": ("ViT-B/16 full FT, CUB-200", "AdamW", 100),
    "finetune-aircraft": ("ViT-B/16 full FT, Aircraft", "AdamW", 100),
    "lora-cifar": ("ViT-L/16 LoRA, VTAB CIFAR-100", "AdamW", 100),
    "lora-resisc45": ("ViT-L/16 LoRA, VTAB RESISC45", "AdamW", 100),
    "lora-clevr_count": ("ViT-L/16 LoRA, VTAB Clevr-count", "AdamW", 100),
    "distill": ("KD ResNet32x4$\\to$8x4, CIFAR-100", "SGD", 100),
    "regression": ("MLP regression, YearPredictionMSD", "AdamW", 1),
}
# (result-file key, report name, colour); the report names follow the paper's notation table
VARIANTS = [("rms1", "Muon-RMS", "tab:purple"), ("interp", "Interp-0.25", "tab:green"),
            ("normuon", "NorMuon", "tab:orange"), ("adaptive", "Adaptive-Exact", "tab:red")]


def fmt_gain(g, scale):
    """Two table cells for one gain: the mean (marked if the interval excludes zero) and its interval."""
    if g is None:
        return "---", ""
    m, lo, hi = (scale * g[k] for k in ("mean", "lower", "upper"))
    d = 1 if scale == 100 else 2
    if g["n"] > 1 and lo == hi:
        mark = "^{\\dagger}"  # degenerate interval (identical paired differences): no verdict
    else:
        mark = "^{\\blacktriangle}" if g["n"] > 1 and lo > 0 else "^{\\triangledown}" if g["n"] > 1 and hi < 0 else ""
    mean = f"${m:+.{d}f}{mark}$"
    return mean, f"{{\\scriptsize [${lo:+.{d}f}, {hi:+.{d}f}$]}}"


def table(summary):
    lines = ["\\begin{tabular}{@{}lrr" + "c" * (1 + len(VARIANTS)) + "@{}}", "\\toprule",
             "task (baseline) & Muon & $n$ & baseline & " + " & ".join(lab for _, lab, _ in VARIANTS)
             + "\\\\", "\\midrule"]
    for key, (label, base, scale) in TASKS.items():
        s = summary[key]
        mu = s["heldout"]["muon"]
        d = 1 if scale == 100 else 2
        gains = [fmt_gain(s["vs_muon"].get(arm), scale) for arm in ["baseline"] + [a for a, _, _ in VARIANTS]]
        lines.append(f"{label} ({base}) & {scale * mu['mean']:.{d}f} & {len(mu['tests'])} & "
                     + " & ".join(m for m, _ in gains) + "\\\\")
        lines.append(" & & & " + " & ".join(ci for _, ci in gains) + "\\\\[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def figure(summary):
    fig, axes = plt.subplots(3, 3, figsize=(11, 8.5))
    for ax, (key, (label, _, scale)) in zip(axes.flat, TASKS.items()):
        s = summary[key]
        for i, (arm, lab, color) in enumerate(VARIANTS):
            g = s["vs_muon"].get(arm)
            if g is None:
                continue
            m, lo, hi = (scale * g[k] for k in ("mean", "lower", "upper"))
            ax.errorbar([i], [m], yerr=[[m - lo], [hi - m]], fmt="o", color=color, capsize=3)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(len(VARIANTS)))
        ax.set_xticklabels([lab for _, lab, _ in VARIANTS],
                           fontsize=8)
        ax.set_title(label.replace("$64^2$", "64²").replace("$\\to$", "→"), fontsize=9)
        ax.set_ylabel("gain vs Muon (pp)" if scale == 100 else "RMSE reduction vs Muon (years)", fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("Variant minus LR-tuned Muon on held-out seeds (positive = better), 95% paired intervals", fontsize=10)
    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=160)


def main():
    summary = json.loads((RUN / "summary.json").read_text())
    OUT_TEX.write_text(table(summary))
    figure(summary)
    print("wrote", OUT_TEX.relative_to(ROOT), OUT_FIG.relative_to(ROOT))


if __name__ == "__main__":
    main()
