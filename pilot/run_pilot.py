"""Learning-rate-tuned pilot: vanilla Muon vs Muon + linear spectral interpolation.

Stage 1 (grid): every alpha x matrix lr x grid seed. If an alpha's best lr
(lowest mean final validation loss over grid seeds) sits at the edge of the
grid, the grid is extended by a factor of 2 in that direction, up to
--max-extensions times, so neither method is compared at a truncated optimum.

Stage 2 (confirm): each alpha at its own best lr on held-out seeds. The
decision uses paired (same-seed) differences candidate - baseline on these
held-out seeds only, with a two-sided 95% Student-t interval.

Trials run one at a time under torchrun. Rerunning with the same
--output-dir resumes: completed trials are not repeated.
"""
import argparse
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINER = HERE / "train_pilot.py"

# two-sided 95% Student-t quantiles by degrees of freedom
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}


def t_quantile(df):
    if df in T975:
        return T975[df]
    larger = [k for k in T975 if k >= df]
    return T975[min(larger)] if larger else 1.96


def finite_or_none(value):
    """Recursively replace inf/nan (diverged trials) with None for strict JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: finite_or_none(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_or_none(v) for v in value]
    return value


def alpha_label(alpha):
    return alpha if isinstance(alpha, str) else f"{alpha:g}"


def parse_alpha(text):
    # Mirrors spectral_muon.parse_alpha without importing torch into the driver.
    if text == "adaptive":
        return text
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("alpha must be finite and nonnegative, or 'adaptive'")
    return value


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(finite_or_none(payload), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def trial_dir(root, stage, alpha, lr, seed):
    return Path(root) / stage / f"alpha-{alpha_label(alpha)}-lr-{lr:g}-seed-{seed}"


def run_trial(root, stage, alpha, lr, seed, options):
    directory = trial_dir(root, stage, alpha, lr, seed)
    result_path = directory / "result.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text())
        if result.get("status") in ("completed", "diverged"):
            return result
    directory.mkdir(parents=True, exist_ok=True)
    command = [
        options.python, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
        str(TRAINER), "--alpha", str(alpha), "--matrix-lr", str(lr), "--seed", str(seed),
        "--num-iterations", str(options.steps), "--backend", options.backend,
        "--output-dir", str(directory), "--result-file", str(result_path),
    ]
    print(f"[{stage}] alpha={alpha_label(alpha)} lr={lr:g} seed={seed}", flush=True)
    with (directory / "console.log").open("w") as console:
        completed = subprocess.run(command, stdout=console, stderr=subprocess.STDOUT)
    if not result_path.is_file():
        raise RuntimeError(f"trial exited {completed.returncode} without a result: {directory}")
    result = json.loads(result_path.read_text())
    if result["status"] == "completed" and completed.returncode != 0:
        raise RuntimeError(f"trial reported completion but exited {completed.returncode}: {directory}")
    if result["status"] not in ("completed", "diverged"):
        raise RuntimeError(f"trial failed: {directory}")
    print(f"  -> {result['status']} final={result.get('final_val_loss')}", flush=True)
    return result


def loss_of(result):
    if result["status"] != "completed":
        return math.inf
    return result["final_val_loss"]


def mean_loss(results):
    losses = [loss_of(r) for r in results]
    return math.inf if any(math.isinf(x) for x in losses) else statistics.mean(losses)


def tune_lr(alpha, lrs, seeds, max_extensions, run):
    """Run the lr grid for one alpha; extend past an edge optimum. Returns (best_lr, table)."""
    lrs = sorted(lrs)
    table = {}
    extensions = 0
    while True:
        for lr in lrs:
            if lr not in table:
                table[lr] = [run("grid", alpha, lr, seed) for seed in seeds]
        means = {lr: mean_loss(rows) for lr, rows in table.items()}
        best = min(sorted(means), key=lambda lr: means[lr])
        if extensions >= max_extensions or math.isinf(means[best]):
            break
        if best == lrs[-1]:
            lrs.append(best * 2)
        elif best == lrs[0]:
            lrs.insert(0, best / 2)
        else:
            break
        extensions += 1
    return best, table


def paired_summary(baseline, candidate):
    diffs = [loss_of(c) - loss_of(b) for b, c in zip(baseline, candidate)]
    if any(math.isinf(d) or math.isnan(d) for d in diffs):
        return dict(n=len(diffs), differences=diffs, mean=None, lower=None, upper=None)
    mean = statistics.mean(diffs)
    if len(diffs) < 2:
        return dict(n=len(diffs), differences=diffs, mean=mean, lower=None, upper=None)
    half = t_quantile(len(diffs) - 1) * statistics.stdev(diffs) / math.sqrt(len(diffs))
    return dict(n=len(diffs), differences=diffs, mean=mean, lower=mean - half, upper=mean + half)


def decide(paired):
    if paired["upper"] is None:
        return "inconclusive"
    if paired["upper"] < 0:
        return "scale: candidate beats LR-tuned Muon on held-out seeds"
    if paired["lower"] > 0:
        return "stop: LR-tuned Muon beats the candidate"
    return "stop: no detectable gain over LR-tuned Muon"


def run_pilot(options, run=None):
    root = Path(options.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    run = run or (lambda stage, alpha, lr, seed: run_trial(root, stage, alpha, lr, seed, options))
    baseline_alpha, candidate_alpha = options.alphas
    summary = dict(config=dict(
        alphas=options.alphas, lrs=options.lrs, grid_seeds=options.grid_seeds,
        confirm_seeds=options.confirm_seeds, steps=options.steps, backend=options.backend,
        max_extensions=options.max_extensions,
    ), status="running")
    write_json(root / "summary.json", summary)
    best = {}
    grid = {}
    for alpha in options.alphas:
        best[alpha], table = tune_lr(alpha, options.lrs, options.grid_seeds,
                                     options.max_extensions, run)
        grid[alpha] = {f"{lr:g}": dict(mean=mean_loss(rows), losses=[loss_of(r) for r in rows])
                       for lr, rows in sorted(table.items())}
        summary["grid"] = {alpha_label(a): g for a, g in grid.items()}
        summary["best_lr"] = {alpha_label(a): lr for a, lr in best.items()}
        write_json(root / "summary.json", summary)
    for alpha in options.alphas:
        lrs = sorted(float(lr) for lr in grid[alpha])
        if best[alpha] in (lrs[0], lrs[-1]):
            summary.setdefault("warnings", []).append(
                f"alpha={alpha_label(alpha)}: best lr {best[alpha]:g} is still at the grid edge")
    confirm = {alpha: [run("confirm", alpha, best[alpha], seed) for seed in options.confirm_seeds]
               for alpha in options.alphas}
    paired = paired_summary(confirm[baseline_alpha], confirm[candidate_alpha])
    speed = {alpha_label(a): statistics.mean(r["step_avg_ms"] for r in rows if r.get("step_avg_ms"))
             if any(r.get("step_avg_ms") for r in rows) else None
             for a, rows in confirm.items()}
    summary.update(
        confirm={alpha_label(a): [loss_of(r) for r in rows] for a, rows in confirm.items()},
        mean_alpha={alpha_label(a): [r.get("mean_alpha") for r in rows] for a, rows in confirm.items()},
        paired_confirm=paired, step_avg_ms=speed, decision=decide(paired), status="completed",
    )
    write_json(root / "summary.json", summary)
    (root / "report.md").write_text(render_report(summary))
    print(f"Decision: {summary['decision']}", flush=True)
    return summary


def fmt_loss(value):
    return "diverged" if value is None or not math.isfinite(value) else f"{value:.4f}"


def render_report(summary):
    config = summary["config"]
    base, cand = (alpha_label(a) for a in config["alphas"])
    lines = [
        "# Muon vs spectral-transform candidate: LR-tuned pilot", "",
        f"Baseline alpha={base} (Muon, step renormalized to RMS 1), candidate alpha={cand}; {config['steps']} steps, "
        f"{config['backend']} backend, Muon sqrt(max(rows, cols)) update scale.", "",
        "## Grid (mean final validation loss over grid seeds)", "",
        "| alpha | matrix lr | mean | per seed |", "| --- | --- | ---: | --- |",
    ]
    for alpha, rows in summary["grid"].items():
        for lr, row in rows.items():
            mark = " **(best)**" if float(lr) == summary["best_lr"][alpha] else ""
            lines.append(f"| {alpha} | {lr}{mark} | {fmt_loss(row['mean'])} | "
                         + ", ".join(fmt_loss(x) for x in row["losses"]) + " |")
    p = summary["paired_confirm"]
    lines += ["", "## Held-out confirmation at each method's best lr", ""]
    for alpha, losses in summary["confirm"].items():
        lines.append(f"- alpha={alpha}: " + ", ".join(fmt_loss(x) for x in losses)
                     + f" (step_avg {fmt_loss(summary['step_avg_ms'][alpha])} ms)")
    if p["mean"] is not None and p["lower"] is not None:
        lines.append(f"- paired difference (candidate - baseline): mean {p['mean']:.4f}, "
                     f"95% CI [{p['lower']:.4f}, {p['upper']:.4f}], n={p['n']}")
    for alpha, values in summary.get("mean_alpha", {}).items():
        if any(v is not None for v in values):
            lines.append(f"- alpha={alpha}: mean adaptive alpha per confirm trial "
                         "(unweighted over steps and blocks) "
                         + ", ".join("n/a" if v is None else f"{v:.4f}" for v in values))
    for warning in summary.get("warnings", []):
        lines.append(f"- warning: {warning}")
    lines += ["", f"**Decision:** {summary['decision']}", ""]
    return "\n".join(lines)


def build_parser():
    parser = argparse.ArgumentParser(description="LR-tuned Muon vs linear-interpolation pilot")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--alphas", type=parse_alpha, nargs=2, default=[1.0, 0.25],
                        metavar=("BASELINE", "CANDIDATE"))
    parser.add_argument("--lrs", type=float, nargs="+", default=[0.00018, 0.00036, 0.00072])
    parser.add_argument("--grid-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--confirm-seeds", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--max-extensions", type=int, default=2)
    parser.add_argument("--backend", choices=["newtonschulz5", "svd"], default="newtonschulz5")
    parser.add_argument("--python", default=sys.executable)
    return parser


def main(argv=None):
    parser = build_parser()
    options = parser.parse_args(argv)
    if set(options.grid_seeds) & set(options.confirm_seeds):
        parser.error("confirmation seeds must be held out from the grid seeds")
    if any(lr <= 0 for lr in options.lrs) or len(set(options.lrs)) != len(options.lrs):
        parser.error("learning rates must be positive and unique")
    if options.alphas[0] == options.alphas[1]:
        parser.error("baseline and candidate alphas must differ")
    run_pilot(options)


if __name__ == "__main__":
    main()
