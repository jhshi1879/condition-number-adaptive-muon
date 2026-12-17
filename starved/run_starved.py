"""Does partial whitening (alpha < 1) beat Muon when the step size is starved?

Three settings, all on the pilot's 6-layer model and data (pilot/train_pilot.py):

  lowlr     The learning rate is held below Muon's tuned value (7.2e-4).
            Arms: muon (train_gpt2.py's Muon exactly: raw Newton-Schulz output
            times sqrt(max(m, n))), rms1 (alpha=1 renormalized to RMS 1, the
            pilot's baseline, which controls for the step-size difference
            between raw NS5 and RMS 1), a0.25 (alpha=0.25, RMS 1).
            Muon also runs at 3.6e-4 and 7.2e-4, so the loss of each arm can be
            converted into "the Muon learning rate it is worth". The 7.2e-4
            Muon runs save the checkpoints used by finetune.
  late      Late training: a 250-step linear warmdown at the end of 500 steps.
            Muon's lr is tuned on this schedule first (late-tune, tune seeds),
            then: muon throughout, or switch to alpha=0.25 (RMS 1) at the start
            of the warmdown (step 250) or when the lr has fallen below half
            (step 375), or switch to rms1 at step 250 (step-size control).
            The momentum buffer is kept across the switch.
  finetune  Continued training from each seed's Muon checkpoint on unseen
            training shards (start shard 8 + 2 * seed), 200 steps with a
            100-step warmdown and fresh optimizer state, over an lr grid.

Every comparison is paired by seed (same initialization and data across
arms) and reported as candidate - muon with a two-sided 95% Student-t interval.
Trials run in parallel, several per GPU. Rerunning with the same --output-dir
resumes: completed trials are not repeated.
"""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Optional
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pilot"))
from run_pilot import finite_or_none, t_quantile, write_json  # noqa: E402

TRAINER = ROOT / "pilot" / "train_pilot.py"
MUON_BEST_LR = 0.00072  # pilot grid optimum for Muon at 500 steps (pilot/results)

ARMS = {
    "muon": dict(alpha=1.0, scale="muon"),
    "rms1": dict(alpha=1.0, scale="rms"),
    "a0.25": dict(alpha=0.25, scale="rms"),
}
LATE_ARMS = {
    "muon": {},
    "switch250-a0.25": dict(switch_step=250, late_alpha=0.25),
    "switch375-a0.25": dict(switch_step=375, late_alpha=0.25),
    "switch250-rms1": dict(switch_step=250, late_alpha=1.0),
}


@dataclass(frozen=True)
class Trial:
    stage: str
    arm: str
    lr: float
    seed: int
    steps: int = 500
    warmdown: int = 10
    alpha: float = 1.0
    scale: str = "muon"
    switch_step: Optional[int] = None
    late_alpha: Optional[float] = None
    init_checkpoint: Optional[str] = None
    save_checkpoint: Optional[str] = None
    train_start_shard: int = 0

    @property
    def name(self):
        return f"{self.stage}/{self.arm}-lr-{self.lr:g}-seed-{self.seed}"

    def args(self):
        out = ["--alpha", str(self.alpha), "--scale", self.scale, "--matrix-lr", str(self.lr),
               "--seed", str(self.seed), "--num-iterations", str(self.steps),
               "--warmdown-iters", str(self.warmdown),
               "--train-start-shard", str(self.train_start_shard)]
        if self.switch_step is not None:
            out += ["--switch-step", str(self.switch_step), "--late-alpha", str(self.late_alpha)]
        if self.init_checkpoint:
            out += ["--init-checkpoint", self.init_checkpoint]
        if self.save_checkpoint:
            out += ["--save-checkpoint", self.save_checkpoint]
        return out


def checkpoint_path(root, seed):
    return str(Path(root) / "checkpoints" / f"muon-lr-{MUON_BEST_LR:g}-seed-{seed}.pt")


def lowlr_trials(root, options):
    trials = [Trial("lowlr", arm, lr, seed, **ARMS[arm])
              for lr in options.low_lrs for arm in ARMS for seed in options.seeds]
    for lr in options.muon_ref_lrs:
        for seed in options.seeds:
            save = checkpoint_path(root, seed) if lr == MUON_BEST_LR else None
            trials.append(Trial("lowlr", "muon", lr, seed, save_checkpoint=save, **ARMS["muon"]))
    return trials


def late_tune_trials(options):
    return [Trial("late-tune", "muon", lr, seed, warmdown=options.late_warmdown, **ARMS["muon"])
            for lr in options.late_tune_lrs for seed in options.tune_seeds]


def late_trials(lr, options):
    return [Trial("late", arm, lr, seed, warmdown=options.late_warmdown, **ARMS["muon"], **extra)
            for arm, extra in LATE_ARMS.items() for seed in options.seeds]


def finetune_trials(root, options, seeds=None):
    seeds = options.seeds if seeds is None else seeds
    return [Trial("finetune", arm, lr, seed, steps=options.finetune_steps,
                  warmdown=options.finetune_warmdown, init_checkpoint=checkpoint_path(root, seed),
                  train_start_shard=8 + 2 * seed, **ARMS[arm])
            for lr in options.finetune_lrs for arm in options.finetune_arms for seed in seeds]


class Runner:
    """Runs trials as torchrun subprocesses, `per_gpu` at a time on each GPU."""

    def __init__(self, root, options):
        self.root = Path(root)
        self.options = options
        self.slots = [(gpu, k) for k in range(options.per_gpu) for gpu in range(options.gpus)]
        self.free = list(range(len(self.slots)))
        self.lock = threading.Lock()

    def result_path(self, trial):
        return self.root / trial.name / "result.json"

    def cached(self, trial):
        spec = self.root / trial.name / "trial.json"
        if spec.is_file() and json.loads(spec.read_text()) != trial.args():
            raise RuntimeError(f"{spec} was run with other settings; use a new --output-dir")
        path = self.result_path(trial)
        if path.is_file():
            result = json.loads(path.read_text())
            if result.get("status") in ("completed", "diverged"):
                return result
        return None

    def run(self, trial):
        result = self.cached(trial)
        if result is not None:
            return result
        with self.lock:
            slot = self.free.pop()
        try:
            return self._launch(trial, slot)
        finally:
            with self.lock:
                self.free.append(slot)

    def _launch(self, trial, slot):
        directory = self.root / trial.name
        directory.mkdir(parents=True, exist_ok=True)
        gpu, _ = self.slots[slot]
        write_json(directory / "trial.json", trial.args())
        command = [self.options.python, "-m", "torch.distributed.run", "--nnodes=1",
                   "--nproc_per_node=1", "--rdzv-backend=c10d",
                   f"--rdzv-endpoint=localhost:{29500 + slot}", str(TRAINER), *trial.args(),
                   "--output-dir", str(directory), "--result-file", str(self.result_path(trial))]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        print(f"start {trial.name} (gpu {gpu})", flush=True)
        with (directory / "console.log").open("w") as console:
            completed = subprocess.run(command, stdout=console, stderr=subprocess.STDOUT, env=env)
        result = self.cached(trial)
        if result is None or (result["status"] == "completed" and completed.returncode != 0):
            raise RuntimeError(f"trial failed (exit {completed.returncode}): {directory}")
        print(f"done  {trial.name}: {result['status']} {result.get('final_val_loss')}", flush=True)
        return result

    def run_all(self, trials):
        with ThreadPoolExecutor(max_workers=len(self.slots)) as pool:
            return dict(zip(trials, pool.map(self.run, trials)))


def loss_of(result):
    return result["final_val_loss"] if result["status"] == "completed" else math.inf


def paired(baseline, candidate):
    """candidate - baseline, paired by position, with a two-sided 95% t interval."""
    diffs = [loss_of(c) - loss_of(b) for b, c in zip(baseline, candidate)]
    out = dict(n=len(diffs), differences=diffs, mean=None, lower=None, upper=None)
    if not diffs or any(not math.isfinite(d) for d in diffs):
        return out
    out["mean"] = statistics.mean(diffs)
    if len(diffs) >= 2:
        half = t_quantile(len(diffs) - 1) * statistics.stdev(diffs) / math.sqrt(len(diffs))
        out.update(lower=out["mean"] - half, upper=out["mean"] + half)
    return out


def verdict(p):
    if p["upper"] is None:
        return "inconclusive"
    if p["upper"] < 0:
        return "arm better"
    if p["lower"] > 0:
        return "baseline better"
    return "no detectable difference"


def mean_loss(results):
    losses = [loss_of(r) for r in results]
    return statistics.mean(losses) if all(math.isfinite(x) for x in losses) else math.inf


def muon_equivalent_lr(loss, muon_curve):
    """Muon lr (log-linear interpolation over muon_curve {lr: mean loss}) that reaches `loss`.

    Uses only the decreasing part of the curve, from the smallest lr up to the
    best one. Returns None if `loss` is outside that range.
    """
    lrs = sorted(muon_curve)
    best = min(lrs, key=lambda lr: muon_curve[lr])
    lrs = [lr for lr in lrs if lr <= best]
    for lo, hi in zip(lrs, lrs[1:]):
        a, b = muon_curve[lo], muon_curve[hi]
        if b <= loss <= a and a != b:
            t = (a - loss) / (a - b)
            return 2 ** (math.log2(lo) + t * (math.log2(hi) - math.log2(lo)))
    return None


def group(results):
    """{(stage, arm, lr): {seed: result}}"""
    table = {}
    for trial, result in results.items():
        table.setdefault((trial.stage, trial.arm, trial.lr), {})[trial.seed] = result
    return table


def arm_means(table, stage, arm):
    return {lr: mean_loss(rows.values()) for (st, a, lr), rows in table.items()
            if st == stage and a == arm}


def cell(table, stage, arm, lr, seeds):
    rows = table[(stage, arm, lr)]
    return dict(mean=mean_loss(rows[s] for s in seeds), losses=[loss_of(rows[s]) for s in seeds])


def compare(table, stage, seeds, arm, lr, baseline="muon", baseline_lr=None):
    base = table[(stage, baseline, lr if baseline_lr is None else baseline_lr)]
    cand = table[(stage, arm, lr)]
    return paired([base[s] for s in seeds], [cand[s] for s in seeds])


def summarize(results, late_lr, options, finetune_seeds=None):
    table = group(results)
    seeds = options.seeds
    summary = dict(config=config_of(options), late_lr=late_lr, warnings=[])
    tune_lrs = sorted(options.late_tune_lrs)
    if late_lr in (tune_lrs[0], tune_lrs[-1]):
        summary["warnings"].append(f"late: Muon's tuned lr {late_lr:g} is at the edge of the tuning grid")
    planned = options.finetune_seeds
    ft_seeds = planned if finetune_seeds is None else finetune_seeds
    if list(ft_seeds) != list(planned):
        summary["warnings"].append(f"finetune: only seeds {ft_seeds} have a Muon checkpoint "
                                   "(the others diverged)")

    muon_curve = arm_means(table, "lowlr", "muon")
    rows = []
    for lr in options.low_lrs:
        row = dict(lr=lr)
        for arm in ARMS:
            row[arm] = cell(table, "lowlr", arm, lr, seeds)
            row[arm]["muon_equivalent_lr"] = muon_equivalent_lr(row[arm]["mean"], muon_curve)
        row["a0.25_vs_muon"] = compare(table, "lowlr", seeds, "a0.25", lr)
        row["rms1_vs_muon"] = compare(table, "lowlr", seeds, "rms1", lr)
        row["a0.25_vs_rms1"] = compare(table, "lowlr", seeds, "a0.25", lr, baseline="rms1")
        rows.append(row)
    best_muon = min(muon_curve, key=muon_curve.get)
    cand_curve = arm_means(table, "lowlr", "a0.25")
    best_cand = min(cand_curve, key=cand_curve.get)
    summary["lowlr"] = {
        "rows": rows,
        "muon_curve": {f"{k:g}": v for k, v in sorted(muon_curve.items())},
        "a0.25_best_vs_tuned_muon": dict(
            candidate_lr=best_cand, muon_lr=best_muon,
            paired=compare(table, "lowlr", seeds, "a0.25", best_cand, baseline_lr=best_muon)),
    }

    summary["late_tune"] = {f"{k:g}": v for k, v in
                            sorted(arm_means(table, "late-tune", "muon").items())}
    summary["late"] = {}
    for arm in LATE_ARMS:
        entry = cell(table, "late", arm, late_lr, seeds)
        if arm != "muon":
            entry["vs_muon"] = compare(table, "late", seeds, arm, late_lr)
        summary["late"][arm] = entry

    summary["finetune_seeds"] = list(ft_seeds)
    rows = []
    for lr in options.finetune_lrs:
        row = dict(lr=lr)
        for arm in options.finetune_arms:
            row[arm] = cell(table, "finetune", arm, lr, ft_seeds)
        row["a0.25_vs_muon"] = compare(table, "finetune", ft_seeds, "a0.25", lr)
        if "rms1" in options.finetune_arms:
            row["rms1_vs_muon"] = compare(table, "finetune", ft_seeds, "rms1", lr)
        rows.append(row)
    best = {}
    for arm in options.finetune_arms:
        curve = arm_means(table, "finetune", arm)
        best[arm] = min(curve, key=curve.get)
    summary["finetune"] = {
        "rows": rows, "best_lr": best,
        "a0.25_best_vs_muon_best": compare(table, "finetune", ft_seeds, "a0.25", best["a0.25"],
                                           baseline_lr=best["muon"]),
    }
    summary["step_avg_ms"] = {}
    for arm in ARMS:
        times = [r["step_avg_ms"] for (st, a, _), rs in table.items() if st == "lowlr" and a == arm
                 for r in rs.values() if r.get("step_avg_ms")]
        summary["step_avg_ms"][arm] = statistics.mean(times) if times else None
    return summary


def config_of(options):
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(options).items()}


def fmt(x, digits=4):
    return "diverged" if x is None or not math.isfinite(x) else f"{x:.{digits}f}"


def fmt_ci(p):
    if p["mean"] is None:
        return "n/a"
    if p["lower"] is None:
        return f"{p['mean']:+.4f}"
    return f"{p['mean']:+.4f} [{p['lower']:+.4f}, {p['upper']:+.4f}] ({verdict(p)})"


def fmt_equivalent(equivalent, lr):
    if equivalent is None:
        return "outside Muon's measured curve"
    return f"{equivalent:.2e} ({equivalent / lr:.2f}x its lr)"


def render_report(summary):
    c = summary["config"]
    low, late, ft = summary["lowlr"], summary["late"], summary["finetune"]
    lines = [
        "# Partial whitening when the step size is starved", "",
        f"6-layer pilot model, seeds {c['seeds']} (paired: same init and data across arms). "
        "Differences are arm - muon in final validation loss, with two-sided 95% t intervals; "
        "negative favours the arm; 'baseline better' means the subtracted arm "
        "(Muon, or rms1 in the low-lr table's last column) wins. `muon` is train_gpt2.py's Muon exactly (raw Newton-Schulz "
        "output times sqrt(max(m, n))); `rms1` is alpha=1 renormalized to RMS 1; `a0.25` is "
        "alpha=0.25 renormalized to RMS 1.", "",
        "## 1. Low learning rate (500 steps, 10-step warmdown)", "",
        "| lr | muon | rms1 | a0.25 | a0.25 - muon | rms1 - muon | a0.25 - rms1 |",
        "| --- | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for r in low["rows"]:
        lines.append(f"| {r['lr']:g} | {fmt(r['muon']['mean'])} | {fmt(r['rms1']['mean'])} | "
                     f"{fmt(r['a0.25']['mean'])} | {fmt_ci(r['a0.25_vs_muon'])} | "
                     f"{fmt_ci(r['rms1_vs_muon'])} | {fmt_ci(r['a0.25_vs_rms1'])} |")
    lines += ["", "Muon's loss by lr (mean over seeds): " + ", ".join(
        f"{k}: {fmt(v)}" for k, v in low["muon_curve"].items()), "",
        "Muon lr that reaches the same loss (log-linear interpolation of the curve above):", ""]
    for r in low["rows"]:
        lines.append(f"- lr {r['lr']:g}: rms1 is worth Muon at "
                     f"{fmt_equivalent(r['rms1']['muon_equivalent_lr'], r['lr'])}, a0.25 at "
                     f"{fmt_equivalent(r['a0.25']['muon_equivalent_lr'], r['lr'])} "
                     "(from seed means, no interval)")
    b = low["a0.25_best_vs_tuned_muon"]
    lines += ["", f"Best low-lr a0.25 (lr {b['candidate_lr']:g}) vs Muon at its best lr "
              f"({b['muon_lr']:g}): {fmt_ci(b['paired'])}. Both lrs are picked on the same seeds "
              "they are tested on.", "",
              f"## 2. Late training (500 steps, {c['late_warmdown']}-step linear warmdown)", "",
              "Muon lr tuned on this schedule (tune seeds " f"{c['tune_seeds']}): " + ", ".join(
                  f"{k}: {fmt(v)}" for k, v in summary["late_tune"].items())
              + f"; chosen {summary['late_lr']:g}.", "",
              "| arm | mean | arm - muon |", "| --- | ---: | --- |"]
    for arm, e in late.items():
        lines.append(f"| {arm} | {fmt(e['mean'])} | {fmt_ci(e['vs_muon']) if 'vs_muon' in e else '-'} |")
    lines += ["", f"## 3. Fine-tuning proxy ({c['finetune_steps']} steps from each seed's Muon "
              f"checkpoint, unseen shards, {c['finetune_warmdown']}-step warmdown, fresh optimizer state)", "",
              "| lr | " + " | ".join(c["finetune_arms"]) + " | a0.25 - muon |"
              + (" rms1 - muon |" if "rms1" in c["finetune_arms"] else ""),
              "| --- |" + " ---: |" * len(c["finetune_arms"]) + " --- |"
              + (" --- |" if "rms1" in c["finetune_arms"] else "")]
    for r in ft["rows"]:
        line = (f"| {r['lr']:g} | " + " | ".join(fmt(r[a]["mean"]) for a in c["finetune_arms"])
                + f" | {fmt_ci(r['a0.25_vs_muon'])} |")
        if "rms1_vs_muon" in r:
            line += f" {fmt_ci(r['rms1_vs_muon'])} |"
        lines.append(line)
    best = ", ".join(f"{arm} {lr:g}" for arm, lr in ft["best_lr"].items())
    lines += ["", f"Seeds: {summary['finetune_seeds']}. Best lr per arm: {best}. a0.25 at its best vs Muon at its best: "
              f"{fmt_ci(ft['a0.25_best_vs_muon_best'])} (best lr chosen on the same seeds, "
              "so this slightly favours whichever arm had the noisier grid).", "",
              "Mean step time (ms, low-lr runs, several trials share a GPU so only ratios matter): "
              + ", ".join(f"{k}: {fmt(v, 0)}" for k, v in summary["step_avg_ms"].items()), ""]
    lines += [f"- warning: {w}" for w in summary["warnings"]]
    return "\n".join(lines)


def run_experiment(options, runner=None):
    if options.finetune_seeds is None:
        options.finetune_seeds = list(options.seeds)
    root = Path(options.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    runner = runner or Runner(root, options)
    write_json(root / "summary.json", dict(config=config_of(options), status="running"))
    # Stage 1: everything that does not depend on another result.
    stage1 = lowlr_trials(root, options) + late_tune_trials(options)
    results = runner.run_all(stage1)
    tune = arm_means(group(results), "late-tune", "muon")
    late_lr = min(tune, key=tune.get)
    # Stage 2: late arms at the tuned lr; fine-tuning from stage-1 checkpoints.
    # late/muon on a tune seed is the same run as late-tune/muon at late_lr: reuse it.
    late = late_trials(late_lr, options)
    reused = {t: results[replace(t, stage="late-tune")] for t in late
              if t.arm == "muon" and t.seed in options.tune_seeds}
    ft_seeds = [s for s in options.finetune_seeds if results[next(
        t for t in stage1 if t.save_checkpoint and t.seed == s)]["status"] == "completed"]
    todo = [t for t in late if t not in reused] + finetune_trials(root, options, ft_seeds)
    results.update(runner.run_all(todo))
    results.update(reused)
    summary = summarize(results, late_lr, options, ft_seeds)
    summary["status"] = "completed"
    write_json(root / "summary.json", summary)
    (root / "report.md").write_text(render_report(summary))
    curves = {t.name: r.get("val_curve") for t, r in results.items()}
    write_json(root / "val_curves.json", curves)
    print((root / "report.md").read_text(), flush=True)
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description="Partial whitening at starved step sizes")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--low-lrs", type=float, nargs="+", default=[0.000045, 0.00009, 0.00018])
    parser.add_argument("--muon-ref-lrs", type=float, nargs="+", default=[0.00036, MUON_BEST_LR])
    parser.add_argument("--late-warmdown", type=int, default=250)
    parser.add_argument("--late-tune-lrs", type=float, nargs="+", default=[0.00036, 0.00072, 0.00144])
    parser.add_argument("--tune-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--finetune-seeds", type=int, nargs="+",
                        help="seeds for fine-tuning (default: --seeds)")
    parser.add_argument("--finetune-arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    parser.add_argument("--finetune-steps", type=int, default=200)
    parser.add_argument("--finetune-warmdown", type=int, default=100)
    parser.add_argument("--finetune-lrs", type=float, nargs="+",
                        default=[0.00009, 0.00018, 0.00036, 0.00072])
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--per-gpu", type=int, default=4, help="concurrent trials per GPU")
    parser.add_argument("--python", default=sys.executable)
    return parser


def main(argv=None):
    parser = build_parser()
    options = parser.parse_args(argv)
    if MUON_BEST_LR not in options.muon_ref_lrs:
        parser.error(f"--muon-ref-lrs must include {MUON_BEST_LR:g} (it makes the fine-tuning checkpoints)")
    if set(options.low_lrs) & set(options.muon_ref_lrs):
        parser.error("--low-lrs and --muon-ref-lrs must not overlap")
    for name in ("low_lrs", "muon_ref_lrs", "late_tune_lrs", "finetune_lrs"):
        values = getattr(options, name)
        if any(v <= 0 for v in values) or len(set(values)) != len(values):
            parser.error(f"--{name.replace('_', '-')} must be positive and unique")
    if options.finetune_seeds is not None and not set(options.finetune_seeds) <= set(options.seeds):
        parser.error("--finetune-seeds must be a subset of --seeds")
    if not {"muon", "a0.25"} <= set(options.finetune_arms):
        parser.error("--finetune-arms must include muon and a0.25")
    if not set(options.tune_seeds) <= set(options.seeds):
        parser.error("--tune-seeds must be a subset of --seeds")
    if options.gpus < 1 or options.per_gpu < 1:
        parser.error("--gpus and --per-gpu must be positive")
    run_experiment(options)


if __name__ == "__main__":
    main()
