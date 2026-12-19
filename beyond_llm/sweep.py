"""Run one task's lr sweep and held-out seeds for every arm. Resumable: finished trials are skipped.

    python -m beyond_llm.sweep --task cifar10 --out beyond_llm/results/run1
    python -m beyond_llm.sweep --task finetune --opt dataset=aircraft --out ...
    python -m beyond_llm.sweep --task imagenet64 --arms muon --stages tune --opt epochs=1 --opt max_train=20000

Protocol per arm: every (lr, seed) of the task's grid with its tuning seeds, scored on validation;
if the best mean lr is at a grid edge, the grid grows by one x2 step on that side (at most
--max-extensions times); then the held-out seeds at the best lr, scored on test. Diverged trials
count as worst. For distill, stage 'control' then retrains Muon and the best Muon variant with
cross-entropy only at their KD-best lr. Each trial writes
OUT/<task key>/<stage>/<arm>/lr<lr>_s<seed>.json, with the task options so a changed option
re-runs it instead of silently reusing it.
"""
import argparse
import importlib
import json
import math
import os
import platform
import subprocess
import sys

import torch

from beyond_llm import common

TASKS = ("cifar10", "imagenet64", "finetune", "lora", "regression", "distill")


def parse_opt(text):
    key, _, value = text.partition("=")
    for cast in (int, float):
        try:
            return key, cast(value)
        except ValueError:
            pass
    if value in ("true", "false", "none"):
        return key, {"true": True, "false": False, "none": None}[value]
    return key, value


def task_key(task, opts):
    return f"{task.NAME}-{opts['dataset']}" if "dataset" in opts else task.NAME


def trial_path(out, key, stage, arm, lr, seed):
    return os.path.join(out, key, stage, arm, f"lr{lr:.6g}_s{seed}.json")


def git_commit():
    if os.environ.get("BEYOND_COMMIT"):  # pods get the code as a tarball, without .git
        return os.environ["BEYOND_COMMIT"]
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(task, ctx, args, key, stage, arm, lr, seed):
    path = trial_path(args.out, key, stage, arm, lr, seed)
    if os.path.exists(path):
        record = common.read_json(path)
        if record.get("opts") == ctx["opts"]:
            return record
        print(f"options changed, re-running {path}")
    print(f"[{key}] {stage} {arm} lr={lr:.6g} seed={seed}", flush=True)
    result = task.run_trial(ctx, arm, lr, seed, stage)
    record = common.finite_tree(dict(
        task=key, stage=stage, arm=arm, lr=lr, seed=seed, opts=ctx["opts"], commit=git_commit(),
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else platform.processor(), **result))
    common.write_json(path, record)
    metric = record["val"] if stage == "tune" else record["test"]
    print(f"  -> {task.METRIC} {metric} ({record['seconds']:.0f} s)", flush=True)
    return record


def score(task, value):
    """Larger is better; None (diverged) is worst."""
    if value is None:
        return -math.inf
    return value if task.HIGHER_IS_BETTER else -value


def tune_means(task, args, key, arm, lr):
    """Mean validation score (larger is better) of the finished tuning trials of one arm at one lr."""
    vals = [score(task, common.read_json(trial_path(args.out, key, "tune", arm, lr, s))["val"])
            for s in task.TUNE_SEEDS]
    return sum(vals) / len(vals)


def tune_arm(task, ctx, args, key, arm):
    grid = sorted(task.GRIDS[arm])
    seeds = task.TUNE_SEEDS
    results = {}
    for ext in range(args.max_extensions + 1):
        for lr in grid:
            if lr not in results:
                results[lr] = [run(task, ctx, args, key, "tune", arm, lr, s) for s in seeds]
        means = {lr: sum(score(task, r["val"]) for r in rs) / len(rs) for lr, rs in results.items()}
        best = max(means, key=means.get)
        if ext == args.max_extensions or best not in (grid[0], grid[-1]):
            break
        grid = sorted(grid + [best * 2 if best == grid[-1] else best / 2])
    if best in (grid[0], grid[-1]):
        print(f"WARNING [{key}] {arm}: best lr {best:.6g} is still at the grid edge")
    return best


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--out", default="beyond_llm/results/run1")
    parser.add_argument("--data-dir", default=os.environ.get("BEYOND_DATA", "data/beyond_llm"))
    parser.add_argument("--arms", nargs="+", default=list(common.ARMS), choices=common.ARMS)
    parser.add_argument("--stages", nargs="+", default=["tune", "heldout", "control"],
                        choices=["tune", "heldout", "control"])
    parser.add_argument("--opt", action="append", default=[], type=parse_opt,
                        help="task option KEY=VALUE (see DEFAULTS in the task module)")
    parser.add_argument("--max-extensions", type=int, default=2)
    parser.add_argument("--lr", type=float, help="skip tuning and use this lr (smoke tests)")
    args = parser.parse_args(argv)
    task = importlib.import_module(f"beyond_llm.tasks.{args.task}")
    unknown = {k for k, _ in args.opt} - set(task.DEFAULTS)
    if unknown:
        parser.error(f"unknown option(s) for {args.task}: {sorted(unknown)}")
    args.task_opts = dict(args.opt)
    os.makedirs(args.data_dir, exist_ok=True)
    ctx = task.setup(args)
    key = task_key(task, ctx["opts"])
    best_path = os.path.join(args.out, key, "best_lr.json")
    best = common.read_json(best_path) if os.path.exists(best_path) else {}
    for arm in args.arms:
        if args.lr:
            best[arm] = args.lr
        elif "tune" in args.stages:
            best[arm] = tune_arm(task, ctx, args, key, arm)
        elif arm not in best:
            parser.error(f"no tuned lr for {arm} in {best_path}; run the tune stage first or pass --lr")
        if not args.lr:  # a fixed smoke-test lr is not a tuned lr
            common.write_json(best_path, best)
        if "heldout" in args.stages:
            for seed in task.HELDOUT_SEEDS:
                run(task, ctx, args, key, "heldout", arm, best[arm], seed)
    if "control" in args.stages and args.task == "distill":
        # Muon and the Muon variant with the best validation score at its tuned lr (never chosen on test)
        variants = [a for a in common.MUON_ARMS if a != "muon" and a in best]
        if "muon" not in best or not variants:
            parser.error("the control stage needs tuned lrs for muon and at least one variant")
        chosen = max(variants, key=lambda a: tune_means(task, args, key, a, best[a]))
        for arm in ("muon", chosen):
            for seed in task.HELDOUT_SEEDS:
                run(task, ctx, args, key, "control", arm, best[arm], seed)
    print(json.dumps(dict(task=key, best_lr=best)), flush=True)


if __name__ == "__main__":
    sys.exit(main())
