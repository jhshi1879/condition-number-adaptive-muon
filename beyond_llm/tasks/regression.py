"""Task 4: tabular regression on YearPredictionMSD (UCI; 515,345 songs, 90 audio features, target
the release year). Standard split: the first 463,715 rows train, the last 51,630 test (no artist
appears in both). 10% of train (fixed, seed 0) is held out for lr selection; held-out seeds train
on all of train. Features and target are standardized with training statistics; RMSE is reported
in years.

Model: MLP 90 -> 512 -> 512 -> 512 -> 512 -> 1 with ReLU. Matrix parameters: the four
512-wide weight matrices (input layer included); the output row and all biases use AdamW at lr 1e-3
in every arm. Recipe: batch 2048, 30 epochs, 3% warmup then cosine, MSE loss, no weight decay, fp32.
"""
import io
import os
import urllib.request
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from beyond_llm import common

NAME = "regression"
METRIC = "rmse"
HIGHER_IS_BETTER = False
BASELINE = "adamw"
GRIDS = {
    "baseline": [2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3],
    **{arm: [1.25e-4, 2.5e-4, 5e-4, 1e-3, 2e-3] for arm in common.MUON_ARMS},
}
TUNE_SEEDS = [0, 1]
HELDOUT_SEEDS = [1000, 1001, 1002, 1003, 1004]
DEFAULTS = dict(batch_size=2048, epochs=30, warmup_frac=0.03, width=512, depth=4, aux_lr=1e-3,
                max_train=None)
URLS = ("https://archive.ics.uci.edu/static/public/203/yearpredictionmsd.zip",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00203/YearPredictionMSD.txt.zip")
N_TRAIN = 463715


def prepare(data_dir):
    path = os.path.join(data_dir, "msd.npz")
    if os.path.exists(path):
        return path
    raw = None
    for url in URLS:
        try:
            raw = urllib.request.urlopen(url, timeout=300).read()
            break
        except OSError as err:
            print(f"download failed from {url}: {err}")
    if raw is None:
        raise RuntimeError("could not download YearPredictionMSD")
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        name = [n for n in zf.namelist() if n.endswith(".txt") or n.endswith(".zip")][0]
        data = zf.read(name)
        if name.endswith(".zip"):  # the static/public archive wraps the original zip
            with zipfile.ZipFile(io.BytesIO(data)) as inner:
                data = inner.read([n for n in inner.namelist() if n.endswith(".txt")][0])
    arr = np.loadtxt(io.BytesIO(data), delimiter=",", dtype=np.float64)
    assert arr.shape == (515345, 91), arr.shape
    np.savez(path, x=arr[:, 1:].astype(np.float32), y=arr[:, 0].astype(np.float32))
    return path


def setup(args):
    opts = {**DEFAULTS, **args.task_opts}
    d = np.load(prepare(args.data_dir))
    x, y = torch.from_numpy(d["x"]), torch.from_numpy(d["y"])
    train_x, train_y, test_x, test_y = x[:N_TRAIN], y[:N_TRAIN], x[N_TRAIN:], y[N_TRAIN:]
    perm = torch.randperm(N_TRAIN, generator=torch.Generator().manual_seed(0))
    k = N_TRAIN // 10
    val_idx, tune_idx = perm[:k].sort().values, perm[k:].sort().values
    if opts["max_train"]:  # smoke tests only
        tune_idx = tune_idx[:opts["max_train"]]
    return dict(tune=((train_x[tune_idx], train_y[tune_idx]), (train_x[val_idx], train_y[val_idx])),
                heldout=((train_x[:opts["max_train"] or N_TRAIN], train_y[:opts["max_train"] or N_TRAIN]),
                         (test_x, test_y)),
                opts=opts)


def make_model(width, depth):
    layers, d = [], 90
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU()]
        d = width
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


def run_trial(ctx, arm, lr, seed, stage):
    common.set_seed(seed)
    dev = common.device()
    opts = ctx["opts"]
    (tx, ty), (ex, ey) = ctx[stage]
    mu, sd = tx.mean(0), tx.std(0).clamp_min(1e-6)  # statistics of this stage's training rows
    ymu, ysd = ty.mean(), ty.std()
    tx, ex = ((tx - mu) / sd).to(dev), ((ex - mu) / sd).to(dev)
    ty_n = ((ty - ymu) / ysd).to(dev)
    model = make_model(opts["width"], opts["depth"]).to(dev)
    linears = [m for m in model if isinstance(m, nn.Linear)]
    matrices = [m.weight for m in linears[:-1]]
    aux = torch.optim.AdamW([linears[-1].weight] + [m.bias for m in linears], lr=opts["aux_lr"],
                            weight_decay=0.0)
    names = {p: n for n, p in model.named_parameters()}
    matrix = common.make_matrix_optimizer(arm, matrices, lr, BASELINE,
                                          muon_kw=dict(log_kappa=(arm == "muon")),
                                          names={p: names[p] for p in matrices})
    optimizers = [aux, matrix]
    common.remember_initial_lr(optimizers)
    bs = opts["batch_size"]
    steps_per_epoch = len(tx) // bs
    total = opts["epochs"] * steps_per_epoch
    warmup = max(1, int(opts["warmup_frac"] * total))
    eval_name = "val" if stage == "tune" else "test"

    @torch.no_grad()
    def rmse_years():
        pred = torch.cat([model(ex[i:i + 65536]).squeeze(1) for i in range(0, len(ex), 65536)])
        return float(((pred * ysd.to(dev) + ymu.to(dev) - ey.to(dev)) ** 2).mean().sqrt())

    timer = common.Timer()
    step, curve, diverged = 0, [], False
    for epoch in range(opts["epochs"]):
        perm = torch.randperm(len(tx), device=dev)
        for i in range(steps_per_epoch):
            idx = perm[i * bs:(i + 1) * bs]
            loss = F.mse_loss(model(tx[idx]).squeeze(1), ty_n[idx])
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            common.set_lr_factor(optimizers, common.warmup_cosine(step, total, warmup))
            for opt in optimizers:
                opt.step()
            model.zero_grad(set_to_none=True)
            step += 1
        if diverged:
            break
        if (epoch + 1) % 5 == 0 or epoch + 1 == opts["epochs"]:
            curve.append(dict(epoch=epoch + 1, **{eval_name: rmse_years()}))
    seconds = timer.seconds()
    final = None if diverged else common.finite_or_none(curve[-1][eval_name])
    diverged = diverged or final is None
    return dict(val=final if stage == "tune" else None, test=final if stage == "heldout" else None,
                curve=curve, seconds=seconds, diverged=diverged,
                diag={} if diverged else common.summarize_diag(getattr(matrix, "diag_rows", None) or []))
