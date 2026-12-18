"""Task 1 (main from-scratch task): ImageNet-1k at 64x64 (Chrabaszcz et al. 2017, arXiv:1707.08819).

Data: the public repack benjamin-paine/imagenet-1k-64x64 on Hugging Face (Lanczos-resized, center
crop). ImageNet is for non-commercial research use. 10,000 training images (fixed, seed 0) are
held out for lr selection; the official 50k validation set is the test set.

Model: torchvision ResNet-18 with a CIFAR-style stem for 64 px input: conv3x3(3->32) + BN + ReLU +
conv3x3(32->64, stride 2), no max-pool, so the four stages run at 32, 16, 8 and 4 px.
Recipe (all arms): batch 512, 16 epochs, label smoothing 0.1, random crop (pad 4) + flip,
2 warmup epochs then cosine decay, bf16 autocast. The stem's first conv, all BatchNorm
parameters and the classifier always use SGD-Nesterov (lr 0.4, weight decay 5e-5 on weights).
The other convolutions are the matrix parameters: SGD-Nesterov (weight decay 5e-5) for the
baseline, MuonVariant for the Muon arms with weights renormalized before each step (every one of
these convs feeds a BatchNorm, so its scale does not change the function).
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from beyond_llm import common

NAME = "imagenet64"
METRIC = "accuracy"
HIGHER_IS_BETTER = True
BASELINE = "sgd"
GRIDS = {
    "baseline": [0.2, 0.4, 0.8],
    **{arm: [5e-4, 1e-3, 2e-3] for arm in common.MUON_ARMS},
}
TUNE_SEEDS = [0]
HELDOUT_SEEDS = [1000, 1001]
DEFAULTS = dict(epochs=16, batch_size=512, warmup_epochs=2, aux_lr=0.4, weight_decay=5e-5,
                compile=True, max_train=None)
REPO = "benjamin-paine/imagenet-1k-64x64"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def _decode(path):
    import io

    import pyarrow.parquet as pq
    from PIL import Image
    table = pq.read_table(path)
    images = table.column("image").to_pylist()
    labels = np.asarray(table.column("label").to_pylist(), dtype=np.int16)
    out = np.empty((len(images), 3, 64, 64), dtype=np.uint8)
    for i, im in enumerate(images):
        arr = np.asarray(Image.open(io.BytesIO(im["bytes"])).convert("RGB"))
        assert arr.shape == (64, 64, 3), arr.shape
        out[i] = arr.transpose(2, 0, 1)
    return out, labels


def prepare(data_dir):
    """Download the parquet shards and decode them once into uint8 .npy arrays (N, 3, 64, 64)."""
    from concurrent.futures import ProcessPoolExecutor

    from huggingface_hub import hf_hub_download
    root = os.path.join(data_dir, "imagenet64")
    done = os.path.join(root, "done")
    if os.path.exists(done):
        return root
    os.makedirs(root, exist_ok=True)
    splits = {"train": [f"data/train-0000{i}-of-00005.parquet" for i in range(5)],
              "validation": ["data/validation-00000-of-00001.parquet"]}
    for split, files in splits.items():
        paths = [hf_hub_download(REPO, f, repo_type="dataset", cache_dir=os.path.join(data_dir, "hf"))
                 for f in files]
        # decode two shards at a time straight into a disk-backed array, to keep host RAM low
        import pyarrow.parquet as pq
        sizes = [pq.ParquetFile(p).metadata.num_rows for p in paths]
        xs = np.lib.format.open_memmap(os.path.join(root, f"{split}_x.npy"), mode="w+", dtype=np.uint8,
                                       shape=(sum(sizes), 3, 64, 64))
        ys = np.empty(sum(sizes), dtype=np.int16)
        offsets = np.cumsum([0] + sizes)
        with ProcessPoolExecutor(max_workers=2) as pool:
            for i, (part_x, part_y) in enumerate(pool.map(_decode, paths)):
                xs[offsets[i]:offsets[i + 1]], ys[offsets[i]:offsets[i + 1]] = part_x, part_y
        xs.flush()
        del xs
        np.save(os.path.join(root, f"{split}_y.npy"), ys)
    open(done, "w").close()
    return root


def make_model(num_classes=1000):
    import torchvision
    model = torchvision.models.resnet18(num_classes=num_classes)
    model.conv1 = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32),
                                nn.ReLU(inplace=True), nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False))
    model.maxpool = nn.Identity()
    return model


def setup(args):
    root = prepare(args.data_dir)
    x = np.load(os.path.join(root, "train_x.npy"), mmap_mode="r")  # 15.7 GB; read once below
    y = torch.from_numpy(np.load(os.path.join(root, "train_y.npy")).astype(np.int64))
    hold = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
    val_idx, train_idx = hold[:10000].sort().values, hold[10000:].sort().values
    opts = {**DEFAULTS, **args.task_opts}
    if opts["max_train"]:  # smoke tests only
        train_idx = train_idx[:opts["max_train"]]
    test_x = torch.from_numpy(np.load(os.path.join(root, "validation_x.npy")))
    test_y = torch.from_numpy(np.load(os.path.join(root, "validation_y.npy")).astype(np.int64))
    assert int(y.max()) < 1000 and int(test_y.max()) < 1000 and len(test_y) == 50000
    return dict(train=(torch.from_numpy(x[train_idx.numpy()]), y[train_idx]),
                val=(torch.from_numpy(x[val_idx.numpy()]), y[val_idx]), test=(test_x, test_y), opts=opts)


def run_trial(ctx, arm, lr, seed, stage):
    common.set_seed(seed)
    dev = common.device()
    opts = ctx["opts"]
    model = make_model().to(dev)
    if dev.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    stem_conv = model.conv1[0].weight
    convs = [p for n, p in model.named_parameters() if p.ndim == 4 and p is not stem_conv]
    norms = [p for n, p in model.named_parameters() if p.ndim == 1]
    wd = opts["weight_decay"]
    aux = torch.optim.SGD([dict(params=[stem_conv, model.fc.weight], weight_decay=wd),
                           dict(params=norms, weight_decay=0.0)],
                          lr=opts["aux_lr"], momentum=0.9, nesterov=True)
    names = {p: n for n, p in model.named_parameters()}
    matrix = common.make_matrix_optimizer(
        arm, convs, lr, BASELINE, baseline_kw=dict(weight_decay=wd),
        muon_kw=dict(normalize_weights=True, log_kappa=(arm == "muon"), eigh_dtype=torch.float32),
        names={p: names[p] for p in convs})
    optimizers = [aux, matrix]
    common.remember_initial_lr(optimizers)
    fwd = torch.compile(model) if opts["compile"] and dev.type == "cuda" else model

    def prep(u8):
        x = common.normalize(u8, MEAN, STD)
        return x.contiguous(memory_format=torch.channels_last) if dev.type == "cuda" else x

    batches = common.CpuBatches(*ctx["train"], opts["batch_size"])
    total = opts["epochs"] * len(batches)
    warmup = opts["warmup_epochs"] * len(batches)
    timer = common.Timer()
    curve, step, diverged = [], 0, False
    for epoch in range(opts["epochs"]):
        for xb, yb in batches:
            x = common.random_crop_flip(prep(xb), 64, pad=4)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = F.cross_entropy(fwd(x), yb, label_smoothing=0.1)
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
        curve.append(dict(epoch=epoch + 1, val=common.accuracy(fwd, *ctx["val"], prep)))
        print(f"  epoch {epoch + 1}: val {curve[-1]['val']:.4f} ({timer.seconds():.0f} s)", flush=True)
    seconds = timer.seconds()
    if diverged:
        return dict(val=None, test=None, curve=curve, seconds=seconds, diverged=True, diag={})
    test = common.accuracy(fwd, *ctx["test"], prep) if stage == "heldout" else None
    return dict(val=curve[-1]["val"], test=test, curve=curve, seconds=seconds, diverged=False,
                diag=common.summarize_diag(getattr(matrix, "diag_rows", None) or []))
