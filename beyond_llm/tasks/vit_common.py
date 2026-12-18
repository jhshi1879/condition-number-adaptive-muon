"""Data and training loop shared by the ViT fine-tuning tasks (finetune.py, lora.py)."""
import io
import os

import numpy as np
import torch
import torch.nn.functional as F

from beyond_llm import common

MEAN = STD = (0.5, 0.5, 0.5)  # timm augreg ViTs


def _square(img, size):
    """Shorter side to `size` (bicubic), then center crop to size x size; uint8 (3, size, size)."""
    from PIL import Image
    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(img.crop((left, top, left + size, top + size))).transpose(2, 0, 1)


def hf_parquet_split(repo, split, label_column, size, cache_dir):
    """All rows of one split of a Hugging Face parquet image dataset, as uint8 tensors."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset")
                   if f.startswith(f"data/{split}-") and f.endswith(".parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files for split {split!r} in {repo}")
    xs, ys = [], []
    for f in files:
        table = pq.read_table(hf_hub_download(repo, f, repo_type="dataset", cache_dir=cache_dir))
        for im, y in zip(table.column("image").to_pylist(), table.column(label_column).to_pylist()):
            xs.append(_square(Image.open(io.BytesIO(im["bytes"])), size))
            ys.append(y)
    return torch.from_numpy(np.stack(xs)), torch.tensor(ys, dtype=torch.int64)


def holdout(x, y, fraction, seed=0):
    """Split (x, y) into (train, val) with a fixed random `fraction` held out."""
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    k = int(round(fraction * len(x)))
    val, train = perm[:k].sort().values, perm[k:].sort().values
    return (x[train], y[train]), (x[val], y[val])


def train_and_eval(model, matrix_params, aux_groups, arm, lr, seed, data, opts, baseline_kw=None,
                   muon_kw=None, names=None):
    """Fine-tune `model` and return a trial record.

    data: dict(train=(x, y), eval=(x, y), eval_name='val'|'test'), uint8 images on the CPU.
    aux_groups: AdamW parameter groups (fixed lrs) for everything that is not a matrix parameter.
    opts: batch_size, micro_batch, epochs, warmup_frac, crop (None = no augmentation), eval_every,
    eval_batch."""
    dev = common.device()
    matrix = common.make_matrix_optimizer(arm, matrix_params, lr, "adamw", baseline_kw=baseline_kw,
                                          muon_kw=muon_kw, names=names)
    aux = torch.optim.AdamW(aux_groups, betas=(0.9, 0.999), weight_decay=0.0)
    optimizers = [aux, matrix]
    common.remember_initial_lr(optimizers)
    crop = opts.get("crop")

    def train_view(u8):
        x = common.normalize(u8, MEAN, STD)
        return common.random_crop_flip(x, crop) if crop else x

    def eval_view(u8):
        x = common.normalize(u8, MEAN, STD)
        return common.center_crop(x, crop) if crop else x

    bs, micro = opts["batch_size"], opts.get("micro_batch") or opts["batch_size"]
    batches = common.CpuBatches(*data["train"], bs)
    total = opts["epochs"] * len(batches)
    warmup = max(1, int(opts["warmup_frac"] * total))
    timer = common.Timer()
    step, curve, diverged = 0, [], False
    model.train()
    for epoch in range(opts["epochs"]):
        for xb, yb in batches:
            x = train_view(xb)
            for xs, ys in zip(x.split(micro), yb.split(micro)):
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    loss = F.cross_entropy(model(xs), ys) * (len(ys) / len(yb))
                if not torch.isfinite(loss):
                    diverged = True
                    break
                loss.backward()
            if diverged:
                break
            common.set_lr_factor(optimizers, common.warmup_cosine(step, total, warmup))
            for opt in optimizers:
                opt.step()
            model.zero_grad(set_to_none=True)
            step += 1
        if diverged:
            break
        if (epoch + 1) % opts.get("eval_every", opts["epochs"]) == 0 or epoch + 1 == opts["epochs"]:
            curve.append(dict(epoch=epoch + 1, **{data["eval_name"]: common.accuracy(
                model, *data["eval"], eval_view, batch_size=opts.get("eval_batch", 256))}))
    seconds = timer.seconds()
    if diverged:
        return dict(val=None, test=None, curve=curve, seconds=seconds, diverged=True, diag={})
    final = curve[-1][data["eval_name"]]
    return dict(val=final if data["eval_name"] == "val" else None,
                test=final if data["eval_name"] == "test" else None,
                curve=curve, seconds=seconds, diverged=False,
                diag=common.summarize_diag(getattr(matrix, "diag_rows", None) or []))


def load_timm(name, num_classes):
    import timm
    return timm.create_model(name, pretrained=True, num_classes=num_classes)
