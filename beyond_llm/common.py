"""Shared pieces of the beyond_llm tasks: arms, optimizers, schedules, GPU augmentation, I/O."""
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from beyond_llm.optim import VARIANTS as MUON_ARMS
from beyond_llm.optim import MuonVariant

ARMS = ("baseline",) + MUON_ARMS


def set_seed(seed):
    """One seed drives initialization, data order and augmentation."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_matrix_optimizer(arm, params, lr, baseline, baseline_kw=None, muon_kw=None, names=None):
    """The optimizer for the matrix parameters of one arm.

    baseline: 'sgd' (Nesterov) or 'adamw' for arm == 'baseline'; the Muon arms are MuonVariant
    with variant = arm. baseline_kw / muon_kw are the task's fixed settings for that family."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    params = list(params)
    if arm == "baseline":
        kw = dict(baseline_kw or {})
        if baseline == "sgd":
            return torch.optim.SGD(params, lr=lr, nesterov=True, **{"momentum": 0.9, **kw})
        if baseline == "adamw":
            return torch.optim.AdamW(params, lr=lr, **{"betas": (0.9, 0.999), "weight_decay": 0.0, **kw})
        raise ValueError(f"unknown baseline {baseline!r}")
    opt = MuonVariant(params, lr=lr, variant=arm, **(muon_kw or {}))
    if names:
        opt.param_names = {id(p): n for p, n in names.items()}
    opt.diag_rows = []
    return opt


def remember_initial_lr(optimizers):
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]


def set_lr_factor(optimizers, factor):
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * factor


def warmup_cosine(step, total, warmup):
    """Linear warmup to 1 over `warmup` steps, then cosine decay to 0 at `total`."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def warmup_linear(step, total, warmup):
    """Linear warmup over `warmup` steps, then linear decay to 0 at `total`."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def random_crop_flip(images, crop, pad=0, flip=True):
    """Random crop (after optional reflect padding) and horizontal flip, on a GPU batch."""
    if pad:
        images = F.pad(images, (pad,) * 4, mode="reflect")
    n, _, h, w = images.shape
    ys = torch.randint(0, h - crop + 1, (n,), device=images.device)
    xs = torch.randint(0, w - crop + 1, (n,), device=images.device)
    rows = (ys[:, None] + torch.arange(crop, device=images.device)[None, :])  # n x crop
    cols = (xs[:, None] + torch.arange(crop, device=images.device)[None, :])
    out = images[torch.arange(n, device=images.device)[:, None, None, None],
                 torch.arange(images.size(1), device=images.device)[None, :, None, None],
                 rows[:, None, :, None], cols[:, None, None, :]]
    if flip:
        mask = torch.rand(n, device=images.device) < 0.5
        out = torch.where(mask[:, None, None, None], out.flip(-1), out)
    return out


def center_crop(images, crop):
    h, w = images.shape[-2:]
    top, left = (h - crop) // 2, (w - crop) // 2
    return images[..., top:top + crop, left:left + crop]


def normalize(images_uint8, mean, std):
    """uint8 NCHW -> float, normalized with per-channel mean / std given in [0, 1] units."""
    x = images_uint8.float().div_(255)
    m = torch.tensor(mean, device=x.device).view(1, -1, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, -1, 1, 1)
    return (x - m) / s


@torch.no_grad()
def accuracy(model, images, labels, transform, batch_size=500, amp=True):
    """Top-1 accuracy of model on (images, labels); transform maps a uint8 batch to inputs."""
    was_training = model.training
    model.eval()
    correct = 0
    dev = device()
    for i in range(0, len(images), batch_size):
        x = transform(images[i:i + batch_size].to(dev, non_blocking=True))
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            logits = model(x)
        correct += (logits.argmax(1).cpu() == labels[i:i + batch_size].cpu()).sum().item()
    model.train(was_training)
    return correct / len(images)


def finite_or_none(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def finite_tree(obj):
    """obj with every non-finite float replaced by None (JSON with allow_nan=False)."""
    if isinstance(obj, dict):
        return {k: finite_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite_tree(v) for v in obj]
    if isinstance(obj, float):
        return finite_or_none(obj)
    return obj


def summarize_diag(rows):
    """Median kappa and mean alpha per parameter over a run's diag_rows (adaptive / log_kappa)."""
    by_param = {}
    for r in rows:
        by_param.setdefault(r["param"] or str(r["shape"]), []).append(r)
    out = {}
    for name, rs in by_param.items():
        kappas = sorted(r["kappa"] for r in rs)
        alphas = [r["alpha"] for r in rs if r["alpha"] is not None]
        out[name] = dict(shape=rs[0]["shape"], median_kappa=finite_or_none(kappas[len(kappas) // 2]),
                         mean_alpha=finite_or_none(sum(alphas) / len(alphas)) if alphas else None,
                         refreshes=len(rs))
    return out


def write_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, allow_nan=False)
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


class Timer:
    def __init__(self):
        self.start = time.time()

    def seconds(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.time() - self.start


class CpuBatches:
    """Shuffled minibatches of a CPU uint8 image tensor, copied to the GPU by a background thread.

    For datasets too large for GPU memory (ImageNet 64x64 is 15.7 GB). Order comes from
    torch.randperm under the trial's seed."""

    def __init__(self, images, labels, batch_size, drop_last=True, prefetch=4):
        self.images, self.labels, self.batch_size = images, labels, batch_size
        self.drop_last, self.prefetch = drop_last, prefetch

    def __len__(self):
        n = len(self.images)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self):
        import queue
        import threading
        perm = torch.randperm(len(self.images))
        dev = device()
        q = queue.Queue(maxsize=self.prefetch)
        stop = threading.Event()

        def put(item):
            while not stop.is_set():
                try:
                    q.put(item, timeout=1)
                    return
                except queue.Full:
                    pass

        def work():
            try:
                for i in range(len(self)):
                    if stop.is_set():
                        return
                    idx = perm[i * self.batch_size:(i + 1) * self.batch_size]
                    x, y = self.images[idx], self.labels[idx]
                    if dev.type == "cuda":
                        x, y = x.pin_memory(), y.pin_memory()
                    put((x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)))
                put(None)
            except BaseException as err:  # re-raised in the training loop
                put(err)

        threading.Thread(target=work, daemon=True).start()
        try:
            while True:
                item = q.get(timeout=600)
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise RuntimeError("batch loader failed") from item
                yield item
        finally:
            stop.set()  # also on an early break (divergence), so the worker exits
