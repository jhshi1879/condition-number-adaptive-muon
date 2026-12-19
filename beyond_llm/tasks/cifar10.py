"""Task 1b (sanity check): CIFAR-10 from scratch with the airbench94 network and recipe.

Network, data pipeline and the fixed SGD settings of the non-filter parameters follow
airbench94_muon.py from https://github.com/KellerJordan/cifar10-airbench (MIT License,
Copyright (c) 2024 Keller Jordan). Changes: 45k/5k train/validation split, no test-time
augmentation, the filter optimizer is the arm under test, no torch.compile.
The SGD baseline on the filters uses airbench's momentum 0.85 and coupled weight decay 1.0, which
with the summed loss over a 2,000-image batch equals 5e-4 per image-averaged step (the usual CIFAR
value); its lr grid is centred on airbench94's SGD filter lr (~1.5e-3).
Muon arms use the airbench Muon settings (momentum 0.6, 3 Newton-Schulz steps, no sqrt(max)
scale, weights renormalized before each step); the baseline is SGD-Nesterov on the filters.
"""
import math
import os

import torch
import torch.nn.functional as F
from torch import nn

from beyond_llm import common

NAME = "cifar10"
METRIC = "accuracy"
HIGHER_IS_BETTER = True
BASELINE = "sgd"
GRIDS = {
    "baseline": [2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3],
    **{arm: [0.06, 0.12, 0.24, 0.48, 0.96] for arm in common.MUON_ARMS},
}
TUNE_SEEDS = [0, 1]
HELDOUT_SEEDS = [1000, 1001, 1002, 1003, 1004]
DEFAULTS = dict(epochs=8, batch_size=2000)

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def prepare(data_dir):
    import torchvision
    path = os.path.join(data_dir, "cifar10.pt")
    if os.path.exists(path):
        return path
    out = {}
    for split, train in (("train", True), ("test", False)):
        d = torchvision.datasets.CIFAR10(os.path.join(data_dir, "cifar10_raw"), train=train, download=True)
        out[split] = (torch.tensor(d.data).permute(0, 3, 1, 2).contiguous(), torch.tensor(d.targets))
    torch.save(out, path)
    return path


class BatchNorm(nn.BatchNorm2d):
    def __init__(self, num_features, momentum=0.6, eps=1e-12):
        super().__init__(num_features, eps=eps, momentum=1 - momentum)
        self.weight.requires_grad = False


class Conv(nn.Conv2d):
    def __init__(self, cin, cout):
        super().__init__(cin, cout, kernel_size=3, padding="same", bias=False)

    def reset_parameters(self):
        super().reset_parameters()
        w = self.weight.data
        torch.nn.init.dirac_(w[:w.size(1)])


class ConvGroup(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1, self.pool, self.norm1 = Conv(cin, cout), nn.MaxPool2d(2), BatchNorm(cout)
        self.conv2, self.norm2, self.activ = Conv(cout, cout), BatchNorm(cout), nn.GELU()

    def forward(self, x):
        x = self.activ(self.norm1(self.pool(self.conv1(x))))
        return self.activ(self.norm2(self.conv2(x)))


class CifarNet(nn.Module):
    def __init__(self, widths=(64, 256, 256), num_classes=10):
        super().__init__()
        whiten_width = 2 * 3 * 2 ** 2
        self.whiten = nn.Conv2d(3, whiten_width, 2, padding=0, bias=True)
        self.whiten.weight.requires_grad = False
        self.layers = nn.Sequential(nn.GELU(), ConvGroup(whiten_width, widths[0]),
                                    ConvGroup(widths[0], widths[1]), ConvGroup(widths[1], widths[2]),
                                    nn.MaxPool2d(3))
        self.head = nn.Linear(widths[2], num_classes, bias=False)
        w = self.head.weight.data
        w *= 1 / w.std()

    def init_whiten(self, images, eps=5e-4):
        c, (h, w) = images.shape[1], self.whiten.weight.shape[2:]
        patches = images.unfold(2, h, 1).unfold(3, w, 1).transpose(1, 3).reshape(-1, c, h, w).float()
        flat = patches.view(len(patches), -1)
        cov = (flat.T @ flat) / len(flat)
        evals, evecs = torch.linalg.eigh(cov, UPLO="U")
        scaled = evecs.T.reshape(-1, c, h, w) / torch.sqrt(evals.view(-1, 1, 1, 1) + eps)
        self.whiten.weight.data[:] = torch.cat((scaled, -scaled)).to(self.whiten.weight.dtype)

    def forward(self, x, whiten_bias_grad=True):
        b = self.whiten.bias
        x = F.conv2d(x, self.whiten.weight, b if whiten_bias_grad else b.detach())
        x = self.layers(x)
        x = x.view(len(x), -1)
        return self.head(x) / x.size(-1)


def setup(args):
    data = torch.load(prepare(args.data_dir))
    images, labels = data["train"]
    return dict(train=(images[:45000], labels[:45000]), val=(images[45000:], labels[45000:]),
                test=data["test"], opts={**DEFAULTS, **args.task_opts})


def train_loss(out, labels):
    """Summed label-smoothed cross-entropy, computed in fp32. In fp16 the label-smoothing term (a sum of
    log-probabilities over batch x classes) overflows to inf with finite, small logits, which ended every
    8-epoch run as "diverged". Non-finite logits still give a non-finite loss."""
    return F.cross_entropy(out.float(), labels, label_smoothing=0.2, reduction="sum")


def run_trial(ctx, arm, lr, seed, stage):
    common.set_seed(seed)
    dev = common.device()
    opts = ctx["opts"]
    bs, epochs = opts["batch_size"], opts["epochs"]
    half = torch.float16 if dev.type == "cuda" else torch.float32
    model = CifarNet().to(dev)
    for m in model.modules():
        if not isinstance(m, BatchNorm):
            m.to(half)
    if dev.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    def prep(u8):
        return common.normalize(u8, MEAN, STD).to(half)

    train_x = prep(ctx["train"][0].to(dev))
    train_y = ctx["train"][1].to(dev)
    model.init_whiten(train_x[:5000])
    steps_per_epoch = len(train_x) // bs
    total = epochs * steps_per_epoch
    whiten_steps = 3 * steps_per_epoch
    wd = 2e-6 * bs
    bias_lr, head_lr = 0.053, 0.67
    filters = [p for p in model.parameters() if p.ndim == 4 and p.requires_grad]
    norm_biases = [p for n, p in model.named_parameters() if "norm" in n and p.requires_grad]
    aux = torch.optim.SGD([dict(params=[model.whiten.bias], lr=bias_lr, weight_decay=wd / bias_lr),
                           dict(params=norm_biases, lr=bias_lr, weight_decay=wd / bias_lr),
                           dict(params=[model.head.weight], lr=head_lr, weight_decay=wd / head_lr)],
                          momentum=0.85, nesterov=True)
    names = {p: n for n, p in model.named_parameters()}
    matrix = common.make_matrix_optimizer(
        arm, filters, lr, BASELINE, baseline_kw=dict(momentum=0.85, weight_decay=1.0),
        muon_kw=dict(momentum=0.6, ns_steps=3, scale="none", normalize_weights=True,
                     log_kappa=(arm == "muon"), eigh_dtype=torch.float32),
        names={p: names[p] for p in filters})
    optimizers = [aux, matrix]
    common.remember_initial_lr(optimizers)

    timer = common.Timer()
    curve, step, diverged = [], 0, False
    for epoch in range(epochs):
        perm = torch.randperm(len(train_x), device=dev)
        for i in range(steps_per_epoch):
            idx = perm[i * bs:(i + 1) * bs]
            x = common.random_crop_flip(train_x[idx], 32, pad=2)
            out = model(x, whiten_bias_grad=step < whiten_steps)
            loss = train_loss(out, train_y[idx])
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            aux.param_groups[0]["lr"] = aux.param_groups[0]["initial_lr"] * max(0.0, 1 - step / whiten_steps)
            for group in aux.param_groups[1:] + matrix.param_groups:
                group["lr"] = group["initial_lr"] * (1 - step / total)
            for opt in optimizers:
                opt.step()
            model.zero_grad(set_to_none=True)
            step += 1
        if diverged:
            break
        curve.append(dict(epoch=epoch + 1, val=common.accuracy(model, *ctx["val"], prep, amp=False)))
    seconds = timer.seconds()
    if diverged:
        return dict(val=None, test=None, curve=curve, seconds=seconds, diverged=True, diag={})
    test = common.accuracy(model, *ctx["test"], prep, amp=False) if stage == "heldout" else None
    return dict(val=curve[-1]["val"], test=test, curve=curve, seconds=seconds, diverged=False,
                diag=common.summarize_diag(getattr(matrix, "diag_rows", None) or []))
