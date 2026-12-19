"""Task 5: knowledge distillation on CIFAR-100 with the standard CRD / DKD teacher-student pair,
ResNet32x4 -> ResNet8x4 (Tian et al. 2020; Zhao et al. 2022).

Teacher: the public ResNet32x4 checkpoint released with mdistiller
(https://github.com/megvii-research/mdistiller, MIT License, Copyright (c) 2022 MEGVII Research;
the model code below follows its mdistiller/models/cifar/resnet.py so the checkpoint loads). It
was trained on all 50k CIFAR-100 training images; the student never trains on our 5k
validation images, so the teacher having seen them does not leak validation labels.
Loss: 0.1 * cross-entropy + 0.9 * T^2 KL(teacher || student) at T = 4 (mdistiller's KD recipe).
Stage 'control' trains the student with cross-entropy alone, for the KD-vs-CE comparison.

Recipe (all arms): 45k/5k train/validation split (validation for lr selection, the official test
set for held-out seeds), batch 128, 60 epochs (the standard is 240), lr x0.1 at 62.5%, 75% and
87.5% of training (the standard's 150/180/210 of 240), random crop (pad 4) + flip, bf16 autocast.
The student's stem conv, classifier and BatchNorm parameters always use SGD (momentum 0.9,
lr 0.1, weight decay 5e-4 on weights). The other convs are the matrix parameters: SGD-Nesterov with
weight decay 5e-4 for the baseline; MuonVariant for the Muon arms, with weights renormalized
before each step (every one of these convs feeds a BatchNorm).
"""
import os
import tarfile
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from beyond_llm import common

NAME = "distill"
METRIC = "accuracy"
HIGHER_IS_BETTER = True
BASELINE = "sgd"
GRIDS = {
    "baseline": [0.025, 0.05, 0.1, 0.2],
    **{arm: [5e-4, 1e-3, 2e-3, 4e-3] for arm in common.MUON_ARMS},
}
TUNE_SEEDS = [0]
HELDOUT_SEEDS = [1000, 1001, 1002]
DEFAULTS = dict(epochs=60, batch_size=128, aux_lr=0.1, weight_decay=5e-4, temperature=4.0,
                ce_weight=0.1, kd_weight=0.9, max_train=None)
TEACHER_URL = "https://github.com/megvii-research/mdistiller/releases/download/checkpoints/cifar_teachers.tar"
MEAN = (0.5071, 0.4867, 0.4408)
STD = (0.2675, 0.2565, 0.2761)


class BasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + (self.downsample(x) if self.downsample is not None else x))


class CifarResNet(nn.Module):
    """mdistiller's CIFAR ResNet (basic blocks), returning logits only."""

    def __init__(self, depth, filters, num_classes=100):
        super().__init__()
        n = (depth - 2) // 6
        self.inplanes = filters[0]
        self.conv1 = nn.Conv2d(3, filters[0], 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filters[0])
        self.layer1 = self._make_layer(filters[1], n)
        self.layer2 = self._make_layer(filters[2], n, stride=2)
        self.layer3 = self._make_layer(filters[3], n, stride=2)
        self.fc = nn.Linear(filters[3], num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(nn.Conv2d(self.inplanes, planes, 1, stride, bias=False),
                                       nn.BatchNorm2d(planes))
        layers = [BasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        layers += [BasicBlock(planes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


def resnet32x4():
    return CifarResNet(32, [32, 64, 128, 256])


def resnet8x4():
    return CifarResNet(8, [32, 64, 128, 256])


def prepare(data_dir):
    import torchvision
    path = os.path.join(data_dir, "cifar100.pt")
    if not os.path.exists(path):
        out = {}
        for split, train in (("train", True), ("test", False)):
            d = torchvision.datasets.CIFAR100(os.path.join(data_dir, "cifar100_raw"), train=train, download=True)
            out[split] = (torch.tensor(d.data).permute(0, 3, 1, 2).contiguous(), torch.tensor(d.targets))
        torch.save(out, path)
    teacher = os.path.join(data_dir, "resnet32x4_teacher.pth")
    if not os.path.exists(teacher):
        tar_path = os.path.join(data_dir, "cifar_teachers.tar")
        if not os.path.exists(tar_path):
            urllib.request.urlretrieve(TEACHER_URL, tar_path)
        with tarfile.open(tar_path) as tf:
            member = [m for m in tf.getmembers() if "resnet32x4" in m.name and m.name.endswith(".pth")][0]
            with tf.extractfile(member) as src, open(teacher, "wb") as dst:
                dst.write(src.read())
    return path, teacher


def _teacher_numpy_globals():
    """The numpy types the mdistiller teacher checkpoint pickles (in its optimizer state), allowlisted so the
    file loads with weights_only=True: numpy scalars under their legacy numpy.core path (which numpy 2
    moved to numpy._core) and under their own path, np.dtype, and the float64 dtype class (Float64DType)."""
    scalar = (getattr(np, "_core", None) or np.core).multiarray.scalar
    return [scalar, (scalar, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype(np.float64))]


def load_teacher(path):
    with torch.serialization.safe_globals(_teacher_numpy_globals()):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = ckpt.get("model", ckpt)
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model = resnet32x4()
    model.load_state_dict(state)  # strict: the architecture must match the checkpoint
    return model


def setup(args):
    data_path, teacher_path = prepare(args.data_dir)
    data = torch.load(data_path)
    images, labels = data["train"]
    opts = {**DEFAULTS, **args.task_opts}
    n = opts["max_train"] or 45000
    dev = common.device()
    teacher = load_teacher(teacher_path).to(dev).eval()
    if dev.type == "cuda":
        teacher = teacher.to(memory_format=torch.channels_last)
    for p in teacher.parameters():
        p.requires_grad_(False)
    ctx = dict(train=(images[:n], labels[:n]), val=(images[45000:], labels[45000:]), test=data["test"],
               teacher=teacher, opts=opts)
    ctx["teacher_test_accuracy"] = common.accuracy(teacher, *data["test"], _prep)
    assert not teacher.training  # KD targets use the teacher's running BatchNorm statistics
    print(f"teacher test accuracy {ctx['teacher_test_accuracy']:.4f}", flush=True)
    return ctx


def _prep(u8):
    x = common.normalize(u8, MEAN, STD)
    return x.contiguous(memory_format=torch.channels_last) if x.is_cuda else x


def run_trial(ctx, arm, lr, seed, stage):
    common.set_seed(seed)
    dev = common.device()
    opts = ctx["opts"]
    student = resnet8x4().to(dev)
    if dev.type == "cuda":
        student = student.to(memory_format=torch.channels_last)
    stem = student.conv1.weight
    convs = [p for p in student.parameters() if p.ndim == 4 and p is not stem]
    norms = [p for p in student.parameters() if p.ndim == 1]
    wd = opts["weight_decay"]
    aux = torch.optim.SGD([dict(params=[stem, student.fc.weight], weight_decay=wd),
                           dict(params=norms, weight_decay=0.0)],
                          lr=opts["aux_lr"], momentum=0.9)
    names = {p: n for n, p in student.named_parameters()}
    matrix = common.make_matrix_optimizer(
        arm, convs, lr, BASELINE, baseline_kw=dict(weight_decay=wd),
        muon_kw=dict(normalize_weights=True, log_kappa=(arm == "muon"), eigh_dtype=torch.float32),
        names={p: names[p] for p in convs})
    optimizers = [aux, matrix]
    common.remember_initial_lr(optimizers)
    kd = stage != "control"
    ctx["teacher"].eval()
    T = opts["temperature"]
    train_x, train_y = ctx["train"][0].to(dev), ctx["train"][1].to(dev)
    bs = opts["batch_size"]
    steps_per_epoch = len(train_x) // bs
    total = opts["epochs"] * steps_per_epoch
    milestones = [int(f * total) for f in (0.625, 0.75, 0.875)]
    timer = common.Timer()
    step, curve, diverged = 0, [], False
    for epoch in range(opts["epochs"]):
        perm = torch.randperm(len(train_x), device=dev)
        for i in range(steps_per_epoch):
            idx = perm[i * bs:(i + 1) * bs]
            x = common.random_crop_flip(_prep(train_x[idx]), 32, pad=4)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = student(x)
                ce = F.cross_entropy(logits, train_y[idx])
                if kd:
                    with torch.no_grad():
                        t_logits = ctx["teacher"](x)
                    kl = F.kl_div(F.log_softmax(logits.float() / T, 1), F.softmax(t_logits.float() / T, 1),
                                  reduction="batchmean") * T * T
                    loss = opts["ce_weight"] * ce + opts["kd_weight"] * kl
                else:
                    loss = ce
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            common.set_lr_factor(optimizers, 0.1 ** sum(step >= m for m in milestones))
            for opt in optimizers:
                opt.step()
            student.zero_grad(set_to_none=True)
            step += 1
        if diverged:
            break
        if (epoch + 1) % 10 == 0 or epoch + 1 == opts["epochs"]:
            curve.append(dict(epoch=epoch + 1, val=common.accuracy(student, *ctx["val"], _prep)))
    seconds = timer.seconds()
    if diverged:
        return dict(val=None, test=None, curve=curve, seconds=seconds, diverged=True, diag={})
    test = common.accuracy(student, *ctx["test"], _prep) if stage in ("heldout", "control") else None
    return dict(val=curve[-1]["val"], test=test, curve=curve, seconds=seconds, diverged=False,
                diag=common.summarize_diag(getattr(matrix, "diag_rows", None) or []),
                teacher_test_accuracy=ctx["teacher_test_accuracy"])
