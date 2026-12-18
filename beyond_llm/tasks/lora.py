"""Task 3: LoRA fine-tuning of a bigger model, ViT-L/16 (ImageNet-21k, 304M parameters,
timm vit_large_patch16_224.augreg_in21k), on VTAB-1k tasks (Zhai et al. 2019).

Data: the VTAB-1k package used by NOAH and later PEFT papers (Hugging Face XiN0919/VTAB-1k,
vtab-1k.zip): per task, 800 train + 200 val images and the full test set, at 224 x 224, with
train800.txt / val200.txt / train800val200.txt / test.txt listing "path label". No augmentation.
Lr selection trains on train800 and scores val200; held-out seeds train on train800val200 and
report test, the standard VTAB-1k protocol.

LoRA: rank 8, alpha 16 (scale 2), on qkv, proj, fc1 and fc2 of all 24 blocks; A starts
Kaiming-uniform, B at zero; the backbone is frozen. The LoRA A and B matrices are the matrix
parameters (AdamW for the baseline, MuonVariant for the Muon arms; LoRA B of qkv is (3072, 8), so
nothing is split). The new classifier uses AdamW at lr 1e-3 in every arm.
Recipe: batch 64, 50 epochs, 10% warmup then cosine, bf16 autocast, no weight decay.
"""
import math
import os
import zipfile

import numpy as np
import torch
from torch import nn

from beyond_llm import common
from beyond_llm.tasks import vit_common

NAME = "lora"
METRIC = "accuracy"
HIGHER_IS_BETTER = True
BASELINE = "adamw"
GRIDS = {
    "baseline": [2.5e-4, 5e-4, 1e-3, 2e-3],
    **{arm: [1.25e-4, 2.5e-4, 5e-4, 1e-3] for arm in common.MUON_ARMS},
}
TUNE_SEEDS = [0]
HELDOUT_SEEDS = [1000, 1001, 1002]
DEFAULTS = dict(dataset="cifar", model="vit_large_patch16_224.augreg_in21k", rank=8, lora_alpha=16,
                batch_size=64, micro_batch=None, epochs=50, warmup_frac=0.1, crop=None,
                head_lr=1e-3, eval_every=10, eval_batch=256, max_train=None)
REPO = "XiN0919/VTAB-1k"
TARGETS = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")


def _read_list(zf, prefix, name):
    lines = zf.read(f"{prefix}{name}").decode().split("\n")
    return [(ln.rsplit(" ", 1)[0], int(ln.rsplit(" ", 1)[1])) for ln in lines if ln.strip()]


def prepare(data_dir, dataset):
    """Extract one VTAB-1k task from the zip into uint8 tensors (train800, val200, test)."""
    from huggingface_hub import hf_hub_download
    from PIL import Image
    path = os.path.join(data_dir, f"vtab_{dataset}.pt")
    if os.path.exists(path):
        return path
    zpath = hf_hub_download(REPO, "vtab-1k.zip", repo_type="dataset", cache_dir=os.path.join(data_dir, "hf"))
    with zipfile.ZipFile(zpath) as zf:
        lists = [n for n in zf.namelist() if n.endswith(f"{dataset}/train800.txt")]
        if len(lists) != 1:
            raise FileNotFoundError(f"VTAB task {dataset!r} not found (matches: {lists})")
        prefix = lists[0][:-len("train800.txt")]
        out = {}
        for split, name in (("train", "train800.txt"), ("val", "val200.txt"), ("test", "test.txt")):
            rows = _read_list(zf, prefix, name)
            xs = [np.asarray(Image.open(zf.open(prefix + p)).convert("RGB").resize((224, 224), Image.BICUBIC))
                  .transpose(2, 0, 1) for p, _ in rows]
            out[split] = (torch.from_numpy(np.stack(xs)), torch.tensor([y for _, y in rows]))
    torch.save(out, path)
    return path


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.to(x.dtype).T @ self.lora_B.to(x.dtype).T) * self.scale


def add_lora(model, rank, alpha):
    for p in model.parameters():
        p.requires_grad_(False)
    for block in model.blocks:
        for target in TARGETS:
            parent_name, attr = target.split(".")
            parent = getattr(block, parent_name)
            setattr(parent, attr, LoRALinear(getattr(parent, attr), rank, alpha))
    for p in model.head.parameters():
        p.requires_grad_(True)
    return model


def setup(args):
    opts = {**DEFAULTS, **args.task_opts}
    data = torch.load(prepare(args.data_dir, opts["dataset"]))
    train, val, test = data["train"], data["val"], data["test"]
    full = (torch.cat([train[0], val[0]]), torch.cat([train[1], val[1]]))
    if opts["max_train"]:  # smoke tests only
        train, full = (tuple(t[:opts["max_train"]] for t in s) for s in (train, full))
        test = tuple(t[:opts["max_train"]] for t in test)
    classes = int(max(full[1].max(), test[1].max())) + 1
    return dict(tune=(train, val), heldout=(full, test), classes=classes, opts=opts)


def run_trial(ctx, arm, lr, seed, stage):
    common.set_seed(seed)
    opts = ctx["opts"]
    model = vit_common.load_timm(opts["model"], ctx["classes"])
    model = add_lora(model, opts["rank"], opts["lora_alpha"]).to(common.device())
    loras = {n: p for n, p in model.named_parameters() if "lora_" in n}
    head = [p for p in model.head.parameters()]
    train, evaluate = ctx[stage]
    data = dict(train=train, eval=evaluate, eval_name="val" if stage == "tune" else "test")
    return vit_common.train_and_eval(
        model, list(loras.values()), [dict(params=head, lr=opts["head_lr"])], arm, lr, seed, data,
        opts, muon_kw=dict(log_kappa=(arm == "muon")), names={p: n for n, p in loras.items()})
