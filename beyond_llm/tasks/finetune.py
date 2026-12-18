"""Task 2: full fine-tuning of ViT-B/16 (ImageNet-21k, timm vit_base_patch16_224.augreg_in21k)
on FGVC datasets: CUB-200-2011 (200 species) and FGVC-Aircraft (100 variants).

Data: Hugging Face parquet copies Donghyun99/CUB-200-2011 and Donghyun99/FGVC-Aircraft, images
resized (shorter side 256, center crop 256). Training: random 224 crop + flip; evaluation: center
crop. Lr selection: CUB trains on 90% of train and scores the held-out 10% (fixed, seed 0);
Aircraft trains on train and scores val. Held-out seeds: CUB trains on all of train, Aircraft on
train+val, and both report the official test set.

Recipe (all arms): batch 64, 20 epochs, 10% warmup then cosine, bf16 autocast, no weight decay.
Matrix parameters: every attention qkv / proj and MLP fc1 / fc2 weight of the 12 blocks
(qkv split into q, k, v for the Muon arms, as train_gpt2.py does). The adaptive arm
re-weights with a float32 eigensolve here (the 4090 has slow float64; tests/test_beyond_llm.py checks
float32 against float64); its condition numbers still come from float64. The new classifier uses
AdamW at lr 1e-3 and all other pretrained parameters (patch embedding, position embedding, class
token, norms, biases) AdamW at lr 3e-5 in every arm; only the matrix lr is tuned.
"""
import os

import torch

from beyond_llm import common
from beyond_llm.tasks import vit_common

NAME = "finetune"
METRIC = "accuracy"
HIGHER_IS_BETTER = True
BASELINE = "adamw"
GRIDS = {
    "baseline": [1.25e-5, 2.5e-5, 5e-5, 1e-4],
    **{arm: [5e-6, 1e-5, 2e-5, 4e-5] for arm in common.MUON_ARMS},
}
TUNE_SEEDS = [0]
HELDOUT_SEEDS = [1000, 1001, 1002]
DEFAULTS = dict(dataset="cub", model="vit_base_patch16_224.augreg_in21k", batch_size=64,
                micro_batch=None, epochs=20, warmup_frac=0.1, crop=224, aux_lr=3e-5, head_lr=1e-3,
                eval_every=5, max_train=None)
DATASETS = {
    "cub": dict(repo="Donghyun99/CUB-200-2011", label="label", classes=200),
    "aircraft": dict(repo="Donghyun99/FGVC-Aircraft", label="variation", classes=100),
}
MATRIX_SUFFIXES = ("attn.qkv.weight", "attn.proj.weight", "mlp.fc1.weight", "mlp.fc2.weight")


def prepare(data_dir, dataset):
    path = os.path.join(data_dir, f"fgvc_{dataset}.pt")
    if os.path.exists(path):
        return path
    spec = DATASETS[dataset]
    cache = os.path.join(data_dir, "hf")
    out = {}
    for split in ("train", "val", "test") if dataset == "aircraft" else ("train", "test"):
        out[split] = vit_common.hf_parquet_split(spec["repo"], split, spec["label"], 256, cache)
    torch.save(out, path)
    return path


def setup(args):
    opts = {**DEFAULTS, **args.task_opts}
    data = torch.load(prepare(args.data_dir, opts["dataset"]))
    if opts["dataset"] == "aircraft":
        tune_train, tune_val = data["train"], data["val"]
        full = (torch.cat([data["train"][0], data["val"][0]]), torch.cat([data["train"][1], data["val"][1]]))
    else:
        tune_train, tune_val = vit_common.holdout(*data["train"], 0.1)
        full = data["train"]
    if opts["max_train"]:  # smoke tests only
        tune_train = tuple(t[:opts["max_train"]] for t in tune_train)
        full = tuple(t[:opts["max_train"]] for t in full)
    return dict(tune=(tune_train, tune_val), heldout=(full, data["test"]), opts=opts)


def run_trial(ctx, arm, lr, seed, stage):
    common.set_seed(seed)
    opts = ctx["opts"]
    model = vit_common.load_timm(opts["model"], DATASETS[opts["dataset"]]["classes"]).to(common.device())
    matrices = {n: p for n, p in model.named_parameters() if n.endswith(MATRIX_SUFFIXES)}
    head = [p for n, p in model.named_parameters() if n.startswith("head.")]
    ids = {id(p) for p in list(matrices.values()) + head}
    rest = [p for p in model.parameters() if id(p) not in ids]
    train, evaluate = ctx[stage]
    data = dict(train=train, eval=evaluate, eval_name="val" if stage == "tune" else "test")
    return vit_common.train_and_eval(
        model, list(matrices.values()), [dict(params=head, lr=opts["head_lr"]),
                                         dict(params=rest, lr=opts["aux_lr"])],
        arm, lr, seed, data, opts, muon_kw=dict(split_qkv=True, log_kappa=(arm == "muon"),
                                                eigh_dtype=torch.float32),
        names={p: n for n, p in matrices.items()})
