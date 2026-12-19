"""CPU smoke tests for the beyond_llm tasks and sweep driver on tiny random data (no downloads)."""
import importlib
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

from tests.test_adaptive_diag import ROOT

sys.path.insert(0, str(ROOT))
from beyond_llm import common, sweep  # noqa: E402
from beyond_llm.tasks import vit_common  # noqa: E402

ARMS = common.ARMS


def images(n, size, classes):
    return torch.randint(0, 256, (n, 3, size, size), dtype=torch.uint8), torch.randint(0, classes, (n,))


def check_record(test, rec, stage):
    test.assertFalse(rec["diverged"], rec)
    key = "val" if stage == "tune" else "test"
    test.assertIsNotNone(rec[key])
    test.assertGreater(rec["seconds"], 0)


class TaskSmokeTests(unittest.TestCase):
    def test_cifar10_train_loss_is_finite_where_fp16_overflows_and_catches_nan(self):
        task = importlib.import_module("beyond_llm.tasks.cifar10")
        g = torch.Generator().manual_seed(0)
        out = (torch.randn(2000, 10, generator=g) * 3).clamp(-6, 6).half()
        y = torch.randint(0, 10, (2000,), generator=g)
        fp16 = torch.nn.functional.cross_entropy(out, y, label_smoothing=0.2, reduction="sum")
        self.assertFalse(torch.isfinite(fp16))  # the failure seen on the pods
        self.assertTrue(torch.isfinite(task.train_loss(out, y)))
        out[0, 0] = float("nan")
        self.assertFalse(torch.isfinite(task.train_loss(out, y)))  # real divergence is still detected

    def test_cifar10_all_arms(self):
        task = importlib.import_module("beyond_llm.tasks.cifar10")
        ctx = dict(train=images(64, 32, 10), val=images(32, 32, 10), test=images(32, 32, 10),
                   opts=dict(task.DEFAULTS, epochs=1, batch_size=32))
        for arm in ARMS:
            check_record(self, task.run_trial(ctx, arm, task.GRIDS[arm][2], 0, "tune"), "tune")
        rec = task.run_trial(ctx, "muon", 0.24, 0, "heldout")
        check_record(self, rec, "heldout")
        self.assertTrue(rec["diag"])  # muon logs kappa

    def test_imagenet64_all_arms(self):
        task = importlib.import_module("beyond_llm.tasks.imagenet64")
        ctx = dict(train=images(32, 64, 1000), val=images(16, 64, 1000), test=images(16, 64, 1000),
                   opts=dict(task.DEFAULTS, epochs=1, batch_size=16, warmup_epochs=1, compile=False))
        for arm in ARMS:
            check_record(self, task.run_trial(ctx, arm, task.GRIDS[arm][1], 0, "tune"), "tune")
        rec = task.run_trial(ctx, "adaptive", 1e-3, 0, "heldout")
        check_record(self, rec, "heldout")
        self.assertTrue(all(v["mean_alpha"] is not None for v in rec["diag"].values()))

    def test_distill_kd_and_control(self):
        task = importlib.import_module("beyond_llm.tasks.distill")
        teacher = task.resnet32x4().eval()
        ctx = dict(train=images(32, 32, 100), val=images(16, 32, 100), test=images(16, 32, 100),
                   teacher=teacher, teacher_test_accuracy=0.0,
                   opts=dict(task.DEFAULTS, epochs=1, batch_size=16))
        for arm in ARMS:
            check_record(self, task.run_trial(ctx, arm, task.GRIDS[arm][1], 0, "tune"), "tune")
        check_record(self, task.run_trial(ctx, "muon", 1e-3, 0, "control"), "control")

    def test_teacher_state_dict_keys_match_mdistiller_names(self):
        task = importlib.import_module("beyond_llm.tasks.distill")
        keys = set(task.resnet32x4().state_dict())
        for k in ("conv1.weight", "bn1.running_mean", "layer1.0.conv1.weight", "layer1.0.downsample.0.weight",
                  "layer3.4.bn2.weight", "fc.weight", "fc.bias"):
            self.assertIn(k, keys)
        self.assertEqual(sum(p.numel() for p in task.resnet32x4().parameters()), 7433860)
        self.assertEqual(sum(p.numel() for p in task.resnet8x4().parameters()), 1233540)  # equal to mdistiller (checked against its resnet.py)

    def test_load_teacher_accepts_numpy_scalars_like_the_mdistiller_checkpoint(self):
        task = importlib.import_module("beyond_llm.tasks.distill")
        model = task.resnet32x4()
        state = {"module." + k: v for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.pth")
            # Zip format: recent torch refuses legacy-format files under weights_only. The real (legacy) file was
            # checked on the pods (torch 2.8, numpy 2.1): it loads and reports accuracy 79.42.
            torch.save({"epoch": 240, "model": state, "accuracy": torch.tensor(79.42),
                        "optimizer": {"state": {0: {"step": np.float64(1.0)}}}}, path)
            loaded = task.load_teacher(path).state_dict()
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(loaded[k], v))
        state.pop("module.fc.bias")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.pth")
            torch.save({"model": state}, path)
            with self.assertRaises(RuntimeError):  # strict: a missing key is an error
                task.load_teacher(path)

    def test_regression_all_arms(self):
        task = importlib.import_module("beyond_llm.tasks.regression")
        x, y = torch.randn(512, 90), torch.randn(512) * 10 + 2000
        ctx = dict(tune=((x[:384], y[:384]), (x[384:], y[384:])), heldout=((x[:384], y[:384]), (x[384:], y[384:])),
                   opts=dict(task.DEFAULTS, epochs=1, batch_size=64))
        for arm in ARMS:
            rec = task.run_trial(ctx, arm, task.GRIDS[arm][2], 0, "tune")
            check_record(self, rec, "tune")
            self.assertLess(rec["val"], 1000)  # in years, de-standardized

    def _vit_ctx(self, task, n_classes):
        tr, ev = images(8, 32, n_classes), images(8, 32, n_classes)
        return dict(tune=(tr, ev), heldout=(tr, ev), classes=n_classes,
                    opts=dict(task.DEFAULTS, model="vit_tiny_patch16_224", epochs=1, batch_size=4,
                              micro_batch=2, eval_every=1, crop=None if task.NAME == "lora" else 32,
                              dataset="cub" if task.NAME == "finetune" else "cifar"))

    def test_finetune_and_lora_all_arms(self):
        import timm

        def tiny(name, num_classes):
            return timm.create_model(name, pretrained=False, num_classes=num_classes, img_size=32)

        with mock.patch.object(vit_common, "load_timm", tiny):
            for name in ("finetune", "lora"):
                task = importlib.import_module(f"beyond_llm.tasks.{name}")
                ctx = self._vit_ctx(task, 200)
                for arm in ARMS:
                    check_record(self, task.run_trial(ctx, arm, task.GRIDS[arm][1], 0, "tune"), "tune")
                check_record(self, task.run_trial(ctx, "normuon", task.GRIDS["normuon"][1], 0, "heldout"), "heldout")

    def test_lora_freezes_backbone_and_starts_at_base_model(self):
        import timm
        task = importlib.import_module("beyond_llm.tasks.lora")
        torch.manual_seed(0)
        base = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=5, img_size=32).eval()
        x = torch.randn(2, 3, 32, 32)
        before = base(x)
        lora = task.add_lora(base, 4, 8).eval()
        torch.testing.assert_close(lora(x), before)  # B = 0
        trainable = {n for n, p in lora.named_parameters() if p.requires_grad}
        self.assertTrue(all("lora_" in n or n.startswith("head.") for n in trainable))
        self.assertEqual(sum("lora_A" in n for n in trainable), 4 * len(lora.blocks))


class SweepTests(unittest.TestCase):
    def test_grid_extends_at_edge_and_resumes(self):
        calls = []
        task = types.SimpleNamespace(
            NAME="fake", METRIC="accuracy", HIGHER_IS_BETTER=True, GRIDS={a: [1.0, 2.0, 4.0] for a in ARMS},
            TUNE_SEEDS=[0], HELDOUT_SEEDS=[10, 11], DEFAULTS={},
            run_trial=lambda ctx, arm, lr, seed, stage: (calls.append((stage, lr, seed)) or
                                                         dict(val=-abs(lr - 16.0), test=0.5, curve=[],
                                                              seconds=1.0, diverged=False, diag={})))
        with tempfile.TemporaryDirectory() as out:
            args = types.SimpleNamespace(out=out, max_extensions=2)
            ctx = dict(opts={})
            best = sweep.tune_arm(task, ctx, args, "fake", "muon")
            self.assertEqual(best, 16.0)  # 4 -> 8 -> 16, two extensions
            self.assertEqual(sorted(lr for _, lr, _ in calls), [1.0, 2.0, 4.0, 8.0, 16.0])
            n = len(calls)
            sweep.tune_arm(task, ctx, args, "fake", "muon")
            self.assertEqual(len(calls), n)  # resumed from the trial files
            self.assertTrue(os.path.exists(sweep.trial_path(out, "fake", "tune", "muon", 16.0, 0)))

    def test_diverged_trials_rank_last(self):
        task = types.SimpleNamespace(HIGHER_IS_BETTER=False)
        self.assertLess(sweep.score(task, None), sweep.score(task, 1e9))
        self.assertGreater(sweep.score(task, 8.0), sweep.score(task, 9.0))

    def test_parse_opt(self):
        self.assertEqual(sweep.parse_opt("epochs=3"), ("epochs", 3))
        self.assertEqual(sweep.parse_opt("lr=1e-3"), ("lr", 1e-3))
        self.assertEqual(sweep.parse_opt("dataset=cub"), ("dataset", "cub"))
        self.assertEqual(sweep.parse_opt("compile=false"), ("compile", False))


if __name__ == "__main__":
    unittest.main()


class AnalyzeTests(unittest.TestCase):
    def test_summary_report_and_figures(self):
        from beyond_llm import analyze
        with tempfile.TemporaryDirectory() as out:
            for arm, base in (("muon", 9.0), ("interp", 8.9), ("baseline", 9.2)):
                for lr in (1e-3, 2e-3):
                    common.write_json(sweep.trial_path(out, "regression", "tune", arm, lr, 0),
                                      dict(task="regression", stage="tune", arm=arm, lr=lr, seed=0, val=base + lr,
                                           diverged=False, seconds=1.0, diag={}))
                for i, seed in enumerate((1000, 1001, 1002)):
                    common.write_json(sweep.trial_path(out, "regression", "heldout", arm, 1e-3, seed),
                                      dict(task="regression", stage="heldout", arm=arm, lr=1e-3, seed=seed,
                                           test=base + 0.01 * i, diverged=False, seconds=2.0, diag={}))
            analyze.main(["--out", out])
            s = common.read_json(os.path.join(out, "summary.json"))["regression"]
            g = s["vs_muon"]["interp"]
            self.assertAlmostEqual(g["mean"], 0.1)  # lower RMSE is a positive gain
            self.assertAlmostEqual(s["vs_muon"]["baseline"]["mean"], -0.2)
            self.assertTrue(os.path.exists(os.path.join(out, "figures", "forest.png")))
            self.assertIn("interp", open(os.path.join(out, "report.md")).read())


class ReviewFixTests(unittest.TestCase):
    def test_finite_tree_cleans_nested_nan(self):
        self.assertEqual(common.finite_tree(dict(a=[1.0, float("nan")], b=dict(c=float("inf")), d="x")),
                         dict(a=[1.0, None], b=dict(c=None), d="x"))

    def test_cpu_batches_reraises_worker_errors_and_stops_on_break(self):
        x, y = torch.zeros(10, 3, 2, 2, dtype=torch.uint8), torch.zeros(10, dtype=torch.long)
        batches = common.CpuBatches(x, y, 4)
        self.assertEqual(sum(1 for _ in batches), 2)
        for _ in batches:
            break  # must not hang
        bad = common.CpuBatches(x, y[:3], 4)  # labels too short: indexing fails in the worker
        with self.assertRaises(RuntimeError):
            list(bad)

    def test_adaptive_skips_zero_gradient_refresh(self):
        from beyond_llm.optim import MuonVariant
        p = torch.nn.Parameter(torch.randn(4, 16))
        opt = MuonVariant([p], lr=0.1, variant="adaptive", kappa_every=25)
        opt.diag_rows = []
        p.grad = torch.zeros(4, 16)
        before = p.detach().clone()
        opt.step()
        torch.testing.assert_close(p.detach(), before)
        self.assertEqual(opt.diag_rows, [])
        p.grad = torch.randn(4, 16)
        opt.step()  # first non-zero gradient computes alpha even though step 2 is not a refresh step
        self.assertEqual(len(opt.diag_rows), 1)

    def test_accuracy_keeps_eval_mode(self):
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 3)).eval()
        common.accuracy(model, *images(4, 2, 3), lambda u: u.float())
        self.assertFalse(model.training)

    def test_verdict_rule(self):
        from beyond_llm import analyze
        self.assertEqual(analyze.verdict(dict(lower=0.1, upper=0.3)), "win")
        self.assertEqual(analyze.verdict(dict(lower=-0.1, upper=0.3)), "tie")
        self.assertEqual(analyze.verdict(dict(lower=-0.3, upper=-0.1)), "loss")
        self.assertEqual(analyze.verdict(dict(diverged=True)), "loss (diverged)")

    def test_heldout_without_tuned_lr_is_an_error(self):
        with tempfile.TemporaryDirectory() as out, mock.patch.object(
                importlib.import_module("beyond_llm.tasks.regression"), "setup",
                lambda args: dict(opts=dict(importlib.import_module("beyond_llm.tasks.regression").DEFAULTS))):
            with self.assertRaises(SystemExit):
                sweep.main(["--task", "regression", "--out", out, "--stages", "heldout", "--data-dir", out])
