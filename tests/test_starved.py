import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pilot"))
sys.path.insert(0, str(ROOT / "starved"))
sys.path.insert(0, str(ROOT / "tests"))
import run_starved  # noqa: E402
import spectral_muon  # noqa: E402
from spectral_muon import SpectralMuon, spectral_update  # noqa: E402
from test_pilot import load_from_train_gpt2  # noqa: E402


def reference_muon_ns():
    """train_gpt2.py's Muon with its own Newton-Schulz backend."""
    namespace = load_from_train_gpt2({"zeropower_via_newtonschulz5", "Muon"})
    namespace["zeropower_backends"] = dict(newtonschulz5=namespace["zeropower_via_newtonschulz5"])
    return namespace["Muon"]


class MuonScaleTests(unittest.TestCase):
    def step(self, cls, shape, steps=3, **kwargs):
        torch.manual_seed(3)
        p = torch.nn.Parameter(torch.randn(*shape))
        start = p.detach().clone()
        optimizer = cls([p], lr=0.02, momentum=0.95, backend="newtonschulz5", **kwargs)
        for _ in range(steps):
            p.grad = torch.randn(*shape)
            optimizer.step()
        return p.detach() - start

    def test_muon_scale_is_train_gpt2_muon_with_newton_schulz(self):
        Muon = reference_muon_ns()
        for shape in ((16, 16), (32, 8), (8, 32), (24, 8)):  # (24, 8) is QKV-shaped
            with self.subTest(shape=shape):
                torch.testing.assert_close(self.step(SpectralMuon, shape, scale="muon"),
                                           self.step(Muon, shape))

    def test_rms_scale_differs_from_raw_muon_step_size(self):
        ours = self.step(SpectralMuon, (32, 8), steps=1, scale="rms")
        theirs = self.step(SpectralMuon, (32, 8), steps=1, scale="muon")
        self.assertGreater(abs(ours.norm().item() / theirs.norm().item() - 1), 1e-3)

    def test_muon_scale_requires_alpha_one(self):
        p = [torch.nn.Parameter(torch.zeros(2, 2))]
        with self.assertRaises(ValueError):
            SpectralMuon(p, lr=0.1, alpha=0.25, scale="muon")
        with self.assertRaises(ValueError):
            SpectralMuon(p, lr=0.1, scale="nope")
        with self.assertRaises(ValueError):
            spectral_update(torch.ones(2, 2), 0.5, spectral_muon.zeropower_via_svd, None, scale="muon")

    def test_set_transform_switches_and_keeps_momentum(self):
        torch.manual_seed(4)
        grads = [torch.randn(16, 8) for _ in range(4)]

        def run(switch):
            p = torch.nn.Parameter(torch.zeros(16, 8))
            opt = SpectralMuon([p], lr=0.01, backend="svd", scale="muon")
            for i, g in enumerate(grads):
                if switch and i == 2:
                    opt.set_transform(0.25, "rms")
                p.grad = g.clone()
                opt.step()
            return p.detach(), opt

        plain, _ = run(False)
        switched, opt = run(True)
        self.assertEqual(opt.param_groups[0]["alpha"], 0.25)
        self.assertEqual(opt.param_groups[0]["scale"], "rms")
        self.assertFalse(torch.allclose(plain, switched))
        # replay by hand: two muon steps, then two alpha=0.25 steps on the same momentum
        p = torch.zeros(16, 8)
        buf = torch.zeros(16, 8)
        for i, g in enumerate(grads):
            buf = 0.95 * buf + g
            nesterov = g + 0.95 * buf
            alpha, scale = (1.0, "muon") if i < 2 else (0.25, "rms")
            update = spectral_update(nesterov, alpha, spectral_muon.zeropower_via_svd, None, scale=scale)
            p = p - 0.01 * update * math.sqrt(16)
        torch.testing.assert_close(switched, p)
        with self.assertRaises(ValueError):
            opt.set_transform(0.5, "muon")


def fake_result(loss, step_avg=100.0):
    return dict(status="completed", final_val_loss=loss, step_avg_ms=step_avg, val_curve={"0": 11.0})


class FakeRunner:
    """Muon's loss falls with lr up to 7.2e-4; a0.25 is better than Muon at small lr only."""

    def __init__(self):
        self.seen = []

    def run_all(self, trials):
        out = {}
        for t in trials:
            self.seen.append(t)
            noise = 0.001 * t.seed
            base = 4.2 + 0.1 * abs(math.log2(t.lr / 0.00072))
            if t.stage == "lowlr":
                bonus = {"muon": 0.0, "rms1": -0.005, "a0.25": -0.02 if t.lr < 0.0002 else 0.05}[t.arm]
            elif t.stage == "late":
                bonus = {"muon": 0.0, "switch250-a0.25": 0.01}.get(t.arm, 0.0)
            elif t.stage == "finetune":
                bonus = {"muon": 0.0, "rms1": 0.0, "a0.25": 0.03}[t.arm] - 0.5
            else:
                bonus = 0.0
            out[t] = fake_result(base + bonus + noise)
        return out


class DriverTests(unittest.TestCase):
    def options(self, tmp, *extra):
        return run_starved.build_parser().parse_args(["--output-dir", tmp, *extra])

    def test_trial_lists(self):
        with tempfile.TemporaryDirectory() as tmp:
            o = self.options(tmp)
            low = run_starved.lowlr_trials(tmp, o)
            self.assertEqual(len(low), 3 * 3 * 5 + 2 * 5)
            saving = [t for t in low if t.save_checkpoint]
            self.assertEqual({(t.arm, t.lr) for t in saving}, {("muon", 0.00072)})
            self.assertEqual(len(saving), 5)
            ft = run_starved.finetune_trials(tmp, o)
            self.assertEqual({t.init_checkpoint for t in ft}, {t.save_checkpoint for t in saving})
            self.assertEqual({t.seed: t.train_start_shard for t in ft}, {0: 8, 1: 10, 2: 12, 3: 14, 4: 16})
            late = run_starved.late_trials(0.00072, o)
            self.assertEqual(len(late), 4 * 5)
            self.assertTrue(all(t.warmdown == 250 and t.scale == "muon" for t in late))
            args = next(t for t in late if t.arm == "switch375-a0.25").args()
            self.assertEqual(args[args.index("--switch-step") + 1], "375")
            self.assertEqual(args[args.index("--late-alpha") + 1], "0.25")

    def test_trainer_accepts_every_trial(self):
        from unittest import mock
        with mock.patch.object(sys, "argv", [str(ROOT / "pilot" / "train_pilot.py")]):
            import train_pilot  # reads sys.argv[0] at import, like the other trainers
        with tempfile.TemporaryDirectory() as tmp:
            o = self.options(tmp)
            trials = (run_starved.lowlr_trials(tmp, o) + run_starved.late_tune_trials(o)
                      + run_starved.late_trials(0.00072, o) + run_starved.finetune_trials(tmp, o))
            parser = train_pilot.build_parser()
            for t in trials:
                train_pilot.validate(parser, parser.parse_args(t.args()))

    def test_equivalent_lr(self):
        curve = {1.0: 5.0, 2.0: 4.0, 4.0: 3.5, 8.0: 3.7}
        self.assertAlmostEqual(run_starved.muon_equivalent_lr(4.5, curve), math.sqrt(2))
        self.assertIsNone(run_starved.muon_equivalent_lr(3.0, curve))
        self.assertIsNone(run_starved.muon_equivalent_lr(5.5, curve))

    def test_end_to_end_with_fake_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = FakeRunner()
            with contextlib.redirect_stdout(io.StringIO()):
                summary = run_starved.run_experiment(self.options(tmp), runner=runner)
            text = (Path(tmp) / "summary.json").read_text()
            json.loads(text, parse_constant=lambda c: self.fail(c))
            report = (Path(tmp) / "report.md").read_text()
        self.assertEqual(summary["late_lr"], 0.00072)
        low = {r["lr"]: r for r in summary["lowlr"]["rows"]}
        self.assertAlmostEqual(low[0.00018]["a0.25_vs_muon"]["mean"], -0.02)
        self.assertEqual(run_starved.verdict(low[0.00018]["a0.25_vs_muon"]), "arm better")
        self.assertAlmostEqual(summary["late"]["switch250-a0.25"]["vs_muon"]["mean"], 0.01)
        self.assertEqual(summary["finetune"]["best_lr"]["muon"], 0.00072)
        self.assertAlmostEqual(summary["finetune"]["a0.25_best_vs_muon_best"]["mean"], 0.03)
        self.assertIn("Late training", report)
        self.assertEqual(len(runner.seen), 55 + 9 + 17 + 60)  # 3 late/muon runs reused

    def test_diverged_checkpoint_seed_is_dropped_from_finetune(self):
        class Diverging(FakeRunner):
            def run_all(self, trials):
                out = super().run_all(trials)
                for t in out:
                    if t.save_checkpoint and t.seed == 2:
                        out[t] = dict(status="diverged", final_val_loss=None)
                return out

        with tempfile.TemporaryDirectory() as tmp:
            runner = Diverging()
            with contextlib.redirect_stdout(io.StringIO()):
                summary = run_starved.run_experiment(self.options(tmp), runner=runner)
        self.assertEqual(summary["finetune_seeds"], [0, 1, 3, 4])
        self.assertFalse(any(t.stage == "finetune" and t.seed == 2 for t in runner.seen))
        self.assertTrue(any("finetune" in w for w in summary["warnings"]))

    def test_cached_result_with_other_settings_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            o = self.options(tmp)
            runner = run_starved.Runner(tmp, o)
            trial = run_starved.late_tune_trials(o)[0]
            (Path(tmp) / trial.name).mkdir(parents=True)
            run_starved.write_json(Path(tmp) / trial.name / "trial.json",
                                   replace(trial, warmdown=10).args())
            with self.assertRaises(RuntimeError):
                runner.cached(trial)

    def test_trimmed_finetune(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = FakeRunner()
            options = self.options(tmp, "--finetune-seeds", "0", "1", "2",
                                   "--finetune-arms", "muon", "a0.25")
            with contextlib.redirect_stdout(io.StringIO()):
                summary = run_starved.run_experiment(options, runner=runner)
            report = (Path(tmp) / "report.md").read_text()
        ft = [t for t in runner.seen if t.stage == "finetune"]
        self.assertEqual(len(ft), 2 * 4 * 3)
        self.assertEqual(summary["finetune_seeds"], [0, 1, 2])
        self.assertNotIn("rms1_vs_muon", summary["finetune"]["rows"][0])
        self.assertEqual(summary["warnings"], [])
        self.assertIn("| lr | muon | a0.25 | a0.25 - muon |", report)

    def test_analyze_trimmed_run_with_diverged_late_seed(self):
        import analyze

        def result(loss, curve_end=500):
            return dict(status="completed" if curve_end == 500 else "diverged",
                        final_val_loss=loss if curve_end == 500 else None, step_avg_ms=100.0,
                        val_curve={str(s): loss + (500 - s) / 500 for s in range(0, curve_end + 1, 25)})

        class Curves(FakeRunner):
            def run_all(self, trials):
                out = super().run_all(trials)
                for t in out:
                    end = 325 if (t.stage == "late" and t.arm == "switch375-a0.25" and t.seed == 4) else 500
                    out[t] = result(out[t]["final_val_loss"], end)
                return out

        with tempfile.TemporaryDirectory() as tmp:
            options = self.options(tmp, "--finetune-seeds", "0", "1", "2",
                                   "--finetune-arms", "muon", "a0.25")
            with contextlib.redirect_stdout(io.StringIO()):
                run_starved.run_experiment(options, runner=Curves())
                analyze.main(Path(tmp))
            names = sorted(p.name for p in (Path(tmp) / "figures").glob("*.png"))
        self.assertEqual(names, ["late_curves.png", "lowlr_loss_vs_lr.png", "paired_differences.png"])

    def test_paired_handles_divergence(self):
        base = [fake_result(4.0)] * 3
        cand = [dict(status="diverged", final_val_loss=None)] + [fake_result(3.9)] * 2
        self.assertEqual(run_starved.verdict(run_starved.paired(base, cand)), "inconclusive")


if __name__ == "__main__":
    unittest.main()
