import ast
import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pilot"))
import run_pilot  # noqa: E402
import spectral_muon  # noqa: E402
from spectral_muon import SpectralMuon, spectral_update  # noqa: E402


def load_from_train_gpt2(names):
    """Exec selected top-level definitions of train_gpt2.py, without decorators."""
    source = (ROOT / "train_gpt2.py").read_text()
    body = [n for n in ast.parse(source).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    for node in body:
        node.decorator_list = []  # drop @torch.compile for CPU tests
    namespace = dict(torch=torch)
    exec(compile(ast.Module(body=body, type_ignores=[]), "train_gpt2.py", "exec"), namespace)
    return namespace


def reference_muon():
    """Vanilla Muon from train_gpt2.py, with its SVD backend."""
    namespace = load_from_train_gpt2({"zeropower_via_svd", "Muon"})
    namespace["zeropower_backends"] = dict(svd=namespace["zeropower_via_svd"])
    return namespace["Muon"]


class SpectralUpdateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_alpha_one_is_polar_factor(self):
        G = torch.randn(12, 7, dtype=torch.float64)
        U, S, Vh = torch.linalg.svd(G, full_matrices=False)
        actual = spectral_update(G, 1.0, spectral_muon.zeropower_via_svd, None)
        torch.testing.assert_close(actual, U @ Vh)

    def test_linear_interpolation_maps_singular_values(self):
        for shape in ((9, 5), (5, 9), (6, 6)):
            G = torch.randn(*shape, dtype=torch.float64)
            U, S, Vh = torch.linalg.svd(G, full_matrices=False)
            for alpha in (0.0, 0.25, 0.5):
                with self.subTest(shape=shape, alpha=alpha):
                    expected_s = (1 - alpha) * S / S.norm() + alpha
                    expected_s = expected_s * math.sqrt(min(shape)) / expected_s.norm()
                    actual = spectral_update(G, alpha, spectral_muon.zeropower_via_svd, None)
                    torch.testing.assert_close(actual, (U * expected_s) @ Vh)
                    self.assertAlmostEqual(actual.norm().item(), math.sqrt(min(shape)), places=6)

    def test_newton_schulz_tracks_exact_transform(self):
        G = torch.randn(64, 32)
        exact = spectral_update(G, 0.25, spectral_muon.zeropower_via_svd, None)
        approx = spectral_update(G, 0.25, spectral_muon.zeropower_via_newtonschulz5, 5)
        cosine = (exact * approx).sum() / (exact.norm() * approx.norm())
        self.assertGreater(cosine.item(), 0.95)

    def test_zero_gradient_gives_zero_update(self):
        G = torch.zeros(4, 3)
        self.assertEqual(spectral_update(G, 0.25, spectral_muon.zeropower_via_svd, None).abs().sum(), 0)


def original_adaptive_transform():
    """moment_fractional_power from alpha_sweep/train_gpt2_cond_muon.py."""
    source = (ROOT / "alpha_sweep" / "train_gpt2_cond_muon.py").read_text()
    names = {"polynomial_fractional_power", "moment_fractional_power"}
    body = [n for n in ast.parse(source).body
            if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = dict(torch=torch, math=math)
    exec(compile(ast.Module(body=body, type_ignores=[]), "train_gpt2_cond_muon.py", "exec"), namespace)
    return namespace["moment_fractional_power"]


class AdaptiveTests(unittest.TestCase):
    def test_matches_original_adaptive_transform_up_to_renormalization(self):
        original = original_adaptive_transform()
        torch.manual_seed(3)
        low_rank = torch.randn(24, 3) @ torch.randn(3, 16) + 0.01 * torch.randn(24, 16)
        for G in (torch.randn(16, 16), torch.randn(32, 8), torch.randn(8, 32), low_rank):
            with self.subTest(shape=tuple(G.shape)):
                expected, expected_alpha = original(G, 10.0, 1e-7)
                expected = expected * (math.sqrt(min(G.shape)) / expected.norm())
                actual, alpha = spectral_muon.adaptive_update(G, 10.0)
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(alpha, expected_alpha)
                self.assertAlmostEqual(actual.norm().item(), math.sqrt(min(G.shape)), places=4)

    def test_ill_conditioned_block_gets_positive_alpha(self):
        torch.manual_seed(4)
        U, _ = torch.linalg.qr(torch.randn(32, 32))
        V, _ = torch.linalg.qr(torch.randn(32, 32))
        spectrum = torch.full((32,), 0.1)
        spectrum[0] = 10.0  # one dominant direction: moment ratio ~32
        G = (U * spectrum) @ V.T
        _, alpha = spectral_muon.adaptive_update(G, 10.0)
        self.assertGreater(alpha.item(), 0.0)
        _, alpha_flat = spectral_muon.adaptive_update(U @ V.T, 10.0)
        self.assertEqual(alpha_flat.item(), 0.0)

    def test_optimizer_adaptive_has_unit_rms_and_records_alphas(self):
        torch.manual_seed(5)
        for shape in ((16, 16), (24, 8)):
            with self.subTest(shape=shape):
                p = torch.nn.Parameter(torch.randn(*shape, dtype=torch.float64))
                start = p.detach().clone()
                p.grad = torch.randn(*shape, dtype=torch.float64)
                opt = SpectralMuon([p], lr=0.01, alpha="adaptive")
                opt.step()
                update = (p.detach() - start) / -0.01
                self.assertAlmostEqual(update.pow(2).mean().sqrt().item(), 1.0, places=6)
                self.assertEqual(len(opt.last_alphas), 3 if shape == (24, 8) else 1)

    def test_parse_alpha(self):
        self.assertEqual(spectral_muon.parse_alpha("adaptive"), "adaptive")
        self.assertEqual(spectral_muon.parse_alpha("0.25"), 0.25)
        with self.assertRaises(ValueError):
            spectral_muon.parse_alpha("-1")
        with self.assertRaises(ValueError):
            SpectralMuon([torch.nn.Parameter(torch.zeros(2, 2))], lr=0.1, alpha="adaptive", kappa0=1.0)


class OptimizerScaleTests(unittest.TestCase):
    def run_one_step(self, optimizer_cls, shape, **kwargs):
        torch.manual_seed(1)
        p = torch.nn.Parameter(torch.randn(*shape, dtype=torch.float64))
        start = p.detach().clone()
        p.grad = torch.randn(*shape, dtype=torch.float64)
        optimizer = optimizer_cls([p], lr=0.01, momentum=0.95, backend="svd", **kwargs)
        optimizer.step()
        return (p.detach() - start) / -0.01

    def test_alpha_one_matches_vanilla_muon_including_scale(self):
        Muon = reference_muon()
        for shape in ((16, 16), (32, 8), (8, 32), (24, 8)):  # (24, 8) is a QKV-shaped matrix
            with self.subTest(shape=shape):
                ours = self.run_one_step(SpectralMuon, shape, alpha=1.0)
                theirs = self.run_one_step(Muon, shape)
                torch.testing.assert_close(ours, theirs)

    def test_alpha_one_newton_schulz_matches_muon_direction_with_unit_rms(self):
        reference_ns = load_from_train_gpt2({"zeropower_via_newtonschulz5"})["zeropower_via_newtonschulz5"]
        torch.manual_seed(2)
        for shape in ((16, 16), (32, 8), (8, 32)):
            with self.subTest(shape=shape):
                G = torch.randn(*shape)
                raw = reference_ns(G, steps=5).float()
                ours = spectral_update(G, 1.0, spectral_muon.zeropower_via_newtonschulz5, 5)
                # same direction: ours is raw times a single positive scalar
                scale = ours.norm() / raw.norm()
                torch.testing.assert_close(ours, raw * scale, rtol=1e-5, atol=1e-6)
                # pinned to Frobenius sqrt(min), unlike raw NS5
                self.assertAlmostEqual(ours.norm().item(), math.sqrt(min(shape)), places=4)

    def test_update_entries_have_unit_rms_before_lr(self):
        for shape in ((16, 16), (32, 8), (24, 8)):
            for alpha in (1.0, 0.25):
                with self.subTest(shape=shape, alpha=alpha):
                    update = self.run_one_step(SpectralMuon, shape, alpha=alpha)
                    rms = update.pow(2).mean().sqrt().item()
                    self.assertAlmostEqual(rms, 1.0, places=6)

    def test_rejects_invalid_alpha_and_backend(self):
        p = [torch.nn.Parameter(torch.zeros(2, 2))]
        with self.assertRaises(ValueError):
            SpectralMuon(p, lr=0.1, alpha=-1)
        with self.assertRaises(ValueError):
            SpectralMuon(p, lr=0.1, backend="nope")


def fake_result(loss):
    if loss is None:
        return dict(status="diverged", final_val_loss=None, step_avg_ms=None)
    return dict(status="completed", final_val_loss=loss, step_avg_ms=100.0)


class PilotDriverTests(unittest.TestCase):
    def test_tune_lr_extends_grid_past_edge_optimum(self):
        calls = []

        def run(stage, alpha, lr, seed):
            calls.append(lr)
            return fake_result((math.log2(lr) - math.log2(0.004)) ** 2 + seed * 1e-3)

        best, table = run_pilot.tune_lr(1.0, [0.0005, 0.001], [0, 1], 3, run)
        self.assertEqual(best, 0.004)
        self.assertEqual(sorted(table), [0.0005, 0.001, 0.002, 0.004, 0.008])

    def test_tune_lr_stops_after_max_extensions(self):
        best, table = run_pilot.tune_lr(1.0, [1.0, 2.0], [0], 1,
                                        lambda s, a, lr, seed: fake_result(1 / lr))
        self.assertEqual(best, 4.0)
        self.assertEqual(sorted(table), [1.0, 2.0, 4.0])

    def test_diverged_lr_is_never_best(self):
        def run(stage, alpha, lr, seed):
            return fake_result(None if lr == 2.0 else lr)
        best, _ = run_pilot.tune_lr(1.0, [1.0, 2.0, 3.0], [0, 1], 0, run)
        self.assertEqual(best, 1.0)

    def test_paired_summary_and_decision(self):
        base = [fake_result(x) for x in (5.0, 5.1, 5.2)]
        better = [fake_result(x - 0.1 + d) for x, d in zip((5.0, 5.1, 5.2), (0.0, 0.01, -0.01))]
        paired = run_pilot.paired_summary(base, better)
        self.assertAlmostEqual(paired["mean"], -0.1)
        self.assertLess(paired["upper"], 0)
        self.assertTrue(run_pilot.decide(paired).startswith("scale"))
        same = run_pilot.paired_summary(base, [fake_result(x + d) for x, d in zip((5.0, 5.1, 5.2), (0.01, -0.01, 0.0))])
        self.assertTrue(run_pilot.decide(same).startswith("stop: no detectable"))
        diverged = run_pilot.paired_summary(base, [fake_result(None)] * 3)
        self.assertEqual(run_pilot.decide(diverged), "inconclusive")

    def test_end_to_end_with_fake_trials(self):
        seen = []

        def run(stage, alpha, lr, seed):
            seen.append((stage, alpha, lr, seed))
            optimum = 0.00036 if alpha == 1.0 else 0.00072
            penalty = 0.0 if alpha == 1.0 else -0.05
            return fake_result(5.0 + abs(math.log2(lr / optimum)) * 0.1 + penalty + seed * 1e-3)

        with tempfile.TemporaryDirectory() as tmp:
            options = run_pilot.build_parser().parse_args(["--output-dir", tmp])
            with contextlib.redirect_stdout(io.StringIO()):
                summary = run_pilot.run_pilot(options, run=run)
            on_disk = json.loads((Path(tmp) / "summary.json").read_text())
            report = (Path(tmp) / "report.md").read_text()
        self.assertEqual(summary["best_lr"], {"1": 0.00036, "0.25": 0.00072})
        self.assertTrue(summary["decision"].startswith("scale"))
        self.assertEqual(on_disk["status"], "completed")
        self.assertIn("Decision", report)
        confirm = [s for s in seen if s[0] == "confirm"]
        self.assertEqual({s[3] for s in confirm}, {3, 4, 5})
        self.assertEqual(len(confirm), 6)

    def test_diverged_trials_write_strict_json_and_report(self):
        def run(stage, alpha, lr, seed):
            return fake_result(None if (alpha == 0.25 and stage == "confirm") else 5.0 + lr)

        with tempfile.TemporaryDirectory() as tmp:
            options = run_pilot.build_parser().parse_args(
                ["--output-dir", tmp, "--max-extensions", "0"])
            with contextlib.redirect_stdout(io.StringIO()):
                summary = run_pilot.run_pilot(options, run=run)
            text = (Path(tmp) / "summary.json").read_text()
            report = (Path(tmp) / "report.md").read_text()
        json.loads(text, parse_constant=lambda c: self.fail(f"non-strict JSON constant {c}"))
        self.assertEqual(summary["decision"], "inconclusive")
        self.assertIn("diverged", report)

    def test_adaptive_candidate_end_to_end_and_reuses_alpha_one_dirs(self):
        def run(stage, alpha, lr, seed):
            result = fake_result(5.0 + abs(math.log2(lr / 0.00072)) * 0.1 + (0.02 if alpha == "adaptive" else 0))
            result["mean_alpha"] = 0.4 if alpha == "adaptive" else None
            return result

        with tempfile.TemporaryDirectory() as tmp:
            options = run_pilot.build_parser().parse_args(
                ["--output-dir", tmp, "--alphas", "1", "adaptive"])
            with contextlib.redirect_stdout(io.StringIO()):
                summary = run_pilot.run_pilot(options, run=run)
            report = (Path(tmp) / "report.md").read_text()
        self.assertEqual(options.alphas, [1.0, "adaptive"])
        self.assertIn("adaptive", summary["best_lr"])
        self.assertTrue(summary["decision"].startswith("stop"))
        self.assertIn("mean adaptive alpha", report)
        self.assertEqual(run_pilot.trial_dir("r", "grid", 1.0, 0.00072, 0).name,
                         "alpha-1-lr-0.00072-seed-0")
        self.assertEqual(run_pilot.trial_dir("r", "grid", "adaptive", 0.00072, 0).name,
                         "alpha-adaptive-lr-0.00072-seed-0")

    def test_cli_rejects_overlapping_seeds(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run_pilot.main(["--output-dir", "/tmp/x", "--grid-seeds", "0", "1", "--confirm-seeds", "1"])

    def test_resume_skips_completed_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = run_pilot.trial_dir(tmp, "grid", 1.0, 0.00036, 0)
            directory.mkdir(parents=True)
            (directory / "result.json").write_text(json.dumps(fake_result(4.2)))
            options = SimpleNamespace(python="/nonexistent", steps=1, backend="svd")
            result = run_pilot.run_trial(tmp, "grid", 1.0, 0.00036, 0, options)
        self.assertEqual(result["final_val_loss"], 4.2)


class TrainerCliTests(unittest.TestCase):
    def test_trainer_help(self):
        import subprocess
        out = subprocess.run([sys.executable, str(ROOT / "pilot" / "train_pilot.py"), "--help"],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("--matrix-lr", out.stdout)


if __name__ == "__main__":
    unittest.main()
