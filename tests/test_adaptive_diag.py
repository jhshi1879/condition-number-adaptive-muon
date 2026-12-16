"""CPU tests for diagnostics/train_adaptive_diag.py (Experiments 1-3)."""
import ast
import math
import unittest
from pathlib import Path

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parent.parent


def load_defs(path, names, extra=None):
    """Exec selected top-level definitions of a trainer script, without decorators."""
    source = (ROOT / path).read_text()
    body = [n for n in ast.parse(source).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Assign)) and (
                getattr(n, "name", None) in names
                or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in names for t in n.targets)))]
    for node in body:
        if hasattr(node, "decorator_list"):
            node.decorator_list = []  # drop @torch.compile for CPU tests
    namespace = dict(torch=torch, math=math, dist=dist, **(extra or {}))
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), namespace)
    return namespace


DIAG = load_defs("diagnostics/train_adaptive_diag.py", {
    "zeropower_via_svd", "zeropower_via_newtonschulz5", "zeropower_backends",
    "polynomial_fractional_power", "moment_kappa_alpha", "alpha_from_log_kappa",
    "moment_fractional_power", "DiagnosticAdaptiveMuon", "SPECTRAL_FLOOR", "exact_svd_diagnostics",
})
RECORDED = load_defs("train_gpt2_cond_muon.py", {
    "polynomial_fractional_power", "moment_fractional_power", "ConditionalNumberAdaptiveMuon",
})
MUON = load_defs("train_gpt2.py", {
    "zeropower_via_svd", "zeropower_via_newtonschulz5", "zeropower_backends", "Muon",
})

SHAPES = ((24, 8), (8, 24), (12, 12))  # QKV-stacked (3:1, split into blocks), wide, square


def run_steps(make_opt, steps=3, seed=0):
    torch.manual_seed(seed)
    params = [torch.nn.Parameter(torch.randn(*s)) for s in SHAPES]
    opt = make_opt(params)
    for _ in range(steps):
        for p in params:
            p.grad = torch.randn_like(p)
        opt.step()
    return [p.detach().clone() for p in params], opt


class RecordedEquivalenceTests(unittest.TestCase):
    def test_default_matches_recorded_optimizer(self):
        expected, _ = run_steps(lambda ps: RECORDED["ConditionalNumberAdaptiveMuon"](ps, lr=0.01))
        actual, _ = run_steps(lambda ps: DIAG["DiagnosticAdaptiveMuon"](ps, lr=0.01))
        for a, e in zip(actual, expected):
            torch.testing.assert_close(a, e)

    def test_ns5_muon_compat_matches_vanilla_muon(self):
        expected, _ = run_steps(lambda ps: MUON["Muon"](ps, lr=0.01, backend="newtonschulz5"))
        actual, _ = run_steps(lambda ps: DIAG["DiagnosticAdaptiveMuon"](
            ps, lr=0.01, fixed_alpha=1.0, muon_compat=True, transform="ns5"))
        for a, e in zip(actual, expected):
            torch.testing.assert_close(a, e)

    def test_fixed_alpha_overrides_estimate_and_logs_kappa(self):
        _, opt = run_steps(lambda ps: DIAG["DiagnosticAdaptiveMuon"](ps, lr=0.01, fixed_alpha=1.0))
        for p in opt.param_groups[0]["params"]:
            st = opt.state[p]
            self.assertTrue(all(float(a) == 1.0 for a in st["alphas"]))
            self.assertTrue(all(float(lk) >= 0 for lk in st["log_kappas"]))

    def test_invalid_options(self):
        p = [torch.nn.Parameter(torch.randn(4, 4))]
        with self.assertRaises(ValueError):
            DIAG["DiagnosticAdaptiveMuon"](p, transform="ns5")
        with self.assertRaises(ValueError):
            DIAG["DiagnosticAdaptiveMuon"](p, fixed_alpha=1.5)


class ExactSvdDiagnosticsTests(unittest.TestCase):
    def matrix_with_spectrum(self, s, rows=40):
        torch.manual_seed(1)
        U, _ = torch.linalg.qr(torch.randn(rows, len(s), dtype=torch.float64))
        V, _ = torch.linalg.qr(torch.randn(len(s), len(s), dtype=torch.float64))
        x = (U * torch.tensor(s, dtype=torch.float64)) @ V.T
        return (x / x.norm()).float(), U, V

    def test_known_spectrum_and_exact_transform_give_zero_error(self):
        s = torch.logspace(0, -2, 16).tolist()
        x, U, V = self.matrix_with_spectrum(s)
        alpha = 0.5
        S = torch.linalg.svdvals(x.double())
        exact = (U * S.pow(1 - alpha)) @ V.T  # ideal transform as the "result"
        m, arrays = DIAG["exact_svd_diagnostics"](x, exact.float(), torch.tensor(alpha), torch.tensor(1.0), 10.0)
        self.assertAlmostEqual(m["log_kappa_exact"], math.log(100), places=3)
        self.assertLess(m["rel_err_poly_vs_ideal"], 1e-5)
        self.assertGreater(m["cos_poly_vs_ideal"], 1 - 1e-6)
        self.assertAlmostEqual(m["tail10_gain_ratio"], 1.0, places=4)
        self.assertEqual(m["rank_active"], 16)
        self.assertEqual(arrays["sigma"].shape, (16,))

    def test_alpha_rule_from_exact_kappa(self):
        x, _, _ = self.matrix_with_spectrum(torch.logspace(0, -3, 16).tolist())
        res, a, lk, xn = DIAG["moment_fractional_power"](x, 10.0, 1e-7)
        m, _ = DIAG["exact_svd_diagnostics"](xn, res, a, lk, 10.0)
        # kappa = 1000 -> alpha = 1 - log 10 / log 1000 = 2/3
        self.assertAlmostEqual(m["alpha_from_exact"], 2 / 3, places=3)
        self.assertAlmostEqual(m["alpha_hat"], float(a), places=6)

    def test_degenerate_blocks_give_finite_or_null_metrics(self):
        import json
        for x in (torch.zeros(8, 24), torch.randn(8, 4) @ torch.randn(4, 24)):
            res, a, lk, xn = DIAG["moment_fractional_power"](x, 10.0, 1e-7)
            m, _ = DIAG["exact_svd_diagnostics"](xn, res, a, lk, 10.0)
            json.dumps(m, allow_nan=False)  # must not raise


class MuonCompatScaleTests(unittest.TestCase):
    def test_muon_compat_uses_unrenormalized_output_times_sqrt_max(self):
        torch.manual_seed(3)
        p = torch.nn.Parameter(torch.zeros(20, 8))
        p.grad = torch.randn(20, 8)
        opt = DIAG["DiagnosticAdaptiveMuon"]([p], lr=1.0, fixed_alpha=1.0, muon_compat=True)
        g = p.grad.clone()
        opt.step()
        update = g + 0.95 * g  # Nesterov direction on the first step
        expected, *_ = DIAG["moment_fractional_power"](update, 10.0, 1e-7, 1.0)
        torch.testing.assert_close(-p.detach(), expected * 20**0.5)


if __name__ == "__main__":
    unittest.main()
