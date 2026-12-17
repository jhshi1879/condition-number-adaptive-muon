"""CPU tests for rebuild/train_rebuilt.py (RebuiltAdaptiveMuon)."""
import math
import unittest

import torch

from tests.test_adaptive_diag import MUON, SHAPES, load_defs, run_steps

REBUILT = load_defs("rebuild/train_rebuilt.py", {
    "zeropower_via_svd", "zeropower_via_newtonschulz5", "zeropower_backends",
    "chebyshev_power_coefficients", "apply_chebyshev", "normalized_gram", "spectral_reweight", "spectral_reweight_eigh",
    "alpha_from_kappa", "exact_kappa", "RebuiltAdaptiveMuon", "Muon",
})
Rebuilt = REBUILT["RebuiltAdaptiveMuon"]


def matrix_with_spectrum(s, rows, cols, seed=1):
    g = torch.Generator().manual_seed(seed)
    r = len(s)
    U, _ = torch.linalg.qr(torch.randn(rows, r, dtype=torch.float64, generator=g))
    V, _ = torch.linalg.qr(torch.randn(cols, r, dtype=torch.float64, generator=g))
    return (U * torch.as_tensor(s, dtype=torch.float64)) @ V.T, U, V


class MuonEquivalenceTests(unittest.TestCase):
    def test_alpha_one_is_bitwise_muon(self):
        expected, _ = run_steps(lambda ps: MUON["Muon"](ps, lr=0.01), steps=4)
        actual, _ = run_steps(lambda ps: Rebuilt(ps, lr=0.01, alpha=1.0), steps=4)
        for a, e in zip(actual, expected):
            self.assertTrue(torch.equal(a, e))

    def test_muon_class_is_copied_unchanged(self):
        expected, _ = run_steps(lambda ps: MUON["Muon"](ps, lr=0.01), steps=2)
        actual, _ = run_steps(lambda ps: REBUILT["Muon"](ps, lr=0.01), steps=2)
        for a, e in zip(actual, expected):
            self.assertTrue(torch.equal(a, e))

    def test_partial_alpha_keeps_muon_rms_step(self):
        """Every block's update has the Frobenius norm of Muon's (unrenormalized) NS output."""
        torch.manual_seed(0)
        for transform, shape in [(t, sh) for t in ("eigh", "cheb") for sh in ((24, 8), (8, 24), (12, 12))]:
            p_m = torch.nn.Parameter(torch.zeros(*shape))
            p_r = torch.nn.Parameter(torch.zeros(*shape))
            grad = torch.randn(*shape)
            p_m.grad, p_r.grad = grad.clone(), grad.clone()
            MUON["Muon"]([p_m], lr=1.0).step()
            Rebuilt([p_r], lr=1.0, alpha=0.3, transform=transform).step()
            blocks_m = p_m.detach().split(shape[1]) if shape[0] == 3 * shape[1] else (p_m.detach(),)
            blocks_r = p_r.detach().split(shape[1]) if shape[0] == 3 * shape[1] else (p_r.detach(),)
            for bm, br in zip(blocks_m, blocks_r):
                self.assertAlmostEqual(float(br.norm()), float(bm.norm()), places=4)
                self.assertFalse(torch.allclose(br, bm))


class TransformTests(unittest.TestCase):
    def test_chebyshev_power_approximates_on_unit_interval(self):
        lam = torch.linspace(0.01, 1, 200, dtype=torch.float64)
        for e in (0.0, 0.1, 0.25, 0.5):
            c = REBUILT["chebyshev_power_coefficients"](e, 32)
            # evaluate the series with the matrix routine on a diagonal "gram"
            approx = REBUILT["apply_chebyshev"](torch.diag(lam), torch.eye(len(lam), dtype=torch.float64), c).diagonal()
            self.assertLess(float((approx - lam.pow(e)).abs().max()), 0.03, msg=f"exponent {e}")

    def test_normalized_gram_spectrum_in_unit_interval(self):
        for shape in ((16, 48), (48, 16)):
            x, _, _ = matrix_with_spectrum(torch.logspace(0, -3, 16), *shape)
            gram = REBUILT["normalized_gram"](x.float())
            lam = torch.linalg.eigvalsh(gram.double())
            self.assertLessEqual(float(lam.max()), 1 + 1e-5)
            self.assertGreater(float(lam.max()), 0.8)  # upper bound is tight for a spread spectrum
            self.assertEqual(gram.shape, (16, 16))

    def test_reweight_matches_target_spectrum(self):
        """Gains follow s_NS(sigma) * (sigma / sigma_max)^(1 - alpha), up to the polynomial error."""
        s = torch.logspace(0, -2, 32)
        for rows, cols in ((32, 96), (96, 32)):
            x, U, V = matrix_with_spectrum(s, rows, cols)
            g = x.float()
            o = REBUILT["zeropower_via_newtonschulz5"](g, steps=5)
            ns_gain = ((U.T @ o.double()) * V.T).sum(1)
            for alpha in (0.8, 0.5, 0.2):
                q = 1 - alpha
                c = REBUILT["chebyshev_power_coefficients"](q / 2, 32).float()
                out = REBUILT["spectral_reweight"](g, o, c).double()
                self.assertAlmostEqual(float(out.norm()), float(o.double().norm()), places=3)
                target = (U * (ns_gain * s.double().pow(q))) @ V.T
                cos = float((out * target).sum() / (out.norm() * target.norm()))
                self.assertGreater(cos, 0.99, msg=f"alpha {alpha}, shape {(rows, cols)}")

    def tail_gain_ratio(self, transform, alpha, s, rows=48, cols=144):
        """Mean gain on the weakest 10% of directions over the target's (1 = exact)."""
        x, U, V = matrix_with_spectrum(s, rows, cols)
        g = x.float()
        o = REBUILT["zeropower_via_newtonschulz5"](g, steps=5)
        ns_gain = ((U.T @ o.double()) * V.T).sum(1)
        q = 1 - alpha
        if transform == "eigh":
            out = REBUILT["spectral_reweight_eigh"](g, o, q / 2).double()
        else:
            c = REBUILT["chebyshev_power_coefficients"](q / 2, 32).float()
            out = REBUILT["spectral_reweight"](g, o, c).double()
        target = ns_gain * (s.double() / s[0]).pow(q)
        gain = ((U.T @ out) * V.T).sum(1)
        k = len(s) // 10
        return float((gain / gain.norm())[-k:].mean() / (target / target.norm())[-k:].mean())

    def test_eigh_reweight_follows_target_on_weak_directions(self):
        """A live-like spectrum spanning 1e-4: eigh tracks the target; the Chebyshev path over-boosts."""
        s = torch.logspace(0, -4, 48)
        for alpha in (0.6, 0.3):
            self.assertAlmostEqual(self.tail_gain_ratio("eigh", alpha, s), 1.0, delta=0.05)
            self.assertGreater(self.tail_gain_ratio("cheb", alpha, s), 1.5)  # documented limitation

    def test_exact_kappa_and_alpha_rule(self):
        s = torch.logspace(0, -3, 101)
        x, _, _ = matrix_with_spectrum(s, 101, 300)
        kappa = REBUILT["exact_kappa"](x.float())
        expected = float(torch.quantile(s, 0.95) / torch.quantile(s, 0.05))
        self.assertAlmostEqual(math.log(kappa), math.log(expected), places=3)
        rule = REBUILT["alpha_from_kappa"]
        self.assertEqual(rule(5.0, 10.0), 0.0)
        self.assertAlmostEqual(rule(1000.0, 10.0), 2 / 3)
        self.assertEqual(rule(float("inf"), 10.0), 1.0)


class AdaptiveScheduleTests(unittest.TestCase):
    def test_kappa_refreshes_on_schedule_and_logs(self):
        torch.manual_seed(0)
        params = [torch.nn.Parameter(torch.randn(*s)) for s in SHAPES]
        opt = Rebuilt(params, lr=0.01, kappa_every=3)
        opt.diag_rows = []
        for _ in range(7):
            for p in params:
                p.grad = torch.randn_like(p)
            opt.step()
        steps = sorted({row["step"] for row in opt.diag_rows})
        self.assertEqual(steps, [1, 4, 7])
        blocks_per_refresh = sum(3 if s[0] == 3 * s[1] else 1 for s in SHAPES)
        self.assertEqual(len(opt.diag_rows), 3 * blocks_per_refresh)
        for row in opt.diag_rows:
            self.assertTrue(0 <= row["alpha"] <= 1 and row["kappa"] >= 1)

    def test_invalid_options(self):
        p = [torch.nn.Parameter(torch.randn(4, 4))]
        for kwargs in (dict(alpha=1.5), dict(alpha="fixed"), dict(kappa0=1.0), dict(kappa_every=0),
                       dict(transform="svd")):
            with self.assertRaises(ValueError):
                Rebuilt(p, **kwargs)


if __name__ == "__main__":
    unittest.main()
