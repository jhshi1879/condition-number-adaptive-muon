"""CPU tests for beyond_llm/optim.py (MuonVariant) against the project's original optimizers."""
import math
import sys
import unittest
from unittest import mock

import torch

from tests.test_adaptive_diag import MUON, ROOT, SHAPES, load_defs, run_steps

sys.path.insert(0, str(ROOT))
from beyond_llm.optim import MuonVariant, exact_kappa, spectral_reweight_eigh  # noqa: E402
from pilot.spectral_muon import SpectralMuon  # noqa: E402

REBUILT = load_defs("rebuild/train_rebuilt.py", {
    "zeropower_via_svd", "zeropower_via_newtonschulz5", "zeropower_backends",
    "chebyshev_power_coefficients", "apply_chebyshev", "normalized_gram", "spectral_reweight",
    "spectral_reweight_eigh", "alpha_from_kappa", "exact_kappa", "RebuiltAdaptiveMuon",
})


def variant(ps, name, **kw):
    return MuonVariant(ps, lr=0.01, variant=name, split_qkv=True, **kw)


class EquivalenceTests(unittest.TestCase):
    def test_muon_is_bitwise_train_gpt2_muon(self):
        expected, _ = run_steps(lambda ps: MUON["Muon"](ps, lr=0.01), steps=4)
        actual, _ = run_steps(lambda ps: variant(ps, "muon"), steps=4)
        for a, e in zip(actual, expected):
            self.assertTrue(torch.equal(a, e))

    def test_adaptive_is_bitwise_rebuilt_adaptive(self):
        expected, _ = run_steps(lambda ps: REBUILT["RebuiltAdaptiveMuon"](ps, lr=0.01, kappa_every=2), steps=4)
        actual, _ = run_steps(lambda ps: variant(ps, "adaptive", kappa_every=2), steps=4)
        for a, e in zip(actual, expected):
            self.assertTrue(torch.equal(a, e))

    def test_interp_matches_pilot(self):
        expected, _ = run_steps(lambda ps: SpectralMuon(ps, lr=0.01, alpha=0.25), steps=3)
        actual, _ = run_steps(lambda ps: variant(ps, "interp", alpha=0.25), steps=3)
        for a, e in zip(actual, expected):
            torch.testing.assert_close(a, e)

    def test_rms1_matches_pilot_alpha_one(self):
        expected, _ = run_steps(lambda ps: SpectralMuon(ps, lr=0.01, alpha=1.0), steps=3)
        actual, _ = run_steps(lambda ps: variant(ps, "rms1"), steps=3)
        for a, e in zip(actual, expected):
            torch.testing.assert_close(a, e)


def one_step_update(name, shape, lr=1.0, **kw):
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.zeros(*shape))
    p.grad = torch.randn(*shape)
    MuonVariant([p], lr=lr, variant=name, **kw).step()
    return -p.detach()


class UpdateShapeTests(unittest.TestCase):
    def test_rms_one_arms_take_unit_rms_steps(self):
        for name in ("rms1", "interp", "normuon"):
            for shape in ((24, 8), (8, 24), (12, 12)):
                u = one_step_update(name, shape)
                self.assertAlmostEqual(float(u.square().mean().sqrt()), 1.0, places=4, msg=(name, shape))

    def test_scale_none_drops_sqrt_max(self):
        a = one_step_update("rms1", (8, 24))
        b = one_step_update("rms1", (8, 24), scale="none")
        torch.testing.assert_close(a, b * math.sqrt(24))

    def test_normuon_first_step_equalizes_rows(self):
        u = one_step_update("normuon", (16, 40))
        row_rms = u.square().mean(dim=1).sqrt()
        torch.testing.assert_close(row_rms, torch.ones_like(row_rms), rtol=1e-3, atol=1e-3)

    def test_conv_kernel_is_flattened_and_keeps_shape(self):
        torch.manual_seed(0)
        conv = torch.nn.Parameter(torch.randn(8, 4, 3, 3))
        conv.grad = torch.randn_like(conv)
        flat = torch.nn.Parameter(conv.detach().reshape(8, -1).clone())
        flat.grad = conv.grad.reshape(8, -1).clone()
        MuonVariant([conv], lr=0.1, variant="muon").step()
        MuonVariant([flat], lr=0.1, variant="muon").step()
        self.assertEqual(conv.shape, (8, 4, 3, 3))
        torch.testing.assert_close(conv.detach().reshape(8, -1), flat.detach())

    def test_qkv_is_split_only_when_asked(self):
        split = one_step_update("rms1", (24, 8), split_qkv=True)
        whole = one_step_update("rms1", (24, 8))
        self.assertFalse(torch.allclose(split, whole))
        for block in split.split(8):  # each 8x8 block has RMS 1 on its own
            self.assertAlmostEqual(float(block.square().mean().sqrt()), 1.0, places=4)

    def test_normalize_weights_rescales_before_step(self):
        p = torch.nn.Parameter(torch.full((4, 6), 3.0))
        p.grad = torch.zeros(4, 6)
        MuonVariant([p], lr=0.1, variant="muon", normalize_weights=True).step()
        self.assertAlmostEqual(float(p.detach().norm()), 2.0, places=5)  # sqrt(rows)

    def test_bad_options_raise(self):
        p = [torch.nn.Parameter(torch.zeros(2, 2))]
        with self.assertRaises(ValueError):
            MuonVariant(p, lr=0.1, variant="lion")
        with self.assertRaises(ValueError):
            MuonVariant(p, lr=0.1, scale="adam")


class DiagnosticsTests(unittest.TestCase):
    def test_adaptive_logs_kappa_and_alpha_on_refresh(self):
        params = [torch.nn.Parameter(torch.randn(12, 12))]
        opt = MuonVariant(params, lr=0.01, variant="adaptive", kappa_every=2)
        opt.diag_rows = []
        opt.param_names = {id(params[0]): "w"}
        for _ in range(4):
            params[0].grad = torch.randn(12, 12)
            opt.step()
        self.assertEqual([r["step"] for r in opt.diag_rows], [1, 3])
        self.assertEqual(opt.diag_rows[0]["param"], "w")
        self.assertTrue(0 <= opt.diag_rows[0]["alpha"] <= 1)

    def test_float32_eigh_is_close_to_float64(self):
        torch.manual_seed(0)
        s = torch.logspace(0, -3, 64)
        U, _ = torch.linalg.qr(torch.randn(64, 64))
        V, _ = torch.linalg.qr(torch.randn(96, 64))
        g = (U * s) @ V.T
        o = torch.randn(64, 96)
        r64 = spectral_reweight_eigh(g, o, 0.3)
        r32 = spectral_reweight_eigh(g, o, 0.3, dtype=torch.float32)
        cos = float((r64 * r32).sum() / (r64.norm() * r32.norm()))
        self.assertGreater(cos, 0.999)
        self.assertGreater(exact_kappa(g), 100)

    def test_float32_eigh_failure_falls_back_to_float64(self):
        torch.manual_seed(0)
        g, o = torch.randn(8, 12), torch.randn(8, 12)
        expected = spectral_reweight_eigh(g, o, 0.3)
        real_eigh = torch.linalg.eigh

        def eigh_fails_in_float32(a):
            if a.dtype == torch.float32:
                raise torch.linalg.LinAlgError("failed to converge")
            return real_eigh(a)

        with mock.patch("torch.linalg.eigh", side_effect=eigh_fails_in_float32):
            got = spectral_reweight_eigh(g, o, 0.3, dtype=torch.float32)
        self.assertEqual(got.dtype, o.dtype)
        self.assertTrue(torch.allclose(got, expected, atol=1e-5))

    def test_float64_eigh_failure_is_raised(self):
        g, o = torch.randn(8, 12), torch.randn(8, 12)
        with mock.patch("torch.linalg.eigh", side_effect=torch.linalg.LinAlgError("no")) as eigh:
            with self.assertRaises(torch.linalg.LinAlgError):
                spectral_reweight_eigh(g, o, 0.3)
        self.assertEqual(eigh.call_count, 1)


if __name__ == "__main__":
    unittest.main()
