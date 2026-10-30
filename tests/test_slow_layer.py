"""P1 慢层单元测试：谱范数界、零初始化（与 P0 一致）、线性性、零输入、参数计数。"""
import sys, unittest
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from holistic.slow_layer import SlowPredictor  # noqa: E402


class TestSlowLayer(unittest.TestCase):
    def test_spectral_bound_holds_for_large_factors(self):
        torch.manual_seed(0)
        m = SlowPredictor(32, 32, 4)
        with torch.no_grad():
            m.Lv.mul_(50.0); m.Rv.copy_(torch.randn(4, 32) * 50.0)
            m.Lb.mul_(50.0); m.Rb.copy_(torch.randn(4, 32) * 50.0)
        L = m._bounded(m.Lv, m.Rv)
        W = L @ m.Rv
        self.assertLessEqual(float(torch.linalg.matrix_norm(W, ord=2)), 1.0 + 1e-5)

    def test_zero_init_predictor_is_identity_to_baseline(self):
        torch.manual_seed(1)
        m = SlowPredictor(16, 16, 4)
        x = torch.randn(3, 16)
        self.assertTrue(torch.allclose(m.predict(x), torch.zeros(3, 16)))
        self.assertTrue(torch.allclose(m.read_compensation(x), torch.zeros(3, 16)))

    def test_linearity(self):
        torch.manual_seed(2)
        m = SlowPredictor(16, 16, 4)
        with torch.no_grad():
            m.Rv.normal_(); m.Rb.normal_()
        a, b = torch.randn(16), torch.randn(16)
        self.assertTrue(torch.allclose(m.predict((2 * a + 3 * b)[None]), 2 * m.predict(a[None]) + 3 * m.predict(b[None]), atol=1e-5))

    def test_zero_input_zero_output(self):
        torch.manual_seed(3)
        m = SlowPredictor(16, 16, 4)
        with torch.no_grad():
            m.Rv.normal_()
        z = torch.zeros(2, 16)
        self.assertTrue(torch.allclose(m.predict(z), torch.zeros(2, 16)))

    def test_param_count(self):
        m = SlowPredictor(1024, 1024, 64)
        self.assertEqual(m.n_params(), 2 * 1024 * 64 + 2 * 64 * 1024)


if __name__ == "__main__":
    unittest.main()
