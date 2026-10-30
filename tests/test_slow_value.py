"""P1 慢层单元测试：线性性、秩约束、零输入、完美预测时补偿精确、残差与解码的一致性。"""
import sys, unittest
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from holistic.slow_value import LowRankSlowValue  # noqa: E402


class TestSlowValue(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.d, self.r, self.N = 12, 3, 400

    def test_rank_bound(self):
        X = torch.randn(self.N, self.d, dtype=torch.float64)
        Y = torch.randn(self.N, self.d, dtype=torch.float64)
        m = LowRankSlowValue(self.r).fit(X, Y, X)
        W = m.Mv[0] @ m.Mv[1]
        self.assertLessEqual(int(torch.linalg.matrix_rank(W.double(), tol=1e-4)), self.r)
        self.assertEqual(m.params, 2 * self.d * self.r + 2 * self.d * self.r)

    def test_linearity_of_prediction(self):
        X = torch.randn(self.N, self.d, dtype=torch.float64)
        Y = torch.randn(self.N, self.d, dtype=torch.float64)
        m = LowRankSlowValue(self.r).fit(X, Y, X)
        a, b = torch.randn(self.d, dtype=torch.float64), torch.randn(self.d, dtype=torch.float64)
        lhs = m.predict((2.0 * a + 3.0 * b)[None])
        rhs = 2.0 * m.predict(a[None]) + 3.0 * m.predict(b[None])
        self.assertTrue(torch.allclose(lhs, rhs, atol=1e-5))

    def test_zero_input_zero_output(self):
        X = torch.randn(self.N, self.d, dtype=torch.float64)
        Y = torch.randn(self.N, self.d, dtype=torch.float64)
        m = LowRankSlowValue(self.r).fit(X, Y, X)
        z = torch.zeros(1, self.d, dtype=torch.float64)
        self.assertTrue(torch.allclose(m.predict(z), torch.zeros(1, self.d, dtype=torch.float64)))
        self.assertTrue(torch.allclose(m.read_compensation(z), torch.zeros(1, self.d, dtype=torch.float64)))

    def test_exact_recovery_when_values_are_linear_in_prev_key(self):
        # 若 v = κ_prev W（W 为秩 r 以内），则截断后的 M_v 精确恢复，残差为零（数值稳定性）。
        torch.manual_seed(1)
        L0 = torch.randn(self.d, self.r, dtype=torch.float64); R0 = torch.randn(self.r, self.d, dtype=torch.float64)
        W = L0 @ R0
        prev = torch.randn(self.N, self.d, dtype=torch.float64)
        vals = prev @ W
        m = LowRankSlowValue(self.r).fit(prev, vals, prev)
        res = m.residual(prev, vals)
        # 阈值 1e-2：岭回归的正则化（eps=1e-3 × 平均对角）引入约 1e-3 量级的偏差
        self.assertLess(float(res.norm() / vals.norm()), 1e-2)

    def test_residual_decode_identity(self):
        # 解码恒等式：v = r + M_v κ_prev（与写入的残差一致）。
        torch.manual_seed(2)
        prev = torch.randn(50, self.d, dtype=torch.float64)
        vals = torch.randn(50, self.d, dtype=torch.float64)
        m = LowRankSlowValue(self.r).fit(prev, vals, prev)
        r = m.residual(prev, vals)
        self.assertTrue(torch.allclose(r + m.predict(prev), vals, atol=1e-10))


if __name__ == "__main__":
    unittest.main()
