"""E041 单元测试：install_rls 的先验 P0 缩放生效，默认 1.0 与修订前一致。"""
import sys, unittest
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from holistic import rls_metis as R  # noqa: E402


class _LM:
    kv_dim = 8
    num_kv_groups = 1


class TestP0Scale(unittest.TestCase):
    def test_default_and_scaled_prior(self):
        lm = _LM()
        R._ensure_rls_state(lm, 1, 8, "cpu")
        self.assertTrue(torch.allclose(lm._P[0], 8 * torch.eye(8)))
        lm2 = _LM(); lm2._p0_scale = 0.1
        R._ensure_rls_state(lm2, 1, 8, "cpu")
        self.assertTrue(torch.allclose(lm2._P[0], 0.8 * torch.eye(8)))


if __name__ == "__main__":
    unittest.main()
