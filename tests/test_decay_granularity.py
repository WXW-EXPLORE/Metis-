"""E039 单元测试：逐 token RLS 的块形式与逐 token 调用 rls_commit_update（lam = lam_t）一致（fp64）。
设计：docs/design_E039_decay_granularity.md §3。"""
import sys
import unittest
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/E039_decay_granularity"))
from run_gran import rls_tok_commit  # noqa: E402


def seq_rls_fp64(M, P, z, kap, v, lam):
    """参考：逐 token 的 RLS 递推（fp64，无上界），与 rls_commit_update 的信息形式等价。"""
    Lam = torch.linalg.inv(P[0]); b = Lam @ M[0]; zz = z[0].clone()
    for i in range(kap.shape[1]):
        k = kap[0, i:i + 1].T                       # (d,1)
        Lam = lam * Lam + k @ k.T
        b = lam * b + k @ v[0, i:i + 1]
        zz = lam * zz + k
    Pn = torch.linalg.inv(Lam)
    return (Pn @ b)[None], Pn[None], zz[None]


class TestDecayGranularity(unittest.TestCase):
    def test_block_equals_sequential_single_token(self):
        torch.manual_seed(0)
        d, dv, n = 6, 4, 5
        kv, lam_t, pmax = float(d), 0.93, float(d * d)
        kap = torch.nn.functional.normalize(torch.randn(1, n, d, dtype=torch.float64), dim=-1) / d ** 0.5
        v = torch.randn(1, n, dv, dtype=torch.float64)
        P0 = (kv * torch.eye(d, dtype=torch.float64))[None]
        M0, z0 = torch.zeros(1, d, dv, dtype=torch.float64), torch.zeros(1, d, 1, dtype=torch.float64)
        Mb, Pb, zb = rls_tok_commit(M0, P0.clone(), z0, kap, v, lam_t, pmax)
        M, P, z = seq_rls_fp64(M0, P0.clone(), z0, kap, v, lam_t)
        self.assertLess(float((Mb - M).norm() / M.norm()), 1e-6)
        self.assertLess(float((Pb - P).norm() / P.norm()), 1e-6)
        self.assertLess(float((zb - z).norm() / z.norm().clamp_min(1e-12)), 1e-6)

    def test_n1_chunk_equals_chunk_rls_with_same_lambda(self):
        torch.manual_seed(1)
        d, dv = 5, 3
        kap = torch.nn.functional.normalize(torch.randn(1, 1, d, dtype=torch.float64), dim=-1) / d ** 0.5
        v = torch.randn(1, 1, dv, dtype=torch.float64)
        P0 = (d * torch.eye(d, dtype=torch.float64))[None]
        M0, z0 = torch.zeros(1, d, dv, dtype=torch.float64), torch.zeros(1, d, 1, dtype=torch.float64)
        Mb, _, _ = rls_tok_commit(M0, P0.clone(), z0, kap, v, 0.9, float(d * d))
        Mc, _, _ = seq_rls_fp64(M0, P0.clone(), z0, kap, v, 0.9)
        self.assertLess(float((Mb - Mc).norm() / Mc.norm().clamp_min(1e-12)), 1e-6)


if __name__ == "__main__":
    unittest.main()
