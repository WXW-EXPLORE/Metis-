"""E047 单元测试：chunk 预测上下文、充分统计量恒等式、消融开关、初始化加载。设计：docs/design_E047_pg19_slow.md §0。"""
import sys, tempfile, unittest, types
from pathlib import Path
import torch
import torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import holistic.rls_metis as R  # noqa: E402
from holistic.slow_layer import SlowPredictor, load_slow_init, set_slow_enabled  # noqa: E402


class _LocalMem:
    def __init__(self):
        self._p0_scale = 1.0
        self._state = None

    def rls_state(self):
        return self._state, self._P, self._key_state

    def rls_set(self, M, P, z):
        self._state, self._P, self._key_state = M, P, z


class TestSufficientStatistics(unittest.TestCase):
    def test_closed_form_equals_per_token_sum(self):
        torch.manual_seed(0)
        T, kv = 37, 12
        v = torch.randn(T, kv, dtype=torch.float64)
        sel = (torch.rand(T) > 0.3).double()
        p = torch.randn(kv, dtype=torch.float64)
        direct = (sel * (v - p).pow(2).sum(-1) / v.pow(2).sum(-1)).sum()
        vn2 = v.pow(2).sum(-1)
        u = ((v / vn2[:, None]) * sel[:, None]).sum(0)
        s = (sel / vn2).sum()
        n = sel.sum()
        closed = n - 2 * (p * u).sum() + p.pow(2).sum() * s
        self.assertTrue(torch.allclose(direct, closed, atol=1e-10))


class TestDisableSwitch(unittest.TestCase):
    def test_disabled_predictor_returns_zero_for_predict_and_read(self):
        torch.manual_seed(1)
        m = SlowPredictor(10, 10, 2)
        with torch.no_grad():
            m.Rv.normal_(); m.Rb.normal_()
        x = torch.randn(4, 10)
        self.assertGreater(float(m.predict(x).abs().sum()), 0.0)
        m.enabled = False
        self.assertTrue(torch.equal(m.predict(x), torch.zeros_like(x)))
        self.assertTrue(torch.equal(m.read_compensation(x), torch.zeros_like(x)))


class _FakeBlock:
    def __init__(self, slow):
        self.hyper_memory = types.SimpleNamespace(slow=slow)


class _FakeModel:
    def __init__(self, slows):
        self.model = types.SimpleNamespace(metis_blocks=[_FakeBlock(s) for s in slows])


class TestInitRoundtrip(unittest.TestCase):
    def test_save_then_load_restores_M_and_freezes(self):
        torch.manual_seed(2)
        src = [SlowPredictor(8, 8, 2) for _ in range(2)]
        for s in src:
            with torch.no_grad():
                s.Rv.normal_()
        state = {}
        for i, s in enumerate(src):
            state[f"{i}.Lv"] = s.Lv.detach().clone(); state[f"{i}.Rv"] = s.Rv.detach().clone()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "init.pt"
            torch.save(state, path)
            dst = [SlowPredictor(8, 8, 2) for _ in range(2)]
            n = load_slow_init(_FakeModel(dst), path, freeze_M=True)
        self.assertEqual(n, 2)
        x = torch.randn(3, 8)
        for a, b in zip(src, dst):
            self.assertTrue(torch.allclose(a.predict(x), b.predict(x), atol=1e-6))
            self.assertFalse(b.Lv.requires_grad)
            self.assertFalse(b.Rv.requires_grad)
            self.assertTrue(b.Lb.requires_grad)

    def test_set_enabled_switches_all_layers(self):
        slows = [SlowPredictor(4, 4, 1) for _ in range(3)]
        set_slow_enabled(_FakeModel(slows), False)
        self.assertTrue(all(not s.enabled for s in slows))
        set_slow_enabled(_FakeModel(slows), True)
        self.assertTrue(all(s.enabled for s in slows))


class TestChunkContextWritePath(unittest.TestCase):
    def _run(self, context):
        torch.manual_seed(3)
        H, kv, r = 8, 6, 2
        mod = nn.Module()
        mod.W_k = nn.Linear(H, kv, bias=False)
        mod.W_v = nn.Linear(H, kv, bias=False)
        mod.slow = SlowPredictor(kv, kv, r)
        with torch.no_grad():
            mod.slow.Rv.normal_()
        mod._slow_aux = []; mod._slow_last = None; mod._slow_context = context
        lm = _LocalMem()
        captured = []
        orig = R.rls_commit_update

        def fake_commit(M, P, z, kappa, v, w, lam, p_max=None):
            captured.append((kappa.detach(), v.detach()))
            return M, P, z

        R.rls_commit_update = fake_commit
        try:
            h1 = torch.randn(1, 4, H); h2 = torch.randn(1, 4, H)
            w = torch.ones(1, 4)
            apply = R._rls_apply(mod, 0.9, kv)
            apply(h1, w, lm)
            apply(h2, w, lm)
        finally:
            R.rls_commit_update = orig
        return mod, captured, h1, h2

    def test_chunk_context_uses_previous_chunk_mean_key_for_all_tokens(self):
        mod, captured, h1, h2 = self._run("chunk")
        kv = mod.W_v.out_features
        kn1 = torch.nn.functional.normalize(mod.W_k(h1), dim=-1)          # 单位键
        pred2 = mod.W_v(h2) - captured[1][1]
        self.assertTrue(torch.allclose(pred2, pred2[:, :1].expand_as(pred2), atol=1e-6))   # 同一 chunk 内常数
        expect = mod.slow.predict(kn1.mean(dim=1, keepdim=True).detach())
        self.assertTrue(torch.allclose(pred2[:, :1], expect, atol=1e-5))

    def test_first_chunk_has_no_context(self):
        mod, captured, h1, _ = self._run("chunk")
        self.assertTrue(torch.allclose(captured[0][1], mod.W_v(h1), atol=1e-6))

    def test_token_context_is_not_constant_within_chunk(self):
        mod, captured, h1, h2 = self._run("token")
        pred2 = mod.W_v(h2) - captured[1][1]
        self.assertFalse(torch.allclose(pred2, pred2[:, :1].expand_as(pred2), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
