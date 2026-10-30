"""P1 慢层（可训练，低秩，谱范数有界）。设计：docs/design_P1_slow_layer.md §9。

M_v : 前一个键 -> 值（写入时的预测，残差 r = v − M_v κ_prev 进入快层）。
B   : 查询 -> 前一个键（读出补偿 M_v (B q)）。
两者均为低秩因子乘积，通过 QR 重参数化保证谱范数 ≤ 1。初始化为零预测器（R = 0），使 P1 在初始化时与 P0 一致。
"""
import torch
import torch.nn as nn


class SlowPredictor(nn.Module):
    def __init__(self, d, dv, rank):
        super().__init__()
        self.d, self.dv, self.rank = d, dv, rank
        self.Lv = nn.Parameter(torch.randn(d, rank) / d ** 0.5)
        self.Rv = nn.Parameter(torch.zeros(rank, dv))
        self.Lb = nn.Parameter(torch.randn(d, rank) / d ** 0.5)
        self.Rb = nn.Parameter(torch.zeros(rank, d))
        self.enabled = True  # 评测消融用：False 时预测与读出补偿均为零（E047 §0.7）

    @staticmethod
    def _bounded(L, R):
        """返回 L'、R 使 ‖L' R‖₂ ≤ 1。L = Q T（QR），‖L R‖₂ = ‖T R‖₂。"""
        _, T = torch.linalg.qr(L)
        s = torch.linalg.matrix_norm(T @ R, ord=2)
        return L / torch.clamp(s, min=1.0)

    def predict(self, prev_keys):
        """M_v 预测：(…, d) -> (…, dv)。参数为 fp32，计算在参数精度下进行，输出转回输入精度。"""
        if not self.enabled:
            return torch.zeros_like(prev_keys)
        L = self._bounded(self.Lv, self.Rv)
        x = prev_keys.to(L.dtype)
        return ((x @ L) @ self.Rv).to(prev_keys.dtype)

    def backward(self, queries):
        """B：(…, d) -> (…, d)（估计的前一个键空间）。"""
        if not self.enabled:
            return torch.zeros_like(queries)
        L = self._bounded(self.Lb, self.Rb)
        x = queries.to(L.dtype)
        return ((x @ L) @ self.Rb).to(queries.dtype)

    def read_compensation(self, queries):
        return self.predict(self.backward(queries))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def install_slow(model, rank, d=None, context="token"):
    """为每个记忆层挂上慢层（存放于 hyper_memory 上，由 freeze_backbone 解冻）。返回层数。
    context："token"（P1 原行为：前一 token 的键）或 "chunk"（E047 §0.3：前一 chunk 的平均单位键）。"""
    assert context in ("token", "chunk"), context
    n = 0
    for block in model.model.metis_blocks:
        lm = block.local_memory
        hm = getattr(block, "hyper_memory", None)
        if lm is None or hm is None:
            continue
        kv = lm.kv_dim
        dev = hm.W_k.weight.device
        hm.slow = SlowPredictor(kv, kv, rank).to(dev)
        hm._slow_aux = []
        hm._slow_last = None
        hm._slow_context = context
        # 读出路径通过非注册引用访问（避免重复注册参数）
        object.__setattr__(lm, "_slow_ref", hm.slow)
        lm._slow_hm = hm
        n += 1
    return n


def pop_aux(model):
    """取出并清空本 episode 的规律项：各层、各 chunk 的平均（保留梯度；与 chunk 数无关）。无记录时返回 None。"""
    items = []
    for block in model.model.metis_blocks:
        hm = getattr(block, "hyper_memory", None)
        if hm is None or not hasattr(hm, "_slow_aux"):
            continue
        items.extend(hm._slow_aux)
        hm._slow_aux = []
    if not items:
        return None
    return torch.stack(items).mean()


def set_slow_enabled(model, flag):
    """对模型内所有慢层开启/关闭预测（消融用）。"""
    for block in model.model.metis_blocks:
        hm = getattr(block, "hyper_memory", None)
        if hm is not None and getattr(hm, "slow", None) is not None:
            hm.slow.enabled = flag


def load_slow_init(model, path, freeze_M=False):
    """从阶段 A 的文件加载 Lv、Rv（M_v）；Lb、Rb 保持初始化。freeze_M=True 时冻结 M_v（E047 冻结对照）。"""
    import torch as _t
    state = _t.load(path, map_location="cpu", weights_only=True)
    n = 0
    for block in model.model.metis_blocks:
        hm = getattr(block, "hyper_memory", None)
        if hm is None or getattr(hm, "slow", None) is None:
            continue
        sl = hm.slow
        dev = sl.Lv.device
        with _t.no_grad():
            sl.Lv.copy_(state[f"{n}.Lv"].to(dev)); sl.Rv.copy_(state[f"{n}.Rv"].to(dev))
        if freeze_M:
            sl.Lv.requires_grad_(False); sl.Rv.requires_grad_(False)
        n += 1
    assert len(state) == 2 * n, f"slow init has {len(state) // 2} layers, model has {n}"
    return n


def save_slow_state(model, path):
    """保存各层的 M_v（Lv、Rv），键为层序号（与 load_slow_init 对应）。"""
    state = {}
    n = 0
    for block in model.model.metis_blocks:
        hm = getattr(block, "hyper_memory", None)
        if hm is None or getattr(hm, "slow", None) is None:
            continue
        state[f"{n}.Lv"] = hm.slow.Lv.detach().cpu()
        state[f"{n}.Rv"] = hm.slow.Rv.detach().cpu()
        n += 1
    torch.save(state, path)
    return n
