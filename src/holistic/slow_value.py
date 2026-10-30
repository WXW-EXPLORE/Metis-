"""慢层预测器（P1，低秩，离线拟合并冻结）。设计：docs/design_P1_slow_layer.md §2、§8。

M_v : 前驱键 -> 值 的线性预测（秩 r）。B : 当前键 -> 前驱键 的线性预测（秩 r）。
拟合：岭回归（闭式）得到满秩解，再截断到秩 r（SVD）。拟合后冻结，不进入梯度。
写入：残差 r_t = v_t − M_v κ_{t−1}；读出补偿：M_v (B q)。
"""
import torch


def _ridge(X, Y, eps=1e-3):
    """X: (N,d)，Y: (N,dv)。返回 W: (d,dv)，使 X W ≈ Y。"""
    d = X.shape[1]
    G = X.T @ X
    reg = eps * torch.trace(G) / d
    return torch.linalg.solve(G + reg * torch.eye(d, dtype=G.dtype, device=G.device), X.T @ Y)


def _truncate(W, r):
    """截断到秩 r，返回因子 (L, R)，使 W ≈ L @ R，L: (d,r)，R: (r,dv)。"""
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    r = min(r, S.shape[0])
    L = U[:, :r] * S[:r][None]
    R = Vh[:r]
    return L, R


class LowRankSlowValue:
    """冻结的低秩慢层：M_v ≈ Mv_L @ Mv_R，B ≈ B_L @ B_R。"""

    def __init__(self, rank):
        self.rank = int(rank)
        self.Mv = None   # (L, R)
        self.B = None    # (L, R)

    @torch.no_grad()
    def fit(self, prev_keys, values, cur_keys):
        """prev_keys, cur_keys, values: (N,d)、(N,d)、(N,dv)。prev_keys[i] 为 cur_keys[i] 的前驱键。"""
        W_mv = _ridge(prev_keys.double(), values.double())
        W_b = _ridge(cur_keys.double(), prev_keys.double())
        dt = prev_keys.dtype  # 因子保持输入精度（与模型的 fp32 一致时为 fp32）
        self.Mv = tuple(t.to(dt) for t in _truncate(W_mv.to(dt), self.rank))
        self.B = tuple(t.to(dt) for t in _truncate(W_b.to(dt), self.rank))
        return self

    @property
    def params(self):
        """额外参数量（两个低秩因子）。"""
        if self.Mv is None:
            return 0
        return sum(t.numel() for t in (*self.Mv, *self.B))

    def predict(self, prev_keys):
        """M_v 的预测：prev_keys (N,d) -> (N,dv)。"""
        L, R = self.Mv
        return (prev_keys @ L) @ R

    def backward(self, cur_keys):
        """后向键预测：cur_keys (N,d) -> 估计的前驱键 (N,d)。"""
        L, R = self.B
        return (cur_keys @ L) @ R

    def residual(self, prev_keys, values):
        """写入的残差 r = v − M_v κ_prev。"""
        return values - self.predict(prev_keys)

    def read_compensation(self, queries):
        """读出补偿 M_v (B q)，与载体读出相加（分母之前）。"""
        return self.predict(self.backward(queries))
