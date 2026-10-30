"""P1 前置检查（真实键，载体外）：低秩慢层对值的预测能力（拟合 fit，评测 tune）。不作为结论。"""
import sys, json
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from holistic.slow_value import LowRankSlowValue  # noqa: E402
DEV = "cuda"
data = torch.load("/hy-tmp/e028_keys.pt", mmap=True, weights_only=False, map_location="cpu")
kv = data["kv"]
def pairs(eps, li):
    P, V, C = [], [], []
    for ep in eps:
        for c in ep["chunks"]:
            k, v = c[li]
            k = k.float().to(DEV); v = v.float().to(DEV)
            prev = torch.cat([torch.zeros(1, kv, device=DEV), k[:-1]], 0)
            P.append(prev); V.append(v); C.append(k)
    return torch.cat(P), torch.cat(V), torch.cat(C)
res = {}
for li, blk in [(0, 3), (4, 19)]:
    Pf, Vf, Cf = pairs(data["data"]["fit"], li)
    Pt, Vt, Ct = pairs(data["data"]["tune"], li)
    row = {}
    for r in [kv, 64, 16]:
        m = LowRankSlowValue(r).fit(Pf, Vf, Cf)
        res_t = m.residual(Pt, Vt)
        row[str(r)] = {"rel_resid_tune": float(res_t.norm() / Vt.norm()), "params": m.params}
    row["zero_predictor_rel"] = 1.0
    res[str(blk)] = row
    print(blk, {k: (round(v["rel_resid_tune"], 4) if isinstance(v, dict) else v) for k, v in row.items()}, flush=True)
Path(ROOT / "experiments/P1_slow_check/result.json").write_text(json.dumps(res, indent=1))
