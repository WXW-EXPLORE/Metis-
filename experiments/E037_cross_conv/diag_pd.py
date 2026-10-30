"""E037 异常诊断（不作为结论）：第 3 层连续写入流中 RLS 的 P、Λ 特征值随提交的变化。"""
import sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from holistic.rls_metis import rls_commit_update  # noqa: E402
DEV = "cuda"
data = torch.load("/hy-tmp/e028_keys.pt", mmap=True, weights_only=False, map_location="cpu")
kv = data["kv"]; W = data["data"]["fit"]
d = kv
M = torch.zeros(1, d, d, device=DEV); P = (kv * torch.eye(d, device=DEV))[None].clone(); z = torch.zeros(1, d, 1, device=DEV)
li = 0
rows = []
step = 0
for ep in W:
    for c in ep["chunks"]:
        k, v = c[li]
        K, V = k.float().to(DEV), v.float().to(DEV)
        n = K.shape[0]
        M, P, z = rls_commit_update(M, P, z, (K / kv ** 0.5)[None], V[None], torch.ones(1, n, device=DEV), 0.9, p_max=kv * kv)
        step += 1
        if step % 25 == 0 or step < 6:
            ev = torch.linalg.eigvalsh(P[0].double())
            Lam = torch.linalg.inv(P[0].double())
            evL = torch.linalg.eigvalsh(Lam)
            rows.append((step, float(ev.min()), float(ev.max()), float(evL.min()), float(evL.max()), int((ev < 0).sum()), float(M.abs().max())))
            print(f"step {step:4d}  eig(P) min {ev.min():.3e} max {ev.max():.3e}  eig(Lam) min {evL.min():.3e} max {evL.max():.3e}  neg_P {(ev<0).sum().item():4d}  |M|max {M.abs().max():.3e}", flush=True)
        if step >= 400:
            raise SystemExit
