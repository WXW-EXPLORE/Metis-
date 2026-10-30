"""E037 异常诊断（不作为结论）：同一写入流，比较 fp32（模型实现）与 fp64 的 P、Λ 正定性。"""
import sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import holistic.rls_metis as R  # noqa: E402
DEV = "cuda"
data = torch.load("/hy-tmp/e028_keys.pt", mmap=True, weights_only=False, map_location="cpu")
kv = data["kv"]; W = data["data"]["fit"]; li = 0; d = kv

def run(dtype, nsteps):
    M = torch.zeros(1, d, d, device=DEV, dtype=dtype); P = (kv * torch.eye(d, device=DEV, dtype=dtype))[None].clone()
    z = torch.zeros(1, d, 1, device=DEV, dtype=dtype)
    step = 0
    for ep in W:
        for c in ep["chunks"]:
            k, v = c[li]
            K, V = k.to(DEV, dtype), v.to(DEV, dtype)
            n = K.shape[0]
            if dtype == torch.float64:
                # 与 rls_commit_update 相同的块形式，但全程 fp64（不做 float() 转换）
                lam = 0.9
                Lam0 = torch.linalg.inv(P[0]); b0 = Lam0 @ M[0]
                kap = K / kv ** 0.5
                Lam = lam * Lam0 + kap.T @ kap
                b = lam * b0 + kap.T @ V
                Pn = torch.linalg.inv(Lam)
                Pd = Pn.detach(); mu, Vv = torch.linalg.eigh(Pd)
                Pc = (Vv * mu.clamp(max=kv * kv)[..., None, :]) @ Vv.transpose(-1, -2)
                Pc = 0.5 * (Pc + Pc.transpose(-1, -2))
                P = Pc[None]
                M = (Pn @ b)[None]
                z = (lam * z + kap.sum(0)[None, :, None])
            else:
                M, P, z = R.rls_commit_update(M, P, z, (K / kv ** 0.5)[None], V[None], torch.ones(1, n, device=DEV), 0.9, p_max=kv * kv)
            step += 1
            if step in (25, 50, 75, 100) or step == nsteps:
                ev = torch.linalg.eigvalsh(P[0].double()); evL = torch.linalg.eigvalsh(torch.linalg.inv(P[0].double()))
                print(f"{str(dtype):14s} step {step:4d} eig(P) min {ev.min():.3e} max {ev.max():.3e} neg {(ev<0).sum().item()}  eig(Lam) min {evL.min():.3e}", flush=True)
            if step >= nsteps:
                return

run(torch.float32, 100)
run(torch.float64, 100)
