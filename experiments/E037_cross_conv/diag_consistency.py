"""E037 §6 诊断：fp32（模型实现）与 fp64（本脚本）的状态差随 chunk 数的变化。不作为结论。"""
import sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/E037_cross_conv"))
from holistic.rls_metis import rls_commit_update as fp32_step  # noqa: E402
from run_cross import rls_step_fp64  # noqa: E402
DEV = "cuda"; LAM = 0.9
data = torch.load("/hy-tmp/e028_keys.pt", mmap=True, weights_only=False, map_location="cpu")
kv = data["kv"]; W = data["data"]["fit"]; li = 0; d = kv
M32 = torch.zeros(1, d, d, device=DEV); P32 = (kv * torch.eye(d, device=DEV))[None].clone(); z32 = torch.zeros(1, d, 1, device=DEV)
M64 = torch.zeros(1, d, d, device=DEV, dtype=torch.float64); P64 = (kv * torch.eye(d, device=DEV, dtype=torch.float64))[None].clone(); z64 = torch.zeros(1, d, 1, device=DEV, dtype=torch.float64)
cnt = 0
for ep in W[:2]:
    for c in ep["chunks"]:
        k, v = c[li]
        K, V = k.float().to(DEV), v.float().to(DEV)
        kap = (K / kv ** 0.5)[None]
        M32, P32, z32 = fp32_step(M32, P32, z32, kap, V[None], torch.ones(1, K.shape[0], device=DEV), LAM, p_max=kv * kv)
        M64, P64, z64 = rls_step_fp64(M64, P64, z64, kap, V[None], LAM, kv * kv)
        cnt += 1
        if cnt in (1, 2, 3, 5, 10, 15, 20):
            rel = float((M32.double() - M64).norm() / M64.norm())
            print(f"chunk {cnt:3d}  rel diff M {rel:.3e}   |M64| {float(M64.norm()):.3e}   eig(P64) min {float(torch.linalg.eigvalsh(P64[0]).min()):.3e}", flush=True)
        if cnt >= 20:
            raise SystemExit
