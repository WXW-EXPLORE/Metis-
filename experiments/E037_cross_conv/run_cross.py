"""E037：跨对话泛化检索（载体级，不训练）。设计：docs/design_E037_cross_conv.md"""
import argparse, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from holistic.rls_metis import rls_commit_update  # noqa: E402

DEV = "cuda"
LAM_R, BETA = 0.9, 3.0
VARIANTS = ["R", "L9", "L1"]
CAL_CONV, EVAL_CONV = "locomo_conv-42", "locomo_conv-43"


def conv_of(ep):
    return ep["episode_id"].split("__")[0]


def rls_step_fp64(M, P, z, kap, V, lam, pmax):
    """与 holistic.rls_metis.rls_commit_update 相同的块形式，全程 fp64（见 §6 修订）。"""
    M, P, z = M.double(), P.double(), z.double()
    kap, V = kap.double(), V.double()
    Lam0 = torch.linalg.inv(P[0]); b0 = Lam0 @ M[0]
    Lam = lam * Lam0 + kap[0].T @ kap[0]
    b = lam * b0 + kap[0].T @ V[0]
    Pn = torch.linalg.inv(Lam)
    Pd = Pn.detach(); mu, Vv = torch.linalg.eigh(Pd)
    Pc = (Vv * mu.clamp(max=pmax)[..., None, :]) @ Vv.transpose(-1, -2)
    Pc = 0.5 * (Pc + Pc.transpose(-1, -2))
    M_new = (Pn @ b)[None]
    z_new = lam * z + kap.sum(1)[..., None]
    return M_new, Pc[None], z_new


def stream_write(episodes, layer, variant, kv):
    """按顺序写入所有 episode（不重置状态）。返回最终状态与增益统计。"""
    d = kv
    if variant == "R":
        M = torch.zeros(1, d, d, device=DEV, dtype=torch.float64)
        P = (kv * torch.eye(d, device=DEV, dtype=torch.float64))[None].clone()
        z = torch.zeros(1, d, 1, device=DEV, dtype=torch.float64)
        trP0 = float(torch.diagonal(P[0]).sum())
    else:
        M = torch.zeros(d, d, device=DEV)
        lam = 1.0 if variant == "L1" else 0.9
    for ep in episodes:
        for c in ep["chunks"]:
            k, v = c[layer]
            K, V = k.float().to(DEV), v.float().to(DEV)
            n = K.shape[0]
            if n == 0:
                continue
            if variant == "R":
                M, P, z = rls_step_fp64(M, P, z, (K / kv ** 0.5)[None], V[None], LAM_R, kv * kv)
            else:
                E = V - K @ M
                M = lam * M + (BETA / n) * (K.T @ E)
    stats = {}
    if variant == "R":
        stats["trP_ratio"] = float(torch.diagonal(P[0]).sum()) / trP0
        stats["min_eig_P"] = float(torch.linalg.eigvalsh(P[0]).min())
        M = M[0].float()
    return M, stats

def consistency_check(episodes, layer, kv):
    """第 1 个 chunk：fp32（模型实现）与 fp64 的 M 相对差应 < 1e-3（§6 修订：单步等价性）。"""
    from holistic.rls_metis import rls_commit_update as fp32_step
    d = kv
    M32 = torch.zeros(1, d, d, device=DEV); P32 = (kv * torch.eye(d, device=DEV))[None].clone(); z32 = torch.zeros(1, d, 1, device=DEV)
    M64 = torch.zeros(1, d, d, device=DEV, dtype=torch.float64); P64 = (kv * torch.eye(d, device=DEV, dtype=torch.float64))[None].clone(); z64 = torch.zeros(1, d, 1, device=DEV, dtype=torch.float64)
    cnt = 0
    for ep in episodes:
        for c in ep["chunks"]:
            k, v = c[layer]
            K, V = k.float().to(DEV), v.float().to(DEV)
            kap = (K / kv ** 0.5)[None]
            M32, P32, z32 = fp32_step(M32, P32, z32, kap, V[None], torch.ones(1, K.shape[0], device=DEV), LAM_R, p_max=kv * kv)
            M64, P64, z64 = rls_step_fp64(M64, P64, z64, kap, V[None], LAM_R, kv * kv)
            cnt += 1
            if cnt == 1:
                return float((M32.double() - M64).norm() / M64.norm())
    return float((M32.double() - M64).norm() / M64.norm())


def keys_values(episodes, layer):
    Ks, Vs = [], []
    for ep in episodes:
        for c in ep["chunks"]:
            k, v = c[layer]
            Ks.append(k.float().to(DEV)); Vs.append(v.float().to(DEV))
    return torch.cat(Ks), torch.cat(Vs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="/hy-tmp/e028_keys.pt")
    ap.add_argument("--max_episodes", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "experiments/E037_cross_conv/result.json"))
    args = ap.parse_args()
    data = torch.load(args.keys, mmap=True, weights_only=False, map_location="cpu")
    kv = data["kv"]
    W = data["data"]["fit"]
    tune = data["data"]["tune"]
    cal = [e for e in tune if conv_of(e) == CAL_CONV]
    ev = [e for e in tune if conv_of(e) == EVAL_CONV]
    recent = W[-2:]
    if args.max_episodes:
        W, cal, ev = W[: args.max_episodes], cal[: args.max_episodes], ev[: args.max_episodes]
        recent = W[-2:]
    print(f"write episodes {len(W)}, calib {len(cal)} ({CAL_CONV}), eval {len(ev)} ({EVAL_CONV}), recent {len(recent)}", flush=True)
    result = {"blocks": data["blocks"], "beta": BETA, "lam_R": LAM_R, "precision_R": "float64", "layers": {}}
    rel = consistency_check(W, 0, kv)
    print(f"fp32-vs-fp64 relative state difference after 20 chunks: {rel:.3e}", flush=True)
    result["consistency_rel_diff_20chunks"] = rel
    if not rel < 1e-3:
        raise SystemExit("consistency check failed (section 6)")

    for li, blk in enumerate(data["blocks"]):
        cal_K, cal_V = keys_values(cal, li)
        ev_K, ev_V = keys_values(ev, li)
        rec_K, rec_V = keys_values(recent, li)
        per_var = {}
        for v in VARIANTS:
            M, st = stream_write(W, li, v, kv)
            a_cal = float((cal_K @ M * cal_V).sum() / (cal_K @ M).pow(2).sum().clamp_min(1e-12))
            pe = ev_K @ M; pr = rec_K @ M
            a_rec = float((pr * rec_V).sum() / pr.pow(2).sum().clamp_min(1e-12))
            e_cross = ((a_cal * pe - ev_V).norm(dim=-1) / ev_V.norm(dim=-1).clamp_min(1e-12))
            e_rec = ((a_rec * pr - rec_V).norm(dim=-1) / rec_V.norm(dim=-1).clamp_min(1e-12))
            per_var[v] = {"cross": float(e_cross.median()), "recent": float(e_rec.median()),
                          "a_cal": a_cal, "a_recent": a_rec, **st}
        result["layers"][str(blk)] = per_var
        print(f"layer {blk}: " + "  ".join(f"{v} cross {per_var[v]['cross']:.4f} recent {per_var[v]['recent']:.4f}"
                                          for v in VARIANTS), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
