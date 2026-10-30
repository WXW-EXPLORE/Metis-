"""E039：遗忘的时间粒度（载体级，不训练）。设计：docs/design_E039_decay_granularity.md"""
import argparse, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from holistic.rls_metis import rls_commit_update  # noqa: E402

DEV = "cuda"
LAM_CHUNK = 0.9
BETA = 3.0
AGES = [0, 1, 2, 4]
KEYS = ["R_chunk", "R_tok", "L_chunk", "L_tok"]


def lam_tok_from(n_bar):
    return LAM_CHUNK ** (1.0 / n_bar)


def rls_tok_commit(M, P, z, kap, v, lam_t, pmax):
    """逐 token RLS 的块形式：chunk 内第 i 个 token 的权重 lam_t^(n-1-i)，旧信息乘 lam_t^n（精确）。
    M,P,z 形状同 rls_commit_update（batch=1）。kap: (1,n,d)，v: (1,n,dv)。"""
    n = kap.shape[1]
    idx = torch.arange(n, device=kap.device, dtype=kap.dtype)  # 保留输入精度（测试用 fp64，流水线用 fp32）
    w = (lam_t ** (n - 1 - idx))[None]                   # (1, n)
    lam_c = lam_t ** n
    Lam0 = torch.linalg.inv(P); b0 = Lam0 @ M
    Lam = lam_c * Lam0 + torch.einsum("bt,btj,btk->bjk", w, kap, kap)
    b = lam_c * b0 + torch.einsum("bt,btj,btv->bjv", w, kap, v)
    P_new = torch.linalg.inv(Lam)
    Pd = P_new.detach(); mu, V = torch.linalg.eigh(Pd)
    P_clip = (V * mu.clamp(max=pmax)[..., None, :]) @ V.transpose(-1, -2)
    P_clip = 0.5 * (P_clip + P_clip.transpose(-1, -2))
    P_new = P_new + (P_clip - Pd)
    M_new = P_new @ b
    z_new = lam_c * z + torch.einsum("bt,btj->bj", w, kap)[..., None]
    return M_new, P_new, z_new


def simulate(chunks, variant, kv, lam_t):
    """chunks: 列表 (K, V)，每个 (n,d)/(n,dv)。返回每次提交后的状态列表。"""
    d = kv
    states = []
    if variant.startswith("R"):
        M = torch.zeros(1, d, d, device=DEV); P = (kv * torch.eye(d, device=DEV))[None].clone()
        z = torch.zeros(1, d, 1, device=DEV)
        for K, V in chunks:
            n = K.shape[0]
            kap = (K / kv ** 0.5)[None]
            if variant == "R_chunk":
                M, P, z = rls_commit_update(M, P, z, kap, V[None], torch.ones(1, n, device=DEV), LAM_CHUNK, p_max=kv * kv)
            else:
                M, P, z = rls_tok_commit(M, P, z, kap, V[None], lam_t, kv * kv)
            states.append(M[0])
    else:
        M = torch.zeros(d, d, device=DEV)
        for K, V in chunks:
            n = K.shape[0]
            if variant == "L_chunk":
                E = V - K @ M
                M = LAM_CHUNK * M + (BETA / n) * (K.T @ E)
            else:
                # 块近似：误差相对 chunk 起点状态；遗忘与权重按 token 分布（见设计 §5）
                idx = torch.arange(n, device=DEV, dtype=K.dtype)
                w = lam_t ** (n - 1 - idx)
                E = V - K @ M
                M = (lam_t ** n) * M + (BETA / n) * ((K * w[:, None]).T @ E)
            states.append(M)
    return states


def load_chunks(ep, layer):
    return [(k.float().to(DEV), v.float().to(DEV)) for k, v in (c[layer] for c in ep["chunks"])]


def read_pairs(chunks, states):
    for c in range(len(chunks)):
        for j in AGES:
            if c - j >= 0:
                Kc, Vc = chunks[c - j]
                yield j, Kc @ states[c], Vc


def mean_median(err_by_age):
    vals = [float(torch.cat(v).median()) for v in err_by_age.values() if v]
    return sum(vals) / len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="/hy-tmp/e028_keys.pt")
    ap.add_argument("--max_episodes", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "experiments/E039_decay_granularity/result.json"))
    args = ap.parse_args()
    data = torch.load(args.keys, mmap=True, weights_only=False, map_location="cpu")
    kv = data["kv"]
    fit, tune = data["data"]["fit"], data["data"]["tune"]
    if args.max_episodes:
        fit, tune = fit[: args.max_episodes], tune[: args.max_episodes]
    layer_ids = list(range(len(data["blocks"])))

    # n̄：fit 划分上 chunk 的平均 token 数（所有层相同，取第 0 个记忆层的 chunk 长度）
    lens = [c[0][0].shape[0] for ep in fit for c in ep["chunks"]]
    n_bar = sum(lens) / len(lens)
    lam_t = lam_tok_from(n_bar)
    print(f"n_bar={n_bar:.3f}  lam_tok={lam_t:.6f}  (per-chunk 0.9 matched on average)", flush=True)
    result = {"blocks": data["blocks"], "keys": KEYS, "ages": AGES, "beta": BETA, "lam_chunk": LAM_CHUNK,
              "n_bar": n_bar, "lam_tok": lam_t, "n_fit": len(fit), "n_tune": len(tune), "layers": {}}

    for li in layer_ids:
        num = {k: {j: 0.0 for j in AGES} for k in KEYS}; den = {k: {j: 0.0 for j in AGES} for k in KEYS}
        for ep in fit:
            chunks = load_chunks(ep, li)
            for k in KEYS:
                for j, pred, V in read_pairs(chunks, simulate(chunks, k, kv, lam_t)):
                    num[k][j] += float((pred * V).sum()); den[k][j] += float((pred * pred).sum())
        a = {k: {j: num[k][j] / max(den[k][j], 1e-12) for j in AGES} for k in KEYS}
        err = {k: {j: [] for j in AGES} for k in KEYS}
        for ep in tune:
            chunks = load_chunks(ep, li)
            for k in KEYS:
                for j, pred, V in read_pairs(chunks, simulate(chunks, k, kv, lam_t)):
                    err[k][j].append(((a[k][j] * pred - V).norm(dim=-1) / V.norm(dim=-1).clamp_min(1e-12)).cpu())
        by_age = {k: {str(j): (float(torch.cat(err[k][j]).median()) if err[k][j] else None) for j in AGES} for k in KEYS}
        mean_ages = {k: mean_median(err[k]) for k in KEYS}
        result["layers"][str(data["blocks"][li])] = {"by_age": by_age, "mean_over_ages": mean_ages,
                                                      "a": {k: {str(j): a[k][j] for j in AGES} for k in KEYS}}
        print(f"layer {data['blocks'][li]}: " + "  ".join(f"{k} {mean_ages[k]:.4f}" for k in KEYS), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
