"""E036：留出 token 的泛化检索（载体级，不训练）。设计：docs/design_E036_generalization.md"""
import argparse, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from holistic.rls_metis import rls_commit_update  # noqa: E402

DEV = "cuda"
LAM_R = 0.9
BETA = 3.0
VARIANTS = ["R", "L9", "L1"]


def load_episode(ep, layer):
    """返回 chunk 列表：每个元素为 (K, V, 全局 token 索引)。"""
    out, offset = [], 0
    for c in ep["chunks"]:
        k, v = c[layer]
        n = k.shape[0]
        out.append((k.float().to(DEV), v.float().to(DEV), torch.arange(offset, offset + n, device=DEV)))
        offset += n
    return out


def write_and_read(chunks, variant, kv):
    """只写偶数位置 token；返回最终状态。"""
    d = kv
    if variant == "R":
        M = torch.zeros(1, d, d, device=DEV)
        P = (kv * torch.eye(d, device=DEV))[None].clone()
        z = torch.zeros(1, d, 1, device=DEV)
        pmax = kv * kv
    else:
        M = torch.zeros(d, d, device=DEV)
        lam = 1.0 if variant == "L1" else 0.9
    for K, V, idx in chunks:
        keep = (idx % 2 == 0)
        if keep.sum() == 0:
            continue
        Kc, Vc = K[keep], V[keep]
        n = Kc.shape[0]
        if variant == "R":
            M, P, z = rls_commit_update(M, P, z, (Kc / kv ** 0.5)[None], Vc[None],
                                        torch.ones(1, n, device=DEV), LAM_R, p_max=pmax)
        else:
            E = Vc - Kc @ M
            M = lam * M + (BETA / n) * (Kc.T @ E)
    return M[0] if variant == "R" else M


def queries(chunks, parity):
    """返回 (键, 值) 列表，取全局索引奇偶性为 parity 的 token。"""
    Ks, Vs = [], []
    for K, V, idx in chunks:
        sel = (idx % 2 == parity)
        Ks.append(K[sel]); Vs.append(V[sel])
    return torch.cat(Ks), torch.cat(Vs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="/hy-tmp/e028_keys.pt")
    ap.add_argument("--max_episodes", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "experiments/E036_generalization/result.json"))
    args = ap.parse_args()
    data = torch.load(args.keys, mmap=True, weights_only=False, map_location="cpu")
    kv = data["kv"]
    fit, tune = data["data"]["fit"], data["data"]["tune"]
    if args.max_episodes:
        fit, tune = fit[: args.max_episodes], tune[: args.max_episodes]
    result = {"blocks": data["blocks"], "beta": BETA, "lam_R": LAM_R, "layers": {}}

    for li, blk in enumerate(data["blocks"]):
        # 拟合：每个（变体，查询类型）的单标量 LS 系数
        num = {(v, q): 0.0 for v in VARIANTS for q in ("held", "self")}
        den = dict(num)
        for ep in fit:
            chunks = load_episode(ep, li)
            for v in VARIANTS:
                M = write_and_read(chunks, v, kv)
                for qt, parity in (("held", 1), ("self", 0)):
                    Kq, Vq = queries(chunks, parity)
                    pred = Kq @ M
                    num[(v, qt)] += float((pred * Vq).sum()); den[(v, qt)] += float((pred * pred).sum())
        a = {k: num[k] / max(den[k], 1e-12) for k in num}

        # 评测
        errs = {k: [] for k in num}
        for ep in tune:
            chunks = load_episode(ep, li)
            for v in VARIANTS:
                M = write_and_read(chunks, v, kv)
                for qt, parity in (("held", 1), ("self", 0)):
                    Kq, Vq = queries(chunks, parity)
                    pred = a[(v, qt)] * (Kq @ M)
                    errs[(v, qt)].append(((pred - Vq).norm(dim=-1) / Vq.norm(dim=-1).clamp_min(1e-12)).cpu())
        med = {f"{v}_{qt}": float(torch.cat(errs[(v, qt)]).median()) for v in VARIANTS for qt in ("held", "self")}
        result["layers"][str(blk)] = {"median": med, "a": {f"{v}_{qt}": a[(v, qt)] for v, qt in a}}
        print(f"layer {blk}: " + "  ".join(f"{k} {x:.4f}" for k, x in med.items()), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
