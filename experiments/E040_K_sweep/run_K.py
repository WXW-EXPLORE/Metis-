"""E040：路由数 K 的扫描（步长 1，真实键，载体级）。设计：docs/design_E040_K_sweep.md"""
import argparse, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from holistic.rls_metis import rls_commit_update  # noqa: E402

DEV = "cuda"
LAM = 0.9
GAMMA = 0.5          # 内稳态强度（运行前固定，不调）
ETA = 0.05           # 原型学习率
EPOCHS = 3
BATCH = 4096


def bank_sizes(d, K):
    base, rem = divmod(d, K)
    return [base + (1 if b < rem else 0) for b in range(K)]


def fit_prototypes(kn, K, seed=0):
    """小批量竞争学习 + 内稳态。kn: (N,d) 单位键（fit 划分，原始 token 顺序打乱）。"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(kn.shape[0], generator=g)[:K]
    C = kn[idx].clone()
    u = torch.full((K,), 1.0 / K, device=DEV)
    for _ in range(EPOCHS):
        perm = torch.randperm(kn.shape[0], generator=g).to(DEV)
        for s in range(0, kn.shape[0], BATCH):
            X = kn[perm[s:s + BATCH]]
            score = X @ C.T - GAMMA * (u - 1.0 / K)[None]
            win = score.argmax(-1)
            onehot = torch.nn.functional.one_hot(win, K).float()
            frac = onehot.mean(0)
            u = 0.99 * u + 0.01 * frac
            for b in range(K):
                m = win == b
                if m.any():
                    mean_x = X[m].mean(0)
                    C[b] = torch.nn.functional.normalize(C[b] + ETA * (mean_x - C[b]), dim=0)
    return C


def pca_basis(kn):
    cov = kn.T @ kn / kn.shape[0]
    _, V = torch.linalg.eigh(cov.double())
    return V.flip(-1).float()            # 列为主成分，按方差降序


def route(X, C):
    return (X @ C.T).argmax(-1)


def write_read(chunks, C, Q, sizes, K, kv):
    """chunks: [(K_chunk, V_chunk, idx_global)]；只写偶数位置。返回每库的最终状态（(d_b, dv)）。
    键尺度与模型一致：κ = (Q_b k)/√kv，先验 P0 = kv·I（见 rls_metis.py）。"""
    Ms = [torch.zeros(sizes[b], kv, device=DEV) for b in range(K)]
    Ps = [(kv * torch.eye(sizes[b], device=DEV))[None].clone() for b in range(K)]
    zs = [torch.zeros(1, sizes[b], 1, device=DEV) for b in range(K)]
    for Kc, Vc, idx in chunks:
        keep = (idx % 2 == 0)
        if keep.sum() == 0:
            continue
        Kk, Vv = Kc[keep], Vc[keep]
        r = route(Kk, C)
        for b in range(K):
            w = (r == b).float()[None]
            kap = ((Kk @ Q[b].T) / kv ** 0.5)[None]
            M, Ps[b], zs[b] = rls_commit_update(Ms[b][None], Ps[b], zs[b], kap, Vv[None], w, LAM, p_max=kv * kv)
            Ms[b] = M[0]
    return Ms


def read(Kq, C, Q, sizes, Ms, K):
    r = route(Kq, C)
    pred = torch.zeros(Kq.shape[0], Ms[0].shape[1], device=DEV)
    for b in range(K):
        m = (r == b)
        if m.any():
            pred[m] = (Kq[m] @ Q[b].T) @ Ms[b]
    return pred, r


def load_chunks(ep, layer):
    out, off = [], 0
    for c in ep["chunks"]:
        k, v = c[layer]
        n = k.shape[0]
        out.append((k.float().to(DEV), v.float().to(DEV), torch.arange(off, off + n, device=DEV)))
        off += n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="/hy-tmp/e028_keys.pt")
    ap.add_argument("--Ks", default="1,2,3,4,5,6,7,8")
    ap.add_argument("--layers", default="all")
    ap.add_argument("--max_episodes", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "experiments/E040_K_sweep/result.json"))
    args = ap.parse_args()
    data = torch.load(args.keys, mmap=True, weights_only=False, map_location="cpu")
    kv = data["kv"]
    fit, tune = data["data"]["fit"], data["data"]["tune"]
    if args.max_episodes:
        fit, tune = fit[: args.max_episodes], tune[: args.max_episodes]
    Ks = [int(x) for x in args.Ks.split(",")]
    layers = list(range(len(data["blocks"]))) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    res = {"blocks": data["blocks"], "Ks": Ks, "gamma": GAMMA, "eta": ETA, "lam": LAM, "layers": {}}

    for li in layers:
        blk = str(data["blocks"][li])
        fit_kn = torch.cat([c[li][0].float().to(DEV) for ep in fit for c in ep["chunks"]])
        V = pca_basis(fit_kn)
        out_K = {}
        for K in Ks:
            sizes = bank_sizes(kv, K)
            starts = [sum(sizes[:b]) for b in range(K)]
            Q = [V[:, s:s + n].T.contiguous() for s, n in zip(starts, sizes)]   # (d_b, d)
            C = fit_prototypes(fit_kn, K)
            # 拟合 LS 系数（fit 划分，留出查询）
            num = den = 0.0
            for ep in fit:
                ch = load_chunks(ep, li)
                Ms = write_read(ch, C, Q, sizes, K, kv)
                Kq = torch.cat([Kc[idx % 2 == 1] for Kc, _, idx in ch])
                Vq = torch.cat([Vc[idx % 2 == 1] for _, Vc, idx in ch])
                pred, _ = read(Kq, C, Q, sizes, Ms, K)
                num += float((pred * Vq).sum()); den += float((pred * pred).sum())
            a = num / max(den, 1e-12)
            errs, loads = [], torch.zeros(K, device=DEV)
            for ep in tune:
                ch = load_chunks(ep, li)
                Ms = write_read(ch, C, Q, sizes, K, kv)
                Kq = torch.cat([Kc[idx % 2 == 1] for Kc, _, idx in ch])
                Vq = torch.cat([Vc[idx % 2 == 1] for _, Vc, idx in ch])
                pred, r = read(Kq, C, Q, sizes, Ms, K)
                loads += torch.bincount(r, minlength=K).float()
                errs.append(((a * pred - Vq).norm(dim=-1) / Vq.norm(dim=-1).clamp_min(1e-12)).cpu())
            share = loads / loads.sum()
            ent = float(-(share.clamp_min(1e-12) * share.clamp_min(1e-12).log()).sum() / max(float(torch.log(torch.tensor(float(K)))), 1e-12)) if K > 1 else 1.0
            out_K[str(K)] = {"median_held": float(torch.cat(errs).median()), "max_share": float(share.max()),
                             "entropy_norm": ent, "sizes": sizes, "a": a}
            print(f"layer {blk} K={K}: held {out_K[str(K)]['median_held']:.4f} max_share {out_K[str(K)]['max_share']:.3f} "
                  f"entropy {ent:.3f}", flush=True)
        res["layers"][blk] = out_K

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
