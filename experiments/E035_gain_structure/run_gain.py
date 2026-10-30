"""E035：增益结构对记忆保留的影响（载体级，不训练）。设计：docs/design_E035_gain_structure.md

键来自 E028（/hy-tmp/e028_keys.pt，单位键 kn，值 v）。拟合（β 选择、LS 系数）用 fit 划分；评测用 tune 划分；test 不读取。
变体：R（RLS，p_max）、Rnocap（RLS 无上界）、L9_b*（标量增益，λ=0.9）、L1_b*（标量增益，λ=1）。
"""
import argparse, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from holistic.rls_metis import rls_commit_update  # noqa: E402

DEV = "cuda"
LAM_R = 0.9
AGES = [0, 1, 2, 4]
BETAS = [1.0, 3.0, 10.0, 30.0]
KEYS = ["R", "Rnocap"] + [f"L9_b{b}" for b in BETAS] + [f"L1_b{b}" for b in BETAS]


def load_chunks(ep, layer):
    return [(k.float().to(DEV), v.float().to(DEV)) for k, v in (c[layer] for c in ep["chunks"])]


def simulate(chunks, key, kv):
    """返回每次提交后的状态列表（每个为 d×d）与增益统计。"""
    d = kv
    stats = {}
    states = []
    if key in ("R", "Rnocap"):
        M = torch.zeros(1, d, d, device=DEV)
        P = (kv * torch.eye(d, device=DEV))[None].clone()
        z = torch.zeros(1, d, 1, device=DEV)
        pmax = None if key == "Rnocap" else kv * kv
        trP0 = float(torch.diagonal(P[0]).sum())
        for K, V in chunks:
            n = K.shape[0]
            M, P, z = rls_commit_update(M, P, z, (K / kv ** 0.5)[None], V[None], torch.ones(1, n, device=DEV),
                                        LAM_R, p_max=pmax)
            states.append(M[0])
        stats["trP_ratio"] = float(torch.diagonal(P[0]).sum()) / trP0
    else:
        lam = 1.0 if key.startswith("L1") else 0.9
        beta = float(key.split("_b")[1])
        M = torch.zeros(d, d, device=DEV)
        for K, V in chunks:
            n = K.shape[0]
            E = V - K @ M
            M = lam * M + (beta / n) * (K.T @ E)
            states.append(M)
    return states, stats


def _mean_median(err_by_age):
    """各年龄中位相对误差的平均；跳过没有样本的年龄。"""
    vals = [float(torch.cat(v).median()) for v in err_by_age.values() if v]
    return sum(vals) / len(vals)


def read_pairs(chunks, states):
    """对每个年龄 j，返回 (预测, 目标) 列表：读取 chunk c−j 的键，状态为提交 c 之后。"""
    for c in range(len(chunks)):
        for j in AGES:
            if c - j >= 0:
                Kc, Vc = chunks[c - j]
                yield j, Kc @ states[c], Vc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="/hy-tmp/e028_keys.pt")
    ap.add_argument("--layers", default="all")
    ap.add_argument("--max_episodes", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "experiments/E035_gain_structure/result.json"))
    args = ap.parse_args()

    data = torch.load(args.keys, mmap=True, weights_only=False, map_location="cpu")
    kv = data["kv"]
    fit = data["data"]["fit"]
    tune = data["data"]["tune"]
    if args.max_episodes:
        fit, tune = fit[: args.max_episodes], tune[: args.max_episodes]
    layer_ids = list(range(len(data["blocks"]))) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    result = {"blocks": data["blocks"], "keys": KEYS, "ages": AGES, "lam_R": LAM_R, "betas": BETAS,
              "n_fit": len(fit), "n_tune": len(tune), "layers": {}}

    for li in layer_ids:
        layer_name = str(data["blocks"][li])
        # 第 1 遍（fit）：每个（变体，年龄）的单标量 LS 系数 a = Σ<ŷ,v>/Σ<ŷ,ŷ>
        num = {k: {j: 0.0 for j in AGES} for k in KEYS}
        den = {k: {j: 0.0 for j in AGES} for k in KEYS}
        for ep in fit:
            chunks = load_chunks(ep, li)
            for k in KEYS:
                states, _ = simulate(chunks, k, kv)
                for j, pred, V in read_pairs(chunks, states):
                    num[k][j] += float((pred * V).sum()); den[k][j] += float((pred * pred).sum())
        a_tab = {k: {j: num[k][j] / max(den[k][j], 1e-12) for j in AGES} for k in KEYS}

        # 第 2 遍（fit）：按预先写定的目标选 β。目标 = 各年龄中位相对误差的平均（越小越好）
        fit_err = {k: {j: [] for j in AGES} for k in KEYS}
        for ep in fit:
            chunks = load_chunks(ep, li)
            for k in KEYS:
                states, _ = simulate(chunks, k, kv)
                for j, pred, V in read_pairs(chunks, states):
                    fit_err[k][j].append(((a_tab[k][j] * pred - V).norm(dim=-1) / V.norm(dim=-1).clamp_min(1e-12)).cpu())
        fit_score = {k: _mean_median(fit_err[k]) for k in KEYS}
        best_L9 = min([k for k in KEYS if k.startswith("L9")], key=lambda k: fit_score[k])
        best_L1 = min([k for k in KEYS if k.startswith("L1")], key=lambda k: fit_score[k])
        keys_tune = ["R", "Rnocap", best_L9, best_L1]

        # 第 3 遍（tune）：评测
        tune_err = {k: {j: [] for j in AGES} for k in keys_tune}
        trP = {"R": [], "Rnocap": []}
        for ep in tune:
            chunks = load_chunks(ep, li)
            for k in keys_tune:
                states, st = simulate(chunks, k, kv)
                if "trP_ratio" in st:
                    trP[k].append(st["trP_ratio"])
                for j, pred, V in read_pairs(chunks, states):
                    tune_err[k][j].append(((a_tab[k][j] * pred - V).norm(dim=-1) / V.norm(dim=-1).clamp_min(1e-12)).cpu())
        med = {k: {str(j): (float(torch.cat(tune_err[k][j]).median()) if tune_err[k][j] else None) for j in AGES} for k in keys_tune}
        mean_over_ages = {k: _mean_median(tune_err[k]) for k in keys_tune}
        layer_res = {
            "best_L9": best_L9, "best_L1": best_L1,
            "fit_score": fit_score,
            "tune_median_by_age": med,
            "tune_mean_over_ages": mean_over_ages,
            "trP_ratio_median": {k: (float(torch.tensor(v).median()) if v else None) for k, v in trP.items()},
            "a": {k: {str(j): a_tab[k][j] for j in AGES} for k in KEYS},
        }
        result["layers"][layer_name] = layer_res
        print(f"layer {layer_name}: R {mean_over_ages['R']:.4f}  Rnocap {mean_over_ages['Rnocap']:.4f}  "
              f"{best_L9} {mean_over_ages[best_L9]:.4f}  {best_L1} {mean_over_ages[best_L1]:.4f}  "
              f"trP R {layer_res['trP_ratio_median']['R']}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
