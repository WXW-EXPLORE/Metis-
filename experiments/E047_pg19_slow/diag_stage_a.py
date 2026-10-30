"""E047 诊断（不改约束、判据与已有数据，不训练新的记忆模型）。设计：docs/design_E047_pg19_slow.md §10。

(1) 增益的实际意义：岭回归（无约束、全秩）给出线性上下文预测的上界，并与零/常数/书级/自身 chunk/随机同书 chunk/不同滞后做对照。
(2) 范数 1.000 的原因：约束前的最优缩放 α*、截断秩 64 的代价、无约束 Adam（同初始化、同步数）与约束版训练曲线的比较。
(3) 收益来源：同一协议下不同上下文的增益，并以书为单位 bootstrap 检验差值。
"""
import argparse, importlib.util, json, random, sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
import run_inference as ri
import holistic.rls_metis as R
from holistic.slow_layer import SlowPredictor
from train.train_utils import freeze_backbone
from datasets import Dataset

SA_SPEC = importlib.util.spec_from_file_location("sa", ROOT / "experiments/E047_pg19_slow/stage_a.py")
SA = importlib.util.module_from_spec(SA_SPEC); SA_SPEC.loader.exec_module(SA)
DEV = SA.DEV; RANK = SA.RANK
OUT = ROOT / "experiments/E047_pg19_slow/diag"


def capture(checkpoint_path, seed):
    # 与阶段 A 相同的种子顺序：先设种子，再加载模型与 reinit（决定 W_k 的随机初始化）
    torch.manual_seed(seed); random.seed(seed)
    load = argparse.Namespace(checkpoint_path=checkpoint_path, model_path=None, tokenizer_path=None,
                              backbone_type="qwen3_5", device="cuda", dtype="bf16")
    model, tok, _ = ri.load_model_and_tokenizer(load)
    freeze_backbone(model)
    R.install_rls(model, lam=0.9, readout_den="abs", p0_scale=0.1)
    SA.E13.reinit_memory(model)
    for blk in model.model.metis_blocks:
        if blk.local_memory is not None:
            blk.mem_norm.weight.data.fill_(0.0)
    layers = [b for b in model.model.metis_blocks if b.local_memory is not None]
    n_layers, kv = len(layers), layers[0].local_memory.kv_dim
    fit_books = Dataset.from_file(SA.pg_arrow("train")[0]).select(range(40))
    tune_books = Dataset.from_file(SA.pg_arrow("validation")[0]).select(range(10))
    fit = [SA.book_stats(model, tok, r["text"], n_layers) for r in fit_books]
    tune = [SA.book_stats(model, tok, r["text"], n_layers) for r in tune_books]
    return {"fit": fit, "tune": tune, "n_layers": n_layers, "kv": kv}


def make_pairs(books, layer, mode, kv, lag=1, seed=0):
    """对 (上下文, 当前 chunk) 对。所有模式只保留 j ≥ lag 的当前 chunk，保证目标样本一致。"""
    rng = np.random.default_rng(seed)
    KP, U, S, N, B = [], [], [], [], []
    for b, book in enumerate(books):
        ch = [c for c in book[layer]]
        n = len(ch)
        for j in range(lag, n):
            if mode == "adj":
                prev = ch[j - lag]["kbar"]
            elif mode == "rand":
                cand = [i for i in range(n) if i != j]
                prev = ch[cand[int(rng.integers(len(cand)))]]["kbar"]
            elif mode == "self":
                prev = ch[j]["kbar"]
            elif mode == "const":
                prev = torch.ones(kv, dtype=torch.float64)
            elif mode == "book":
                prev = torch.stack([ch[i]["kbar"] for i in range(n) if i != j]).mean(0)
            else:
                raise ValueError(mode)
            KP.append(prev); U.append(ch[j]["u"]); S.append(ch[j]["s"]); N.append(ch[j]["n"]); B.append(b)
    return dict(KP=torch.stack(KP).double().to(DEV), U=torch.stack(U).double().to(DEV),
                S=torch.tensor(S, dtype=torch.float64, device=DEV), N=torch.tensor(N, dtype=torch.float64, device=DEV),
                B=torch.tensor(B, device=DEV))


def loss_vec(P, D):
    # Σ_t ‖v_t − p‖²/‖v_t‖² = n − 2 p·u + ‖p‖² s（与 stage_a 相同的充分统计量）
    return D["N"] - 2 * (P * D["U"]).sum(-1) + (P * P).sum(-1) * D["S"]


def gain_books(P, D):
    l = loss_vec(P, D)
    nb = int(D["B"].max()) + 1
    num = torch.zeros(nb, dtype=l.dtype, device=DEV).index_add_(0, D["B"], l)
    den = torch.zeros(nb, dtype=l.dtype, device=DEV).index_add_(0, D["B"], D["N"])
    return (1 - num / den).cpu().numpy()


def ridge_W(D, lam_rel=1e-6):
    """无约束全秩最小二乘：argmin Σ s_c ‖W^T k_c − g_c‖²，g_c = u_c / s_c（与 loss_vec 等价的二次型）。"""
    K, s, U = D["KP"], D["S"], D["U"]
    g = U / s[:, None]
    A = (K.T * s) @ K
    A = A + lam_rel * torch.trace(A) / A.shape[0] * torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
    return torch.linalg.solve(A, K.T @ (s[:, None] * g))        # 行向量约定：P = K @ W


def best_alpha(P_fit, D_fit):
    """argmin_α loss(α P_fit)（闭式）。α* > 1 表示约束若放宽，最优预测会更大。"""
    num = (P_fit * D_fit["U"]).sum()
    den = ((P_fit * P_fit).sum(-1) * D_fit["S"]).sum()
    return float(num / den)


def boot(xs, rng, n_boot=1000):
    x = np.asarray(xs)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def free_vs_constrained(Dtr, Dva, kv, seed, steps, lr, layer):
    """同一初始化、同一优化器、同一步数：约束版（SlowPredictor.predict）与无约束版（K Lv Rv）的训练曲线与结果。"""
    out = {}
    for name in ("constrained", "free"):
        torch.manual_seed(seed * 100 + layer)
        pm = SlowPredictor(kv, kv, RANK).to(DEV)
        pm.Lb.requires_grad_(False); pm.Rb.requires_grad_(False)
        opt = torch.optim.Adam([pm.Lv, pm.Rv], lr=lr)
        total_n = Dtr["N"].sum()
        curve = []
        for step in range(1, steps + 1):
            opt.zero_grad()
            if name == "constrained":
                P = pm.predict(Dtr["KP"].float()).double()
            else:
                P = (Dtr["KP"].float() @ pm.Lv @ pm.Rv).double()
            loss = loss_vec(P, Dtr).sum() / total_n
            loss.backward()
            opt.step()
            if step % 250 == 0 or step == steps:
                with torch.no_grad():
                    if name == "constrained":
                        W = pm.Lv @ pm.Rv / torch.clamp(torch.linalg.matrix_norm(
                            torch.linalg.qr(pm.Lv)[1] @ pm.Rv, ord=2), min=1.0)
                    else:
                        W = pm.Lv @ pm.Rv
                    nrm = float(torch.linalg.matrix_norm(W.double(), ord=2))
                curve.append({"step": step, "train_loss": float(loss.item()), "norm_W_effective": nrm})
        with torch.no_grad():
            Pv = pm.predict(Dva["KP"].float()).double() if name == "constrained" else (Dva["KP"].float() @ pm.Lv @ pm.Rv).double()
            g = gain_books(Pv, Dva)
        out[name] = {"G_tune_mean": float(g.mean()), "curve": curve}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--checkpoint_path", default="/hy-tmp/metis-models/Metis-4B")
    ap.add_argument("--cache", default=str(OUT / "stats_fit40_tune10_seeded.pt"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)
    if cache.exists():
        cap = torch.load(cache, weights_only=True)
        print("loaded stats cache", flush=True)
    else:
        cap = capture(args.checkpoint_path, args.seed)
        torch.save(cap, cache)
        print("captured and cached stats", flush=True)
    n_layers, kv = cap["n_layers"], cap["kv"]
    fit, tune = cap["fit"], cap["tune"]
    torch.manual_seed(args.seed)

    rng = np.random.default_rng(20_000 + args.seed)
    per = {}
    res = {"seed": args.seed, "steps": args.steps, "lr": args.lr, "kv": kv, "rank": RANK, "layers": {}}
    ctx_stats = {"mean_norm_kbar": [], "mean_norm_g": [], "mean_norm_kbar_over_g": []}

    for li in range(n_layers):
        L = {}
        # --- (1) 上界与对照：岭回归（全秩）在不同上下文下的 G（同一拟合/评估划分）
        modes = {"adj_lag1": ("adj", 1), "adj_lag2": ("adj", 2), "adj_lag4": ("adj", 4), "adj_lag8": ("adj", 8),
                 "rand_same_book": ("rand", 1), "book_mean": ("book", 1), "self_chunk": ("self", 1),
                 "const": ("const", 1)}
        Dfit, Dtune = {}, {}
        for name, (mode, lag) in modes.items():
            Df = make_pairs(fit, li, mode, kv, lag=lag, seed=args.seed)
            Dv = make_pairs(tune, li, mode, kv, lag=lag, seed=args.seed + 1)
            W = ridge_W(Df)
            g = gain_books(Dv["KP"] @ W, Dv)
            for lam in (1e-3, 1e-1):
                Wl = ridge_W(Df, lam_rel=lam)
                L[f"{name}_lam{lam:g}"] = float(gain_books(Dv["KP"] @ Wl, Dv).mean())
            per[name] = per.get(name, []) + [g]
            L[name] = float(g.mean())
            if name == "adj_lag1":
                Dfit["adj"], Dtune["adj"] = Df, Dv
                ctx_stats["mean_norm_kbar"].append(float(Dv["KP"].norm(dim=-1).mean()))
                ctx_stats["mean_norm_g"].append(float((Dv["U"] / Dv["S"][:, None]).norm(dim=-1).mean()))
                ctx_stats["mean_norm_kbar_over_g"].append(
                    ctx_stats["mean_norm_kbar"][-1] / ctx_stats["mean_norm_g"][-1])
                # 岭回归解的谱范数与最优缩放
                Wf = W
                L["ridge_norm2"] = float(torch.linalg.matrix_norm(Wf, ord=2))
                L["alpha_star_fit"] = best_alpha(Df["KP"] @ Wf, Df)
                L["G_ridge_alpha_star_tune"] = float(gain_books(alpha_scale(Dv["KP"] @ Wf, L["alpha_star_fit"]), Dv).mean())
                # 截断到秩 64；再裁剪到谱范数 ≤ 1（约束可表示的最好情形，未经训练）
                Uu, Ss, Vh = torch.linalg.svd(Wf)
                W64 = (Uu[:, :RANK] * Ss[:RANK]) @ Vh[:RANK]
                L["G_ridge_rank64_tune"] = float(gain_books(Dv["KP"] @ W64, Dv).mean())
                W64c = W64 / max(1.0, float(torch.linalg.matrix_norm(W64, ord=2)))
                L["G_ridge_rank64_clipped_tune"] = float(gain_books(Dv["KP"] @ W64c, Dv).mean())
                L["norm2_rank64"] = float(torch.linalg.matrix_norm(W64, ord=2))
                a64 = best_alpha(Df["KP"] @ W64, Df)
                L["alpha_star_rank64_fit"] = a64
                L["G_ridge_rank64_alpha_tune"] = float(gain_books(alpha_scale(Dv["KP"] @ W64, a64), Dv).mean())

        # --- (2) 约束版与无约束版训练（同初始化、同步数）；并核对保存的约束版预测器
        Df = Dfit["adj"]; Dv = Dtune["adj"]
        fv = free_vs_constrained(Df, Dv, kv, args.seed, args.steps, args.lr, li)
        L["train_constrained_G_tune"] = fv["constrained"]["G_tune_mean"]
        L["train_free_G_tune"] = fv["free"]["G_tune_mean"]
        L["curve_constrained"] = fv["constrained"]["curve"]
        L["curve_free"] = fv["free"]["curve"]
        saved = torch.load(OUT.parent / f"stageA/slow_init_pg_s{args.seed}.pt", weights_only=True)
        sp = SlowPredictor(kv, kv, RANK).to(DEV)
        with torch.no_grad():
            sp.Lv.copy_(saved[f"{li}.Lv"].to(DEV)); sp.Rv.copy_(saved[f"{li}.Rv"].to(DEV))
            Pv = sp.predict(Dv["KP"].float()).double()
        L["saved_pg_G_tune_recomputed"] = float(gain_books(Pv, Dv).mean())
        # 约束后的有效 ‖·‖₂（用于与无约束对照）
        with torch.no_grad():
            Wsaved = sp.predict(torch.eye(kv, device=DEV, dtype=torch.float32)).double()
        L["saved_pg_norm2"] = float(torch.linalg.matrix_norm(Wsaved, ord=2))
        res["layers"][str(li)] = L
        print(f"layer {li}: adj1 ridge={L['adj_lag1']:.4f} rand={L['rand_same_book']:.4f} book={L['book_mean']:.4f} "
              f"self={L['self_chunk']:.4f} const={L['const']:.4f} | alpha*={L['alpha_star_fit']:.2f} "
              f"| train constr={L['train_constrained_G_tune']:.4f} free={L['train_free_G_tune']:.4f} "
              f"| saved recomputed={L['saved_pg_G_tune_recomputed']:.4f}", flush=True)

    # 汇总：层平均后按书 bootstrap，检验 adj1 相对各对照的差
    boot_rng = np.random.default_rng(30_000 + args.seed)
    summary = {}
    G = {k: np.stack(v, 1) for k, v in per.items()}          # (books, layers)
    for k in G:
        summary[k] = dict(zip(["mean", "lo", "hi"], boot(G[k].mean(1), boot_rng)))
    diffs = {}
    for other in ("rand_same_book", "book_mean", "self_chunk", "const", "adj_lag2", "adj_lag4", "adj_lag8"):
        diffs[f"adj_lag1_minus_{other}"] = dict(zip(["mean", "lo", "hi"],
                                                    boot((G["adj_lag1"] - G[other]).mean(1), boot_rng)))
    res["summary_ridge"] = summary
    res["diffs"] = diffs
    res["ctx"] = {k: float(np.mean(v)) for k, v in ctx_stats.items()}
    (OUT / f"diag_result_s{args.seed}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"summary_ridge": summary, "diffs": diffs, "ctx": res["ctx"]}, indent=1), flush=True)


def alpha_scale(P, a):
    return a * P


if __name__ == "__main__":
    main()
