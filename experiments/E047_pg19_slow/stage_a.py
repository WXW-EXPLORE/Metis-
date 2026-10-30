"""E047 阶段 A：PG-19 上的慢层规律预训练（门控，只训 M_v，骨干与载体冻结）。
设计：docs/design_E047_pg19_slow.md §0.4–0.6。

流程（每个种子单独运行一次，保证与阶段 B 同种子的记忆初始化）：
1. 加载骨干，安装 RLS（P0 = 0.1，λ = 0.9，abs，mn 1.0），reinit 记忆（同 train.py）。
2. 逐书、逐 chunk（1024 token）前向，捕获每层被选中 token 的充分统计量 (n, u, s) 与 chunk 平均单位键 κ̄。
3. 训练与评测用的 chunk 对：(κ̄_{c−1} → 统计量_c)。打乱对照：每本书的 chunk 顺序随机置换。
4. 每层独立拟合秩 64 的 M_v（Adam 1e-3，2000 步，全批），在 validation 书上计算 G = 1 − Σ损失 / Σn。
5. 门控判据（§0.6）按书 bootstrap。两种子各自满足才通过。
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

DEV = "cuda"; CHUNK = 1024; TOK = 20000; RANK = 64
PG = Path("/hy-tmp/data/pg19_cache/emozilla___pg19/default/0.0.0")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


E13 = _load("e13", "experiments/E013_1b_train/train.py")

CAP = {"on": False, "list": []}
_orig_commit = R.rls_commit_update


def _capture(M, P, z, kappa, v, w, lam, p_max=None):
    if CAP["on"]:
        kn = kappa.detach().float()[0] * (kappa.shape[-1] ** 0.5)     # 单位键 (T, kv)
        CAP["list"].append((kn, v.detach().float()[0], (w.detach()[0] > 0)))
    return _orig_commit(M, P, z, kappa, v, w, lam, p_max=p_max)


R.rls_commit_update = _capture


def pg_arrow(split):
    import glob
    return sorted(glob.glob(str(PG / "*" / f"pg19-{split}*.arrow")))


def book_stats(model, tok, text, n_layers):
    """返回每层的 chunk 列表：每个 chunk 为 dict(n, u, s, kbar)。u、s 只对被选中 token 求和。"""
    ids = tok.encode(text, add_special_tokens=False)[:TOK]
    model.reset()
    per = [[] for _ in range(n_layers)]
    for st in range(0, len(ids), CHUNK):
        x = torch.tensor([ids[st:st + CHUNK]], device=DEV)
        CAP["on"] = True; CAP["list"] = []
        with torch.no_grad():
            model(input_ids=x, attention_mask=torch.ones_like(x), commit_memory=True, use_cache=False, logits_to_keep=1)
        CAP["on"] = False
        for li, (kn, v, sel) in enumerate(CAP["list"]):
            vn2 = v.pow(2).sum(-1).clamp_min(1e-12)
            m = sel.float()
            per[li].append({"n": float(m.sum()),
                            "u": ((v / vn2[:, None]) * m[:, None]).sum(0).double().cpu(),
                            "s": float((m / vn2).sum()),
                            "kbar": kn.mean(0).double().cpu()})
    return per


def pairs_from(chunks_by_book, order_by_book):
    """按给定顺序生成 (κ̄_prev, u, s, n, book) 对。order_by_book[b] 为 chunk 的访问顺序（索引列表）。"""
    KP, U, S, N, B = [], [], [], [], []
    for b, chunks in enumerate(chunks_by_book):
        order = order_by_book[b]
        for j in range(1, len(order)):
            prev, cur = chunks[order[j - 1]], chunks[order[j]]
            KP.append(prev["kbar"]); U.append(cur["u"]); S.append(cur["s"]); N.append(cur["n"]); B.append(b)
    return dict(KP=torch.stack(KP).float().to(DEV), U=torch.stack(U).float().to(DEV),
                S=torch.tensor(S, dtype=torch.float32, device=DEV), N=torch.tensor(N, dtype=torch.float32, device=DEV),
                B=torch.tensor(B, device=DEV))


def loss_terms(pred_mod, D):
    """每个对的 Σ_t ‖v_t − p‖²/‖v_t‖² = n − 2 p·u + ‖p‖² s（精确，见设计 §0.4）。"""
    p = pred_mod.predict(D["KP"])
    return D["N"] - 2 * (p * D["U"]).sum(-1) + (p.pow(2).sum(-1)) * D["S"]


def fit(D_train, kv, seed, steps, lr):
    torch.manual_seed(seed)
    pm = SlowPredictor(kv, kv, RANK).to(DEV)
    pm.Lb.requires_grad_(False); pm.Rb.requires_grad_(False)
    opt = torch.optim.Adam([pm.Lv, pm.Rv], lr=lr)
    total_n = D_train["N"].sum()
    curve = []
    for step in range(1, steps + 1):
        opt.zero_grad()
        loss = loss_terms(pm, D_train).sum() / total_n
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite stage-A loss at step {step}; stopping (no tuning to hide it)")
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == steps:
            curve.append((step, float(loss.item())))
    return pm, curve


def gain_per_book(pm, D, n_books):
    """每本书的 G_b = 1 − Σ损失_b / Σn_b（无梯度）。"""
    with torch.no_grad():
        l = loss_terms(pm, D)
        num = torch.zeros(n_books, device=DEV).index_add_(0, D["B"], l)
        den = torch.zeros(n_books, device=DEV).index_add_(0, D["B"], D["N"])
    return (1 - num / den.clamp_min(1)).cpu().numpy(), float(l.sum() / D["N"].sum())


def boot_ci(per_book_by_layer, rng, n_boot=1000):
    """per_book_by_layer: (books, layers)。跨层平均后按书 bootstrap，返回均值与 95% 区间。"""
    x = per_book_by_layer.mean(1)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n_fit", type=int, default=40)
    ap.add_argument("--n_tune", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=str(ROOT / "experiments/E047_pg19_slow/stageA"))
    ap.add_argument("--checkpoint_path", default="/hy-tmp/metis-models/Metis-4B")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); random.seed(args.seed)

    load = argparse.Namespace(checkpoint_path=args.checkpoint_path, model_path=None, tokenizer_path=None,
                              backbone_type="qwen3_5", device="cuda", dtype="bf16")
    model, tok, dev = ri.load_model_and_tokenizer(load)
    freeze_backbone(model)
    R.install_rls(model, lam=0.9, readout_den="abs", p0_scale=0.1)     # 与 E041 P0 相同
    E13.reinit_memory(model)                                           # 与 train.py 相同的记忆初始化
    for blk in model.model.metis_blocks:
        if blk.local_memory is not None:
            blk.mem_norm.weight.data.fill_(0.0)                        # mn_scale 1.0
    layers = [b for b in model.model.metis_blocks if b.local_memory is not None]
    n_layers = len(layers); kv = layers[0].local_memory.kv_dim

    fit_books = Dataset.from_file(pg_arrow("train")[0]).select(range(args.n_fit))
    tune_books = Dataset.from_file(pg_arrow("validation")[0]).select(range(args.n_tune))
    fit_stats = [book_stats(model, tok, r["text"], n_layers) for r in fit_books]     # [book][layer] -> chunks
    tune_stats = [book_stats(model, tok, r["text"], n_layers) for r in tune_books]
    print(f"captured: fit books {len(fit_stats)}, tune books {len(tune_stats)}, chunks/book≈{len(fit_stats[0][0])}", flush=True)

    rng_np = np.random.default_rng(args.seed)
    rng_py = random.Random(args.seed)
    res = {"seed": args.seed, "n_fit": args.n_fit, "n_tune": args.n_tune, "steps": args.steps, "lr": args.lr,
           "kv": kv, "rank": RANK, "arms": {}}
    arms = {}
    for arm in ("pg", "shuf"):
        per_layer_states, per_layer_gain, curves, norms = [], [], [], []
        for li in range(n_layers):
            def order_for(books_chunks, shuffle):
                ords = []
                for chunks in books_chunks:
                    o = list(range(len(chunks[li])))
                    if shuffle:
                        rng_py.shuffle(o)
                    ords.append(o)
                return ords
            tr_chunks = [b[li] for b in fit_stats]
            va_chunks = [b[li] for b in tune_stats]
            shuf = arm == "shuf"
            D_tr = pairs_from(tr_chunks, order_for(tr_chunks, shuf))
            D_va = pairs_from(va_chunks, order_for(va_chunks, shuf))
            pm, curve = fit(D_tr, kv, seed=args.seed * 100 + li, steps=args.steps, lr=args.lr)
            gb, mean_loss_va = gain_per_book(pm, D_va, len(va_chunks))
            per_layer_gain.append(gb); curves.append(curve)
            with torch.no_grad():
                M = pm.predict(torch.eye(kv, device=DEV, dtype=torch.float32))
                norms.append(float(torch.linalg.matrix_norm(M, ord=2)))
            per_layer_states.append((pm.Lv.detach().cpu(), pm.Rv.detach().cpu()))
            print(f"seed {args.seed} arm {arm} layer {li}: G_val(mean over books)={gb.mean():.4f} "
                  f"final train loss={curve[-1][1]:.4f} ||M||={norms[-1]:.3f}", flush=True)
        arms[arm] = {"per_book_by_layer": np.stack(per_layer_gain, 1), "curves": curves, "norm_M": norms}
        torch.save({f"{li}.{k}": t for li, (L, Rm) in enumerate(per_layer_states)
                    for k, t in (("Lv", L), ("Rv", Rm))}, out / f"slow_init_{arm}_s{args.seed}.pt")

    # 零预测器基线：G 必须为 0（sanity）
    zero_gain = []
    for li in range(n_layers):
        zero = SlowPredictor(kv, kv, RANK).to(DEV)
        with torch.no_grad():
            zero.Rv.zero_()
        va_chunks = [b[li] for b in tune_stats]
        D_va = pairs_from(va_chunks, [list(range(len(c))) for c in va_chunks])
        zero_gain.append(gain_per_book(zero, D_va, len(va_chunks))[0])
    zero_max = float(np.abs(np.stack(zero_gain)).max())
    assert zero_max < 1e-5, f"zero predictor gain should be 0, got {zero_max}"

    boot_rng = np.random.default_rng(10_000 + args.seed)
    gP = arms["pg"]["per_book_by_layer"]; gS = arms["shuf"]["per_book_by_layer"]
    res["G_pg"] = dict(zip(["mean", "lo", "hi"], boot_ci(gP, boot_rng)))
    res["G_shuf"] = dict(zip(["mean", "lo", "hi"], boot_ci(gS, boot_rng)))
    diff = gP - gS
    res["G_pg_minus_shuf"] = dict(zip(["mean", "lo", "hi"], boot_ci(diff, boot_rng)))
    res["per_layer_G_pg"] = gP.mean(0).tolist(); res["per_layer_G_shuf"] = gS.mean(0).tolist()
    res["norm_M_pg"] = arms["pg"]["norm_M"]; res["norm_M_shuf"] = arms["shuf"]["norm_M"]
    res["curves_pg_last"] = [c[-1][1] for c in arms["pg"]["curves"]]
    res["curves_shuf_last"] = [c[-1][1] for c in arms["shuf"]["curves"]]
    res["gate_pass_seed"] = bool(res["G_pg_minus_shuf"]["lo"] > 0 and res["G_pg"]["lo"] > 0)
    (out / f"result_s{args.seed}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("G_pg", "G_shuf", "G_pg_minus_shuf", "gate_pass_seed")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
