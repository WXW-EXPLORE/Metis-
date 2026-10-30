"""E046：PG-19 跨 chunk 低频依赖检验（不训练）。设计：docs/design_E046_crosschunk.md"""
import argparse, importlib.util, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
import run_inference as ri
import holistic.rls_metis as R
from datasets import Dataset
from train.train_utils import freeze_backbone

spec = importlib.util.spec_from_file_location("e45", ROOT / "experiments/E045_data_probe/run_probe.py")
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)   # 复用捕获与 PG-19 读取
DEV = "cuda"; CHUNK = 1024; TOK = 20000; LAGS = [1, 2, 4, 8]; PCA_DIM = 64


def book_chunk_means(model, tok, text):
    ids = tok.encode(text, add_special_tokens=False)[:TOK]
    model.reset()
    K, V = None, None
    for s in range(0, len(ids), CHUNK):
        x = torch.tensor([ids[s:s + CHUNK]], device=DEV)
        P.CAP["on"] = True; P.CAP["list"] = []
        with torch.no_grad():
            model(input_ids=x, attention_mask=torch.ones_like(x), commit_memory=True, use_cache=False, logits_to_keep=1)
        P.CAP["on"] = False
        caps = P.CAP["list"]
        if K is None:
            K = [[] for _ in caps]; V = [[] for _ in caps]
        for li, (k, v) in enumerate(caps):
            K[li].append(k.float().mean(0)); V[li].append(v.float().mean(0))
    return [torch.stack(a) for a in K], [torch.stack(a) for a in V]   # 每层 (n_chunk, kv)


def pairs(n, lag, rng=None):
    """返回 (源 idx, 目标 idx)；rng 给定时源为同书随机 chunk（对照）。"""
    src = list(range(n - lag)); tgt = [i + lag for i in src]
    if rng is not None:
        src = [int(rng.integers(0, n)) for _ in tgt]
    return torch.tensor(src), torch.tensor(tgt)


def run_layer(fit_books, tune_books, li):
    """fit_books/tune_books：列表 (Kmeans (n,kv), Vmeans (n,kv))。返回 {lag: (G_mean, G_ci)}。"""
    # 登记修订（§7）：按书去除均值，只测书内的时间依赖（去除书级偏移）
    fit_books = [(k - k.mean(0), v - v.mean(0)) for k, v in fit_books]
    tune_books = [(k - k.mean(0), v - v.mean(0)) for k, v in tune_books]
    Kall = torch.cat([k for k, _ in fit_books])
    mu = Kall.mean(0)
    _, _, Vt = torch.linalg.svd(Kall - mu, full_matrices=False)
    Q = Vt[:PCA_DIM].T                       # (kv, 64)
    out = {}
    for lag in LAGS:
        rng = __import__("numpy").random.default_rng(0)
        Xtr, Ytr, Xtr_s, Ytr_s = [], [], [], []
        for k, v in fit_books:
            n = k.shape[0]
            if n <= lag: continue
            s, t = pairs(n, lag); Xtr.append(((k[s] - mu) @ Q)); Ytr.append(v[t])
            s2, t2 = pairs(n, lag, rng); Xtr_s.append(((k[s2] - mu) @ Q)); Ytr_s.append(v[t2])
        X = torch.cat(Xtr).double(); Y = torch.cat(Ytr).double()
        Xs = torch.cat(Xtr_s).double(); Ys = torch.cat(Ytr_s).double()
        def fit(X, Y):
            lam = 1.0 * torch.trace(X.T @ X) / X.shape[1]   # 固定正则 1.0（登记修订，不在测试上调参）
            return torch.linalg.solve(X.T @ X + lam * torch.eye(X.shape[1], dtype=X.dtype, device=X.device), X.T @ Y)
        W = fit(X, Y); Ws = fit(Xs, Ys)
        # 评测：按书配对的 U 值
        u_ord, u_shuf, books, u_mean = [], [], [], []
        Ytr_mean = Y.mean(0, keepdim=True)
        for bi, (k, v) in enumerate(tune_books):
            n = k.shape[0]
            if n <= lag: continue
            s, t = pairs(n, lag); Xe = ((k[s] - mu) @ Q).double(); Ye = v[t].double()
            ymu = Ye.mean(0, keepdim=True)
            den = float(((Ye - ymu) ** 2).sum())
            if den <= 0: continue
            u_ord.append(float(((Ye - Xe @ W) ** 2).sum()) / den)
            rng2 = __import__("numpy").random.default_rng(1 + bi)
            s2, _ = pairs(n, lag, rng2); Xe2 = ((k[s2] - mu) @ Q).double()
            u_shuf.append(float(((Ye - Xe2 @ Ws) ** 2).sum()) / den)
            books.append(bi)
            u_mean.append(float(((Ye - Ytr_mean) ** 2).sum()) / den)
        g = [a - b for a, b in zip(u_shuf, u_ord)]
        import statistics
        mean = statistics.mean(g) if g else float("nan")
        rng3 = __import__("numpy").random.default_rng(0)
        boot = sorted(statistics.mean([g[i] for i in rng3.integers(0, len(g), len(g))]) for _ in range(1000)) if g else [0, 0]
        out[str(lag)] = {"U_ord": statistics.mean(u_ord) if u_ord else None, "U_shuf": statistics.mean(u_shuf) if u_shuf else None,
                         "U_mean_baseline": statistics.mean(u_mean) if u_mean else None, "G": mean, "G_ci": [boot[25], boot[974]], "n_books": len(g)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_fit", type=int, default=40); ap.add_argument("--n_tune", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "experiments/E046_crosschunk/result.json"))
    args = ap.parse_args()
    load = argparse.Namespace(checkpoint_path="/hy-tmp/metis-models/Metis-4B", model_path=None, tokenizer_path=None,
                              backbone_type="qwen3_5", device="cuda", dtype="bf16")
    model, tok, dev = ri.load_model_and_tokenizer(load)
    freeze_backbone(model)
    R.install_rls(model, lam=0.9, readout_den="abs", p0_scale=0.1)
    fit_rows = Dataset.from_file(P.pg_arrow("train")[0]).select(range(args.n_fit))
    tune_rows = Dataset.from_file(P.pg_arrow("validation")[0]).select(range(args.n_tune))
    fit_b = [book_chunk_means(model, tok, r["text"]) for r in fit_rows]
    tune_b = [book_chunk_means(model, tok, r["text"]) for r in tune_rows]
    res = {"PG19": {}}
    for li in range(8):
        res["PG19"][str(li)] = run_layer([(K[li], V[li]) for K, V in fit_b], [(K[li], V[li]) for K, V in tune_b], li)
        print("PG19 layer", li, {l: round(res["PG19"][str(li)][l]["G"], 4) for l in res["PG19"][str(li)]}, flush=True)
    del fit_b, tune_b; torch.cuda.empty_cache()
    data = torch.load("/hy-tmp/e028_keys.pt", mmap=True, weights_only=False, map_location="cpu")["data"]
    res["LoCoMo"] = {}
    for li in range(8):
        def eps(split):
            out = []
            for ep in data[split]:
                ks = torch.stack([c[li][0].float().mean(0) for c in ep["chunks"]])
                vs = torch.stack([c[li][1].float().mean(0) for c in ep["chunks"]])
                out.append((ks, vs))
            return out
        res["LoCoMo"][str(li)] = run_layer(eps("fit"), eps("tune"), li)
        print("LoCoMo layer", li, {l: round(res["LoCoMo"][str(li)][l]["G"], 4) for l in res["LoCoMo"][str(li)]}, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
