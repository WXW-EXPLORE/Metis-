"""E045：数据探针（不训练）。设计：docs/design_E045_data_probe.md"""
import argparse, importlib.util, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
import run_inference as ri
import holistic.rls_metis as R
from holistic.slow_value import _ridge, _truncate
from datasets import Dataset
from train.train_utils import freeze_backbone

DEV = "cuda"; RANK = 64; CHUNK = 1024; TOK_PER_BOOK = 20000
PG = Path("/hy-tmp/data/pg19_cache/emozilla___pg19/default/0.0.0")


def pg_arrow(split):
    import glob
    return sorted(glob.glob(str(PG / "*" / f"pg19-{split}*.arrow")))


CAP = {"on": False, "list": []}
_orig = R.rls_commit_update


def _capture(M, P, z, kappa, v, w, lam, p_max=None):
    if CAP["on"]:
        CAP["list"].append((kappa.detach().float()[0].cpu() * (kappa.shape[-1] ** 0.5), v.detach().float()[0].cpu()))
    return _orig(M, P, z, kappa, v, w, lam, p_max=p_max)


R.rls_commit_update = _capture


def book_keys(model, tok, text, kv):
    ids = tok.encode(text, add_special_tokens=False)[:TOK_PER_BOOK]
    model.reset()
    per_layer_k, per_layer_v = None, None
    for s in range(0, len(ids), CHUNK):
        x = torch.tensor([ids[s:s + CHUNK]], device=DEV)
        CAP["on"] = True; CAP["list"] = []
        with torch.no_grad():
            model(input_ids=x, attention_mask=torch.ones_like(x), commit_memory=True, use_cache=False, logits_to_keep=1)
        CAP["on"] = False
        caps = CAP["list"]
        if per_layer_k is None:
            per_layer_k = [[] for _ in caps]; per_layer_v = [[] for _ in caps]
        for li, (k, v) in enumerate(caps):
            per_layer_k[li].append(k[: x.shape[1]].half()); per_layer_v[li].append(v[: x.shape[1]].half())
    return [torch.cat(a) for a in per_layer_k], [torch.cat(a) for a in per_layer_v]


def prev_of(K):
    return torch.cat([torch.zeros(1, K.shape[1], dtype=K.dtype), K[:-1]], 0)


def residual_rel(Mv, K_list, V_list):
    num = den = 0.0
    for K, V in zip(K_list, V_list):
        Kp = prev_of(K).float().to(DEV); Vf = V.float().to(DEV)
        L, Rm = Mv
        res = Vf - (Kp @ L) @ Rm
        num += float(res.pow(2).sum()); den += float(Vf.pow(2).sum())
    return (num / den) ** 0.5


def fit_pred(K_list, V_list, shuffle, seed=0):
    g = torch.Generator().manual_seed(seed)
    Ps, Vs, Cs = [], [], []
    for K, V in zip(K_list, V_list):
        if shuffle:
            perm = torch.randperm(K.shape[0], generator=g)
            K = K[perm]; V = V[perm]
        Kf = K.float().to(DEV); Vf = V.float().to(DEV)
        Ps.append(torch.cat([torch.zeros(1, Kf.shape[1], device=DEV), Kf[:-1]], 0))
        Vs.append(Vf); Cs.append(Kf)
    P = torch.cat(Ps).double(); Vt = torch.cat(Vs).double()
    W = _ridge(P, Vt)
    L, Rm = _truncate(W, RANK)
    return (L.float(), Rm.float())


def probe(fit_K, fit_V, tune_K, tune_V):
    out = {}
    n_fit = sum(k.shape[0] for k in fit_K)
    Mo = fit_pred(fit_K, fit_V, shuffle=False)
    Ms = fit_pred(fit_K, fit_V, shuffle=True)
    out["R_ord"] = residual_rel(Mo, tune_K, tune_V)
    out["R_shuf"] = residual_rel(Ms, tune_K, tune_V)
    out["S"] = out["R_shuf"] - out["R_ord"]
    out["n_fit_tokens"] = n_fit
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "experiments/E045_data_probe/result.json"))
    ap.add_argument("--n_fit", type=int, default=10); ap.add_argument("--n_tune", type=int, default=5)
    args = ap.parse_args()
    load = argparse.Namespace(checkpoint_path="/hy-tmp/metis-models/Metis-4B", model_path=None, tokenizer_path=None,
                              backbone_type="qwen3_5", device="cuda", dtype="bf16")
    model, tok, dev = ri.load_model_and_tokenizer(load)
    freeze_backbone(model)
    R.install_rls(model, lam=0.9, readout_den="abs", p0_scale=0.1)   # 预训练记忆，不 reinit
    kv = model.model.metis_blocks[3].local_memory.kv_dim
    fit_books = Dataset.from_file(pg_arrow("train")[0]).select(range(args.n_fit))
    tune_books = Dataset.from_file(pg_arrow("validation")[0]).select(range(args.n_tune))
    fitK = [[] for _ in range(8)]; fitV = [[] for _ in range(8)]
    for row in fit_books:
        Ks, Vs = book_keys(model, tok, row["text"], kv)
        for li in range(len(Ks)): fitK[li].append(Ks[li]); fitV[li].append(Vs[li])
    tuK = [[] for _ in range(8)]; tuV = [[] for _ in range(8)]
    for row in tune_books:
        Ks, Vs = book_keys(model, tok, row["text"], kv)
        for li in range(len(Ks)): tuK[li].append(Ks[li]); tuV[li].append(Vs[li])
    res = {"PG19": {}}
    for li in range(8):
        res["PG19"][str(li)] = probe(fitK[li], fitV[li], tuK[li], tuV[li])
        print("PG19 layer", li, {k: round(v, 4) for k, v in res["PG19"][str(li)].items()}, flush=True)
    del fitK, fitV, tuK, tuV
    torch.cuda.empty_cache()
    # LoCoMo 对照：E028 键（fit/tune 划分，按 episode 作为流）
    data = torch.load("/hy-tmp/e028_keys.pt", mmap=True, weights_only=False, map_location="cpu")["data"]
    res["LoCoMo"] = {}
    for li in range(8):
        fK = [torch.cat([c[li][0] for c in ep["chunks"]]) for ep in data["fit"]]
        fV = [torch.cat([c[li][1] for c in ep["chunks"]]) for ep in data["fit"]]
        tK = [torch.cat([c[li][0] for c in ep["chunks"]]) for ep in data["tune"]]
        tV = [torch.cat([c[li][1] for c in ep["chunks"]]) for ep in data["tune"]]
        res["LoCoMo"][str(li)] = probe(fK, fV, tK, tV)
        print("LoCoMo layer", li, {k: round(v, 4) for k, v in res["LoCoMo"][str(li)].items()}, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
