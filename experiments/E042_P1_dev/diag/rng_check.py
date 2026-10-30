"""诊断：慢层安装是否通过随机数状态改变初始化评测（Gumbel 选择噪声）。不作为结论。"""
import argparse, importlib.util, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
import run_inference as ri
from train.train_utils import freeze_backbone
from holistic.rls_metis import install_rls
from holistic.slow_layer import install_slow
spec = importlib.util.spec_from_file_location("e25", ROOT / "experiments/E025_G1e_train/train.py")
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
E13 = T.E13
_, test = T.load_qa(pilot=True)
val = test[:100]
load = argparse.Namespace(checkpoint_path="/hy-tmp/metis-models/Metis-4B", model_path=None, tokenizer_path=None,
                          backbone_type="qwen3_5", device="cuda", dtype="bf16")
model, tok, dev = ri.load_model_and_tokenizer(load)
freeze_backbone(model)

def build(with_slow, keep_rng):
    torch.manual_seed(10)
    install_rls(model, lam=0.9, readout_den="abs", p0_scale=0.1)
    E13.reinit_memory(model)
    for blk in model.model.metis_blocks:
        if blk.local_memory is not None:
            blk.mem_norm.weight.data.fill_(0.0)
    if with_slow:
        st = torch.random.get_rng_state()
        install_slow(model, rank=64)
        if keep_rng:
            torch.random.set_rng_state(st)
    E13.evaluate.__globals__  # noqa
    return E13.evaluate(model, tok, dev, val)["nll_mean"]

from holistic import rls_metis as R
a = build(False, False)
print("A no_slow:", a, flush=True)
b = build(True, False)
print("B slow (rng consumed):", b, flush=True)
c = build(True, True)
print("C slow (rng restored):", c, flush=True)
