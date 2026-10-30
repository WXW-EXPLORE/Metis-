"""诊断（忠实复现 train.py 顺序）：种子 → 加载 → 安装 → reinit → [慢层] → mn 覆盖 → 初始化评测。不作为结论。
variant: noslow | slow | slow_rng（慢层安装后恢复随机数状态）。"""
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
variant = sys.argv[1]
torch.manual_seed(10); __import__("random").seed(10)
_, test = T.load_qa(pilot=True)
val = test[:100]
load = argparse.Namespace(checkpoint_path="/hy-tmp/metis-models/Metis-4B", model_path=None, tokenizer_path=None,
                          backbone_type="qwen3_5", device="cuda", dtype="bf16")
model, tok, dev = ri.load_model_and_tokenizer(load)
freeze_backbone(model)
install_rls(model, lam=0.9, readout_den="abs", p0_scale=0.1)
E13.reinit_memory(model)
if variant.startswith("slow"):
    st = torch.random.get_rng_state()
    install_slow(model, rank=64)
    if variant == "slow_rng":
        torch.random.set_rng_state(st)
for blk in model.model.metis_blocks:
    if blk.local_memory is not None:
        blk.mem_norm.weight.data.fill_(0.0)
print(variant, E13.evaluate(model, tok, dev, val)["nll_mean"], flush=True)
