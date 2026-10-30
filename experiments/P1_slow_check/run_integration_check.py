"""P1 模型级集成检查：(1) 初始化时慢层为零，损失与无慢层逐位一致；(2) 规律项与梯度有限，梯度流到慢层参数。"""
import argparse, importlib.util, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
import run_inference as ri
from train.train_utils import freeze_backbone
from holistic.rls_metis import install_rls, uninstall_rls
from holistic.slow_layer import install_slow, pop_aux
spec = importlib.util.spec_from_file_location("e25", ROOT / "experiments/E025_G1e_train/train.py")
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
E13 = T.E13
_, test = T.load_qa(pilot=True)
ep = test[0]
load = argparse.Namespace(checkpoint_path="/hy-tmp/metis-models/Metis-4B", model_path=None, tokenizer_path=None,
                          backbone_type="qwen3_5", device="cuda", dtype="bf16")
model, tok, dev = ri.load_model_and_tokenizer(load)
freeze_backbone(model)
out = {}
torch.manual_seed(10)
install_rls(model, lam=0.9, readout_den="abs", p0_scale=0.1)
E13.reinit_memory(model)
for blk in model.model.metis_blocks:
    if blk.local_memory is not None:
        blk.mem_norm.weight.data.fill_(0.0)
model.eval()
with torch.no_grad():
    out["loss_no_slow"] = float(E13.episode_loss(model, tok, dev, ep).item())
uninstall_rls(model)
torch.manual_seed(10)
install_rls(model, lam=0.9, readout_den="abs", p0_scale=0.1)
E13.reinit_memory(model)
for blk in model.model.metis_blocks:
    if blk.local_memory is not None:
        blk.mem_norm.weight.data.fill_(0.0)
n = install_slow(model, rank=64)
out["slow_layers"] = n
out["slow_params_total"] = sum(b.hyper_memory.slow.n_params() for b in model.model.metis_blocks if b.local_memory is not None)
model.train()
for p in model.parameters():
    p.requires_grad_(False)
for b in model.model.metis_blocks:
    if b.local_memory is not None:
        for p in b.hyper_memory.slow.parameters():
            p.requires_grad_(True)
loss = E13.episode_loss(model, tok, dev, ep)
aux = pop_aux(model)
out["loss_with_slow_init"] = float(loss.item())
out["aux_loss_init"] = float(aux.item()) if aux is not None else None
out["loss_bitwise_equal_init"] = (out["loss_with_slow_init"] == out["loss_no_slow"])
total = loss + 0.1 * aux
total.backward()
g = [b.hyper_memory.slow.Rv.grad for b in model.model.metis_blocks if b.local_memory is not None]
out["grad_Rv_nonzero_layers"] = int(sum(1 for x in g if x is not None and float(x.norm()) > 0))
out["grad_finite"] = bool(all(torch.isfinite(x).all().item() for x in g if x is not None))
Path(ROOT / "experiments/P1_slow_check/integration.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1), flush=True)
