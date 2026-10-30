#!/usr/bin/env bash
# 修订后的正式基线（缩放 1.0）：GDN 与 RLS（abs），种子 0–2，交替运行。设计：docs/design_revision_mn_scale.md
set -u
cd "$(dirname "$0")/../.."
source /hy-tmp/venv-metis/bin/activate
export PYTHONPATH=.:src
O=experiments/R2_baseline_s10/runs
COMMON="--readout_den abs --max_train_tokens 3000 --n_test 100 --mn_scale 1.0"
run() { local n=$1; shift; [ -f $O/$n/summary.json ] && { echo "skip $n"; return; }; echo "start $n $(date)"; python -u experiments/E025_G1e_train/train.py $COMMON "$@" --out $O/$n > $O/$n.log 2>&1 || { echo "FAILED $n (exit $?) $(date)"; exit 1; }; echo "done $n $(date)"; }
for s in 0 1 2; do
  run GDN_s$s --arm GDN --seed $s --lr 1e-4
  run RLS_s$s --arm K1_full --seed $s --lam 0.9 --lr 1e-4
done
echo "ALL DONE $(date)"
