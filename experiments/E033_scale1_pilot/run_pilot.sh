#!/usr/bin/env bash
# E033：缩放 1.0 下的 pilot 训练（P0 与 P3）。设计：docs/design_E033_scale1_pilot.md
set -u
cd "$(dirname "$0")/../.."
source /hy-tmp/venv-metis/bin/activate
export PYTHONPATH=.:src
COMMON="--pilot --seed 10 --readout_den abs --max_train_tokens 3000 --n_test 100 --mn_scale 1.0"
O=experiments/E033_scale1_pilot/runs
run() { local n=$1; shift; [ -f $O/$n/summary.json ] && { echo "skip $n"; return; }; echo "start $n $(date)"; python -u experiments/E025_G1e_train/train.py $COMMON "$@" --out $O/$n > $O/$n.log 2>&1 || { echo "FAILED $n (exit $?) $(date)"; exit 1; }; echo "done $n $(date)"; }
run S1_P0_K1 --arm K1_full --lam 0.9 --lr 1e-4
run S1_P3_GDN --arm GDN --lr 1e-4
echo "ALL DONE $(date)"
