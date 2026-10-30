#!/usr/bin/env bash
# E042：P1 慢层与 P1_shuf 的开发划分检验（设计：docs/design_E042_P1_dev.md）
set -u
cd "$(dirname "$0")/../.."
source /hy-tmp/venv-metis/bin/activate
export PYTHONPATH=.:src
O=experiments/E042_P1_dev/runs
COMMON="--pilot --readout_den abs --max_train_tokens 3000 --n_test 100 --mn_scale 1.0 --lr 1e-4 --arm K1_full --lam 0.9 --p0_scale 0.1 --slow_rank 64 --slow_alpha 0.1"
run() { local n=$1; shift; [ -f $O/$n/summary.json ] && { echo "skip $n"; return; }; echo "start $n $(date)"; python -u experiments/E025_G1e_train/train.py $COMMON "$@" --out $O/$n > $O/$n.log 2>&1 || { echo "FAILED $n (exit $?) $(date)"; exit 1; }; echo "done $n $(date)"; }
for s in 10 11; do
  run P1_s$s --seed $s
  run P1shuf_s$s --seed $s --slow_shuffle
done
echo "ALL DONE $(date)"
