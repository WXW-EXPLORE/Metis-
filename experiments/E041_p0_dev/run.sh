#!/usr/bin/env bash
# E041：开发划分上的 P0 扫描（运行前登记，见 docs/design_E041_p0_dev.md）
set -u
cd "$(dirname "$0")/../.."
source /hy-tmp/venv-metis/bin/activate
export PYTHONPATH=.:src
O=experiments/E041_p0_dev/runs
COMMON="--pilot --readout_den abs --max_train_tokens 3000 --n_test 100 --mn_scale 1.0 --lr 1e-4"
run() { local n=$1; shift; [ -f $O/$n/summary.json ] && { echo "skip $n"; return; }; echo "start $n $(date)"; python -u experiments/E025_G1e_train/train.py $COMMON "$@" --out $O/$n > $O/$n.log 2>&1 || { echo "FAILED $n (exit $?) $(date)"; exit 1; }; echo "done $n $(date)"; }
for s in 10 11; do
  run GDN_s$s --arm GDN --seed $s
  run RLS_p1_s$s --arm K1_full --seed $s --lam 0.9 --p0_scale 1.0
  run RLS_p01_s$s --arm K1_full --seed $s --lam 0.9 --p0_scale 0.1
  run RLS_p10_s$s --arm K1_full --seed $s --lam 0.9 --p0_scale 10.0
done
echo "ALL DONE $(date)"
