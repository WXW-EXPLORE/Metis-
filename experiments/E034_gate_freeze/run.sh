#!/usr/bin/env bash
# E034：GDN 冻结门控（pilot，缩放 2.0）。设计：docs/design_E034_gate_freeze.md
set -u
cd "$(dirname "$0")/../.."
source /hy-tmp/venv-metis/bin/activate
export PYTHONPATH=.:src
O=experiments/E034_gate_freeze/runs
[ -f $O/GDN_frozen/summary.json ] && { echo skip; exit 0; }
echo "start $(date)"
python -u experiments/E025_G1e_train/train.py --pilot --seed 10 --readout_den abs --max_train_tokens 3000 --n_test 100 --arm GDN --lr 1e-4 --freeze_gates --out $O/GDN_frozen > $O/GDN_frozen.log 2>&1 || { echo "FAILED $?"; exit 1; }
echo "done $(date)"
