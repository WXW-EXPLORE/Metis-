#!/usr/bin/env bash
# E038：RLS 使用 orig 读出（pilot，缩放 2.0）。设计：docs/design_E038_readout_match.md
set -u
cd "$(dirname "$0")/../.."
source /hy-tmp/venv-metis/bin/activate
export PYTHONPATH=.:src
O=experiments/E038_readout_match/runs/RLS_orig
python -u experiments/E025_G1e_train/train.py --pilot --seed 10 --readout_den orig --max_train_tokens 3000 --n_test 100 --arm K1_full --lam 0.9 --lr 1e-4 --out $O > $O.log 2>&1
echo "EXIT=$?"
