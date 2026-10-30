#!/usr/bin/env bash
cd "$(dirname "$0")/../../.."
source /hy-tmp/venv-metis/bin/activate
export PYTHONPATH=.:src
for v in noslow slow slow_rng; do python -u experiments/E042_P1_dev/diag/rng_check2.py $v 2>/dev/null | grep -E "^(noslow|slow|slow_rng) "; done > experiments/E042_P1_dev/diag/rng_check2.log
echo DONE >> experiments/E042_P1_dev/diag/rng_check2.log
