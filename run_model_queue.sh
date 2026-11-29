#!/bin/bash
# Usage: ./run_model_queue.sh <dataset> <model> [methods...]; runs the baselines for one model, k=5.
ds=$1; model=$2; shift 2
methods=${@:-vanilla_rag extra_baselines pyrag sure_rag ab_rag}
for m in $methods; do
  echo "=== $m on $ds / $model"
  uv run python run_on_dataset.py $ds $m --model $model --k 5
done
