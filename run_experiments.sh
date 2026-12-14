#!/usr/bin/env bash
# Trains every variant for every seed on a single GPU. The variants of one seed run
# concurrently: one run uses ~20% of an L4 because CPU data loading is the
# bottleneck, so each run gets 2 of the 8 vCPUs' worth of loader workers.
# Re-running the script resumes unfinished runs; finished runs are left as they are.
#
# Usage:
#   tmux new -d -s train ./run_experiments.sh
#   VARIANTS="gated_shared hidden_bias" ./run_experiments.sh

set -u
cd "$(dirname "$0")"
mkdir -p logs

VARIANTS=${VARIANTS:-"standard recurrent depth_embed gated"}
SEEDS=${SEEDS:-"42 43 44"}

for seed in $SEEDS; do
  for variant in $VARIANTS; do
    .venv/bin/python train.py --variant "$variant" --seed "$seed" --num-workers 2 --resume \
      >> "logs/cifar10_${variant}_seed${seed}.log" 2>&1 &
  done
  wait
done
