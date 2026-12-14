#!/usr/bin/env bash
# Trains every variant for every seed on a single GPU. The four variants of one seed
# run concurrently: one run uses ~20% of an L4 because CPU data loading is the
# bottleneck, so each run gets 2 of the 8 vCPUs' worth of loader workers.
# Re-running the script resumes unfinished runs; finished runs are left as they are.
#
# Usage: tmux new -d -s train ./run_experiments.sh

set -u
cd "$(dirname "$0")"
mkdir -p logs

for seed in 42 43 44; do
  for variant in standard recurrent depth_embed gated; do
    .venv/bin/python train.py --variant "$variant" --seed "$seed" --num-workers 2 --resume \
      >> "logs/cifar10_${variant}_seed${seed}.log" 2>&1 &
  done
  wait
done
