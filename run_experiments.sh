#!/usr/bin/env bash
# Runs the full comparison on one task across 3 seeds (delegates to run_experiments.py).
# Usage: ./run_experiments.sh FetchPush-v4 500000
set -euo pipefail

ENV=${1:-FetchReach-v4}
STEPS=${2:-100000}

python run_experiments.py --env "$ENV" --steps "$STEPS" --seeds 0 1 2 --variants tqc_her sac_her sac ppo
