#!/usr/bin/env bash
# Evaluate planner configs on the validation scenes; the exact command behind every reported number.
# Usage: bash assignment/training/planning/run.sh OUT_DIR SCENES "SEEDS" CONFIG_JSON [CONFIG_JSON ...]
#   e.g. bash assignment/training/planning/run.sh runs/screen 50 "0" '{"candidates":16}' '{"cost":"traj"}'
# Env: WORKERS (default 16; keep fixed across compared runs), HORIZON (default 1795).
set -euo pipefail
cd "$(dirname "$0")/../../.."
cmd="run.sh $*" out=$1 scenes=$2 seeds=$3
shift 3
mkdir -p "$out"
export MUJOCO_GL=egl
{
  echo "# $cmd"
  echo "# $(date -u +%FT%TZ) $(git rev-parse --short HEAD) $(nvidia-smi --query-gpu=name --format=csv,noheader) workers=${WORKERS:-16}"
  python -m assignment.training.planning.evaluate \
    checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
    --world-model checkpoints/jepa/smwm-c3/model.pt \
    --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
    --scenes "$scenes" --target-count 4 --horizon "${HORIZON:-1795}" --sample-seeds $seeds \
    --configs "$@" --workers "${WORKERS:-16}" --out-dir "$out"
} 2>&1 | tee -a "$out/run.log"
