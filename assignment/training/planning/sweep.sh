#!/usr/bin/env bash
# Run planner configs on the dev set (first 50 val scenes x sample seeds 0 2 3), then print the
# sweep table against the baseline planner. Run from the repo root, inside tmux on a VM:
#   WORKERS=8 bash assignment/training/planning/sweep.sh phase1
# Each config writes its own JSON as soon as it finishes, so a partial run is still usable.
# SCENES=300 gives the official benchmark (same commands, all 300 val scenes).
set -euo pipefail
export MUJOCO_GL=egl
PHASE=${1:?usage: sweep.sh phase1}
OUT=${OUT:-runs/dev}
SCENES=${SCENES:-50}

BASE='{"candidates":16,"execute":1,"generate":16,"tau":0.25}'
case $PHASE in
  # Ordered by priority: the baseline first (reference and agent_s), then the likely winners.
  # candidates 8/16/32/48 at execute 1 is the score-vs-compute curve (Experiment B).
  phase1) CONFIGS=(
    "$BASE"
    '{"candidates":16,"execute":2,"generate":16,"tau":0.25}'
    '{"candidates":32,"execute":1,"generate":16,"tau":0.25}'
    '{"candidates":32,"execute":2,"generate":16,"tau":0.25}'
    '{"candidates":48,"execute":1,"generate":16,"tau":0.25}'
    '{"candidates":16,"execute":4,"generate":16,"tau":0.25}'
    '{"candidates":16,"execute":1,"generate":16,"tau":0.15}'
    '{"candidates":16,"execute":1,"generate":16,"tau":0.4}'
    '{"candidates":8,"execute":1,"generate":16,"tau":0.25}'
  ) ;;
  *) echo "unknown phase $PHASE"; exit 1 ;;
esac

python -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt --kind goal \
  --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes "$SCENES" --sample-seeds 0 2 3 --workers "${WORKERS:-8}" --out-dir "$OUT" \
  --configs "${CONFIGS[@]}"
python -m assignment.training.planning.compare --sweep "$OUT"/*.json --base "$BASE"
