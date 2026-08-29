#!/bin/bash
# Plateau-ablation cell runner. One cell per machine, one 200k-step run on
# reInvent2019_wide, seed 42, v2 lr/ent (held constant across cells).
# See docs/specs/2026-08-29-plateau-ablation-design.md.
#
#   ./run_ablation_cell.sh C   # control: v1 ratio reward, 1 frame  (must plateau)
#   ./run_ablation_cell.sh A   # v1 ratio reward, 4 frames          (isolates stacking)
#   ./run_ablation_cell.sh B   # v2 reward + racing line, 1 frame   (isolates reward)
#
# Run from inside deepracer/ with docker available. Non-interactive; logs to
# logs/ablation_<cell>.log. Training artifacts land in runs/ and checkpoints/
# under experiment name ablation_<cell>.
set -euo pipefail

CELL="${1:?usage: run_ablation_cell.sh C|A|B}"
STEPS="${STEPS:-200000}"
WORLD="reInvent2019_wide"

case "$CELL" in
    C) REWARD="v1"; FRAMES=1 ;;
    A) REWARD="v1"; FRAMES=4 ;;
    B) REWARD="v2"; FRAMES=1 ;;
    *) echo "unknown cell '$CELL' (want C, A, or B)"; exit 1 ;;
esac

EXPERIMENT="ablation_${CELL}"
mkdir -p logs

echo "=== cell $CELL: reward=$REWARD frames=$FRAMES steps=$STEPS world=$WORLD"

# 1. Reward selection. The sim mounts configs/ read-only and loads
#    configs/reward_function.py, so the swap must happen before the sim starts.
#    v1 is the recovered original (self-contained, no racing-line import).
if [ "$REWARD" = "v1" ]; then
    if ! grep -q "Progress-dominated (60%)" ../analysis/reward_v1.py; then
        echo "ABORT: ../analysis/reward_v1.py does not look like the recovered v1 reward"
        exit 1
    fi
    cp configs/reward_function.py "configs/.reward_function_v2_backup.py"
    cp ../analysis/reward_v1.py  configs/reward_function.py
    echo "Active reward <- analysis/reward_v1.py (v2 backed up)"
else
    # v2 is the checked-in configs/reward_function.py; verify it, don't trust it.
    if ! grep -q "racing_line_match" configs/reward_function.py; then
        echo "ABORT: configs/reward_function.py is not the v2 reward (was a v1 swap left behind?)"
        exit 1
    fi
    echo "Active reward = v2 (checked in)"
fi

# 2. World selection (same mechanism as part1_train.py).
python - <<PY
import yaml
p = 'configs/environment_params.yaml'
d = yaml.safe_load(open(p))
if d.get('WORLD_NAME') != '$WORLD':
    d['WORLD_NAME'] = '$WORLD'
    yaml.safe_dump(d, open(p, 'w'), default_flow_style=False)
    print('WORLD_NAME -> $WORLD')
else:
    print('WORLD_NAME already $WORLD')
PY

# 3. Sim up (PACE-parity resource cap: 3 CPUs, 6g -- do not change, see spec).
bash scripts/start_deepracer.sh -C 3 -M 6g

# 4. Train. DR_NUM_FRAMES is read by src.transforms at import time.
export DR_NUM_FRAMES="$FRAMES"
echo "Training: experiment=$EXPERIMENT DR_NUM_FRAMES=$DR_NUM_FRAMES"
python -m src.run --experiment "$EXPERIMENT" --steps "$STEPS" \
    2>&1 | tee "logs/${EXPERIMENT}.log"

echo "=== cell $CELL done. Artifacts: runs/deepracer-v0__${EXPERIMENT}__*  checkpoints/${EXPERIMENT}/"
