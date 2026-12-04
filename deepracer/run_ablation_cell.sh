#!/bin/bash
# Plateau-ablation cell runner (local Mac edition). One cell at a time, on
# reInvent2019_wide, seed 42, v2 lr/ent held constant across cells.
# See docs/specs/2026-08-29-plateau-ablation-design.md.
#
#   ./run_ablation_cell.sh C            # control: v1 ratio reward, 1 frame (must plateau)
#   ./run_ablation_cell.sh A            # v1 ratio reward, 4 frames (isolates stacking)
#   ./run_ablation_cell.sh B            # v2 reward + racing line, 1 frame (isolates reward)
#   RESUME=1 ./run_ablation_cell.sh A   # continue a multi-night cell where it stopped
#
# Interrupt with a single Ctrl+C: the trainer finishes the current update,
# saves a full-state checkpoint (optimizer + step count + LR schedule), and
# exits. Next night: rerun with RESUME=1. All cells must use identical
# SIM_CPUS/SIM_MEM on the same machine — internal consistency is what makes
# the comparison valid.
set -euo pipefail

CELL="${1:?usage: [RESUME=1] run_ablation_cell.sh C|A|B}"
STEPS="${STEPS:-307200}"        # 600 updates x 512; A/B may stop early per spec
RESUME="${RESUME:-0}"
SIM_CPUS="${SIM_CPUS:-6}"       # identical for every cell; recorded in the log
SIM_MEM="${SIM_MEM:-6g}"
WORLD="reInvent2019_wide"
PY="${PY:-$HOME/miniconda3/envs/deepracer/bin/python}"

case "$CELL" in
    C) REWARD="v1"; FRAMES=1 ;;
    A) REWARD="v1"; FRAMES=4 ;;
    B) REWARD="v2"; FRAMES=1 ;;
    *) echo "unknown cell '$CELL' (want C, A, or B)"; exit 1 ;;
esac

EXPERIMENT="ablation_${CELL}"
V2_BACKUP="configs/.reward_function_v2_backup.py"
mkdir -p logs

[ -x "$PY" ] || { echo "ABORT: python not found at $PY (set PY=...)"; exit 1; }

is_v1() { grep -q "Progress-dominated (60%)" "$1"; }
is_v2() { grep -q "racing_line_match"        "$1"; }

echo "=== cell $CELL: reward=$REWARD frames=$FRAMES steps=$STEPS resume=$RESUME sim=${SIM_CPUS}cpu/${SIM_MEM}"

# 1. Reward selection — idempotent, so RESUME nights don't re-swap or abort.
#    The sim mounts configs/ read-only and loads configs/reward_function.py,
#    so the right file must be in place before the sim starts.
if [ "$REWARD" = "v1" ]; then
    if is_v1 configs/reward_function.py; then
        echo "Active reward already v1"
    else
        is_v1 ../analysis/reward_v1.py || { echo "ABORT: ../analysis/reward_v1.py is not the recovered v1 reward"; exit 1; }
        [ -f "$V2_BACKUP" ] || cp configs/reward_function.py "$V2_BACKUP"
        cp ../analysis/reward_v1.py configs/reward_function.py
        echo "Active reward <- analysis/reward_v1.py (v2 backed up)"
    fi
else
    if is_v2 configs/reward_function.py; then
        echo "Active reward = v2"
    elif [ -f "$V2_BACKUP" ] && is_v2 "$V2_BACKUP"; then
        cp "$V2_BACKUP" configs/reward_function.py
        echo "Active reward <- restored v2 from backup"
    else
        echo "ABORT: configs/reward_function.py is not v2 and no backup exists"; exit 1
    fi
fi

# 2. World selection (same mechanism as train_time_trial.py).
"$PY" - <<PY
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

# 3. Sim up. Reuse a running container only when resuming the same cell
#    (reward file is mounted from disk, so a fresh cell needs a fresh sim to
#    guarantee the swap took effect).
if docker ps --format '{{.Names}}' | grep -q '^deepracer$'; then
    if [ "$RESUME" = "1" ]; then
        echo "Sim container already running — reusing (resume)"
    else
        echo "Sim container running from a previous session — restarting for a clean cell"
        bash scripts/stop_deepracer.sh || docker rm -f deepracer
        bash scripts/start_deepracer.sh -C "$SIM_CPUS" -M "$SIM_MEM"
    fi
else
    bash scripts/start_deepracer.sh -C "$SIM_CPUS" -M "$SIM_MEM"
fi

# 4. Train. DR_NUM_FRAMES is read by src.transforms at import time.
#    caffeinate keeps the Mac awake for the duration of the run (display may
#    still sleep); single Ctrl+C stops cleanly with a resumable checkpoint.
export DR_NUM_FRAMES="$FRAMES"
export PYTHONPATH="packages${PYTHONPATH:+:$PYTHONPATH}"
RESUME_FLAG=""
[ "$RESUME" = "1" ] && RESUME_FLAG="--resume"

echo "Training: experiment=$EXPERIMENT DR_NUM_FRAMES=$DR_NUM_FRAMES $RESUME_FLAG"
caffeinate -dims "$PY" -m src.run \
    --experiment "$EXPERIMENT" --steps "$STEPS" $RESUME_FLAG \
    2>&1 | tee -a "logs/${EXPERIMENT}.log"

# 5. Protect the tracked Part-1 model: run.py's completion path writes its
#    final model to models/ppo_agent.pt, which is a committed repo artifact.
#    Move the ablation's copy into the (gitignored) checkpoints dir and restore
#    the original. No-op when the run stopped early (no final write happened).
if ! git diff --quiet -- models/ppo_agent.pt 2>/dev/null; then
    mv models/ppo_agent.pt "checkpoints/${EXPERIMENT}/final_model.pt"
    git checkout -- models/ppo_agent.pt
    echo "Ablation final model -> checkpoints/${EXPERIMENT}/final_model.pt (tracked models/ppo_agent.pt restored)"
fi

echo "=== cell $CELL session done. Artifacts: runs/deepracer-v0__${EXPERIMENT}__*  checkpoints/${EXPERIMENT}/"
echo "=== to continue a stopped cell: RESUME=1 ./run_ablation_cell.sh $CELL"
