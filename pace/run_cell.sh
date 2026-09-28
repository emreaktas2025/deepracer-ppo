#!/bin/bash
# One Revision 8 DeepRacer run: array index -> (cell, seed) -> isolated sim ->
# train, resuming when this run's checkpoint exists. On SIGUSR1 (sent by SLURM
# before walltime) the trainer checkpoints and stops, and the task requeues.
#   PY=/path/to/deepracer/bin/python bash pace/run_cell.sh INDEX
# Overrides for the probe: STEPS (budget), RUN_TAG (subdirectory).
set -euo pipefail
INDEX="${1:?usage: run_cell.sh INDEX}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:?set PY to the deepracer env python}"
cd "$REPO/deepracer"
# On ICE (Apptainer) the image must already exist, or start_deepracer.sh would
# pull and build it in every task at once (checked from deepracer/, where
# start_deepracer.sh resolves it). The local Docker smoke run has no SIF.
if command -v apptainer >/dev/null 2>&1; then
    : "${DR_SIF:?set DR_SIF to the image built by pace/build_sif.sh}"
    [ -f "$DR_SIF" ] || { echo "DR_SIF=$DR_SIF does not exist; build it once first: DR_SIF=$DR_SIF bash pace/build_sif.sh" >&2; exit 1; }
fi

# Capture first, then eval: `eval "$(cmd)"` ignores cmd's exit status, so a
# failing manifest.py or jobenv.py would not abort under set -e.
out=$("$PY" ../pace/manifest.py --index "$INDEX")
eval "$out"
STEPS="${STEPS:-$BUDGET}"
RUN_ROOT="${DR_RUN_ROOT:-$HOME/scratch/deepracer-rev8}"
RUN_DIR="$RUN_ROOT/${RUN_TAG:-cells}/${CELL}_seed${SEED}"
mkdir -p "$RUN_DIR"

out=$("$PY" ../pace/jobenv.py)
eval "$out"
export DR_CONFIGS_DIR="$RUN_DIR/configs"
"$PY" ../pace/prepare_configs.py --dest "$DR_CONFIGS_DIR" --world "$WORLD" >/dev/null
export DR_NUM_FRAMES="$NUM_FRAMES" DR_STACK_MODE="$STACK_MODE"
export PYTHONPATH="packages${PYTHONPATH:+:$PYTHONPATH}"

cleanup() { bash scripts/stop_deepracer.sh >/dev/null 2>&1 || true; }
trap cleanup EXIT
bash scripts/start_deepracer.sh -C "${DR_SIM_CPUS:-4}" -M "${DR_SIM_MEM:-8g}" -W "$WORLD"

ARGS=(--experiment "rev8_${CELL}_seed${SEED}" --steps "$STEPS" --seed "$SEED"
      --reward "$REWARD" --run-dir "$RUN_DIR")
[ "$FIX_DONES" = "true" ] && ARGS+=(--fix-dones)
[ -f "$RUN_DIR/checkpoints/ppo_agent_full.pt" ] && ARGS+=(--resume)

# v2's racing-line term (configs/_racing_line_helper.py) reads WORLD_NAME in
# this client process and scores the centerline band instead when it is unset.
# The archived v2 client never set it (nothing in part1_train.py, run.py or the
# launchers does), so v2 trained on the fallback. Ruling: the cells reproduce
# what the archived v2 actually trained on, so it must stay unset here.
# run.py records it as racing_line_world in manifest.json.
unset WORLD_NAME

echo "=== index=$INDEX cell=$CELL seed=$SEED reward=$REWARD frames=$NUM_FRAMES stack=$STACK_MODE fix_dones=$FIX_DONES steps=$STEPS"
echo "=== run_dir=$RUN_DIR instance=$DR_INSTANCE ports=$DR_GYM_PORT/$DR_GAZEBO_PORT/$DR_ROS_PORT"

"$PY" -m src.run "${ARGS[@]}" &
TRAIN_PID=$!
REQUEUE=0
on_usr1() { REQUEUE=1; kill -USR1 "$TRAIN_PID" 2>/dev/null || true; }
trap on_usr1 USR1
while kill -0 "$TRAIN_PID" 2>/dev/null; do wait "$TRAIN_PID" || true; done

COMPLETED=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['completed'])" "$RUN_DIR/manifest.json")
if [ "$COMPLETED" = "True" ]; then
    echo "=== completed"
elif [ "$REQUEUE" = "1" ] && [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "=== walltime: checkpointed, requeueing"
    # Stop the sim now, not from the EXIT trap: the requeue kills this job, and
    # could cut the instance stop short.
    cleanup; trap - EXIT
    scontrol requeue "${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}"
else
    echo "=== training exited without completing and without a walltime signal"
    exit 1
fi
