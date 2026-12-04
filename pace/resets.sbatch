#!/bin/bash
#SBATCH --job-name=resets
#SBATCH --array=0-7
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/resets-%A_%a.out
# The reset study's 600 benchmark runs as 8 array tasks of 8 workers each. CPU only.
# From the repo root on ICE, in a clone that has the tag prereg-resets-v1:
#   mkdir -p logs && PY=/path/to/env/bin/python sbatch --export=ALL pace/resets.sbatch
# PY is a Python 3.12 with requirements.txt installed (Box2D needs swig to build).
# main_sweep.py refuses to train unless the frozen files match the tag, and skips a
# run whose record exists, so a requeued or resubmitted task carries on where it
# stopped. Records land in deepracer/sweeps/resets/main/.
set -euo pipefail
: "${PY:?set PY to the python that has requirements.txt installed}"
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"
# One thread per run: the workers are the parallelism.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "$PY" deepracer/resets/main_sweep.py --workers "$SLURM_CPUS_PER_TASK" --shard "$SLURM_ARRAY_TASK_ID/8"
