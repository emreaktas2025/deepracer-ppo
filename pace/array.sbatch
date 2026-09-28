#!/bin/bash
#SBATCH --job-name=dr-rev8
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/rev8-%A_%a.out
# --time and --array are passed by pace/submit.sh (walltime from the probe).
# CPU-only: no --gres, so ICE's GPU caps do not apply.
set -euo pipefail
exec bash pace/run_cell.sh "$SLURM_ARRAY_TASK_ID"
