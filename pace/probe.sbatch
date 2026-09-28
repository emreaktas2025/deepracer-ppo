#!/bin/bash
#SBATCH --job-name=dr-rev8-probe
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/rev8-probe-%j.out
# Revision 8 probe: 2,048 steps of cell C (throughput, from manifest.json's
# session sps) and the geometry probe. Must run before 2026-10-05.
#   PY=... DR_SIF=... bash pace/submit_probe.sh   (creates logs/, then sbatch)
set -euo pipefail
ROOT="${DR_RUN_ROOT:-$HOME/scratch/deepracer-rev8}"
STEPS=2048 RUN_TAG=probe bash pace/run_cell.sh 0
bash pace/run_geometry_probe.sh "$ROOT/probe/geometry"
"$PY" -c "import json; m=json.load(open('$ROOT/probe/C_seed0/manifest.json')); print('SPS per session:', [s['sps'] for s in m['sessions']], 'cpu:', m['sessions'][-1]['cpu'])"
