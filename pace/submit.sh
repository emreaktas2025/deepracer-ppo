#!/bin/bash
# Submit the Revision 8 array from the repo root on ICE.
#   PY=... DR_SIF=... bash pace/submit.sh WALLTIME [MAX_CONCURRENT] [INDICES]
# e.g. bash pace/submit.sh 08:00:00 8 0-34
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PY:?set PY}" "${DR_SIF:?set DR_SIF}"
mkdir -p logs
sbatch --time="${1:?walltime}" --array="${3:-0-34}%${2:-8}" --export=ALL pace/array.sbatch
