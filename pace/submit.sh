#!/bin/bash
# Submit the Revision 8 array from the repo root on ICE.
#   PY=... DR_SIF=... bash pace/submit.sh WALLTIME [MAX_CONCURRENT] [INDICES]
# e.g. bash pace/submit.sh 08:00:00 8 0-34
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PY:?set PY}" "${DR_SIF:?set DR_SIF}"
# A mistyped DR_SIF would make every concurrent task pull and build the image
# at once, racing on the same files. Build it once first.
[ -f "$DR_SIF" ] || { echo "DR_SIF=$DR_SIF does not exist; build it once first: DR_SIF=$DR_SIF bash pace/build_sif.sh" >&2; exit 1; }
mkdir -p logs
sbatch --time="${1:?walltime}" --array="${3:-0-34}%${2:-8}" --export=ALL pace/array.sbatch
