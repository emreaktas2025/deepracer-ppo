#!/bin/bash
# Submit the Revision 8 array from the repo root on ICE.
#   PY=... DR_SIF=... bash pace/submit.sh WALLTIME [MAX_CONCURRENT] [INDICES]
# e.g. bash pace/submit.sh 08:00:00 8 0-34
set -euo pipefail
cd "$(dirname "$0")/.."
# The array runs only pre-registered code: the prereg-v8 tag must exist in
# this clone (fetch it onto ICE at freeze time: git fetch --tags) and HEAD must
# descend from it. submit_probe.sh and the local smoke run are not guarded.
git rev-parse -q --verify refs/tags/prereg-v8 >/dev/null || { echo "refused: tag prereg-v8 does not exist in this clone; run git fetch --tags first" >&2; exit 1; }
git merge-base --is-ancestor prereg-v8 HEAD || { echo "refused: HEAD does not descend from prereg-v8" >&2; exit 1; }
: "${PY:?set PY}" "${DR_SIF:?set DR_SIF}"
# A mistyped DR_SIF would make every concurrent task pull and build the image
# at once, racing on the same files. Build it once first.
[ -f "$DR_SIF" ] || { echo "DR_SIF=$DR_SIF does not exist; build it once first: DR_SIF=$DR_SIF bash pace/build_sif.sh" >&2; exit 1; }
mkdir -p logs
sbatch --time="${1:?walltime}" --array="${3:-0-34}%${2:-8}" --export=ALL pace/array.sbatch
