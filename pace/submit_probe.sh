#!/bin/bash
# Submit the Revision 8 ICE probe from any directory. probe.sbatch writes its
# log to logs/ under the repo root, which SLURM needs to exist before the job
# starts (a fresh clone has none).
#   PY=... DR_SIF=... bash pace/submit_probe.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PY:?set PY}" "${DR_SIF:?set DR_SIF}"
[ -f "$DR_SIF" ] || { echo "DR_SIF=$DR_SIF does not exist; build it once first: DR_SIF=$DR_SIF bash pace/build_sif.sh" >&2; exit 1; }
mkdir -p logs
sbatch --export=ALL pace/probe.sbatch
