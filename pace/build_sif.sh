#!/bin/bash
# One-time Apptainer image build on ICE (Revision 8, plan 1). Array tasks must
# never build concurrently; start_deepracer.sh skips the build when DR_SIF exists.
#   DR_SIF=$HOME/scratch/deepracer.sif bash pace/build_sif.sh
set -euo pipefail
cd "$(dirname "$0")/../deepracer"
SIF="${DR_SIF:?set DR_SIF to the image path, e.g. \$HOME/scratch/deepracer.sif}"
apptainer pull --force deepracer_base.sif docker://uzairakbar/deepracer:v0
yes no | apptainer build --ignore-fakeroot-command "$SIF" deepracer.def
echo "Built $SIF"
