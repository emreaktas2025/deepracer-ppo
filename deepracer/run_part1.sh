#!/bin/bash
# Stop immediately if any command fails or any piped command fails.
set -euo pipefail

# Force a non-interactive matplotlib backend so plot_metrics() does not open
# a GUI window via plt.show() and block waiting for the user to dismiss it.
export MPLBACKEND=Agg

# PACE-specific: assumes you've already activated the env in your tmux session
# before running this script. No cd or source here.

python part1_train.py --phase train_wide      --steps-wide 700000
python part1_train.py --phase finetune_track  --steps-finetune 200000
python part1_train.py --phase finetune_vegas  --steps-finetune 100000
python part1_train.py --phase evaluate
python part1_train.py --phase demo
