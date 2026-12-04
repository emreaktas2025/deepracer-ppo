#!/bin/bash
# End-to-end fine-tuning pipeline: baseline_oa -> train_oa -> evaluate_oa -> demo_oa
# -> baseline_h2b -> train_h2b -> evaluate_h2b -> demo_h2b -> restore.
#
# Run from inside deepracer/ with the deepracer conda env already activated.
# Expected wall-clock on PACE CPU: ~8-9 hours.
set -euo pipefail

python finetune_race_types.py --phase all \
    --steps-finetune 100000 \
    --finetune-lr 1e-4 \
    --demo-track reInvent2019_wide
