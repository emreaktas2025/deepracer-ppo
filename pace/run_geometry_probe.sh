#!/bin/bash
# Geometry probe in its own isolated sim session (plan 1, Task 9).
#   PY=... bash pace/run_geometry_probe.sh OUT_DIR [MAX_STEPS]
set -euo pipefail
OUT="${1:?usage: run_geometry_probe.sh OUT_DIR [MAX_STEPS]}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:?set PY}"
cd "$REPO/deepracer"
mkdir -p "$OUT"
out=$("$PY" ../pace/jobenv.py)   # not eval "$(...)": that would ignore a failure under set -e
eval "$out"
export DR_CONFIGS_DIR="$OUT/configs"
"$PY" ../pace/prepare_configs.py --dest "$DR_CONFIGS_DIR" --world reInvent2019_wide >/dev/null
export DR_NUM_FRAMES=1 PYTHONPATH="packages${PYTHONPATH:+:$PYTHONPATH}"
trap 'bash scripts/stop_deepracer.sh >/dev/null 2>&1 || true' EXIT
bash scripts/start_deepracer.sh -C "${DR_SIM_CPUS:-4}" -M "${DR_SIM_MEM:-8g}" -W reInvent2019_wide
"$PY" ../pace/probe_geometry.py --out "$OUT/geometry.csv" --max-steps "${2:-200}"
"$PY" ../analysis/probe_geometry.py "$OUT/geometry.csv" | tee "$OUT/geometry_summary.txt"
