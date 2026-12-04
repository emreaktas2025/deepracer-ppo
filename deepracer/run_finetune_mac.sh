#!/bin/bash
# Mac-tuned fine-tuning pipeline with curriculum-style fine-tuning.
#
# Mirrors the time trial's wide → track → Vegas curriculum for both Object-Avoidance
# and Head-to-Bot. Uses racing-line shaping in OA/H2B reward functions
# (consistent with the time trial).
#
# Step budget per task (target ~13h Mac wall-clock total):
#   train_oa_wide:           50_000 steps  (primary — learns obstacle avoidance)
#   finetune_oa_track:       25_000 steps  (track geometry adaptation)
#   finetune_oa_vegas:       20_000 steps  (vegas geometry adaptation)
#   train_h2b_wide:          50_000 steps
#   finetune_h2b_track:      25_000 steps
#   finetune_h2b_vegas:      20_000 steps
# Total fine-tune steps: 190k (95k OA + 95k H2B).
#
# Plus 6 eval/baseline/demo phases (~30 min each on Mac) and 1 restore.
#
# Run with:
#   nohup caffeinate -dimsu bash run_finetune_mac.sh > pace_logs/finetune_mac.log 2>&1 &
#   echo $! > pace_logs/finetune_mac.pid
#   tail -f pace_logs/finetune_mac.log
set -uo pipefail   # NOT -e: we want to keep going even if one phase fails

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="$REPO_ROOT/pace_logs"

# Step budgets. Override via env var if needed:
#   STEPS_WIDE=75000 STEPS_TRACK=30000 STEPS_VEGAS=20000 bash run_finetune_mac.sh
STEPS_WIDE="${STEPS_WIDE:-50000}"
STEPS_TRACK="${STEPS_TRACK:-25000}"
STEPS_VEGAS="${STEPS_VEGAS:-20000}"
FINETUNE_LR="${FINETUNE_LR:-1e-4}"
DEMO_TRACK="${DEMO_TRACK:-reInvent2019_wide}"

# Force matplotlib to a non-interactive backend so plot_metrics() (called by
# the evaluate phases) does NOT open a GUI window via plt.show(). On Macs
# with XQuartz installed, DISPLAY is set, which would otherwise pick the
# MacOSX/TkAgg backend and block until the user dismisses the window.
# Agg writes the figure to disk via fig.savefig() and treats plt.show() as
# a no-op.
export MPLBACKEND=Agg

cd "$REPO_ROOT"
mkdir -p "$LOG_DIR"

stamp() { date '+%Y-%m-%d %H:%M:%S'; }

ts() {
    echo "[$(stamp)] $*"
}

run_phase() {
    local phase="$1"
    local extra_args="${2:-}"
    local log_file="$LOG_DIR/local_finetune_${phase}.log"

    # Per-phase wall-clock cap. Demo phases occasionally hang on Mac
    # (RecordVideo + Gazebo). Eval phases iterate 5 episodes x 3 tracks and
    # can take ~30 min. Training phases are bounded by their step count.
    local timeout_s
    case "$phase" in
        demo_oa|demo_h2b)        timeout_s=900   ;;   # 15 min — videos shouldn't take longer
        baseline_*|evaluate_*)   timeout_s=3600  ;;   # 60 min for 15 eval episodes
        train_*)                 timeout_s=21600 ;;   # 6 h cap for the wide phase
        finetune_*_track)        timeout_s=10800 ;;   # 3 h cap
        finetune_*_vegas)        timeout_s=10800 ;;   # 3 h cap
        restore)                 timeout_s=60    ;;
        *)                       timeout_s=10800 ;;
    esac

    ts "=== Phase: $phase (timeout ${timeout_s}s) ==="
    ts "  log -> $log_file"

    # `gtimeout` (GNU coreutils on Mac via brew) is preferred; fall back to
    # `timeout` if available, else run unbounded with a warning.
    local timeout_cmd=""
    if command -v gtimeout >/dev/null 2>&1; then
        timeout_cmd="gtimeout --kill-after=30s ${timeout_s}s"
    elif command -v timeout >/dev/null 2>&1; then
        timeout_cmd="timeout --kill-after=30s ${timeout_s}s"
    else
        ts "  WARNING: no timeout command available; running $phase unbounded"
    fi

    # shellcheck disable=SC2086
    if $timeout_cmd python finetune_race_types.py --phase "$phase" \
            --demo-track "$DEMO_TRACK" \
            $extra_args \
            > "$log_file" 2>&1
    then
        ts "  $phase OK"
        return 0
    else
        local rc=$?
        if [[ "$rc" -eq 124 ]]; then
            ts "  $phase TIMED OUT after ${timeout_s}s — see $log_file"
        else
            ts "  $phase FAILED (exit $rc) — see $log_file"
        fi
        return $rc
    fi
}

# --- Pre-flight checks ----------------------------------------------------- #
ts "--- pre-flight ---"

if ! docker info >/dev/null 2>&1; then
    ts "FATAL: Docker daemon not reachable. Start Docker Desktop and retry."
    exit 1
fi
ts "Docker OK"

if [[ ! -f models/ppo_agent_final.pt ]]; then
    ts "FATAL: models/ppo_agent_final.pt missing. Run run_time_trial.sh first."
    exit 1
fi
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/deepracer/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    ts "FATAL: $PYTHON_BIN not executable. Set PYTHON_BIN env var."
    exit 1
fi
$PYTHON_BIN -c "
import sys, torch
m = torch.load('models/ppo_agent_final.pt', weights_only=False, map_location='cpu')
sd = m.state_dict() if hasattr(m, 'state_dict') else m
cam = sd['encoder.camera_encoder.image_encoder.1.network.0.weight'].shape
actor = sd['actor.2.weight'].shape
ok = (cam[1] == 4 and actor[0] == 15)
print('model arch:', 'v2' if ok else 'NOT v2', 'cam_in', cam[1], 'actor_out', actor[0])
sys.exit(0 if ok else 1)
" || { ts "FATAL: ppo_agent_final.pt is not v2 architecture."; exit 1; }
ts "v2 model OK"

if [[ -f configs/.reward_function_tt_backup.py ]]; then
    ts "FATAL: stale configs/.reward_function_tt_backup.py exists."
    ts "       The swap_reward() mechanism would skip backing up,"
    ts "       and 'restore' at the end would silently regress the active"
    ts "       reward. Delete first:"
    ts "         rm configs/.reward_function_tt_backup.py"
    exit 1
fi
ts "no stale reward backup"

if ! grep -q "racing_line_match" configs/reward_function.py; then
    ts "FATAL: configs/reward_function.py does not look like the v2 Time-Trial reward."
    ts "       (Did a previous fine-tuning run leave OA or H2B in place?)"
    exit 1
fi
ts "reward_function.py is v2 Time-Trial"

# Confirm racing-line JSONs exist for all 3 tracks (used by OA + H2B rewards)
for track in reInvent2019_wide reInvent2019_track Vegas_track; do
    if [[ ! -f "configs/racing_lines/${track}.json" ]]; then
        ts "FATAL: configs/racing_lines/${track}.json missing."
        exit 1
    fi
done
ts "all 3 racing-line JSONs present"

free_gb=$(df -g . | awk 'NR==2 {print $4}')
if [[ "$free_gb" -lt 5 ]]; then
    ts "WARNING: only ${free_gb}G free. Recommend >5G for checkpoints."
fi
ts "disk: ${free_gb}G free"

ts "--- pre-flight passed ---"

# --- Run the curriculum --------------------------------------------------- #
START="$(stamp)"
ts "STARTING fine-tuning curriculum (Mac) at $START"
ts "  STEPS_WIDE=$STEPS_WIDE  STEPS_TRACK=$STEPS_TRACK  STEPS_VEGAS=$STEPS_VEGAS"
ts "  LR=$FINETUNE_LR  DEMO_TRACK=$DEMO_TRACK"

# Object-Avoidance pipeline
run_phase baseline_oa        ""                                                                                              || true
run_phase train_oa           "--steps-finetune $STEPS_WIDE  --finetune-lr $FINETUNE_LR"                                       || true
run_phase finetune_oa_track  "--steps-finetune-track $STEPS_TRACK --finetune-lr $FINETUNE_LR"                                 || true
run_phase finetune_oa_vegas  "--steps-finetune-vegas $STEPS_VEGAS --finetune-lr $FINETUNE_LR"                                 || true
run_phase evaluate_oa        ""                                                                                              || true
run_phase demo_oa            ""                                                                                              || true

# Head-to-Bot pipeline
run_phase baseline_h2b       ""                                                                                              || true
run_phase train_h2b          "--steps-finetune $STEPS_WIDE  --finetune-lr $FINETUNE_LR"                                       || true
run_phase finetune_h2b_track "--steps-finetune-track $STEPS_TRACK --finetune-lr $FINETUNE_LR"                                 || true
run_phase finetune_h2b_vegas "--steps-finetune-vegas $STEPS_VEGAS --finetune-lr $FINETUNE_LR"                                 || true
run_phase evaluate_h2b       ""                                                                                              || true
run_phase demo_h2b           ""                                                                                              || true

# Restore Time-Trial reward
run_phase restore            ""                                                                                              || true

ts "FINISHED at $(stamp) (started $START)"
ts "Per-phase logs in $LOG_DIR/local_finetune_*.log"

# --- Deliverables check ---------------------------------------------------- #
ts ""
ts "=== DELIVERABLES CHECK ==="

check_file() {
    local label="$1"
    local path="$2"
    if [[ -e "$path" ]]; then
        ts "  [OK]      $label  -> $path"
        return 0
    else
        ts "  [MISSING] $label  (expected at $path)"
        echo "$path" >> "$LOG_DIR/missing_deliverables.txt"
        return 1
    fi
}

# Reset the missing list
: > "$LOG_DIR/missing_deliverables.txt"

# --- Models ---
ts "Models:"
check_file "OA final (curriculum-trained)"     "models/ppo_agent_oa.pt"
check_file "OA wide stage snapshot"            "models/ppo_agent_oa_wide.pt"
check_file "OA track stage snapshot"           "models/ppo_agent_oa_track.pt"
check_file "OA vegas stage snapshot"           "models/ppo_agent_oa_vegas.pt"
check_file "H2B final (curriculum-trained)"    "models/ppo_agent_h2b.pt"
check_file "H2B wide stage snapshot"           "models/ppo_agent_h2b_wide.pt"
check_file "H2B track stage snapshot"          "models/ppo_agent_h2b_track.pt"
check_file "H2B vegas stage snapshot"          "models/ppo_agent_h2b_vegas.pt"

# --- Evaluations ---
ts "Evaluations:"
check_file "OA baseline eval"     "evaluations/baseline_oa/obstacle_avoidance-ppo_agent.json"
check_file "OA trained eval"      "evaluations/oa/obstacle_avoidance-ppo_agent.json"
check_file "H2B baseline eval"    "evaluations/baseline_h2b/head_to_bot-ppo_agent.json"
check_file "H2B trained eval"     "evaluations/h2b/head_to_bot-ppo_agent.json"

# --- Plots ---
ts "Plots:"
check_file "OA Baseline plot"               "plots/OA Baseline (Time-Trial agent).pdf"
check_file "OA Evaluation plot"             "plots/Object-Avoidance Evaluation.pdf"
check_file "H2B Baseline plot"              "plots/H2B Baseline (Time-Trial agent).pdf"
check_file "H2B Evaluation plot"            "plots/Head-to-Bot Evaluation.pdf"

# --- Demos (RecordVideo can hang on Mac; treated as a known-fragile output) ---
ts "Demos:"
oa_demo=$(find demos/obstacle_avoidance -type f -name '*.mp4' 2>/dev/null | head -1)
h2b_demo=$(find demos/head_to_bot     -type f -name '*.mp4' 2>/dev/null | head -1)
if [[ -n "$oa_demo" ]]; then
    ts "  [OK]      OA demo video  -> $oa_demo"
else
    ts "  [MISSING] OA demo video  (no .mp4 in demos/obstacle_avoidance/)"
    echo "demos/obstacle_avoidance/<missing>.mp4" >> "$LOG_DIR/missing_deliverables.txt"
fi
if [[ -n "$h2b_demo" ]]; then
    ts "  [OK]      H2B demo video -> $h2b_demo"
else
    ts "  [MISSING] H2B demo video (no .mp4 in demos/head_to_bot/)"
    echo "demos/head_to_bot/<missing>.mp4" >> "$LOG_DIR/missing_deliverables.txt"
fi

# --- TensorBoard logs (used for report training plots) ---
ts "TensorBoard runs (for report training plots):"
for exp in obstacle_avoidance obstacle_avoidance_track obstacle_avoidance_vegas \
           head_to_bot head_to_bot_track head_to_bot_vegas; do
    if compgen -G "runs/deepracer-v0__${exp}__*" > /dev/null; then
        ts "  [OK]      $exp tensorboard run present"
    else
        ts "  [MISSING] $exp tensorboard run"
        echo "runs/deepracer-v0__${exp}__*" >> "$LOG_DIR/missing_deliverables.txt"
    fi
done

# --- Active reward sanity (post-restore) ---
ts "Active reward (should be Time-Trial v2 after 'restore' phase):"
if grep -q "Time-Trial reward function" configs/reward_function.py; then
    ts "  [OK]      configs/reward_function.py is Time-Trial"
else
    ts "  [WARN]    configs/reward_function.py header doesn't look like Time-Trial."
    ts "             You may need to restore manually:"
    ts "             cp configs/.reward_function_tt_backup.py configs/reward_function.py"
fi

# --- Summary ---
ts ""
missing_count=$(wc -l < "$LOG_DIR/missing_deliverables.txt" 2>/dev/null || echo 0)
missing_count="${missing_count// /}"   # strip whitespace from wc output
if [[ "$missing_count" -eq 0 ]]; then
    ts "ALL DELIVERABLES PRESENT"
    rm -f "$LOG_DIR/missing_deliverables.txt"
else
    ts "$missing_count DELIVERABLE(S) MISSING — see $LOG_DIR/missing_deliverables.txt"
    ts ""
    ts "Recovery hints for the most common failure cases:"
    ts ""
    ts "  Missing OA demo video:"
    ts "    python finetune_race_types.py --phase demo_oa --demo-track reInvent2019_wide"
    ts ""
    ts "  Missing H2B demo video:"
    ts "    python finetune_race_types.py --phase demo_h2b --demo-track reInvent2019_wide"
    ts ""
    ts "  Missing OA evaluation:"
    ts "    python finetune_race_types.py --phase evaluate_oa --demo-track reInvent2019_wide"
    ts ""
    ts "  Missing H2B evaluation:"
    ts "    python finetune_race_types.py --phase evaluate_h2b --demo-track reInvent2019_wide"
    ts ""
    ts "  Missing baseline:"
    ts "    python finetune_race_types.py --phase baseline_oa --demo-track reInvent2019_wide"
    ts "    python finetune_race_types.py --phase baseline_h2b --demo-track reInvent2019_wide"
    ts ""
    ts "  Missing model: see per-phase log under $LOG_DIR/local_finetune_<phase>.log"
    ts "                 to determine why training failed; may need to re-run that phase."
fi

ts "=== END ==="
