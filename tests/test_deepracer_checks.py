"""The stand-alone DeepRacer checks in deepracer/scripts/ still pass.

Each script sets module-level state (the reward functions keep milestone state, and one script
sets WORLD_NAME), so each runs in its own process. None needs the simulator.
"""
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / 'deepracer' / 'scripts'


@pytest.mark.parametrize('script', [
    'check_time_trial_reward.py',     # the reward the study calls "new"
    'check_race_type_rewards.py',     # object-avoidance and head-to-bot rewards
    'check_racing_lines.py',          # the committed racing-line files are well formed
    'check_frame_stack.py',           # frame stack, encoders and the 15-action space
])
def test_check_script_passes(script):
    done = subprocess.run([sys.executable, str(SCRIPTS / script)], cwd=SCRIPTS.parent,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert 'PASS' in done.stdout
