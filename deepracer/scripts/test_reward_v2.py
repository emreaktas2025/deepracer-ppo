"""
Smoke test for the v2 Time-Trial reward function. Synthetic params dicts —
no simulator needed.

Cases (run in order; ordering relationships printed at the end):
  1. Off-track                                                       -> 1e-3
  2. On centerline, no corner upcoming, low steering, mid speed
  3. On centerline (top band, ambiguous), corner upcoming target inside_left
  4. On WRONG side (right) for upcoming inside_left corner
  5. On CORRECT side (left) for upcoming inside_left corner
  6. Cross 25% milestone first time                                   adds +2.0
  7. Same params again at 26%                                         no second milestone
  8. Progress drops to 1.0% (episode reset)                           milestones cleared
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# allow `from configs.reward_function import reward_function` from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Force the racing-line cache to use the wide track for these tests.
os.environ['WORLD_NAME'] = 'reInvent2019_wide'

# Important: reset the module-level milestone state between cases by reloading
# the module fresh.
import importlib
import configs.reward_function as rf_module
importlib.reload(rf_module)
reward_function = rf_module.reward_function


# Reference waypoints lifted from
# configs/racing_lines/reInvent2019_wide.json:
#   - idx 13:  long-straight midpoint (target_lane='center', no corner ahead)
#   - idx 24:  pre-corner; +3 ahead is inside_left apex (target_lane='center')
STRAIGHT_X, STRAIGHT_Y = 4.528269529342651, 1.0625539124011993
PRE_CORNER_X, PRE_CORNER_Y = 6.192688465118409, 1.0632399916648865

TRACK_WIDTH = 1.067  # AWS DeepRacer reInvent_wide track width
DFC_TOP_BAND = 0.05 * TRACK_WIDTH      # within 10% band
DFC_MID_BAND = 0.20 * TRACK_WIDTH      # 25% band
DFC_LARGE = 0.40 * TRACK_WIDTH         # 50% band


def base_params(**overrides):
    p = {
        'progress': 5.0,
        'steps': 100,
        'is_offtrack': False,
        'all_wheels_on_track': True,
        'track_width': TRACK_WIDTH,
        'distance_from_center': DFC_MID_BAND,
        'speed': 0.8,
        'steering_angle': 0.0,
        'is_left_of_center': True,
        'heading': 0.0,
        'x': STRAIGHT_X,
        'y': STRAIGHT_Y,
    }
    p.update(overrides)
    return p


def case(label, params):
    r = reward_function(params)
    print(f'  {label:60s}  reward={r:.4f}')
    return r


def main() -> int:
    print('=== v2 reward smoke test ===\n')
    fail = []

    # 1. Off-track -> floor
    r1 = case('1. off-track', base_params(is_offtrack=True))

    # 2. On centerline (mid band), no corner upcoming, low steering
    r2 = case(
        '2. straight, mid band, low steering, mid speed',
        base_params(
            distance_from_center=DFC_MID_BAND,
            x=STRAIGHT_X, y=STRAIGHT_Y,
            steering_angle=5.0, speed=0.8,
            progress=10.0,
        ),
    )

    # 3. Top band (ambiguous), corner upcoming
    r3 = case(
        '3. top-band on centerline, corner upcoming (ambiguous = 0.4)',
        base_params(
            distance_from_center=DFC_TOP_BAND,
            x=PRE_CORNER_X, y=PRE_CORNER_Y,
            steering_angle=5.0, speed=0.8,
            progress=10.0,
        ),
    )

    # 4. Wrong side for inside_left corner (agent on right)
    r4 = case(
        '4. WRONG side (right) before inside_left corner',
        base_params(
            distance_from_center=DFC_MID_BAND,
            x=PRE_CORNER_X, y=PRE_CORNER_Y,
            steering_angle=5.0, speed=0.8,
            progress=10.0,
            is_left_of_center=False,
        ),
    )

    # 5. Correct side (agent on left) for inside_left corner
    r5 = case(
        '5. CORRECT side (left) before inside_left corner',
        base_params(
            distance_from_center=DFC_MID_BAND,
            x=PRE_CORNER_X, y=PRE_CORNER_Y,
            steering_angle=5.0, speed=0.8,
            progress=10.0,
            is_left_of_center=True,
        ),
    )

    # 6. First milestone trigger
    r6 = case(
        '6. cross 25% milestone (first time)',
        base_params(
            x=STRAIGHT_X, y=STRAIGHT_Y,
            progress=25.0,
        ),
    )

    # 7. Same params at 26% — no double-count
    r7 = case(
        '7. progress=26%, milestone NOT re-awarded',
        base_params(
            x=STRAIGHT_X, y=STRAIGHT_Y,
            progress=26.0,
        ),
    )

    # 8. Progress drops to 1% — episode reset, milestone re-armed
    r8a = case(
        '8a. progress drops to 1.0% (episode reset signal)',
        base_params(
            x=STRAIGHT_X, y=STRAIGHT_Y,
            progress=1.0,
        ),
    )
    r8b = case(
        '8b. then progress=25% again, milestone fires again',
        base_params(
            x=STRAIGHT_X, y=STRAIGHT_Y,
            progress=25.0,
        ),
    )

    print('\n=== assertions ===')

    def check(label, ok):
        status = 'OK' if ok else 'FAIL'
        print(f'  [{status}] {label}')
        if not ok:
            fail.append(label)

    check('1. off-track returns 1e-3', r1 == 1e-3)
    check('2. straight reward is positive (between 0.1 and 1.5)', 0.1 < r2 < 1.5)
    check('5 > 4: correct side beats wrong side', r5 > r4)
    check('5 > 3: hard correct side beats ambiguous centerline', r5 > r3)
    check('3 > 4: ambiguous centerline beats wrong side', r3 > r4)
    check('6 > 2 by ~2.0: milestone bonus added',
          (r6 - r2) > 1.5 and (r6 - r2) < 2.5)
    check('7 < 6: no second milestone at 26%', r7 < r6 - 1.0)
    check('8b > 8a by ~2.0: milestone re-armed after reset',
          (r8b - r8a) > 1.5)

    if fail:
        print(f'\nFAIL: {len(fail)} check(s) failed.')
        return 1
    print('\nPASS: all reward checks passed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
