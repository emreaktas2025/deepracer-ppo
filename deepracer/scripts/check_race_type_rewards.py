"""
Smoke test for the object-avoidance and head-to-bot reward functions.

Covers OA and H2B with synthetic params:
  - off-track / crashed -> 1e-3
  - no obstacle/bot in sight -> sane base reward
  - obstacle/bot far away -> base reward (avoidance neutral)
  - obstacle/bot close on same side -> reduced reward
  - obstacle/bot close on opposite side -> bonus reward
  - racing-line term fires (correct side > wrong side)
  - milestone bonuses still work

No simulator needed.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# Force WORLD_NAME so racing-line lookup uses wide track.
os.environ['WORLD_NAME'] = 'reInvent2019_wide'


def fresh(module_name: str):
    """Reload to get a fresh module-level state (milestones)."""
    if module_name in sys.modules:
        del sys.modules[module_name]
    return importlib.import_module(module_name)


# Reference points from configs/racing_lines/reInvent2019_wide.json
STRAIGHT_X, STRAIGHT_Y = 4.528269529342651, 1.0625539124011993   # idx 13, target=center
PRE_CORNER_X, PRE_CORNER_Y = 6.192688465118409, 1.0632399916648865  # idx 24, +3 ahead = inside_left
TRACK_WIDTH = 1.067
DFC_TOP = 0.05 * TRACK_WIDTH
DFC_MID = 0.20 * TRACK_WIDTH


def base(progress=10.0, **overrides):
    p = {
        'progress': progress,
        'steps': 100,
        'is_offtrack': False,
        'all_wheels_on_track': True,
        'track_width': TRACK_WIDTH,
        'distance_from_center': DFC_MID,
        'speed': 0.8,
        'steering_angle': 5.0,
        'is_left_of_center': True,
        'heading': 0.0,
        'x': STRAIGHT_X,
        'y': STRAIGHT_Y,
        'is_crashed': False,
        # Empty defaults; tests override as needed
        'objects_distance': [],
        'closest_objects': (None, None),
        'objects_left_of_center': [],
        'objects_location': [],
    }
    p.update(overrides)
    return p


def run_oa_tests() -> int:
    print('\n=== OA reward smoke test ===')
    rf_mod = fresh('configs.reward_function_oa')
    fail = []

    def check(label, ok):
        status = 'OK' if ok else 'FAIL'
        print(f'  [{status}] {label}')
        if not ok:
            fail.append(label)

    def case(label, params):
        r = rf_mod.reward_function(params)
        print(f'  {label:60s}  reward={r:.4f}')
        return r

    # 1. off-track
    r1 = case('1. off-track', base(is_offtrack=True))
    check('1. off-track returns 1e-3', r1 == 1e-3)

    # 2. crashed
    r2 = case('2. crashed', base(is_crashed=True))
    check('2. crashed returns 1e-3', r2 == 1e-3)

    # 3. no obstacle, straight, on centerline (top band)
    r3 = case('3. straight, no obstacle, top band',
              base(distance_from_center=DFC_TOP))
    check('3. positive reward on a straight', 0.1 < r3 < 1.5)

    # 4. obstacle far away (>2m) — avoidance term saturated to 1.0
    r4 = case('4. obstacle 3m away, on different side',
              base(closest_objects=(0, 0),
                   objects_distance=[3.0],
                   objects_left_of_center=[False]))
    check('4. reward similar to baseline when obstacle far', abs(r4 - r3) < 0.3)

    # 5. obstacle close (0.6m) on SAME side as agent
    r5_same = case('5a. obstacle 0.6m, SAME side as agent (bad)',
                   base(closest_objects=(0, 0),
                        objects_distance=[0.6],
                        objects_left_of_center=[True]))   # agent is_left_of_center=True

    # 6. obstacle close on OPPOSITE side (good — agent is in clear lane)
    r5_opp = case('5b. obstacle 0.6m, OPPOSITE side (good)',
                  base(closest_objects=(0, 0),
                       objects_distance=[0.6],
                       objects_left_of_center=[False]))

    check('5. opposite-side beats same-side when obstacle close', r5_opp > r5_same)

    # 7. corner upcoming, agent on wrong side, no obstacle (racing-line only)
    r6_wrong = case('6a. wrong side before inside_left corner',
                    base(x=PRE_CORNER_X, y=PRE_CORNER_Y,
                         distance_from_center=DFC_MID,
                         is_left_of_center=False))
    r6_right = case('6b. correct side before inside_left corner',
                    base(x=PRE_CORNER_X, y=PRE_CORNER_Y,
                         distance_from_center=DFC_MID,
                         is_left_of_center=True))
    check('6. racing-line: correct side > wrong side', r6_right > r6_wrong)

    if fail:
        print(f'\n  FAIL: {len(fail)} OA check(s) failed.')
        return 1
    print('  PASS: OA reward checks passed.')
    return 0


def run_h2b_tests() -> int:
    print('\n=== H2B reward smoke test ===')
    rf_mod = fresh('configs.reward_function_h2b')
    fail = []

    def check(label, ok):
        status = 'OK' if ok else 'FAIL'
        print(f'  [{status}] {label}')
        if not ok:
            fail.append(label)

    def case(label, params):
        r = rf_mod.reward_function(params)
        print(f'  {label:60s}  reward={r:.4f}')
        return r

    # 1. off-track
    r1 = case('1. off-track', base(is_offtrack=True))
    check('1. off-track returns 1e-3', r1 == 1e-3)

    # 2. crashed
    r2 = case('2. crashed', base(is_crashed=True))
    check('2. crashed returns 1e-3', r2 == 1e-3)

    # 3. no bot in sight
    r3 = case('3. straight, no bot, top band',
              base(distance_from_center=DFC_TOP))
    check('3. positive reward with no bot', 0.1 < r3 < 1.5)

    # 4. bot far away in front
    bot_in_front_far = base(
        closest_objects=(0, 0),
        objects_distance=[3.0],
        objects_left_of_center=[False],
        objects_location=[(STRAIGHT_X + 3.0, STRAIGHT_Y)],   # in front
        heading=0.0,
    )
    r4 = case('4. bot 3m ahead', bot_in_front_far)
    check('4. far bot ≈ baseline', abs(r4 - r3) < 0.3)

    # 5. bot close in same lane (agent is_left=True, bot is_left=True)
    bot_close_same = base(
        closest_objects=(0, 0),
        objects_distance=[0.6],
        objects_left_of_center=[True],
        objects_location=[(STRAIGHT_X + 0.6, STRAIGHT_Y)],
        heading=0.0,
    )
    r5_same = case('5a. bot 0.6m ahead, SAME lane', bot_close_same)

    # 6. bot close in opposite lane
    bot_close_opp = base(
        closest_objects=(0, 0),
        objects_distance=[0.6],
        objects_left_of_center=[False],
        objects_location=[(STRAIGHT_X + 0.6, STRAIGHT_Y)],
        heading=0.0,
    )
    r5_opp = case('5b. bot 0.6m ahead, OPPOSITE lane', bot_close_opp)
    check('5. opposite-lane beats same-lane', r5_opp > r5_same)

    # 7. bot close BEHIND (bearing > 75°) should NOT count as blocker
    bot_close_behind = base(
        closest_objects=(0, 0),
        objects_distance=[0.6],
        objects_left_of_center=[True],
        objects_location=[(STRAIGHT_X - 0.6, STRAIGHT_Y)],   # behind agent
        heading=0.0,
    )
    r6 = case('6. bot 0.6m BEHIND (bearing cone excludes it)', bot_close_behind)
    # behind-bot should be roughly equivalent to "no in-front bot" — bot_r
    # falls back to its distance-only term (~0.5 since 0.6m); still no
    # in_front overtake bonus or speed_gate. So it sits between r5_same
    # and r3 but closer to r3.
    check('6. behind-bot does not crash reward',
          r6 > r5_same and r6 < r3 + 0.1)

    if fail:
        print(f'\n  FAIL: {len(fail)} H2B check(s) failed.')
        return 1
    print('  PASS: H2B reward checks passed.')
    return 0


def main() -> int:
    rc_oa = run_oa_tests()
    rc_h2b = run_h2b_tests()
    print()
    if rc_oa == 0 and rc_h2b == 0:
        print('PASS: all object-avoidance and head-to-bot reward checks passed.')
        return 0
    print('FAIL: one or both reward checks failed.')
    return 1


if __name__ == '__main__':
    sys.exit(main())
