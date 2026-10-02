"""
Part I — Time-Trial reward function (v2).

Design principles:
  1. Absolute progress, not progress-rate — monotone in lap completion.
  2. Centerline bands (AWS zig-zag pattern): 1.0 / 0.5 / 0.1 / 1e-3 on
     distance_from_center.
  3. Speed matched to steering — reward speed only when steering is low;
     reward slowing when steering is high.
  4. Milestone bonuses at 25/50/75% progress so the policy sees reward for
     partial laps before ever completing one.
  5. (NEW in v2) Racing-line shaping: nearest-waypoint lookup against
     pre-computed inside/outside/center labels. Rewards the agent for being
     on the correct side of the centerline before/after each corner apex,
     even when the agent is geometrically close to the centerline.
"""

from configs._racing_line_helper import racing_line_match as _racing_line_match


# Module-level state for episode-scoped milestone deduplication.
# Single-env training loop, so one bucket is enough.
_MILESTONES_SEEN: dict = {}
_LAST_PROGRESS:   dict = {}


def reward_function(params):
    progress = params['progress']
    steps    = params.get('steps', 1)

    # Episode reset detection: progress drops sharply between calls.
    key = 0
    if progress < _LAST_PROGRESS.get(key, 0.0) - 1.0:
        _MILESTONES_SEEN[key] = set()
    _LAST_PROGRESS[key] = progress

    # Hard penalty: off track.
    if params['is_offtrack'] or not params['all_wheels_on_track']:
        return 1e-3

    track_width  = params['track_width']
    dfc          = params['distance_from_center']
    speed        = params['speed']
    steering_abs = abs(params['steering_angle'])

    # Centerline bands.
    if dfc <= 0.1  * track_width:
        center_r = 1.0
    elif dfc <= 0.25 * track_width:
        center_r = 0.5
    elif dfc <= 0.5  * track_width:
        center_r = 0.1
    else:
        center_r = 1e-3

    # Absolute progress.
    progress_r = progress / 100.0

    # Speed matched to steering: reward slowing in corners, speed on straights.
    MAX_SPEED = 1.2
    if steering_abs > 15:
        speed_r = max(0.0, 1.0 - speed / MAX_SPEED)
    else:
        speed_r = speed / MAX_SPEED

    # Step efficiency (secondary): saturates at a reasonable pace.
    efficiency_r = min(1.0, (progress / max(steps, 1)) / 0.5)

    # Racing-line shaping. Helper falls back to center_r if no racing line
    # file is available for the current track (or if WORLD_NAME is unset).
    racing_line_r = _racing_line_match(params, center_r)

    # Milestone bonuses, once per episode.
    milestone = 0.0
    seen = _MILESTONES_SEEN.setdefault(key, set())
    for m in (25, 50, 75):
        if progress >= m and m not in seen:
            milestone += 2.0
            seen.add(m)
    lap_bonus = 20.0 if progress >= 99.0 else 0.0

    reward = (
        0.30 * progress_r
      + 0.30 * racing_line_r
      + 0.20 * center_r
      + 0.15 * speed_r
      + 0.05 * efficiency_r
    )

    # Zig-zag penalty for sharp steering.
    if steering_abs > 15:
        reward *= 0.85

    reward += milestone + lap_bonus
    return float(max(reward, 1e-3))
