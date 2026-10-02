"""
Part II — Object-Avoidance reward function (v2).

Same proven base as the v2 Time-Trial reward (absolute progress + centerline
bands + speed-matched-to-steering + milestone bonuses + racing-line shaping),
extended with an additive obstacle-avoidance term using `objects_distance` /
`closest_objects` / `objects_left_of_center`.

Racing-line shaping is shared with Part 1 via configs/_racing_line_helper.py
so the OA agent gets the same corner-anticipating reward signal that the
Part 1 agent was trained on. This keeps the fine-tune from undoing the
racing-line behavior already encoded in the Part 1 weights.
"""

from configs._racing_line_helper import racing_line_match as _racing_line_match


# Module-level state for episode-scoped milestone deduplication.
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

    # Hard penalties: off track or crashed.
    if params['is_offtrack'] or not params['all_wheels_on_track']:
        return 1e-3
    if params.get('is_crashed', False):
        return 1e-3

    track_width  = params['track_width']
    dfc          = params['distance_from_center']
    speed        = params['speed']
    steering_abs = abs(params['steering_angle'])
    is_left_of_center = params.get('is_left_of_center', False)

    # Object-avoidance params.
    objects_distance       = params.get('objects_distance', []) or []
    closest_objects        = params.get('closest_objects', (None, None)) or (None, None)
    objects_left_of_center = params.get('objects_left_of_center', []) or []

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

    # Speed matched to steering.
    MAX_SPEED = 1.2
    if steering_abs > 15:
        speed_r = max(0.0, 1.0 - speed / MAX_SPEED)
    else:
        speed_r = speed / MAX_SPEED

    # Step efficiency (secondary).
    efficiency_r = min(1.0, (progress / max(steps, 1)) / 0.5)

    # Racing-line shaping (consistent with Part 1). Falls back to center_r
    # when WORLD_NAME is unset or the JSON for the current track is missing.
    racing_line_r = _racing_line_match(params, center_r)

    # Obstacle-avoidance shaping.
    avoidance_r = 1.0   # neutral when no obstacle in sight
    speed_gate  = 1.0   # scales speed reward near obstacles

    next_idx = closest_objects[1] if len(closest_objects) > 1 else None
    if next_idx is not None and 0 <= next_idx < len(objects_distance):
        next_dist = objects_distance[next_idx]

        # Distance band: 1.0 far away, 0.2 right next to obstacle.
        SAFE_DIST  = 2.0
        CLOSE_DIST = 0.5
        if next_dist >= SAFE_DIST:
            avoidance_r = 1.0
        elif next_dist <= CLOSE_DIST:
            avoidance_r = 0.2
        else:
            avoidance_r = (next_dist - CLOSE_DIST) / (SAFE_DIST - CLOSE_DIST)

        # Lane-switch incentive when the obstacle is close.
        if next_dist < 1.5 and next_idx < len(objects_left_of_center):
            obstacle_on_left = objects_left_of_center[next_idx]
            if obstacle_on_left != is_left_of_center:
                avoidance_r = min(1.0, avoidance_r + 0.3)
            else:
                avoidance_r *= 0.5

        # Throttle speed reward when very close.
        if next_dist < 1.0:
            speed_gate = 0.5

    # Milestone bonuses, once per episode.
    milestone = 0.0
    seen = _MILESTONES_SEEN.setdefault(key, set())
    for m in (25, 50, 75):
        if progress >= m and m not in seen:
            milestone += 2.0
            seen.add(m)
    lap_bonus = 20.0 if progress >= 99.0 else 0.0

    # Composition: progress + racing_line + center + speed + efficiency + avoidance = 1.00
    # The racing_line term is the v2 Part 1 signal; it's reduced from Part 1's
    # 0.30 to 0.20 here to make room for the avoidance term, which is the
    # task-specific addition for OA.
    reward = (
        0.25 * progress_r
      + 0.20 * racing_line_r
      + 0.15 * center_r
      + 0.10 * speed_r * speed_gate
      + 0.10 * efficiency_r
      + 0.20 * avoidance_r
    )

    # Zig-zag penalty.
    if steering_abs > 15:
        reward *= 0.85

    reward += milestone + lap_bonus
    return float(max(reward, 1e-3))
