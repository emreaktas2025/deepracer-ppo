"""
Part II — Head-to-Bot reward function (v2).

Same proven base as the v2 Time-Trial reward (absolute progress + centerline
bands + speed-matched-to-steering + milestone bonuses + racing-line shaping),
extended with bot-proximity shaping. Bot cars come through the same
`objects_*` reward params as stationary obstacles; we add a bearing cone
check (world-frame heading) so only bots actually in front count as
blockers.

Racing-line shaping is shared with Part 1 and OA via
configs/_racing_line_helper.py.
"""
import math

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

    heading = params.get('heading', 0.0)   # degrees, world frame
    agent_x = params.get('x', 0.0)
    agent_y = params.get('y', 0.0)

    # Bot params (bot cars share the object interface).
    objects_distance       = params.get('objects_distance', []) or []
    closest_objects        = params.get('closest_objects', (None, None)) or (None, None)
    objects_left_of_center = params.get('objects_left_of_center', []) or []
    objects_location       = params.get('objects_location', []) or []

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

    # Bot-proximity shaping.
    bot_r      = 1.0
    speed_gate = 1.0

    next_idx = closest_objects[1] if len(closest_objects) > 1 else None
    if next_idx is not None and 0 <= next_idx < len(objects_distance):
        next_dist = objects_distance[next_idx]

        # Bearing check: only count the bot as "in front" if within a forward
        # cone (±75°) of the agent's heading.
        in_front = True
        if next_idx < len(objects_location):
            ox, oy = objects_location[next_idx]
            dx, dy = ox - agent_x, oy - agent_y
            bearing = math.degrees(math.atan2(dy, dx))
            rel = ((bearing - heading) + 180.0) % 360.0 - 180.0
            in_front = abs(rel) <= 75.0

        # Distance-based safety (further ahead = better).
        SAFE_DIST  = 2.0
        CLOSE_DIST = 0.4
        if next_dist >= SAFE_DIST:
            bot_r = 1.0
        elif next_dist <= CLOSE_DIST:
            bot_r = 0.1
        else:
            bot_r = (next_dist - CLOSE_DIST) / (SAFE_DIST - CLOSE_DIST)

        if in_front:
            # Overtake incentive: reward switching lanes away from the bot.
            if next_dist < 1.5 and next_idx < len(objects_left_of_center):
                bot_on_left = objects_left_of_center[next_idx]
                if bot_on_left != is_left_of_center:
                    bot_r = min(1.0, bot_r + 0.4)
                else:
                    bot_r *= 0.4

            # Slow down when tailing closely.
            if next_dist < 1.0:
                speed_gate = 0.4

    # Milestone bonuses, once per episode.
    milestone = 0.0
    seen = _MILESTONES_SEEN.setdefault(key, set())
    for m in (25, 50, 75):
        if progress >= m and m not in seen:
            milestone += 2.0
            seen.add(m)
    lap_bonus = 20.0 if progress >= 99.0 else 0.0

    # Composition: progress + racing_line + center + speed + efficiency + bot = 1.00
    # The bot term gets a slightly higher weight than OA's avoidance because
    # moving targets are a harder learning signal.
    reward = (
        0.20 * progress_r
      + 0.20 * racing_line_r
      + 0.15 * center_r
      + 0.10 * speed_r * speed_gate
      + 0.10 * efficiency_r
      + 0.25 * bot_r
    )

    # Zig-zag penalty.
    if steering_abs > 15:
        reward *= 0.85

    reward += milestone + lap_bonus
    return float(max(reward, 1e-3))
