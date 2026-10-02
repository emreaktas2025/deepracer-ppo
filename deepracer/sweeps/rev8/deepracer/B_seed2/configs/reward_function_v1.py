def reward_function(params):
    """
    Part I — Time-Trial reward function.

    Progress-dominated (60%) to fix stalling at ~5% progress.
    Secondary signals: centerline following, speed, steering smoothness.
    """
    # ------------------------------------------------------------------ #
    # Read parameters
    # ------------------------------------------------------------------ #
    track_width          = params['track_width']
    distance_from_center = params['distance_from_center']
    speed                = params['speed']                 # m/s
    steering_angle       = abs(params['steering_angle'])   # degrees
    all_wheels_on_track  = params['all_wheels_on_track']
    is_offtrack          = params['is_offtrack']
    progress             = params['progress']              # 0–100
    steps                = params.get('steps', 1)

    # ------------------------------------------------------------------ #
    # Hard penalty: off track
    # ------------------------------------------------------------------ #
    if is_offtrack or not all_wheels_on_track:
        return 1e-3

    # ------------------------------------------------------------------ #
    # 1. Progress signal (0 → 1) — dominant term
    #    Reward progress-per-step so the agent is incentivised to
    #    advance down the track on every decision, not just accumulate
    #    time near the start line.
    # ------------------------------------------------------------------ #
    progress_rate = (progress / 100.0) / max(steps, 1)
    # scale so a reasonable pace (~100% in ~200 steps) saturates near 1
    progress_reward = min(1.0, progress_rate * 200.0)

    # lap-completion bonus: large terminal reward on finish
    lap_bonus = 10.0 if progress >= 100.0 else 0.0

    # ------------------------------------------------------------------ #
    # 2. Centerline following (0 → 1)
    # ------------------------------------------------------------------ #
    normalized_distance = distance_from_center / (track_width / 2.0)
    centerline_reward = max(0.0, 1.0 - normalized_distance ** 2)

    # ------------------------------------------------------------------ #
    # 3. Speed reward (0 → 1)
    # ------------------------------------------------------------------ #
    MAX_SPEED = 1.2
    speed_reward = speed / MAX_SPEED

    # ------------------------------------------------------------------ #
    # 4. Steering smoothness penalty
    # ------------------------------------------------------------------ #
    if steering_angle > 20 and speed > 0.8:
        steering_penalty = 0.6
    elif steering_angle > 15:
        steering_penalty = 0.8
    else:
        steering_penalty = 1.0

    # ------------------------------------------------------------------ #
    # Combine — progress dominates (60%), centerline 20%, speed 20%
    # ------------------------------------------------------------------ #
    reward = (
        0.60 * progress_reward
        + 0.20 * centerline_reward
        + 0.20 * speed_reward
    ) * steering_penalty + lap_bonus

    return float(max(reward, 1e-3))
