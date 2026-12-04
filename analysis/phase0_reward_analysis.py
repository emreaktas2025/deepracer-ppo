"""
Phase 0 — What behaviour does each reward function actually maximise?

My first explanation for the stuck run was that the v1 reward "silently rewards
crashing" because the progress/steps ratio decays as episodes lengthen. That does
not survive the algebra: for an agent progressing at a steady rate, p is
proportional to t, so p/t is constant, not decaying.

This script checks the question directly without touching the simulator.
It enumerates a set of hand-specified behaviour policies, rolls each one out as a
sequence of DeepRacer reward-parameter dicts, and scores the trajectory under both
reward functions. Whichever behaviour maximises return IS what that reward asks
the policy to learn.

No simulator, no GPU, no network. Runs in under a second.

    python analysis/phase0_reward_analysis.py
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path

# v2 falls back to the centreline score when WORLD_NAME is unset, which makes it
# a pure function of the params dict. Must be cleared before the import below.
os.environ.pop("WORLD_NAME", None)

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "deepracer"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from configs import reward_function as rf_v2_mod  # noqa: E402
import reward_v1 as rf_v1_mod  # noqa: E402

reward_v1 = rf_v1_mod.reward_function
reward_v2 = rf_v2_mod.reward_function

GAMMA = 0.99          # matches configs/hyper_params.yaml
HORIZON = 500         # episode step cap
TRACK_WIDTH = 1.06    # reInvent2019_wide; cancels out (offsets are fractions of it)


@dataclass
class Behaviour:
    """A hand-specified driving policy, described by what it does each step."""
    name: str
    rate: float           # progress (percent of track) gained per step
    speed: float          # m/s, from the discrete action space
    steering: float       # degrees, absolute
    center_frac: float    # |distance from centre| as a fraction of track_width
    stall_at: float = None    # stop progressing once progress reaches this
    crash_at: int = None      # go off-track at this step
    note: str = ""


BEHAVIOURS = [
    # --- competent driving, the behaviour we WANT to be optimal ---
    Behaviour("fast_clean",     rate=0.67, speed=1.2, steering=5,  center_frac=0.05,
              note="laps in ~150 steps, on the racing line"),
    Behaviour("medium_clean",   rate=0.40, speed=0.8, steering=8,  center_frac=0.08,
              note="laps in ~250 steps"),
    Behaviour("slow_clean",     rate=0.25, speed=0.5, steering=10, center_frac=0.08,
              note="laps in ~400 steps"),

    # --- degenerate but SAFE: the 'survival farming' hypothesis ---
    Behaviour("crawl_forever",  rate=0.05, speed=0.5, steering=5,  center_frac=0.05,
              note="creeps along, never finishes, never crashes"),
    Behaviour("idle_centered",  rate=0.00, speed=0.5, steering=0,  center_frac=0.02,
              note="parked perfectly on the centreline, zero progress"),
    Behaviour("stall_at_6",     rate=0.40, speed=0.8, steering=5,  center_frac=0.05,
              stall_at=6.0,
              note="drives to 6% then holds position"),

    # --- crashing: my first explanation ---
    Behaviour("crash_early",    rate=0.67, speed=1.2, steering=5,  center_frac=0.05,
              crash_at=20,  note="sprints, then goes off-track at step 20"),
    Behaviour("crash_mid",      rate=0.67, speed=1.2, steering=5,  center_frac=0.05,
              crash_at=100, note="sprints, then goes off-track at step 100"),

    # --- sloppy but fast ---
    Behaviour("zigzag_fast",    rate=0.55, speed=0.8, steering=20, center_frac=0.30,
              note="fast but sawing at the wheel, wide of the line"),
]


def rollout(b: Behaviour, reward_fn, horizon=HORIZON):
    """Roll a behaviour out step by step and accumulate reward."""
    # v2 keeps module-level milestone state keyed per episode; reset it so each
    # rollout is independent.
    if hasattr(rf_v2_mod, "_MILESTONES_SEEN"):
        rf_v2_mod._MILESTONES_SEEN.clear()
        rf_v2_mod._LAST_PROGRESS.clear()

    progress = 0.0
    total = 0.0
    discounted = 0.0

    for step in range(1, horizon + 1):
        offtrack = b.crash_at is not None and step >= b.crash_at

        if not offtrack:
            if b.stall_at is None or progress < b.stall_at:
                progress = min(100.0, progress + b.rate)

        params = {
            "progress": progress,
            "steps": step,
            "track_width": TRACK_WIDTH,
            "distance_from_center": b.center_frac * TRACK_WIDTH,
            "speed": b.speed,
            "steering_angle": b.steering,
            "all_wheels_on_track": not offtrack,
            "is_offtrack": offtrack,
            "x": None,
            "y": None,
            "is_left_of_center": False,
        }

        r = reward_fn(params)
        total += r
        discounted += (GAMMA ** (step - 1)) * r

        if offtrack:                 # off-track terminates the episode
            return total, discounted, step, progress
        if progress >= 100.0:        # lap complete
            return total, discounted, step, progress

    return total, discounted, horizon, progress


def report(reward_fn, label):
    rows = []
    for b in BEHAVIOURS:
        total, disc, length, prog = rollout(b, reward_fn)
        rows.append((b, total, disc, length, prog))

    rows.sort(key=lambda r: r[1], reverse=True)

    print(f"\n{'=' * 78}")
    print(f"  {label}  — behaviours ranked by undiscounted return")
    print(f"{'=' * 78}")
    print(f"  {'rank':<5}{'behaviour':<16}{'return':>10}{'disc.':>10}"
          f"{'steps':>8}{'progress':>10}")
    print(f"  {'-' * 72}")
    for i, (b, total, disc, length, prog) in enumerate(rows, 1):
        print(f"  {i:<5}{b.name:<16}{total:>10.1f}{disc:>10.1f}"
              f"{length:>8}{prog:>9.1f}%")

    print(f"\n  Winner: {rows[0][0].name}  ({rows[0][0].note})")
    return rows


def gamma_sweep():
    """Where does the ranking flip? This turns out to be the whole story."""
    global GAMMA
    saved = GAMMA
    print(f"\n{'=' * 78}")
    print("  DISCOUNT SENSITIVITY — rank of fast_clean under each reward")
    print(f"{'=' * 78}")
    print(f"  {'gamma':>8} | {'v1 winner':<16}{'fast':>6} | {'v2 winner':<16}{'fast':>6}")
    print(f"  {'-' * 68}")
    for g in (1.0, 0.999, 0.997, 0.995, 0.99, 0.98, 0.95, 0.90):
        GAMMA = g
        cells = []
        for fn in (reward_v1, reward_v2):
            scored = sorted(
                ((b.name, rollout(b, fn)[1]) for b in BEHAVIOURS),
                key=lambda r: -r[1],
            )
            rank = next(i for i, r in enumerate(scored, 1) if r[0] == "fast_clean")
            cells.append((scored[0][0], rank))
        marker = "   <-- trained here" if g == 0.99 else ""
        print(f"  {g:>8} | {cells[0][0]:<16}{cells[0][1]:>6} | "
              f"{cells[1][0]:<16}{cells[1][1]:>6}{marker}")
    GAMMA = saved


def main():
    print(__doc__)
    r1 = report(reward_v1, "v1  (progress per step)")
    r2 = report(reward_v2, "v2  (absolute progress + milestones)")
    gamma_sweep()

    print(f"\n{'=' * 78}")
    print("  VERDICT")
    print(f"{'=' * 78}")

    def rank_of(rows, name):
        return next(i for i, r in enumerate(rows, 1) if r[0].name == name)

    for rows, label in ((r1, "v1"), (r2, "v2")):
        fast = rank_of(rows, "fast_clean")
        stall = rank_of(rows, "stall_at_6")
        crash = min(rank_of(rows, "crash_early"), rank_of(rows, "crash_mid"))
        print(f"\n  {label}:  fast_clean ranks #{fast}   "
              f"stall_at_6 ranks #{stall}   best crash ranks #{crash}")

    print("""
  1. "v1 rewards crashing" is REFUTED. Under v1 the crash behaviours rank 8th and
     9th of 9 undiscounted, and crash_early is last discounted. Every on-track
     reward is positive, so ending the episode forfeits reward. v1 never paid
     the agent to crash.

  2. "v1 gives no gradient toward finishing" is ALSO REFUTED at the discount
     factor actually trained with. At gamma=0.99, fast_clean ranks #1 under both
     v1 and v2.

  3. What is real: the ranking is governed by GAMMA, not by reward shape. Both
     rewards rank degenerate non-finishing behaviour above competent driving as
     gamma approaches 1, and both flip to the correct ranking between 0.995 and
     0.99. The shape of the progress term barely matters; the discount does.

  So this check gives no reason to think the v1 reward caused the plateau. It
  ranks fixed behaviours by return. It does not train anything, so it says
  nothing about what PPO finds easy to learn.

  CAVEATS:
  The stuck run crashed at about 13% of a lap. The stall_at_6 behaviour (holds
  position at 6%) was my guess at the failure before I had looked at the log,
  and it is not what happened. It is kept so the output does not change.

  v2 is scored on its no-racing-line fallback path, where the 30% racing-line
  term collapses onto the centreline score. Whether the first training runs had
  racing-line data switched on was not recorded, so the v2 column may not match
  the trained configuration exactly. v1 has no such caveat.
""")


if __name__ == "__main__":
    main()
