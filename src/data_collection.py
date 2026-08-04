"""Trajectory collection: run randomized transport episodes and record data.

Each episode randomizes physics (friction, cube mass) and control
(force magnitude, acceleration profile), runs the board transport,
and records per-step observations plus the episode outcome.

Episode timeline (recorded time, t=0 at recording start):
  [before t=0]   settle phase (~1s, not recorded): cube dropped onto board
  [0.0 - 0.5s]   idle: board stationary (guaranteed risk-0 segment)
  [0.5s -     ]  force ramps up over accel_sec, then holds
  [until 4.0s]   episode ends at failure (cube falls) or at 4.0s (success)
"""
import numpy as np

from src.env import BoardEnv

# Randomization ranges (tuned around the push-demo finding that
# force 1.0 with friction 0.4 reliably causes failure)
FORCE_RANGE = (0.2, 1.6)
FRICTION_RANGE = (0.2, 0.8)
CUBE_MASS_RANGE = (0.05, 0.3)
ACCEL_PHASE_SEC = (0.3, 1.5)   # how long the force ramps up
MAX_EPISODE_SEC = 4.0
IDLE_SEC = 0.5                 # board stays still before acceleration starts


def run_episode(env: BoardEnv, rng: np.random.Generator) -> dict:
    """Run one randomized episode. Returns trajectory dict."""
    force_mag = rng.uniform(*FORCE_RANGE)
    friction = rng.uniform(*FRICTION_RANGE)
    cube_mass = rng.uniform(*CUBE_MASS_RANGE)
    accel_sec = rng.uniform(*ACCEL_PHASE_SEC)

    # inject randomized physics into the model.
    # Both geoms get the same value: MuJoCo combines contact friction with an
    # element-wise max, so leaving the board fixed would clamp the sampled
    # range at the board's own value.
    board_geom = env.model.geom("board_top")
    cube_geom = env.model.geom("cube_geom")
    board_geom.friction[0] = friction
    cube_geom.friction[0] = friction
    env.model.body("cube").mass[0] = cube_mass

    env.reset()

    records = []
    failed = False
    fail_time = None
    dt = env.model.opt.timestep
    t_start = env.data.time      # time after settle; subtracted so records start at t=0

    n_steps = int(MAX_EPISODE_SEC / dt)
    for step in range(n_steps):
        t = step * dt
        # force profile: idle for IDLE_SEC, then ramp up over accel_sec, then hold
        force = force_mag * min(max(t - IDLE_SEC, 0.0) / accel_sec, 1.0)
        obs = env.step(force)
        records.append([
            obs["time"] - t_start,
            obs["rel_pos"][0], obs["rel_pos"][1],
            obs["cube_vel"][3], obs["cube_vel"][4],   # linear vel x, y
            obs["contact_force"],
        ])
        if env.cube_fell():
            failed = True
            fail_time = obs["time"] - t_start
            break

    return {
        "records": np.array(records, dtype=np.float32),
        "failed": failed,
        "fail_time": fail_time,
        "params": {
            "force_mag": force_mag,
            "friction": friction,
            "cube_mass": cube_mass,
            "accel_sec": accel_sec,
        },
    }


def collect(n_episodes: int, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    env = BoardEnv()
    trajectories = []
    for i in range(n_episodes):
        traj = run_episode(env, rng)
        trajectories.append(traj)
        outcome = f"FAIL at {traj['fail_time']:.2f}s" if traj["failed"] else "success"
        p = traj["params"]
        print(f"episode {i:03d}: {outcome}  "
              f"(force={p['force_mag']:.2f}, friction={p['friction']:.2f}, "
              f"mass={p['cube_mass']:.2f}, accel={p['accel_sec']:.2f}s)")
    return trajectories