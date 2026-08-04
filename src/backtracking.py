"""Historical backtracking via e-stop replay (PREFAIL Sec. III-A).

For each failed episode, replay the identical episode (deterministic
physics + same parameters) with an emergency stop applied at
progressively earlier times t_fail - i*lambda, until the e-stop
prevents the failure. That time is t_stop.

E-stop model: motor force set to braking mode (opposes board velocity).
Rescue check: cube must stay on the board for EXTRA_SEC after e-stop.
"""
import numpy as np

from src.env import BoardEnv
from src.data_collection import IDLE_SEC, MAX_EPISODE_SEC

LAMBDA_SEC = 0.05      # backward search step; we scan linearly, the paper
                       # instead bisects between t_0 and t_fail
MAX_ITERS = 80         # search at most 4.0s before t_fail. Only an upper
                       # bound: the median episode converges in ~5 iterations,
                       # so raising it costs nothing on typical data.
EXTRA_SEC = 2.0        # observation window after e-stop
BRAKE_GAIN = 5.0       # braking force = -gain * board velocity
BRAKE_CLIP = 20.0      # limit on braking control signal


def _apply_params(env: BoardEnv, params: dict) -> None:
    # must mirror data_collection.run_episode exactly, or the replay diverges
    env.model.geom("board_top").friction[0] = params["friction"]
    env.model.geom("cube_geom").friction[0] = params["friction"]
    env.model.body("cube").mass[0] = params["cube_mass"]


def replay_with_estop(env: BoardEnv, params: dict, estop_time: float) -> bool:
    """Replay one episode, braking from estop_time. Returns True if cube fell."""
    _apply_params(env, params)
    env.reset()

    dt = env.model.opt.timestep
    n_steps = int((MAX_EPISODE_SEC + EXTRA_SEC) / dt)
    force_mag, accel_sec = params["force_mag"], params["accel_sec"]

    for step in range(n_steps):
        t = step * dt
        if t < estop_time:
            force = force_mag * min(max(t - IDLE_SEC, 0.0) / accel_sec, 1.0)
        else:
            board_vel = env.data.joint("board_x").qvel[0]
            force = float(np.clip(-BRAKE_GAIN * board_vel, -BRAKE_CLIP, BRAKE_CLIP))
        env.step(force)
        if env.cube_fell():
            return True
        # early exit: board fully stopped well after e-stop -> rescued
        if t > estop_time + 0.5 and abs(env.data.joint("board_x").qvel[0]) < 1e-4:
            return False
    return False


def find_t_stop(env: BoardEnv, params: dict, fail_time: float) -> float:
    """Search backward from t_fail in steps of lambda until e-stop rescues.

    Returns t_stop (recorded-time). Returns 0.0 if no e-stop time rescued
    the episode within the search window.
    """
    for i in range(1, MAX_ITERS + 1):
        estop = fail_time - i * LAMBDA_SEC
        if estop <= 0.0:
            return 0.0
        if not replay_with_estop(env, params, estop):
            return estop
    return 0.0