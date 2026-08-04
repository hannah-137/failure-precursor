"""Compute t_stop for every failed trajectory via e-stop replay search.

Saves results to data/tstop.npz. This is the expensive step
(~10 replays per failed episode); run once and reuse.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.env import BoardEnv
from src.backtracking import find_t_stop

DATA_PATH = "data/trajectories.npz"
OUT_PATH = "data/tstop.npz"


def main() -> None:
    data = np.load(DATA_PATH, allow_pickle=True)
    failed = data["failed"]
    fail_time = data["fail_time"]

    env = BoardEnv()
    t_stop = np.full(len(failed), -1.0, dtype=np.float32)   # -1 = not applicable

    fail_indices = np.where(failed)[0]
    for count, idx in enumerate(fail_indices):
        params = {
            "force_mag": float(data["force_mag"][idx]),
            "friction": float(data["friction"][idx]),
            "cube_mass": float(data["cube_mass"][idx]),
            "accel_sec": float(data["accel_sec"][idx]),
        }
        ts = find_t_stop(env, params, float(fail_time[idx]))
        t_stop[idx] = ts
        print(f"[{count + 1}/{len(fail_indices)}] episode {idx:03d}: "
              f"t_fail={fail_time[idx]:.2f}s  t_stop={ts:.2f}s  "
              f"margin={fail_time[idx] - ts:.2f}s")

    np.savez_compressed(OUT_PATH, t_stop=t_stop)

    margins = fail_time[failed] - t_stop[failed]
    print(f"\nsaved to {OUT_PATH}")
    print(f"t_stop margin (t_fail - t_stop): "
          f"min={margins.min():.2f}s  median={np.median(margins):.2f}s  "
          f"max={margins.max():.2f}s")


if __name__ == "__main__":
    main()