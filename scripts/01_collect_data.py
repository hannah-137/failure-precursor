"""Collect randomized trajectories and save them to data/trajectories.npz."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.data_collection import collect

N_EPISODES = 3000
OUT_PATH = "data/trajectories.npz"

os.makedirs("data", exist_ok=True)


def main() -> None:
    trajectories = collect(N_EPISODES)

    n_fail = sum(t["failed"] for t in trajectories)
    print(f"\ncollected {len(trajectories)} episodes: "
          f"{n_fail} failures, {len(trajectories) - n_fail} successes")

    params_keys = ["force_mag", "friction", "cube_mass", "accel_sec"]
    np.savez_compressed(
        OUT_PATH,
        records=np.array([t["records"] for t in trajectories], dtype=object),
        failed=np.array([t["failed"] for t in trajectories]),
        fail_time=np.array([t["fail_time"] if t["failed"] else -1.0
                            for t in trajectories], dtype=np.float32),
        **{k: np.array([t["params"][k] for t in trajectories], dtype=np.float32)
           for k in params_keys},
        allow_pickle=True,
    )
    print(f"saved to {OUT_PATH}")


if __name__ == "__main__":
    main()