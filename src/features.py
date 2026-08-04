"""Convert trajectories into (window, risk) training samples.

For each time step t, the input is the past WINDOW_SEC of observations,
subsampled every STRIDE steps; the target is the risk label at t.

Feature sets:
  "baseline": rel_pos x, y + rel velocity x, y          (4 per step)
  "contact":  baseline + contact force                  (5 per step)
"""
import numpy as np

WINDOW_SEC = 0.25     # how far back the model looks
STRIDE = 5            # keep every 5th step inside the window
DT = 0.002            # simulation timestep

# column indices in records: [time, rel_x, rel_y, vel_x, vel_y, contact]
FEATURE_COLS = {
    "baseline": [1, 2, 3, 4],
    "contact": [1, 2, 3, 4, 5],
}

WINDOW_STEPS = int(WINDOW_SEC / DT)          # 125
STEPS_KEPT = WINDOW_STEPS // STRIDE          # 25


def input_dim(feature_set: str) -> int:
    return STEPS_KEPT * len(FEATURE_COLS[feature_set])


def make_samples(records: np.ndarray, risk: np.ndarray,
                 feature_set: str) -> tuple[np.ndarray, np.ndarray]:
    """Slice one trajectory into (X, y) samples."""
    cols = FEATURE_COLS[feature_set]
    xs, ys = [], []
    for t_idx in range(WINDOW_STEPS, len(records)):
        window = records[t_idx - WINDOW_STEPS:t_idx:STRIDE, :][:, cols]
        xs.append(window.flatten())
        ys.append(risk[t_idx])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def build_dataset(records_list, labels_list, feature_set: str,
                  indices) -> tuple[np.ndarray, np.ndarray]:
    """Build a sample set from the given trajectory indices."""
    all_x, all_y = [], []
    for i in indices:
        x, y = make_samples(records_list[i], labels_list[i], feature_set)
        if len(x):
            all_x.append(x)
            all_y.append(y)
    return np.concatenate(all_x), np.concatenate(all_y)