"""Risk labels from backtracking anchors (PREFAIL-style).

Failed trajectory anchors:
  (t_base, 0.0)  where t_base = max(IDLE_SEC, t_stop - BASE_OFFSET_SEC)
  (t_stop, 0.5)  last moment an e-stop prevents the failure
  (t_fail, 1.0)  the failure moment
Interpolated with a monotone Hermite spline (PCHIP).
Before t_base: 0.0.  Successful trajectories: 0.0 throughout.

The floor at IDLE_SEC matters. The board is stationary for the first IDLE_SEC
of every episode, so those steps are identical across trajectories. Clamping at
0.0 instead would start the ramp at t=0 whenever t_stop < BASE_OFFSET_SEC --
most failures, since the median t_stop is ~0.9s -- and hand the model two
different targets for the same input.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

from src.data_collection import IDLE_SEC

BASE_OFFSET_SEC = 1.0   # risk starts rising this long before t_stop
TIME_COL = 0


def label_trajectory(records: np.ndarray, failed: bool,
                     fail_time: float, t_stop: float) -> np.ndarray:
    """Return per-step risk labels in [0, 1] for one trajectory."""
    t = records[:, TIME_COL]
    if not failed:
        return np.zeros(len(t), dtype=np.float32)

    t_base = max(IDLE_SEC, t_stop - BASE_OFFSET_SEC)

    if t_stop <= t_base + 1e-6:
        # degenerate case (t_stop at or before episode start):
        # no safe segment exists; interpolate 0.5 -> 1.0 linearly
        risk = 0.5 + 0.5 * np.clip(t / max(fail_time, 1e-6), 0.0, 1.0)
        return risk.astype(np.float32)

    anchors_t = np.array([t_base, t_stop, fail_time])
    anchors_r = np.array([0.0, 0.5, 1.0])
    spline = PchipInterpolator(anchors_t, anchors_r)

    risk = np.where(
        t < t_base, 0.0,
        np.where(t > fail_time, 1.0, spline(t)),
    )
    return np.clip(risk, 0.0, 1.0).astype(np.float32)


def label_dataset(records_list, failed_arr, fail_time_arr, t_stop_arr):
    """Label every trajectory in the dataset."""
    return [
        label_trajectory(rec, bool(f), float(ft), float(ts))
        for rec, f, ft, ts in zip(records_list, failed_arr, fail_time_arr, t_stop_arr)
    ]