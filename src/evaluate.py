"""Evaluation: early-warning metrics and a rule-based baseline.

Metrics on held-out test trajectories:
  - warning lead time: (first time predicted risk crosses 0.5) - t_stop
    (negative = warned before the last rescuable moment; ideal)
  - false alarm rate: fraction of successful trajectories where the
    predicted risk ever crosses 0.5
  - miss rate: fraction of failed trajectories never crossing 0.5

Rule baseline: alarm when |rel_pos_x| exceeds a threshold; the threshold
is chosen on training trajectories to maximize (detection - false alarms).
"""
import numpy as np
import torch

from src.features import make_samples, WINDOW_STEPS

ALARM = 0.5
REL_X_COL = 1


def predict_trajectory(model, mean, std, records, feature_set):
    """Return (times, predicted risk) for one trajectory."""
    x, _ = make_samples(records, np.zeros(len(records), dtype=np.float32),
                        feature_set)
    if len(x) == 0:
        return np.array([]), np.array([])
    x = (x - mean) / std
    with torch.no_grad():
        pred = model(torch.from_numpy(x)).numpy()
    times = records[WINDOW_STEPS:, 0]
    return times, pred


def first_crossing(times, values, threshold=ALARM):
    """First time value crosses threshold, or None."""
    idx = np.where(values >= threshold)[0]
    return float(times[idx[0]]) if len(idx) else None


def warning_metrics(cross_times, t_stops, fail_flags):
    """Summarize lead times / false alarms / misses.

    cross_times: list of first-crossing times (None if never crossed)
    t_stops: t_stop per trajectory (only meaningful for failed ones)
    fail_flags: bool per trajectory
    """
    leads, misses, false_alarms, n_fail, n_succ = [], 0, 0, 0, 0
    for ct, ts, failed in zip(cross_times, t_stops, fail_flags):
        if failed:
            n_fail += 1
            if ct is None:
                misses += 1
            else:
                leads.append(ct - ts)
        else:
            n_succ += 1
            if ct is not None:
                false_alarms += 1
    leads = np.array(leads)
    return {
        "n_fail": n_fail,
        "n_succ": n_succ,
        "miss_rate": misses / max(n_fail, 1),
        "false_alarm_rate": false_alarms / max(n_succ, 1),
        "lead_mean": float(leads.mean()) if len(leads) else float("nan"),
        "lead_median": float(np.median(leads)) if len(leads) else float("nan"),
        "lead_frac_before_tstop": float((leads <= 0).mean()) if len(leads) else float("nan"),
    }


def paper_metrics(cross_times, t_stops, fail_flags):
    """PREFAIL Sec. IV-C: five outcomes, then precision/accuracy/recall and eta.

    The split that matters is inside the false positives. FP-1 is an alarm on a
    rollout that never fails; FP-2 is a real failure detected after t_stop, when
    an e-stop can no longer save it. Both are wrong, but for opposite reasons,
    and lumping them together hides which one a model suffers from.

    eta = t_stop_pred / t_stop, averaged over true positives only. 1.0 means the
    alarm fired at the last moment that still works, so the least task progress
    was thrown away. It says nothing about the failures we missed or caught
    late -- read it next to precision, never on its own.
    """
    tp = tn = fn = fp1 = fp2 = 0
    etas = []
    for crossed, t_stop, failed in zip(cross_times, t_stops, fail_flags):
        if failed:
            if crossed is None:
                fn += 1
            elif crossed <= t_stop:
                tp += 1
                etas.append(crossed / t_stop if t_stop > 0 else float("nan"))
            else:
                fp2 += 1
        elif crossed is None:
            tn += 1
        else:
            fp1 += 1

    total = tp + tn + fn + fp1 + fp2
    return {
        "TP": tp, "TN": tn, "FN": fn, "FP1": fp1, "FP2": fp2,
        "precision": tp / max(tp + fp1 + fp2, 1),
        "accuracy": (tp + tn) / max(total, 1),
        "recall": tp / max(tp + fn, 1),
        "eta": float(np.nanmean(etas)) if etas else float("nan"),
    }


def print_paper_metrics(name, m):
    print(f"\n[{name}] paper metrics")
    print(f"  precision {m['precision']:.3f}   accuracy {m['accuracy']:.3f}   "
          f"recall {m['recall']:.3f}   eta {m['eta']:.3f}")
    print(f"  TP={m['TP']}  TN={m['TN']}  FN={m['FN']}  "
          f"FP-1={m['FP1']} (false alarm)  FP-2={m['FP2']} (too late)")


def rule_first_crossing(records, threshold):
    """Rule baseline: alarm when |rel_pos_x| exceeds threshold."""
    t = records[:, 0]
    v = np.abs(records[:, REL_X_COL])
    return first_crossing(t, v, threshold)


def fit_rule_threshold(records_list, fail_flags, candidates=None):
    """Pick the |rel_pos_x| threshold maximizing detection - false alarms
    on the training trajectories."""
    if candidates is None:
        candidates = np.linspace(0.002, 0.15, 50)
    best_thr, best_score = candidates[0], -1e9
    for thr in candidates:
        det, fa, n_f, n_s = 0, 0, 0, 0
        for rec, failed in zip(records_list, fail_flags):
            crossed = rule_first_crossing(rec, thr) is not None
            if failed:
                n_f += 1
                det += crossed
            else:
                n_s += 1
                fa += crossed
        score = det / max(n_f, 1) - fa / max(n_s, 1)
        if score > best_score:
            best_score, best_thr = score, thr
    return float(best_thr)


def print_metrics(name, m):
    print(f"\n[{name}]")
    print(f"  failed trajs: {m['n_fail']}   successful trajs: {m['n_succ']}")
    print(f"  miss rate:        {m['miss_rate']:.1%}")
    print(f"  false alarm rate: {m['false_alarm_rate']:.1%}")
    print(f"  warning lead vs t_stop: mean={m['lead_mean']:+.2f}s  "
          f"median={m['lead_median']:+.2f}s")
    print(f"  warned at/before t_stop: {m['lead_frac_before_tstop']:.1%}")