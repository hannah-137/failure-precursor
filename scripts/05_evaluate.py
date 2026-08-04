"""Evaluate the trained model on held-out trajectories.

Outputs:
  results/risk_curves.png  (6 sample trajectories: label vs prediction)
  terminal metrics for the model and the rule baseline
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.evaluate import (predict_trajectory, first_crossing, warning_metrics,
                          rule_first_crossing, fit_rule_threshold, print_metrics,
                          paper_metrics, print_paper_metrics)
from src.features import input_dim
from src.labeling import label_dataset
from src.model import RiskMLP

MODEL_PATH = "data/model_baseline.pt"

os.makedirs("results", exist_ok=True)


def main() -> None:
    data = np.load("data/trajectories.npz", allow_pickle=True)
    t_stop = np.load("data/tstop.npz")["t_stop"]
    records, failed, fail_time = data["records"], data["failed"], data["fail_time"]
    labels = label_dataset(records, failed, fail_time, t_stop)

    ckpt = torch.load(MODEL_PATH, weights_only=False)
    feature_set = ckpt["feature_set"]
    model = RiskMLP(input_dim(feature_set))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mean, std = ckpt["mean"], ckpt["std"]
    test_idx = ckpt["test_idx"]

    # --- model predictions on all test trajectories ---
    cross_model, curves = [], {}
    for i in test_idx:
        times, pred = predict_trajectory(model, mean, std, records[i], feature_set)
        curves[i] = (times, pred)
        cross_model.append(first_crossing(times, pred))

    m_model = warning_metrics(cross_model, t_stop[test_idx], failed[test_idx])
    print_metrics("learned model", m_model)
    print_paper_metrics("learned model",
                        paper_metrics(cross_model, t_stop[test_idx], failed[test_idx]))

    # --- rule baseline (threshold fit on TRAINING trajectories only) ---
    train_idx = ckpt["train_idx"]
    thr = fit_rule_threshold([records[i] for i in train_idx], failed[train_idx])
    cross_rule = [rule_first_crossing(records[i], thr) for i in test_idx]
    m_rule = warning_metrics(cross_rule, t_stop[test_idx], failed[test_idx])
    print(f"\nrule baseline threshold |rel_x| = {thr * 1000:.1f} mm")
    print_metrics("rule baseline", m_rule)
    print_paper_metrics("rule baseline",
                        paper_metrics(cross_rule, t_stop[test_idx], failed[test_idx]))

    # --- plots: margin min/median/max failed + first 3 successful ---
    test_fail = [i for i in test_idx if failed[i]]
    margins = {i: fail_time[i] - t_stop[i] for i in test_fail}
    order = sorted(test_fail, key=lambda i: margins[i])
    picks_fail = [order[0], order[len(order) // 2], order[-1]]
    picks_succ = [i for i in test_idx if not failed[i]][:3]

    fig, axes = plt.subplots(2, 3, figsize=(15, 6))
    for col, idx in enumerate(picks_fail):
        ax = axes[0][col]
        _plot(ax, records[idx], labels[idx], curves[idx],
              f"FAIL #{idx} (t_stop={t_stop[idx]:.2f}s)")
        ax.axvline(t_stop[idx], color="gray", linestyle="--", linewidth=1)
    for col, idx in enumerate(picks_succ):
        _plot(axes[1][col], records[idx], labels[idx], curves[idx],
              f"success #{idx}")

    for ax in axes.flat:
        ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8)
        ax.set_ylim(-0.05, 1.05)
    axes[0][0].set_ylabel("failed (test)")
    axes[1][0].set_ylabel("successful (test)")
    fig.suptitle("Risk on held-out trajectories: label (red), "
                 "model prediction (green), dashed = t_stop")
    fig.tight_layout()
    fig.savefig("results/risk_curves.png", dpi=120)
    print("\nsaved results/risk_curves.png")


def _plot(ax, rec, label, curve, title):
    ax.plot(rec[:, 0], label, color="red", label="risk label")
    times, pred = curve
    ax.plot(times, pred, color="green", label="model prediction")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("time (s)")
    ax.legend(fontsize=7)


if __name__ == "__main__":
    main()