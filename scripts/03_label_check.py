"""Visual check for anchor-based labels.

Sampling (agreed): among failed episodes, the ones with the earliest,
median, and latest t_stop; plus the first 3 successful episodes.
Vertical dashed line marks t_stop (risk 0.5 anchor).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np

from src.labeling import label_dataset

os.makedirs("results", exist_ok=True)


def main() -> None:
    data = np.load("data/trajectories.npz", allow_pickle=True)
    t_stop = np.load("data/tstop.npz")["t_stop"]
    records, failed, fail_time = data["records"], data["failed"], data["fail_time"]

    labels = label_dataset(records, failed, fail_time, t_stop)

    fail_idx = np.where(failed)[0]
    order = fail_idx[np.argsort(t_stop[fail_idx])]
    picks_fail = [order[0], order[len(order) // 2], order[-1]]
    picks_succ = list(np.where(~failed)[0][:3])

    fig, axes = plt.subplots(2, 3, figsize=(15, 6))
    for col, idx in enumerate(picks_fail):
        ax = axes[0][col]
        _plot_one(ax, records[idx], labels[idx],
                  f"FAIL #{idx} (t_stop={t_stop[idx]:.2f}s)")
        ax.axvline(t_stop[idx], color="gray", linestyle="--", linewidth=1)
        ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8)
    for col, idx in enumerate(picks_succ):
        _plot_one(axes[1][col], records[idx], labels[idx], f"success #{idx}")

    axes[0][0].set_ylabel("failed episodes")
    axes[1][0].set_ylabel("successful episodes")
    fig.suptitle("Anchor-based labels: risk (red), rel_pos x in meters (blue), "
                 "dashed line = t_stop (risk 0.5 anchor)")
    fig.tight_layout()
    fig.savefig("results/label_check.png", dpi=120)
    print("saved results/label_check.png")


def _plot_one(ax, rec, risk, title):
    t = rec[:, 0]
    ax.plot(t, rec[:, 1], label="rel_pos x (m)")
    ax.plot(t, risk, color="red", label="risk label")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("time (s)")
    ax.legend(fontsize=7)


if __name__ == "__main__":
    main()