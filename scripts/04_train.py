"""Train the baseline risk model and save it with its normalization stats."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from src.labeling import label_dataset
from src.train import train_model

FEATURE_SET = "baseline"   # experiment 1; switch to "contact" for experiment 2
OUT_PATH = f"data/model_{FEATURE_SET}.pt"


def main() -> None:
    data = np.load("data/trajectories.npz", allow_pickle=True)
    t_stop = np.load("data/tstop.npz")["t_stop"]
    records = data["records"]

    labels = label_dataset(records, data["failed"], data["fail_time"], t_stop)

    model, extras = train_model(list(records), labels, FEATURE_SET)

    torch.save({
        "state_dict": model.state_dict(),
        "feature_set": FEATURE_SET,
        "mean": extras["mean"], "std": extras["std"],
        "train_idx": extras["train_idx"], "val_idx": extras["val_idx"],
        "test_idx": extras["test_idx"],
    }, OUT_PATH)
    print(f"saved model to {OUT_PATH}")


if __name__ == "__main__":
    main()