"""Training loop: trajectory-level split, balanced batches, BCE + MSE, early stopping.

Three changes over a plain regression setup, all following PREFAIL Sec. IV-B:

  - split 8:1:1. The validation set picks the best epoch; the test set is only
    read at evaluation time, so the reported score is not chosen on itself.
  - balanced batches. 87.7% of samples sit at risk < 0.01, which pushes the
    model to answer 0 and detect failures late. Each batch is resampled to
    roughly half above / half below the RISK_THRESHOLD boundary.
  - a classification term next to the regression term. The decision we care
    about is "has risk crossed 0.5 yet", and BCE optimises that boundary
    directly, while MSE keeps the curve's shape.
"""
import copy

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from src.features import build_dataset, input_dim
from src.model import RiskMLP

TRAIN_FRAC = 0.8
VAL_FRAC = 0.1          # the rest becomes the test split
BATCH_SIZE = 256
EPOCHS = 30
LR = 1e-3
SPLIT_SEED = 42

RISK_THRESHOLD = 0.5    # the t_stop boundary; both balancing and BCE use it
ALPHA = 0.5             # loss = ALPHA * BCE + (1 - ALPHA) * MSE
SAMPLER_SEED = 7
INIT_SEED = 13          # network weight initialisation


def split_trajectories(n: int, seed: int = SPLIT_SEED):
    """Shuffle trajectory indices and split 8:1:1 (no sample-level leakage)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_train = int(n * TRAIN_FRAC)
    n_val = int(n * VAL_FRAC)
    return (order[:n_train],
            order[n_train:n_train + n_val],
            order[n_train + n_val:])


def _balanced_sampler(y: np.ndarray) -> WeightedRandomSampler:
    """Draw high-risk and low-risk samples with equal total probability."""
    high = y >= RISK_THRESHOLD
    n_high, n_low = int(high.sum()), int((~high).sum())
    if n_high == 0 or n_low == 0:          # nothing to balance
        weights = np.ones(len(y))
    else:
        weights = np.where(high, 1.0 / n_high, 1.0 / n_low)
    generator = torch.Generator().manual_seed(SAMPLER_SEED)
    return WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(y), replacement=True, generator=generator,
    )


def _loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """PREFAIL Eq. 4: weighted sum of a classification and a regression term."""
    cls = torch.nn.functional.binary_cross_entropy(
        pred.clamp(1e-6, 1 - 1e-6), (target >= RISK_THRESHOLD).float())
    reg = torch.nn.functional.mse_loss(pred, target)
    return ALPHA * cls + (1.0 - ALPHA) * reg


def train_model(records_list, labels_list, feature_set: str):
    # The split and the sampler were already seeded, but weight init was not,
    # so two runs on identical data differed by a trajectory or two at the
    # margin. Without this the reported precision drifts by ~0.005 per run.
    torch.manual_seed(INIT_SEED)

    train_idx, val_idx, test_idx = split_trajectories(len(records_list))
    x_tr, y_tr = build_dataset(records_list, labels_list, feature_set, train_idx)
    x_va, y_va = build_dataset(records_list, labels_list, feature_set, val_idx)
    high_frac = float((y_tr >= RISK_THRESHOLD).mean())
    print(f"feature_set={feature_set}  train={len(x_tr)}  val={len(x_va)}  "
          f"input_dim={input_dim(feature_set)}")
    print(f"train samples at risk >= {RISK_THRESHOLD}: {high_frac:.1%} "
          f"-> resampled to ~50% per batch")

    # normalize features using training statistics only
    mean, std = x_tr.mean(axis=0), x_tr.std(axis=0) + 1e-8
    x_tr = (x_tr - mean) / std
    x_va = (x_va - mean) / std

    model = RiskMLP(input_dim(feature_set))
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        batch_size=BATCH_SIZE, sampler=_balanced_sampler(y_tr),
    )
    x_va_t, y_va_t = torch.from_numpy(x_va), torch.from_numpy(y_va)

    best_val = float("inf")
    best_state = None
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total, count = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = _loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            count += len(xb)
        model.eval()
        with torch.no_grad():
            pred_va = model(x_va_t)
            val_loss = _loss_fn(pred_va, y_va_t).item()
            val_mse = torch.nn.functional.mse_loss(pred_va, y_va_t).item()
        marker = ""
        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            marker = "  <- best"
        print(f"epoch {epoch:02d}  train_loss={total / count:.4f}  "
              f"val_loss={val_loss:.4f}  val_mse={val_mse:.4f}{marker}")

    model.load_state_dict(best_state)
    print(f"restored best model from epoch {best_epoch} (val_loss={best_val:.4f})")

    return model, {"mean": mean, "std": std,
                   "train_idx": train_idx, "val_idx": val_idx,
                   "test_idx": test_idx,
                   "best_epoch": best_epoch, "best_val_loss": best_val}
