"""The PyTorch stage 2 candidate.

Imported only when "neural_network" appears in stage2.candidates, so dropping
it from config.yaml lets the whole project run, and the Phase 3 serving image
build, without torch installed.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .config import Config
from .features import make_preprocessor
from .model import TorchMLPRegressor


def build_network(n_features: int, cfg: Config) -> nn.Sequential:
    spec = cfg["stage2"]["neural_network"]
    widths = spec["hidden"]

    layers: list[nn.Module] = []
    sizes = [n_features] + list(widths)
    for i, (fan_in, fan_out) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(fan_in, fan_out))
        # No activation after the output unit: the target is a standardised
        # dollar amount and may legitimately be negative in that scale.
        if i < len(widths) - 1:
            layers.append(nn.ReLU())
        if i == 1:
            layers.append(nn.Dropout(spec["dropout"]))
        # momentum 0.01 keeps the running mean and variance moving slowly, so
        # the statistics used at eval time average over many batches instead of
        # tracking whichever one came last.
        if i in (2, 4):
            layers.append(nn.BatchNorm1d(fan_out, eps=1e-3, momentum=0.01))

    network = nn.Sequential(*layers)
    for layer in network:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return network


def train_network(cfg: Config, X_train, y_train) -> tuple[TorchMLPRegressor, dict]:
    """Fits the MLP on approved training rows and returns it wrapped for predict().

    The target is standardised because the raw scale is tens of thousands of
    dollars, and an MSE loss on that scale produces gradients large enough to
    stall training at this learning rate. Every metric reported for this model
    elsewhere is converted back into USD first.
    """
    spec = cfg["stage2"]["neural_network"]
    seed = cfg["seed"]
    torch.manual_seed(seed)

    preprocessor = make_preprocessor(cfg, X_train)
    X_pre = preprocessor.fit_transform(X_train).astype(np.float32)

    target_scaler = StandardScaler()
    y_scaled = target_scaler.fit_transform(
        y_train.to_numpy().reshape(-1, 1)
    ).astype(np.float32)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_pre, y_scaled, test_size=spec["val_size"], random_state=seed
    )

    network = build_network(X_pre.shape[1], cfg)
    penalised = []
    for index, lam in spec["l2_penalties"]:
        layer = network[index]
        if not isinstance(layer, nn.Linear):
            raise TypeError(
                f"l2_penalties names layer {index}, which is a "
                f"{type(layer).__name__}, not a Linear. The architecture in "
                "config.yaml and the penalty indices have drifted apart."
            )
        penalised.append((layer, lam))

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=spec["batch_size"],
        shuffle=True,
    )
    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val)

    optimizer = torch.optim.Adam(
        network.parameters(), lr=spec["learning_rate"], eps=spec["adam_eps"]
    )
    loss_fn = nn.MSELoss()

    train_losses, val_losses = [], []
    for _ in range(spec["epochs"]):
        network.train()
        running = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            mse = loss_fn(network(xb), yb)
            penalty = sum(lam * (layer.weight**2).sum() for layer, lam in penalised)
            (mse + penalty).backward()
            optimizer.step()
            running += mse.item() * xb.size(0)
        train_losses.append(running / len(X_tr))

        network.eval()
        with torch.no_grad():
            val_losses.append(loss_fn(network(X_val_t), y_val_t).item())

    history = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_epoch": int(np.argmin(val_losses)) + 1,
        "best_val_loss": float(np.min(val_losses)),
    }
    return TorchMLPRegressor(preprocessor, network, target_scaler), history
