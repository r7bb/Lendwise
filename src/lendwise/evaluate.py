"""Scoring, for both stages and for the two chained together.

The end-to-end number is the one an applicant actually experiences, and it is
the metric Phase 4's gate should refuse to regress. Stage scores alone can both
improve while the chained result gets worse, because a gate that approves more
aggressively hands the regressor rows it was never fitted for.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

from .config import Config
from .data import Split


def classifier_table(models: dict, X, y) -> pd.DataFrame:
    rows = []
    for name, model in models.items():
        pred = model.predict(X)
        # A DummyClassifier predicting one class still exposes predict_proba,
        # but the column is constant and ROC AUC is undefined on it. Reporting
        # NaN is more honest than reporting the 0.5 it would collapse to.
        try:
            proba = model.predict_proba(X)[:, 1]
            auc = roc_auc_score(y, proba) if len(np.unique(proba)) > 1 else np.nan
        except (AttributeError, ValueError):
            auc = np.nan
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y, pred),
                "precision": precision_score(y, pred, zero_division=0),
                "recall": recall_score(y, pred, zero_division=0),
                "f1": f1_score(y, pred, zero_division=0),
                "roc_auc": auc,
            }
        )
    return pd.DataFrame(rows).set_index("model").round(4)


def regressor_table(models: dict, X, y) -> pd.DataFrame:
    rows = []
    for name, model in models.items():
        pred = model.predict(X)
        rows.append(
            {
                "model": name,
                "rmse_usd": root_mean_squared_error(y, pred),
                "mae_usd": mean_absolute_error(y, pred),
                "r2": r2_score(y, pred),
            }
        )
    return pd.DataFrame(rows).set_index("model").round(4)


def end_to_end(model, split: Split) -> dict:
    """Scores the chained model, and the same model behind a perfect gate.

    The second number isolates how much of the error stage 1 is responsible
    for. Without it a poor end-to-end result is unattributable, and the
    retraining decision in Phase 7 cannot tell which stage to retrain.
    """
    predictions = model.predict_frame(split.X_test)
    chained = predictions["sanctioned_amount_usd"].to_numpy()
    truth = split.y_amount_test.to_numpy()

    amount = np.clip(np.asarray(model.regressor.predict(split.X_test), dtype=float), 0.0, None)
    perfect = np.where(split.y_approved_test.to_numpy() == 1, amount, 0.0)

    return {
        "rows": int(len(truth)),
        "rmse_usd": round(float(root_mean_squared_error(truth, chained)), 4),
        "mae_usd": round(float(mean_absolute_error(truth, chained)), 4),
        "r2": round(float(r2_score(truth, chained)), 4),
        "perfect_gate_rmse_usd": round(float(root_mean_squared_error(truth, perfect)), 4),
        "perfect_gate_mae_usd": round(float(mean_absolute_error(truth, perfect)), 4),
        "perfect_gate_r2": round(float(r2_score(truth, perfect)), 4),
    }


def slice_report(cfg: Config, model, split: Split) -> pd.DataFrame:
    """End-to-end error broken out by the groups named in config.

    An aggregate RMSE can hold steady while the error on one income band
    doubles. This is the table Phase 4's gate reads, so it is produced from the
    first training run rather than bolted on when the gate needs it.
    """
    predictions = model.predict_frame(split.X_test)
    chained = predictions["sanctioned_amount_usd"]
    truth = split.y_amount_test
    approved_true = split.y_approved_test
    approved_pred = predictions["approved"].astype(int)

    rows = []
    for spec in cfg["evaluate"]["slices"]:
        column = spec["column"]
        if column not in split.X_test.columns:
            continue
        values = split.X_test[column]

        if "bins" in spec:
            # Quantile bins, so every band holds a comparable number of rows.
            # Fixed-width bins on a skewed income column would put almost
            # everything in the first band and make the rest unreadable noise.
            grouping = pd.qcut(values, spec["bins"], duplicates="drop")
        else:
            grouping = values.fillna("missing")

        for level, index in grouping.groupby(grouping, observed=True).groups.items():
            if len(index) == 0:
                continue
            rows.append(
                {
                    "slice": column,
                    "level": str(level),
                    "rows": int(len(index)),
                    "approval_rate_true": round(float(approved_true.loc[index].mean()), 4),
                    "approval_rate_pred": round(float(approved_pred.loc[index].mean()), 4),
                    "rmse_usd": round(
                        float(root_mean_squared_error(truth.loc[index], chained.loc[index])), 4
                    ),
                    "mae_usd": round(
                        float(mean_absolute_error(truth.loc[index], chained.loc[index])), 4
                    ),
                }
            )
    return pd.DataFrame(rows)
