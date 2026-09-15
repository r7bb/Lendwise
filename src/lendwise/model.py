"""The trained artifact, and the only thing the serving layer needs to load.

Keeping the two stages behind one object is what lets the registry in Phase 1
point at a single version and the API in Phase 2 depend on one load() call. If
serving had to reassemble a classifier and a regressor itself, the chaining
rule would live in two places and could drift between them.

This module deliberately imports nothing from train.py, so the serving image
does not pull in GridSearchCV, the torch training loop or SHAP.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ARTIFACT_NAME = "two_stage_model.joblib"


@dataclass
class Prediction:
    """One application's answer, in the shape the API returns it.

    approval_probability and sanctioned_amount_usd are reported separately
    rather than collapsed into one number, because a refused application and an
    approved one with a small amount mean entirely different things to an
    applicant and the single end-to-end figure cannot tell them apart.
    """

    approved: bool
    approval_probability: float
    sanctioned_amount_usd: float


class TwoStageModel:
    """Gate first, then amount.

    The chaining rule is the whole point of the design: whatever stage 1 marks
    as refused is reported as 0 and never reaches the regressor. Stage 2 was
    fitted on approved rows only, so its prediction for a refused application
    is not a small number, it is meaningless.
    """

    def __init__(
        self,
        classifier,
        regressor,
        metadata: dict[str, Any] | None = None,
    ):
        self.classifier = classifier
        self.regressor = regressor
        self.metadata = metadata or {}

    @property
    def feature_names(self) -> list[str]:
        return list(self.metadata.get("input_columns", []))

    def predict_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        gate = self.classifier.predict(X)
        probability = self.classifier.predict_proba(X)[:, 1]

        # The regressor runs over every row and the result is masked, rather
        # than running it over the approved subset alone. Predicting on a
        # possibly-empty frame is what a subset would risk, and sklearn raises
        # on zero rows. Masking costs a few milliseconds and cannot fail.
        amount = np.asarray(self.regressor.predict(X), dtype=float)

        # A regressor fitted on dollars has no constraint keeping it positive,
        # and a negative sanctioned amount is not a thing that exists.
        amount = np.clip(amount, 0.0, None)

        return pd.DataFrame(
            {
                "approved": gate.astype(bool),
                "approval_probability": probability,
                "sanctioned_amount_usd": np.where(gate == 1, amount, 0.0),
            },
            index=X.index,
        )

    def predict(self, X: pd.DataFrame) -> list[Prediction]:
        frame = self.predict_frame(X)
        return [
            Prediction(
                approved=bool(row.approved),
                approval_probability=float(row.approval_probability),
                sanctioned_amount_usd=float(row.sanctioned_amount_usd),
            )
            for row in frame.itertuples()
        ]

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / ARTIFACT_NAME
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(directory: Path) -> "TwoStageModel":
        path = Path(directory)
        if path.is_dir():
            path = path / ARTIFACT_NAME
        if not path.exists():
            raise FileNotFoundError(
                f"no trained model at {path}. Run `make train` first."
            )
        return joblib.load(path)


class TorchMLPRegressor:
    """Wraps the fitted preprocessor, network and target scaler behind predict().

    Lets the PyTorch candidate stand in for an sklearn pipeline everywhere the
    rest of the code expects one. torch is imported inside predict rather than
    at module scope so that loading a model whose stage 2 winner was not the
    network does not require torch to be installed at all.
    """

    def __init__(self, preprocessor, network, target_scaler):
        self.preprocessor = preprocessor
        self.network = network
        self.target_scaler = target_scaler

    def predict(self, X):
        import torch

        X_pre = self.preprocessor.transform(X).astype(np.float32)
        self.network.eval()
        with torch.no_grad():
            scaled = self.network(torch.from_numpy(X_pre)).numpy()
        return self.target_scaler.inverse_transform(scaled).ravel()
