"""The preprocessor both stages share.

Every step here learns its parameters inside a cross-validation fold, never
from the full dataset. That is the reason this is a ColumnTransformer rather
than a sequence of pandas operations: an imputer median or a clip bound
computed over all rows before the split would leak test information into
training, and the leak would not show up as an error anywhere.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import Config


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Caps extreme values at percentiles learned from the training folds only.

    Reports its own feature names so that get_feature_names_out survives the
    whole pipeline. Without it the ColumnTransformer falls back to positional
    names and the SHAP plots label their axes x0, x1, x2, which makes the
    explanation useless to anyone reading it.
    """

    def __init__(self, lower: float = 1.0, upper: float = 99.0):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        self.lower_ = np.nanpercentile(values, self.lower, axis=0)
        self.upper_ = np.nanpercentile(values, self.upper, axis=0)
        self.n_features_in_ = values.shape[1]
        self.feature_names_in_ = np.asarray(
            getattr(X, "columns", [f"x{i}" for i in range(values.shape[1])])
        )
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        names = input_features if input_features is not None else self.feature_names_in_
        return np.asarray(names, dtype=object)


def categorical_columns(cfg: Config, X: pd.DataFrame) -> list[str]:
    """Object-dtype columns plus the ones named explicitly in config.

    Property Type is stored as an integer but its integers are codes for a kind
    of property, not a count. Dtype detection alone would leave it in the
    discrete group and scale it as if 4 were twice 2.
    """
    detected = [c for c in X.columns if X[c].dtype == object]
    extra = [c for c in cfg["features"]["categorical_extra"] if c in X.columns]
    return detected + [c for c in extra if c not in detected]


def make_preprocessor(cfg: Config, X: pd.DataFrame) -> ColumnTransformer:
    features = cfg["features"]
    clip = features["clip"]
    return ColumnTransformer(
        [
            (
                "continuous",
                Pipeline(
                    [
                        (
                            "clip",
                            PercentileClipper(
                                lower=clip["lower_percentile"],
                                upper=clip["upper_percentile"],
                            ),
                        ),
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                features["continuous"],
            ),
            (
                "discrete",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                features["discrete"],
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "encode",
                            # An unseen category at serving time must not raise.
                            # handle_unknown="ignore" encodes it as all-zeros,
                            # which is the honest representation of "a value
                            # this model was never trained on".
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_columns(cfg, X),
            ),
        ]
    )
