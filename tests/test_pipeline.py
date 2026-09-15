"""Tests for the parts that are easy to break silently.

The training run itself is not tested here: it takes minutes and a test that
slow gets skipped, which makes it worse than no test. What is covered is the
behaviour a later phase would otherwise break without noticing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lendwise.config import load_config
from lendwise.data import clean, split
from lendwise.features import categorical_columns, make_preprocessor
from lendwise.model import TwoStageModel


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def frame(cfg):
    """A small synthetic frame with the real column names and dtypes."""
    rng = np.random.default_rng(0)
    n = 200
    data = {
        "Gender": rng.choice(["F", "M"], n),
        "Age": rng.integers(21, 70, n).astype(float),
        "Income (USD)": rng.normal(3000, 800, n),
        "Income Stability": rng.choice(["Low", "High"], n),
        "Profession": rng.choice(["Working", "Pensioner"], n),
        "Type of Employment": rng.choice(["Sales staff", "Laborers"], n),
        "Location": rng.choice(["Rural", "Semi-Urban", "Urban"], n),
        "Loan Amount Request (USD)": rng.normal(70000, 20000, n),
        "Current Loan Expenses (USD)": rng.normal(300, 100, n),
        "Expense Type 1": rng.choice(["Y", "N"], n),
        "Expense Type 2": rng.choice(["Y", "N"], n),
        "Dependents": rng.integers(0, 5, n).astype(float),
        "Credit Score": rng.normal(750, 80, n),
        "No. of Defaults": rng.integers(0, 2, n),
        "Has Active Credit Card": rng.choice(["Active", "Inactive", None], n),
        "Property Type": rng.integers(1, 5, n),
        "Property Location": rng.choice(["Rural", "Urban"], n),
        "Co-Applicant": rng.integers(0, 2, n),
        "Property Price": rng.normal(120000, 30000, n),
        "Name": [f"Person {i}" for i in range(n)],
        "Property Age": rng.normal(3000, 800, n),
        "Property ID": rng.integers(1, 999, n),
    }
    amount = rng.normal(50000, 15000, n).clip(0)
    # A quarter refused, matching the real refusal rate closely enough that the
    # stratified split has both classes in every fold.
    amount[rng.random(n) < 0.27] = 0.0
    data[cfg["data"]["target"]] = amount
    return pd.DataFrame(data, index=[f"C-{i}" for i in range(n)])


def test_clean_drops_identifiers_and_sentinel(cfg, frame):
    frame.loc["C-0", "Credit Score"] = cfg["data"]["missing_sentinel"]
    cleaned = clean(cfg, frame)

    for column in cfg["data"]["drop_columns"]:
        assert column not in cleaned.columns
    # -999 was a placeholder, so it must become missing rather than survive as
    # a credit score of minus nine hundred.
    assert pd.isna(cleaned.loc["C-0", "Credit Score"])


def test_clean_drops_rows_with_no_target(cfg, frame):
    frame.loc["C-1", cfg["data"]["target"]] = np.nan
    cleaned = clean(cfg, frame)
    assert "C-1" not in cleaned.index


def test_split_holds_the_approval_rate(cfg, frame):
    parts = split(cfg, clean(cfg, frame))
    train_rate = parts.y_approved_train.mean()
    test_rate = parts.y_approved_test.mean()
    # This is what stratifying on approval buys. Stage 1's F1 is measured
    # against this rate, so letting it drift between halves would make the test
    # score describe a different problem than the one trained for.
    assert abs(train_rate - test_rate) < 0.05


def test_split_does_not_share_rows(cfg, frame):
    parts = split(cfg, clean(cfg, frame))
    assert not set(parts.X_train.index) & set(parts.X_test.index)


def test_property_type_is_categorical(cfg, frame):
    """Its integers are codes for a kind of property, not a count.

    Dtype detection alone leaves it in the discrete group, where it gets scaled
    as though type 4 were twice type 2.
    """
    cleaned = clean(cfg, frame)
    assert "Property Type" in categorical_columns(cfg, cleaned)


def test_preprocessor_names_its_outputs(cfg, frame):
    """Without this the SHAP plots label their axes x0, x1, x2."""
    parts = split(cfg, clean(cfg, frame))
    fitted = make_preprocessor(cfg, parts.X_train).fit(parts.X_train)
    names = fitted.get_feature_names_out()

    assert len(names) == fitted.transform(parts.X_train).shape[1]
    assert not any(str(n).startswith("x0") for n in names)


def test_preprocessor_survives_an_unseen_category(cfg, frame):
    """An unfamiliar value at serving time must not raise."""
    parts = split(cfg, clean(cfg, frame))
    fitted = make_preprocessor(cfg, parts.X_train).fit(parts.X_train)

    unseen = parts.X_test.copy()
    unseen["Location"] = "Antarctic"
    assert fitted.transform(unseen).shape[0] == len(unseen)


class _Gate:
    """Approves every second row, so the masking rule is observable."""

    def predict(self, X):
        return (np.arange(len(X)) % 2).astype(int)

    def predict_proba(self, X):
        approved = self.predict(X)
        return np.column_stack([1 - approved, approved]).astype(float)


class _Amount:
    """Returns a negative amount, which a dollar figure can never be."""

    def predict(self, X):
        return np.full(len(X), -500.0)


def test_refused_applications_report_zero(cfg, frame):
    """Stage 2 was fitted on approved rows only.

    Its prediction for a refused application is not a small number, it is
    meaningless, so the gate has to zero it rather than pass it through.
    """
    parts = split(cfg, clean(cfg, frame))
    model = TwoStageModel(_Gate(), _Amount())
    out = model.predict_frame(parts.X_test)

    assert (out.loc[~out["approved"], "sanctioned_amount_usd"] == 0).all()


def test_amounts_are_never_negative(cfg, frame):
    parts = split(cfg, clean(cfg, frame))
    model = TwoStageModel(_Gate(), _Amount())
    out = model.predict_frame(parts.X_test)

    assert (out["sanctioned_amount_usd"] >= 0).all()
