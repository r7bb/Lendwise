"""Loading, cleaning, versioning and splitting the raw applications file.

The split is the one thing in this module that has to happen before anything
looks at the data, so it lives here rather than in features.py. Everything
fitted downstream is fitted on the training index only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import Config


@dataclass(frozen=True)
class DatasetVersion:
    """Identity of the exact rows a run trained on.

    The tag alone is not enough: a tag can be reused against an edited file by
    accident. The content hash is what actually pins the data, and the tag is
    the readable handle for it. Both get logged on every run in Phase 1, so a
    registered model can always be traced back to the bytes it saw.
    """

    tag: str
    sha256: str
    n_rows: int
    n_columns: int
    created_at: str
    source: str

    @property
    def id(self) -> str:
        return f"{self.tag}@{self.sha256[:12]}"

    def to_dict(self) -> dict:
        return {**self.__dict__, "id": self.id}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        # Hashed in chunks so the file never has to sit in memory whole. It is
        # 4.5 MB today, but the snapshot step should not be the thing that
        # stops working when the dataset grows.
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot(cfg: Config) -> DatasetVersion:
    """Records the identity of the raw file and writes a manifest beside it."""
    raw = cfg.path("raw_data")
    if not raw.exists():
        raise FileNotFoundError(
            f"raw data not found at {raw}. See the Data section of README.md "
            "for where to download it."
        )

    frame = pd.read_csv(raw, nrows=1)
    with open(raw) as handle:
        n_rows = sum(1 for _ in handle) - 1

    version = DatasetVersion(
        tag=cfg["data"]["version"],
        sha256=_sha256(raw),
        n_rows=n_rows,
        n_columns=frame.shape[1],
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        source=str(raw.relative_to(raw.parents[2])),
    )

    manifest_dir = cfg.path("snapshot_dir")
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest_dir / f"{version.tag}.json"
    manifest.write_text(json.dumps(version.to_dict(), indent=2) + "\n")
    return version


def load_raw(cfg: Config) -> pd.DataFrame:
    return pd.read_csv(cfg.path("raw_data"), index_col=cfg["data"]["index"])


def clean(cfg: Config, df: pd.DataFrame) -> pd.DataFrame:
    """Applies the corrections that hold regardless of any train/test split.

    These are properties of the source file, not facts learned from the
    training rows, so doing them before the split leaks nothing. Anything
    learned from the data (medians, category levels, clip bounds) is fitted
    inside the preprocessor instead, on training folds only.
    """
    data = cfg["data"]
    df = df.replace(data["missing_sentinel"], pd.NA)

    # A missing target cannot be imputed without inventing the answer.
    before = len(df)
    df = df.dropna(subset=[data["target"]])
    dropped = before - len(df)

    df = df.drop(columns=data["drop_columns"])

    # replace() above leaves pd.NA in otherwise-numeric columns, which makes
    # them object dtype and would send them to the categorical branch of the
    # preprocessor. Converting back here keeps the column groups in config.yaml
    # meaningful.
    for column in df.columns:
        if df[column].dtype == object:
            converted = pd.to_numeric(df[column], errors="coerce")
            if converted.notna().sum() > 0 and df[column].notna().sum() == converted.notna().sum():
                df[column] = converted

    df.attrs["rows_dropped_no_target"] = dropped
    return df


@dataclass
class Split:
    """The train/test division, held as indices so both stages share one split.

    Stage 2 trains on approved rows only, which is a subset of the same
    training index rather than a second split. Keeping indices rather than
    frames is what guarantees no test row reaches either stage's fit.
    """

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_amount_train: pd.Series
    y_amount_test: pd.Series
    y_approved_train: pd.Series
    y_approved_test: pd.Series

    @property
    def approved_train_mask(self) -> pd.Series:
        return self.y_approved_train == 1

    @property
    def approved_test_mask(self) -> pd.Series:
        return self.y_approved_test == 1


def split(cfg: Config, df: pd.DataFrame) -> Split:
    """Stratified 80/20 split on the approval label.

    Stratifying on approval rather than on the amount is what keeps the refusal
    rate identical across both halves. Stage 1's F1 is measured against that
    rate, so letting it drift between halves would make the test score
    describe a different problem than the one trained for.
    """
    target = cfg["data"]["target"]
    features = df.drop(columns=[target])
    y_amount = df[target]
    y_approved = (y_amount > 0).astype(int)

    idx_train, idx_test = train_test_split(
        df.index,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["seed"],
        stratify=y_approved,
    )

    return Split(
        X_train=features.loc[idx_train],
        X_test=features.loc[idx_test],
        y_amount_train=y_amount.loc[idx_train],
        y_amount_test=y_amount.loc[idx_test],
        y_approved_train=y_approved.loc[idx_train],
        y_approved_test=y_approved.loc[idx_test],
    )


def prepare(cfg: Config) -> tuple[Split, DatasetVersion]:
    """The whole path from raw file to split data, in one call."""
    version = snapshot(cfg)
    return split(cfg, clean(cfg, load_raw(cfg))), version
