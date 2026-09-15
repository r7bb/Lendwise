"""Trains both stages, picks a winner for each, writes one serving artifact.

    python -m lendwise.train

Stage 1 is selected on F1 and stage 2 on RMSE, both on the held-out test set,
matching how the notebook chose. Selecting on test is a deliberate carry-over
and it is the one thing in this pipeline that Phase 4's promotion gate has to
replace: a challenger evaluated the same way would be choosing against the set
it is then judged on. The gate needs a validation split for selection and the
test set reserved for the gate alone.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from . import data as data_mod
from . import evaluate as eval_mod
from . import explain
from .config import Config, load_config
from .features import make_preprocessor
from .model import TwoStageModel

log = logging.getLogger("lendwise.train")


def _search(cfg: Config, estimator, grid: dict, scoring: str, folds: int) -> GridSearchCV:
    # error_score="raise" stops a failed fit from being scored as NaN and
    # averaged in as if it were a real result, which would let the search pick
    # a winner from fewer candidates than the grid appears to hold without
    # saying so.
    return GridSearchCV(
        estimator,
        grid,
        scoring=scoring,
        cv=folds,
        n_jobs=-1,
        error_score="raise",
    )


def train_stage1(cfg: Config, split: data_mod.Split) -> tuple[object, pd.DataFrame, dict]:
    """Fits the approve/refuse gate and returns the best estimator by F1."""
    stage = cfg["stage1"]
    seed = cfg["seed"]
    X, y = split.X_train, split.y_approved_train
    pre = lambda: make_preprocessor(cfg, X)  # noqa: E731

    candidates = {}
    best_params = {}

    # Always predicts approved. Any model that cannot beat this is not learning
    # anything about refusals, which is the harder half of the problem.
    candidates["baseline (always approve)"] = DummyClassifier(
        strategy="most_frequent"
    ).fit(X, y)

    spec = stage["candidates"]
    estimators = {
        "logistic regression": LogisticRegression(
            max_iter=spec["logistic_regression"]["max_iter"], random_state=seed
        ),
        "random forest": RandomForestClassifier(
            n_estimators=spec["random_forest"]["n_estimators"],
            random_state=seed,
            n_jobs=-1,
        ),
        "gradient boosting": GradientBoostingClassifier(
            n_estimators=spec["gradient_boosting"]["n_estimators"], random_state=seed
        ),
    }
    grids = {
        "logistic regression": spec["logistic_regression"]["grid"],
        "random forest": spec["random_forest"]["grid"],
        "gradient boosting": spec["gradient_boosting"]["grid"],
    }

    for name, estimator in estimators.items():
        log.info("stage 1: fitting %s", name)
        started = time.perf_counter()
        search = _search(
            cfg,
            Pipeline([("pre", pre()), ("model", estimator)]),
            grids[name],
            stage["scoring"],
            stage["cv_folds"],
        )
        search.fit(X, y)
        candidates[name] = search.best_estimator_
        best_params[name] = search.best_params_
        log.info(
            "stage 1: %s done in %.1fs, best params %s",
            name,
            time.perf_counter() - started,
            search.best_params_,
        )

    metrics = eval_mod.classifier_table(
        candidates, split.X_test, split.y_approved_test
    )
    winner = metrics["f1"].idxmax()
    log.info("stage 1 winner by F1: %s", winner)
    return candidates[winner], metrics, {"winner": winner, "best_params": best_params}


def train_stage2(cfg: Config, split: data_mod.Split) -> tuple[object, pd.DataFrame, dict]:
    """Fits the amount regressor on approved rows only, best by RMSE.

    Fitting on approved rows only is what the two-stage design buys. A single
    regressor over the full column has to aim at 0 for a quarter of the rows
    and at a large amount for the rest, so it lands in between and fits
    neither.
    """
    stage = cfg["stage2"]
    seed = cfg["seed"]
    wanted = list(stage["candidates"])

    X = split.X_train[split.approved_train_mask]
    y = split.y_amount_train[split.approved_train_mask]
    X_test = split.X_test[split.approved_test_mask]
    y_test = split.y_amount_test[split.approved_test_mask]
    pre = lambda: make_preprocessor(cfg, X)  # noqa: E731

    candidates = {"Dummy (mean)": DummyRegressor(strategy="mean").fit(X, y)}
    best_params: dict = {}
    extra: dict = {}

    if "linear_regression" in wanted:
        log.info("stage 2: fitting linear regression")
        candidates["Linear Regression"] = Pipeline(
            [("pre", pre()), ("model", LinearRegression())]
        ).fit(X, y)

    if "pca_linear_regression" in wanted:
        log.info("stage 2: fitting PCA + linear regression")
        pipe = Pipeline(
            [
                ("pre", pre()),
                ("pca", PCA(n_components=stage["pca"]["n_components"], random_state=seed)),
                ("model", LinearRegression()),
            ]
        ).fit(X, y)
        candidates["PCA + Linear Regression"] = pipe
        extra["pca_explained_variance"] = float(
            pipe.named_steps["pca"].explained_variance_ratio_.sum()
        )

    searched = {
        "random_forest": (
            "Random Forest",
            RandomForestRegressor(random_state=seed, n_jobs=-1),
        ),
        "gradient_boosting": (
            "Gradient Boosting",
            GradientBoostingRegressor(random_state=seed),
        ),
    }
    for key, (label, estimator) in searched.items():
        if key not in wanted:
            continue
        log.info("stage 2: fitting %s", label)
        started = time.perf_counter()
        search = _search(
            cfg,
            Pipeline([("pre", pre()), ("model", estimator)]),
            stage[key]["grid"],
            stage["scoring"],
            stage["cv_folds"],
        )
        search.fit(X, y)
        candidates[label] = search.best_estimator_
        best_params[label] = search.best_params_
        log.info(
            "stage 2: %s done in %.1fs, best params %s",
            label,
            time.perf_counter() - started,
            search.best_params_,
        )

    if "neural_network" in wanted:
        # Imported here, not at module scope, so that removing the network from
        # config.yaml removes the torch dependency entirely.
        from .torch_mlp import train_network

        log.info("stage 2: fitting neural network")
        network, history = train_network(cfg, X, y)
        candidates["Neural Network (PyTorch MLP)"] = network
        extra["nn_history"] = history

    metrics = eval_mod.regressor_table(candidates, X_test, y_test)
    winner = metrics["rmse_usd"].idxmin()
    log.info("stage 2 winner by RMSE: %s", winner)
    return (
        candidates[winner],
        metrics,
        {"winner": winner, "best_params": best_params, **extra},
    )


def run(config_path: Path | None = None) -> dict:
    cfg = load_config(config_path) if config_path else load_config()
    started = time.perf_counter()

    split, version = data_mod.prepare(cfg)
    log.info("dataset %s: %d rows, %d columns", version.id, version.n_rows, version.n_columns)
    log.info("train %d, test %d", len(split.X_train), len(split.X_test))

    classifier, stage1_metrics, stage1_info = train_stage1(cfg, split)
    regressor, stage2_metrics, stage2_info = train_stage2(cfg, split)

    model = TwoStageModel(
        classifier,
        regressor,
        metadata={
            "dataset_version": version.to_dict(),
            "seed": cfg["seed"],
            "input_columns": list(split.X_train.columns),
            "stage1_winner": stage1_info["winner"],
            "stage2_winner": stage2_info["winner"],
        },
    )

    end_to_end = eval_mod.end_to_end(model, split)
    slices = eval_mod.slice_report(cfg, model, split)

    # SHAP runs on the winners only. Explaining every candidate would multiply
    # the cost for rankings nothing reads.
    figures = cfg.path("figures")
    importance = {}
    for stage, pipeline, X in (
        ("stage1", classifier, split.X_test),
        ("stage2", regressor, split.X_test[split.approved_test_mask]),
    ):
        ranking = explain.stage_importance(
            cfg, pipeline, X, figures / f"shap_{stage}.png"
        )
        if ranking is None:
            log.info("%s winner is not a tree model, skipping SHAP", stage)
            continue
        importance[stage] = ranking.head(cfg["explain"]["top_features"]).round(4).to_dict()
        log.info("%s top features: %s", stage, list(importance[stage]))

    models_dir = cfg.path("models")
    artifact = model.save(models_dir)

    reports_dir = cfg.path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    stage1_metrics.to_csv(reports_dir / "stage1_metrics.csv")
    stage2_metrics.to_csv(reports_dir / "stage2_metrics.csv")
    slices.to_csv(reports_dir / "slice_metrics.csv", index=False)

    summary = {
        "dataset_version": version.to_dict(),
        "duration_seconds": round(time.perf_counter() - started, 1),
        "stage1": {
            "winner": stage1_info["winner"],
            "best_params": stage1_info["best_params"],
            "metrics": stage1_metrics.loc[stage1_info["winner"]].to_dict(),
        },
        "stage2": {
            "winner": stage2_info["winner"],
            "best_params": stage2_info["best_params"],
            "metrics": stage2_metrics.loc[stage2_info["winner"]].to_dict(),
        },
        "end_to_end": end_to_end,
        "shap_top_features": importance,
        "artifact": str(artifact.relative_to(models_dir.parent)),
    }
    (reports_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")

    log.info("wrote %s", artifact)
    log.info(
        "end to end: RMSE %.2f USD, MAE %.2f USD, R2 %.4f",
        end_to_end["rmse_usd"],
        end_to_end["mae_usd"],
        end_to_end["r2"],
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the two-stage model.")
    parser.add_argument(
        "--config", type=Path, default=None, help="path to a config YAML file"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    summary = run(args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
