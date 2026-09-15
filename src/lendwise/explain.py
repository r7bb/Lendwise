"""SHAP attributions for both stages.

Two consumers, and they need different things. Training writes the summary
plots and the global ranking, which Phase 1 logs as run artifacts. Serving
needs per-request attributions for one application, which is what
top_features_for_row exists to give the Phase 2 endpoint.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config


def _tree_parts(pipeline):
    """Splits a fitted sklearn pipeline into preprocessor, model and names.

    Only works for the tree candidates, which is the constraint TreeExplainer
    imposes. If the stage winner is linear or the network, the caller has to
    skip SHAP rather than get a wrong explanation from the wrong explainer.
    """
    if not hasattr(pipeline, "named_steps"):
        return None
    steps = pipeline.named_steps
    if "pre" not in steps or "model" not in steps:
        return None
    model = steps["model"]
    if not hasattr(model, "estimators_"):
        return None
    return steps["pre"], model, steps["pre"].get_feature_names_out()


def stage_importance(
    cfg: Config, pipeline, X: pd.DataFrame, figure_path: Path | None = None
) -> pd.Series | None:
    """Global mean |SHAP| per feature, optionally writing the summary plot.

    Computed on a sample rather than the full test set. TreeExplainer over
    every row takes minutes and the ranking is stable well below that.
    """
    parts = _tree_parts(pipeline)
    if parts is None:
        return None
    import shap

    pre, model, names = parts
    n = min(cfg["explain"]["sample_size"], len(X))
    sample = X.sample(n=n, random_state=cfg["seed"])
    transformed = pre.transform(sample)

    values = shap.TreeExplainer(model).shap_values(transformed)
    # Binary classifiers can return a (rows, features, classes) array. Taking
    # the positive class keeps the sign meaningful: positive pushes towards
    # approval.
    if isinstance(values, list):
        values = values[1]
    elif values.ndim == 3:
        values = values[:, :, 1]

    importance = pd.Series(np.abs(values).mean(axis=0), index=names).sort_values(
        ascending=False
    )

    if figure_path is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure_path.parent.mkdir(parents=True, exist_ok=True)
        shap.summary_plot(values, transformed, feature_names=names, show=False)
        plt.tight_layout()
        plt.savefig(figure_path, dpi=150, bbox_inches="tight")
        plt.close()

    return importance


class RowExplainer:
    """Per-request attributions, built once at service start and reused.

    Constructing a TreeExplainer costs real time, so the Phase 2 service builds
    this at startup rather than per request. Anything that cannot be explained
    with TreeExplainer returns no features rather than a fabricated ranking.
    """

    def __init__(self, cfg: Config, model):
        self.cfg = cfg
        self.top_n = cfg["explain"]["top_features"]
        self._explainers = {}
        for stage, pipeline in (("stage1", model.classifier), ("stage2", model.regressor)):
            parts = _tree_parts(pipeline)
            if parts is None:
                continue
            import shap

            pre, inner, names = parts
            self._explainers[stage] = (pre, shap.TreeExplainer(inner), names)

    def top_features_for_row(self, stage: str, X: pd.DataFrame) -> list[dict]:
        if stage not in self._explainers:
            return []
        pre, explainer, names = self._explainers[stage]
        values = explainer.shap_values(pre.transform(X))
        if isinstance(values, list):
            values = values[1]
        elif values.ndim == 3:
            values = values[:, :, 1]
        row = np.asarray(values)[0]

        order = np.argsort(np.abs(row))[::-1][: self.top_n]
        return [
            {
                "feature": str(names[i]),
                "contribution": round(float(row[i]), 6),
                # Positive pushes the prediction up: towards approval for stage
                # 1, towards a larger amount for stage 2.
                "direction": "increases" if row[i] > 0 else "decreases",
            }
            for i in order
        ]
