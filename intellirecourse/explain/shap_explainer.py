"""SHAP local and global explanations, aggregated back to the original (pre-one-hot) features."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..data.schema import get_schema

try:
    import shap

    HAS_SHAP = True
except Exception:  # pragma: no cover
    shap = None
    HAS_SHAP = False


def _column_groups(bundle: dict) -> list[tuple[str, list[int]]]:
    """Map each original feature to the indices of its transformed columns."""
    schema = get_schema(bundle["mode"])
    ct = bundle["pipeline"].named_steps["pre"]
    num_slice = ct.output_indices_["num"]
    cat_slice = ct.output_indices_["cat"]
    groups = [(c, [num_slice.start + i]) for i, c in enumerate(schema.numeric)]
    pos = cat_slice.start
    for c in schema.categorical:
        n = len(schema.get(c).categories)
        groups.append((c, list(range(pos, pos + n))))
        pos += n
    return groups


def _aggregate(values: np.ndarray, groups) -> pd.DataFrame:
    return pd.DataFrame({name: values[:, idx].sum(axis=1) for name, idx in groups})


class ShapExplainer:
    """Wraps the right SHAP explainer for the model inside a fitted pipeline."""

    def __init__(self, bundle: dict, background_size: int = 200):
        self.bundle = bundle
        self.pipe = bundle["pipeline"]
        self.pre = self.pipe.named_steps["pre"]
        self.model = self.pipe.named_steps["model"]
        self.groups = _column_groups(bundle)
        bg = bundle["train_sample"].iloc[:background_size]
        self.background = self.pre.transform(bg)
        self.kind = "none"
        self.units = "probability"
        self.explainer = None
        if not HAS_SHAP:
            return
        name = bundle["model_name"]
        try:
            if name in ("xgboost", "random_forest", "hist_gradient_boosting"):
                self.explainer = shap.TreeExplainer(self.model, data=self.background if name == "random_forest" else None,
                                                    model_output="probability" if name == "random_forest" else "raw")
                self.kind = "tree"
                self.units = "probability" if name == "random_forest" else "log-odds"
            elif name == "logistic_regression":
                self.explainer = shap.LinearExplainer(self.model, self.background)
                self.kind = "linear"
                self.units = "log-odds"
        except Exception:
            self.explainer = None
        if self.explainer is None:
            f = lambda Z: self.model.predict_proba(Z)[:, 1]  # noqa: E731
            self.explainer = shap.Explainer(f, shap.maskers.Independent(self.background[:100]))
            self.kind = "permutation"
            self.units = "probability"

    def _raw_shap(self, Xt: np.ndarray) -> tuple[np.ndarray, float]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.kind in ("tree", "linear"):
                sv = self.explainer.shap_values(Xt)
                base = self.explainer.expected_value
                if isinstance(sv, list):  # older shap: list per class
                    sv = sv[1]
                sv = np.asarray(sv)
                if sv.ndim == 3:  # (n, features, classes)
                    sv = sv[:, :, 1]
                base = np.atleast_1d(base)
                base = float(base[-1])
                return sv, base
            ex = self.explainer(Xt)
            return np.asarray(ex.values), float(np.atleast_1d(ex.base_values)[0])

    def local(self, X: pd.DataFrame) -> dict:
        """Explain a single applicant. Returns contributions per original feature, sorted by |value|."""
        if self.explainer is None:
            return {"available": False, "reason": "SHAP not installed"}
        Xt = self.pre.transform(X[self.bundle["feature_names"]])
        sv, base = self._raw_shap(Xt)
        agg = _aggregate(sv, self.groups).iloc[0]
        schema = get_schema(self.bundle["mode"])
        rows = []
        for feat, val in agg.items():
            rows.append({"feature": feat, "label": schema.get(feat).label, "value": X.iloc[0][feat],
                         "shap": float(val), "effect": "raises approval" if val > 0 else "lowers approval"})
        df = pd.DataFrame(rows).sort_values("shap", key=np.abs, ascending=False).reset_index(drop=True)
        return {"available": True, "units": self.units, "base_value": base, "contributions": df,
                "method": self.kind}

    def global_importance(self, n: int = 500) -> pd.DataFrame:
        if self.explainer is None:
            return pd.DataFrame(columns=["feature", "label", "mean_abs_shap"])
        X = self.bundle["train_sample"].iloc[:n]
        Xt = self.pre.transform(X)
        sv, _ = self._raw_shap(Xt)
        agg = _aggregate(sv, self.groups)
        schema = get_schema(self.bundle["mode"])
        imp = agg.abs().mean().sort_values(ascending=False)
        return pd.DataFrame({"feature": imp.index, "label": [schema.get(f).label for f in imp.index],
                             "mean_abs_shap": imp.values})

    def beeswarm_data(self, n: int = 300) -> pd.DataFrame:
        """Long-format SHAP values with normalized feature values, for a Plotly summary plot."""
        X = self.bundle["train_sample"].iloc[:n]
        sv, _ = self._raw_shap(self.pre.transform(X))
        agg = _aggregate(sv, self.groups)
        schema = get_schema(self.bundle["mode"])
        out = []
        for f in agg.columns:
            if schema.get(f).kind == "numeric":
                col = X[f].astype(float)
                norm = (col - col.min()) / ((col.max() - col.min()) or 1)
            else:
                norm = pd.Series(pd.Categorical(X[f]).codes, index=X.index).astype(float)
                norm = norm / (norm.max() or 1)
            out.append(pd.DataFrame({"feature": schema.get(f).label, "shap": agg[f].values, "norm_value": norm.values}))
        return pd.concat(out, ignore_index=True)
