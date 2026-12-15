"""Train, evaluate and persist approval models (and an optional credit-limit regressor)."""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error, precision_score,
                             r2_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .. import config
from ..data.loader import ValidationReport, load_dataset
from ..data.schema import Schema, get_schema

try:  # XGBoost is preferred, but the system degrades gracefully without it.
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:  # pragma: no cover - depends on local OpenMP install
    XGBClassifier = None
    HAS_XGB = False


def build_preprocessor(schema: Schema) -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                             categories=[list(schema.get(c).categories) for c in schema.categorical]))])
    return ColumnTransformer([("num", num, schema.numeric), ("cat", cat, schema.categorical)], verbose_feature_names_out=False)


def candidate_models(seed: int) -> dict:
    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, C=1.0),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=seed),
    }
    if HAS_XGB:
        models["xgboost"] = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
                                          colsample_bytree=0.9, eval_metric="logloss", random_state=seed, n_jobs=4)
    else:
        models["hist_gradient_boosting"] = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed)
    return models


def balanced_threshold(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, seed: int) -> float:
    """Cut-off maximising TPR - FPR (Youden's J) on out-of-fold predictions from the training split only."""
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_predict

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        oof = cross_val_predict(clone(pipe), X, y, cv=3, method="predict_proba")[:, 1]
    fpr, tpr, thr = roc_curve(y, oof)
    j = np.argmax(tpr - fpr)
    return float(np.clip(thr[j], 0.01, 0.99))


def evaluate(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, threshold: float = config.APPROVAL_THRESHOLD) -> dict:
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y, proba)
    idx = np.linspace(0, len(fpr) - 1, min(len(fpr), 60)).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
        "roc_curve": {"fpr": fpr[idx].tolist(), "tpr": tpr[idx].tolist()},
    }


def model_path(mode: str) -> Path:
    return config.MODEL_DIR / f"{mode}_bundle.joblib"


def train_mode(mode: str, data_path: str | Path | None = None, seed: int = config.RANDOM_SEED,
               df: pd.DataFrame | None = None, report: ValidationReport | None = None, save: bool = True) -> dict:
    """Train all candidates, pick the best by ROC-AUC and save a bundle. Returns the bundle."""
    schema = get_schema(mode)
    if df is None:
        df, report = load_dataset(mode, data_path)
    X, y = df[schema.names], df[schema.target]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)

    results, fitted = {}, {}
    for name, clf in candidate_models(seed).items():
        t0 = time.time()
        pipe = Pipeline([("pre", build_preprocessor(schema)), ("model", clf)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X_tr, y_tr)
        if isinstance(clf, RandomForestClassifier):
            clf.set_params(n_jobs=1)  # parallel fit, but one-row predictions are far faster single-threaded
        thr = balanced_threshold(pipe, X_tr, y_tr, seed) if schema.threshold_rule == "balanced" else config.APPROVAL_THRESHOLD
        metrics = evaluate(pipe, X_te, y_te, thr)
        metrics["threshold"] = thr
        metrics["train_seconds"] = round(time.time() - t0, 2)
        results[name], fitted[name] = metrics, pipe

    best = max(results, key=lambda k: results[k]["roc_auc"])
    best_pipe = fitted[best]

    # Global importance (permutation-free, model-native when available) is computed later via SHAP.
    bundle = {
        "mode": mode,
        "model_name": best,
        "pipeline": best_pipe,
        "metrics": results,
        "feature_names": schema.names,
        "train_sample": X_tr.sample(min(len(X_tr), 2000), random_state=seed).reset_index(drop=True),
        "train_outcome": None,
        "train_stats": {c: {"min": float(X_tr[c].min()), "max": float(X_tr[c].max()), "median": float(X_tr[c].median()),
                            "q05": float(X_tr[c].quantile(0.05)), "q95": float(X_tr[c].quantile(0.95))} for c in schema.numeric},
        "is_synthetic": bool(report.is_synthetic) if report else False,
        "data_report": report.summary() if report else {},
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "approval_rate": float(y.mean()),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "has_xgboost": HAS_XGB,
        "limit_model": None,
        "threshold": results[best]["threshold"] if schema.threshold_rule == "balanced" else None,
    }
    t = bundle["threshold"] if bundle["threshold"] is not None else config.APPROVAL_THRESHOLD
    bundle["train_outcome"] = (best_pipe.predict_proba(bundle["train_sample"])[:, 1] >= t).astype(int)

    # Credit-limit regressor: only when the dataset actually contains enough approved limits on approved rows.
    if mode == "card" and "approved_limit" in df.columns:
        df_lim = df.copy()
        df_lim["approved_limit"] = pd.to_numeric(df_lim["approved_limit"], errors="coerce")
        if ((df_lim[schema.target] == 1) & df_lim["approved_limit"].notna()).sum() >= 200:
            bundle["limit_model"] = train_limit_model(df_lim, schema, seed)

    if save:
        joblib.dump(bundle, model_path(mode))
        meta = {k: v for k, v in bundle.items() if k in ("mode", "model_name", "metrics", "is_synthetic", "n_train", "n_test",
                                                         "approval_rate", "trained_at", "has_xgboost", "data_report", "threshold")}
        meta["limit_model_metrics"] = bundle["limit_model"]["metrics"] if bundle["limit_model"] else None
        (config.MODEL_DIR / f"{mode}_metrics.json").write_text(json.dumps(meta, indent=2, default=str))
    return bundle


def train_limit_model(df: pd.DataFrame, schema: Schema, seed: int) -> dict:
    d = df[df[schema.target] == 1].dropna(subset=["approved_limit"])
    X, y = d[schema.names], d["approved_limit"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    pipe = Pipeline([("pre", build_preprocessor(schema)),
                     ("model", RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=seed))])
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    resid = np.abs(y_te - pred)
    return {"pipeline": pipe, "metrics": {"mae": float(mean_absolute_error(y_te, pred)), "r2": float(r2_score(y_te, pred)),
                                          "abs_err_p80": float(np.quantile(resid, 0.8)), "n": int(len(d))}}


def train_all(seed: int = config.RANDOM_SEED) -> dict:
    from ..services import trainable_modes
    return {m: train_mode(m, seed=seed) for m in trainable_modes()}
