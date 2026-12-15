"""Model loading and prediction."""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from .. import config
from ..data.loader import validate_applicant
from ..data.schema import get_schema
from .train import model_path, train_mode


class ModelUnavailableError(RuntimeError):
    pass


@dataclass
class Prediction:
    mode: str
    approved: bool
    probability: float
    threshold: float
    model_name: str
    is_synthetic: bool
    issues: list = field(default_factory=list)
    applicant: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"mode": self.mode, "approved": self.approved, "probability": round(self.probability, 4),
                "threshold": self.threshold, "model_name": self.model_name, "is_synthetic": self.is_synthetic,
                "issues": self.issues}


_CACHE: dict = {}


def decision_threshold(bundle: dict) -> float:
    """Cut-off for the positive outcome: per-model when trained with a balanced threshold, else the global one."""
    t = bundle.get("threshold") if bundle else None
    return float(t) if t is not None else config.APPROVAL_THRESHOLD


def load_bundle(mode: str, auto_train: bool = True) -> dict:
    if mode in _CACHE:
        return _CACHE[mode]
    path = model_path(mode)
    bundle = None
    if path.exists():
        try:
            bundle = joblib.load(path)
        except Exception as e:  # corrupted / version mismatch
            if not auto_train:
                raise ModelUnavailableError(f"Could not load model for {mode}: {e}") from e
    if bundle is None:
        if not auto_train:
            raise ModelUnavailableError(f"No trained model for '{mode}'. Run: python scripts/train_models.py")
        bundle = train_mode(mode)
    _CACHE[mode] = bundle
    return bundle


def clear_cache():
    _CACHE.clear()


def predict_proba(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    try:
        return bundle["pipeline"].predict_proba(X[bundle["feature_names"]])[:, 1]
    except Exception as e:
        raise ModelUnavailableError(f"Prediction failed: {e}") from e


def predict(mode: str, applicant: dict, bundle: dict | None = None) -> Prediction:
    schema = get_schema(mode)
    bundle = bundle or load_bundle(mode)
    X, issues = validate_applicant(applicant, schema)
    p = float(predict_proba(bundle, X)[0])
    t = decision_threshold(bundle)
    return Prediction(mode=mode, approved=p >= t, probability=p,
                      threshold=t, model_name=bundle["model_name"],
                      is_synthetic=bundle.get("is_synthetic", False), issues=issues,
                      applicant=X.iloc[0].to_dict())
