"""Rank counterfactual recourse options.

Criteria (all computed from the model and the feasibility engine, lower score = better):
  cost         effort: difficulty-weighted change relative to the realistic range
  improvement  approval improvement: the model's probability for the option (higher is better)
  changes      number of factors that must change
  magnitude    size of the change relative to each factor's full range
  robustness   share of slight shortfalls that still keep the positive outcome

Feasibility and actionability are hard constraints (every option has already passed the
feasibility engine and only actionable factors can change), so they are not weights.
Time is not a weight: only rough rule-of-thumb horizons exist for some factors.
Weights only reorder options; they never change a model probability.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import config
from ..data.schema import Schema, get_schema
from ..models.predict import decision_threshold, predict_proba
from .constraints import changed_features, realistic_bounds


CRITERIA = ("cost", "improvement", "changes", "magnitude", "robustness")


@dataclass
class RankWeights:
    cost: float = 0.4
    changes: float = 0.25
    magnitude: float = 0.15
    robustness: float = 0.2
    improvement: float = 0.0

    def __post_init__(self):
        for k in CRITERIA:
            v = getattr(self, k)
            if v is None or not np.isfinite(float(v)) or float(v) < 0:
                raise ValueError(f"Ranking weight '{k}' must be a finite number >= 0 (got {v!r}).")

    def normalized(self) -> "RankWeights":
        total = sum(getattr(self, k) for k in CRITERIA)
        if total <= 0:
            return RankWeights()  # all-zero weights fall back to the defaults
        return RankWeights(**{k: getattr(self, k) / total for k in CRITERIA})

    def as_percent(self) -> dict:
        n = self.normalized()
        return {k: round(getattr(n, k) * 100, 1) for k in CRITERIA}

    @classmethod
    def from_dict(cls, d: dict) -> "RankWeights":
        return cls(**{k: float(d.get(k, 0) or 0) for k in CRITERIA})


def option_cost(schema: Schema, original: dict, cf: dict) -> tuple[float, float]:
    """Return (effort cost, normalized L1 magnitude).

    Effort cost = sum over changed features of cost_weight * |delta| / realistic range width,
    so moving a feature to the edge of what is realistic costs its full weight.
    """
    cost = mag = 0.0
    for f in schema.features:
        o, c = original[f.name], cf[f.name]
        if f.kind == "categorical":
            if o != c:
                cost += f.cost_weight
                mag += 1.0
            continue
        d = abs(float(c) - float(o))
        if d == 0:
            continue
        b = realistic_bounds(f, o, original)
        width = (b[1] - b[0]) if isinstance(b, tuple) and b[1] > b[0] else f.span
        cost += f.cost_weight * min(d / width, 1.5)
        mag += d / f.span
    return cost, mag


def robustness(bundle: dict, original: dict, cf: dict, n: int = 30, noise: float = 0.05,
               seed: int = config.RANDOM_SEED) -> float:
    """Share of small random perturbations of the changed features that keep the approval.

    Each changed numeric feature is jittered by up to ``noise`` of its realistic range, biased
    toward *undershooting* the target (people often fall a little short of the plan).
    """
    schema = get_schema(bundle["mode"])
    rng = np.random.default_rng(seed)
    changed = [f for f in changed_features(schema, original, cf) if schema.get(f).kind == "numeric"]
    if not changed:
        return 1.0
    rows = []
    for _ in range(n):
        r = {f: cf[f] for f in schema.names}
        for f in changed:
            feat = schema.get(f)
            b = realistic_bounds(feat, original[f], original)
            width = (b[1] - b[0]) if isinstance(b, tuple) and b[1] > b[0] else feat.span
            delta = float(cf[f]) - float(original[f])
            jitter = rng.uniform(-1.0, 0.4) * noise * width * np.sign(delta)
            r[f] = float(np.clip(float(cf[f]) + jitter, feat.min, feat.max))
        rows.append(r)
    p = predict_proba(bundle, pd.DataFrame(rows)[schema.names])
    return float((p >= decision_threshold(bundle)).mean())


def rank(bundle: dict, original: dict, cfs: pd.DataFrame, weights: RankWeights | None = None) -> pd.DataFrame:
    if cfs is None or cfs.empty:
        return pd.DataFrame()
    schema = get_schema(bundle["mode"])
    w = (weights or RankWeights()).normalized()
    recs = []
    for i, row in cfs.iterrows():
        cf = {f: row[f] for f in schema.names}
        cost, mag = option_cost(schema, original, cf)
        ch = changed_features(schema, original, cf)
        rob = robustness(bundle, original, cf)
        recs.append({"option_idx": i, "cost": cost, "magnitude": mag, "n_changes": len(ch), "robustness": rob,
                     "changed": ch})
    m = pd.DataFrame(recs)
    prob = cfs["probability"].to_numpy(float) if "probability" in cfs else \
        predict_proba(bundle, cfs[schema.names].reset_index(drop=True))
    m["prob_"] = prob

    def _norm(s: pd.Series) -> pd.Series:
        rng_ = s.max() - s.min()
        return (s - s.min()) / rng_ if rng_ > 0 else s * 0

    m["score"] = (w.cost * _norm(m["cost"]) + w.changes * _norm(m["n_changes"].astype(float))
                  + w.magnitude * _norm(m["magnitude"]) + w.robustness * (1 - m["robustness"])
                  + w.improvement * (1 - _norm(m["prob_"])))
    out = pd.concat([cfs.reset_index(drop=True), m.drop(columns=["option_idx", "prob_"])], axis=1)
    out = out.sort_values(["score", "n_changes"]).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out
