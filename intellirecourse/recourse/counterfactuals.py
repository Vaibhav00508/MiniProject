"""Diverse counterfactual generation (DiCE + constraint-aware random-search fallback)."""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from .. import config
from ..data.schema import get_schema
from ..models.predict import decision_threshold, predict_proba
from .constraints import changed_features, check, permitted_ranges, realistic_bounds

log = logging.getLogger(__name__)

try:
    import dice_ml

    HAS_DICE = True
except Exception:  # pragma: no cover
    dice_ml = None
    HAS_DICE = False


def _dice_counterfactuals(bundle: dict, applicant: dict, k: int, method: str, features_to_vary=None) -> pd.DataFrame:
    schema = get_schema(bundle["mode"])
    train = bundle["train_sample"].copy()
    train[schema.target] = bundle["train_outcome"]
    data = dice_ml.Data(dataframe=train, continuous_features=schema.numeric, outcome_name=schema.target)
    model = dice_ml.Model(model=bundle["pipeline"], backend="sklearn")
    exp = dice_ml.Dice(data, model, method=method)
    ranges = permitted_ranges(schema, applicant)
    vary = [f for f in (features_to_vary or schema.actionable) if f in ranges]
    # DiCE fails on degenerate ranges (lo == hi); drop those features from the search.
    vary = [f for f in vary if schema.get(f).kind == "categorical" or ranges[f][1] - ranges[f][0] > 1e-9]
    # DiCE only knows categories present in its training frame (real datasets may not cover
    # every schema category), so restrict categorical ranges to those and skip unseen queries.
    seen = {c: set(train[c].astype(str)) for c in schema.categorical}
    unseen = [c for c in schema.categorical if str(applicant[c]) not in seen[c]]
    if unseen:
        raise ValueError(f"applicant has categories not in the training data for {unseen}")
    for f in [f for f in vary if schema.get(f).kind == "categorical"]:
        ranges[f] = [v for v in ranges[f] if v in seen[f]]
    vary = [f for f in vary if schema.get(f).kind != "categorical" or len(ranges[f]) > 1]
    ranges = {f: ranges[f] for f in vary}
    query = pd.DataFrame([applicant])[schema.names]
    # DiCE's genetic initializer loops forever when (almost) no approved point exists in the
    # permitted ranges. Probe the ranges first and skip DiCE when approvals are too rare.
    rng = np.random.default_rng(config.RANDOM_SEED)
    probe = pd.concat([query] * 2000, ignore_index=True)
    for f in vary:
        lo_hi = ranges[f]
        probe[f] = rng.choice(lo_hi, len(probe)) if schema.get(f).kind == "categorical" else rng.uniform(lo_hi[0], lo_hi[1], len(probe))
    hits = int((predict_proba(bundle, probe) >= decision_threshold(bundle)).sum())
    if hits == 0:
        raise ValueError("no approved point found in the permitted ranges; skipped")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stop = decision_threshold(bundle)
        res = exp.generate_counterfactuals(query, total_CFs=k, desired_class=1, features_to_vary=vary, stopping_threshold=stop,
                                           permitted_range=ranges, random_seed=config.RANDOM_SEED, verbose=False) \
            if method == "random" else \
            exp.generate_counterfactuals(query, total_CFs=k, desired_class=1, features_to_vary=vary, stopping_threshold=stop,
                                         permitted_range=ranges, verbose=False)
    cfs = res.cf_examples_list[0].final_cfs_df
    if cfs is None or cfs.empty:
        return pd.DataFrame(columns=schema.names)
    return cfs[schema.names].reset_index(drop=True)


def _random_search(bundle: dict, applicant: dict, k: int, n_samples: int = 3000, seed: int = config.RANDOM_SEED,
                   features_to_vary=None) -> pd.DataFrame:
    """Sparse random search inside realistic bounds; prefers small numbers of changes."""
    schema = get_schema(bundle["mode"])
    rng = np.random.default_rng(seed)
    vary = [f for f in (features_to_vary or schema.actionable)]
    bounds = {f: realistic_bounds(schema.get(f), applicant[f], applicant) for f in vary}
    vary = [f for f in vary if bounds[f] is not None and (isinstance(bounds[f], list) and len(bounds[f]) > 1
                                                         or isinstance(bounds[f], tuple) and bounds[f][1] > bounds[f][0])]
    if not vary:
        return pd.DataFrame(columns=schema.names)
    rows = []
    for _ in range(n_samples):
        r = dict(applicant)
        n_change = rng.integers(1, min(len(vary), 4) + 1)
        for f in rng.choice(vary, n_change, replace=False):
            b = bounds[f]
            if isinstance(b, list):
                r[f] = rng.choice(b)
            else:
                v = rng.uniform(b[0], b[1])
                r[f] = round(v) if schema.get(f).integer else v
        rows.append(r)
    cand = pd.DataFrame(rows)[schema.names]
    p = predict_proba(bundle, cand)
    ok = cand[p >= decision_threshold(bundle)].reset_index(drop=True)
    if ok.empty:
        return ok
    # Greedy diverse selection: start with lowest-magnitude candidate, then maximize min distance.
    num = [f for f in schema.numeric if f in vary]
    spans = np.array([schema.get(f).span for f in num]) if num else np.ones(1)
    base = np.array([float(applicant[f]) for f in num]) if num else np.zeros(1)
    M = (ok[num].to_numpy(float) - base) / spans if num else np.zeros((len(ok), 1))
    mag = np.abs(M).sum(1) + 0.05 * (np.abs(M) > 1e-9).sum(1)
    chosen = [int(np.argmin(mag))]
    while len(chosen) < min(k, len(ok)):
        d = np.min(np.stack([np.abs(M - M[c]).sum(1) for c in chosen]), axis=0)
        score = d - 0.5 * mag
        score[chosen] = -np.inf
        chosen.append(int(np.argmax(score)))
    return ok.iloc[chosen].reset_index(drop=True)


def generate_counterfactuals(bundle: dict, applicant: dict, k: int = 5, method: str = "genetic",
                             features_to_vary=None) -> dict:
    """Return validated, feasible, approved counterfactuals plus diagnostics.

    Every candidate (from DiCE or fallback) is passed through the feasibility engine and
    re-scored by the model; only candidates still predicted *approved* are kept.
    """
    schema = get_schema(bundle["mode"])
    applicant = {f: applicant[f] for f in schema.names}
    sources, errors = [], []
    frames = []
    if HAS_DICE and method in ("random", "genetic"):
        try:
            d = _dice_counterfactuals(bundle, applicant, k * 2, method, features_to_vary)
            d["source"] = f"dice-{method}"
            frames.append(d)
            sources.append(f"dice-{method}")
        except Exception as e:  # DiCE can fail when no CF exists in range
            errors.append(f"DiCE ({method}) failed: {e}")
            log.warning("DiCE failed: %s", e)
    try:
        r = _random_search(bundle, applicant, k * 2, features_to_vary=features_to_vary)
        r["source"] = "constrained-search"
        frames.append(r)
        sources.append("constrained-search")
    except Exception as e:
        errors.append(f"Fallback search failed: {e}")

    frames = [f for f in frames if not f.empty]
    if not frames:
        return {"counterfactuals": pd.DataFrame(columns=schema.names + ["source", "probability"]),
                "sources": sources, "errors": errors, "rejected_infeasible": 0}
    cands = pd.concat(frames, ignore_index=True)

    kept, rejected = [], 0
    allowed_vary = set(features_to_vary) if features_to_vary is not None else None
    for _, row in cands.iterrows():
        cf = {f: row[f] for f in schema.names}
        if allowed_vary is not None:
            for f in schema.names:
                if f not in allowed_vary:
                    cf[f] = applicant[f]
        for f in schema.numeric:
            cf[f] = float(cf[f])
        res = check(schema, applicant, cf, repair=True)
        cf = res.repaired
        if not changed_features(schema, applicant, cf):
            rejected += 1
            continue
        cf["source"] = row["source"]
        cf["repaired"] = not res.feasible
        kept.append(cf)
    if not kept:
        return {"counterfactuals": pd.DataFrame(columns=schema.names + ["source", "probability"]),
                "sources": sources, "errors": errors, "rejected_infeasible": rejected}
    out = pd.DataFrame(kept)
    out["probability"] = predict_proba(bundle, out[schema.names])
    n_before = len(out)
    out = out[out["probability"] >= decision_threshold(bundle)]
    rejected += n_before - len(out)
    # De-duplicate near-identical CFs.
    key = out[schema.names].copy()
    for f in schema.numeric:
        key[f] = (key[f] / schema.get(f).span).round(2)
    out = out.loc[~key.duplicated()].reset_index(drop=True)
    return {"counterfactuals": out, "sources": sources, "errors": errors, "rejected_infeasible": rejected}
