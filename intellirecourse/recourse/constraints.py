"""Feasibility engine: immutable / actionable features, realistic ranges and directional constraints.

Realistic bounds describe what a person could plausibly change in roughly 6-18 months.
They are deliberately conservative and transparent (see ``REALISTIC_RULES``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data.schema import Feature, Schema


# Per-feature realistic change rules: fn(current, applicant) -> (low, high) before clipping to schema range.
def _rel_up(rel: float, min_abs: float):
    return lambda cur, a: (cur, cur + max(abs(cur) * rel, min_abs))


def _rel_down(rel: float):
    return lambda cur, a: (cur * (1 - rel), cur)


REALISTIC_RULES = {
    "annual_income": _rel_up(0.30, 50000),         # up to +30% (or +₹50k) via raise / side income
    "annual_turnover": _rel_up(0.30, 200000),      # MSME annual turnover growth (+30% or +₹2L)
    "savings": _rel_up(0.60, 50000),               # save more over a year (+60% or +₹50k)
    "collateral_value": lambda cur, a: (cur, cur + max(0.5 * float(a.get("loan_amount", 0) or 0), 200000)),
    # realistic ceiling for a 12-18 month effort; below 300 means "no bureau score", which cannot be planned into a score
    "credit_score": lambda cur, a: (cur, cur) if cur < 300 else (cur, cur + 120),
    "employment_years": lambda cur, a: (cur, cur + 2),
    "credit_history_months": lambda cur, a: (cur, cur + 18),
    "on_time_payment_rate": lambda cur, a: (cur, min(1.0, cur + 0.08)),
    "monthly_debt": _rel_down(0.70),
    "loan_amount": _rel_down(0.60),
    "requested_limit": _rel_down(0.80),
    "sum_insured": _rel_down(0.60),                # opt for a lower sum-insured slab
    "credit_utilization": lambda cur, a: (min(cur, max(0.05, cur - 0.6)), cur),  # keep some active use
    "credit_inquiries_6m": lambda cur, a: (0, cur),
    "recent_inquiries_6m": lambda cur, a: (0, cur),
    "loan_term_months": lambda cur, a: (max(6, cur * 0.5), min(360, cur * 2)),
    "outstanding_balance": _rel_down(0.50),       # pay down up to half of outstanding loans
    "asset_cost": _rel_down(0.40),                # choose a cheaper vehicle / model
    "overdue_accounts": lambda cur, a: (0, cur),  # clear overdue loans
    "applicant_income": _rel_up(0.30, 10000),      # monthly income in INR (home loan)
    "coapplicant_income": lambda cur, a: (cur, cur + max(0.30 * cur, 15000)),  # add or grow co-applicant monthly income
}

# Categorical transitions that are realistic and not harmful to recommend.
ALLOWED_CATEGORY_TARGETS = {
    "employment_type": {"salaried", "self_employed", "contract"},
    "credit_history": {"meets_guidelines"},  # can be repaired over time; never recommend making it worse
    "gst_registered": {"yes"},
    "udyam_registered": {"yes"},
    "annual_health_checkup": {"yes"},
}


def realistic_bounds(f: Feature, current, applicant: dict) -> tuple[float, float] | list[str] | None:
    """Return permitted (low, high) for numeric, a list of allowed values for categorical, None if frozen."""
    if not f.actionable or f.direction == "none":
        return None
    if f.kind == "categorical":
        allowed = set(ALLOWED_CATEGORY_TARGETS.get(f.name, set(f.categories))) & set(f.categories)
        allowed.add(current)
        return sorted(allowed)
    cur = float(current)
    rule = REALISTIC_RULES.get(f.name)
    if rule:
        lo, hi = rule(cur, applicant)
    else:
        step = f.max_change_frac * f.span
        lo, hi = cur - step, cur + step
    if f.direction == "increase":
        lo = cur
    elif f.direction == "decrease":
        hi = cur
    lo, hi = max(float(f.min), lo), min(float(f.max), hi)
    lo, hi = min(lo, cur), max(hi, cur)
    if f.integer:
        lo, hi = float(np.ceil(lo)), float(np.floor(hi))
        lo, hi = min(lo, cur), max(hi, cur)
    return (lo, hi)


def permitted_ranges(schema: Schema, applicant: dict) -> dict:
    out = {}
    for f in schema.features:
        b = realistic_bounds(f, applicant[f.name], applicant)
        if b is not None:
            out[f.name] = list(b)
    return out


@dataclass
class FeasibilityResult:
    feasible: bool
    violations: list = field(default_factory=list)
    repaired: dict = field(default_factory=dict)


def check(schema: Schema, original: dict, candidate: dict, repair: bool = True, tol: float = 1e-6) -> FeasibilityResult:
    """Check a counterfactual against all constraints; optionally repair it into the feasible set."""
    violations, fixed = [], dict(candidate)
    for f in schema.features:
        o, c = original[f.name], candidate.get(f.name, original[f.name])
        if f.kind == "categorical":
            if c != o:
                b = realistic_bounds(f, o, original)
                if b is None:
                    violations.append(f"{f.label} is immutable")
                    fixed[f.name] = o
                elif c not in b:
                    violations.append(f"{f.label}: '{c}' is not a realistic target")
                    fixed[f.name] = o
            continue
        o, c = float(o), float(c)
        if abs(c - o) <= tol:
            fixed[f.name] = o
            continue
        b = realistic_bounds(f, o, original)
        if b is None:
            violations.append(f"{f.label} is immutable")
            fixed[f.name] = o
            continue
        if f.direction == "increase" and c < o - tol:
            violations.append(f"{f.label} can only increase")
        if f.direction == "decrease" and c > o + tol:
            violations.append(f"{f.label} can only decrease")
        lo, hi = b
        if c < lo - tol or c > hi + tol:
            violations.append(f"{f.label} change outside realistic range [{lo:g}, {hi:g}]")
        v = float(np.clip(c, lo, hi))
        fixed[f.name] = int(round(v)) if f.integer else v
    feasible = not violations
    return FeasibilityResult(feasible=feasible, violations=violations, repaired=fixed if repair else dict(candidate))


def changed_features(schema: Schema, original: dict, candidate: dict, rel_tol: float = 0.005) -> list[str]:
    out = []
    for f in schema.features:
        o, c = original[f.name], candidate[f.name]
        if f.kind == "categorical":
            if o != c:
                out.append(f.name)
        elif abs(float(c) - float(o)) > rel_tol * f.span:
            out.append(f.name)
    return out
