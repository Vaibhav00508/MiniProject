"""Credit-card calculations: utilization, debt-to-income, readiness score and credit-limit estimation.

All formulas here are transparent rules of thumb, not a lender's proprietary model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def debt_to_income(monthly_debt: float, annual_income: float) -> float | None:
    """Monthly debt payments / gross monthly income. None when income is zero/invalid."""
    try:
        monthly_debt, annual_income = float(monthly_debt), float(annual_income)
    except (TypeError, ValueError):
        return None
    if annual_income <= 0 or monthly_debt < 0:
        return None
    return monthly_debt / (annual_income / 12.0)


def utilization(balance: float, limit: float) -> float | None:
    try:
        balance, limit = float(balance), float(limit)
    except (TypeError, ValueError):
        return None
    if limit <= 0 or balance < 0:
        return None
    return balance / limit


def dti_band(dti: float | None) -> str:
    if dti is None:
        return "unknown"
    return "excellent" if dti <= 0.20 else "good" if dti <= 0.36 else "fair" if dti <= 0.43 else "high"


def utilization_band(u: float | None) -> str:
    if u is None:
        return "unknown"
    return "excellent" if u < 0.10 else "good" if u < 0.30 else "fair" if u < 0.50 else "high"


def paydown_to_target(balance: float, limit: float, target: float = 0.30) -> float:
    """Amount to pay down so that utilization reaches ``target``."""
    if limit <= 0:
        return 0.0
    return float(max(0.0, balance - target * limit))


READINESS_WEIGHTS = {
    "payment_history": 35,
    "utilization": 25,
    "credit_score": 15,
    "history_length": 10,
    "debt_to_income": 10,
    "recent_applications": 5,
}


def readiness_score(a: dict) -> dict:
    """Credit readiness score (0-100) from transparent, weighted factors."""
    dti = debt_to_income(a.get("monthly_debt", 0), a.get("annual_income", 0))
    on_time = float(a.get("on_time_payment_rate", 0.9))
    delinq = float(a.get("delinquencies_2y", 0))
    util = float(a.get("credit_utilization", 0.5))
    cs = float(a.get("credit_score", 600))
    hist = float(a.get("credit_history_months", 0))
    inq = float(a.get("recent_inquiries_6m", 0))
    factors = [
        ("payment_history", "Payment history", _clip01((on_time - 0.80) / 0.20 - 0.15 * delinq),
         f"{on_time * 100:.0f}% on time, {int(delinq)} delinquencies (2y)"),
        ("utilization", "Credit utilization", _clip01((0.90 - util) / 0.80), f"{util * 100:.0f}% of revolving limit used"),
        ("credit_score", "CIBIL score", _clip01((cs - 300) / 600), f"score {cs:.0f}"),
        ("history_length", "Credit history length", _clip01(hist / 120), f"{hist:.0f} months"),
        ("debt_to_income", "Debt-to-income", 0.0 if dti is None else _clip01((0.60 - dti) / 0.40),
         "unknown (no income)" if dti is None else f"{dti * 100:.0f}% of monthly income"),
        ("recent_applications", "Recent applications", _clip01(1 - inq / 6), f"{int(inq)} in last 6 months"),
    ]
    rows = []
    for key, label, frac, detail in factors:
        w = READINESS_WEIGHTS[key]
        rows.append({"factor": key, "label": label, "weight": w, "points": round(w * frac, 1),
                     "fraction": round(frac, 3), "detail": detail})
    total = round(sum(r["points"] for r in rows), 1)
    grade = "Strong" if total >= 80 else "Good" if total >= 65 else "Building" if total >= 50 else "Not ready"
    return {"score": total, "grade": grade, "factors": pd.DataFrame(rows), "dti": dti}


# CIBIL score band -> share of annual income used as baseline limit (transparent rule of thumb in INR).
SCORE_BANDS = [(300, 0.03), (580, 0.08), (670, 0.16), (740, 0.25), (800, 0.35), (900, 0.42)]


def baseline_limit(a: dict, min_limit: float = 15000, max_limit: float = 800000) -> dict:
    """Transparent baseline credit limit.

    limit = income x score_multiplier x DTI_adjustment x utilization_adjustment, clipped.
    Steps are returned so the UI can display the full calculation.
    """
    income = max(float(a.get("annual_income", 0) or 0), 0.0)
    cs = float(a.get("credit_score", 600))
    dti = debt_to_income(a.get("monthly_debt", 0), income) if income > 0 else None
    util = float(a.get("credit_utilization", 0.5))
    xs, ys = zip(*SCORE_BANDS)
    score_mult = float(np.interp(cs, xs, ys))
    dti_adj = float(np.clip(1 - 1.5 * max((dti if dti is not None else 1.0) - 0.20, 0), 0.2, 1.0))
    util_adj = float(np.clip(1.2 - 0.5 * util, 0.6, 1.2))
    raw = income * score_mult * dti_adj * util_adj
    limit = float(np.clip(round(raw, -2), min_limit, max_limit)) if income > 0 else float(min_limit)
    return {"limit": limit, "steps": {"annual_income": income, "score_multiplier": round(score_mult, 4),
                                      "dti_adjustment": round(dti_adj, 3), "utilization_adjustment": round(util_adj, 3),
                                      "raw": round(raw, 2)},
            "method": "transparent baseline (rule of thumb)"}


def estimate_limit(a: dict, bundle: dict | None = None) -> dict:
    """Estimate an affordable limit. Uses the trained regressor only if the dataset supported one."""
    base = baseline_limit(a)
    out = {"baseline": base, "model": None, "requested": float(a.get("requested_limit", 0) or 0)}
    lm = (bundle or {}).get("limit_model")
    if lm:
        try:
            from ..data.schema import CARD_SCHEMA

            X = pd.DataFrame([{f: a[f] for f in CARD_SCHEMA.names}])
            est = float(min(max(lm["pipeline"].predict(X)[0], 15000), 800000))
            err = lm["metrics"]["abs_err_p80"]
            out["model"] = {"limit": round(est, -2), "low": round(max(est - err, 15000), -2), "high": round(min(est + err, 800000), -2),
                            "mae": lm["metrics"]["mae"], "r2": lm["metrics"]["r2"],
                            "method": "regression model (trained on " + ("SYNTHETIC" if bundle.get("is_synthetic") else "supplied") + " data)"}
        except Exception as e:  # never break the page on the estimate
            out["model_error"] = str(e)
    est = out["model"]["limit"] if out["model"] else base["limit"]
    req = out["requested"]
    out["estimate"] = est
    out["gap"] = req - est
    out["gap_pct"] = (req - est) / est if est else None
    out["status"] = ("within estimate" if req <= est else
                     "slightly above estimate" if req <= est * 1.25 else "well above estimate")
    return out
