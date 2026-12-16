"""Local credit-card catalog: loading, validation, eligibility matching and category recommendation.

Recommendations are *suitable card categories*, never a guarantee of approval by any issuer.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .. import config
from .metrics import debt_to_income

REQUIRED = {"id", "name", "category", "annual_fee", "apr", "rewards", "min_credit_score", "min_income",
            "max_utilization", "max_dti", "min_history_months", "employment", "tags"}

PRIORITIES = {
    "build_credit": "Build / rebuild credit",
    "cashback": "Cashback",
    "travel": "Travel rewards",
    "low_fee": "No / low annual fee",
    "low_interest": "Low interest",
    "debt_reduction": "Pay down existing debt",
    "rewards": "Points & perks",
}


def load_catalog(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path or config.CARD_CATALOG_PATH)
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cards = data["cards"] if isinstance(data, dict) else data
    rows = []
    for c in cards:
        missing = REQUIRED - set(c)
        if missing:
            raise ValueError(f"Card '{c.get('id', '?')}' missing fields: {sorted(missing)}")
        rows.append(c)
    return pd.DataFrame(rows)


def _coerce_list(val) -> list[str]:
    if isinstance(val, (list, tuple)):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str):
        return [s.strip() for s in val.split(",") if s.strip()]
    return []


def save_catalog(df: pd.DataFrame, path: str | Path | None = None) -> None:
    path = Path(path or config.CARD_CATALOG_PATH)
    missing_cols = REQUIRED - set(df.columns)
    if missing_cols:
        raise ValueError(f"Catalog is missing required columns: {sorted(missing_cols)}")
    recs = json.loads(df.to_json(orient="records"))
    cleaned = []
    for idx, c in enumerate(recs):
        cid = str(c.get("id") or "").strip()
        name = str(c.get("name") or "").strip()
        if not cid or not name:
            raise ValueError(f"Row {idx + 1}: 'id' and 'name' are required.")
        for col in ("category", "rewards"):
            if not str(c.get(col) or "").strip():
                raise ValueError(f"Card '{cid}' is missing '{col}'.")
        for col in ("annual_fee", "apr", "min_credit_score", "min_income", "max_utilization", "max_dti", "min_history_months"):
            if c.get(col) is None:
                raise ValueError(f"Card '{cid}' is missing numeric field '{col}'.")
            try:
                c[col] = float(c[col])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Card '{cid}' has invalid number for '{col}'.") from exc
        c["employment"] = _coerce_list(c.get("employment"))
        c["tags"] = _coerce_list(c.get("tags"))
        if not c["employment"]:
            raise ValueError(f"Card '{cid}' must list at least one employment type.")
        if "security_deposit" in c:
            c["security_deposit"] = bool(c["security_deposit"])
        cleaned.append(c)
    if not cleaned:
        raise ValueError("Catalog cannot be empty.")
    path.write_text(json.dumps(
        {"_note": "Indian credit-card catalog grounded in creditparakh/indian-credit-cards (annual fees, minimum salaried income, UPI support, and reward rates in INR); Bureau/DTI/utilization criteria are illustrative.",
         "cards": cleaned}, indent=2, ensure_ascii=False), encoding="utf-8")


def check_eligibility(card: dict, a: dict) -> list[str]:
    """Return unmet criteria (empty list => meets the catalog's illustrative criteria)."""
    unmet = []
    dti = debt_to_income(a.get("monthly_debt", 0), a.get("annual_income", 0))
    if a["credit_score"] < card["min_credit_score"]:
        unmet.append(f"credit score {a['credit_score']:.0f} < {card['min_credit_score']}")
    if a["annual_income"] < card["min_income"]:
        unmet.append(f"income {config.CURRENCY}{a['annual_income']:,.0f} < {config.CURRENCY}{card['min_income']:,.0f}")
    if a["credit_utilization"] > card["max_utilization"]:
        unmet.append(f"utilization {a['credit_utilization'] * 100:.0f}% > {card['max_utilization'] * 100:.0f}%")
    if dti is None or dti > card["max_dti"]:
        unmet.append("debt-to-income unknown" if dti is None else f"DTI {dti * 100:.0f}% > {card['max_dti'] * 100:.0f}%")
    if a["credit_history_months"] < card["min_history_months"]:
        unmet.append(f"history {a['credit_history_months']:.0f} mo < {card['min_history_months']} mo")
    if a["employment_type"] not in card["employment"]:
        unmet.append(f"employment '{a['employment_type']}' not listed")
    return unmet


def recommend(a: dict, priorities: list[str] | None = None, catalog: pd.DataFrame | None = None,
              readiness: float | None = None) -> pd.DataFrame:
    """Rank catalog cards: eligible ones first, then by priority match, readiness and cost."""
    cat = catalog if catalog is not None else load_catalog()
    priorities = priorities or []
    rows = []
    for c in cat.to_dict("records"):
        unmet = check_eligibility(c, a)
        match = len(set(priorities) & set(c["tags"]))
        # Fit score 0-100: eligibility dominates, then priorities, then cost (fee + APR).
        fit = (60 if not unmet else max(0, 40 - 12 * len(unmet))) + 25 * (match / max(len(priorities), 1)) \
            + 15 * (1 - min(c["annual_fee"], 12500) / 12500) * 0.5 + 15 * (1 - min(c["apr"], 0.45) / 0.45) * 0.5
        if readiness is not None and readiness < 50 and "build_credit" in c["tags"]:
            fit += 10
        rows.append({"id": c["id"], "name": c["name"], "category": c["category"], "annual_fee": c["annual_fee"],
                     "apr": c["apr"], "rewards": c["rewards"], "meets_criteria": not unmet,
                     "unmet_criteria": "; ".join(unmet), "priority_matches": match, "fit_score": round(min(fit, 100), 1)})
    return pd.DataFrame(rows).sort_values(["meets_criteria", "fit_score"], ascending=False).reset_index(drop=True)
