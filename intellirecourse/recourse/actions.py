"""Before/after comparison and human-readable action checklists."""
from __future__ import annotations

import pandas as pd

from .. import config
from ..data.schema import Feature, Schema
from .constraints import changed_features

# Transparent, rough effort horizons (months) per unit of change. Labeled as estimates in the UI.
TIME_HINTS = {
    "credit_score": lambda d: max(1, round(abs(d) / 10)),          # ~10 pts/month with good habits
    "employment_years": lambda d: round(abs(d) * 12),
    "credit_history_months": lambda d: round(abs(d)),
    "credit_inquiries_6m": lambda d: 6,
    "recent_inquiries_6m": lambda d: 6,
    "on_time_payment_rate": lambda d: max(3, round(abs(d) * 150)),
    "credit_utilization": lambda d: max(1, round(abs(d) * 10)),
    "overdue_accounts": lambda d: 3,
}

TIPS = {
    "annual_income": "Document additional verifiable income (raise, second job, co-applicant income where allowed).",
    "monthly_debt": "Pay down or consolidate existing debts; avoid new instalment purchases.",
    "savings": "Build an emergency fund / down-payment reserve and keep it in a documented account.",
    "credit_score": "Pay every bill on time, keep balances low, and dispute any reporting errors.",
    "credit_inquiries_6m": "Avoid applying for new credit until older inquiries age out.",
    "recent_inquiries_6m": "Avoid unnecessary card applications; each hard inquiry lowers your profile temporarily.",
    "loan_amount": "Request a smaller amount or increase your down payment.",
    "loan_term_months": "Adjust the loan term to change the monthly instalment.",
    "collateral_value": "Offer additional collateral or a secured loan option.",
    "employment_years": "Stay with your current employer to build employment stability.",
    "employment_type": "A stable, verifiable employment type improves your profile.",
    "credit_utilization": "Pay revolving balances down (target below 30%, ideally below 10%).",
    "on_time_payment_rate": "Set up autopay for at least the minimum payment on every account.",
    "credit_history_months": "Keep your oldest accounts open; history length grows with time.",
    "requested_limit": "Request a lower starting limit; you can ask for an increase after 6-12 months of good use.",
    "applicant_income": "Document additional verifiable monthly income.",
    "overdue_accounts": "Clear overdue loans and get the lender to report them as settled.",
    "outstanding_balance": "Pay down existing loan balances before applying.",
    "asset_cost": "Consider a lower-priced vehicle or model.",
    "bmi_norm": "Discuss a weight-management plan with a doctor; underwriting reflects current health measurements.",
    "bmi": "Discuss a balanced nutrition and fitness plan with a doctor; insurers evaluate verified BMI.",
    "annual_turnover": "Grow documented GST-billed revenue and business cash flows across filing cycles.",
    "gst_registered": "Register for GST and file returns regularly to improve formal MSME credit assessment.",
    "udyam_registered": "Complete free MSME Udyam registration to unlock priority-sector MSME lending schemes.",
    "sum_insured": "Select a lower starting cover (or step up sum insured on future policy renewals).",
    "annual_health_checkup": "Complete an insurer-approved preventive health check-up to verify health parameters.",
    "coapplicant_income": "Add a co-applicant with verifiable income, or include their additional income.",
    "credit_history": "Clear overdue accounts and keep every payment on time until your history meets lender guidelines.",
    "loan_term_years": "Adjust the loan term to change the instalment size.",
    "revolving_credit": "Consider whether a revolving line of credit or a term loan suits the business better.",
    "low_doc": "Check whether the LowDoc application route is appropriate for the loan size.",
}


def fmt_value(f: Feature, v) -> str:
    if f.kind == "categorical":
        return str(v).replace("_", " ")
    v = float(v)
    if f.unit == "currency":
        return f"{f.currency or config.CURRENCY}{v:,.0f}"
    if f.unit == "ratio":
        return f"{v * 100:.1f}%"
    if f.unit == "scale":
        return f"{v:.3f}"
    if f.integer:
        return f"{int(round(v))}" + (f" {f.unit}" if f.unit else "")
    return f"{v:,.1f}" + (f" {f.unit}" if f.unit else "")


def compare(schema: Schema, original: dict, cf: dict) -> pd.DataFrame:
    rows = []
    for f in schema.features:
        o, c = original[f.name], cf[f.name]
        changed = f.name in changed_features(schema, original, cf)
        delta = "" if f.kind == "categorical" or not changed else float(c) - float(o)
        rows.append({"feature": f.name, "label": f.label, "before": fmt_value(f, o), "after": fmt_value(f, c),
                     "changed": changed, "delta": delta, "actionable": f.actionable and f.direction != "none"})
    return pd.DataFrame(rows)


_KEEP_ACRONYMS = {"CIBIL", "CMR", "GST", "EMI", "EMIs", "BMI", "UPI", "INR", "MSME", "OD", "CC"}


def lower_label(label: str) -> str:
    """Lowercase a feature label for mid-sentence prose while preserving financial acronyms."""
    return " ".join(w if w.strip("()/,") in _KEEP_ACRONYMS else w.lower() for w in label.split())


def checklist(schema: Schema, original: dict, cf: dict) -> list[dict]:
    items = []
    for name in changed_features(schema, original, cf):
        f = schema.get(name)
        o, c = original[name], cf[name]
        lab = lower_label(f.label)
        if f.kind == "categorical":
            action = f"Change {lab} from {fmt_value(f, o)} to {fmt_value(f, c)}"
            months = None
        else:
            d = float(c) - float(o)
            verb = "Increase" if d > 0 else "Reduce"
            action = f"{verb} {lab} from {fmt_value(f, o)} to {fmt_value(f, c)}"
            months = TIME_HINTS[name](d) if name in TIME_HINTS else None
        items.append({"feature": name, "action": action, "tip": TIPS.get(name, ""),
                      "est_months": months, "done": False})
    return items
