"""Credit-card specific action plan built from transparent rules and the computed metrics."""
from __future__ import annotations

from .. import config
from .metrics import debt_to_income, estimate_limit, paydown_to_target, readiness_score


def card_action_plan(a: dict, bundle: dict | None = None, total_balance: float | None = None,
                     total_limit: float | None = None) -> list[dict]:
    """Prioritized, card-specific actions. Each item states the metric it is based on."""
    plan = []
    cur = config.CURRENCY
    on_time = float(a["on_time_payment_rate"])
    util = float(a["credit_utilization"])
    dti = debt_to_income(a["monthly_debt"], a["annual_income"])
    inq = int(a["recent_inquiries_6m"])
    lim = estimate_limit(a, bundle)

    if on_time < 0.98 or a.get("delinquencies_2y", 0) > 0:
        plan.append({"priority": 1, "area": "Payment history",
                     "action": "Set up autopay for at least the minimum due on every account and pay all bills on time.",
                     "basis": f"On-time rate {on_time * 100:.1f}%; delinquencies (2y): {int(a.get('delinquencies_2y', 0))}.",
                     "target": "100% on-time going forward"})
    if util >= 0.30:
        detail = ""
        if total_balance and total_limit:
            amt = paydown_to_target(total_balance, total_limit, 0.30)
            detail = f" Pay down about {cur}{amt:,.0f} to reach 30%."
        plan.append({"priority": 1 if util >= 0.5 else 2, "area": "Utilization",
                     "action": "Reduce revolving balances; pay before the statement date." + detail,
                     "basis": f"Utilization {util * 100:.0f}% (target below 30%, ideally below 10%).",
                     "target": "< 30%"})
    if dti is not None and dti > 0.36:
        plan.append({"priority": 2, "area": "Debt",
                     "action": "Lower monthly debt payments (pay off small balances first, avoid new instalment loans).",
                     "basis": f"Debt-to-income {dti * 100:.0f}% (healthy range is at or below 36%).",
                     "target": "DTI <= 36%"})
    if dti is None or float(a["annual_income"]) < 180000:
        plan.append({"priority": 2, "area": "Income",
                     "action": "Document stable, verifiable income (payslips, tax returns) or add eligible household income.",
                     "basis": "Income is low or missing.", "target": "Verifiable income"})
    if inq >= 2:
        plan.append({"priority": 2, "area": "Applications",
                     "action": "Avoid new credit applications for at least 6 months; compare offers with pre-qualification (soft checks) first.",
                     "basis": f"{inq} applications in the last 6 months.", "target": "0-1 per 6 months"})
    if lim["requested"] > lim["estimate"] * 1.1:
        plan.append({"priority": 2, "area": "Requested limit",
                     "action": f"Request a limit close to {cur}{lim['estimate']:,.0f} instead of {cur}{lim['requested']:,.0f}; ask for an increase after 6-12 months of good use.",
                     "basis": f"Requested limit is {lim['status']} ({lim['baseline']['method'] if not lim['model'] else lim['model']['method']}).",
                     "target": f"<= {cur}{lim['estimate']:,.0f}"})
    if float(a["credit_history_months"]) < 24:
        plan.append({"priority": 3, "area": "Credit history",
                     "action": "Keep your oldest account open and active with small, fully-paid purchases; consider a secured starter card.",
                     "basis": f"Credit history {int(a['credit_history_months'])} months.", "target": "24+ months"})
    if not plan:
        plan.append({"priority": 3, "area": "Maintain", "action": "Keep current habits: on-time payments, low utilization, few applications.",
                     "basis": f"Readiness {readiness_score(a)['score']}/100.", "target": "Maintain"})
    return sorted(plan, key=lambda x: x["priority"])
