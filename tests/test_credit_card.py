import json

import pytest

from intellirecourse.credit.card_recourse import card_action_plan
from intellirecourse.credit.catalog import check_eligibility, load_catalog, recommend
from intellirecourse.credit.metrics import (baseline_limit, debt_to_income, dti_band, estimate_limit, paydown_to_target,
                                            readiness_score, utilization, utilization_band)
from intellirecourse.data.schema import get_schema

CARD = get_schema("card")


def test_dti_and_utilization():
    assert debt_to_income(1000, 60000) == pytest.approx(0.2)
    assert debt_to_income(500, 0) is None
    assert debt_to_income("x", 100) is None
    assert utilization(300, 1000) == pytest.approx(0.3)
    assert utilization(100, 0) is None
    assert dti_band(0.15) == "excellent" and dti_band(0.5) == "high" and dti_band(None) == "unknown"
    assert utilization_band(0.05) == "excellent" and utilization_band(0.6) == "high"
    assert paydown_to_target(5000, 10000, 0.3) == 2000
    assert paydown_to_target(1000, 10000, 0.3) == 0


def test_readiness_score_bounds_and_monotonicity():
    good = {**CARD.defaults(), "on_time_payment_rate": 1.0, "credit_utilization": 0.05, "credit_score": 820,
            "credit_history_months": 200, "recent_inquiries_6m": 0, "delinquencies_2y": 0, "monthly_debt": 200}
    bad = {**good, "on_time_payment_rate": 0.8, "credit_utilization": 0.95, "credit_score": 450,
           "credit_history_months": 2, "recent_inquiries_6m": 8, "delinquencies_2y": 3, "monthly_debt": 4000}
    g, b = readiness_score(good), readiness_score(bad)
    assert 0 <= b["score"] < g["score"] <= 100
    assert g["grade"] == "Strong" and b["grade"] == "Not ready"
    assert g["factors"]["weight"].sum() == 100
    assert (g["factors"]["points"] <= g["factors"]["weight"]).all()


def test_baseline_limit_transparent_and_monotone():
    a = CARD.defaults()
    lo = baseline_limit({**a, "credit_score": 560})
    hi = baseline_limit({**a, "credit_score": 780})
    assert hi["limit"] > lo["limit"]
    s = hi["steps"]
    assert s["raw"] == pytest.approx(s["annual_income"] * s["score_multiplier"] * s["dti_adjustment"] * s["utilization_adjustment"], rel=1e-3)
    assert baseline_limit({**a, "annual_income": 0})["limit"] == 15000


def test_estimate_limit_uses_model_when_available(bundles):
    a = CARD.defaults()
    no_model = estimate_limit(a, None)
    assert no_model["model"] is None and no_model["estimate"] == no_model["baseline"]["limit"]
    with_model = estimate_limit(a, bundles["card"])
    assert with_model["model"] is not None
    assert with_model["model"]["low"] <= with_model["model"]["limit"] <= with_model["model"]["high"]
    over = estimate_limit({**a, "requested_limit": 800000}, None)
    assert over["status"] == "well above estimate" and over["gap"] > 0


def test_catalog_eligibility_and_recommend(tmp_path):
    cat = load_catalog()
    assert {"secured_starter", "premium_rewards"} <= set(cat["id"])
    weak = {**CARD.defaults(), "credit_score": 520, "annual_income": 180000, "monthly_debt": 4000,
            "credit_utilization": 0.8, "credit_history_months": 3, "employment_type": "student"}
    prem = cat[cat["id"] == "premium_rewards"].iloc[0].to_dict()
    assert len(check_eligibility(prem, weak)) >= 3
    recs = recommend(weak, ["build_credit"], cat, readiness=30)
    assert recs.iloc[0]["meets_criteria"] and recs.iloc[0]["id"] == "secured_starter"
    # Eligible cards always ranked before ineligible ones.
    flags = recs["meets_criteria"].tolist()
    assert flags == sorted(flags, reverse=True)


def test_catalog_validation(tmp_path):
    from intellirecourse.credit.catalog import save_catalog

    p = tmp_path / "cat.json"
    p.write_text(json.dumps({"cards": [{"id": "x", "name": "X"}]}))
    with pytest.raises(ValueError):
        load_catalog(p)

    cat = load_catalog()
    out_p = tmp_path / "saved.json"
    save_catalog(cat, out_p)
    reloaded = load_catalog(out_p)
    assert len(reloaded) == len(cat)

    bad = cat.copy()
    bad.loc[0, "name"] = ""
    with pytest.raises(ValueError):
        save_catalog(bad, out_p)


def test_card_action_plan_targets_weaknesses():
    a = {**CARD.defaults(), "on_time_payment_rate": 0.9, "credit_utilization": 0.7, "recent_inquiries_6m": 4,
         "requested_limit": 750000, "monthly_debt": 25000, "annual_income": 600000}
    areas = {i["area"] for i in card_action_plan(a, None, total_balance=7000, total_limit=10000)}
    assert {"Payment history", "Utilization", "Applications", "Requested limit", "Debt"} <= areas
    plan = card_action_plan(a, None, 7000, 10000)
    util_item = next(i for i in plan if i["area"] == "Utilization")
    assert "4,000" in util_item["action"]  # 7000 - 0.3*10000
