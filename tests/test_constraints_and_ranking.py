import pandas as pd

from intellirecourse import config
from intellirecourse.data.schema import get_schema
from intellirecourse.recourse.actions import checklist, compare
from intellirecourse.recourse.constraints import changed_features, check, permitted_ranges, realistic_bounds
from intellirecourse.recourse.counterfactuals import generate_counterfactuals
from intellirecourse.recourse.ranking import RankWeights, option_cost, rank

LOAN = get_schema("loan")
CARD = get_schema("card")


def test_immutable_features_frozen():
    a = LOAN.defaults()
    assert realistic_bounds(LOAN.get("age"), a["age"], a) is None
    assert "age" not in permitted_ranges(LOAN, a)
    res = check(LOAN, a, {**a, "age": 25, "education": "master"})
    assert not res.feasible
    assert res.repaired["age"] == a["age"] and res.repaired["education"] == a["education"]


def test_directional_constraints():
    a = CARD.defaults()
    res = check(CARD, a, {**a, "credit_utilization": a["credit_utilization"] + 0.2, "credit_history_months": 10})
    assert not res.feasible
    assert any("only decrease" in v for v in res.violations)
    assert any("only increase" in v for v in res.violations)
    assert res.repaired["credit_utilization"] == a["credit_utilization"]
    assert res.repaired["credit_history_months"] == a["credit_history_months"]


def test_realistic_ranges():
    a = LOAN.defaults()
    lo, hi = realistic_bounds(LOAN.get("annual_income"), a["annual_income"], a)
    assert lo == a["annual_income"] and hi == a["annual_income"] * 1.3
    lo, hi = realistic_bounds(LOAN.get("credit_score"), 800, a)
    assert hi == 900  # clipped to schema max
    res = check(LOAN, a, {**a, "annual_income": a["annual_income"] * 3})
    assert not res.feasible and res.repaired["annual_income"] == a["annual_income"] * 1.3


def test_valid_change_is_feasible():
    a = LOAN.defaults()
    cf = {**a, "monthly_debt": a["monthly_debt"] * 0.5, "credit_score": a["credit_score"] + 40}
    res = check(LOAN, a, cf)
    assert res.feasible, res.violations
    assert set(changed_features(LOAN, a, cf)) == {"monthly_debt", "credit_score"}


def test_employment_cannot_target_unemployed():
    a = LOAN.defaults()
    assert "unemployed" not in realistic_bounds(LOAN.get("employment_type"), "salaried", a)


def test_counterfactuals_are_feasible_and_approved(bundles, rejected):
    for mode, b in bundles.items():
        schema = get_schema(mode)
        a = rejected[mode]
        res = generate_counterfactuals(b, a, k=4)
        cfs = res["counterfactuals"]
        assert not cfs.empty, res["errors"]
        assert (cfs["probability"] >= config.APPROVAL_THRESHOLD).all()
        for _, row in cfs.iterrows():
            cf = {f: row[f] for f in schema.names}
            assert check(schema, a, cf, repair=False).feasible
            for f in schema.immutable:
                assert cf[f] == a[f]


def test_option_cost_orders_by_effort():
    a = LOAN.defaults()
    small = {**a, "credit_inquiries_6m": 0}
    big = {**a, "annual_income": a["annual_income"] * 1.3, "credit_score": a["credit_score"] + 100}
    assert option_cost(LOAN, a, small)[0] < option_cost(LOAN, a, big)[0]


def test_rank_ordering_and_columns(bundles, rejected):
    b, a = bundles["card"], rejected["card"]
    cfs = generate_counterfactuals(b, a, k=4)["counterfactuals"]
    ranked = rank(b, a, cfs, RankWeights())
    assert list(ranked["rank"]) == list(range(1, len(ranked) + 1))
    assert ranked["score"].is_monotonic_increasing
    assert ranked["robustness"].between(0, 1).all()
    assert {"cost", "n_changes", "magnitude", "robustness"} <= set(ranked.columns)


def test_rank_weights_change_order(bundles, rejected):
    b, a = bundles["loan"], rejected["loan"]
    cfs = generate_counterfactuals(b, a, k=5)["counterfactuals"]
    by_changes = rank(b, a, cfs, RankWeights(cost=0, changes=1, magnitude=0, robustness=0))
    assert by_changes["n_changes"].is_monotonic_increasing


def test_rank_empty():
    assert rank({"mode": "loan"}, LOAN.defaults(), pd.DataFrame()).empty


def test_compare_and_checklist():
    a = CARD.defaults()
    cf = {**a, "credit_utilization": 0.2, "recent_inquiries_6m": 0}
    cmp = compare(CARD, a, cf)
    assert cmp["changed"].sum() == 2
    items = checklist(CARD, a, cf)
    assert len(items) == 2 and all(i["action"].startswith("Reduce") for i in items)


def test_counterfactuals_respect_features_to_vary(bundles, rejected):
    b, a = bundles["loan"], rejected["loan"]
    vary = ["credit_score", "monthly_debt"]
    res = generate_counterfactuals(b, a, k=3, features_to_vary=vary)
    cfs = res["counterfactuals"]
    if not cfs.empty:
        for _, row in cfs.iterrows():
            cf = {f: row[f] for f in LOAN.names}
            assert set(changed_features(LOAN, a, cf)) <= set(vary)


def test_before_after_chart_handles_zero_baseline():
    from intellirecourse.ui_charts import before_after

    a = {**LOAN.defaults(), "collateral_value": 0.0}
    cf = {**a, "collateral_value": 500000.0}
    cmp = compare(LOAN, a, cf)
    fig = before_after(cmp, a, cf, LOAN)
    assert len(fig.data) == 1
    assert 0 < fig.data[0].x[0] <= 100
