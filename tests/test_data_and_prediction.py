import numpy as np
import pandas as pd
import pytest

from intellirecourse.data.loader import DataValidationError, clean, validate_applicant
from intellirecourse.data.schema import get_schema
from intellirecourse.data.synthetic import generate
from intellirecourse.models.predict import predict, predict_proba


@pytest.mark.parametrize("mode", ["loan", "card"])
def test_synthetic_is_labeled_and_valid(mode):
    df = generate(mode, n=300)
    assert (df["data_source"] == "synthetic").all()
    cleaned, rep = clean(df, get_schema(mode))
    assert rep.is_synthetic
    assert set(cleaned["approved"].unique()) == {0, 1}


def test_clean_handles_missing_and_bad_values():
    schema = get_schema("loan")
    df = generate("loan", n=200)
    df.loc[:10, "annual_income"] = np.nan
    df.loc[11:15, "credit_score"] = 5000  # out of range
    df.loc[16:20, "education"] = "unknown_value"
    df["approved"] = df["approved"].map({1: "Yes", 0: "No"})
    out, rep = clean(df.drop(columns=["collateral_value"]), schema)
    assert out["annual_income"].notna().all()
    assert out["credit_score"].max() <= 900
    assert set(out["education"]) <= set(schema.get("education").categories)
    assert "collateral_value" in rep.missing_columns
    assert rep.missing_filled["annual_income"] == 11


def test_clean_rejects_bad_dataset():
    schema = get_schema("loan")
    with pytest.raises(DataValidationError):
        clean(pd.DataFrame({"age": [30, 40]}), schema)
    df = generate("loan", n=100)
    df["approved"] = 1
    with pytest.raises(DataValidationError):
        clean(df, schema)


def test_validate_applicant_reports_issues():
    schema = get_schema("card")
    X, issues = validate_applicant({"age": "abc", "credit_score": 9999, "employment_type": "astronaut"}, schema)
    assert X.loc[0, "credit_score"] == 900
    assert X.loc[0, "employment_type"] == schema.get("employment_type").default
    assert len(issues) >= 3


@pytest.mark.parametrize("mode", ["loan", "card"])
def test_model_quality_and_prediction(bundles, mode):
    b = bundles[mode]
    best = b["metrics"][b["model_name"]]
    assert best["roc_auc"] > 0.75
    p = predict(mode, get_schema(mode).defaults(), b)
    assert 0.0 <= p.probability <= 1.0
    assert p.approved == (p.probability >= p.threshold)
    assert p.is_synthetic


def test_prediction_monotone_in_credit_score(bundles):
    b = bundles["card"]
    base = get_schema("card").defaults()
    lo = predict_proba(b, pd.DataFrame([{**base, "credit_score": 520}]))[0]
    hi = predict_proba(b, pd.DataFrame([{**base, "credit_score": 800}]))[0]
    assert hi > lo


def test_shap_local_and_global(bundles):
    from intellirecourse.explain.shap_explainer import ShapExplainer

    for mode, b in bundles.items():
        ex = ShapExplainer(b)
        loc = ex.local(b["train_sample"].iloc[[0]])
        assert loc["available"]
        assert set(loc["contributions"]["feature"]) == set(get_schema(mode).names)
        gi = ex.global_importance(n=100)
        assert len(gi) == len(get_schema(mode).names)
        assert (gi["mean_abs_shap"] >= 0).all()


def test_card_train_skips_insufficient_approved_limits():
    from intellirecourse.models.train import train_mode

    schema = get_schema("card")
    df, rep = clean(generate("card", n=300, seed=9), schema)
    df.loc[df["approved"] == 1, "approved_limit"] = np.nan
    b = train_mode("card", df=df, report=rep, save=False)
    assert b["limit_model"] is None
