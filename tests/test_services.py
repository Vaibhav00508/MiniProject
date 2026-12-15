import pandas as pd
import pytest

from intellirecourse import services
from intellirecourse.data.adapters import is_home_loan_dataset, is_ltfs_dataset, is_prudential_dataset, is_sba_dataset
from intellirecourse.data.loader import clean
from intellirecourse.data.schema import SCHEMAS, get_schema
from intellirecourse.recourse.constraints import realistic_bounds
from intellirecourse.recourse.ranking import CRITERIA, RankWeights, rank
from intellirecourse.reports.report import list_saved_reports, save_report
from intellirecourse.storage import db


def test_six_services_and_honest_status():
    ids = [s.id for s in services.SERVICES]
    assert ids == ["personal_loan", "home_loan", "vehicle_loan", "business_loan", "credit_card", "insurance"]
    assert services.status(services.get("credit_card")) == "demo"
    for sid in ("personal_loan", "home_loan", "vehicle_loan", "business_loan", "insurance"):
        s = services.get(sid)
        assert s.data_kind == "real" and s.mode in SCHEMAS
        assert services.data_path(s.mode).exists()


def test_each_service_has_its_own_schema():
    modes = ("personal_loan", "home_loan", "vehicle_loan", "business_loan", "card", "insurance")
    names = {m: tuple(get_schema(m).names) for m in modes}
    assert len(set(names.values())) == 6
    assert "gender" not in names["home_loan"] and "married" not in names["home_loan"]


def _home_raw(n=60):
    return pd.DataFrame([{"Loan_ID": f"LP{i}", "Gender": "Male", "Married": "Yes", "Dependents": "3+" if i % 4 == 0 else "1",
                          "Education": "Graduate" if i % 2 else "Not Graduate", "Self_Employed": "No",
                          "ApplicantIncome": 3000 + i * 10, "CoapplicantIncome": 0, "LoanAmount": 120, "Loan_Amount_Term": 360,
                          "Credit_History": i % 3 != 0, "Property_Area": "Urban", "Loan_Status": "Y" if i % 2 else "N"}
                         for i in range(n)])


def test_home_loan_adapter():
    raw = _home_raw()
    raw["Credit_History"] = raw["Credit_History"].astype(float)
    assert is_home_loan_dataset(raw)
    df, rep = clean(raw, get_schema("home_loan"))
    assert df["loan_amount"].iloc[0] == 120000
    assert df["dependents"].max() == 3
    assert set(df["credit_history"]) == {"meets_guidelines", "does_not_meet"}
    assert set(df["approved"]) == {0, 1}


def test_sba_adapter_excludes_outcome_columns():
    raw = pd.DataFrame([{"NAICS": 445110 if i % 2 else 0, "NewExist": 1.0, "NoEmp": 4 + i, "CreateJob": 0, "RetainedJob": 2,
                         "UrbanRural": 1, "GrAppv": 50000, "Term": 84, "RevLineCr": "T", "LowDoc": "N",
                         "MIS_Status": "P I F" if i % 2 else "CHGOFF", "ChgOffPrinGr": 999, "Default": 1}
                        for i in range(60)])
    assert is_sba_dataset(raw)
    df, _ = clean(raw, get_schema("business_loan"))
    assert "ChgOffPrinGr" not in df and "default" not in df.columns.str.lower().tolist()[:-1]
    assert set(df["industry"]) == {"retail_trade", "unknown"}
    assert set(df["approved"]) == {0, 1}


def test_credit_history_only_improves():
    f = get_schema("home_loan").get("credit_history")
    assert realistic_bounds(f, "does_not_meet", {}) == ["does_not_meet", "meets_guidelines"]
    assert realistic_bounds(f, "meets_guidelines", {}) == ["meets_guidelines"]
    assert not get_schema("business_loan").get("loan_term_months").actionable


def test_rank_weights_normalise_and_validate():
    w = RankWeights.from_dict({"cost": 30, "improvement": 20, "changes": 20, "magnitude": 10, "robustness": 20})
    assert sum(w.as_percent().values()) == pytest.approx(100)
    assert RankWeights.from_dict({}).normalized() == RankWeights()  # all-zero -> defaults
    with pytest.raises(ValueError):
        RankWeights(cost=-0.1)
    with pytest.raises(ValueError):
        RankWeights(cost=float("nan"))
    for s in services.SERVICES:
        assert set(s.weights) == set(CRITERIA) and all(v >= 0 for v in s.weights.values())


def test_improvement_weight_orders_by_probability(bundles, rejected):
    from intellirecourse.recourse.counterfactuals import generate_counterfactuals

    b, a = bundles["card"], rejected["card"]
    cfs = generate_counterfactuals(b, a, k=6, method="genetic")["counterfactuals"]
    if len(cfs) < 2:
        pytest.skip("not enough counterfactuals")
    r = rank(b, a, cfs, RankWeights.from_dict({"improvement": 1}))
    assert r["probability"].is_monotonic_decreasing
    before = sorted(cfs["probability"].round(8))
    assert sorted(r["probability"].round(8)) == before  # ranking never changes probabilities


def test_report_save_and_list(tmp_path):
    paths = save_report("# Report\n\nhello", "home_loan", "Applicant A", directory=tmp_path)
    assert paths["html"].exists() and paths["markdown"].exists()
    listed = list_saved_reports(tmp_path)
    assert listed[0]["name"] == paths["html"].name and listed[0]["mode"] == "home_loan"


def test_history_with_best_option(tmp_path):
    p = tmp_path / "h.db"
    db.save_assessment("home_loan", {"x": 1}, {"probability": 0.4, "approved": False}, {"probability_pct": 61.0, "actions": ["a"]},
                       "t", path=p)
    h = db.list_assessments(path=p, include_best_option=True)
    assert "best_option_json" in h.columns and db.count_assessments(path=p) == 1


def test_llm_advice_on_fixed_factors_is_rejected():
    from intellirecourse.llm.grounding import validate_output
    from intellirecourse.llm.ollama_client import build_facts

    facts = build_facts("home_loan", {"approved": False, "probability": 0.083})
    assert "Education" in facts["fixed_factors"] and "Property area" in facts["fixed_factors"]
    bad = "The model estimates 8.3%. Improve your education and consider a different property area."
    assert not validate_output(bad, facts)["valid"]
    assert validate_output("The model estimates 8.3%. Your education helps; credit history lowers the estimate.", facts)["valid"]


def _ltfs_raw(n=80):
    return pd.DataFrame([{"UniqueID": i, "disbursed_amount": 50000 + i * 100, "asset_cost": 70000, "ltv": 70.0, "branch_id": 1,
                          "Date.of.Birth": "01-01-84", "Employment.Type": "Self employed" if i % 2 else "Salaried",
                          "DisbursalDate": "03-08-18", "PERFORM_CNS.SCORE": 0 if i % 3 else 700,
                          "PRI.ACTIVE.ACCTS": 1, "SEC.ACTIVE.ACCTS": 1, "PRI.OVERDUE.ACCTS": i % 2, "SEC.OVERDUE.ACCTS": 0,
                          "PRI.CURRENT.BALANCE": -50, "SEC.CURRENT.BALANCE": 0, "PRIMARY.INSTAL.AMT": 1000, "SEC.INSTAL.AMT": 0,
                          "NEW.ACCTS.IN.LAST.SIX.MONTHS": 0, "DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS": 0,
                          "AVERAGE.ACCT.AGE": "1yrs 11mon", "CREDIT.HISTORY.LENGTH": "2yrs 3mon", "NO.OF_INQUIRIES": 0,
                          "loan_default": i % 4 == 0} for i in range(n)])


def test_vehicle_loan_adapter():
    raw = _ltfs_raw()
    assert is_ltfs_dataset(raw)
    df, _ = clean(raw, get_schema("vehicle_loan"))
    assert df["age"].iloc[0] == 35                      # born 1984, disbursed 2018 (two-digit year handled)
    assert df["credit_history_months"].iloc[0] == 27 and df["avg_account_age_months"].iloc[0] == 23
    assert (df["outstanding_balance"] >= 0).all()       # negative balances clipped
    assert set(df["employment_type"]) == {"salaried", "self_employed"}
    assert df["approved"].mean() == pytest.approx(0.75)  # 1 - loan_default
    assert "branch_id" not in df.columns and "ltv" not in df.columns


def test_insurance_adapter():
    rows = []
    for i in range(96):
        r = {"Id": i, "Ins_Age": i / 48, "Ht": 0.7, "Wt": 0.3, "BMI": 0.3 + i / 500, "Product_Info_4": 0.2, "Employment_Info_1": 0.05,
             "Family_Hist_4": None, "Medical_History_4": 1 + i % 2, "Medical_History_13": 3, "Medical_History_23": 1 + 2 * (i % 2),
             "Medical_History_39": 3, "InsuredInfo_6": 1, "Response": 1 + i % 8}
        r.update({f"Medical_Keyword_{k}": int(k <= i % 3) for k in range(1, 49)})
        rows.append(r)
    raw = pd.DataFrame(rows)
    assert is_prudential_dataset(raw)
    df, _ = clean(raw, get_schema("insurance"))
    assert df["approved"].mean() == pytest.approx(0.25)  # Response 7 and 8 of 1..8
    assert df["medical_keywords"].max() == 2 and df["medical_keyword_3"].eq("no").all()
    assert "insuredinfo_6" not in df.columns and "InsuredInfo_6" not in df.columns
    assert set(df["medical_history_23"]) <= {"1", "2", "3"}
    s = get_schema("insurance")
    assert s.actionable == ["bmi_norm"]  # only BMI is suggested; medical answers are fixed


def test_vehicle_loan_uses_trained_balanced_threshold():
    from intellirecourse.models.predict import decision_threshold, load_bundle, predict
    b = load_bundle("vehicle_loan")
    t = decision_threshold(b)
    assert 0.5 < t < 0.95 and b["threshold"] == pytest.approx(t)
    applicant = b["train_sample"].iloc[0].to_dict()
    p = predict("vehicle_loan", applicant, b)
    assert p.threshold == pytest.approx(t) and p.approved == (p.probability >= t)
    assert decision_threshold(load_bundle("home_loan")) == 0.5
