import pandas as pd

from intellirecourse.data.adapters import INR_SCALE, is_loan_approval_dataset
from intellirecourse.data.loader import clean
from intellirecourse.data.schema import get_schema


def _raw(n=60):
    rows = []
    for i in range(n):
        rows.append({"loan_id": i, " no_of_dependents": i % 6, " education": " Graduate" if i % 2 else " Not Graduate",
                     " self_employed": " Yes" if i % 3 else " No", " income_annum": 5_000_000 + i * 10_000,
                     " loan_amount": 12_000_000, " loan_term": 10, " cibil_score": 300 + i * 10,
                     " residential_assets_value": -100000, " commercial_assets_value": 1_000_000,
                     " luxury_assets_value": 2_000_000, " bank_asset_value": 3_000_000,
                     " loan_status": " Approved" if i % 2 else " Rejected"})
    return pd.DataFrame(rows)


def test_loan_approval_dataset_is_mapped_to_schema():
    raw = _raw()
    assert is_loan_approval_dataset(raw)
    df, rep = clean(raw, get_schema("loan"))
    assert len(df) == 60 and set(df["approved"]) == {0, 1}
    assert df["credit_score"].between(300, 850).all()
    assert df["loan_term_months"].iloc[0] == 120
    assert df["annual_income"].iloc[0] == 5_000_000 / INR_SCALE
    assert df["collateral_value"].iloc[0] == 3_000_000 / INR_SCALE  # negative asset clipped to 0
    assert set(df["employment_type"]) == {"salaried", "self_employed"}
    assert not rep.is_synthetic and any("Recognised" in w for w in rep.warnings)
