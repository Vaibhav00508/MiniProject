"""Adapters that map well-known public datasets onto the IntelliRecourse schemas.

Currently supported (see data/real/ and README):

* **Loan Approval Prediction dataset** (4,269 real Indian applications; ``cibil_score``,
  ``income_annum``, ``loan_amount``, assets in native INR). Public copy:
  https://github.com/cavinlobo/Loan-Approval-Prediction (originally Kaggle).
* **Dream Housing Finance dataset** (614 Indian home-loan applications). Monthly
  income (x10) and loan amount (x10,000) are scaled uniformly onto modern INR scales
  (₹5L-₹1Cr) while keeping every income-to-loan ratio unchanged.
* **LTFS Two-Wheeler Loan dataset** (60,000-row sample of L&T Financial Services
  India loans in INR and bureau scores 300-900).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

INR_SCALE = 1.0  # native Indian Rupees (INR) across the whole application
HOME_LOAN_INR_SCALE = 10.0  # scales historical Dream Housing Finance INR to modern ₹5L-₹1Cr scale

LOAN_APPROVAL_COLUMNS = {"cibil_score", "income_annum", "loan_amount", "loan_term", "loan_status", "bank_asset_value"}


def _norm_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    return df


def is_loan_approval_dataset(df: pd.DataFrame) -> bool:
    cols = {str(c).strip().lower().replace(" ", "_") for c in df.columns}
    return LOAN_APPROVAL_COLUMNS.issubset(cols)


def convert_loan_approval_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    """Map the Loan Approval Prediction dataset to the loan schema."""
    df = _norm_cols(raw)
    s = lambda c: df[c].astype(str).str.strip().str.lower()  # noqa: E731
    num = lambda c: pd.to_numeric(df[c], errors="coerce")  # noqa: E731

    out = pd.DataFrame(index=df.index)
    out["dependents"] = num("no_of_dependents")
    out["education"] = np.where(s("education") == "graduate", "bachelor", "high_school")
    out["employment_type"] = np.where(s("self_employed") == "yes", "self_employed", "salaried")
    out["annual_income"] = num("income_annum") / INR_SCALE
    out["loan_amount"] = num("loan_amount") / INR_SCALE
    out["loan_term_months"] = num("loan_term") * 12  # dataset term is in years
    out["credit_score"] = num("cibil_score")
    out["savings"] = num("bank_asset_value").clip(lower=0) / INR_SCALE
    assets = [c for c in ("residential_assets_value", "commercial_assets_value", "luxury_assets_value") if c in df]
    out["collateral_value"] = sum(num(c).clip(lower=0) for c in assets) / INR_SCALE
    out["approved"] = s("loan_status").map({"approved": 1, "rejected": 0})
    out["data_source"] = "loan_approval_prediction_dataset"
    return out.reset_index(drop=True)


def convert_loan_approval_to_personal(raw: pd.DataFrame) -> pd.DataFrame:
    """Loan Approval Prediction dataset -> personal_loan schema, keeping native INR units and the CIBIL scale."""
    df = _norm_cols(raw)
    s = lambda c: df[c].astype(str).str.strip().str.lower()  # noqa: E731
    num = lambda c: pd.to_numeric(df[c], errors="coerce")  # noqa: E731
    out = pd.DataFrame(index=df.index)
    out["dependents"] = num("no_of_dependents")
    out["education"] = np.where(s("education") == "graduate", "graduate", "not_graduate")
    out["employment_type"] = np.where(s("self_employed") == "yes", "self_employed", "salaried")
    out["annual_income"] = num("income_annum")
    out["credit_score"] = num("cibil_score")
    out["savings"] = num("bank_asset_value").clip(lower=0)
    assets = [c for c in ("residential_assets_value", "commercial_assets_value", "luxury_assets_value") if c in df]
    out["assets_value"] = sum(num(c).clip(lower=0) for c in assets)
    out["loan_amount"] = num("loan_amount")
    out["loan_term_years"] = num("loan_term")
    out["approved"] = s("loan_status").map({"approved": 1, "rejected": 0})
    out["data_source"] = "loan_approval_prediction_dataset"
    return out.reset_index(drop=True)


HOME_LOAN_COLUMNS = {"loan_status", "credit_history", "applicantincome", "coapplicantincome", "loanamount", "property_area"}


def is_home_loan_dataset(df: pd.DataFrame) -> bool:
    cols = {str(c).strip().lower().replace(" ", "_") for c in df.columns}
    return HOME_LOAN_COLUMNS.issubset(cols)


def convert_home_loan_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    """Dream Housing Finance 'Loan Prediction' dataset -> home_loan schema.

    Gender and Married are dropped (protected attributes). LoanAmount (stored in thousands)
    and household monthly incomes are scaled uniformly by ``HOME_LOAN_INR_SCALE`` (10x) onto
    the modern Indian INR range (₹5L-₹1Cr), keeping income-to-loan ratios identical.
    """
    df = _norm_cols(raw)
    s = lambda c: df[c].astype("string").str.strip().str.lower()  # noqa: E731
    num = lambda c: pd.to_numeric(df[c], errors="coerce")  # noqa: E731
    out = pd.DataFrame(index=df.index)
    out["dependents"] = pd.to_numeric(s("dependents").str.replace("+", "", regex=False), errors="coerce")
    out["education"] = s("education").map({"graduate": "graduate", "not graduate": "not_graduate"})
    out["employment_type"] = s("self_employed").map({"yes": "self_employed", "no": "salaried"})
    out["applicant_income"] = num("applicantincome") * HOME_LOAN_INR_SCALE
    out["coapplicant_income"] = num("coapplicantincome") * HOME_LOAN_INR_SCALE
    ch = num("credit_history")
    out["credit_history"] = ch.map({1.0: "meets_guidelines", 0.0: "does_not_meet"})
    out["property_area"] = s("property_area")
    out["loan_amount"] = num("loanamount") * 1000 * HOME_LOAN_INR_SCALE
    out["loan_term_months"] = num("loan_amount_term")
    out["approved"] = s("loan_status").map({"y": 1, "n": 0})
    out["data_source"] = "dream_housing_finance_loan_prediction"
    return out.reset_index(drop=True)


LTFS_COLUMNS = {"loan_default", "perform_cns.score", "disbursed_amount", "asset_cost", "date.of.birth"}


def is_ltfs_dataset(df: pd.DataFrame) -> bool:
    return LTFS_COLUMNS.issubset({str(c).strip().lower() for c in df.columns})


def _yrs_mon_to_months(s: pd.Series) -> pd.Series:
    parts = s.astype(str).str.extract(r"(\d+)\s*yrs\s*(\d+)\s*mon")
    return pd.to_numeric(parts[0], errors="coerce") * 12 + pd.to_numeric(parts[1], errors="coerce")


def convert_ltfs_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    """L&T two-wheeler loan data -> vehicle_loan schema. Target: 1 = no default on the first EMI.

    Identifier columns (branch, dealer, manufacturer, pincode, state, employee) are dropped, and
    loan-to-value is left out because it is derived from loan amount and vehicle price.
    """
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    num = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df else pd.Series(0.0, index=df.index)  # noqa: E731
    dob = pd.to_datetime(df["date.of.birth"], format="%d-%m-%y", errors="coerce")
    dob = dob.where(dob.dt.year <= 2005, dob - pd.DateOffset(years=100))  # two-digit years: 84 -> 1984
    disb = pd.to_datetime(df["disbursaldate"], format="%d-%m-%y", errors="coerce")
    out = pd.DataFrame(index=df.index)
    out["age"] = ((disb - dob).dt.days / 365.25).round()
    out["employment_type"] = df["employment.type"].astype("string").str.strip().str.lower().map(
        {"salaried": "salaried", "self employed": "self_employed"})
    score = num("perform_cns.score")
    out["credit_score"] = score.where(score >= 300, 0)  # 1-299 are bureau "not scored" codes, not scores
    out["credit_history_months"] = _yrs_mon_to_months(df["credit.history.length"])
    out["avg_account_age_months"] = _yrs_mon_to_months(df["average.acct.age"])
    out["active_accounts"] = num("pri.active.accts") + num("sec.active.accts")
    out["overdue_accounts"] = num("pri.overdue.accts") + num("sec.overdue.accts")
    out["delinquent_accounts_6m"] = num("delinquent.accts.in.last.six.months")
    out["new_accounts_6m"] = num("new.accts.in.last.six.months")
    out["loan_inquiries"] = num("no.of_inquiries")
    out["outstanding_balance"] = (num("pri.current.balance") + num("sec.current.balance")).clip(lower=0)
    out["monthly_debt"] = num("primary.instal.amt") + num("sec.instal.amt")
    out["asset_cost"] = num("asset_cost")
    out["loan_amount"] = num("disbursed_amount")
    out["approved"] = 1 - num("loan_default")
    out["data_source"] = "ltfs_two_wheeler_loans"
    return out.reset_index(drop=True)


def adapt(df: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, str | None]:
    """Return (frame, name of adapter used or None)."""
    if mode == "loan" and is_loan_approval_dataset(df):
        return convert_loan_approval_dataset(df), "Loan Approval Prediction dataset (INR, CIBIL 300-900)"
    if mode == "personal_loan" and is_loan_approval_dataset(df):
        return convert_loan_approval_to_personal(df), "Loan Approval Prediction dataset"
    if mode == "home_loan" and is_home_loan_dataset(df):
        return convert_home_loan_dataset(df), "Dream Housing Finance Indian home-loan dataset (scaled to modern INR)"
    if mode == "vehicle_loan" and is_ltfs_dataset(df):
        return convert_ltfs_dataset(df), "L&T two-wheeler loan dataset (target: no default on first EMI)"
    return df, None
