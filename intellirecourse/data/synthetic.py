"""Synthetic demo data generators.

THE DATA PRODUCED HERE IS SYNTHETIC. It is generated from a hand-written, plausible
risk model so the app can be demonstrated without real customer data. Every row is
tagged with ``data_source = "synthetic"`` and models trained on it must be labeled as
demo models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import EDUCATION, EMPLOYMENT, HOME, MSME_SECTORS, PURPOSE


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate_loan_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """India INR synthetic demo matching the Business Loan range (₹3,00,000 - ₹2,00,00,000)."""
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 70, n)
    education = rng.choice(EDUCATION, n, p=[0.25, 0.45, 0.25, 0.05])
    edu_boost = pd.Series(education).map({"high_school": 0.85, "bachelor": 1.0, "master": 1.2, "doctorate": 1.35}).to_numpy()
    employment = rng.choice(EMPLOYMENT, n, p=[0.48, 0.34, 0.12, 0.06])
    emp_years = np.clip(rng.gamma(2.2, 3.5, n), 0, np.maximum(age - 18, 0)).round(1)
    emp_years[employment == "unemployed"] = 0
    income = np.exp(rng.normal(14.3, 0.75, n)) * edu_boost * (1 + emp_years / 40)
    income[employment == "unemployed"] *= 0.20
    income = np.clip(income, 180000, 50000000).round(-3)
    dependents = rng.poisson(1.0, n).clip(0, 6)
    home = rng.choice(HOME, n, p=[0.35, 0.25, 0.25, 0.15])
    monthly_debt = np.clip(income / 12 * rng.beta(2, 7, n), 0, 800000).round(-2)
    savings = np.clip(income * rng.gamma(1.2, 0.35, n), 0, 50000000).round(-3)
    late = rng.poisson(0.6, n).clip(0, 12)
    credit_score = np.clip(rng.normal(710, 65, n) - late * 22 + emp_years * 1.5, 300, 900).round(0)
    inquiries = rng.poisson(1.3, n).clip(0, 10)
    purpose = rng.choice(PURPOSE, n, p=[0.18, 0.12, 0.08, 0.22, 0.40])
    loan_amount = np.clip(income * rng.uniform(0.4, 2.8, n) * np.where(np.isin(purpose, ["business", "home"]), 1.6, 0.9),
                          300000, 20000000).round(-3)
    term = rng.choice([12, 24, 36, 48, 60, 84, 120, 180, 240], n)
    term = np.where(np.isin(purpose, ["home", "business"]), rng.choice([36, 60, 84, 120, 180], n), np.minimum(term, 84))
    collateral = np.where(np.isin(purpose, ["business", "home", "auto"]), loan_amount * rng.uniform(0.3, 1.3, n),
                          rng.choice([0, 1], n, p=[0.7, 0.3]) * savings)
    collateral = np.clip(collateral, 0, 40000000).round(-3)

    monthly_income = income / 12
    rate = 0.105 / 12
    installment = loan_amount * rate / (1 - (1 + rate) ** (-term))
    dti_after = (monthly_debt + installment) / np.maximum(monthly_income, 1)
    ltv_uncovered = np.maximum(loan_amount - collateral, 0) / np.maximum(income, 1)

    z = (
        0.25
        + 0.018 * (credit_score - 690)
        - 4.2 * (dti_after - 0.40)
        - 0.45 * late
        - 0.18 * inquiries
        + 0.05 * np.minimum(emp_years, 15)
        + 0.55 * np.log1p(savings / 300000)
        - 0.32 * ltv_uncovered
        - 1.6 * (employment == "unemployed")
        - 0.12 * dependents
    )
    approved = (rng.random(n) < _sigmoid(z)).astype(int)

    df = pd.DataFrame({
        "age": age, "education": education, "home_ownership": home, "dependents": dependents,
        "employment_type": employment, "employment_years": emp_years, "annual_income": income,
        "monthly_debt": monthly_debt, "savings": savings, "credit_score": credit_score,
        "late_payments_2y": late, "credit_inquiries_6m": inquiries, "loan_purpose": purpose,
        "loan_amount": loan_amount, "loan_term_months": term, "collateral_value": collateral,
        "approved": approved,
    })
    df["data_source"] = "synthetic"
    return df


def generate_card_data(n: int = 5000, seed: int = 7) -> pd.DataFrame:
    """India INR synthetic credit-card demo (limits ₹15,000 - ₹8,00,000, CIBIL 300-900)."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 75, n)
    employment = rng.choice(EMPLOYMENT + ("student",), n, p=[0.55, 0.17, 0.10, 0.06, 0.12])
    employment = np.where((age > 30) & (employment == "student"), "salaried", employment)
    income = np.exp(rng.normal(13.3, 0.65, n))
    income = np.where(employment == "student", income * 0.15, income)
    income = np.where(employment == "unemployed", income * 0.10, income)
    income = np.clip(income, 0, 10000000).round(-3)
    history = np.clip((age - 18) * 12 * rng.uniform(0.2, 0.9, n), 0, 480).round(0)
    on_time = np.clip(1 - rng.beta(1.2, 18, n), 0.5, 1.0).round(3)
    utilization = np.clip(rng.beta(2, 3.5, n), 0, 1).round(3)
    open_cards = rng.poisson(2.2, n).clip(0, 15)
    inquiries = rng.poisson(1.5, n).clip(0, 10)
    delinq = rng.poisson(0.35, n).clip(0, 10)
    monthly_debt = np.clip(income / 12 * rng.beta(2, 8, n), 0, 300000).round(-2)
    credit_score = np.clip(
        580 + 280 * (on_time - 0.85) / 0.15 * 0.5 - 140 * (utilization - 0.3) + 0.25 * history - 25 * delinq - 6 * inquiries + rng.normal(0, 30, n),
        300, 900).round(0)
    requested = np.clip(income * rng.uniform(0.05, 0.45, n), 15000, 800000).round(-3)

    dti = monthly_debt / np.maximum(income / 12, 1)
    req_ratio = requested / np.maximum(income, 100000)
    z = (
        0.7
        + 0.016 * (credit_score - 680)
        - 2.4 * (utilization - 0.3)
        + 9.0 * (on_time - 0.95)
        - 3.0 * (dti - 0.3)
        - 0.25 * inquiries
        - 0.5 * delinq
        - 2.0 * (req_ratio - 0.25)
        + 0.002 * history
        - 1.3 * (employment == "unemployed")
    )
    approved = (rng.random(n) < _sigmoid(z)).astype(int)

    score_mult = np.interp(credit_score, [300, 580, 670, 740, 800, 900], [0.03, 0.08, 0.16, 0.25, 0.35, 0.42])
    capacity = income * score_mult * np.clip(1 - 1.5 * np.maximum(dti - 0.2, 0), 0.2, 1) * np.clip(1.2 - utilization * 0.5, 0.6, 1.2)
    approved_limit = np.where(approved == 1, np.clip(np.minimum(capacity * rng.uniform(0.85, 1.15, n), requested * 1.2), 15000, 800000).round(-2), np.nan)

    df = pd.DataFrame({
        "age": age, "employment_type": employment, "annual_income": income, "monthly_debt": monthly_debt,
        "credit_score": credit_score, "credit_utilization": utilization, "on_time_payment_rate": on_time,
        "credit_history_months": history, "open_cards": open_cards, "recent_inquiries_6m": inquiries,
        "delinquencies_2y": delinq, "requested_limit": requested, "approved": approved,
        "approved_limit": approved_limit,
    })
    df["data_source"] = "synthetic"
    return df


def generate_business_loan_data(n: int = 5000, seed: int = 101) -> pd.DataFrame:
    """India MSME Business Loan INR synthetic demo dataset (₹3,00,000 - ₹2,00,00,000)."""
    rng = np.random.default_rng(seed)
    industry = rng.choice(MSME_SECTORS, n)
    vintage = np.clip(rng.gamma(2.2, 2.6, n).round(0), 0, 45).astype(int)
    employees = np.clip(np.exp(rng.normal(2.2, 0.9, n)).round(0), 1, 500).astype(int)
    urban_rural = rng.choice(["metro", "urban", "semiurban", "rural"], n, p=[0.30, 0.35, 0.22, 0.13])
    gst = rng.choice(["yes", "no"], n, p=[0.74, 0.26])
    udyam = rng.choice(["yes", "no"], n, p=[0.68, 0.32])
    turnover = np.exp(rng.normal(15.2, 0.95, n)) * (1 + np.minimum(vintage, 15) * 0.03) * np.where(gst == "yes", 1.4, 0.7)
    turnover = np.clip(turnover, 500000, 150000000).round(-3)
    cibil = np.clip(rng.normal(715, 65, n) + np.where(gst == "yes", 20, -25) + np.minimum(vintage, 10) * 2, 300, 900).round(0)
    monthly_debt = np.clip(turnover * 0.15 / 12 * rng.beta(1.8, 5.5, n), 0, 800000).round(-2)
    term = rng.choice([12, 24, 36, 48, 60, 84, 120], n, p=[0.08, 0.12, 0.25, 0.15, 0.22, 0.10, 0.08])
    loan_amount = np.clip(turnover * rng.uniform(0.08, 0.55, n), 300000, 20000000).round(-3)
    collateral = np.where(loan_amount > 2000000, loan_amount * rng.uniform(0.35, 1.35, n), loan_amount * rng.uniform(0.0, 0.9, n))
    collateral = np.clip(collateral, 0, 40000000).round(-3)
    revolving = rng.choice(["yes", "no"], n, p=[0.38, 0.62])

    rate = 0.125 / 12
    emi = loan_amount * rate / (1 - (1 + rate) ** (-term))
    ebitda_mo = (turnover * 0.18) / 12.0
    dscr = ebitda_mo / np.maximum(monthly_debt + emi, 1.0)
    sec_cov = collateral / np.maximum(loan_amount, 1.0)

    z = (
        -0.4
        + 0.017 * (cibil - 690)
        + 2.1 * np.tanh(dscr - 1.25)
        + 0.9 * np.minimum(sec_cov, 1.5)
        + 0.07 * np.minimum(vintage, 12)
        + 0.65 * (gst == "yes")
        + 0.35 * (udyam == "yes")
        + 0.25 * (revolving == "yes")
        - 0.25 * (urban_rural == "rural")
    )
    approved = (rng.random(n) < _sigmoid(z)).astype(int)
    df = pd.DataFrame({
        "industry": industry, "business_vintage_years": vintage, "employees": employees,
        "urban_rural": urban_rural, "gst_registered": gst, "udyam_registered": udyam,
        "annual_turnover": turnover, "monthly_debt": monthly_debt, "credit_score": cibil,
        "collateral_value": collateral, "loan_amount": loan_amount, "loan_term_months": term,
        "revolving_credit": revolving, "approved": approved,
    })
    df["data_source"] = "synthetic"
    return df


def generate_insurance_data(n: int = 5000, seed: int = 202) -> pd.DataFrame:
    """India Health & Term Insurance INR underwriting synthetic demo dataset."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 70, n)
    city_tier = rng.choice(["metro", "tier_2", "tier_3"], n, p=[0.45, 0.35, 0.20])
    plan_type = rng.choice(["health_indemnity", "family_floater", "term_life", "critical_illness"], n, p=[0.40, 0.25, 0.25, 0.10])
    bmi = np.clip(rng.normal(25.2, 4.4, n) + 0.04 * (age - 30), 15.0, 45.0).round(1)
    smoker = rng.choice(["no", "yes"], n, p=[0.84, 0.16])
    ped = rng.poisson(np.where(age > 45, 0.75, 0.18), n).clip(0, 5)
    hosp = rng.poisson(0.14 + 0.15 * ped, n).clip(0, 5)
    fam = rng.choice(["none", "moderate", "high"], n, p=[0.62, 0.28, 0.10])
    checkup = rng.choice(["yes", "no"], n, p=[0.42, 0.58])
    income = np.clip(np.exp(rng.normal(13.6, 0.65, n)), 150000, 20000000).round(-3)
    cover_mult = np.where(plan_type == "term_life", rng.uniform(5.0, 15.0, n), rng.uniform(0.5, 2.5, n))
    sum_insured = np.clip(income * cover_mult, 200000, 20000000).round(-4)
    base_prem = sum_insured * np.where(plan_type == "term_life", 0.0025, 0.012) * (1 + 0.035 * np.maximum(age - 25, 0))
    premium = np.clip(base_prem * np.where(smoker == "yes", 1.35, 1.0) * (1 + 0.12 * ped), 4000, 250000).round(-2)

    inc_ratio = sum_insured / np.maximum(income, 100000)
    z = (
        1.7
        - 0.05 * np.maximum(age - 38, 0)
        - 0.22 * np.maximum(bmi - 26.5, 0)
        - 0.15 * np.maximum(20.0 - bmi, 0)
        - 1.05 * (smoker == "yes")
        - 1.15 * ped
        - 0.90 * hosp
        - 0.55 * (fam == "moderate") - 1.25 * (fam == "high")
        + 0.55 * (checkup == "yes")
        + 0.35 * np.log1p(income / 500000)
        - 0.12 * np.maximum(inc_ratio - np.where(plan_type == "term_life", 12.0, 2.5), 0)
    )
    approved = (rng.random(n) < _sigmoid(z)).astype(int)
    df = pd.DataFrame({
        "age": age, "city_tier": city_tier, "plan_type": plan_type, "bmi": bmi, "smoker": smoker,
        "pre_existing_conditions": ped, "hospitalizations_3y": hosp, "family_medical_history": fam,
        "annual_health_checkup": checkup, "annual_income": income, "sum_insured": sum_insured,
        "annual_premium": premium, "approved": approved,
    })
    df["data_source"] = "synthetic"
    return df


def generate(mode: str, n: int = 5000, seed: int | None = None) -> pd.DataFrame:
    if mode == "loan":
        return generate_loan_data(n, 42 if seed is None else seed)
    if mode == "card":
        return generate_card_data(n, 7 if seed is None else seed)
    if mode == "business_loan":
        return generate_business_loan_data(n, 101 if seed is None else seed)
    if mode == "insurance":
        return generate_insurance_data(n, 202 if seed is None else seed)
    raise ValueError(mode)
