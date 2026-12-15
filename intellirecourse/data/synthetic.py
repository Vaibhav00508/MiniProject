"""Synthetic demo data generators.

THE DATA PRODUCED HERE IS SYNTHETIC. It is generated from a hand-written, plausible
risk model so the app can be demonstrated without real customer data. Every row is
tagged with ``data_source = "synthetic"`` and models trained on it must be labeled as
demo models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import EDUCATION, EMPLOYMENT, HOME, PURPOSE


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate_loan_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 70, n)
    education = rng.choice(EDUCATION, n, p=[0.3, 0.45, 0.2, 0.05])
    edu_boost = pd.Series(education).map({"high_school": 0.85, "bachelor": 1.0, "master": 1.2, "doctorate": 1.35}).to_numpy()
    employment = rng.choice(EMPLOYMENT, n, p=[0.62, 0.18, 0.13, 0.07])
    emp_years = np.clip(rng.gamma(2.0, 3.0, n), 0, np.maximum(age - 18, 0)).round(1)
    emp_years[employment == "unemployed"] = 0
    income = np.exp(rng.normal(10.8, 0.5, n)) * edu_boost * (1 + emp_years / 40)
    income[employment == "unemployed"] *= 0.25
    income = np.clip(income, 5000, 400000).round(-2)
    dependents = rng.poisson(1.0, n).clip(0, 6)
    home = rng.choice(HOME, n, p=[0.42, 0.3, 0.18, 0.10])
    monthly_debt = np.clip(income / 12 * rng.beta(2, 7, n), 0, 10000).round(0)
    savings = np.clip(income * rng.gamma(1.2, 0.25, n), 0, 500000).round(-2)
    late = rng.poisson(0.6, n).clip(0, 12)
    credit_score = np.clip(rng.normal(690, 60, n) - late * 22 + emp_years * 1.5, 300, 850).round(0)
    inquiries = rng.poisson(1.3, n).clip(0, 10)
    purpose = rng.choice(PURPOSE, n, p=[0.25, 0.2, 0.15, 0.3, 0.1])
    loan_amount = np.clip(income * rng.uniform(0.1, 1.5, n) * np.where(purpose == "home", 3.0, 1.0), 1000, 600000).round(-2)
    term = rng.choice([12, 24, 36, 48, 60, 120, 180, 240, 360], n)
    term = np.where(purpose == "home", rng.choice([180, 240, 360], n), np.minimum(term, 84))
    collateral = np.where(np.isin(purpose, ["home", "auto"]), loan_amount * rng.uniform(0.6, 1.4, n), rng.choice([0, 1], n, p=[0.8, 0.2]) * savings)
    collateral = np.clip(collateral, 0, 800000).round(-2)

    monthly_income = income / 12
    rate = 0.08 / 12
    installment = loan_amount * rate / (1 - (1 + rate) ** (-term))
    dti_after = (monthly_debt + installment) / np.maximum(monthly_income, 1)
    ltv_uncovered = np.maximum(loan_amount - collateral, 0) / np.maximum(income, 1)

    z = (
        0.2
        + 0.018 * (credit_score - 680)
        - 4.5 * (dti_after - 0.36)
        - 0.45 * late
        - 0.18 * inquiries
        + 0.05 * np.minimum(emp_years, 15)
        + 0.6 * np.log1p(savings / 10000)
        - 0.35 * ltv_uncovered
        - 1.6 * (employment == "unemployed")
        - 0.15 * dependents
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
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 75, n)
    employment = rng.choice(EMPLOYMENT + ("student",), n, p=[0.55, 0.15, 0.1, 0.07, 0.13])
    employment = np.where((age > 30) & (employment == "student"), "salaried", employment)
    income = np.exp(rng.normal(10.6, 0.55, n))
    income = np.where(employment == "student", income * 0.2, income)
    income = np.where(employment == "unemployed", income * 0.15, income)
    income = np.clip(income, 0, 400000).round(-2)
    history = np.clip((age - 18) * 12 * rng.uniform(0.2, 0.9, n), 0, 480).round(0)
    on_time = np.clip(1 - rng.beta(1.2, 18, n), 0.5, 1.0).round(3)
    utilization = np.clip(rng.beta(2, 3.5, n), 0, 1).round(3)
    open_cards = rng.poisson(2.2, n).clip(0, 15)
    inquiries = rng.poisson(1.5, n).clip(0, 10)
    delinq = rng.poisson(0.35, n).clip(0, 10)
    monthly_debt = np.clip(income / 12 * rng.beta(2, 8, n), 0, 10000).round(0)
    credit_score = np.clip(
        560 + 260 * (on_time - 0.85) / 0.15 * 0.5 - 140 * (utilization - 0.3) + 0.25 * history - 25 * delinq - 6 * inquiries + rng.normal(0, 30, n),
        300, 850).round(0)
    requested = np.clip(income * rng.uniform(0.05, 0.5, n), 300, 100000).round(-2)

    dti = monthly_debt / np.maximum(income / 12, 1)
    req_ratio = requested / np.maximum(income, 1000)
    z = (
        0.6
        + 0.016 * (credit_score - 660)
        - 2.4 * (utilization - 0.3)
        + 9.0 * (on_time - 0.95)
        - 3.0 * (dti - 0.3)
        - 0.25 * inquiries
        - 0.5 * delinq
        - 2.0 * (req_ratio - 0.2)
        + 0.002 * history
        - 1.2 * (employment == "unemployed")
    )
    approved = (rng.random(n) < _sigmoid(z)).astype(int)

    score_mult = np.interp(credit_score, [300, 580, 670, 740, 800, 850], [0.02, 0.05, 0.12, 0.2, 0.28, 0.32])
    capacity = income * score_mult * np.clip(1 - 1.5 * np.maximum(dti - 0.2, 0), 0.2, 1) * np.clip(1.2 - utilization * 0.5, 0.6, 1.2)
    approved_limit = np.where(approved == 1, np.clip(np.minimum(capacity * rng.uniform(0.85, 1.15, n), requested * 1.2), 300, 100000).round(-2), np.nan)

    df = pd.DataFrame({
        "age": age, "employment_type": employment, "annual_income": income, "monthly_debt": monthly_debt,
        "credit_score": credit_score, "credit_utilization": utilization, "on_time_payment_rate": on_time,
        "credit_history_months": history, "open_cards": open_cards, "recent_inquiries_6m": inquiries,
        "delinquencies_2y": delinq, "requested_limit": requested, "approved": approved,
        "approved_limit": approved_limit,
    })
    df["data_source"] = "synthetic"
    return df


def generate(mode: str, n: int = 5000, seed: int | None = None) -> pd.DataFrame:
    if mode == "loan":
        return generate_loan_data(n, 42 if seed is None else seed)
    if mode == "card":
        return generate_card_data(n, 7 if seed is None else seed)
    raise ValueError(mode)
