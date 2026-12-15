"""Feature schemas for both modes.

Each feature carries everything the rest of the system needs: type, valid range,
whether it is actionable for recourse, the allowed direction of change, how hard it is
to change (cost weight) and a human-readable label/unit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Direction = Literal["increase", "decrease", "any", "none"]


@dataclass(frozen=True)
class Feature:
    name: str
    label: str
    kind: Literal["numeric", "categorical"]
    min: float | None = None
    max: float | None = None
    categories: tuple[str, ...] = ()
    integer: bool = False
    actionable: bool = True
    direction: Direction = "any"
    cost_weight: float = 1.0  # relative difficulty of changing this feature by its full range
    max_change_frac: float = 1.0  # realistic max change as a fraction of the range
    unit: str = ""
    default: float | str | None = None
    help: str = ""
    section: str = "Details"  # form group in the UI
    currency: str = ""  # currency symbol for unit == "currency" (falls back to config.CURRENCY)

    @property
    def span(self) -> float:
        if self.kind != "numeric" or self.min is None or self.max is None:
            return 1.0
        return float(self.max - self.min) or 1.0


@dataclass(frozen=True)
class Schema:
    mode: str
    target: str
    features: tuple[Feature, ...]
    extra_targets: tuple[str, ...] = field(default_factory=tuple)
    title: str = ""
    metric_label: str = "Approval probability"
    positive_label: str = "Likely approved"
    negative_label: str = "Likely rejected"
    # "fixed" uses config.APPROVAL_THRESHOLD; "balanced" picks the cut-off on the training split that
    # maximises TPR - FPR (Youden's J), for strongly imbalanced targets.
    threshold_rule: str = "fixed"

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.features]

    @property
    def numeric(self) -> list[str]:
        return [f.name for f in self.features if f.kind == "numeric"]

    @property
    def categorical(self) -> list[str]:
        return [f.name for f in self.features if f.kind == "categorical"]

    @property
    def actionable(self) -> list[str]:
        return [f.name for f in self.features if f.actionable and f.direction != "none"]

    @property
    def immutable(self) -> list[str]:
        return [f.name for f in self.features if not f.actionable or f.direction == "none"]

    def get(self, name: str) -> Feature:
        for f in self.features:
            if f.name == name:
                return f
        raise KeyError(name)

    def defaults(self) -> dict:
        return {f.name: f.default for f in self.features}


EMPLOYMENT = ("salaried", "self_employed", "contract", "unemployed")
EDUCATION = ("high_school", "bachelor", "master", "doctorate")
HOME = ("rent", "mortgage", "own", "family")
PURPOSE = ("home", "auto", "education", "personal", "business")

LOAN_SCHEMA = Schema(
    mode="loan",
    target="approved",
    title="Loan (legacy synthetic demo)",
    features=(
        Feature("age", "Age", "numeric", 18, 75, integer=True, actionable=False, direction="none", unit="yrs", default=32),
        Feature("education", "Education", "categorical", categories=EDUCATION, actionable=False, direction="none", default="bachelor"),
        Feature("home_ownership", "Home ownership", "categorical", categories=HOME, actionable=False, direction="none", default="rent"),
        Feature("dependents", "Dependents", "numeric", 0, 6, integer=True, actionable=False, direction="none", default=1),
        Feature("employment_type", "Employment type", "categorical", categories=EMPLOYMENT, actionable=True, direction="any", cost_weight=3.0, default="salaried"),
        Feature("employment_years", "Years employed", "numeric", 0, 40, actionable=True, direction="increase", cost_weight=3.0, max_change_frac=0.1, unit="yrs", default=3,
                help="Can only grow with time."),
        Feature("annual_income", "Annual income", "numeric", 5000, 400000, actionable=True, direction="increase", cost_weight=2.5, max_change_frac=0.15, unit="currency", default=55000),
        Feature("monthly_debt", "Monthly debt payments", "numeric", 0, 10000, actionable=True, direction="decrease", cost_weight=1.5, max_change_frac=0.5, unit="currency", default=900),
        Feature("savings", "Savings / liquid assets", "numeric", 0, 500000, actionable=True, direction="increase", cost_weight=1.5, max_change_frac=0.1, unit="currency", default=8000),
        Feature("credit_score", "Credit score", "numeric", 300, 850, integer=True, actionable=True, direction="increase", cost_weight=2.0, max_change_frac=0.25, default=660,
                help="Improves gradually with on-time payments and lower utilization."),
        Feature("late_payments_2y", "Late payments (2y)", "numeric", 0, 12, integer=True, actionable=False, direction="none", default=0,
                help="Historical record; cannot be changed retroactively."),
        Feature("credit_inquiries_6m", "Credit inquiries (6m)", "numeric", 0, 10, integer=True, actionable=True, direction="decrease", cost_weight=0.5, default=1,
                help="Falls by avoiding new applications for a few months."),
        Feature("loan_purpose", "Loan purpose", "categorical", categories=PURPOSE, actionable=False, direction="none", default="personal"),
        Feature("loan_amount", "Requested loan amount", "numeric", 1000, 600000, actionable=True, direction="decrease", cost_weight=1.0, max_change_frac=0.6, unit="currency", default=25000),
        Feature("loan_term_months", "Loan term", "numeric", 6, 360, integer=True, actionable=True, direction="any", cost_weight=0.5, unit="months", default=60),
        Feature("collateral_value", "Collateral value", "numeric", 0, 800000, actionable=True, direction="increase", cost_weight=2.0, max_change_frac=0.2, unit="currency", default=0),
    ),
)

CARD_SCHEMA = Schema(
    mode="card",
    target="approved",
    title="Credit Card",
    extra_targets=("approved_limit",),
    features=(
        Feature("age", "Age", "numeric", 18, 80, integer=True, actionable=False, direction="none", unit="yrs", section="Applicant", default=28),
        Feature("employment_type", "Employment type", "categorical", categories=EMPLOYMENT + ("student",), actionable=True, direction="any", cost_weight=3.0, section="Income & employment", default="salaried"),
        Feature("annual_income", "Annual income", "numeric", 0, 400000, actionable=True, direction="increase", cost_weight=2.5, max_change_frac=0.15, unit="currency", section="Income & employment", default=45000),
        Feature("monthly_debt", "Monthly debt payments", "numeric", 0, 10000, actionable=True, direction="decrease", cost_weight=1.5, max_change_frac=0.5, unit="currency", section="Income & employment", default=600),
        Feature("credit_score", "Credit score", "numeric", 300, 850, integer=True, actionable=True, direction="increase", cost_weight=2.0, max_change_frac=0.25, section="Credit profile", default=650),
        Feature("credit_utilization", "Credit utilization", "numeric", 0.0, 1.0, actionable=True, direction="decrease", cost_weight=1.0, unit="ratio", section="Credit profile", default=0.45,
                help="Revolving balance / total revolving limit (0-1)."),
        Feature("on_time_payment_rate", "On-time payment rate", "numeric", 0.5, 1.0, actionable=True, direction="increase", cost_weight=2.0, max_change_frac=0.3, unit="ratio", section="Credit profile", default=0.93,
                help="Share of payments made on time (improves slowly)."),
        Feature("credit_history_months", "Credit history length", "numeric", 0, 480, integer=True, actionable=True, direction="increase", cost_weight=3.0, max_change_frac=0.05, unit="months", section="Credit profile", default=36,
                help="Only grows with time."),
        Feature("open_cards", "Open credit cards", "numeric", 0, 15, integer=True, actionable=False, direction="none", section="Credit profile", default=2),
        Feature("recent_inquiries_6m", "Recent applications (6m)", "numeric", 0, 10, integer=True, actionable=True, direction="decrease", cost_weight=0.5, section="Credit profile", default=2,
                help="Avoid unnecessary applications; falls with time."),
        Feature("delinquencies_2y", "Delinquencies (2y)", "numeric", 0, 10, integer=True, actionable=False, direction="none", section="Credit profile", default=0),
        Feature("requested_limit", "Requested credit limit", "numeric", 300, 100000, actionable=True, direction="decrease", cost_weight=0.5, max_change_frac=0.8, unit="currency", section="Card request", default=8000),
    ),
)

INR = "₹"

# Personal loan - "Loan Approval Prediction" dataset (4,269 real applications, amounts in INR).
PERSONAL_LOAN_SCHEMA = Schema(
    mode="personal_loan",
    target="approved",
    title="Personal Loan",
    features=(
        Feature("dependents", "Dependents", "numeric", 0, 5, integer=True, actionable=False, direction="none", default=2, section="Applicant"),
        Feature("education", "Education", "categorical", categories=("graduate", "not_graduate"), actionable=False, direction="none",
                default="graduate", section="Applicant"),
        Feature("employment_type", "Employment type", "categorical", categories=("salaried", "self_employed"), actionable=True,
                direction="any", cost_weight=3.0, default="salaried", section="Income & employment"),
        Feature("annual_income", "Annual income", "numeric", 200000, 10000000, actionable=True, direction="increase", cost_weight=2.5,
                unit="currency", currency=INR, default=5000000, section="Income & employment"),
        Feature("credit_score", "CIBIL score", "numeric", 300, 900, integer=True, actionable=True, direction="increase", cost_weight=2.0,
                default=600, section="Credit profile", help="Credit bureau score (300-900)."),
        Feature("savings", "Bank balance", "numeric", 0, 15000000, actionable=True, direction="increase", cost_weight=1.5,
                unit="currency", currency=INR, default=4600000, section="Assets"),
        Feature("assets_value", "Other assets", "numeric", 0, 90000000, actionable=False, direction="none", unit="currency",
                currency=INR, default=25000000, section="Assets", help="Residential, commercial and luxury assets combined."),
        Feature("loan_amount", "Loan amount", "numeric", 300000, 40000000, actionable=True, direction="decrease", cost_weight=1.0,
                unit="currency", currency=INR, default=14500000, section="Loan request"),
        Feature("loan_term_years", "Loan term", "numeric", 2, 20, integer=True, actionable=True, direction="any", cost_weight=0.5,
                max_change_frac=0.5, unit="yrs", default=10, section="Loan request"),
    ),
)

# Home loan - Dream Housing Finance "Loan Prediction" dataset (614 real home-loan applications).
# Gender and marital status are deliberately excluded (protected attributes).
HOME_LOAN_SCHEMA = Schema(
    mode="home_loan",
    target="approved",
    title="Home Loan",
    features=(
        Feature("dependents", "Dependents", "numeric", 0, 3, integer=True, actionable=False, direction="none", default=0,
                section="Applicant", help="3 means three or more."),
        Feature("education", "Education", "categorical", categories=("graduate", "not_graduate"), actionable=False, direction="none",
                default="graduate", section="Applicant"),
        Feature("employment_type", "Employment type", "categorical", categories=("salaried", "self_employed"), actionable=True,
                direction="any", cost_weight=3.0, default="salaried", section="Income"),
        Feature("applicant_income", "Applicant monthly income", "numeric", 0, 100000, actionable=True, direction="increase",
                cost_weight=2.5, unit="currency", currency=INR, default=3800, section="Income"),
        Feature("coapplicant_income", "Co-applicant monthly income", "numeric", 0, 50000, actionable=True, direction="increase",
                cost_weight=2.0, unit="currency", currency=INR, default=1200, section="Income"),
        Feature("credit_history", "Credit history", "categorical", categories=("meets_guidelines", "does_not_meet"), actionable=True,
                direction="any", cost_weight=3.0, default="meets_guidelines", section="Credit profile",
                help="Whether the credit history meets the lender's guidelines."),
        Feature("property_area", "Property area", "categorical", categories=("urban", "semiurban", "rural"), actionable=False,
                direction="none", default="semiurban", section="Property & loan"),
        Feature("loan_amount", "Loan amount", "numeric", 9000, 700000, actionable=True, direction="decrease", cost_weight=1.0,
                unit="currency", currency=INR, default=128000, section="Property & loan"),
        Feature("loan_term_months", "Loan term", "numeric", 12, 480, integer=True, actionable=True, direction="any", cost_weight=0.5,
                unit="months", default=360, section="Property & loan"),
    ),
)

NAICS_SECTORS = ("agriculture", "mining", "utilities", "construction", "manufacturing", "wholesale_trade", "retail_trade",
                 "transportation", "information", "finance_insurance", "real_estate", "professional_services", "management",
                 "administrative_support", "education", "health_care", "arts_entertainment", "accommodation_food",
                 "other_services", "public_administration", "unknown")

# Business loan - SBA 7(a) loans, California subset published with Li, Mickel & Taylor (2018),
# "Should This Loan be Approved or Denied?". The target is the repayment outcome (paid in full vs charged off).
BUSINESS_LOAN_SCHEMA = Schema(
    mode="business_loan",
    target="approved",
    title="Business Loan",
    metric_label="Repayment probability",
    positive_label="Likely repaid in full",
    negative_label="Elevated charge-off risk",
    features=(
        Feature("industry", "Industry", "categorical", categories=NAICS_SECTORS, actionable=False, direction="none",
                default="retail_trade", section="Business"),
        Feature("new_business", "Business age", "categorical", categories=("existing", "new"), actionable=False, direction="none",
                default="existing", section="Business", help="New = in business for two years or less."),
        Feature("employees", "Employees", "numeric", 0, 1000, integer=True, actionable=False, direction="none", default=5, section="Business"),
        Feature("jobs_created", "Jobs to be created", "numeric", 0, 200, integer=True, actionable=False, direction="none", default=0, section="Business"),
        Feature("jobs_retained", "Jobs to be retained", "numeric", 0, 600, integer=True, actionable=False, direction="none", default=2, section="Business"),
        Feature("urban_rural", "Location", "categorical", categories=("urban", "rural", "undefined"), actionable=False, direction="none",
                default="urban", section="Business"),
        Feature("loan_amount", "Loan amount", "numeric", 1000, 2500000, actionable=True, direction="decrease", cost_weight=1.0,
                unit="currency", currency="$", default=100000, section="Loan request"),
        # Not recommended as a lever: in this data long terms mostly mark real-estate-backed loans,
        # so "extend the term" would reflect correlation rather than a change that lowers risk.
        Feature("loan_term_months", "Loan term", "numeric", 1, 360, integer=True, actionable=False, direction="none",
                unit="months", default=84, section="Loan request"),
        Feature("revolving_credit", "Revolving line of credit", "categorical", categories=("yes", "no"), actionable=True, direction="any",
                cost_weight=0.5, default="no", section="Loan request"),
        Feature("low_doc", "LowDoc programme", "categorical", categories=("yes", "no"), actionable=True, direction="any",
                cost_weight=0.5, default="no", section="Loan request"),
    ),
)

# Vehicle loan - L&T Financial Services two-wheeler loans (LTFS / Analytics Vidhya), 60,000-row random sample.
# Target: repaid the first EMI on time (1 - loan_default). Branch, dealer, pincode and employee IDs are excluded.
VEHICLE_LOAN_SCHEMA = Schema(
    mode="vehicle_loan",
    target="approved",
    title="Vehicle Loan",
    threshold_rule="balanced",
    metric_label="Repayment probability",
    positive_label="Likely to repay on time",
    negative_label="Elevated default risk",
    features=(
        Feature("age", "Age", "numeric", 18, 75, integer=True, actionable=False, direction="none", unit="yrs", default=33, section="Applicant"),
        Feature("employment_type", "Employment type", "categorical", categories=("salaried", "self_employed"), actionable=True,
                direction="any", cost_weight=3.0, default="self_employed", section="Applicant"),
        Feature("credit_score", "Bureau score", "numeric", 0, 900, integer=True, actionable=True, direction="increase", cost_weight=2.0,
                default=0, section="Credit profile", help="300-900, or 0 if there is no bureau score."),
        Feature("credit_history_months", "Credit history length", "numeric", 0, 480, integer=True, actionable=True, direction="increase",
                cost_weight=3.0, unit="months", default=0, section="Credit profile", help="Time since the first loan; grows with time."),
        Feature("avg_account_age_months", "Average account age", "numeric", 0, 400, integer=True, actionable=False, direction="none",
                unit="months", default=0, section="Credit profile"),
        Feature("active_accounts", "Active loans", "numeric", 0, 150, integer=True, actionable=False, direction="none", default=0,
                section="Credit profile"),
        Feature("overdue_accounts", "Overdue loans", "numeric", 0, 25, integer=True, actionable=True, direction="decrease", cost_weight=2.0,
                default=0, section="Credit profile", help="Loans currently in default."),
        Feature("delinquent_accounts_6m", "Loans defaulted (6m)", "numeric", 0, 20, integer=True, actionable=False, direction="none",
                default=0, section="Credit profile"),
        Feature("new_accounts_6m", "New loans (6m)", "numeric", 0, 40, integer=True, actionable=False, direction="none", default=0,
                section="Credit profile"),
        Feature("loan_inquiries", "Loan enquiries", "numeric", 0, 40, integer=True, actionable=False, direction="none", default=0,
                section="Credit profile"),
        Feature("outstanding_balance", "Outstanding loan balance", "numeric", 0, 10000000, actionable=True, direction="decrease",
                cost_weight=1.5, unit="currency", currency=INR, default=0, section="Existing debt"),
        Feature("monthly_debt", "Existing monthly EMIs", "numeric", 0, 1000000, actionable=True, direction="decrease", cost_weight=1.5,
                unit="currency", currency=INR, default=0, section="Existing debt"),
        Feature("asset_cost", "Vehicle price", "numeric", 30000, 1700000, actionable=True, direction="decrease", cost_weight=1.0,
                unit="currency", currency=INR, default=71000, section="Vehicle & loan"),
        Feature("loan_amount", "Loan amount", "numeric", 10000, 1000000, actionable=True, direction="decrease", cost_weight=1.0,
                unit="currency", currency=INR, default=54000, section="Vehicle & loan"),
    ),
)

# Insurance - Prudential Life Insurance Assessment (59,381 real underwriting applications).
# Values are anonymised and normalised by Prudential (0-1 scales, coded answers). Response 1-8 is the
# underwriting decision; the data shows 8 is the lowest-risk class. Target: Response 7 or 8 (low-risk classes).
INSURANCE_SCHEMA = Schema(
    mode="insurance",
    target="approved",
    title="Insurance",
    metric_label="Eligibility probability",
    positive_label="Likely low-risk class",
    negative_label="Likely higher-risk class",
    features=(
        Feature("age_norm", "Age (dataset scale 0-1)", "numeric", 0.0, 1.0, actionable=False, direction="none", unit="scale",
                default=0.4, section="Applicant", help="Normalised by the data provider: 0 = youngest, 1 = oldest applicant."),
        Feature("height_norm", "Height (dataset scale 0-1)", "numeric", 0.0, 1.0, actionable=False, direction="none", unit="scale",
                default=0.71, section="Applicant"),
        Feature("bmi_norm", "BMI (dataset scale 0-1)", "numeric", 0.0, 1.0, actionable=True, direction="decrease", cost_weight=2.5,
                max_change_frac=0.1, unit="scale", default=0.45, section="Health",
                help="Normalised body-mass index. Changes should follow medical advice."),
        Feature("medical_keywords", "Medical conditions flagged", "numeric", 0, 48, integer=True, actionable=False, direction="none",
                default=0, section="Health", help="Number of the 48 anonymised medical keywords present."),
        Feature("medical_keyword_3", "Medical keyword 3 present", "categorical", categories=("no", "yes"), actionable=False,
                direction="none", default="no", section="Health"),
        Feature("medical_history_4", "Medical history Q4", "categorical", categories=("1", "2"), actionable=False, direction="none",
                default="2", section="Medical history (coded)", help="Anonymised answer code from the source data."),
        Feature("medical_history_13", "Medical history Q13", "categorical", categories=("1", "2", "3"), actionable=False,
                direction="none", default="3", section="Medical history (coded)", help="Anonymised answer code from the source data."),
        Feature("medical_history_23", "Medical history Q23", "categorical", categories=("1", "2", "3"), actionable=False,
                direction="none", default="3", section="Medical history (coded)", help="Anonymised answer code from the source data."),
        Feature("medical_history_39", "Medical history Q39", "categorical", categories=("1", "2", "3"), actionable=False,
                direction="none", default="3", section="Medical history (coded)", help="Anonymised answer code from the source data."),
        Feature("family_history_4", "Family history 4 (dataset scale 0-1)", "numeric", 0.0, 1.0, actionable=False, direction="none",
                unit="scale", default=0.45, section="Medical history (coded)"),
        Feature("employment_info_1", "Employment info 1 (dataset scale 0-1)", "numeric", 0.0, 1.0, actionable=False, direction="none",
                unit="scale", default=0.06, section="Policy & employment"),
        Feature("product_info_4", "Product attribute 4 (dataset scale 0-1)", "numeric", 0.0, 1.0, actionable=False, direction="none",
                unit="scale", default=0.23, section="Policy & employment"),
    ),
)

SCHEMAS = {"vehicle_loan": VEHICLE_LOAN_SCHEMA, "insurance": INSURANCE_SCHEMA, "loan": LOAN_SCHEMA, "card": CARD_SCHEMA, "personal_loan": PERSONAL_LOAN_SCHEMA,
           "home_loan": HOME_LOAN_SCHEMA, "business_loan": BUSINESS_LOAN_SCHEMA}


def get_schema(mode: str) -> Schema:
    if mode not in SCHEMAS:
        raise ValueError(f"Unknown mode '{mode}'. Use one of {list(SCHEMAS)}")
    return SCHEMAS[mode]
