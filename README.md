# IntelliRecourse

AI-powered **financial eligibility and recourse platform** for six services (four operational). It predicts eligibility, explains the prediction with SHAP, generates diverse **feasible** counterfactuals with DiCE, ranks them into action plans, and uses a **local** LLM (Ollama) to explain the verified results in plain language.

> **Educational tool.** Personal, home, vehicle and business loans and insurance use real public datasets; Credit Card uses a clearly labelled synthetic demo model. Predictions are model estimates, not lending or insurance decisions. All data stays on your machine. No external APIs are called.

## Financial services

| Service | Status | Dataset | Target | Best model (test ROC-AUC / accuracy) |
|---|---|---|---|---|
| Personal Loan | Real data | Loan Approval Prediction, 4,269 rows, INR (`data/real/loan_approval_dataset.csv`) | approved / rejected | XGBoost 0.999 / 0.991 |
| Home Loan | Real data | Dream Housing Finance, 614 rows (`data/real/home_loan_dataset.csv`); gender and marital status excluded | Loan_Status Y/N | Logistic regression 0.856 / 0.870 |
| Vehicle Loan | Real | L&T two-wheeler loans (LTFS FinHack), random 60,000-row sample of 233,154; target = no default on first EMI | XGBoost | ROC-AUC 0.629 (weak signal); balanced threshold 77.4% |
| Business Loan | Real data | SBA 7(a) California subset, 2,102 loans (`data/real/sba_business_loans.csv`) | paid in full vs charged off | XGBoost 0.976 / 0.950 |
| Credit Card | Demo (synthetic) | `data/sample/credit_card_applications.csv` | approved (synthetic) | Logistic regression 0.864 / 0.780 |
| Insurance | Real | Prudential Life Insurance Assessment, 59,381 applications; target = underwriting risk class 7–8 | XGBoost | ROC-AUC 0.859, acc 0.773 |

Each service has its own schema (`intellirecourse/data/schema.py`), adapter (`data/adapters.py`), model bundle (`artifacts/models/<mode>_bundle.joblib`), feasibility rules and default ranking weights (`intellirecourse/services.py`).

Notes on the two newest services:

- **Vehicle Loan** predicts first-EMI repayment, not approval. Only about 22% of these loans defaulted, so a 50% cut-off would mark almost everyone positive. The model instead uses a balanced threshold (Youden's J) chosen on the training split and stored in the bundle (`decision_threshold()`). Bureau scores of 1–299 are "not scored" codes and are treated as no score; applicants without a score are never told to "raise" it. Branch, dealer, pincode and employee IDs are excluded.
- **Insurance** uses Prudential's anonymised, normalised fields (0–1 scales and coded answers), so inputs are shown on the dataset's own scale. Classes 7–8 counting as "eligible" is a modelling choice; InsuredInfo_6, suspected to encode gender, is excluded. Only BMI is actionable, so many applicants have no recommendation, and the app says so.

Notes: personal-loan approval depends almost entirely on the CIBIL score, which explains its very high scores. For business loans, loan term is the strongest predictor (long terms mostly mark real-estate-backed loans), so term is treated as fixed and never recommended; as a result few declined business applicants have a feasible plan.

## Ranking weights

Advanced settings → Ranking weights. Sliders are 0-100 and normalised to 100%; negative or non-finite weights are rejected and all-zero weights fall back to the service defaults. Weights only reorder options; they never change a model probability.

| Criterion | Computed as |
|---|---|
| Effort | Difficulty-weighted change relative to the realistic range (relative score, not money) |
| Approval improvement | The model's probability after the plan |
| Fewer changes | Number of changed factors |
| Smaller changes | Change size relative to each factor's full range |
| Reliability | Share of slight shortfalls that still keep the outcome |

Feasibility and actionability are hard filters (every option passed the feasibility engine and only actionable factors change), so they are not weights. Time is not ranked: only rough rule-of-thumb horizons exist for some factors, shown as "Rough time".

## Features

| Area | What it does |
|---|---|
| Data | Validates and cleans CSVs (type coercion, range clipping, missing values, unknown categories, duplicates). Ships synthetic demo datasets. |
| Models | Logistic Regression, Random Forest and XGBoost (falls back to sklearn HistGradientBoosting if XGBoost can't load). The best model by test ROC-AUC is saved together with its metrics. |
| Explainability | Local and global SHAP (tree/linear/permutation explainers), with one-hot columns summed back to each original feature. |
| Counterfactuals | DiCE (genetic/random) plus a constraint-aware random search. Every candidate is checked by the feasibility engine and scored again by the model. |
| Feasibility | Immutable features (age, education, history), allowed directions (income ↑, debt ↓, history ↑), realistic 6–18 month change ranges, and allowed category changes. |
| Ranking | Effort cost, number of changes, magnitude and robustness (approval still holds under small shortfalls). Weights are adjustable in the sidebar. |
| Action plans | Before/after comparison, checklist with rough time estimates, CSV export. |
| What-if | Live simulator for actionable features, with warnings when a change is unrealistic. |
| Credit card mode | Utilization and DTI analysis, paydown calculator, readiness score (0–100) with its factors shown, requested vs. estimated limit (regressor *only* when the data has `approved_limit`, plus a transparent baseline formula), card-specific action plan, an editable local card catalog, and suitable card *categories*. |
| LLM | Ollama (Qwen/Phi). Gets a fact sheet of values that were already computed. Any number not in the facts, or any approval guarantee, fails validation, and a deterministic template is shown instead. |
| Reports | Markdown/HTML report download, SQLite assessment history. |

## Quick start (macOS)

```bash
./setup.sh      # venv + deps + XGBoost OpenMP fix + sample data + model training
./run.sh        # opens http://localhost:8501
```

Manual setup:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash scripts/fix_xgboost_macos.sh          # only if `brew install libomp` isn't available
cp .env.example .env                       # then set IR_ADMIN_USERNAME / IR_ADMIN_PASSWORD
.venv/bin/python scripts/train_models.py
.venv/bin/python scripts/create_user.py --initial
.venv/bin/python -m streamlit run app.py
```

### Sign-in

The app opens on a login page; nothing else (dashboard, models, data) is shown until you sign in.

- **Initial account:** created on first start (or by `scripts/create_user.py --initial`) from `IR_ADMIN_USERNAME` / `IR_ADMIN_PASSWORD` in `.env`, only if that username does not exist yet. An existing account is never reset. After the first sign-in you may remove `IR_ADMIN_PASSWORD` from `.env`; the account stays in the database.
- **Change password:** sidebar → *Account settings* (current password required; other sessions are signed out).
- **Forgotten password:** run `.venv/bin/python scripts/create_user.py --reset <username>` on this computer. There is no email recovery.
- **More users:** `.venv/bin/python scripts/create_user.py`.

How it works (`intellirecourse/auth.py`):

| | |
|---|---|
| Storage | `users`, `login_attempts` and `auth_sessions` tables in the existing SQLite database (`data/intellirecourse.db`) |
| Passwords | bcrypt, cost 12; policy: 10-72 bytes, three of lowercase/uppercase/digits/symbols, must not contain the username |
| Sessions | random 256-bit token kept only in server memory (Streamlit session); the database stores its SHA-256 hash; 30 min idle and 8 h absolute expiry; logout and password changes revoke sessions |
| Brute force | 5 failures within 15 min lock that username for 15 min; unknown usernames get the same message, the same timing and the same lockout |
| Settings | `IR_SESSION_IDLE_MINUTES`, `IR_SESSION_MAX_HOURS`, `IR_LOGIN_MAX_FAILED`, `IR_LOGIN_WINDOW_MINUTES`, `IR_LOGIN_LOCKOUT_MINUTES` |

Reloading the browser tab starts a new Streamlit session, so you sign in again. Sessions are not stored in cookies, which keeps the token out of the browser.

### Local LLM (optional)

```bash
ollama serve                 # if not already running
ollama pull qwen2.5:1.5b     # or qwen3.5:4b / phi3:mini
```

Choose the model in the sidebar or set `OLLAMA_MODEL` in `.env`. Without Ollama, the app uses verified template explanations.

### Tests

```bash
.venv/bin/python -m pytest -q
```

The tests cover data cleaning, prediction, SHAP, constraints, counterfactual feasibility, ranking, credit card calculations, catalog matching, LLM grounding/fallback, SQLite and reports.

## Real dataset (included)

`data/real/loan_approval_dataset.csv` is the public **Loan Approval Prediction** dataset
(4,269 applications, originally on Kaggle; downloaded from
<https://github.com/cavinlobo/Loan-Approval-Prediction>). The loader recognises its columns
automatically (`intellirecourse/data/adapters.py`) and maps them to the loan schema:

| Dataset column | Schema feature |
|---|---|
| `no_of_dependents` | `dependents` |
| `education` (Graduate / Not Graduate) | `education` (bachelor / high_school) |
| `self_employed` (Yes / No) | `employment_type` (self_employed / salaried) |
| `income_annum`, `loan_amount` (INR) | `annual_income`, `loan_amount` (INR ÷ 100 ≈ USD) |
| `loan_term` (years) | `loan_term_months` (× 12) |
| `cibil_score` (300–900) | `credit_score` (rescaled to 300–850) |
| `bank_asset_value` | `savings` |
| residential + commercial + luxury assets | `collateral_value` |
| `loan_status` | `approved` |

Age, home ownership, years employed, monthly debt, late payments, inquiries and loan purpose are
not in this dataset; they are filled with defaults and have no effect on the trained model.

Train the loan model on it:

```bash
.venv/bin/python scripts/train_models.py --mode loan --data data/real/loan_approval_dataset.csv
```

Result (test split of 854 rows): XGBoost ROC-AUC 0.999, accuracy 0.991, F1 0.993
(Random Forest 0.997 / 0.977, Logistic Regression 0.973 / 0.911). Approval in this dataset
depends very strongly on the CIBIL score, which is why the scores are so high. The previous
synthetic loan model is kept in `artifacts/models/synthetic_backup/`.

## Using your own data

Upload a CSV in **Model & data (technical) → Retrain**, or run:

```bash
.venv/bin/python scripts/train_models.py --mode home_loan --data path/to/home_loans.csv
```

Modes: `personal_loan`, `home_loan`, `business_loan`, `card` (and the legacy synthetic `loan`). The columns must match the schema in `intellirecourse/data/schema.py`, or be in the bundled public dataset's format. The target is `approved` (1/0, yes/no, approved/rejected). If a few feature columns are missing, they are filled with defaults and flagged in the report. For card mode, an optional `approved_limit` column turns on the credit-limit regressor.

## Project structure

```
app.py                         Streamlit dashboard
intellirecourse/
  config.py                    paths, env settings, disclaimer
  data/schema.py               feature metadata: ranges, mutability, direction, cost
  data/synthetic.py            synthetic demo data generators (clearly labeled)
  data/loader.py               loading, validation, cleaning, applicant validation
  data/adapters.py             maps the public datasets (loan approval, home loan, SBA) to the schemas
  services.py                  the six services: dataset, status, default ranking weights
  models/train.py              training, evaluation, model selection, persistence
  models/predict.py            model loading (auto-train fallback) and prediction
  explain/shap_explainer.py    SHAP local/global/summary
  recourse/constraints.py      feasibility engine
  recourse/counterfactuals.py  DiCE + constrained search, validation and filtering
  recourse/ranking.py          cost/changes/magnitude/robustness ranking
  recourse/actions.py          before/after comparison, checklists
  credit/metrics.py            utilization, DTI, readiness score, limit estimation
  credit/catalog.py            editable card catalog, eligibility, recommendations
  credit/card_recourse.py      card-specific action plan
  llm/ollama_client.py         local Ollama client, prompts, template fallback
  llm/grounding.py             fact-sheet number and claim validation
  storage/db.py                SQLite history
  reports/report.py            Markdown/HTML reports
  ui_charts.py                 Plotly charts
data/sample/*.csv              synthetic sample datasets
data/real/*.csv                real public datasets (personal, home, business loans)
reports_out/                   saved reports (Markdown + HTML)
data/card_catalog.json         editable generic card catalog
scripts/train_models.py        CLI training
scripts/fix_xgboost_macos.sh   libomp workaround for XGBoost on macOS
tests/                         pytest suite
```

## Design notes and limitations

- **The LLM never predicts.** It only sees values that were already computed. `llm/grounding.py` rejects answers that contain numbers not in the fact sheet (unit variants such as ratio↔percent are allowed) or that claim a guaranteed or pre-approved outcome.
- **Realistic ranges** (`REALISTIC_RULES` in `constraints.py`) are conservative rules of thumb, e.g. income +30%, credit score +120 points, history +18 months. Edit them to fit your context.
- **Time estimates** in checklists are rough rules of thumb and are labeled as such.
- **Card recommendations** use generic categories from a local catalog with illustrative criteria. They are not offers.
- **Synthetic data** is generated from a hand-written risk model, so the model metrics only show that the pipeline works. They say nothing about real-world accuracy.
- Fairness: no protected attributes (gender, race, religion) are used. Age is kept as an immutable feature and is never recommended as a change.
