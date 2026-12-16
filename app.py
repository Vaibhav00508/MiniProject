"""IntelliRecourse - Streamlit front end.  Run:  streamlit run app.py

Workflow per service: applicant form -> model prediction -> SHAP explanation -> DiCE + constrained
counterfactuals -> feasibility filter -> ranking -> grounded local-LLM explanation -> what-if and reports.
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd
import streamlit as st

from intellirecourse import auth, config, services
from intellirecourse import ui_charts as charts
from intellirecourse.credit.card_recourse import card_action_plan
from intellirecourse.credit.catalog import PRIORITIES, load_catalog, recommend, save_catalog
from intellirecourse.credit.metrics import (debt_to_income, dti_band, estimate_limit, paydown_to_target, readiness_score,
                                            utilization, utilization_band)
from intellirecourse.data.loader import DataValidationError, clean
from intellirecourse.data.schema import get_schema
from intellirecourse.explain.shap_explainer import ShapExplainer
from intellirecourse.llm import ollama_client
from intellirecourse.models import predict as predict_mod
from intellirecourse.models.train import train_mode
from intellirecourse.recourse.actions import checklist, compare, fmt_value, lower_label
from intellirecourse.recourse.constraints import check, permitted_ranges
from intellirecourse.recourse.counterfactuals import generate_counterfactuals
from intellirecourse.recourse.ranking import CRITERIA, RankWeights, rank
from intellirecourse.reports.report import build_markdown, list_saved_reports, markdown_to_html, save_report
from intellirecourse.storage import db

st.set_page_config(page_title="IntelliRecourse", page_icon="◆", layout="wide")

# ---------------------------------------------------------------- styling
ICONS = {  # simple 24px line icons
    "personal": '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4 4-6 8-6s8 2 8 6"/>',
    "home": '<path d="M3 11l9-7 9 7"/><path d="M5 10v10h14V10"/><path d="M10 20v-6h4v6"/>',
    "vehicle": '<path d="M3 16v-4l2-5h14l2 5v4"/><path d="M3 16h18"/><circle cx="7" cy="17" r="2"/><circle cx="17" cy="17" r="2"/>',
    "business": '<rect x="3" y="7" width="18" height="13" rx="2"/><path d="M9 7V5a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/><path d="M3 13h18"/>',
    "card": '<rect x="2" y="5" width="20" height="14" rx="2"/><path d="M2 10h20"/><path d="M6 15h4"/>',
    "insurance": '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="M9 12l2 2 4-4"/>',
}

st.markdown("""
<style>
:root { --accent:#1e3a8a; --accent-hi:#1d4ed8; --ink:#0f172a; --muted:#475569; --line:#e2e8f0; --bg:#f4f7fb; }
html, body, [class*="css"] { font-family: Inter, -apple-system, "Segoe UI", Roboto, sans-serif; color: var(--ink); }
.block-container { padding-top: 1.75rem; padding-bottom: 2.5rem; max-width: 1180px; }
h1 { font-size: 1.55rem !important; font-weight: 650 !important; letter-spacing: -0.015em; color: var(--ink); }
h2 { font-size: 1.18rem !important; font-weight: 600 !important; color: var(--ink); }
h3 { font-size: 1.02rem !important; font-weight: 600 !important; color: var(--ink); }
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff;
    border: 1px solid var(--line) !important;
    border-radius: 8px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, .04);
}
[data-testid="stSidebar"] { background: #f8fafc; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .stButton button { justify-content: flex-start; border: none; background: transparent; min-height: 2.15rem; padding: .3rem .75rem; color: #334155; }
[data-testid="stSidebar"] .stButton button:hover { background: #eff6ff; color: var(--accent); }
[data-testid="stSidebar"] .stButton button > div { justify-content: flex-start; width: 100%; }
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.stButton) { margin-bottom: -0.6rem; }
.stButton button, .stDownloadButton button { border-radius: 6px; font-weight: 500; }
.stButton button[kind="primary"] { background: var(--accent); border-color: var(--accent); color: #ffffff; }
.stButton button[kind="primary"]:hover { background: var(--accent-hi); border-color: var(--accent-hi); color: #ffffff; }
[data-testid="stSidebar"] .stButton button[kind="primary"] { background: #e8eefc !important; border-color: transparent !important; color: var(--accent) !important; font-weight: 600; }
.ir-sub { color: var(--muted); margin-top: -0.55rem; margin-bottom: .9rem; font-size: .95rem; }
.ir-badge { display:inline-block; padding:2px 9px; border-radius:999px; font-size:11.5px; font-weight:600; letter-spacing:0.01em; }
.ir-real { background:#eff6ff; color:#1e40af; border:1px solid #bfdbfe; }
.ir-demo { background:#fffbeb; color:#92400e; border:1px solid #fde68a; }
.ir-off { background:#f1f5f9; color:#64748b; border:1px solid #e2e8f0; }
.ir-limit { background:#f8fafc; color:#334155; border:1px solid #cbd5e1; font-variant-numeric: tabular-nums; }
.ir-pos { background:#ecfdf5; color:#065f46; border:1px solid #a7f3d0; }
.ir-neg { background:#fef2f2; color:#991b1b; border:1px solid #fecaca; }
.ir-icon svg { width:26px; height:26px; stroke:var(--accent); fill:none; stroke-width:1.65; stroke-linecap:round; stroke-linejoin:round; }
.ir-card-top { display:flex; align-items:center; justify-content:space-between; margin-bottom:.3rem; }
.ir-card-title { font-weight:600; font-size:1.0rem; color:var(--ink); margin:.2rem 0 .25rem; }
.ir-card-desc { color:var(--muted); font-size:.875rem; line-height:1.45; min-height:2.7rem; margin-bottom:.5rem; }
.ir-big { font-size:2.0rem; font-weight:650; line-height:1.1; font-variant-numeric: tabular-nums; color:var(--ink); }
.ir-note { color:var(--muted); font-size:.81rem; }
.ir-brand-side { display:flex; align-items:center; gap:.55rem; margin-bottom:.1rem; }
.ir-brand-title { font-weight:700; font-size:1.08rem; color:var(--ink); letter-spacing:-0.01em; }
.ir-steps { display:grid; grid-template-columns:repeat(4, 1fr); gap:.5rem; margin:.15rem 0 1rem; }
.ir-step { background:#fff; border:1px solid var(--line); border-radius:6px; padding:.42rem .65rem; font-size:.78rem; color:var(--muted); font-weight:500; }
.ir-step-active { border-color:var(--accent); background:#eff6ff; color:var(--accent); font-weight:600; }
.ir-step-done { border-color:#cbd5e1; color:#0f172a; }
[data-testid="stHeaderActionElements"] { display:none; }
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- authentication gate
# Nothing below this block runs (no sidebar, no models, no data) until the session holds a valid login.
LOGO = ('<svg viewBox="0 0 24 24" width="34" height="34" fill="none" stroke="#1d4ed8" stroke-width="1.8" '
        'stroke-linecap="round" stroke-linejoin="round"><path d="M12 2l9 5v10l-9 5-9-5V7z"/><path d="M8 12l3 3 5-6"/></svg>')
ss = st.session_state


def do_logout(expired: bool = False):
    auth.logout(ss.get("auth_token"))
    ss.clear()  # drop the token and every piece of the previous user's working state
    if expired:
        ss["auth_notice"] = "Your session has expired. Sign in again."


def login_page():
    st.markdown("""<style>
    [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display:none; }
    .block-container { max-width: 430px; padding-top: 10vh; }
    .ir-brand { display:flex; align-items:center; gap:.6rem; font-weight:650; font-size:1.15rem; color:#0f172a; }
    .ir-login-h { font-size:1.45rem; font-weight:650; margin:1.25rem 0 .15rem; color:#0f172a; letter-spacing:-0.01em; }
    .ir-login-sub { color:#475569; margin-bottom:1.15rem; font-size:.92rem; }
    </style>""", unsafe_allow_html=True)
    st.markdown(f'<div class="ir-brand">{LOGO}<span>IntelliRecourse</span></div>'
                '<div class="ir-login-h">Welcome back</div>'
                '<div class="ir-login-sub">Sign in to access the Decision Support workspace · INR (₹)</div>', unsafe_allow_html=True)
    notice = ss.pop("auth_notice", None)
    if notice:
        st.info(notice)
    with st.form("login_form", border=True):
        username = st.text_input("Username", max_chars=64, autocomplete="username", placeholder="Enter your username")
        password = st.text_input("Password", type="password", max_chars=128, autocomplete="current-password",
                                 placeholder="Enter your password", help="Use the eye icon in the field to show or hide the password.")
        submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
    if submitted:
        with st.spinner("Signing in..."):
            result = auth.authenticate(username, password)
        del password
        if result.ok:
            for k in list(ss.keys()):  # start the signed-in session from a clean state (prevents state fixation)
                del ss[k]
            ss["auth_token"] = result.token
            st.rerun()
        elif result.locked_seconds:
            st.error(result.error)
        elif result.error == auth.GENERIC_ERROR:
            st.error(result.error)
        else:
            st.warning(result.error)
    if auth.count_users() == 0:
        st.caption("No account exists yet. Set IR_ADMIN_USERNAME and IR_ADMIN_PASSWORD in .env and restart, "
                   "or run `python scripts/create_user.py`.")
    st.markdown('<div class="ir-note" style="margin-top:1.25rem">Local workspace · authenticated session · data remains on this computer.</div>',
                unsafe_allow_html=True)


auth.init_db()
auth.ensure_initial_admin()  # creates the configured account once; never resets an existing one
current_user = auth.validate_session(ss.get("auth_token"))
if current_user is None:
    if ss.get("auth_token"):  # had a session that is now expired or revoked
        do_logout(expired=True)
    login_page()
    st.stop()


def badge(text: str, kind: str) -> str:
    return f'<span class="ir-badge ir-{kind}">{text}</span>'


STATUS_BADGE = {"real": ("Real dataset", "real"), "demo": ("Demo data", "demo"), "unavailable": ("Unavailable", "off")}
LIMIT_LABELS = {
    "personal_loan": "₹1L – ₹15L",
    "home_loan": "₹5L – ₹1Cr",
    "vehicle_loan": "₹10k – ₹40L",
    "business_loan": "₹3L – ₹2Cr",
    "credit_card": "₹15k – ₹8L",
    "insurance": "₹2L – ₹2Cr cover",
}


# ---------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading model...")
def get_bundle(mode: str, version: int):
    return predict_mod.load_bundle(mode)


@st.cache_resource(show_spinner="Preparing explanation engine...")
def get_explainer(mode: str, version: int):
    return ShapExplainer(get_bundle(mode, version))


@st.cache_data(show_spinner=False)
def get_global_importance(mode: str, version: int):
    ex = get_explainer(mode, version)
    return ex.global_importance(), ex.beeswarm_data()


@st.cache_data(ttl=30, show_spinner=False)
def ollama_status():
    return ollama_client.is_available()


# ---------------------------------------------------------------- navigation state
PAGES = ["Dashboard", "Financial Services", "Applicant Assessment", "Recourse Recommendations", "What-if Simulator",
         "Reports & History"]
TECH = "Model & Data"
ACCOUNT = "Account"
ss.setdefault("page", "Dashboard")
ss.setdefault("service", "personal_loan")
ss.setdefault("model_version", 0)


def go(page: str, service: str | None = None):
    ss.page = page
    if service:
        ss.service = service


service = services.get(ss.service)
status = services.status(service)
mode = service.mode if status != "unavailable" else None
schema = get_schema(mode) if mode else None

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f'<div class="ir-brand-side">{LOGO}<span class="ir-brand-title">IntelliRecourse</span></div>',
                unsafe_allow_html=True)
    st.caption("India Decision Support · INR (₹)")
    for p in PAGES:
        st.button(p, key=f"nav_{p}", on_click=go, args=(p,), type="primary" if ss.page == p else "secondary", width="stretch")
    st.divider()
    svc_ids = [s.id for s in services.SERVICES]
    svc_names = {s.id: s.name for s in services.SERVICES}
    picked_svc = st.selectbox("Current service", svc_ids, index=svc_ids.index(ss.service),
                              format_func=lambda sid: f"{svc_names[sid]} ({LIMIT_LABELS.get(sid, '')})",
                              key="sidebar_service_select")
    if picked_svc != ss.service:
        ss.service = picked_svc
        st.rerun()
    service = services.get(ss.service)
    status = services.status(service)
    mode = service.mode if status != "unavailable" else None
    schema = get_schema(mode) if mode else None

    with st.expander("Advanced settings"):
        dice_method = st.selectbox("Recommendation search method", ["genetic", "random"],
                                   help="DiCE search strategy. A constraint-aware search always runs as well.")
        n_cfs = st.slider("Number of recommendations", 1, 10, 5)

        st.markdown("**Ranking weights**")
        defaults = service.weights
        tips = {
            "cost": ("Effort", "How hard the changes are, using a difficulty weight per factor relative to what is realistic. "
                               "A relative score, not a money amount."),
            "improvement": ("Approval improvement", "How high the model's estimate is after the changes."),
            "changes": ("Fewer changes", "Prefer plans that change fewer factors."),
            "magnitude": ("Smaller changes", "Prefer smaller changes relative to each factor's full range."),
            "robustness": ("Reliability", "Prefer plans whose outcome still holds if you fall slightly short of a target."),
        }
        raw = {}
        for k in CRITERIA:
            wkey = f"w_{service.id}_{k}"
            ss.setdefault(wkey, int(defaults.get(k, 0)))
            raw[k] = st.slider(tips[k][0], 0, 100, step=5, key=wkey, help=tips[k][1])
        if sum(raw.values()) == 0:
            st.warning("All weights are zero; service defaults are used.")
            raw = dict(defaults)
        weights = RankWeights.from_dict(raw)
        pct = weights.as_percent()
        st.caption("Normalised: " + " · ".join(f"{tips[k][0]} {pct[k]:.0f}%" for k in CRITERIA))

        def _reset_weights():
            for k in CRITERIA:
                ss[f"w_{service.id}_{k}"] = int(defaults.get(k, 0))

        st.button("Reset weights to defaults", on_click=_reset_weights)
        st.caption("Feasibility and actionability are always enforced, so they are filters rather than weights. "
                   "Time is not ranked because only rough estimates exist for some factors.")

        st.markdown("**Explanations**")
        ok, models = ollama_status()
        use_llm = st.toggle("Use local LLM (Ollama)", value=ok and config.LLM_ENABLED, disabled=not ok)
        llm_model = config.OLLAMA_MODEL
        if ok and models:
            llm_model = st.selectbox("LLM model", models, index=models.index(config.OLLAMA_MODEL) if config.OLLAMA_MODEL in models else 0)
        else:
            st.caption(f"Ollama not reachable at {config.OLLAMA_HOST}; verified template explanations are used.")

    st.button("Model & data (technical)", key="nav_tech", on_click=go, args=(TECH,),
              type="primary" if ss.page == TECH else "secondary", width="stretch")
    st.divider()
    st.caption(f"Signed in as **{current_user.username}**")
    st.button("Account settings", key="nav_account", on_click=go, args=(ACCOUNT,),
              type="primary" if ss.page == ACCOUNT else "secondary", width="stretch")
    st.button("Log out", key="logout", on_click=do_logout, width="stretch")
    st.caption("Model estimates, not lending decisions. Data stays on this computer.")


# ---------------------------------------------------------------- assessment state for the selected service
def _key(f: str) -> str:
    return f"{mode}__{f}"


def _app_key() -> str:
    return f"{mode}_applicant"


def _coerce(f, v):
    return (int(round(float(v))) if f.integer else float(v)) if f.kind == "numeric" else str(v)


def set_profile(profile: dict, commit: bool = True):
    for f in schema.features:
        ss[_key(f.name)] = _coerce(f, profile[f.name])
    if commit:
        ss[_app_key()] = {f.name: ss[_key(f.name)] for f in schema.features}
    ss.pop(f"{mode}_recourse", None)
    ss.pop(f"{mode}_explanation", None)


def load_example(kind: str):
    X = bundle["train_sample"]
    p = predict_mod.predict_proba(bundle, X)
    t = predict_mod.decision_threshold(bundle)
    pool = X[p < t - 0.15] if kind == "declined" else X[p > t + (1 - t) * 0.4]
    set_profile((pool if len(pool) else X).sample(1).iloc[0].to_dict())


bundle = pred = applicant = app_hash = shap_df = loc = None
if mode:
    try:
        bundle = get_bundle(mode, ss.model_version)
    except Exception as e:  # model missing and dataset unusable
        bundle = None
        st.error(f"The {service.name} model could not be loaded: {e}")
    if bundle is not None:
        for f in schema.features:
            ss.setdefault(_key(f.name), _coerce(f, f.default))
        committed = ss.get(_app_key())
        if committed:
            try:
                pred = predict_mod.predict(mode, committed, bundle)
                applicant = pred.applicant
                app_hash = hashlib.md5(json.dumps(applicant, sort_keys=True, default=str).encode()).hexdigest()
                try:
                    loc = get_explainer(mode, ss.model_version).local(pd.DataFrame([applicant]))
                except Exception as e:
                    loc = {"available": False, "reason": str(e)}
                shap_df = loc["contributions"] if loc.get("available") else None
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                pred = None

rec_key = f"{mode}_recourse"


def service_header(title: str):
    st.title(title)
    if not mode:
        return
    label, kind = STATUS_BADGE[status]
    lim_tag = LIMIT_LABELS.get(service.id, "")
    lim_html = f"&nbsp;{badge(lim_tag, 'limit')}" if lim_tag else ""
    st.markdown(f'<div class="ir-sub">{service.name} &nbsp;{badge(label, kind)}{lim_html}</div>', unsafe_allow_html=True)
    if ss.page in ("Applicant Assessment", "Recourse Recommendations", "What-if Simulator", "Reports & History"):
        flow = [
            ("Applicant Assessment", "1. Profile & Score", pred is not None),
            ("Recourse Recommendations", "2. Action Plans", bool(ss.get(rec_key))),
            ("What-if Simulator", "3. What-if Simulator", False),
            ("Reports & History", "4. Reports & History", False),
        ]
        cells = []
        for pname, lbl, done in flow:
            cls = "ir-step ir-step-active" if ss.page == pname else ("ir-step ir-step-done" if done else "ir-step")
            cells.append(f'<div class="{cls}">{lbl}</div>')
        st.markdown('<div class="ir-steps">' + "".join(cells) + "</div>", unsafe_allow_html=True)
    if status == "demo":
        st.info("This service uses a demo model trained on India-calibrated synthetic INR data.")


def require_assessment() -> bool:
    if not mode or bundle is None:
        st.warning(f"{service.name} is not available. Choose another service.")
        st.button("View financial services", on_click=go, args=("Financial Services",))
        return False
    if pred is None:
        st.info("Complete an applicant assessment first.")
        st.button("Go to applicant assessment", on_click=go, args=("Applicant Assessment",), type="primary")
        return False
    return True


def ranked_options():
    """Rank stored counterfactuals with the current weights (re-ranks whenever weights change)."""
    rec = ss.get(rec_key)
    if not rec or rec["hash"] != app_hash:
        return rec, None
    wkey = tuple(round(v, 4) for v in weights.as_percent().values())
    if rec.get("wkey") != wkey:
        rec["ranked"] = rank(bundle, applicant, rec["res"]["counterfactuals"], weights)
        rec["wkey"] = wkey
    return rec, rec["ranked"]


def card_facts():
    if mode != "card" or applicant is None:
        return None
    rr, ll = readiness_score(applicant), estimate_limit(applicant, bundle)
    dti_v = debt_to_income(applicant["monthly_debt"], applicant["annual_income"])
    return {"readiness_score": rr["score"], "readiness_grade": rr["grade"],
            "utilization_pct": round(applicant["credit_utilization"] * 100, 1),
            "dti_pct": None if dti_v is None else round(dti_v * 100, 1),
            "requested_limit": round(ll["requested"]), "estimated_limit": round(ll["estimate"]), "limit_status": ll["status"],
            "card_actions": [i["action"] for i in card_action_plan(applicant, bundle)][:4]}


def best_option_facts():
    _, ranked = ranked_options()
    if ranked is None or ranked.empty:
        return None
    top = ranked.iloc[0]
    return {"probability_pct": round(float(top["probability"]) * 100, 1),
            "actions": [c["action"] for c in checklist(schema, applicant, {f: top[f] for f in schema.names})]}


def service_card(s, compact: bool = False):
    stt = services.status(s)
    label, kind = STATUS_BADGE[stt]
    lim_tag = LIMIT_LABELS.get(s.id, "")
    lim_html = badge(lim_tag, "limit") if lim_tag else ""
    is_cur = s.id == ss.service
    with st.container(border=True):
        st.markdown(f'<div class="ir-card-top"><div class="ir-icon"><svg viewBox="0 0 24 24">{ICONS[s.icon]}</svg></div>'
                    f'<div>{lim_html}</div></div>'
                    f'<div class="ir-card-title">{s.name} &nbsp;{badge(label, kind)}</div>'
                    + ("" if compact else f'<div class="ir-card-desc">{s.description}</div>'), unsafe_allow_html=True)
        if stt == "unavailable":
            if not compact:
                st.caption(s.unavailable_reason or "Dataset or model missing.")
            st.button("Not available", key=f"start_{s.id}_{compact}", disabled=True, width="stretch")
        else:
            st.button("Start assessment", key=f"start_{s.id}_{compact}", on_click=go, args=("Applicant Assessment", s.id),
                      type="primary" if is_cur and not compact else "secondary", width="stretch")


def number_widget(f, key=None, container=st, value=None):
    label = f"{f.label} ({f.currency or config.CURRENCY})" if f.unit == "currency" else (
        f"{f.label} ({f.unit})" if f.unit in ("yrs", "months") else f.label)
    kw = {"key": key} if key else {"value": value}
    if f.unit == "ratio":
        return container.slider(f.label, float(f.min), float(f.max), step=0.01, help=f.help or None, **kw)
    if f.integer:
        return container.number_input(label, int(f.min), int(f.max), step=1, help=f.help or None, **kw)
    step = 1000.0 if f.unit == "currency" and f.max >= 1e6 else (100.0 if f.unit == "currency" else 0.5)
    fmt = "%.0f" if f.unit == "currency" else "%.2f"
    return container.number_input(label, float(f.min), float(f.max), step=step, format=fmt, help=f.help or None, **kw)


def factor_lists(df: pd.DataFrame, n: int = 3):
    pos = df[df["shap"] > 0].head(n)
    neg = df[df["shap"] < 0].head(n)
    return pos, neg


def change_summary(row, limit: int = 3) -> str:
    parts = []
    for name in row["changed"][:limit]:
        f = schema.get(name)
        parts.append(f"{f.label}: {fmt_value(f, applicant[name])} → {fmt_value(f, row[name])}")
    more = len(row["changed"]) - limit
    return "; ".join(parts) + (f" (+{more} more)" if more > 0 else "")


# ================================================================ pages
page = ss.page

if page == "Dashboard":
    st.title("Welcome to IntelliRecourse")
    st.markdown('<div class="ir-sub">Check eligibility for financial services, see what drives the result, '
                'and get realistic steps to improve it.</div>', unsafe_allow_html=True)
    n_avail = sum(services.status(s) != "unavailable" for s in services.SERVICES)
    reports = list_saved_reports()
    try:
        n_assess = db.count_assessments()
    except Exception:
        n_assess = 0
    k1, k2, k3, k4 = st.columns([1, 1, 1, 1.2])
    for col, val, lab in ((k1, f"{n_avail}/{len(services.SERVICES)}", "Services available"),
                          (k2, n_assess, "Saved assessments"), (k3, len(reports), "Saved reports")):
        with col.container(border=True):
            st.markdown(f'<div class="ir-big">{val}</div><div class="ir-note">{lab}</div>', unsafe_allow_html=True)
    with k4.container(border=True):
        st.markdown("**New assessment**")
        st.button("Choose a service", on_click=go, args=("Financial Services",), type="primary", width="stretch")

    st.subheader("Financial services")
    cols = st.columns(3)
    for i, s in enumerate(services.SERVICES):
        with cols[i % 3]:
            service_card(s, compact=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Recent assessments")
        try:
            hist = db.list_assessments(limit=5)
        except Exception as e:
            hist = pd.DataFrame()
            st.error(f"History unavailable: {e}")
        if hist.empty:
            st.caption("No saved assessments yet.")
        else:
            names = {s.mode: s.name for s in services.SERVICES if s.mode}
            st.dataframe(pd.DataFrame({"Date": hist["created_at"], "Service": hist["mode"].map(lambda m: names.get(m, m)),
                                       "Label": hist["label"], "Estimate": (hist["probability"] * 100).round(1).astype(str) + "%"}),
                         hide_index=True, width="stretch")
    with right:
        st.subheader("Previous reports")
        if not reports:
            st.caption("No saved reports yet.")
        for r in reports[:5]:
            c1, c2 = st.columns([3, 1])
            c1.markdown(f"{r['created']} · {r['name'].split('_', 1)[-1].removesuffix('.html')}")
            c2.download_button("Download", r["path"].read_bytes(), r["name"], "text/html", key=f"dash_{r['name']}")

elif page == "Financial Services":
    st.title("Financial services")
    st.markdown('<div class="ir-sub">Select a service to start an assessment. Each service has its own data, model and rules.</div>',
                unsafe_allow_html=True)
    for group in ("Loans", "Other services"):
        st.subheader(group)
        items = [s for s in services.SERVICES if s.group == group]
        cols = st.columns(2)
        for i, s in enumerate(items):
            with cols[i % 2]:
                service_card(s)

elif page == "Applicant Assessment":
    service_header("Applicant assessment")
    if not mode or bundle is None:
        st.warning(service.unavailable_reason or f"{service.name} is not available.")
        st.button("Choose another service", on_click=go, args=("Financial Services",))
        st.stop()
    e1, e2, _ = st.columns([1, 1, 3])
    e1.button("Example: declined", on_click=load_example, args=("declined",), width="stretch")
    e2.button("Example: approved", on_click=load_example, args=("approved",), width="stretch")
    form_col, result_col = st.columns([1.1, 1], gap="large")
    with form_col:
        with st.form(f"form_{mode}", border=False):
            sections: dict[str, list] = {}
            for f in schema.features:
                sections.setdefault(f.section, []).append(f)
            for sec, feats in sections.items():
                with st.container(border=True):
                    st.markdown(f"**{sec}**")
                    cols = st.columns(2)
                    for i, f in enumerate(feats):
                        c = cols[i % 2]
                        if f.kind == "categorical":
                            c.selectbox(f.label, list(f.categories), key=_key(f.name),
                                        format_func=lambda v: v.replace("_", " ").capitalize(), help=f.help or None)
                        else:
                            number_widget(f, _key(f.name), c)
            submitted = st.form_submit_button("Assess eligibility", type="primary", width="stretch")
        if submitted:  # widgets already hold the values; only commit them
            ss[_app_key()] = {f.name: ss[_key(f.name)] for f in schema.features}
            ss.pop(rec_key, None)
            ss.pop(f"{mode}_explanation", None)
            st.rerun()
        fixed = [lower_label(schema.get(n).label) for n in schema.immutable]
        if fixed and len(fixed) > len(schema.actionable):
            can = ", ".join(lower_label(schema.get(n).label) for n in schema.actionable)
            st.caption(f"Only {can} can be suggested as changes; the other factors are used for the estimate but stay fixed.")
        elif fixed:
            st.caption(f"Fixed factors ({', '.join(fixed)}) are used for the estimate but never suggested as changes.")

    with result_col:
        if pred is None:
            with st.container(border=True):
                st.markdown("**Result**")
                st.caption("Fill in the form and select Assess eligibility.")
        else:
            with st.container(border=True):
                st.markdown(f"**{schema.metric_label}**")
                st.markdown(f'<div class="ir-big">{pred.probability * 100:.1f}%</div>', unsafe_allow_html=True)
                st.plotly_chart(charts.probability_bar(pred.probability, pred.threshold, schema.metric_label),
                                width="stretch", config={"displayModeBar": False})
                outcome = schema.positive_label if pred.approved else schema.negative_label
                st.markdown(badge(outcome, "pos" if pred.approved else "neg"), unsafe_allow_html=True)
                for msg in pred.issues:
                    st.warning(msg)
                if shap_df is not None:
                    pos, neg = factor_lists(shap_df)
                    lead = neg.iloc[0]["label"] if (not pred.approved and len(neg)) else (pos.iloc[0]["label"] if len(pos) else None)
                    if lead:
                        st.write(f"Primary factor influencing this estimate: **{lower_label(lead)}**.")
                st.caption("Model estimate only. Not a lending or underwriting decision.")

            if shap_df is not None:
                with st.container(border=True):
                    st.markdown("**What influenced the result**")
                    pos, neg = factor_lists(shap_df)
                    a, b = st.columns(2)
                    a.markdown("Working in your favour")
                    for _, r in pos.iterrows():
                        a.markdown(f"- {r['label']}: {fmt_value(schema.get(r['feature']), r['value']).capitalize()}")
                    if pos.empty:
                        a.caption("None")
                    b.markdown("Working against you")
                    for _, r in neg.iterrows():
                        b.markdown(f"- {r['label']}: {fmt_value(schema.get(r['feature']), r['value']).capitalize()}")
                    if neg.empty:
                        b.caption("None")
                    with st.expander("Technical explanation"):
                        st.plotly_chart(charts.shap_bar(loc["contributions"], loc["units"]), width="stretch")
                        st.caption(f"SHAP {loc['method']} explainer on the `{pred.model_name}` model · values in {loc['units']} · "
                                   "one-hot columns summed per factor.")
            elif loc and not loc.get("available"):
                st.info(f"Factor explanation unavailable: {loc.get('reason')}")

            if mode == "card":
                dti = debt_to_income(applicant["monthly_debt"], applicant["annual_income"])
                r = readiness_score(applicant)
                m1, m2, m3 = st.columns(3)
                m1.metric("Utilisation", f"{applicant['credit_utilization'] * 100:.0f}%", utilization_band(applicant["credit_utilization"]), delta_color="off")
                m2.metric("Debt-to-income", "n/a" if dti is None else f"{dti * 100:.0f}%", dti_band(dti), delta_color="off")
                m3.metric("Readiness", f"{r['score']}/100", r["grade"], delta_color="off")

            with st.container(border=True):
                st.markdown("**Plain-language explanation**")
                facts = ollama_client.build_facts(mode, pred.to_dict(), shap_df, best_option_facts(), card_facts(),
                                                  bool(bundle.get("is_synthetic")))
                if st.button("Explain this result"):
                    with st.spinner("Writing explanation..."):
                        if use_llm:
                            ss[f"{mode}_explanation"] = {"hash": app_hash, **ollama_client.explain(facts, llm_model)}
                        else:
                            ss[f"{mode}_explanation"] = {"hash": app_hash, "text": ollama_client.template_explanation(facts),
                                                         "source": "template", "validation": None, "model": None, "error": None}
                ex = ss.get(f"{mode}_explanation")
                if ex and ex["hash"] == app_hash:
                    st.markdown(ex["text"])
                    src = f"Local LLM ({ex['model']}), checked against computed results" if ex["source"] == "llm" else "Verified template"
                    st.caption(src)
                    with st.expander("Technical details"):
                        if ex.get("error"):
                            st.caption(ex["error"])
                        if ex.get("validation") and not ex["validation"]["valid"]:
                            st.caption(f"Rejected LLM output contained: {ex['validation']['unsupported_numbers'] + ex['validation']['forbidden']}")
                        st.json(facts)
            st.button("See recommendations", on_click=go, args=("Recourse Recommendations",), type="primary", width="stretch")

elif page == "Recourse Recommendations":
    service_header("Recourse recommendations")
    if not require_assessment():
        st.stop()
    if pred.approved:
        st.success(f"This profile is already assessed as: {schema.positive_label.lower()}. "
                   "You can still look for ways to strengthen it.")
    with st.expander("Options"):
        vary = st.multiselect("Factors that may change", schema.actionable, default=schema.actionable,
                              format_func=lambda n: schema.get(n).label)
        pr = permitted_ranges(schema, applicant)
        rows = []
        for f in schema.features:
            rng_ = pr.get(f.name)
            rows.append({"Factor": f.label, "Current": fmt_value(f, applicant[f.name]),
                         "Can change": "No" if rng_ is None else ("Increase only" if f.direction == "increase" else
                                                                 "Decrease only" if f.direction == "decrease" else "Yes"),
                         "Realistic range (6-18 months)": "—" if rng_ is None else (
                             ", ".join(v.replace("_", " ") for v in rng_) if f.kind == "categorical"
                             else f"{fmt_value(f, rng_[0])} → {fmt_value(f, rng_[1])}")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if st.button("Find recommendations", type="primary", disabled=not vary):
        with st.spinner("Searching for realistic changes and checking each one..."):
            try:
                res = generate_counterfactuals(bundle, applicant, k=n_cfs, method=dice_method, features_to_vary=vary)
                ss[rec_key] = {"hash": app_hash, "res": res}
            except Exception as e:
                st.error(f"Could not generate recommendations: {e}")
    rec, ranked = ranked_options()
    if rec and rec["hash"] != app_hash:
        st.info("The applicant profile changed. Select Find recommendations again.")
    if rec and ranked is not None:
        res = rec["res"]
        if ranked.empty:
            st.warning("No change within realistic limits reaches the threshold. Allow more factors to change, "
                       "or treat this as a longer-term plan.")
        else:
            ranked = ranked.head(n_cfs)
            months = []
            for _, r in ranked.iterrows():
                est = [c["est_months"] for c in checklist(schema, applicant, {f: r[f] for f in schema.names}) if c["est_months"]]
                months.append(f"~{max(est)} mo" if est else "—")
            table = pd.DataFrame({
                "Rank": ranked["rank"],
                "Suggested changes": ranked.apply(change_summary, axis=1).str.replace("_", " "),
                "Estimate after": (ranked["probability"] * 100).round(1),
                "Impact": ((ranked["probability"] - pred.probability) * 100).round(1),
                "Effort": ranked["cost"].round(2),
                "Reliability": (ranked["robustness"] * 100).round(0),
                "Est. time": months,
            })
            st.dataframe(table, hide_index=True, width="stretch", column_config={
                "Rank": st.column_config.NumberColumn(width="small"),
                "Estimate after": st.column_config.NumberColumn(format="%.1f%%", help=f"Model {schema.metric_label.lower()} after all changes in the plan."),
                "Impact": st.column_config.NumberColumn(format="%+.1f pts", help="Change in the model estimate, in percentage points."),
                "Effort": st.column_config.NumberColumn(help="Relative effort score (lower is easier). Not a money amount."),
                "Reliability": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%",
                                                               help="Share of slight shortfalls that still keep the outcome."),
                "Est. time": st.column_config.TextColumn(help="Rule-of-thumb horizon where one exists. Not a verified timeline."),
            })
            st.caption("All listed plans satisfy feasibility constraints (fixed factors unchanged, allowed direction, realistic range). "
                       "Ordered by: " + ", ".join(f"{tips[k][0].lower()} {v:.0f}%" for k, v in weights.as_percent().items() if v) +
                       f" · {res['rejected_infeasible']} candidate(s) removed as infeasible.")
            pick = st.selectbox("Plan details", ranked["rank"].tolist(), format_func=lambda r: f"Option {r}")
            row = ranked[ranked["rank"] == pick].iloc[0]
            cf = {f: row[f] for f in schema.names}
            c1, c2 = st.columns([1.2, 1], gap="large")
            with c1:
                with st.container(border=True):
                    st.markdown("**Changes in this plan**")
                    cmp = compare(schema, applicant, cf)
                    st.dataframe(cmp[cmp["changed"]][["label", "before", "after"]]
                                 .rename(columns={"label": "Factor", "before": "Current", "after": "Recommended"}),
                                 hide_index=True, width="stretch")
                    st.markdown("**Checklist**")
                    for i, item in enumerate(checklist(schema, applicant, cf)):
                        m = f" · about {item['est_months']} months (rough)" if item["est_months"] else ""
                        st.checkbox(f"{item['action']}{m}", key=f"chk_{mode}_{app_hash[:6]}_{pick}_{i}", help=item["tip"] or None)
            with c2:
                with st.container(border=True):
                    st.metric(f"{schema.metric_label} after changes", f"{row['probability'] * 100:.1f}%",
                              f"{(row['probability'] - pred.probability) * 100:+.1f} pts")
                    if any(schema.get(n).kind == "numeric" for n in row["changed"]):
                        st.plotly_chart(charts.before_after(cmp, applicant, cf, schema), width="stretch")
            st.download_button("Download recommendations (CSV)", ranked.drop(columns=["changed"]).to_csv(index=False).encode(),
                               f"{mode}_recommendations.csv", "text/csv")
            with st.expander("Technical details"):
                st.caption(f"Sources: {', '.join(res['sources'])}")
                for err in res["errors"]:
                    st.caption(err)

    if mode == "card":
        st.subheader("Credit card insights")
        dti = debt_to_income(applicant["monthly_debt"], applicant["annual_income"])
        r = readiness_score(applicant)
        with st.container(border=True):
            g1, g2, g3 = st.columns(3)
            g1.plotly_chart(charts.metric_gauge(applicant["credit_utilization"] * 100, "Credit utilisation",
                                                [(10, "#e8eefc"), (30, "#dbe4fb"), (50, "#fef3c7"), (100, "#fdecea")]), width="stretch")
            g2.plotly_chart(charts.metric_gauge(min((dti or 0) * 100, 100), "Debt-to-income",
                                                [(20, "#e8eefc"), (36, "#dbe4fb"), (43, "#fef3c7"), (100, "#fdecea")]), width="stretch")
            g3.plotly_chart(charts.metric_gauge(r["score"], "Readiness score", [(50, "#fdecea"), (65, "#fef3c7"), (80, "#dbe4fb"), (100, "#e8eefc")], suffix=""), width="stretch")
        with st.expander("Paydown calculator"):
            p1, p2, p3 = st.columns(3)
            bal = p1.number_input(f"Total card balance ({config.CURRENCY})", 0.0, 1e7, 0.0, 100.0, format="%.0f")
            lim_ = p2.number_input(f"Total card limit ({config.CURRENCY})", 0.0, 1e7, 0.0, 100.0, format="%.0f")
            tgt = p3.slider("Target utilisation", 0.05, 0.5, 0.3, 0.05)
            u = utilization(bal, lim_)
            if u is not None:
                st.write(f"Current utilisation **{u * 100:.1f}%** ({utilization_band(u)}). To reach {tgt * 100:.0f}%, pay down "
                         f"**{config.CURRENCY}{paydown_to_target(bal, lim_, tgt):,.0f}**.")
        with st.expander("Readiness score and credit limit"):
            c1, c2 = st.columns([1.3, 1])
            c1.plotly_chart(charts.readiness(r["factors"], r["score"]), width="stretch")
            c2.dataframe(r["factors"][["label", "weight", "points", "detail"]].rename(columns={"label": "Factor"}),
                         hide_index=True, width="stretch")
            c2.caption(f"Transparent rule set, grade {r['grade']}. Not a bureau score.")
            lim = estimate_limit(applicant, bundle)
            l1, l2 = st.columns([1.2, 1])
            l1.plotly_chart(charts.limit_compare(lim["requested"], lim["baseline"]["limit"], lim["model"], config.CURRENCY), width="stretch")
            l2.metric("Requested limit", f"{config.CURRENCY}{lim['requested']:,.0f}", lim["status"], delta_color="off")
            if lim["model"]:
                m = lim["model"]
                l2.caption(f"Model estimate {config.CURRENCY}{m['limit']:,.0f} (80% band {config.CURRENCY}{m['low']:,.0f}–"
                           f"{config.CURRENCY}{m['high']:,.0f}); test MAE {config.CURRENCY}{m['mae']:,.0f}, R² {m['r2']:.2f}.")
        with st.expander("Card action plan"):
            for item in card_action_plan(applicant, bundle):
                st.markdown(f"**{item['area']}**: {item['action']}  \n<span class='ir-note'>Basis: {item['basis']} · Target: {item['target']}</span>",
                            unsafe_allow_html=True)
        with st.expander("Suitable Indian credit cards"):
            st.caption("Indian bank credit-card catalog (local, editable, powered by creditparakh/indian-credit-cards). Indicative criteria only, not live offers.")
            prios = st.multiselect("Your priorities", list(PRIORITIES), default=["cashback", "low_fee"], format_func=PRIORITIES.get)
            try:
                catalog = load_catalog()
                recs = recommend(applicant, prios, catalog, r["score"])
                show = recs.copy()
                show["apr"] = (show["apr"] * 100).round(1).astype(str) + "%"
                show["annual_fee"] = show["annual_fee"].map(lambda v: f"{config.CURRENCY}{v:,.0f}")
                st.dataframe(show.drop(columns=["id"]), hide_index=True, width="stretch",
                             column_config={"meets_criteria": st.column_config.CheckboxColumn("Meets criteria"),
                                            "fit_score": st.column_config.ProgressColumn("Fit", min_value=0, max_value=100)})
                if st.toggle("Edit catalog"):
                    edited = st.data_editor(catalog, num_rows="dynamic", key="catalog_editor")
                    if st.button("Save catalog"):
                        save_catalog(edited)
                        st.success("Catalog saved.")
            except Exception as e:
                st.error(f"Card catalog error: {e}")

elif page == "What-if Simulator":
    service_header("What-if simulator")
    if not require_assessment():
        st.stop()
    st.caption("Simulation only. Changing values here does not change your saved assessment or any real decision.")
    sim = dict(applicant)
    with st.container(border=True):
        cols = st.columns(3)
        priority = ["credit_utilization", "on_time_payment_rate", "requested_limit"] if mode == "card" else []
        order = priority + [n for n in schema.actionable if n not in priority]
        for i, name in enumerate(order):
            f = schema.get(name)
            c = cols[i % 3]
            k = f"sim_{mode}_{name}_{app_hash[:6]}"
            if f.kind == "categorical":
                sim[name] = c.selectbox(f.label, list(f.categories), index=list(f.categories).index(applicant[name]), key=k,
                                        format_func=lambda v: v.replace("_", " ").capitalize())
            elif f.unit == "ratio":
                sim[name] = c.slider(f.label, float(f.min), float(f.max), float(applicant[name]), 0.01, key=k)
            else:
                lo, hi = float(f.min), float(f.max)
                if f.unit == "currency":
                    hi = float(min(f.max, max(applicant[name] * 3, applicant[name] + 0.1 * f.span)))
                cur = f.currency or config.CURRENCY
                if f.integer:
                    sim[name] = c.slider(f.label, int(lo), int(hi), int(applicant[name]), key=k)
                else:
                    step = max(1.0, round((hi - lo) / 200, -2)) if f.unit == "currency" else 0.5
                    sim[name] = c.slider(f.label + (f" ({cur})" if f.unit == "currency" else ""), lo, hi, float(applicant[name]),
                                         step=step, key=k)
    sp = predict_mod.predict(mode, sim, bundle)
    a, b_ = st.columns(2, gap="large")
    with a.container(border=True):
        st.markdown(f"**Simulated {schema.metric_label.lower()}**")
        st.markdown(f'<div class="ir-big">{sp.probability * 100:.1f}%</div>', unsafe_allow_html=True)
        st.plotly_chart(charts.probability_bar(sp.probability, sp.threshold, schema.metric_label),
                        width="stretch", config={"displayModeBar": False})
        st.markdown(badge(schema.positive_label if sp.approved else schema.negative_label, "pos" if sp.approved else "neg")
                    + f' &nbsp;<span class="ir-note">{(sp.probability - pred.probability) * 100:+.1f} pts vs current</span>',
                    unsafe_allow_html=True)
    with b_.container(border=True):
        fr = check(schema, applicant, sim, repair=False)
        if fr.violations:
            st.warning("Beyond realistic short-term limits: " + "; ".join(fr.violations))
        else:
            st.markdown("All simulated changes are within realistic limits.")
        if mode == "card":
            r2, l2 = readiness_score(sim), estimate_limit(sim, bundle)
            st.metric("Readiness score", f"{r2['score']}/100", f"{r2['score'] - readiness_score(applicant)['score']:+.1f}")
            st.metric("Estimated affordable limit", f"{config.CURRENCY}{l2['estimate']:,.0f}", l2["status"], delta_color="off")

elif page == "Reports & History":
    service_header("Reports & history")
    names = {s.mode: s.name for s in services.SERVICES if s.mode}
    if mode and bundle is not None and pred is not None:
        rec, ranked = ranked_options()
        ranked_now = ranked.head(n_cfs) if ranked is not None else None
        chk = None
        if ranked_now is not None and not ranked_now.empty:
            top = ranked_now.iloc[0]
            chk = checklist(schema, applicant, {f: top[f] for f in schema.names})
        ex = ss.get(f"{mode}_explanation")
        md = build_markdown(mode, applicant, pred.to_dict(), shap_df, ranked_now, chk,
                            ex if ex and ex["hash"] == app_hash else None, card_facts(), bundle["metrics"][bundle["model_name"]])
        with st.container(border=True):
            st.markdown(f"**Current assessment · {service.name}**")
            c1, c2, c3 = st.columns([1.4, 1, 1])
            label = c1.text_input("Label", placeholder="e.g. Applicant A, March", label_visibility="collapsed")
            if c2.button("Save assessment and report", type="primary", width="stretch"):
                try:
                    aid = db.save_assessment(mode, applicant, pred.to_dict(), best_option_facts(), label)
                    paths = save_report(md, mode, label or f"assessment-{aid}")
                    st.success(f"Saved assessment #{aid} and report {paths['html'].name}.")
                except Exception as e:
                    st.error(f"Could not save: {e}")
            c3.download_button("Download report (HTML)", markdown_to_html(md), f"intellirecourse_{mode}_report.html", "text/html",
                               width="stretch")
            with st.expander("Preview report"):
                st.markdown(md)
                st.download_button("Download Markdown", md, f"intellirecourse_{mode}_report.md", "text/markdown")
    else:
        st.caption("Complete an assessment to create a report.")

    st.subheader("Assessment history")
    try:
        hist = db.list_assessments(limit=200, include_best_option=True)
        if hist.empty:
            st.caption("No saved assessments yet.")
        else:
            svc_filter = st.selectbox("Service", ["All"] + sorted(hist["mode"].unique()),
                                      format_func=lambda m: names.get(m, m) if m != "All" else "All services")
            h = hist if svc_filter == "All" else hist[hist["mode"] == svc_filter]

            def _top(js):
                if not js:
                    return "—"
                b = json.loads(js)
                return f"{b.get('probability_pct')}%: " + "; ".join(b.get("actions", [])[:2])

            st.dataframe(pd.DataFrame({"#": h["id"], "Date": h["created_at"], "Service": h["mode"].map(lambda m: names.get(m, m)),
                                       "Label": h["label"], "Estimate": (h["probability"] * 100).round(1).astype(str) + "%",
                                       "Data": h["is_synthetic"].map({1: "demo", 0: "real"}),
                                       "Top recommendation": h["best_option_json"].map(_top)}), hide_index=True, width="stretch")
            hc1, hc2, hc3 = st.columns([1, 1, 1])
            pick = hc1.selectbox("Open a saved assessment", h["id"].tolist(), format_func=lambda i: f"#{i}")

            def _reload(aid: int):
                r_ = db.get_assessment(int(aid))
                s_ = services.by_mode(r_["mode"]) if r_ else None
                if not s_:
                    return
                ss.service = s_.id
                sch = get_schema(r_["mode"])
                for f in sch.features:
                    if f.name in r_["applicant"]:
                        ss[f"{r_['mode']}__{f.name}"] = _coerce(f, r_["applicant"][f.name])
                ss[f"{r_['mode']}_applicant"] = {f.name: ss[f"{r_['mode']}__{f.name}"] for f in sch.features}
                ss.pop(f"{r_['mode']}_recourse", None)
                ss.page = "Applicant Assessment"

            hc2.button("Open", on_click=_reload, args=(pick,), width="stretch")
            with hc3.popover("Clear history", width="stretch"):
                st.write("Delete all saved assessments? This cannot be undone.")
                if st.button("Delete all", type="primary"):
                    db.clear_history()
                    st.rerun()
    except Exception as e:
        st.error(f"History unavailable: {e}")

    st.subheader("Saved reports")
    reports = list_saved_reports()
    if not reports:
        st.caption("No saved reports yet.")
    for r in reports[:20]:
        c1, c2 = st.columns([4, 1])
        c1.markdown(f"{r['created']} · {r['name']}")
        c2.download_button("Download", r["path"].read_bytes(), r["name"], "text/html", key=f"rep_{r['name']}", width="stretch")

elif page == ACCOUNT:
    st.title("Account settings")
    with st.container(border=True):
        st.markdown(f"**Username:** {current_user.username}")
        st.caption(f"Account created {current_user.created_at} · last sign-in {current_user.last_login_at or '-'}")
    with st.container(border=True):
        st.subheader("Change password")
        with st.form("change_password", clear_on_submit=True, border=False):
            cur_pw = st.text_input("Current password", type="password", autocomplete="current-password")
            new_pw = st.text_input("New password", type="password", autocomplete="new-password",
                                   help=f"At least {auth.MIN_PASSWORD_LEN} characters, three of: lowercase, uppercase, "
                                        "digits, symbols. Must not contain your username.")
            new_pw2 = st.text_input("Confirm new password", type="password", autocomplete="new-password")
            change = st.form_submit_button("Update password", type="primary")
        if change:
            with st.spinner("Updating..."):
                err = auth.change_password(current_user.id, cur_pw, new_pw, new_pw2, keep_token=ss.get("auth_token"))
            del cur_pw, new_pw, new_pw2
            if err:
                st.error(err)
            else:
                st.success("Password updated. Other signed-in sessions have been signed out.")
    st.button("Log out", key="logout_account", on_click=do_logout)

elif page == TECH:
    st.title("Model & data")
    st.markdown('<div class="ir-sub">Technical information for administrators.</div>', unsafe_allow_html=True)
    rows = []
    for s in services.SERVICES:
        stt = services.status(s)
        meta = {}
        if s.mode:
            mp = config.MODEL_DIR / f"{s.mode}_metrics.json"
            if mp.exists():
                meta = json.loads(mp.read_text())
        best = meta.get("model_name")
        rows.append({"Service": s.name, "Status": STATUS_BADGE[stt][0], "Model": best or "—",
                     "Test ROC-AUC": round(meta["metrics"][best]["roc_auc"], 3) if best else None,
                     "Test accuracy": round(meta["metrics"][best]["accuracy"], 3) if best else None,
                     "Rows (train/test)": f"{meta['n_train']}/{meta['n_test']}" if meta else "—"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader(service.name)
    if not mode or bundle is None:
        st.warning(service.unavailable_reason or "No model available for this service.")
        st.stop()
    st.markdown(f"**Data:** {service.source}  \n**Outcome:** {service.outcome_note}")
    met = bundle["metrics"]
    st.caption(f"Selected model `{bundle['model_name']}` (best test ROC-AUC) · trained {bundle['trained_at']} · "
               f"train/test {bundle['n_train']}/{bundle['n_test']}" + ("" if bundle.get("has_xgboost") else " · XGBoost unavailable")
               + (f" · decision threshold {bundle['threshold'] * 100:.1f}% (balanced on training data; the outcome is "
                  f"imbalanced, so 50% would classify almost everyone as positive)" if bundle.get("threshold") is not None else ""))
    st.dataframe(pd.DataFrame([{"model": k, **{m: round(v[m], 3) for m in ("roc_auc", "accuracy", "precision", "recall", "f1")},
                                "train_s": v["train_seconds"]} for k, v in met.items()]), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.plotly_chart(charts.roc(met), width="stretch")
    c2.plotly_chart(charts.confusion(met[bundle["model_name"]]["confusion_matrix"]), width="stretch")
    try:
        gi, bs = get_global_importance(mode, ss.model_version)
        c1, c2 = st.columns(2)
        c1.plotly_chart(charts.global_importance(gi), width="stretch")
        c2.plotly_chart(charts.beeswarm(bs), width="stretch")
    except Exception as e:
        st.info(f"Global SHAP unavailable: {e}")
    with st.expander("Data cleaning report"):
        st.json({k: v for k, v in bundle.get("data_report", {}).items() if v})
    with st.expander("Training data sample"):
        st.dataframe(bundle["train_sample"].head(200), height=250)
        st.caption(f"Positive outcome rate {bundle.get('approval_rate', float('nan')) * 100:.1f}%.")
    with st.expander("Retrain"):
        st.caption(f"Columns: {', '.join(schema.names)}, plus target `{schema.target}` (1/0, yes/no). "
                   "The bundled public dataset format for this service is also recognised. Processed locally.")
        up = st.file_uploader("Upload CSV", type="csv", key=f"upload_{mode}")
        if up is not None and st.button("Validate and retrain"):
            try:
                df_u, rep_u = clean(pd.read_csv(up), schema)
                with st.spinner("Training..."):
                    train_mode(mode, df=df_u, report=rep_u)
                predict_mod.clear_cache()
                ss.model_version += 1
                ss.pop(rec_key, None)
                st.success(f"Retrained on {rep_u.rows_out} rows.")
                st.rerun()
            except (DataValidationError, ValueError) as e:
                st.error(f"Dataset rejected: {e}")
            except Exception as e:
                st.error(f"Training failed: {e}")
        if st.button("Retrain on the bundled dataset"):
            with st.spinner("Training..."):
                train_mode(mode)
            predict_mod.clear_cache()
            ss.model_version += 1
            ss.pop(rec_key, None)
            st.rerun()
