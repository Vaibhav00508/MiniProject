"""Plotly chart builders used by the Streamlit app."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

GREEN, RED, AMBER, BLUE, GREY = "#059669", "#dc2626", "#d97706", "#1e3a8a", "#94a3b8"
ACCENT, NEG, MUTED, INK = "#1e3a8a", "#b42318", "#e2e8f0", "#0f172a"
GRID = "#f1f5f9"
FONT = dict(family='Inter, -apple-system, "Segoe UI", Roboto, sans-serif', color=INK, size=13)
_TRANSPARENT = dict(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")


def probability_bar(prob: float, threshold: float, label: str = "Approval probability") -> go.Figure:
    """Minimal horizontal probability bar with the decision threshold marked."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[100], y=[""], orientation="h", marker_color=MUTED, hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Bar(x=[prob * 100], y=[""], orientation="h", marker_color=GREEN if prob >= threshold else NEG,
                         hovertemplate=f"{label}: %{{x:.1f}}%<extra></extra>", showlegend=False))
    fig.add_vline(x=threshold * 100, line=dict(color=INK, width=2, dash="dot"))
    fig.add_annotation(x=threshold * 100, y=1, yref="paper", text=f"threshold {threshold * 100:.0f}%", showarrow=False,
                       yanchor="bottom", font=dict(size=11, color="#475569"))
    fig.update_layout(barmode="overlay", height=108, margin=dict(l=4, r=12, t=24, b=28), font=FONT, **_TRANSPARENT,
                      xaxis=dict(range=[0, 100], ticksuffix="%", showgrid=False, fixedrange=True),
                      yaxis=dict(visible=False, fixedrange=True))
    return fig


def gauge(prob: float, threshold: float, title: str = "Approval probability") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100, number={"suffix": "%", "valueformat": ".1f"},
        title={"text": title},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": GREEN if prob >= threshold else RED},
               "steps": [{"range": [0, threshold * 100], "color": "#fee2e2"}, {"range": [threshold * 100, 100], "color": "#dcfce7"}],
               "threshold": {"line": {"color": "black", "width": 3}, "value": threshold * 100}}))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def shap_bar(df: pd.DataFrame, units: str, top: int = 10) -> go.Figure:
    d = df.head(top).iloc[::-1]
    fig = go.Figure(go.Bar(x=d["shap"], y=d["label"] + " = " + d["value"].astype(str), orientation="h",
                           marker_color=[ACCENT if v > 0 else NEG for v in d["shap"]],
                           hovertemplate="%{y}<br>SHAP %{x:.3f}<extra></extra>"))
    fig.update_layout(title=f"SHAP contributions ({units})", height=90 + 32 * len(d), margin=dict(l=10, r=14, t=44, b=46),
                      xaxis_title="← lowers the estimate | raises the estimate →", font=FONT, **_TRANSPARENT,
                      xaxis=dict(gridcolor=GRID, zerolinecolor="#cbd5e1"))
    return fig


def global_importance(df: pd.DataFrame) -> go.Figure:
    d = df.iloc[::-1]
    fig = go.Figure(go.Bar(x=d["mean_abs_shap"], y=d["label"], orientation="h", marker_color=BLUE))
    fig.update_layout(title="Global feature importance (mean |SHAP|)", height=80 + 28 * len(d),
                      margin=dict(l=10, r=14, t=44, b=30), font=FONT, **_TRANSPARENT,
                      xaxis=dict(gridcolor=GRID))
    return fig


def beeswarm(df: pd.DataFrame) -> go.Figure:
    order = df.groupby("feature")["shap"].apply(lambda s: s.abs().mean()).sort_values().index.tolist()
    fig = px.scatter(df, x="shap", y="feature", color="norm_value", color_continuous_scale="RdBu_r", opacity=0.65,
                     category_orders={"feature": order[::-1]}, labels={"norm_value": "feature value (low→high)"})
    fig.update_traces(marker=dict(size=5))
    fig.update_layout(title="SHAP summary (each dot = one training applicant)", height=95 + 30 * len(order),
                      margin=dict(l=10, r=14, t=44, b=36), font=FONT, **_TRANSPARENT,
                      xaxis=dict(gridcolor=GRID, zerolinecolor="#cbd5e1"))
    return fig


def roc(metrics: dict) -> go.Figure:
    fig = go.Figure()
    for name, m in metrics.items():
        fig.add_trace(go.Scatter(x=m["roc_curve"]["fpr"], y=m["roc_curve"]["tpr"], mode="lines",
                                 line=dict(width=2.3), name=f"{name} (AUC {m['roc_auc']:.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=GREY), showlegend=False))
    fig.update_layout(title="ROC curves (held-out test set)", xaxis_title="False positive rate", yaxis_title="True positive rate",
                      height=380, margin=dict(l=12, r=12, t=46, b=46), font=FONT, **_TRANSPARENT,
                      xaxis=dict(gridcolor=GRID), yaxis=dict(gridcolor=GRID),
                      legend=dict(orientation="h", yanchor="bottom", y=-0.28))
    return fig


def confusion(cm: list) -> go.Figure:
    fig = px.imshow(cm, text_auto=True, x=["Pred reject", "Pred approve"], y=["Actual reject", "Actual approve"],
                    color_continuous_scale="Blues")
    fig.update_layout(title="Confusion matrix", height=340, margin=dict(l=12, r=12, t=46, b=36),
                      coloraxis_showscale=False, font=FONT, **_TRANSPARENT)
    return fig


def before_after(compare_df: pd.DataFrame, original: dict, cf: dict, schema) -> go.Figure:
    from .recourse.actions import fmt_value

    names = [r["feature"] for _, r in compare_df.iterrows() if r["changed"] and schema.get(r["feature"]).kind == "numeric"]
    if not names:
        return go.Figure()
    labels = [schema.get(n).label for n in names]
    pct_span = [((float(cf[n]) - float(original[n])) / schema.get(n).span) * 100 for n in names]
    texts = [f"{fmt_value(schema.get(n), original[n])} → {fmt_value(schema.get(n), cf[n])}" for n in names]
    fig = go.Figure(go.Bar(x=pct_span, y=labels, orientation="h", marker_color=[GREEN if p > 0 else AMBER for p in pct_span],
                           text=texts, textposition="auto"))
    fig.update_layout(title="Required change (% of feature range)", height=110 + 44 * len(names),
                      margin=dict(l=10, r=14, t=44, b=50), xaxis_title="% of feature range", font=FONT, **_TRANSPARENT,
                      xaxis=dict(gridcolor=GRID, zerolinecolor="#cbd5e1"))
    return fig


def readiness(factors: pd.DataFrame, score: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(y=factors["label"], x=factors["points"], orientation="h", name="Points earned", marker_color=GREEN,
                         text=factors["points"], textposition="inside"))
    fig.add_trace(go.Bar(y=factors["label"], x=factors["weight"] - factors["points"], orientation="h", name="Points missing",
                         marker_color=MUTED))
    fig.update_layout(barmode="stack", title=f"Credit readiness score: {score}/100", height=330,
                      margin=dict(l=10, r=12, t=44, b=36), font=FONT, **_TRANSPARENT,
                      legend=dict(orientation="h", yanchor="bottom", y=-0.18))
    return fig


def limit_compare(requested: float, baseline: float, model: dict | None, currency: str) -> go.Figure:
    x = ["Requested", "Baseline estimate"]
    y = [requested, baseline]
    colors = [AMBER, BLUE]
    err = [0, 0]
    if model:
        x.append("Model estimate")
        y.append(model["limit"])
        colors.append(GREEN)
        err.append(model["high"] - model["limit"])
    fig = go.Figure(go.Bar(x=x, y=y, marker_color=colors, text=[f"{currency}{v:,.0f}" for v in y], textposition="outside",
                           error_y=dict(type="data", array=err, visible=bool(model))))
    fig.update_layout(title="Requested vs estimated affordable limit", height=350,
                      margin=dict(l=12, r=12, t=46, b=36), font=FONT, **_TRANSPARENT,
                      yaxis=dict(gridcolor=GRID))
    return fig


def metric_gauge(value: float, title: str, bands: list[tuple[float, str]], maxv: float = 100, suffix: str = "%") -> go.Figure:
    steps, lo = [], 0
    for hi, color in bands:
        steps.append({"range": [lo, hi], "color": color})
        lo = hi
    fig = go.Figure(go.Indicator(mode="gauge+number", value=value, number={"suffix": suffix, "valueformat": ".0f"}, title={"text": title},
                                 gauge={"axis": {"range": [0, maxv]}, "bar": {"color": INK}, "steps": steps}))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=50, b=10), font=FONT, **_TRANSPARENT)
    return fig
