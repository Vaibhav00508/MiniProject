"""Downloadable Markdown / HTML reports built only from computed results."""
from __future__ import annotations

import html
import re
import time

import pandas as pd

from .. import config
from ..data.schema import get_schema
from ..recourse.actions import fmt_value


def _md_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_none_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |")
    return "\n".join(lines) + "\n"


def build_markdown(mode: str, applicant: dict, prediction: dict, shap_df: pd.DataFrame | None = None,
                   ranked: pd.DataFrame | None = None, checklist: list[dict] | None = None,
                   explanation: dict | None = None, credit: dict | None = None, model_info: dict | None = None) -> str:
    schema = get_schema(mode)
    title = schema.title or mode
    out = [f"# IntelliRecourse - {title} Assessment Report", "",
           f"_Generated {time.strftime('%Y-%m-%d %H:%M')}_", "",
           f"> **Disclaimer:** {config.DISCLAIMER}", ""]
    if prediction.get("is_synthetic"):
        out += ["> **SYNTHETIC DEMO MODEL** - trained on generated data, for demonstration only.", ""]
    out += ["## Decision (model estimate)",
            f"- Predicted outcome: **{schema.positive_label if prediction['approved'] else schema.negative_label}**",
            f"- {schema.metric_label}: **{prediction['probability'] * 100:.1f}%** (threshold {prediction['threshold'] * 100:.0f}%)",
            f"- Model: `{prediction.get('model_name')}`", ""]
    if model_info:
        out += [f"- Test ROC-AUC: {model_info.get('roc_auc', float('nan')):.3f}, accuracy: {model_info.get('accuracy', float('nan')):.3f}", ""]
    out += ["## Applicant profile", _md_table(pd.DataFrame(
        [{"Feature": f.label, "Value": fmt_value(f, applicant[f.name]), "Actionable": "yes" if f.actionable and f.direction != 'none' else "no"}
         for f in schema.features]))]
    if shap_df is not None and len(shap_df):
        t = shap_df.head(8)[["label", "shap", "effect"]].copy()
        t["shap"] = t["shap"].map(lambda x: f"{x:+.3f}")
        out += ["## Key factors (SHAP)", _md_table(t.rename(columns={"label": "Feature", "shap": "SHAP", "effect": "Effect"}))]
    if credit:
        cur = config.CURRENCY
        out += ["## Credit card metrics"]
        if credit.get("readiness_score") is not None:
            out.append(f"- **Readiness score**: {credit['readiness_score']}/100 ({credit.get('readiness_grade', '')})")
        if credit.get("utilization_pct") is not None:
            out.append(f"- **Credit utilization**: {credit['utilization_pct']}%")
        if credit.get("dti_pct") is not None:
            out.append(f"- **Debt-to-income**: {credit['dti_pct']}%")
        if credit.get("requested_limit") is not None and credit.get("estimated_limit") is not None:
            out.append(f"- **Requested vs estimated limit**: {cur}{credit['requested_limit']:,.0f} vs {cur}{credit['estimated_limit']:,.0f} ({credit.get('limit_status', '')})")
        if credit.get("card_actions"):
            out.append("- **Priority card actions**:")
            for act in credit["card_actions"]:
                out.append(f"  - {act}")
        out.append("")
    if ranked is not None and len(ranked):
        cols = ["rank", "probability", "n_changes", "cost", "robustness"]
        t = ranked[cols].head(5).copy()
        t["probability"] = (t["probability"] * 100).round(1).astype(str) + "%"
        t["cost"] = t["cost"].round(2)
        t["robustness"] = (t["robustness"] * 100).round(0).astype(int).astype(str) + "%"
        out += ["## Ranked recourse options", _md_table(t)]
    if checklist:
        out += ["## Action checklist (top option)"]
        for c in checklist:
            months = f" (~{c['est_months']} months, rough estimate)" if c.get("est_months") else ""
            out.append(f"- [ ] {c['action']}{months}" + (f" - {c['tip']}" if c.get("tip") else ""))
        out.append("")
    if explanation:
        src = "local LLM, grounding-validated" if explanation.get("source") == "llm" else "verified template"
        out += [f"## Plain-language explanation ({src})", explanation.get("text", ""), ""]
    return "\n".join(out)


def save_report(md: str, mode: str, label: str = "", directory=None) -> dict:
    """Write the report as Markdown and HTML into the reports folder; returns the file paths."""
    from pathlib import Path

    d = Path(directory or config.REPORT_DIR)
    d.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", (label or "").lower()).strip("-")[:40]
    stem = f"{time.strftime('%Y%m%d-%H%M%S')}_{mode}" + (f"_{slug}" if slug else "")
    md_path, html_path = d / f"{stem}.md", d / f"{stem}.html"
    md_path.write_text(md, encoding="utf-8")
    html_path.write_text(markdown_to_html(md), encoding="utf-8")
    return {"markdown": md_path, "html": html_path}


def list_saved_reports(directory=None) -> list[dict]:
    """Saved HTML reports, newest first: [{'path', 'name', 'mode', 'created'}]."""
    from pathlib import Path

    d = Path(directory or config.REPORT_DIR)
    out = []
    for p in sorted(d.glob("*.html"), reverse=True):
        parts = p.stem.split("_")
        created = parts[0] if parts else ""
        try:
            created = time.strftime("%Y-%m-%d %H:%M", time.strptime(parts[0], "%Y%m%d-%H%M%S"))
        except (ValueError, IndexError):
            pass
        out.append({"path": p, "name": p.name, "mode": "_".join(parts[1:3]) if len(parts) > 1 else "", "created": created})
    return out


def markdown_to_html(md: str) -> str:
    """Minimal, dependency-free Markdown -> HTML conversion for the report."""
    body, in_table, in_list = [], False, False
    for line in md.splitlines():
        esc = html.escape(line)
        esc = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc)
        esc = re.sub(r"(?<!\w)_([^_\n]+?)_(?!\w)", r"<em>\1</em>", esc)
        esc = re.sub(r"`(.+?)`", r"<code>\1</code>", esc)
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("-"):
                continue
            if not in_table:
                body.append("<table>")
                in_table = True
                body.append("<tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cells) + "</tr>")
            else:
                body.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            body.append("</table>")
            in_table = False
        stripped = line.lstrip()
        if stripped.startswith("- "):
            if not in_list:
                body.append("<ul>")
                in_list = True
            item_html = html.escape(stripped[2:])
            item_html = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", item_html)
            item_html = re.sub(r"(?<!\w)_([^_\n]+?)_(?!\w)", r"<em>\1</em>", item_html)
            item_html = re.sub(r"`(.+?)`", r"<code>\1</code>", item_html)
            if item_html.startswith("[ ] "):
                item_html = "&#9744; " + item_html[4:]
            body.append(f"<li>{item_html}</li>")
            continue
        if in_list:
            body.append("</ul>")
            in_list = False
        if line.startswith("# "):
            body.append(f"<h1>{esc[2:]}</h1>")
        elif line.startswith("## "):
            body.append(f"<h2>{esc[3:]}</h2>")
        elif line.startswith("> "):
            body.append(f"<blockquote>{esc[5:]}</blockquote>")
        elif line.strip():
            body.append(f"<p>{esc}</p>")
    if in_table:
        body.append("</table>")
    if in_list:
        body.append("</ul>")
    css = ("body{font-family:-apple-system,Segoe UI,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#1f2937}"
           "table{border-collapse:collapse;width:100%;margin:.5rem 0}td,th{border:1px solid #d1d5db;padding:4px 8px;font-size:14px}"
           "th{background:#f3f4f6}blockquote{border-left:4px solid #f59e0b;background:#fffbeb;margin:.5rem 0;padding:.5rem 1rem}")
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>IntelliRecourse Report</title><style>{css}</style></head><body>{''.join(body)}</body></html>"
