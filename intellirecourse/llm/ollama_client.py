"""Local Ollama integration. Explains validated results; never predicts or invents values.

If Ollama is unavailable or its answer fails grounding validation, a deterministic
template explanation built only from the facts is returned instead.
"""
from __future__ import annotations

import json
import re

import requests

from .. import config
from .grounding import validate_output

SYSTEM_PROMPT = """You are a careful assistant that explains credit decision-support results in plain, friendly language.
STRICT RULES:
- Use ONLY the facts in the JSON provided. Do NOT calculate, estimate, or invent any number.
- Only mention numbers that appear exactly in the facts. If unsure, describe without numbers.
- Never say approval is guaranteed or that a bank has approved anything. Results are model estimates.
- If the data is synthetic, say the results are a demo based on synthetic data.
- The decision is a MODEL ESTIMATE, not a bank decision. Say "the model estimates", never "denied" or "approved by".
- Factors marked "hurts" lower the estimate; factors marked "helps" raise it. Do not swap them.
- The actions in best_option must ALL be done together; never present them as alternatives.
- Never suggest changing anything listed in fixed_factors (for example education, age or location). Only
  recommend the actions in best_option, or say that the recommendations page lists realistic changes.
- Keep it under 180 words. Use short paragraphs or bullet points. No markdown headings."""


def is_available(timeout: float = 2.0) -> tuple[bool, list[str]]:
    try:
        r = requests.get(f"{config.OLLAMA_HOST}/api/tags", timeout=timeout)
        r.raise_for_status()
        return True, [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return False, []


def _chat(model: str, prompt: str, temperature: float = 0.2) -> str:
    r = requests.post(f"{config.OLLAMA_HOST}/api/chat", timeout=config.OLLAMA_TIMEOUT, json={
        "model": model, "stream": False, "think": False,
        "options": {"temperature": temperature, "num_predict": 400},
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
    })
    r.raise_for_status()
    text = r.json().get("message", {}).get("content", "")
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def template_explanation(facts: dict) -> str:
    """Deterministic, fully grounded explanation used as fallback."""
    lines = []
    service = facts.get("service") or ("credit card" if facts.get("mode") == "card" else "loan")
    dec = facts.get("decision", {})
    labels = facts.get("outcome_labels") or {}
    status = (labels.get("positive") or "likely to be approved") if dec.get("approved") else (labels.get("negative") or "likely to be rejected")
    metric = (labels.get("metric") or "approval probability").lower()
    lines.append(f"Based on the model, this {service.lower()} application is assessed as: {status.lower()} "
                 f"(estimated {metric} {dec.get('probability_pct')}%).")
    if facts.get("top_factors"):
        pos = [f["label"] for f in facts["top_factors"] if f["direction"] == "raises approval"][:3]
        neg = [f["label"] for f in facts["top_factors"] if f["direction"] == "lowers approval"][:3]
        if neg:
            lines.append("Factors pulling the result down: " + ", ".join(neg) + ".")
        if pos:
            lines.append("Factors helping: " + ", ".join(pos) + ".")
    if facts.get("best_option"):
        lines.append(f"The top-ranked improvement plan (estimated approval probability {facts['best_option']['probability_pct']}%) involves:")
        lines += [f"- {a}" for a in facts["best_option"]["actions"]]
    if facts.get("credit"):
        c = facts["credit"]
        lines.append(f"Credit readiness score: {c.get('readiness_score')}/100 ({c.get('readiness_grade')}).")
    if facts.get("synthetic_data"):
        lines.append("Note: this is a demo based on synthetic data; it is not a real lender's decision.")
    lines.append("Approval is never guaranteed; lenders apply their own criteria.")
    return "\n".join(lines)


def explain(facts: dict, model: str | None = None, max_attempts: int = 2) -> dict:
    """Return {'text', 'source': 'llm'|'template', 'validation', 'model', 'error'}."""
    model = model or config.OLLAMA_MODEL
    if not config.LLM_ENABLED:
        return {"text": template_explanation(facts), "source": "template", "validation": None, "model": None,
                "error": "LLM disabled"}
    ok, models = is_available()
    if not ok:
        return {"text": template_explanation(facts), "source": "template", "validation": None, "model": None,
                "error": f"Ollama not reachable at {config.OLLAMA_HOST}"}
    if models and model not in models:
        model = next((m for m in models if m.split(":")[0] == model.split(":")[0]), models[0])
    prompt = "FACTS (JSON):\n" + json.dumps(facts, indent=1, default=str) + \
        "\n\nExplain these results to the applicant in simple language, then list the recommended next steps."
    last_val, err = None, None
    for attempt in range(max_attempts):
        try:
            text = _chat(model, prompt, temperature=0.2 if attempt == 0 else 0.0)
        except Exception as e:
            err = str(e)
            break
        val = validate_output(text, facts)
        if val["valid"] and text:
            return {"text": text, "source": "llm", "validation": val, "model": model, "error": None}
        last_val = val
        prompt += ("\n\nYour previous answer used numbers or claims not in the facts: "
                   f"{val['unsupported_numbers'] + val['forbidden']}. Rewrite using ONLY numbers present in the facts.")
    return {"text": template_explanation(facts), "source": "template", "validation": last_val, "model": model,
            "error": err or "LLM output failed grounding validation; showing verified template instead."}


def build_facts(mode: str, prediction: dict, shap_df=None, best_option: dict | None = None,
                credit: dict | None = None, synthetic: bool = True) -> dict:
    """Assemble the only facts the LLM may use (all values pre-computed and validated)."""
    from ..data.schema import get_schema

    sch = get_schema(mode)
    facts = {"mode": mode, "service": sch.title or mode, "synthetic_data": synthetic,
             "outcome_labels": {"positive": sch.positive_label, "negative": sch.negative_label, "metric": sch.metric_label},
             "decision": {"approved": bool(prediction["approved"]),
                          "probability_pct": round(float(prediction["probability"]) * 100, 1)}}
    facts["fixed_factors"] = [f.label for f in sch.features if not f.actionable or f.direction == "none"]
    if shap_df is not None and len(shap_df):
        facts["top_factors"] = [{"label": r["label"], "direction": r["effect"],
                                 "effect_on_approval": "helps" if r["shap"] > 0 else "hurts"} for _, r in shap_df.head(5).iterrows()]
    if best_option:
        facts["best_option"] = {**best_option, "note": "all listed actions are needed together"}
    if credit:
        facts["credit"] = credit
    return facts
