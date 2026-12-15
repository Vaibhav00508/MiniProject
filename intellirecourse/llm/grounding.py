"""Grounding: build the fact sheet the LLM may use, and validate its output against it.

The LLM never computes anything. It receives already-validated facts and may only
rephrase them. Any number in its answer that is not in the fact sheet (within a small
tolerance, after unit normalization) causes the answer to be rejected.
"""
from __future__ import annotations

import re

FORBIDDEN = [
    r"\bguarantee[ds]?\b", r"\bwill (definitely|certainly|surely) be approved\b", r"\bwill be approved\b",
    r"\b100% (chance|approval)\b", r"\bbank (has|have) approved\b", r"\bpre-?approved\b",
]

NUM_RE = re.compile(r"(?<![\w.])[-+]?\$?₹?€?£?\d[\d,]*(?:\.\d+)?\s*%?")


def _numbers_in(value) -> list[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, str):
        return [n for n, _ in parse_numbers(value)]
    if isinstance(value, dict):
        return [x for v in value.values() for x in _numbers_in(v)]
    if isinstance(value, (list, tuple)):
        return [x for v in value for x in _numbers_in(v)]
    return []


def parse_numbers(text: str) -> list[tuple[float, str]]:
    out = []
    for m in NUM_RE.finditer(text):
        raw = m.group(0).strip()
        s = raw.replace(",", "").replace("$", "").replace("₹", "").replace("€", "").replace("£", "").replace("%", "").strip()
        try:
            out.append((float(s), raw))
        except ValueError:
            continue
    return out


def allowed_numbers(facts: dict) -> set[float]:
    """All numbers the model may mention, with common unit variants (ratio <-> percent, rounding)."""
    base = set(_numbers_in(facts))
    allowed = set()
    for v in base:
        for x in (v, v * 100, v / 100):
            allowed.update({x, round(x), round(x, 1), round(x, 2), abs(x)})
    # Small integers (counts, list numbering, "step 1") are harmless.
    allowed.update(float(i) for i in range(0, 11))
    return allowed


def validate_output(text: str, facts: dict, rel_tol: float = 0.011) -> dict:
    """Return {'valid': bool, 'unsupported_numbers': [...], 'forbidden': [...]}."""
    allowed = sorted(allowed_numbers(facts))
    unsupported = []
    for val, raw in parse_numbers(text):
        ok = any(abs(val - a) <= max(rel_tol * abs(a), 0.051) for a in allowed)
        if not ok:
            unsupported.append(raw)
    forbidden = [p for p in FORBIDDEN if re.search(p, text, flags=re.I)]
    # "not guaranteed" style disclaimers are fine.
    forbidden = [p for p in forbidden if not re.search(r"(not|no|never|cannot)\s+(be\s+)?" + p.strip(r"\b"), text, flags=re.I)]
    if re.search(r"\b(not|no|never)\b[^.]{0,40}\bguarantee", text, flags=re.I):
        forbidden = [p for p in forbidden if "guarantee" not in p]
    fixed_advice = fixed_factor_advice(text, facts.get("fixed_factors") or [])
    forbidden += [f"advice to change fixed factor: {f}" for f in fixed_advice]
    return {"valid": not unsupported and not forbidden, "unsupported_numbers": unsupported, "forbidden": forbidden}


_CHANGE_VERBS = r"(improve|improving|change|changing|raise|raising|increase|increasing|upgrade|upgrading|get|getting|" \
                r"obtain|move|moving|relocate|switch|switching|reduce|reducing|lower|lowering|different|another|better)"


def fixed_factor_advice(text: str, fixed_labels: list[str]) -> list[str]:
    """Fixed factors (age, education, location, ...) that the text advises changing."""
    hits = []
    for label in fixed_labels:
        lab = re.escape(label.lower())
        if re.search(rf"\b{_CHANGE_VERBS}\b[^.;\n]{{0,25}}\b{lab}\b", text, flags=re.I):
            hits.append(label)
    return hits
