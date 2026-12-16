"""Central configuration. Values can be overridden through environment variables / .env."""
from __future__ import annotations

import os
from pathlib import Path

try:  # optional dependency
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

try:  # sync Streamlit Cloud Secrets into os.environ when running inside Streamlit runtime
    import streamlit as _st
    import streamlit.runtime as _rt

    if _rt.exists():
        for _k, _v in _st.secrets.items():
            if isinstance(_v, (str, int, float, bool)) and _k not in os.environ:
                os.environ[_k] = str(_v)
except Exception:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("IR_DATA_DIR", ROOT / "data"))
SAMPLE_DIR = DATA_DIR / "sample"
MODEL_DIR = Path(os.getenv("IR_MODEL_DIR", ROOT / "artifacts" / "models"))
REPORT_DIR = Path(os.getenv("IR_REPORT_DIR", ROOT / "reports_out"))
DB_PATH = Path(os.getenv("IR_DB_PATH", DATA_DIR / "intellirecourse.db"))
CARD_CATALOG_PATH = Path(os.getenv("IR_CARD_CATALOG", DATA_DIR / "card_catalog.json"))

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "60"))
LLM_ENABLED = os.getenv("LLM_ENABLED", "true").lower() in {"1", "true", "yes"}

CURRENCY = os.getenv("IR_CURRENCY", "₹")
RANDOM_SEED = int(os.getenv("IR_RANDOM_SEED", "42"))
APPROVAL_THRESHOLD = float(os.getenv("IR_APPROVAL_THRESHOLD", "0.5"))

MODES = ("loan", "card")  # synthetic demo modes; see services.py for all services

DISCLAIMER = (
    "Educational decision-support tool. Results are model estimates from public datasets (or synthetic demo "
    "data where stated). They are not a lending or insurance decision and do not guarantee approval by any institution."
)

for _d in (DATA_DIR, SAMPLE_DIR, MODEL_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
