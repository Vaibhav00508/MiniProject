"""Local SQLite history of assessments (all data stays on this machine)."""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pandas as pd

from .. import config

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    mode TEXT NOT NULL,
    label TEXT,
    applicant_json TEXT NOT NULL,
    probability REAL NOT NULL,
    approved INTEGER NOT NULL,
    model_name TEXT,
    is_synthetic INTEGER,
    best_option_json TEXT
);
"""


def _conn(path: Path | None = None) -> sqlite3.Connection:
    db_path = Path(path or config.DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(db_path))
    c.execute(SCHEMA_SQL)
    return c


def save_assessment(mode: str, applicant: dict, prediction: dict, best_option: dict | None = None,
                    label: str = "", path: Path | None = None) -> int:
    with closing(_conn(path)) as c, c:
        cur = c.execute(
            "INSERT INTO assessments (created_at, mode, label, applicant_json, probability, approved, model_name, is_synthetic, best_option_json)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (time.strftime("%Y-%m-%d %H:%M:%S"), mode, label, json.dumps(applicant, default=str),
             float(prediction["probability"]), int(bool(prediction["approved"])), prediction.get("model_name"),
             int(bool(prediction.get("is_synthetic"))), json.dumps(best_option, default=str) if best_option else None))
        return int(cur.lastrowid)


def list_assessments(mode: str | None = None, limit: int = 100, path: Path | None = None,
                     include_best_option: bool = False) -> pd.DataFrame:
    with closing(_conn(path)) as c:
        q = "SELECT id, created_at, mode, label, probability, approved, model_name, is_synthetic" + \
            (", best_option_json" if include_best_option else "") + " FROM assessments"
        params: tuple = ()
        if mode:
            q += " WHERE mode = ?"
            params = (mode,)
        q += " ORDER BY id DESC LIMIT ?"
        return pd.read_sql_query(q, c, params=params + (limit,))


def get_assessment(aid: int, path: Path | None = None) -> dict | None:
    with closing(_conn(path)) as c:
        row = c.execute("SELECT mode, applicant_json, probability, approved FROM assessments WHERE id = ?", (aid,)).fetchone()
    if not row:
        return None
    return {"mode": row[0], "applicant": json.loads(row[1]), "probability": row[2], "approved": bool(row[3])}


def count_assessments(path: Path | None = None) -> int:
    with closing(_conn(path)) as c:
        return int(c.execute("SELECT COUNT(*) FROM assessments").fetchone()[0])


def clear_history(path: Path | None = None) -> None:
    with closing(_conn(path)) as c, c:
        c.execute("DELETE FROM assessments")
