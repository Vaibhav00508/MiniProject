"""Dataset loading, validation and cleaning."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from .adapters import adapt
from .schema import Schema, get_schema
from .synthetic import generate

TRUE_VALUES = {"1", "y", "yes", "true", "approved", "a"}
FALSE_VALUES = {"0", "n", "no", "false", "rejected", "denied", "r"}


@dataclass
class ValidationReport:
    rows_in: int = 0
    rows_out: int = 0
    missing_filled: dict = field(default_factory=dict)
    clipped: dict = field(default_factory=dict)
    unknown_categories: dict = field(default_factory=dict)
    dropped_duplicates: int = 0
    dropped_no_target: int = 0
    missing_columns: list = field(default_factory=list)
    is_synthetic: bool = False
    warnings: list = field(default_factory=list)

    def summary(self) -> dict:
        return self.__dict__.copy()


class DataValidationError(ValueError):
    pass


_SAMPLE_FILES = {
    "loan": "loan_applications.csv",
    "card": "credit_card_applications.csv",
    "business_loan": "business_loan_applications.csv",
    "insurance": "insurance_applications.csv",
}


def sample_path(mode: str) -> Path:
    return config.SAMPLE_DIR / _SAMPLE_FILES.get(mode, f"{mode}_applications.csv")


def ensure_sample(mode: str, n: int = 5000) -> Path:
    path = sample_path(mode)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        generate(mode, n).to_csv(path, index=False)
    return path


def _coerce_target(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.where(s.isna(), (s > 0).astype(float))
    low = s.astype(str).str.strip().str.lower()
    out = pd.Series(np.nan, index=s.index)
    out[low.isin(TRUE_VALUES)] = 1.0
    out[low.isin(FALSE_VALUES)] = 0.0
    return out


def clean(df: pd.DataFrame, schema: Schema, require_target: bool = True) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate and clean a raw dataframe against the schema."""
    rep = ValidationReport(rows_in=len(df))
    df, adapter = adapt(df, schema.mode)
    if adapter:
        rep.warnings.append(f"Recognised {adapter}; columns were mapped to the {schema.mode} schema.")
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    rep.is_synthetic = "data_source" in df.columns and (df["data_source"].astype(str) == "synthetic").all()

    missing = [c for c in schema.names if c not in df.columns]
    if require_target and schema.target not in df.columns:
        raise DataValidationError(f"Target column '{schema.target}' is missing.")
    # Allow a few missing feature columns (filled with defaults), but not most of them.
    if len(missing) > len(schema.names) // 2:
        raise DataValidationError(f"Too many required columns missing: {missing}")
    rep.missing_columns = missing
    for c in missing:
        df[c] = schema.get(c).default
        rep.warnings.append(f"Column '{c}' missing - filled with default {schema.get(c).default!r}.")

    if require_target:
        df[schema.target] = _coerce_target(df[schema.target])
        before = len(df)
        df = df[df[schema.target].notna()]
        rep.dropped_no_target = before - len(df)
        df[schema.target] = df[schema.target].astype(int)

    before = len(df)
    df = df.drop_duplicates()
    rep.dropped_duplicates = before - len(df)

    for f in schema.features:
        col = df[f.name]
        if f.kind == "numeric":
            col = pd.to_numeric(col, errors="coerce")
            n_na = int(col.isna().sum())
            if n_na:
                col = col.fillna(col.median() if col.notna().any() else f.default)
                rep.missing_filled[f.name] = n_na
            n_clip = int(((col < f.min) | (col > f.max)).sum())
            if n_clip:
                rep.clipped[f.name] = n_clip
            col = col.clip(f.min, f.max)
            if f.integer:
                col = col.round().astype(int)
            df[f.name] = col.astype(float) if not f.integer else col
        else:
            col = col.astype("string").str.strip().str.lower().str.replace(" ", "_")
            n_na = int(col.isna().sum())
            unknown = col.notna() & ~col.isin(f.categories)
            if unknown.any():
                rep.unknown_categories[f.name] = sorted(col[unknown].unique().tolist())[:10]
            mode_val = col[col.isin(f.categories)].mode()
            fill = mode_val.iloc[0] if len(mode_val) else f.default
            col = col.where(col.isin(f.categories), fill)
            if n_na:
                rep.missing_filled[f.name] = n_na
            df[f.name] = col.astype(object)

    if len(df) < 50:
        raise DataValidationError(f"Only {len(df)} usable rows after cleaning; need at least 50.")
    if require_target and df[schema.target].nunique() < 2:
        raise DataValidationError("Target has a single class; cannot train a classifier.")
    rep.rows_out = len(df)
    keep = schema.names + ([schema.target] if require_target else []) + [c for c in schema.extra_targets if c in df.columns]
    if "data_source" in df.columns:
        keep.append("data_source")
    return df[keep].reset_index(drop=True), rep


def load_dataset(mode: str, path: str | Path | None = None) -> tuple[pd.DataFrame, ValidationReport]:
    schema = get_schema(mode)
    if path:
        path = Path(path)
    else:
        from ..services import data_path
        path = ensure_sample(mode) if mode in _SAMPLE_FILES else data_path(mode)
        if path is None:
            raise FileNotFoundError(f"No dataset configured for '{mode}'.")
    if not path.exists():
        raise FileNotFoundError(path)
    raw = pd.read_csv(path)
    return clean(raw, schema)


def validate_applicant(applicant: dict, schema: Schema) -> tuple[pd.DataFrame, list[str]]:
    """Validate a single applicant dict; returns a one-row frame and a list of issues."""
    issues: list[str] = []
    row = {}
    for f in schema.features:
        v = applicant.get(f.name, None)
        if v is None or (isinstance(v, float) and np.isnan(v)) or v == "":
            issues.append(f"{f.label}: missing - using default {f.default!r}.")
            v = f.default
        if f.kind == "numeric":
            try:
                v = float(v)
            except (TypeError, ValueError):
                issues.append(f"{f.label}: invalid number {v!r} - using default.")
                v = float(f.default)
            if v < f.min or v > f.max:
                issues.append(f"{f.label}: {v} outside [{f.min}, {f.max}] - clipped.")
                v = float(np.clip(v, f.min, f.max))
            if f.integer:
                v = int(round(v))
        else:
            v = str(v).strip().lower().replace(" ", "_")
            if v not in f.categories:
                issues.append(f"{f.label}: unknown value {v!r} - using {f.default!r}.")
                v = f.default
        row[f.name] = v
    return pd.DataFrame([row], columns=schema.names), issues
