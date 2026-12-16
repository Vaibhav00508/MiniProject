"""Train and save models.

Usage:
    python scripts/train_models.py                       # every service that has a dataset
    python scripts/train_models.py --mode home_loan      # one service, its bundled dataset
    python scripts/train_models.py --mode personal_loan --data path/to/file.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from intellirecourse.data.loader import ensure_sample  # noqa: E402
from intellirecourse.data.schema import SCHEMAS  # noqa: E402
from intellirecourse.models.train import train_mode  # noqa: E402
from intellirecourse.services import trainable_modes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(SCHEMAS) + ["all"], default="all")
    ap.add_argument("--data", help="CSV path (defaults to the service's bundled dataset)")
    args = ap.parse_args()
    modes = trainable_modes() if args.mode == "all" else [args.mode]
    for m in modes:
        if m in ("loan", "card", "business_loan", "insurance") and not args.data:
            ensure_sample(m)
        b = train_mode(m, data_path=args.data if args.mode != "all" else None)
        tag = "SYNTHETIC DEMO DATA" if b["is_synthetic"] else "real dataset"
        print(f"\n[{m}] trained on {tag} (n_train={b['n_train']}, n_test={b['n_test']}) -> best: {b['model_name']}")
        for name, met in b["metrics"].items():
            print(f"   {name:24s} AUC={met['roc_auc']:.3f} acc={met['accuracy']:.3f} f1={met['f1']:.3f}")
        if b.get("limit_model"):
            lm = b["limit_model"]["metrics"]
            print(f"   credit-limit regressor  MAE={lm['mae']:.0f} R2={lm['r2']:.3f}")


if __name__ == "__main__":
    main()
