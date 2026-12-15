#!/usr/bin/env bash
# XGBoost wheels on macOS need libomp. If Homebrew's libomp is missing, reuse the copy
# that ships inside scikit-learn's wheel. Safe to run repeatedly. (Alternative: brew install libomp)
set -euo pipefail
PY="${1:-.venv/bin/python}"
if "$PY" -c "import xgboost" 2>/dev/null; then echo "XGBoost OK"; exit 0; fi
SITE=$("$PY" -c "import sklearn, os; print(os.path.dirname(os.path.dirname(sklearn.__file__)))")
OMP="$SITE/sklearn/.dylibs/libomp.dylib"
LIB="$SITE/xgboost/lib/libxgboost.dylib"
[ -f "$OMP" ] && [ -f "$LIB" ] || { echo "libomp or xgboost not found; app will fall back to sklearn gradient boosting."; exit 0; }
cp "$OMP" "$SITE/xgboost/lib/"
install_name_tool -add_rpath @loader_path "$LIB" 2>/dev/null || true
codesign -s - -f "$LIB" >/dev/null 2>&1 || true
"$PY" -c "import xgboost; print('XGBoost', xgboost.__version__, 'OK')" || echo "XGBoost still unavailable; fallback model will be used."
