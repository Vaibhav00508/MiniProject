import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from intellirecourse.data.synthetic import generate  # noqa: E402
from intellirecourse.data.loader import clean  # noqa: E402
from intellirecourse.data.schema import get_schema  # noqa: E402
from intellirecourse.models.train import train_mode  # noqa: E402


@pytest.fixture(scope="session")
def bundles():
    """Small in-memory models (not saved) so tests are fast and isolated from artifacts/."""
    out = {}
    for mode in ("loan", "card"):
        df, rep = clean(generate(mode, n=1500, seed=1), get_schema(mode))
        out[mode] = train_mode(mode, df=df, report=rep, save=False)
    return out


@pytest.fixture(scope="session")
def rejected(bundles):
    from intellirecourse.models.predict import predict_proba

    out = {}
    for mode, b in bundles.items():
        X = b["train_sample"]
        p = predict_proba(b, X)
        out[mode] = X[p < 0.3].iloc[0].to_dict()
    return out
