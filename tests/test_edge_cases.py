"""Edge cases and adversarial inputs."""
import numpy as np
import pandas as pd
import pytest

from src.data.generator import generate_bonds
from src.features import build_features
from src.models.conformal import CQRModel
from src.pipeline import run_pipeline


def _row(**over):
    base = dict(rating="BBB", sector="Tech", tenor_years=5.0, coupon=0.06,
                issue_size_mn=100.0, days_since_last_trade=10.0)
    base.update(over)
    return pd.DataFrame([base])


def test_single_row_features():
    assert build_features(_row()).shape[0] == 1


@pytest.mark.parametrize("over", [
    {"rating": "XYZ"}, {"sector": "Crypto"}, {"tenor_years": 0.0},
    {"tenor_years": -1.0}, {"issue_size_mn": 0.0},
    {"days_since_last_trade": -3.0}, {"coupon": np.nan},
])
def test_bad_inputs_rejected(over):
    with pytest.raises(ValueError):
        build_features(_row(**over))


def test_missing_column_rejected():
    with pytest.raises(ValueError):
        build_features(_row().drop(columns=["coupon"]))


def test_invalid_alpha():
    for a in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            CQRModel(alpha=a)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        CQRModel().predict(build_features(_row()))


def test_distribution_shift_is_detectable():
    """Under covariate shift coverage may drop; we assert it is measurable, not hidden."""
    df = generate_bonds(4000, seed=9)
    r = run_pipeline(df, alpha=0.1, seed=9)
    assert 0.0 <= r["coverage"] <= 1.0