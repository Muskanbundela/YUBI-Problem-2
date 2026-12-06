"""Core system invariants of the CQR valuation engine."""
import numpy as np
import pytest

from src.data.generator import generate_bonds
from src.features import build_features
from src.models.conformal import CQRModel
from src.pipeline import run_pipeline, split_indices


@pytest.fixture(scope="module")
def fitted():
    df = generate_bonds(3000, seed=7)
    X = build_features(df)
    y = df["price"].to_numpy()
    base = X["pv_at_curve"].to_numpy()
    tr, ca, te = split_indices(len(df), 7)
    m = CQRModel(alpha=0.1, seed=7).fit(X.iloc[tr], (y - base)[tr], X.iloc[ca], (y - base)[ca])
    return df, X, m, te


def test_lower_le_point_le_upper(fitted):
    _, X, m, te = fitted
    p, lo, hi = m.predict(X.iloc[te])
    assert np.all(lo <= p) and np.all(p <= hi)


def test_split_is_disjoint_and_exhaustive():
    tr, ca, te = split_indices(1000, 3)
    assert not (set(tr) & set(ca)) and not (set(tr) & set(te)) and not (set(ca) & set(te))
    assert len(tr) + len(ca) + len(te) == 1000


def test_coverage_near_nominal():
    r = run_pipeline(generate_bonds(4000, seed=11), alpha=0.1, seed=11)
    assert abs(r["coverage"] - 0.9) < 0.04


def test_width_grows_with_illiquidity():
    r = run_pipeline(generate_bonds(4000, seed=5), alpha=0.1, seed=5)
    b = r["by_bucket"]
    assert b["illiquid"]["mean_width"] > b["liquid"]["mean_width"]


def test_deterministic_given_seed():
    a = run_pipeline(generate_bonds(1500, seed=1), alpha=0.1, seed=1)
    b = run_pipeline(generate_bonds(1500, seed=1), alpha=0.1, seed=1)
    assert a["coverage"] == b["coverage"] and a["mean_width"] == b["mean_width"]


def test_features_never_use_label_columns():
    from src.features import FEATURE_COLUMNS
    assert not {"price", "true_price", "illiquidity"} & set(FEATURE_COLUMNS)


def test_higher_confidence_gives_wider_intervals():
    df = generate_bonds(3000, seed=2)
    w = [run_pipeline(df, alpha=a, seed=2)["mean_width"] for a in (0.2, 0.1, 0.05)]
    assert w[0] < w[1] < w[2]