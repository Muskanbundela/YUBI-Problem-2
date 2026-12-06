"""Train -> calibrate -> evaluate pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.calibration import coverage, mean_width, coverage_by_group
from src.features import build_features
from src.models.conformal import CQRModel


def split_indices(n: int, seed: int, frac=(0.5, 0.25, 0.25)):
    """Disjoint train / calibration / test index sets."""
    perm = np.random.default_rng(seed).permutation(n)
    a = int(n * frac[0])
    b = a + int(n * frac[1])
    return perm[:a], perm[a:b], perm[b:]


def run_pipeline(df: pd.DataFrame, alpha: float = 0.1, seed: int = 0) -> dict:
    X = build_features(df)
    y = df["price"].to_numpy(dtype=float)
    # Model the residual to the curve-discounted PV: removes the dominant
    # nonlinearity so trees only learn the (smooth) credit/liquidity premium.
    base = X["pv_at_curve"].to_numpy()
    r = y - base
    tr, ca, te = split_indices(len(df), seed)

    model = CQRModel(alpha=alpha, seed=seed).fit(X.iloc[tr], r[tr], X.iloc[ca], r[ca])
    point, lo, hi = model.predict(X.iloc[te])
    point, lo, hi = point + base[te], lo + base[te], hi + base[te]

    out = {
        "alpha": alpha,
        "nominal": 1 - alpha,
        "coverage": coverage(y[te], lo, hi),
        "mean_width": mean_width(lo, hi),
        "mae": float(np.mean(np.abs(y[te] - point))),
        "q_hat": model.q_hat_,
        "n_train": len(tr), "n_cal": len(ca), "n_test": len(te),
    }
    if "liquidity_bucket" in df.columns:
        out["by_bucket"] = coverage_by_group(
            y[te], lo, hi, df["liquidity_bucket"].to_numpy()[te]
        ).round(4).to_dict("index")
    return out