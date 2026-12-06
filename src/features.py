"""Leakage-free feature engineering with strict input validation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.generator import RATINGS, SECTORS, REQUIRED_COLUMNS, _base_curve, _bond_price

FEATURE_COLUMNS = (
    ["rating_score", "tenor_years", "coupon", "log_issue_size", "log_days_stale",
     "curve_yield", "carry", "pv_at_curve"]
    + [f"sector_{s}" for s in SECTORS]
)


def validate(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("NaN values in required columns")
    bad_rating = set(df["rating"]) - set(RATINGS)
    if bad_rating:
        raise ValueError(f"unknown ratings: {sorted(bad_rating)}")
    bad_sector = set(df["sector"]) - set(SECTORS)
    if bad_sector:
        raise ValueError(f"unknown sectors: {sorted(bad_sector)}")
    if (df["tenor_years"] <= 0).any():
        raise ValueError("tenor_years must be > 0")
    if (df["issue_size_mn"] <= 0).any():
        raise ValueError("issue_size_mn must be > 0")
    if (df["days_since_last_trade"] < 0).any():
        raise ValueError("days_since_last_trade must be >= 0")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a fixed-schema numeric matrix. Never touches price/true_price."""
    validate(df)
    out = pd.DataFrame(index=df.index)
    out["rating_score"] = df["rating"].map({r: i for i, r in enumerate(RATINGS)}).astype(float)
    out["tenor_years"] = df["tenor_years"].astype(float)
    out["coupon"] = df["coupon"].astype(float)
    out["log_issue_size"] = np.log(df["issue_size_mn"].astype(float))
    out["log_days_stale"] = np.log1p(df["days_since_last_trade"].astype(float))
    # Domain features from public inputs only (no label): risk-free curve yield,
    # coupon carry over the curve, and PV of the bond discounted at the curve.
    tenor = df["tenor_years"].to_numpy(dtype=float)
    coupon = df["coupon"].to_numpy(dtype=float)
    curve = _base_curve(tenor)
    out["curve_yield"] = curve
    out["carry"] = coupon - curve
    out["pv_at_curve"] = _bond_price(coupon, tenor, curve)
    for s in SECTORS:
        out[f"sector_{s}"] = (df["sector"] == s).astype(float)
    return out[FEATURE_COLUMNS]