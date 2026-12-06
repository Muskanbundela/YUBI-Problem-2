"""Synthetic illiquid fixed-income universe.

Prices are generated from a transparent structural model (yield curve + credit
spread -> annual-coupon bond PV), then corrupted with heteroscedastic,
heavy-tailed noise whose scale grows with illiquidity. `true_price` is kept for
evaluation only and must never be used as a model feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RATINGS = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]
RATING_SPREAD = np.array([0.003, 0.005, 0.009, 0.016, 0.034, 0.055, 0.095])
SECTORS = ["Financials", "Utilities", "Energy", "Industrials", "Tech", "Consumer"]
SECTOR_SPREAD = np.array([0.002, -0.001, 0.004, 0.001, 0.0015, 0.0005])

REQUIRED_COLUMNS = [
    "rating", "sector", "tenor_years", "coupon", "issue_size_mn",
    "days_since_last_trade",
]


def _base_curve(tenor: np.ndarray) -> np.ndarray:
    """Smooth upward-sloping risk-free curve (Nelson-Siegel-like)."""
    return 0.055 - 0.02 * np.exp(-tenor / 3.0) + 0.004 * np.log1p(tenor) / 3.0


def _bond_price(coupon: np.ndarray, tenor: np.ndarray, ytm: np.ndarray) -> np.ndarray:
    """Annual-coupon bond price per 100 face, closed form."""
    ytm = np.maximum(ytm, 1e-6)
    annuity = (1.0 - (1.0 + ytm) ** (-tenor)) / ytm
    return 100.0 * coupon * annuity + 100.0 * (1.0 + ytm) ** (-tenor)


def generate_bonds(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate `n` bonds with observed (noisy) and true prices."""
    rng = np.random.default_rng(seed)

    rating_idx = rng.choice(len(RATINGS), size=n,
                            p=[0.04, 0.10, 0.22, 0.30, 0.18, 0.12, 0.04])
    sector_idx = rng.integers(0, len(SECTORS), size=n)
    tenor = np.round(rng.uniform(0.5, 30.0, size=n), 2)
    issue_size = np.round(rng.lognormal(mean=4.5, sigma=1.0, size=n), 1)  # mn
    # Heavy-tailed staleness: most trade recently, a long tail rarely trades.
    days_since = np.minimum(rng.pareto(1.2, size=n) * 5.0, 720.0).round(0)

    spread = RATING_SPREAD[rating_idx] + SECTOR_SPREAD[sector_idx] \
        + 0.0002 * np.sqrt(tenor)
    ytm = _base_curve(tenor) + spread
    coupon = np.round(np.clip(ytm + rng.normal(0, 0.006, size=n), 0.005, 0.15), 4)
    true_price = _bond_price(coupon, tenor, ytm)

    # Illiquidity in [0, 1]: small issue, stale quote, low rating => illiquid.
    illiq = (
        0.4 * (1 - np.clip(np.log(issue_size) / 8.0, 0, 1))
        + 0.4 * np.clip(np.log1p(days_since) / np.log1p(720), 0, 1)
        + 0.2 * rating_idx / (len(RATINGS) - 1)
    )

    # Heteroscedastic, heavy-tailed (Student-t, df=4) pricing noise.
    scale = 0.15 + 3.0 * illiq ** 2
    noise = rng.standard_t(df=4, size=n) / np.sqrt(2.0) * scale
    price = np.clip(true_price + noise, 1.0, None)

    df = pd.DataFrame({
        "rating": [RATINGS[i] for i in rating_idx],
        "sector": [SECTORS[i] for i in sector_idx],
        "tenor_years": tenor,
        "coupon": coupon,
        "issue_size_mn": issue_size,
        "days_since_last_trade": days_since,
        "price": price.round(4),
        "true_price": true_price.round(4),   # evaluation only, never a feature
        "illiquidity": illiq.round(4),       # evaluation only, never a feature
    })
    df["liquidity_bucket"] = pd.qcut(
        df["illiquidity"], q=3, labels=["liquid", "mid", "illiquid"]
    ).astype(str)
    return df


def load_bonds(path: str) -> pd.DataFrame:
    """Load a user-supplied CSV; must contain REQUIRED_COLUMNS and `price`."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS + ["price"] if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV missing required columns: {missing}")
    return df