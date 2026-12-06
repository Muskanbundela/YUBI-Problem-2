"""Calibration and interval-quality metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def coverage(y, lower, upper) -> float:
    y, lower, upper = map(np.asarray, (y, lower, upper))
    return float(np.mean((y >= lower) & (y <= upper)))


def mean_width(lower, upper) -> float:
    return float(np.mean(np.asarray(upper) - np.asarray(lower)))


def pinball_loss(y, q_pred, tau: float) -> float:
    d = np.asarray(y) - np.asarray(q_pred)
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def coverage_by_group(y, lower, upper, groups) -> pd.DataFrame:
    df = pd.DataFrame({"y": y, "lo": lower, "up": upper, "g": groups})
    df["hit"] = (df.y >= df.lo) & (df.y <= df.up)
    df["w"] = df.up - df.lo
    return df.groupby("g").agg(coverage=("hit", "mean"),
                               mean_width=("w", "mean"),
                               n=("hit", "size"))