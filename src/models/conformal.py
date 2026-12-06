"""Conformalized Quantile Regression (Romano, Patterson & Candes, 2019).

Three gradient-boosted quantile models (alpha/2, 0.5, 1-alpha/2) give an
adaptive interval; a held-out calibration set then widens (or tightens) it by
the finite-sample-corrected quantile Q of the conformity scores, giving
marginal coverage >= 1 - alpha under exchangeability.
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


class CQRModel:
    def __init__(self, alpha: float = 0.1, seed: int = 0,
                 max_iter: int = 300, learning_rate: float = 0.1):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = alpha
        self.seed = seed
        kw = dict(loss="quantile", max_iter=max_iter, learning_rate=learning_rate,
                  random_state=seed)
        self._lo = HistGradientBoostingRegressor(quantile=alpha / 2, **kw)
        self._mid = HistGradientBoostingRegressor(quantile=0.5, **kw)
        self._hi = HistGradientBoostingRegressor(quantile=1 - alpha / 2, **kw)
        self.q_hat_: float | None = None

    def _raw(self, X):
        lo, mid, hi = self._lo.predict(X), self._mid.predict(X), self._hi.predict(X)
        # Enforce non-crossing: lo <= mid <= hi.
        lo = np.minimum(lo, mid)
        hi = np.maximum(hi, mid)
        return lo, mid, hi

    def fit(self, X_train, y_train, X_cal, y_cal) -> "CQRModel":
        """Train on X_train; calibrate on a DISJOINT X_cal (never reuse train)."""
        self._lo.fit(X_train, y_train)
        self._mid.fit(X_train, y_train)
        self._hi.fit(X_train, y_train)
        lo, _, hi = self._raw(X_cal)
        y_cal = np.asarray(y_cal, dtype=float)
        scores = np.maximum(lo - y_cal, y_cal - hi)
        n = len(scores)
        k = math.ceil((n + 1) * (1 - self.alpha))   # finite-sample correction
        k = min(k, n)
        self.q_hat_ = float(np.sort(scores)[k - 1])
        return self

    def predict(self, X):
        """Return (point, lower, upper); lower <= point <= upper always."""
        if self.q_hat_ is None:
            raise RuntimeError("model not fitted")
        lo, mid, hi = self._raw(X)
        lower = np.minimum(lo - self.q_hat_, mid)
        upper = np.maximum(hi + self.q_hat_, mid)
        return mid, lower, upper
