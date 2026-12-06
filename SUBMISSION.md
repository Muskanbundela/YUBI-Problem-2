# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

- **Candidate Name:** Muskan Raja Bundela
- **Institution & Roll Identifier:** VIT Bhopal University | 23BCE10927
- **GitHub Repository Link:** https://github.com/Muskanbundela/YUBI-Problem-2
- **Target Commit Hash:** given in the submission message (a file cannot contain its own hash)

## 1. Problem Definition

- Illiquid bonds trade rarely, so quotes are stale and noisy.
- Goal: for each bond, output a **point price** and an **interval with a mathematically justified coverage guarantee**.
- Uncertainty must be larger for less liquid bonds.

## 2. Solution Approach with Use Case

**Use case:** a valuation desk supplies bond terms (rating, sector, tenor, coupon, issue size, days since last trade) and wants a price plus a 90% interval.

**Steps, from the user's point of view**
1. Provide bonds as a CSV (or use the built-in generator).
2. Inputs are validated; bad rows (unknown rating, tenor ≤ 0, NaN) are rejected with a clear error.
3. Features are built, including the bond's PV discounted at the risk-free curve.
4. Three quantile models predict the residual to that PV.
5. A disjoint calibration set widens or tightens the interval to hit the target coverage.
6. The user receives point, lower and upper values, plus coverage and width metrics.

**Decision trade-offs and rationale**
- *Residual-to-PV target:* removes the price's dominant nonlinearity; MAE fell from 1.33 to 0.86.
- *Split conformal (25% held out):* costs some training data but gives a finite-sample guarantee that does not depend on the model being correctly specified.
- *scikit-learn only:* fewer dependencies to pin, so a more reproducible build.

## 3. User Interface

Command line only: `python -m src.run_demo [--csv file]` prints a coverage and width table and writes `outputs/metrics.json`.

## 4. System Architecture & Technical Approach

**Formulation**
- Price y = PV(c, T, r(T)) + ρ, where ρ is the credit and liquidity premium plus noise.
- Quantile models estimate q_lo, q_med, q_hi of ρ at levels α/2, 0.5, 1−α/2.
- Conformalized Quantile Regression (Romano et al., 2019): score s = max(q_lo − y, y − q_hi) on the calibration set; Q is the ⌈(n+1)(1−α)⌉/n empirical quantile of the scores.
- Interval = [q_lo − Q, q_hi + Q], giving marginal coverage ≥ 1−α under exchangeability.

**Choices**
- `HistGradientBoostingRegressor` with quantile loss: fast, native, captures rating and liquidity interactions.
- Synthetic generator: yield curve, credit spread, and heavy-tailed noise scaled by illiquidity.

## 5. Invariants, Concurrency & Edge Conditions

**Guaranteed invariants (all tested)**
- lower ≤ point ≤ upper; no quantile crossing.
- Train, calibration and test sets are disjoint.
- Labels and the illiquidity score are never used as features.
- Deterministic for a given seed; inference only reads fitted models, so it is safe to run concurrently.
- Higher confidence gives wider intervals; coverage is within ±4% of nominal; width grows with illiquidity.

**Edge cases tested (19 tests)**
- Unknown rating or sector, tenor ≤ 0, issue size ≤ 0, negative staleness, NaN, missing column.
- Single-row input, invalid alpha, predicting before fitting, distribution-shift measurement.

## 6. Empirical Benchmarks

**Environment and assumptions:** Python 3.12, scikit-learn 1.5.1, seed 42, 5,000 synthetic bonds, split 50/25/25 (test n = 1,250), about 12 s end to end. Baseline: raw-price boosted quantile models (MAE 1.33).

| Nominal | Coverage | Mean width |
|---|---|---|
| 0.80 | 0.804 | 3.20 |
| 0.90 | 0.906 | 5.40 |
| 0.95 | 0.945 | 8.75 |

- Point MAE: 0.857 (prices near 100).
- 90% intervals by liquidity: liquid width 3.71 (coverage 0.931), mid 5.16 (0.879), illiquid 7.17 (0.908).
- Coverage is marginal, not conditional: the mid bucket falls below nominal.

## 7. Trade-Off Analysis & Scalability Limits

**Trade-offs**
- Marginal coverage only; Mondrian (per-liquidity-bucket) conformal would give group-wise guarantees at the cost of smaller calibration sets.
- Synthetic prices share the PV formula used as a feature, which favours the model; real data would be noisier, and covariate shift can degrade coverage.

**10× scale bottleneck:** training three models for each of several alphas.
**Remediation:** share models across alphas, subsample training, use LightGBM or GPU training, calibrate incrementally.

## 8. AI Assistance Audit Log

- **Tools:** Claude (Anthropic) for design and code drafting.
- **Flawed logic:** the first model used 150-tree `GradientBoostingRegressor` quantile models on raw price. It underfit (MAE 1.33, 90% width 8.17).
- **Diagnosis:** quantile-loss boosting converges slowly and price is strongly nonlinear in coupon and tenor, so shallow trees could not fit it.
- **Fix:** modelled the residual to curve-discounted PV and switched to `HistGradientBoostingRegressor` (300 iterations). MAE fell to 0.857 and width to 5.40, with coverage still near nominal.