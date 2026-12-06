# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Muskan Raja Bundela
**Institution & Roll Identifier:** VIT Bhopal University | [23BCE10927]
**GitHub Repository Link:** https://github.com/Muskanbundela/YUBI-Problem-2
**Target Commit Hash:** reported in the submission message (a file cannot contain its own hash)

## 1. Problem Definition
Illiquid fixed-income instruments rarely trade, so their quoted prices are stale and noisy. The task is to output a point price estimate plus an interval with a mathematically justified coverage guarantee, where uncertainty is larger for less liquid bonds.

## 2. Solution Approach with Use Case
A valuation desk supplies bond terms (rating, sector, tenor, coupon, issue size, days since last trade) and wants a price and a 90% interval.
1. Validate inputs (reject bad ratings, non-positive tenor, NaNs).
2. Build features, including the PV of the bond discounted at the risk-free curve.
3. Model the residual (price − curve PV) with three quantile models.
4. Calibrate the interval on a disjoint calibration set using conformal prediction.
5. Return point, lower, upper.

Trade-offs: Residual modelling removes the price's dominant nonlinearity, cutting MAE from 1.33 to 0.86. Split-conformal sacrifices some data (25% held out) for a finite-sample guarantee instead of relying on model-specific, possibly misspecified, intervals.

## 3. User Interface
Command-line only: `python -m src.run_demo [--csv file]` prints a coverage/width table and writes `outputs/metrics.json`.

## 4. System Architecture & Technical Approach
**Formulation:** y = PV(c, T, r(T)) + ρ. Quantile models estimate q_lo, q_med, q_hi of ρ at levels α/2, 0.5, 1−α/2. Conformalized Quantile Regression (Romano et al., 2019): conformity score s_i = max(q_lo(x_i) − y_i, y_i − q_hi(x_i)) on the calibration set; Q is the ⌈(n+1)(1−α)⌉/n empirical quantile of the scores; the interval is [q_lo − Q, q_hi + Q]. This gives marginal coverage ≥ 1−α under exchangeability.
**Choices:** scikit-learn `HistGradientBoostingRegressor` with quantile loss: fast, native, no extra dependency to pin; tree models capture rating/liquidity interactions. A synthetic generator (curve + credit spread + heavy-tailed, liquidity-scaled noise) creates sample data; evaluators can pass their own CSV.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed invariants (tested): lower ≤ point ≤ upper; no quantile crossing; train/calibration/test sets disjoint; labels and the illiquidity score never used as features; deterministic given a seed; higher confidence gives wider intervals; coverage within ±4% of nominal; widths grow with illiquidity.
Edge cases tested: unknown rating/sector, zero or negative tenor, non-positive issue size, negative staleness, NaN, missing column, single-row input, invalid alpha, predicting before fitting, and distribution-shift measurement. 19 tests.

## 6. Empirical Benchmarks
Environment: Python 3.12, scikit-learn 1.5.1, seed 42, 5,000 synthetic bonds, split 50/25/25, test n=1,250, ~12 s end to end.

| Nominal | Coverage | Mean width |
|---|---|---|
| 0.80 | 0.804 | 3.20 |
| 0.90 | 0.906 | 5.40 |
| 0.95 | 0.945 | 8.75 |

Point MAE: 0.857 (price scale ≈ 100). 90% intervals by liquidity: liquid width 3.71 (coverage 0.931), mid 5.16 (0.879), illiquid 7.17 (0.908). Conditional coverage is not guaranteed: the mid bucket falls below nominal.

## 7. Trade-Off Analysis & Scalability Limits
- Marginal, not conditional, coverage; Mondrian (per-liquidity-bucket) conformal would give group-wise guarantees at the cost of smaller calibration sets.
- Results use synthetic data whose pricing formula matches the PV feature, which favours the model; real data would be noisier, and coverage under covariate shift can degrade.
- At 10× data, bottleneck is training 3 models × alphas; remedies: share models across alphas, subsample, use LightGBM/GPU, calibrate incrementally.

## 8. AI Assistance Audit Log
Tools: Claude (Anthropic) for design and code drafting.
Flawed logic found: the first model used 150-tree `GradientBoostingRegressor` quantile models on raw price. It underfit (MAE 1.33, 90% width 8.17). Diagnosis: quantile loss converges slowly and price is strongly nonlinear in coupon and tenor, so shallow trees cannot fit it. Fix: modelled the residual to curve-discounted PV and switched to `HistGradientBoostingRegressor` (300 iterations). MAE fell to 0.857 and width to 5.40, with coverage still ≈ nominal.