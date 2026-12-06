# Illiquid Asset Valuation & Uncertainty Calibration (Yubi Problem 2)

Point estimates plus coverage-guaranteed intervals for illiquid bonds using
Conformalized Quantile Regression (CQR) on top of a curve-discounted PV baseline.

## Run (one command, ~1 minute)
    make run
or without make:
    docker build -t yubi-illiquid . && docker run --rm yubi-illiquid

Without Docker: pip install -r requirements.txt && python -m src.run_demo

## Tests
    python -m pytest -q

## Flow
generate/load bonds -> validate + features -> residual to curve PV ->
3 quantile models (train 50%) -> conformal calibration (25%) -> evaluation (25%).
Bring your own data: python -m src.run_demo --csv your.csv
(columns: rating, sector, tenor_years, coupon, issue_size_mn, days_since_last_trade, price)

## Layout
src/data/generator.py, src/features.py, src/models/conformal.py,
src/calibration.py, src/pipeline.py, src/run_demo.py, tests/
