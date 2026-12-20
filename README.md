# Deep Learning Enhanced Systematic Equity Strategy

Baruch MFE, Deep Learning in Finance, final project.

A transformer forecasts the next-day (and next-week) **idiosyncratic** return of the 100 most liquid S&P 500
names. Attention runs along each stock's recent history and across the stocks. The attention between stocks is
biased by their **correlation matrix, cleaned with random matrix theory** (Marchenko-Pastur eigenvalue clipping).
Four such models are stacked. The stack drives a daily dollar-neutral long-short book from a mean-variance
optimiser that penalises Fama-French factor risk and trading costs.

The report is in `reports/final_report.pdf` and the slides are in `reports/slides.pdf`.

## Layout

| Path | Content |
|---|---|
| `dlfinal/config.py` | every setting; the four stack members and the ablations |
| `dlfinal/data_build.py` | universe, FF5 residual returns, 63 stock features, 19 market features, 63-day correlation matrices, targets |
| `dlfinal/rmt.py` | Marchenko-Pastur eigenvalue clipping |
| `dlfinal/dataset.py` | rank-gauss features, splits, date batches |
| `dlfinal/model.py` | the transformer (standard multi-head softmax attention + correlation bias) |
| `dlfinal/train.py` | training (Huber + factor-neutrality penalty), rank-IC evaluation |
| `dlfinal/backtest.py` | factor-penalised long-short backtest, stack, ridge baseline |
| `dlfinal/figures.py` | report figures |
| `checkpoints/` | trained weights (last epoch) and per-epoch validation / test IC |
| `artifacts/figures/` | backtest results (csv) and figures |
| `reports/` | report and slides (LaTeX sources + PDF) |

## Reproduce

```bash
pip install -r requirements.txt
# course price file (48 MB), not tracked
curl -L https://raw.githubusercontent.com/omroot/DLinFinance-BaruchMFE2026/main/final_project/sp500_prices_with_metadata.parquet.zip -o data/prices.zip
unzip data/prices.zip -d data && rm data/prices.zip

python -m dlfinal.data_build                                       # ~1 min
python -m dlfinal.train pub_idio_1d pub_idio_5d pub_xs_1d pub_xs_5d  # ~15 min each on a laptop GPU (MPS)
python -m dlfinal.train abl_nofilter_1d abl_nobias_1d               # ablations
python -m dlfinal.leakage_check                                    # look-ahead test of the data pipeline
python -m dlfinal.backtest --period val stack pub_idio_1d pub_idio_5d pub_xs_1d pub_xs_5d ridge   # choice of the book
python -m dlfinal.backtest stack ridge                              # test period
python -m dlfinal.backtest pub_idio_1d pub_idio_5d pub_xs_1d pub_xs_5d
python -m dlfinal.backtest abl_nofilter_1d abl_nobias_1d
python -m dlfinal.figures
```

## Results (test, Nov 2018 - Nov 2020)

* **Forecasts.** Daily rank IC on the next-day idio return: 0.028 (t = 4.2) for the idio 1-day model, 0.027
  (t = 4.0) for the stack. A ridge regression on the same inputs gets 0.002.
* **Book** (factor penalty phi = 1000, 10 bps). The signal selected on validation (normalised idio, 1 day) has a
  net Sharpe of 0.76. The other variants range from 1.10 (stack) to 1.70, and the ridge book gets 1.59. Over two
  years, none of these differences is statistically significant.

See the report for the full tables, ablations and limitations.

`train` skips a model whose checkpoint already exists. Delete `checkpoints/<name>.pt` to retrain it.

## Protocol

* **Splits.** Train on decision dates 2004-2014, validate on 2015 to Oct 2018, test on Nov 2018 to Nov 2020 (the
  baseline notebook's backtest period). A training target never ends after the validation start.
* **No look-ahead.** Each input stamped at day t uses data up to the close of t:
  * FF5 betas are estimated on days up to t-1 for the residual of day t;
  * features, matrices and the RMT filter use trailing windows;
  * the universe is ranked on data before the test period.

  Targets are the forward sums of residuals over t+1..t+h. Positions decided at t earn the returns of t+1.
* **No selection on the test period.** Every model trains for a fixed 20 epochs and the last epoch is used. The
  stack weights are fixed (equal, 1/sqrt(K)). Results are reported for every factor-penalty level tried
  (phi = 0, 100, 1000), not only the best one.
