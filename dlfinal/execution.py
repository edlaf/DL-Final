"""Execution study: alpha smoothing and the trading-cost aversion of the optimiser, chosen on validation only.

    python -m dlfinal.execution

Grid, at the factor-risk mandate phi = 1000, for every stack member and the stack:
  * halflife H of an exponential moving average of the daily z-scores (0 = no smoothing), re-z-scored each day:
        s_t = (1 - a) s_{t-1} + a z_t,  a = 1 - 2^(-1/H)
    A one-day forecast is noisy from day to day; smoothing trades a little forecast freshness for less turnover.
  * kappa, the cost per unit of turnover used INSIDE the optimiser (5 to 40 bps). The realised cost stays 10 bps:
    a larger kappa only makes the book trade less.
The configuration with the best validation Sharpe (Jan 2015 - Oct 2018) is then run once on the test period.
Everything at day t uses z-scores up to t (the EMA is causal).
"""
import time

import numpy as np
import pandas as pd

from .backtest import STACK, WARM, Book, signal_z
from .config import FIG_DIR

HALFLIVES = (0, 2, 5)
KAPPAS_BPS = (5, 10, 20, 40)
PHI = 1000.0
SIGNALS = STACK + ["stack"]
BURN = 60                                    # days of signal before the period to start the moving average


def smoothed_alpha(book: Book, tag: str, halflife: int):
    """(alpha on the period's days, warm-start alpha) for an EMA of the z-scores with the given halflife."""
    p0 = book.pos[0]
    ext = np.arange(p0 - WARM - BURN, book.pos[-1] + 1)               # return-index rows: burn-in + period
    Z, h = signal_z(tag, book.rets.index[ext], book.tickers)
    Z = np.nan_to_num(Z)
    if halflife > 0:
        a = 1 - 0.5 ** (1 / halflife)
        S = np.zeros_like(Z)
        S[0] = Z[0]
        for t in range(1, len(Z)):
            S[t] = (1 - a) * S[t - 1] + a * Z[t]
        Z = (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True, ddof=1)
    rows = {int(r): k for k, r in enumerate(ext)}
    A = book.alpha(Z[[rows[int(p)] for p in book.pos]], h, book.pos)
    pre = np.arange(p0 - WARM, p0)
    A0 = book.alpha(Z[[rows[int(p)] for p in pre]], h, pre).mean(0)
    return A, A0


def grid(book: Book) -> pd.DataFrame:
    t0, rows = time.time(), []
    for tag in SIGNALS:
        for H in HALFLIVES:
            A, A0 = smoothed_alpha(book, tag, H)
            for kb in KAPPAS_BPS:
                res = book.run(A, A0, PHI, kb / 1e4)
                rows.append({"signal": tag, "halflife": H, "kappa_bps": kb, **book.summary(res)})
                print(f"{tag:12s} H {H} kappa {kb:2d}bps: Sharpe {rows[-1]['Sharpe']:.2f} "
                      f"turnover {rows[-1]['Turnover/day']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    return pd.DataFrame(rows)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    val = grid(Book("val"))
    val.to_csv(FIG_DIR / "execution_grid_val.csv", index=False)
    best = val.loc[val["Sharpe"].idxmax()]
    print(f"\nselected on validation: {best['signal']}, halflife {best['halflife']}, kappa {best['kappa_bps']} bps, "
          f"validation Sharpe {best['Sharpe']:.2f}")
    book = Book("test")
    A, A0 = smoothed_alpha(book, best["signal"], int(best["halflife"]))
    res = book.run(A, A0, PHI, best["kappa_bps"] / 1e4)
    out = {"signal": best["signal"], "halflife": int(best["halflife"]), "kappa_bps": int(best["kappa_bps"]),
           "val Sharpe": best["Sharpe"], **{f"test {k}": v for k, v in book.summary(res).items()}}
    pd.DataFrame([out]).to_csv(FIG_DIR / "execution_selected_test.csv", index=False)
    pd.DataFrame({k: res[k] for k in ("net", "gross", "turnover")},
                 index=book.rets.index[book.pos + 1]).to_csv(FIG_DIR / "execution_selected_test_daily.csv")
    print(pd.Series(out).to_string())


if __name__ == "__main__":
    main()
