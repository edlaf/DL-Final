"""Look-ahead test of the data pipeline.

    python -m dlfinal.leakage_check [cut_date]

Rebuilds the whole data set from prices truncated at `cut_date` and compares it with the full build: every input
stamped at a date <= cut_date (features, market features, correlation matrices, idio returns) must be identical,
since it may not depend on later prices. Targets are compared up to 5 trading days before the cut (they look
forward by construction). The universe and stock order are fixed from the full build: both are chosen on data
before the test period, but the 80% price-coverage filter of the course baseline is measured on the whole sample.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import data_build
from .config import DATA_DIR, Config


def compare(full: pd.DataFrame, cut: pd.DataFrame, name: str, last) -> float:
    a = full.loc[:last] if not isinstance(full.index, pd.MultiIndex) else full.loc[(slice(None, last), slice(None)), :]
    b = cut.reindex(a.index)[a.columns] if hasattr(a, "columns") else cut.reindex(a.index)
    diff = np.nanmax(np.abs(a.values - b.values))
    same_nan = bool((np.isnan(a.values) == np.isnan(b.values)).all())
    print(f"{name:24s} max |diff| up to {pd.Timestamp(last).date()}: {diff:.2e}  NaN pattern identical: {same_nan}")
    return diff if same_nan else np.inf


def main(cut: str = "2019-06-28"):
    meta = json.loads((DATA_DIR / "meta.json").read_text())
    tickers = meta["tickers"]
    # keep the universe and stock order of the full build (see the module docstring)
    data_build.select_universe = lambda raw, cfg: sorted(tickers)
    data_build.order_stocks = lambda rets, sector_map, cfg: tickers
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        data_build.build(Config(end_date=cut), out_dir=out, verbose=False)
        dates = pd.DatetimeIndex(meta["dates"])
        last = dates[dates <= pd.Timestamp(cut)][-1]
        last_tg = dates[dates <= pd.Timestamp(cut)][-6]
        worst = max(
            compare(pd.read_parquet(DATA_DIR / "features.parquet"), pd.read_parquet(out / "features.parquet"), "stock features", last),
            compare(pd.read_parquet(DATA_DIR / "market_features.parquet"), pd.read_parquet(out / "market_features.parquet"), "market features", last),
            compare(pd.read_parquet(DATA_DIR / "idio_returns.parquet"), pd.read_parquet(out / "idio_returns.parquet"), "idio returns", last),
            compare(pd.read_parquet(DATA_DIR / "targets.parquet"), pd.read_parquet(out / "targets.parquet"), "targets (h <= 5)", last_tg),
        )
        n = int((dates <= last).sum())
        for name in ("idio_corr_63d", "raw_corr_63d"):
            d = np.abs(np.load(DATA_DIR / "matrices" / f"{name}.npy", mmap_mode="r")[:n] - np.load(out / "matrices" / f"{name}.npy"))
            print(f"{name:24s} max |diff| up to {last.date()}: {d.max():.2e}")
            worst = max(worst, float(d.max()))
    print("PASS: no input depends on later prices" if worst < 1e-5 else f"FAIL: max difference {worst:.2e}")


if __name__ == "__main__":
    main(*sys.argv[1:])
