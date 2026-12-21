"""Like-for-like comparison with the course baseline: its own portfolio pipeline, with our alpha.

    python -m dlfinal.baseline_pipeline

This module reproduces the baseline notebook (systematic_equity_strategy.ipynb, Parts 1, 5-8): the top-100 universe
by dollar volume before 1 Nov 2018, weekly Friday-close returns, a Ledoit-Wolf covariance of the last 52 weekly
returns, PyPortfolioOpt long-only optimisation (weights in [0, 2%], sectors <= 25%, L2 regularisation gamma 0.1) for
its three objectives (maximum Sharpe, target risk 15%, target return 10%), 10 bps per unit of turnover, and its
performance formulas. Only the alpha changes: the baseline's walk-forward ML ensemble is replaced by the z-scored
forecast of a trained model, made at the Friday close (data up to that close only) for the next week.
The baseline's own results are read from the course outputs (artifacts/baseline/strategy_equity_curves.csv,
strategy_performance_metrics.csv, copied unchanged), produced by the unchanged notebook on the same universe and period.
"""
import warnings

import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier, risk_models
from pypfopt.objective_functions import L2_reg

from .backtest import signal_z
from .config import FIG_DIR, RAW_DIR, ROOT

START, END = "2000-01-01", "2020-11-24"
BACKTEST_START = "2018-11-01"
MAX_WEIGHT, SECTOR_CAP, MIN_STOCKS, COST_BPS = 0.02, 0.25, 30, 10.0
TARGET_RISK, TARGET_RETURN = 0.15, 0.10
OBJECTIVES = ("max_sharpe", "target_risk", "target_return")
SIGNALS = ("pub_idio_5d", "pub_idio_1d", "stack", "ridge")
COURSE_DIR = ROOT / "artifacts" / "baseline"              # the course notebook's outputs (copied unchanged)


def weekly_data():
    """Weekly returns of the baseline's universe and weekly FF factors (baseline notebook, Part 1)."""
    prices = pd.read_parquet(RAW_DIR / "sp500_prices_with_metadata.parquet")
    prices["date"] = pd.to_datetime(prices["date"])
    ff = pd.read_csv(RAW_DIR / "FamaFrench_5_Factors_daily_returns.csv")
    ff["date"] = pd.to_datetime(ff["Date"].astype(str), format="%Y%m%d")
    ff = ff.drop(columns="Date")
    for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]:
        ff[c] = ff[c] / 100.0
    prices = prices[(prices["date"] >= START) & (prices["date"] <= END)]
    ff = ff[(ff["date"] >= START) & (ff["date"] <= END)]
    prices = prices[prices["date"].isin(set(ff["date"]))]
    panel = prices.pivot_table(index="date", columns="ticker", values="adj_close").ffill(limit=5)
    valid = panel.columns[panel.notna().sum() >= int(len(panel) * 0.8)]
    pre = prices[(prices["date"] < BACKTEST_START) & prices["ticker"].isin(valid)]
    top = set((pre["close_unadj"] * pre["volume"]).groupby(pre["ticker"]).mean().nlargest(100).index)
    panel = panel[[c for c in panel.columns if c in top]]
    weekly = panel.resample("W-FRI").last().dropna(how="all").pct_change().dropna(how="all")
    ffw = ff.set_index("date").resample("W-FRI").apply(lambda x: (1 + x).prod() - 1)
    common = weekly.index.intersection(ffw.index)
    meta = pd.read_csv(RAW_DIR / "sp500_metadata.csv")
    return weekly.loc[common], ffw.loc[common], meta.set_index("ticker")["sector"].to_dict()


def covariance(returns: pd.DataFrame, shrinkage: float = 0.2) -> pd.DataFrame:
    """Ledoit-Wolf, with the baseline's fallback (manual shrinkage to the diagonal + small ridge) on failure."""
    clean = returns.dropna(axis=1, how="any")
    if clean.shape[1] < 2:
        return pd.DataFrame()
    try:
        return risk_models.CovarianceShrinkage(clean).ledoit_wolf()
    except Exception:
        cov = clean.cov()
        c = (1 - shrinkage) * cov.values + shrinkage * np.diag(np.diag(cov.values)) + 1e-6 * np.eye(len(cov))
        return pd.DataFrame(c, index=cov.index, columns=cov.columns)


def optimise(objective: str, alpha: pd.Series, cov: pd.DataFrame, sectors: dict, rf_weekly: float) -> pd.Series:
    assets = alpha.dropna().index.intersection(cov.index).tolist()
    if len(assets) < MIN_STOCKS:
        return pd.Series(dtype=float)
    smap = {a: sectors.get(a, "Unknown") for a in assets}
    try:
        ef = EfficientFrontier(alpha.loc[assets], cov.loc[assets, assets], weight_bounds=(0, MAX_WEIGHT))
        ef.add_sector_constraints(smap, {s: 0.0 for s in set(smap.values())}, {s: SECTOR_CAP for s in set(smap.values())})
        ef.add_objective(L2_reg, gamma=0.1)
        if objective == "max_sharpe":
            ef.max_sharpe(risk_free_rate=rf_weekly)
        elif objective == "target_risk":
            ef.efficient_risk(target_volatility=TARGET_RISK / np.sqrt(52))
        else:
            ef.efficient_return(target_return=TARGET_RETURN / 52)
        w = ef.clean_weights()
        return pd.Series({k: v for k, v in w.items() if v > 1e-6})
    except Exception:                                     # the baseline skips the week (zero return) on failure
        return pd.Series(dtype=float)


def run(signal: str, weekly, ffw, sectors) -> dict:
    """Weekly results of the three objectives for one of our signals (baseline loop, Part 7)."""
    all_dates = weekly.index
    start = all_dates.get_indexer([pd.Timestamp(BACKTEST_START)], method="bfill")[0]
    dates = all_dates[start:-1]
    tickers = list(weekly.columns)
    Z, _ = signal_z(signal, pd.DatetimeIndex(dates), tickers)          # forecast at each Friday close
    res = {o: [] for o in OBJECTIVES}
    prev = {o: pd.Series(dtype=float) for o in OBJECTIVES}
    nxt = weekly.shift(-1)
    for k, dt in enumerate(dates):
        alpha = pd.Series(Z[k], index=tickers).dropna()
        alpha = (alpha - alpha.mean()) / alpha.std()
        cov = covariance(weekly.loc[:dt].iloc[-52:])
        rf = ffw.loc[dt, "RF"]
        for o in OBJECTIVES:
            w = optimise(o, alpha, cov, sectors, rf) if not cov.empty else pd.Series(dtype=float)
            if w.empty:
                res[o].append({"date": dt, "return": 0.0, "turnover": 0.0, "cost": 0.0})
                continue
            turnover = w.abs().sum() if prev[o].empty else (w - prev[o].reindex(w.index, fill_value=0)).abs().sum()
            cost = turnover * COST_BPS / 1e4
            r = np.nansum(w.reindex(nxt.columns, fill_value=0).values * nxt.loc[dt].values) - cost
            res[o].append({"date": dt, "return": r, "turnover": turnover, "cost": cost})
            prev[o] = w
    out = {}
    for o in OBJECTIVES:
        df = pd.DataFrame(res[o]).set_index("date")
        df["equity"] = (1 + df["return"]).cumprod()
        out[o] = df
    return out


def metrics(df: pd.DataFrame, rf_annual: float) -> dict:
    """The baseline notebook's performance formulas (Part 8), weekly data."""
    r, eq = df["return"], df["equity"]
    n_years = len(r) / 52
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / n_years) - 1           # as in the notebook: from the first week's equity
    vol = r.std() * np.sqrt(52)
    sharpe = (r.mean() - rf_annual / 52) / r.std() * np.sqrt(52)
    down = r[r < 0].std() * np.sqrt(52)
    mdd = (eq / eq.cummax() - 1).min()
    return {"CAGR": cagr, "Volatility": vol, "Sharpe": sharpe, "Sortino": (cagr - rf_annual) / down,
            "Max Drawdown": mdd, "Calmar": cagr / abs(mdd), "Win Rate": (r > 0).mean(),
            "Avg Turnover": df["turnover"].mean(), "Avg Cost (bps)": df["cost"].mean() * 1e4}


def main(signals=SIGNALS):
    warnings.filterwarnings("ignore")
    weekly, ffw, sectors = weekly_data()
    rf_annual = ffw["RF"].mean() * 52
    rows, curves = [], {}
    for sig in signals:
        out = run(sig, weekly, ffw, sectors)
        for o, df in out.items():
            rows.append({"alpha": sig, "objective": o, **metrics(df, rf_annual)})
            curves[f"{sig}|{o}"] = df["equity"]
        print(f"done {sig}: max-Sharpe book Sharpe {rows[-3]['Sharpe']:.2f}", flush=True)
    base = pd.read_csv(COURSE_DIR / "strategy_performance_metrics.csv")
    for _, b in base.iterrows():
        alpha = "market" if "Market" in b["Strategy"] else "baseline ML ensemble"
        rows.append({"alpha": alpha, "objective": b["Strategy"] if alpha != "market" else "-",
                     **{k: b[k] for k in base.columns if k != "Strategy"}})
    table = pd.DataFrame(rows)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(FIG_DIR / "baseline_pipeline.csv", index=False)
    pd.DataFrame(curves).to_csv(FIG_DIR / "baseline_pipeline_equity.csv")
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))
    return table


if __name__ == "__main__":
    main()
