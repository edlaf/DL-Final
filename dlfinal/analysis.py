"""Analyses for the notebook: bootstrap significance and permutation feature importance.

Bootstrap: stationary bootstrap (Politis-Romano) of daily series, mean block length 20 days, so that the
autocorrelation of returns and of overlapping-horizon ICs is kept.
Importance: on the validation period, the features of one group are shuffled across stocks (independently each
day, on every date the model's 40-day window reads), and the drop of the rank IC is measured. The correlation
graph is "removed" by giving the model zero correlation matrices.
"""
import numpy as np
import pandas as pd
from scipy import stats

from .train import get_device, load_model, predict

BLOCK, N_BOOT, SEED = 20, 2000, 42

# each feature goes to the FIRST group with a matching name fragment (order matters: e.g. idio_ret_20d_sector_rel is
# sector-relative, idio_ret_5d is idiosyncratic, max_ret_20 is a tail measure, ret_5d is a return)
GROUPS = {
    "sector-relative": ("_sector_rel",),
    "correlation structure": ("mean_corr", "market_mode", "idio_centrality"),
    "overnight / intraday": ("overnight", "intraday"),
    "idiosyncratic": ("idio_",),
    "factor exposures": ("ff_", "beta_", "sys_ret"),
    "liquidity & dividend": ("log_dvol", "volume_z", "amihud", "div_yield"),
    "volatility & tails": ("vol_", "downvol", "skew", "kurt", "max_ret", "min_ret", "parkinson", "hl_range"),
    "returns & momentum": ("ret_", "mom_", "dist_ma", "p_to_", "rsi", "macd", "bb_"),
}


def group_of(name: str) -> str:
    return next(g for g, frags in GROUPS.items() if any(f in name for f in frags))


def stationary_indices(T: int, rng) -> np.ndarray:
    idx = np.empty(T, dtype=int)
    idx[0] = rng.integers(T)
    for t in range(1, T):
        idx[t] = rng.integers(T) if rng.random() < 1 / BLOCK else (idx[t - 1] + 1) % T
    return idx


def sharpe(x) -> float:
    return float(np.mean(x) / np.std(x) * np.sqrt(252))


def bootstrap(series: dict, stat=sharpe, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Point estimate, 95% interval and share of draws <= 0 for each daily series (same draws for all)."""
    names = list(series)
    X = np.column_stack([np.asarray(series[k], dtype=float) for k in names])
    rng = np.random.default_rng(SEED)
    draws = np.array([[stat(X[idx, j]) for j in range(X.shape[1])]
                      for idx in (stationary_indices(len(X), rng) for _ in range(n_boot))])
    return pd.DataFrame({"estimate": [stat(X[:, j]) for j in range(X.shape[1])],
                         "2.5%": np.percentile(draws, 2.5, 0), "97.5%": np.percentile(draws, 97.5, 0),
                         "P(<= 0)": (draws <= 0).mean(0)}, index=names)


def daily_ic(fc: np.ndarray, fwd: np.ndarray) -> np.ndarray:
    out = []
    for f, y in zip(fc, fwd):
        ok = np.isfinite(f) & np.isfinite(y)
        out.append(stats.spearmanr(f[ok], y[ok])[0] if ok.sum() > 20 else np.nan)
    return np.array(out)


def permutation_importance(tag: str = "pub_idio_1d", split: str = "val") -> pd.DataFrame:
    """Drop of the daily rank IC (next-day idio return) when a feature group is shuffled across stocks."""
    model, cfg, data = load_model(tag)
    device = get_device(cfg)
    model = model.to(device)
    d = data.idx[split]
    fwd1 = data.fwd[d]
    base = daily_ic(predict(model, data, d, device), fwd1)
    lo = int(data.token_index(d[:1]).min())
    rng = np.random.default_rng(SEED)
    X0 = data.X
    rows = [{"removed": "none (full model)", "features": 0, "IC": np.nanmean(base), "IC drop": 0.0}]
    for g in GROUPS:
        cols = [j for j, n in enumerate(data.feat_names) if group_of(n) == g]
        Xp = X0.copy()
        for t in range(lo, d[-1] + 1):
            Xp[t][:, cols] = Xp[t][rng.permutation(data.n)][:, cols]
        data.X = Xp
        ic = daily_ic(predict(model, data, d, device), fwd1)
        rows.append({"removed": g, "features": len(cols), "IC": np.nanmean(ic), "IC drop": np.nanmean(base - ic)})
    data.X = X0
    C0 = data.corr
    data.corr = np.zeros_like(C0)
    ic = daily_ic(predict(model, data, d, device), fwd1)
    rows.append({"removed": "correlation graph (zero matrices)", "features": 0, "IC": np.nanmean(ic),
                 "IC drop": np.nanmean(base - ic)})
    data.corr = C0
    return pd.DataFrame(rows)
