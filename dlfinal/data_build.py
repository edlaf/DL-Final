"""Builds the dataset: universe, FF5 idiosyncratic returns, 63 stock features, 19 market features,
63-day idio / raw-return correlation matrices and forward targets.

Every value stamped at day t uses information available at the close of t only:
  * betas used to compute eps_t are estimated on days <= t-1 (rolling 252-day OLS on FF5);
  * features and matrices use trailing windows ending at t;
  * targets are forward sums of eps over t+1 .. t+h.

    python -m dlfinal.data_build

Outputs (artifacts/data/): features.parquet, market_features.parquet, returns.parquet, idio_returns.parquet,
targets.parquet, matrices/{idio,raw}_corr_63d.npy, meta.json
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from .config import DATA_DIR, FF_COLS, RAW_DIR, Config


# --------------------------------------------------------------------------- raw panels

def load_ff_daily(cfg: Config) -> pd.DataFrame:
    ff = pd.read_csv(RAW_DIR / "FamaFrench_5_Factors_daily_returns.csv")
    ff["date"] = pd.to_datetime(ff["Date"].astype(str), format="%Y%m%d")
    ff = ff.drop(columns="Date").set_index("date") / 100.0
    return ff.loc[cfg.start_date:cfg.end_date]


def load_prices(cfg: Config) -> pd.DataFrame:
    path = RAW_DIR / "sp500_prices_with_metadata.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: see README (download from the course repository)")
    raw = pd.read_parquet(path)
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw[(raw["date"] >= cfg.start_date) & (raw["date"] <= cfg.end_date)]
    return raw[raw["date"].isin(set(load_ff_daily(cfg).index))]


def select_universe(raw: pd.DataFrame, cfg: Config) -> list:
    """Top-N names by mean dollar volume before the test period, among names with >= 80% price coverage."""
    adj = raw.pivot_table(index="date", columns="ticker", values="adj_close").ffill(limit=5)
    valid = adj.columns[adj.notna().sum() >= int(len(adj) * cfg.min_coverage)]
    pre = raw[(raw["date"] < cfg.universe_selection_end) & raw["ticker"].isin(valid)]
    dv = (pre["close_unadj"] * pre["volume"]).groupby(pre["ticker"]).mean()
    return sorted(dv.nlargest(cfg.universe_top_n).index)


def load_panels(cfg: Config):
    raw = load_prices(cfg)
    ff = load_ff_daily(cfg)
    adj = raw.pivot_table(index="date", columns="ticker", values="adj_close").ffill(limit=5)
    tickers = select_universe(raw, cfg)
    raw = raw[raw["ticker"].isin(tickers)]
    piv = lambda col: raw.pivot_table(index="date", columns="ticker", values=col).reindex(index=adj.index, columns=tickers)
    panels = {"adj": adj[tickers], "open": piv("open"), "high": piv("high"), "low": piv("low"),
              "unadj": piv("close_unadj"), "volume": piv("volume"), "div": piv("dividends").fillna(0.0)}
    sector_map = pd.read_csv(RAW_DIR / "sp500_metadata.csv").set_index("ticker")["sector"].to_dict()
    return panels, ff.reindex(adj.index).fillna(0.0), sector_map


def order_stocks(rets: pd.DataFrame, sector_map: dict, cfg: Config) -> list:
    """Stocks ordered by sector, then by hierarchical clustering inside each sector (training data only)."""
    train = rets.loc[: cfg.train_end]
    order = []
    sectors = pd.Series({t: sector_map.get(t, "Unknown") for t in rets.columns})
    for sec in sorted(sectors.unique()):
        names = sectors[sectors == sec].index.tolist()
        if len(names) <= 2:
            order += sorted(names)
            continue
        dist = np.sqrt(np.clip(0.5 * (1 - train[names].corr().values), 0, None))
        np.fill_diagonal(dist, 0)
        order += [names[i] for i in leaves_list(linkage(squareform(dist, checks=False), method="average"))]
    return order


# --------------------------------------------------------------------------- FF5 rolling regression

def rolling_ff5(re: pd.DataFrame, F: pd.DataFrame, W: int):
    """Rolling OLS re_i = a + b'f over [t-W+1, t] for all stocks (cumulative sums).
    Returns betas (D, 6, N) [intercept + 5 betas] and R2 (D, N); NaN unless the full window is observed."""
    D, N = re.shape
    X = np.column_stack([np.ones(D), F.values])
    Y = re.values
    ok = ~np.isnan(Y)
    Y0 = np.where(ok, Y, 0.0)
    cs = lambda a: np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)])
    win = lambda c: c[W:] - c[:-W]
    Sxx = win(cs(X[:, :, None] * X[:, None, :]))
    Sxy = win(cs(X[:, :, None] * Y0[:, None, :]))
    Syy, Sy, cnt = win(cs(Y0 ** 2)), win(cs(Y0)), win(cs(ok.astype(float)))
    B = np.linalg.solve(Sxx, Sxy)
    r2 = 1 - (Syy - np.einsum("tkn,tkn->tn", B, Sxy)) / np.maximum(Syy - Sy ** 2 / W, 1e-12)
    full = cnt >= W
    betas = np.full((D, 6, N), np.nan); betas[W - 1:] = np.where(full[:, None, :], B, np.nan)
    R2 = np.full((D, N), np.nan); R2[W - 1:] = np.where(full, r2, np.nan)
    return betas, R2


# --------------------------------------------------------------------------- matrices

def rolling_corr(E: np.ndarray, W: int) -> np.ndarray:
    """(D, N, N) correlation of the last W rows (NaN -> 0; zero-variance stocks get 0 correlation)."""
    D, N = E.shape
    E = np.nan_to_num(E)
    out = np.full((D, N, N), np.nan, dtype=np.float32)
    for t in range(W - 1, D):
        X = E[t - W + 1: t + 1]
        X = X - X.mean(0)
        sd = np.sqrt((X ** 2).sum(0))
        sd = np.where(sd > 0, sd, np.inf)
        C = (X.T @ X) / np.outer(sd, sd)
        np.fill_diagonal(C, 1.0)
        out[t] = C
    return out


# --------------------------------------------------------------------------- features

def _rsi(p: pd.DataFrame, w: int = 14) -> pd.DataFrame:
    d = p.diff()
    up, dn = d.clip(lower=0).rolling(w).mean(), (-d.clip(upper=0)).rolling(w).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _sector_relative(x: pd.DataFrame, sectors: pd.Series) -> pd.DataFrame:
    return x - x.T.groupby(sectors).transform("mean").T


def build(cfg: Config = Config(), out_dir=DATA_DIR, verbose: bool = True):
    t0 = time.time()
    log = (lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)) if verbose else (lambda *a: None)
    P, ff, sector_map = load_panels(cfg)
    adj, op, hi, lo, unadj, vol, div = (P[k] for k in ["adj", "open", "high", "low", "unadj", "volume", "div"])
    r = adj.pct_change(fill_method=None)
    tickers = order_stocks(r.loc[r.dropna().index.min():].fillna(0.0), sector_map, cfg)
    adj, op, hi, lo, unadj, vol, div, r = (x[tickers] for x in (adj, op, hi, lo, unadj, vol, div, r))
    sectors = pd.Series({t: sector_map.get(t, "Unknown") for t in tickers})
    dates = adj.index
    log(f"panels {adj.shape}, {dates[0].date()} -> {dates[-1].date()}")

    # ---- FF5 residuals: eps_t = r_t - rf_t - beta_{t-1}' f_t ----
    re = r.sub(ff["RF"], axis=0)
    betas, R2 = rolling_ff5(re, ff[FF_COLS], cfg.beta_window)
    b_prev = np.concatenate([np.full((1, 6, len(tickers)), np.nan), betas[:-1]])
    sys_ret = np.einsum("tkn,tk->tn", b_prev[:, 1:, :], ff[FF_COLS].values)
    eps = pd.DataFrame(re.values - sys_ret, index=dates, columns=tickers)
    sys_ret = pd.DataFrame(sys_ret, index=dates, columns=tickers)

    F = {}
    for k in [1, 5, 20, 60, 120, 252]:
        F[f"ret_{k}d"] = adj.pct_change(k, fill_method=None)
    F["mom_12_1"] = adj.shift(21) / adj.shift(252) - 1
    for k in [5, 10, 20, 50, 100, 200]:
        F[f"dist_ma_{k}"] = (adj - adj.rolling(k).mean()) / adj
    F["p_to_high_252"] = adj / adj.rolling(252).max() - 1
    F["p_to_low_252"] = adj / adj.rolling(252).min() - 1
    F["rsi_14"] = _rsi(adj, 14)
    macd = adj.ewm(span=12, adjust=False).mean() - adj.ewm(span=26, adjust=False).mean()
    F["macd_norm"] = (macd - macd.ewm(span=9, adjust=False).mean()) / adj
    m20, s20 = adj.rolling(20).mean(), adj.rolling(20).std()
    F["bb_pos_20"] = (adj - m20) / (2 * s20).replace(0, np.nan)
    for k in [5, 20, 60, 252]:
        F[f"vol_{k}d"] = r.rolling(k).std()
    F["vol_ratio_5_60"] = F["vol_5d"] / F["vol_60d"]
    F["downvol_60"] = np.sqrt((r.clip(upper=0) ** 2).rolling(60).mean())
    F["skew_60"] = r.rolling(60).skew()
    F["kurt_60"] = r.rolling(60).kurt()
    F["max_ret_20"] = r.rolling(20).max()
    F["min_ret_20"] = r.rolling(20).min()
    F["parkinson_vol_20"] = np.sqrt((np.log(hi / lo) ** 2).rolling(20).mean() / (4 * np.log(2)))
    F["hl_range_5"] = ((hi - lo) / adj).rolling(5).mean()
    on, intra = op / adj.shift(1) - 1, adj / op - 1
    for k in [5, 20]:
        F[f"overnight_ret_{k}"] = on.rolling(k).sum()
        F[f"intraday_ret_{k}"] = intra.rolling(k).sum()
    dvol = adj * vol
    F["log_dvol_20"] = np.log(dvol.rolling(20).mean())
    F["volume_z_5_60"] = np.log(vol.rolling(5).mean() / vol.rolling(60).mean())
    F["amihud_20"] = (r.abs() / dvol.replace(0, np.nan)).rolling(20).mean() * 1e9
    F["div_yield_252"] = div.rolling(252).sum() / unadj
    for j, c in enumerate(["alpha"] + FF_COLS):
        name = "ff_alpha_ann" if c == "alpha" else f"beta_{c.lower().replace('-rf', '')}"
        F[name] = pd.DataFrame(betas[:, j, :] * (252 if c == "alpha" else 1), index=dates, columns=tickers)
    F["ff_r2_252"] = pd.DataFrame(R2, index=dates, columns=tickers)
    for k in [1, 5, 20, 60, 120]:
        F[f"idio_ret_{k}d"] = eps.rolling(k).sum()
    F["idio_mom_12_1"] = eps.shift(21).rolling(231).sum()
    for k in [63, 252]:
        F[f"idio_vol_{k}d"] = eps.rolling(k).std()
    F["idio_share_63"] = eps.rolling(63).var() / r.rolling(63).var()
    for k in [5, 20]:
        F[f"sys_ret_{k}d"] = sys_ret.rolling(k).sum()
    for k in ["ret_20d", "ret_60d", "idio_ret_20d"]:
        F[f"{k}_sector_rel"] = _sector_relative(F[k], sectors)
    log(f"{len(F)} price / factor features")

    # ---- correlation matrices (63d) + per-stock correlation features ----
    W = cfg.corr_window
    C_idio, C_raw = rolling_corr(eps.values, W), rolling_corr(r.values, W)
    n = len(tickers)
    ok = ~np.isnan(C_raw[:, 0, 0])
    off = lambda C: (C.sum(-1) - 1) / (n - 1)
    full = lambda: np.full((len(dates), n), np.nan)
    mc_raw, mc_idio, mkt_mode, cent = full(), full(), full(), full()
    mc_raw[ok], mc_idio[ok] = off(C_raw[ok]), off(C_idio[ok])
    w_raw, V_raw = np.linalg.eigh(C_raw[ok].astype(np.float64))
    load = V_raw[:, :, -1] * np.sign(V_raw[:, :, -1].sum(-1, keepdims=True))
    mkt_mode[ok] = load * np.sqrt(n)
    _, V_id = np.linalg.eigh(np.abs(C_idio[ok]).astype(np.float64))
    cent[ok] = np.abs(V_id[:, :, -1]) * np.sqrt(n)
    del V_raw, V_id
    for name, a in [("mean_corr_raw_63", mc_raw), ("mean_corr_idio_63", mc_idio),
                    ("market_mode_loading", mkt_mode), ("idio_centrality", cent)]:
        F[name] = pd.DataFrame(a, index=dates, columns=tickers)

    # ---- market / regime features (one row per date) ----
    C21, C252 = rolling_corr(eps.values, 21), rolling_corr(eps.values, 252)
    ok_all = ~np.isnan(C252[:, 0, 0]) & ~np.isnan(C21[:, 0, 0]) & ok
    mc21, mc252 = full(), full()
    mc21[ok_all], mc252[ok_all] = off(C21[ok_all]), off(C252[ok_all])
    mkt = ff["Mkt-RF"] + ff["RF"]
    M = pd.DataFrame(index=dates)
    for k in [5, 20, 60]:
        M[f"mkt_ret_{k}d"] = mkt.rolling(k).sum()
    for k in [20, 60]:
        M[f"mkt_vol_{k}d"] = mkt.rolling(k).std()
    for c in ["SMB", "HML", "RMW", "CMA"]:
        M[f"{c}_ret_20d"] = ff[c].rolling(20).sum()
    top_share = np.full(len(dates), np.nan); top_share[ok] = w_raw[:, -1] / n
    M["top_eig_share_raw_63"] = top_share
    M["avg_corr_raw_63"] = np.nanmean(mc_raw, axis=1)
    M["avg_corr_idio_63"] = np.nanmean(mc_idio, axis=1)
    M["avg_corr_idio_21"] = np.nanmean(mc21, axis=1)
    M["avg_corr_idio_252"] = np.nanmean(mc252, axis=1)
    M["d_avg_corr_idio_21_252"] = M["avg_corr_idio_21"] - M["avg_corr_idio_252"]
    w_id = np.full(len(dates), np.nan); w_id[ok] = np.linalg.eigvalsh(C_idio[ok].astype(np.float64))[:, -1] / n
    M["top_eig_share_idio_63"] = w_id
    fro = np.full(len(dates), np.nan)
    fro[ok_all] = np.sqrt(((C_idio[ok_all] - C252[ok_all]) ** 2).sum((-1, -2))) / n
    M["corr_change_idio_63_252"] = fro
    M["xs_dispersion_ret_20"] = F["ret_20d"].std(axis=1)
    M["avg_idio_vol_63"] = F["idio_vol_63d"].mean(axis=1)
    del C21, C252
    log("matrices and market features done")

    # ---- targets: forward idio return over h days (sum of eps_{t+1..t+h}) ----
    T = {}
    for h in (1, 5):
        T[f"fwd_idio_{h}d"] = eps.rolling(h).sum().shift(-h)
        T[f"fwd_ret_{h}d"] = adj.shift(-h) / adj - 1

    # ---- save ----
    (out_dir / "matrices").mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "matrices" / f"idio_corr_{W}d.npy", np.nan_to_num(C_idio))
    np.save(out_dir / "matrices" / f"raw_corr_{W}d.npy", np.nan_to_num(C_raw))
    long = lambda d: pd.concat({k: v.stack(future_stack=True) for k, v in d.items()}, axis=1).astype(np.float32)
    feats = long(F); feats.index.names = ["date", "ticker"]
    feats.to_parquet(out_dir / "features.parquet")
    tg = long(T); tg.index.names = ["date", "ticker"]
    tg.to_parquet(out_dir / "targets.parquet")
    M.astype(np.float32).to_parquet(out_dir / "market_features.parquet")
    r.to_parquet(out_dir / "returns.parquet")
    eps.to_parquet(out_dir / "idio_returns.parquet")
    (out_dir / "meta.json").write_text(json.dumps({
        "tickers": tickers, "sectors": sectors.tolist(), "dates": [str(d.date()) for d in dates],
        "matrix_valid": ok.tolist(), "stock_features": list(F), "market_features": list(M.columns)}, indent=1))
    log(f"saved: features {feats.shape}, targets {tg.shape}, market {M.shape}")


if __name__ == "__main__":
    build()
