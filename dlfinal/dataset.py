"""Loads the built data into dense arrays and builds date batches."""
import json
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm, rankdata

from .config import DATA_DIR, Config
from .rmt import rmt_filter_all


@dataclass
class Data:
    cfg: Config
    dates: pd.DatetimeIndex
    tickers: List[str]
    sector_ids: np.ndarray        # (N,)
    sector_names: List[str]
    feat_names: List[str]
    X: np.ndarray                 # (D, N, F) cross-sectional rank-gauss features, NaN -> 0
    M: np.ndarray                 # (D, G) market features, standardised with train statistics
    corr: np.ndarray              # (D, 2, N, N) idio / raw 63d correlations (filtered), 0 where unavailable
    y: np.ndarray                 # (D, N) target / y_scale (NaN where missing)
    fwd: np.ndarray               # (D, N) forward idio return over the horizon
    fwd_ret: np.ndarray           # (D, N) forward total return over the horizon
    y_scale: float
    idx: Dict[str, np.ndarray] = field(default_factory=dict)
    week_idx: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n(self):
        return len(self.tickers)

    @property
    def n_feat(self):
        return self.X.shape[-1]

    def token_index(self, d: np.ndarray) -> np.ndarray:
        L, s = self.cfg.n_time_tokens, self.cfg.time_stride
        return np.asarray(d)[:, None] - (np.arange(L - 1, -1, -1) * s)[None, :]

    def batch(self, d: np.ndarray, device) -> Dict[str, torch.Tensor]:
        d = np.asarray(d)
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)
        y = self.y[d]
        return {"X": to(self.X[self.token_index(d)].transpose(0, 2, 1, 3)),     # (B, N, L, F)
                "corr": to(self.corr[d]), "mkt": to(self.M[d]),
                "y": to(np.nan_to_num(y)), "mask": to(~np.isnan(y))}


def load_matrix(name: str, cfg: Config, valid: np.ndarray) -> np.ndarray:
    C = np.load(DATA_DIR / "matrices" / f"{name}.npy")
    if cfg.corr_filter == "none":
        return C
    cache = DATA_DIR / "matrices" / f"{name}_rmt.npy"
    if cache.exists():
        return np.load(cache)
    Fm = rmt_filter_all(C, cfg.corr_window, valid)
    np.save(cache, Fm)
    return Fm


def load_data(cfg: Config, verbose: bool = True) -> Data:
    meta = json.loads((DATA_DIR / "meta.json").read_text())
    tickers = meta["tickers"]
    feats = pd.read_parquet(DATA_DIR / "features.parquet")
    feat_names = list(feats.columns)
    dates = feats.index.get_level_values("date").unique().sort_values()
    D, N = len(dates), len(tickers)
    full = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    cube = lambda df, cols: df.reindex(full)[cols].values.reshape(D, N, len(cols)).astype(np.float32)

    # cross-sectional rank -> normal quantile, per date and feature (that date's cross-section only)
    X = cube(feats, feat_names)
    r = rankdata(X, axis=1, nan_policy="omit")
    cnt = np.isfinite(X).sum(1, keepdims=True)
    X = np.nan_to_num(norm.ppf((r - 0.5) / np.maximum(cnt, 1))).astype(np.float32)

    h = cfg.horizon
    tg = pd.read_parquet(DATA_DIR / "targets.parquet")
    T = cube(tg, [f"fwd_idio_{h}d", f"fwd_ret_{h}d"])
    fwd, fwd_ret = T[..., 0], T[..., 1]
    if cfg.target_kind == "idio":
        target = fwd.copy()
    elif cfg.target_kind == "idio_xsnorm":      # every date weighs the same in the loss
        target = fwd / np.nanmean(np.abs(fwd), axis=1, keepdims=True)
    else:
        raise ValueError(cfg.target_kind)

    M = pd.read_parquet(DATA_DIR / "market_features.parquet").reindex(dates)
    valid = np.array(meta["matrix_valid"])
    W = cfg.corr_window
    corr = np.stack([load_matrix(f"idio_corr_{W}d", cfg, valid), load_matrix(f"raw_corr_{W}d", cfg, valid)], 1)

    # ---- splits on decision dates (a training target must end before the validation period) ----
    L, s = cfg.n_time_tokens, cfg.time_stride
    first = max((L - 1) * s, int(np.argmax(corr[:, 0, 0, 1] != 0)), dates.searchsorted(pd.Timestamp(cfg.train_start)))
    days = np.arange(first, D - h)
    days = days[np.isfinite(target[days]).mean(1) > 0.9]
    t_end = dates[np.minimum(days + h, D - 1)]
    dd = dates[days]
    idx = {"train": days[t_end <= pd.Timestamp(cfg.train_end)],
           "val": days[(dd > pd.Timestamp(cfg.train_end)) & (t_end <= pd.Timestamp(cfg.val_end))],
           "test": days[dd >= pd.Timestamp(cfg.test_start)]}
    wk = pd.Series(np.arange(D), index=dates).groupby(dates.to_period("W-FRI")).max().values
    week_idx = {k: np.intersect1d(v, wk) for k, v in idx.items()}

    tr = idx["train"]
    Mv = M.values.astype(np.float64)
    M = np.nan_to_num((Mv - np.nanmean(Mv[tr], 0)) / (np.nanstd(Mv[tr], 0) + 1e-8)).astype(np.float32)
    M = np.clip(M, -cfg.mkt_clip, cfg.mkt_clip)
    if cfg.target_xs_demean:
        target = target - np.nanmean(target, axis=1, keepdims=True)
    y_scale = float(np.nanstd(target[tr]))

    sector_names = sorted(set(meta["sectors"]))
    sector_ids = np.array([sector_names.index(x) for x in meta["sectors"]])
    if verbose:
        print(f"X {X.shape} | market {M.shape} | corr {corr.shape} | target std {y_scale:.4f} (h={h}d, {cfg.target_kind})")
        for k in idx:
            print(f"{k:5s}: {len(idx[k]):5d} days  {dates[idx[k][0]].date()} -> {dates[idx[k][-1]].date()}")
    return Data(cfg, dates, tickers, sector_ids, sector_names, feat_names, X, M, corr, target / y_scale,
                fwd, fwd_ret, y_scale, idx, week_idx)
