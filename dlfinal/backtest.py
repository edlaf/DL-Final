"""Daily long-short backtest of a model, of the stack or of the ridge baseline, with a factor-risk penalty.

    python -m dlfinal.backtest [--period val|test] stack switch pub_idio_1d ... ridge

--period val backtests the validation period (Jan 2015 - Oct 2018) with the same settings: the final book (signal
and factor penalty) is chosen there, then reported once on the test period (default).

Each test day t (close of t), weights held over t+1:

    max_w  a'w - (lambda/2) w'S w - phi * w'B F B'w - kappa |w - w_prev|_1
    s.t.   |w_i| <= 2%,  sum w = 0,  |w|_1 <= 1

  a      Grinold expected return: a_i = IC * sigma_i * z_i * sqrt(h) / h, z = cross-sectionally z-scored forecast,
         sigma_i = trailing 63-day idio vol, IC = 0.02, h = forecast horizon (1 for the stack)
  S      Ledoit-Wolf covariance of the trailing 252 daily total returns
  B, F   FF5 betas of the stocks (rolling 252d, known at t) and trailing 252-day covariance of the FF5 factors:
         w'B F B'w is the daily variance of the book's factor return, phi scales its penalty
  kappa  10 bps (trading cost inside the optimiser); realised cost 10 bps per unit of turnover
Warm start: the book entering the first test day is the cost-free solution at the close of the day before, for
the alpha averaged over the 5 previous days (entering it is charged as turnover on day one).
Every input of day t is known at the close of t; the P&L uses the returns of t+1.
"""
import sys
import time
from functools import lru_cache

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge

from .config import BETAS, DATA_DIR, FF_COLS, FIG_DIR, MEMBERS, Config
from .data_build import load_ff_daily
from .dataset import load_data
from .train import evaluate, load_model, predict

IC, LAMBDA, WMAX, KAPPA, COST, WARM = 0.02, 5.0, 0.02, 10 / 1e4, 10 / 1e4, 5
PHIS = [0.0, 100.0, 1000.0]
STACK = list(MEMBERS)                          # stack = sum of the members' z-scores / sqrt(K)
RIDGE_ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)
SWITCH_WINDOW = 20                             # days of realised IC used to pick the member (switch)


def zscore(A: pd.DataFrame) -> np.ndarray:
    return A.sub(A.mean(1), axis=0).div(A.std(1), axis=0).values


def day_index(data, days: pd.DatetimeIndex) -> np.ndarray:
    """Index of the last trading day <= each date."""
    return data.dates.searchsorted(days, side="right") - 1


def model_z(tag: str, days: pd.DatetimeIndex, tickers):
    """(z-scored forecast of one trained model on `days`, its horizon)."""
    m, cfg, data = load_model(tag)
    A = pd.DataFrame(predict(m, data, day_index(data, days), "cpu"), index=days, columns=data.tickers)
    return zscore(A.reindex(columns=tickers)), cfg.horizon


@lru_cache(maxsize=1)
def fit_ridge():
    """Linear baseline on the same decision-date inputs (63 stock + 19 market features) and target as
    pub_idio_1d; the ridge penalty is chosen on the validation IC."""
    data = load_data(Config(), verbose=False)

    def design(d):
        X = np.concatenate([data.X[d], np.repeat(data.M[d][:, None, :], data.n, 1)], -1)
        return X.reshape(-1, X.shape[-1])

    Xtr, ytr = design(data.idx["train"]), data.y[data.idx["train"]].reshape(-1)
    ok = np.isfinite(ytr)
    vd = data.idx["val"]
    best = None
    for alpha in RIDGE_ALPHAS:
        model = Ridge(alpha=alpha).fit(Xtr[ok], ytr[ok])
        ic = evaluate(model.predict(design(vd)).reshape(len(vd), data.n), data, vd)["IC"]
        if best is None or ic > best[0]:
            best = (ic, alpha, model)
    print(f"ridge: penalty {best[1]:g}, validation IC {best[0]:.4f}", flush=True)
    return data, design, best[2]


def ridge_z(days: pd.DatetimeIndex, tickers):
    data, design, model = fit_ridge()
    di = day_index(data, days)
    A = pd.DataFrame(model.predict(design(di)).reshape(len(di), data.n), index=days, columns=data.tickers)
    return zscore(A.reindex(columns=tickers)), 1


def switch_z(days: pd.DatetimeIndex, tickers, window: int = SWITCH_WINDOW):
    """Dynamic selection: each day t, the member with the best mean rank IC over the last `window` days is used.

    Every member is scored against the next-day idio return (common yardstick). The forecast made at t-k is realised
    at the close of t-k+1 <= t, so the score of day t only uses returns known at the close of t. The selected
    member's z-score keeps its own horizon scaling sqrt(h)/h; the returned horizon is therefore 1.
    """
    data = load_data(Config(), verbose=False)                        # next-day idio returns (data.fwd, h = 1)
    di = day_index(data, days)
    ext = np.arange(di.min() - window, di.max() + 1)                 # decision days incl. the scoring window
    ext_days = data.dates[ext]
    Z, IC_ = [], []
    for t in STACK:
        z, h = model_z(t, ext_days, data.tickers)
        Z.append(z * np.sqrt(h) / h)
        ic = []
        for k, d in enumerate(ext):
            ok = np.isfinite(z[k]) & np.isfinite(data.fwd[d])
            ic.append(stats.spearmanr(z[k, ok], data.fwd[d, ok])[0] if ok.sum() >= 20 else np.nan)
        IC_.append(ic)
    Z, IC_ = np.stack(Z), np.array(IC_)                              # (M, E, N), (M, E)
    pos = di - ext[0]                                                # position of each decision day in ext
    score = np.stack([np.nanmean(IC_[:, p - window: p], 1) for p in pos], 1)   # days p-window .. p-1 only
    pick = np.nanargmax(score, 0)
    share = pd.Series(np.array(STACK)[pick]).value_counts(normalize=True).round(2).to_dict()
    print(f"switch ({window}d): share of days per member {share}", flush=True)
    out = pd.DataFrame(Z[pick, pos], index=days, columns=data.tickers).reindex(columns=tickers)
    return out.values, 1


def signal_z(tag: str, days: pd.DatetimeIndex, tickers):
    """(z-scored signal on `days`, horizon) for a model name, 'stack', 'switch' or 'ridge'."""
    if tag == "ridge":
        return ridge_z(days, tickers)
    if tag == "switch":
        return switch_z(days, tickers)
    if tag == "stack":
        return sum(np.nan_to_num(model_z(t, days, tickers)[0]) for t in STACK) / np.sqrt(len(STACK)), 1
    return model_z(tag, days, tickers)


def perf(net: np.ndarray, gross: np.ndarray, turnover: np.ndarray, lev: np.ndarray) -> dict:
    """Annualised metrics of a daily net return series (252 days a year)."""
    eq = np.cumprod(1 + net)
    cagr = eq[-1] ** (252 / len(net)) - 1
    mdd = (eq / np.maximum.accumulate(eq) - 1).min()
    downside = np.sqrt((np.minimum(net, 0) ** 2).mean())
    ann = np.sqrt(252)
    return {"CAGR": cagr, "Sharpe": net.mean() / net.std() * ann, "Sortino": net.mean() / downside * ann,
            "MaxDD": mdd, "Calmar": cagr / abs(mdd), "Vol": net.std() * ann, "Win rate": float((net > 0).mean()),
            "Turnover/day": turnover.mean(), "Gross Sharpe": gross.mean() / gross.std() * ann, "Gross lev": lev.mean()}


def risk_inputs(rets: pd.DataFrame, betas: np.ndarray, fac: np.ndarray, p: int):
    """Cholesky factor of the Ledoit-Wolf covariance and B chol(F) at position p (trailing 252 days)."""
    N = rets.shape[1]
    S = LedoitWolf().fit(rets.values[p - 251: p + 1]).covariance_
    B = betas[p]
    B = np.where(np.isfinite(B), B, np.nanmean(B, 0))                    # missing beta -> cross-sectional mean
    F = np.cov(fac[p - 251: p + 1].T)
    return np.linalg.cholesky(S + 1e-10 * np.eye(N)), B @ np.linalg.cholesky(F + 1e-12 * np.eye(len(FF_COLS)))


class Book:
    """Risk inputs and the convex problem of one backtest period; run() trades a given alpha path."""

    def __init__(self, period: str = "test", betas_fn=None):
        """betas_fn(dates, tickers) -> (D, N, 5) FF5 betas used by the factor penalty (default: rolling 252-day)."""
        t0 = time.time()
        cfg = Config()
        r = pd.read_parquet(DATA_DIR / "returns.parquet")
        self.tickers = list(r.columns)
        N = self.N = len(self.tickers)
        start = r.apply(lambda s: s.first_valid_index()).max()           # every name listed
        rets = self.rets = r.loc[start:].iloc[1:].fillna(0.0)
        idio = pd.read_parquet(DATA_DIR / "idio_returns.parquet").reindex(index=rets.index, columns=self.tickers)
        self.sigma = idio.rolling(63, min_periods=40).std().values
        if betas_fn is None:
            feats = pd.read_parquet(DATA_DIR / "features.parquet", columns=BETAS)
            betas = np.stack([feats[b].unstack("ticker").reindex(index=rets.index, columns=self.tickers).values
                              for b in BETAS], -1)
        else:
            betas = betas_fn(rets.index, self.tickers)
        fac = load_ff_daily(cfg)[FF_COLS].reindex(rets.index).fillna(0.0).values

        data = load_data(cfg, verbose=False)
        days = data.dates[data.idx[period]]
        self.days = days[days < rets.index[-1]]                          # the P&L needs day t+1
        pos = self.pos = rets.index.searchsorted(self.days)
        self.R_tot, self.R_idio = rets.values[pos + 1], np.nan_to_num(idio.values[pos + 1])
        self.L0, self.G0 = risk_inputs(rets, betas, fac, pos[0] - 1)     # close before the period
        self.Ls, self.Gs = map(np.array, zip(*[risk_inputs(rets, betas, fac, p) for p in pos]))
        self.pre_days = rets.index[pos[0] - WARM: pos[0]]
        print(f"{period}: {len(self.days)} days, risk inputs ready ({time.time()-t0:.0f}s)", flush=True)

        self.a_p, self.wp_p = cp.Parameter(N), cp.Parameter(N)
        self.L_p, self.G_p = cp.Parameter((N, N)), cp.Parameter((N, len(FF_COLS)))
        self.kappa_p, self.phi_p = cp.Parameter(nonneg=True), cp.Parameter(nonneg=True)
        self.w = cp.Variable(N)
        objective = (self.a_p @ self.w - 0.5 * LAMBDA * cp.sum_squares(self.L_p.T @ self.w)
                     - self.phi_p * cp.sum_squares(self.G_p.T @ self.w) - self.kappa_p * cp.norm1(self.w - self.wp_p))
        self.prob = cp.Problem(cp.Maximize(objective),
                               [self.w >= -WMAX, self.w <= WMAX, cp.sum(self.w) == 0, cp.norm1(self.w) <= 1])

    def alpha(self, Z: np.ndarray, h: int, pos: np.ndarray) -> np.ndarray:
        """Grinold expected return of z-scores Z on rows `pos` of the return index."""
        return np.nan_to_num(IC * self.sigma[pos] * Z * np.sqrt(h) / h)

    def solve(self):
        for solver in (cp.CLARABEL, cp.SCS):                              # SCS as fallback
            try:
                self.prob.solve(solver=solver)
            except Exception:                                             # solver / data-formatting failure
                continue
            if self.w.value is not None:
                return self.w.value.copy()
        return None

    def run(self, A: np.ndarray, A0: np.ndarray, phi: float, kappa: float = KAPPA) -> dict:
        """Trade the alpha path A (days x N) from the warm-start book of alpha A0; daily series."""
        N = self.N
        self.phi_p.value = phi
        self.a_p.value, self.wp_p.value, self.L_p.value, self.G_p.value = A0, np.zeros(N), self.L0, self.G0
        self.kappa_p.value = 0.0
        w_prev = self.solve()                                            # warm start, no trading cost
        w_prev = np.zeros(N) if w_prev is None else w_prev
        entry = np.abs(w_prev).sum()
        self.kappa_p.value = kappa
        out = {k: [] for k in ("gross", "gross_idio", "turnover", "lev")}
        n_fail = 0
        for t in range(len(self.days)):
            self.a_p.value, self.wp_p.value, self.L_p.value, self.G_p.value = A[t], w_prev, self.Ls[t], self.Gs[t]
            w_new = self.solve()
            if w_new is None:                                            # keep the book if both solvers fail
                w_new, n_fail = w_prev, n_fail + 1
            out["turnover"].append(np.abs(w_new - w_prev).sum() + (entry if t == 0 else 0.0))
            out["lev"].append(np.abs(w_new).sum())
            out["gross"].append(w_new @ self.R_tot[t])
            out["gross_idio"].append(w_new @ self.R_idio[t])
            w_prev = w_new
        out = {k: np.array(v) for k, v in out.items()}
        out["net"] = out["gross"] - out["turnover"] * COST
        out["net_idio"] = out["gross_idio"] - out["turnover"] * COST
        out["failed days"] = n_fail
        return out

    def summary(self, res: dict) -> dict:
        ni = res["net_idio"]
        return {**perf(res["net"], res["gross"], res["turnover"], res["lev"]),
                "Sharpe idio": ni.mean() / ni.std() * np.sqrt(252), "failed days": res["failed days"]}


def main(tags, period: str = "test"):
    t0 = time.time()
    book = Book(period)
    rows, daily = [], {}
    for tag in tags:
        Z, h = signal_z(tag, book.days, book.tickers)
        Z0, _ = signal_z(tag, book.pre_days, book.tickers)
        A = book.alpha(Z, h, book.pos)
        A0 = book.alpha(Z0, h, np.arange(book.pos[0] - WARM, book.pos[0])).mean(0)
        for phi in PHIS:
            res = book.run(A, A0, phi)
            for k in ("net", "gross", "turnover"):
                daily[f"{tag}|{phi:g}|{k}"] = res[k]
            rows.append({"model": tag, "phi": phi, **book.summary(res)})
            print(f"done {tag} phi {phi:g}: Sharpe {rows[-1]['Sharpe']:.2f} ({time.time()-t0:.0f}s)", flush=True)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    name = "_".join(tags) + ("" if period == "test" else f"_{period}")
    pd.DataFrame(daily, index=book.rets.index[book.pos + 1]).to_csv(FIG_DIR / f"backtest_daily_{name}.csv")
    table = pd.DataFrame(rows)
    table.to_csv(FIG_DIR / f"backtest_{name}.csv", index=False)
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    args = sys.argv[1:]
    period = "test"
    if args[:1] == ["--period"]:
        period, args = args[1], args[2:]
    main(args or ["stack"], period)
