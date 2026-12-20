"""Daily long-short backtest of a model, of the stack or of the ridge baseline, with a factor-risk penalty.

    python -m dlfinal.backtest [--period val|test] stack pub_idio_1d ... ridge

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


def signal_z(tag: str, days: pd.DatetimeIndex, tickers):
    """(z-scored signal on `days`, horizon) for a model name, 'stack' or 'ridge'."""
    if tag == "ridge":
        return ridge_z(days, tickers)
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


def main(tags, period: str = "test"):
    t0 = time.time()
    cfg = Config()
    r = pd.read_parquet(DATA_DIR / "returns.parquet")
    tickers = list(r.columns)
    N = len(tickers)
    start = r.apply(lambda s: s.first_valid_index()).max()               # every name listed
    rets = r.loc[start:].iloc[1:].fillna(0.0)
    idio = pd.read_parquet(DATA_DIR / "idio_returns.parquet").reindex(index=rets.index, columns=tickers)
    sigma = idio.rolling(63, min_periods=40).std().values
    feats = pd.read_parquet(DATA_DIR / "features.parquet", columns=BETAS)
    betas = np.stack([feats[b].unstack("ticker").reindex(index=rets.index, columns=tickers).values for b in BETAS], -1)
    fac = load_ff_daily(cfg)[FF_COLS].reindex(rets.index).fillna(0.0).values

    data = load_data(cfg, verbose=False)
    days = data.dates[data.idx[period]]
    days = days[days < rets.index[-1]]                                   # the P&L needs day t+1
    pos = rets.index.searchsorted(days)
    R_tot, R_idio = rets.values[pos + 1], np.nan_to_num(idio.values[pos + 1])
    L0, G0 = risk_inputs(rets, betas, fac, pos[0] - 1)                   # close before the test period
    Ls, Gs = map(np.array, zip(*[risk_inputs(rets, betas, fac, p) for p in pos]))
    pre_days = rets.index[pos[0] - WARM: pos[0]]
    print(f"{len(days)} test days, risk inputs ready ({time.time()-t0:.0f}s)", flush=True)

    a_p, wp_p, L_p, G_p = cp.Parameter(N), cp.Parameter(N), cp.Parameter((N, N)), cp.Parameter((N, len(FF_COLS)))
    kappa_p, phi_p = cp.Parameter(nonneg=True), cp.Parameter(nonneg=True)
    w = cp.Variable(N)
    objective = (a_p @ w - 0.5 * LAMBDA * cp.sum_squares(L_p.T @ w) - phi_p * cp.sum_squares(G_p.T @ w)
                 - kappa_p * cp.norm1(w - wp_p))
    prob = cp.Problem(cp.Maximize(objective), [w >= -WMAX, w <= WMAX, cp.sum(w) == 0, cp.norm1(w) <= 1])

    def solve():
        for solver in (cp.CLARABEL, cp.SCS):                              # SCS as fallback
            try:
                prob.solve(solver=solver)
            except Exception:                                             # solver / data-formatting failure
                continue
            if w.value is not None:
                return w.value.copy()
        return None

    rows, daily = [], {}
    for tag in tags:
        Z, h = signal_z(tag, days, tickers)
        A = np.nan_to_num(IC * sigma[pos] * Z * np.sqrt(h) / h)
        Z0, _ = signal_z(tag, pre_days, tickers)
        A0 = np.nan_to_num(IC * sigma[pos[0] - WARM: pos[0]] * Z0 * np.sqrt(h) / h).mean(0)
        for phi in PHIS:
            phi_p.value = phi
            a_p.value, wp_p.value, L_p.value, G_p.value, kappa_p.value = A0, np.zeros(N), L0, G0, 0.0
            w_prev = solve()                                             # warm start, no trading cost
            w_prev = np.zeros(N) if w_prev is None else w_prev
            entry = np.abs(w_prev).sum()
            kappa_p.value = KAPPA
            gross, gross_idio, turnover, lev, n_fail = [], [], [], [], 0
            for t in range(len(days)):
                a_p.value, wp_p.value, L_p.value, G_p.value = A[t], w_prev, Ls[t], Gs[t]
                w_new = solve()
                if w_new is None:                                        # keep the book if both solvers fail
                    w_new, n_fail = w_prev, n_fail + 1
                turnover.append(np.abs(w_new - w_prev).sum() + (entry if t == 0 else 0.0))
                lev.append(np.abs(w_new).sum())
                gross.append(w_new @ R_tot[t])
                gross_idio.append(w_new @ R_idio[t])
                w_prev = w_new
            gross, gross_idio, turnover, lev = map(np.array, (gross, gross_idio, turnover, lev))
            net, net_idio = gross - turnover * COST, gross_idio - turnover * COST
            daily[f"{tag}|{phi:g}|net"] = net
            daily[f"{tag}|{phi:g}|gross"] = gross
            daily[f"{tag}|{phi:g}|turnover"] = turnover
            rows.append({"model": tag, "phi": phi, **perf(net, gross, turnover, lev),
                         "Sharpe idio": net_idio.mean() / net_idio.std() * np.sqrt(252), "failed days": n_fail})
            print(f"done {tag} phi {phi:g}: Sharpe {rows[-1]['Sharpe']:.2f} ({time.time()-t0:.0f}s)", flush=True)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    name = "_".join(tags) + ("" if period == "test" else f"_{period}")
    pd.DataFrame(daily, index=rets.index[pos + 1]).to_csv(FIG_DIR / f"backtest_daily_{name}.csv")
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
