"""Deep-learning denoising of the factor exposures used by the risk model.

    python -m dlfinal.betas            # train, compare the beta forecasts, backtest the book with each beta source
    python -m dlfinal.betas final      # the final book (idio 5-day signal, network betas): daily series

The factor penalty of the optimiser uses each stock's FF5 betas. The rolling 252-day OLS betas are noisy: they
correlate only 0.3-0.55 with the betas realised over the next quarter, and they are too dispersed. Target: the
betas realised over the next 63 trading days (OLS of excess returns on FF5 over t+1 .. t+63).

Estimators of that target, all using information up to the close of t:
  * raw      : the rolling 252-day beta (what the optimiser uses);
  * vasicek  : per factor, a + b * raw beta, fitted by pooled OLS on the training period (classic shrinkage);
  * linear   : per factor, ridge on the same inputs as the network at date t (all windows, all factors);
  * network  : the AlphaTransformer (time attention over the last 40 days, correlation-biased attention across
               stocks, dropout 0.4, feature dropout 0.2) with a 5-output head, trained with a Huber loss.
Inputs per stock and day: see beta_panels (36 features: multi-window betas, their standard errors, sector means,
Dimson beta, R2, volatility, liquidity).
Training targets end before the validation period (2015). The book (idio 5-day signal, phi = 1000) is then
backtested on the validation and test periods with each beta source.
"""
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F_
from sklearn.linear_model import Ridge

from .backtest import WARM, Book, signal_z
from .config import CKPT_DIR, DATA_DIR, FF_COLS, FIG_DIR, Config
from .data_build import load_ff_daily
from .dataset import load_data
from .model import AlphaTransformer
from .train import WarmupCosine, get_device, make_optimizer

H = 63                                       # horizon of the realised-beta target
WINDOWS = (63, 126, 252)
SIGNAL, PHI = "pub_idio_5d", 1000.0
SEED = 42
TAG = "beta_net_small"
# v1 (plain network on the level of the betas, market features, feature dropout 0.2) lost to the ridge: the input
# LayerNorm discards the level of the betas, feature dropout erases the near-answer, market features let it learn the
# regime. v2: the network predicts a correction to the ridge forecast (zero-initialised head), no market features,
# no feature dropout (dropout 0.4 kept).
RESIDUAL = True
NO_MARKET = True
FEAT_DROPOUT = 0.0
# v3: richer inputs (beta standard errors, sector means, Dimson beta, liquidity) and a deeper network
N_BLOCKS, D_MODEL = 5, 48
# v4: the deeper network overfits faster (validation best at epoch 0) -> a much smaller one
N_BLOCKS, D_MODEL, N_HEADS = 1, 16, 2


def rolling_ols(Y: np.ndarray, F: np.ndarray, W: int):
    """Rolling OLS Y_i = a + b'F over [t-W+1, t] for all stocks (cumulative sums).
    Returns slopes (D, N, k), their standard errors (D, N, k) and R2 (D, N); NaN unless the window is full."""
    D, N = Y.shape
    X = np.column_stack([np.ones(D), F])
    k1 = X.shape[1]
    ok = ~np.isnan(Y)
    Y0 = np.where(ok, Y, 0.0)
    cs = lambda a: np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)])
    win = lambda c: c[W:] - c[:-W]
    Sxx = win(cs(X[:, :, None] * X[:, None, :]))
    Sxy = win(cs(X[:, :, None] * Y0[:, None, :]))
    Syy, Sy, cnt = win(cs(Y0 ** 2)), win(cs(Y0)), win(cs(ok.astype(float)))
    B = np.linalg.solve(Sxx, Sxy)                                      # (D-W+1, k1, N)
    ssr = np.maximum(Syy - np.einsum("tkn,tkn->tn", B, Sxy), 0.0)
    r2 = 1 - ssr / np.maximum(Syy - Sy ** 2 / W, 1e-12)
    se = np.sqrt(ssr[:, None, :] / (W - k1) * np.diagonal(np.linalg.inv(Sxx), axis1=1, axis2=2)[:, :, None])
    full = cnt >= W
    nan = lambda shape: np.full(shape, np.nan)
    b_out, se_out, r2_out = nan((D, N, k1 - 1)), nan((D, N, k1 - 1)), nan((D, N))
    b_out[W - 1:] = np.where(full[:, None, :], B, np.nan)[:, 1:].transpose(0, 2, 1)
    se_out[W - 1:] = np.where(full[:, None, :], se, np.nan)[:, 1:].transpose(0, 2, 1)
    r2_out[W - 1:] = np.where(full, r2, np.nan)
    return b_out, se_out, r2_out


def beta_panels(dates: pd.DatetimeIndex, tickers, sector_ids: np.ndarray):
    """Inputs (D, N, 36) and realised next-H-day betas (D, N, 5) on `dates` (computed on the full return index).
    Inputs, all known at the close of t: FF5 betas over 63 / 126 / 252 days (columns 0-14, the 252-day betas are
    10-14), 252-day R2, standard errors of the 252- and 63-day betas, sector mean of the 252-day betas, Dimson
    market beta (market of the day and of the day before), 63-day R2, log volatility, log idio volatility, log
    dollar volume."""
    cfg = Config()
    r = pd.read_parquet(DATA_DIR / "returns.parquet").reindex(columns=tickers)
    ff = load_ff_daily(cfg).reindex(r.index)
    re = r.sub(ff["RF"], axis=0).values
    f = ff[FF_COLS].values
    out = {}
    for W in WINDOWS:
        out[W] = rolling_ols(re, f, W)
    feats = [out[63][0], out[126][0], out[252][0], out[252][2][..., None], out[252][1], out[63][1]]
    b252 = out[252][0]
    sec = np.zeros_like(b252)
    for g in np.unique(sector_ids):
        m = sector_ids == g
        sec[:, m] = np.nanmean(b252[:, m], 1, keepdims=True)
    feats.append(sec)
    f_dim = np.column_stack([f[:, 0], np.concatenate([[0.0], f[:-1, 0]]), f[:, 1:]])
    b_dim = rolling_ols(re, f_dim, 252)[0]
    feats.append((b_dim[..., 0] + b_dim[..., 1])[..., None])
    feats.append(out[63][2][..., None])
    feats.append(np.log(r.rolling(63, min_periods=40).std().values)[..., None])
    fp = pd.read_parquet(DATA_DIR / "features.parquet", columns=["idio_vol_63d", "log_dvol_20"])
    for c, fn in (("idio_vol_63d", np.log), ("log_dvol_20", lambda x: x)):
        feats.append(fn(fp[c].unstack("ticker").reindex(index=r.index, columns=tickers).values)[..., None])
    X = np.concatenate(feats, -1)
    b63 = out[63][0]
    post = np.full_like(b63, np.nan)
    post[:-H] = b63[H:]                                                # window t+1 .. t+H
    pos = r.index.get_indexer(dates)
    return X[pos].astype(np.float32), post[pos].astype(np.float32)


def xs_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Mean over days of the cross-sectional correlation (a, b: (T, N))."""
    out = []
    for x, y in zip(a, b):
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() > 20:
            out.append(np.corrcoef(x[m], y[m])[0, 1])
    return float(np.mean(out))


class BetaData:
    def __init__(self):
        cfg = self.cfg = replace(Config(), feat_dropout=FEAT_DROPOUT, n_blocks=N_BLOCKS, d_model=D_MODEL,
                                       n_heads=N_HEADS)
        data = self.data = load_data(cfg, verbose=False)
        X, self.post = beta_panels(data.dates, data.tickers, data.sector_ids)
        self.raw = X[..., 10:15]                                       # 252-day betas
        D = len(data.dates)
        tr = np.arange(D)[(data.dates <= pd.Timestamp(cfg.train_end))]
        tr = tr[(tr >= (cfg.n_time_tokens - 1) * cfg.time_stride) & (tr + H < D)]
        tr = tr[data.dates[tr + H] <= pd.Timestamp(cfg.train_end)]     # target ends before validation
        tr = tr[np.isfinite(self.post[tr]).all(-1).mean(1) > 0.9]
        tr = tr[np.isfinite(X[tr - (cfg.n_time_tokens - 1) * cfg.time_stride]).all(-1).mean(1) > 0.9]
        self.idx = {"train": tr, "val": data.idx["val"], "test": data.idx["test"]}
        mu, sd = np.nanmean(X[tr], (0, 1)), np.nanstd(X[tr], (0, 1))
        self.X = np.clip(np.nan_to_num((X - mu) / sd), -5, 5).astype(np.float32)
        self.vas, self.lin = linear_fits(self)
        self.lin_all = np.stack([self.lin[j].predict(self.X.reshape(-1, self.X.shape[-1])).reshape(D, -1)
                                 for j in range(5)], -1).astype(np.float32)
        self.base = self.lin_all if RESIDUAL else np.zeros_like(self.lin_all)
        res = self.post[tr] - self.base[tr]
        self.ymu, self.ysd = np.nanmean(res, (0, 1)), np.nanstd(res, (0, 1))

    def batch(self, d, device):
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)
        y = (self.post[d] - self.base[d] - self.ymu) / self.ysd
        M = np.zeros_like(self.data.M[d]) if NO_MARKET else self.data.M[d]
        return (to(self.X[self.data.token_index(d)].transpose(0, 2, 1, 3)), to(self.data.corr[d]),
                to(M), to(np.nan_to_num(y)), to(np.isfinite(y)))


def train_net(bd: BetaData):
    cfg, data = bd.cfg, bd.data
    torch.manual_seed(SEED)
    device = get_device(cfg)
    model = AlphaTransformer(cfg, bd.X.shape[-1], data.M.shape[-1], len(data.sector_names), n_out=5).to(device)
    if RESIDUAL:                                                       # start exactly at the ridge forecast
        torch.nn.init.zeros_(model.head[1].weight)
        torch.nn.init.zeros_(model.head[1].bias)
    sector = torch.as_tensor(data.sector_ids, device=device)
    opt = make_optimizer(model, cfg)
    tr = bd.idx["train"]
    n_batches = int(np.ceil(len(tr) / cfg.batch_dates))
    sched = WarmupCosine(opt, cfg.epochs * n_batches, cfg.warmup_frac, cfg.min_lr_frac)
    rng = np.random.default_rng(SEED)
    t0, hist = time.time(), []
    best = (-np.inf, None, -1)
    for ep in range(cfg.epochs):
        model.train()
        losses = []
        for d in np.array_split(rng.permutation(tr), n_batches):
            X, C, M, y, m = bd.batch(d, device)
            out = model(X, C, M, sector)
            loss = (F_.huber_loss(out, y, reduction="none", delta=cfg.huber_delta) * m).sum() / m.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        pv = predict_net(model, bd, bd.idx["val"], device)
        cv = np.mean([xs_corr(pv[..., j], bd.post[bd.idx["val"], :, j]) for j in range(5)])
        hist.append({"epoch": ep, "train loss": np.mean(losses), "val mean corr": cv})
        if cv > best[0]:                                                 # epoch chosen on validation
            best = (cv, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
        print(f"epoch {ep:2d}: train loss {np.mean(losses):.4f} | val mean corr {cv:.3f} ({time.time()-t0:.0f}s)",
              flush=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    model.load_state_dict(best[1])
    print(f"chosen epoch {best[2]} (validation mean corr {best[0]:.3f})", flush=True)
    torch.save({"model": best[1], "epoch": best[2]}, CKPT_DIR / f"{TAG}.pt")
    pd.DataFrame(hist).to_csv(CKPT_DIR / f"{TAG}_history.csv", index=False)
    return model, device


@torch.no_grad()
def predict_net(model, bd: BetaData, d: np.ndarray, device, bs: int = 32) -> np.ndarray:
    model.eval()
    sector = torch.as_tensor(bd.data.sector_ids, device=device)
    out = []
    for i in range(0, len(d), bs):
        X, C, M, _, _ = bd.batch(d[i: i + bs], device)
        out.append(model(X, C, M, sector).cpu().numpy())
    return bd.base[d] + np.concatenate(out) * bd.ysd + bd.ymu


def linear_fits(bd: BetaData):
    tr = bd.idx["train"]
    vas, lin = [], []
    for j in range(5):
        x, y = bd.raw[tr, :, j].ravel(), bd.post[tr, :, j].ravel()
        ok = np.isfinite(x) & np.isfinite(y)
        vas.append(np.polyfit(x[ok], y[ok], 1))
        Xf, ok2 = bd.X[tr].reshape(-1, bd.X.shape[-1]), np.isfinite(y)
        lin.append(Ridge(alpha=1.0).fit(Xf[ok2], y[ok2]))
    return vas, lin


def main():
    t0 = time.time()
    bd = BetaData()
    print(f"train {len(bd.idx['train'])} days | inputs {bd.X.shape[-1]} ({time.time()-t0:.0f}s)", flush=True)
    model, device = train_net(bd)
    vas = bd.vas

    # every date index the backtests need: validation and test, plus the warm-start window before each
    need = np.unique(np.concatenate([np.arange(bd.idx[k][0] - WARM - 5, bd.idx[k][-1] + 1) for k in ("val", "test")]))
    est = {"raw": bd.raw[need],
           "vasicek": np.stack([np.polyval(vas[j], bd.raw[need, :, j]) for j in range(5)], -1),
           "linear": bd.lin_all[need],
           "network": predict_net(model, bd, need, device)}

    rows = []
    for split in ("val", "test"):
        k = np.searchsorted(need, bd.idx[split])
        for name, B in est.items():
            row = {"period": split, "estimator": name}
            for j, c in enumerate(FF_COLS):
                row[f"corr {c}"] = xs_corr(B[k, :, j], bd.post[bd.idx[split], :, j])
            err = B[k] - bd.post[bd.idx[split]]
            row["RMSE"] = float(np.sqrt(np.nanmean(err ** 2)))
            rows.append(row)
    acc = pd.DataFrame(rows)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    acc.to_csv(FIG_DIR / "betas_accuracy.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nforecast of the realised next-63-day betas (mean cross-sectional correlation, RMSE):")
    print(acc.round(3).to_string(index=False), flush=True)

    ff = load_ff_daily(bd.cfg)[FF_COLS]
    dates = bd.data.dates[need]
    bt = []
    for name, B in est.items():
        def betas_fn(idx, tickers, B=B):
            arr = np.full((len(idx), len(tickers), 5), np.nan)
            pos = idx.get_indexer(dates)
            ok = pos >= 0
            col = pd.Index(bd.data.tickers).get_indexer(tickers)
            arr[pos[ok]] = B[ok][:, col]
            return arr
        for period in ("val", "test"):
            book = Book(period, betas_fn)
            Z, h = signal_z(SIGNAL, book.days, book.tickers)
            Z0, _ = signal_z(SIGNAL, book.pre_days, book.tickers)
            res = book.run(book.alpha(Z, h, book.pos),
                           book.alpha(Z0, h, np.arange(book.pos[0] - WARM, book.pos[0])).mean(0), PHI)
            y = res["gross"]
            Xf = np.column_stack([np.ones(len(y)), ff.reindex(book.rets.index[book.pos + 1]).fillna(0).values])
            coef = np.linalg.lstsq(Xf, y, rcond=None)[0]
            r2 = 1 - (y - Xf @ coef).var() / y.var()
            bt.append({"estimator": name, "period": period, **book.summary(res), "factor R2": r2})
            print(f"book {name:8s} {period}: net Sharpe {bt[-1]['Sharpe']:.2f} | factor R2 {r2:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    bt = pd.DataFrame(bt)
    bt.to_csv(FIG_DIR / "betas_backtest.csv", index=False)
    print(bt[["estimator", "period", "Sharpe", "CAGR", "MaxDD", "Turnover/day", "factor R2"]].round(3)
          .to_string(index=False))


def final_book():
    """The final book: idio 5-day signal, phi = 1000, betas of the saved network (TAG). Daily series of the
    validation and test periods are written for the figures (column 'final|1000|...')."""
    bd = BetaData()
    device = get_device(bd.cfg)
    data = bd.data
    model = AlphaTransformer(bd.cfg, bd.X.shape[-1], data.M.shape[-1], len(data.sector_names), n_out=5).to(device)
    model.load_state_dict(torch.load(CKPT_DIR / f"{TAG}.pt", map_location="cpu", weights_only=False)["model"])
    need = np.unique(np.concatenate([np.arange(bd.idx[k][0] - WARM - 5, bd.idx[k][-1] + 1) for k in ("val", "test")]))
    B = predict_net(model, bd, need, device)
    dates = data.dates[need]

    def betas_fn(idx, tickers):
        arr = np.full((len(idx), len(tickers), 5), np.nan)
        pos = idx.get_indexer(dates)
        ok = pos >= 0
        arr[pos[ok]] = B[ok][:, pd.Index(data.tickers).get_indexer(tickers)]
        return arr

    rows = []
    for period in ("val", "test"):
        book = Book(period, betas_fn)
        Z, h = signal_z(SIGNAL, book.days, book.tickers)
        Z0, _ = signal_z(SIGNAL, book.pre_days, book.tickers)
        res = book.run(book.alpha(Z, h, book.pos),
                       book.alpha(Z0, h, np.arange(book.pos[0] - WARM, book.pos[0])).mean(0), PHI)
        suffix = "" if period == "test" else "_val"
        pd.DataFrame({f"final|{PHI:g}|{k}": res[k] for k in ("net", "gross", "turnover")},
                     index=book.rets.index[book.pos + 1]).to_csv(FIG_DIR / f"backtest_daily_final{suffix}.csv")
        rows.append({"model": "final", "period": period, "phi": PHI, **book.summary(res)})
        print(f"final book {period}: net Sharpe {rows[-1]['Sharpe']:.2f}", flush=True)
    pd.DataFrame(rows).to_csv(FIG_DIR / "backtest_final.csv", index=False)


if __name__ == "__main__":
    import sys
    final_book() if sys.argv[1:2] == ["final"] else main()
