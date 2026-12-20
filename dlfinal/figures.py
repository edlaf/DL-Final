"""Figures of the report (artifacts/figures/*.png).

    python -m dlfinal.figures
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import ABLATIONS, CKPT_DIR, DATA_DIR, FIG_DIR, MEMBERS
from .rmt import mp_edge, rmt_filter

# fixed categorical order (entity -> colour never changes between figures)
COL = {"stack": "#1F4E79", "pub_idio_1d": "#257DE0", "pub_idio_5d": "#00A07F", "pub_xs_1d": "#F47230",
       "pub_xs_5d": "#6A4CE2", "ridge": "#8C8C8C", "abl_nofilter_1d": "#C23B5E", "abl_nobias_1d": "#B8860B",
       "final": "#111111"}
LAB = {"stack": "Stack (4 members)", "pub_idio_1d": "idio, 1 day", "pub_idio_5d": "idio, 5 days",
       "pub_xs_1d": "normalised idio, 1 day", "pub_xs_5d": "normalised idio, 5 days", "ridge": "Ridge baseline",
       "abl_nofilter_1d": "no RMT filter (1 day)", "abl_nobias_1d": "no correlation bias (1 day)",
       "final": "final: idio 5 days + network betas"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#E6E6E6", "grid.linewidth": 0.6, "axes.edgecolor": "#555555",
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def fig_rmt(date="2020-03-31"):
    import json
    meta = json.loads((DATA_DIR / "meta.json").read_text())
    dates = pd.DatetimeIndex(meta["dates"])
    t = dates.searchsorted(pd.Timestamp(date), side="right") - 1
    C = np.load(DATA_DIR / "matrices" / "idio_corr_63d.npy", mmap_mode="r")[t].astype(np.float64)
    Fm = rmt_filter(C, 63)
    n, T = C.shape[0], 63
    lam = np.linalg.eigvalsh(C)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    ax[0].hist(lam, bins=50, color="#257DE0", alpha=0.85)
    ax[0].axvline(mp_edge(n, T), color="#F47230", lw=1.5, ls="--", label=r"MP edge $\lambda_+=(1+\sqrt{N/T})^2$")
    ax[0].set_yscale("log"); ax[0].set_xlabel("eigenvalue"); ax[0].set_ylabel("count (log)")
    ax[0].set_title(f"Idio 63d correlation spectrum, {dates[t].date()}", loc="left")
    ax[0].legend(loc="upper right", fontsize=8)
    for a, M, ttl in [(ax[1], C, "sample correlation"), (ax[2], Fm, "RMT-filtered")]:
        M = M.copy(); np.fill_diagonal(M, np.nan)
        im = a.imshow(M, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
        a.set_title(ttl, loc="left"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    fig.colorbar(im, ax=ax[1:], shrink=0.85, label="correlation")
    fig.savefig(FIG_DIR / "fig_rmt.png"); plt.close(fig)
    kept = int((lam > mp_edge(n, T)).sum())
    print(f"rmt figure: {kept} of {n} eigenvalues above the MP edge on {dates[t].date()}")


def fig_training():
    tags = [t for t in list(MEMBERS) + list(ABLATIONS) if (CKPT_DIR / f"{t}_history.csv").exists()]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for t in tags:
        h = pd.read_csv(CKPT_DIR / f"{t}_history.csv")
        ls = "--" if t in ABLATIONS else "-"
        for a, s in zip(ax, ("val", "test")):
            a.plot(h.epoch, h[f"{s}_IC"], color=COL[t], ls=ls, lw=1.6, label=LAB[t])
    for a, s in zip(ax, ("validation (2015-2018)", "test (Nov 2018 - Nov 2020)")):
        a.axvspan(-0.5, 9.5, color="#F4F4F4", zorder=0)
        a.axhline(0, color="#555555", lw=0.8)
        a.set_title(f"Daily rank IC, {s}", loc="left"); a.set_xlabel("epoch")
    ax[0].text(0, ax[0].get_ylim()[1] * 0.92, "factor penalty on", fontsize=8, color="#555555")
    ax[0].set_ylabel("mean rank IC")
    ax[1].legend(loc="lower right", fontsize=8)
    fig.savefig(FIG_DIR / "fig_training.png"); plt.close(fig)


def load_daily() -> pd.DataFrame:
    """Every daily backtest series written by dlfinal.backtest (one csv per run)."""
    parts = [pd.read_csv(p, index_col=0, parse_dates=True) for p in sorted(FIG_DIR.glob("backtest_daily_*.csv"))
             if not p.stem.endswith("_val")]
    d = pd.concat(parts, axis=1)
    return d.loc[:, ~d.columns.duplicated()]


def fig_equity(phi=1000, tags=("pub_idio_1d", "pub_idio_5d", "pub_xs_5d", "stack", "ridge", "pub_xs_1d", "final"),
               selected="final"):
    d = load_daily()
    tags = [t for t in tags if f"{t}|{phi:g}|net" in d.columns]
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 1.1]})
    for t in tags:
        eq = (1 + d[f"{t}|{phi:g}|net"]).cumprod()
        lw = 2.4 if t == selected else 1.1
        lab = LAB.get(t, t)
        ax[0].plot(eq.index, (eq - 1) * 100, color=COL.get(t, "#999999"), lw=lw, label=lab, alpha=1 if t == selected else 0.8)
        if t == selected:
            ax[1].fill_between(eq.index, (eq / eq.cummax() - 1) * 100, 0, color=COL[t], alpha=0.35, lw=0)
    for a in ax:
        a.axvspan(pd.Timestamp("2020-02-20"), pd.Timestamp("2020-04-30"), color="#FBE9D7", zorder=0)
    ax[0].axhline(0, color="#555555", lw=0.8)
    ax[0].set_ylabel("cumulative net return (%)")
    ax[0].set_title(f"Long-short book, factor penalty phi = {phi}, net of 10 bps, warm start", loc="left")
    ax[0].legend(loc="upper left", fontsize=8)
    ax[1].set_ylabel("drawdown of the\nfinal book (%)")
    fig.savefig(FIG_DIR / "fig_equity.png"); plt.close(fig)


def fig_beta():
    import torch
    rows = []
    for t in MEMBERS:
        sd = torch.load(CKPT_DIR / f"{t}.pt", map_location="cpu", weights_only=False)["model"]
        for k, v in sd.items():
            if k.endswith(".beta"):
                rows.append((t, int(k.split(".")[1]), v.numpy()))
    fig, ax = plt.subplots(1, len(MEMBERS), figsize=(12, 2.6), sharey=True)
    for a, t in zip(ax, MEMBERS):
        B = np.stack([r[2] for r in rows if r[0] == t])          # (blocks, heads, 2)
        x = np.arange(B.shape[0] * B.shape[1])
        a.bar(x - 0.2, B[..., 0].ravel(), 0.4, color="#257DE0", label="idio corr")
        a.bar(x + 0.2, B[..., 1].ravel(), 0.4, color="#F47230", label="raw corr")
        a.axhline(0, color="#555555", lw=0.8)
        a.set_xticks(x, [f"b{b}h{h}" for b in range(B.shape[0]) for h in range(B.shape[1])], rotation=90, fontsize=6)
        a.set_title(LAB[t], loc="left", fontsize=8)
    ax[0].set_ylabel(r"learned $\beta_{h,k}$"); ax[-1].legend(fontsize=7)
    fig.savefig(FIG_DIR / "fig_beta.png"); plt.close(fig)


def fig_overfit():
    """Validation curves of the side studies: the beta denoiser (three sizes) and the portfolio policy."""
    fig, a0 = plt.subplots(figsize=(6.2, 3.4))
    fig2, a1 = plt.subplots(figsize=(6.2, 3.4))
    ax = [a0, a1]
    runs = [("beta_net_v1", "v1: level, 3 blocks d=32, market feats", "#C23B5E"),
            ("beta_net_rich", "v3: residual, 5 blocks d=48 (149k params)", "#6A4CE2"),
            ("beta_net_small", "v4: residual, 1 block d=16 (5k params)", "#00A07F")]
    for tag, lab, c in runs:
        h = pd.read_csv(CKPT_DIR / f"{tag}_history.csv")
        ax[0].plot(h["epoch"], h["val mean corr"], color=c, lw=1.6, marker="o", ms=3, label=lab)
    acc = pd.read_csv(FIG_DIR / "betas_accuracy.csv").set_index(["period", "estimator"])
    cols = [c for c in acc.columns if c.startswith("corr")]
    for est, ls in (("linear", "--"), ("raw", ":")):
        ax[0].axhline(acc.loc[("val", est), cols].mean(), color="#555555", ls=ls, lw=1,
                      label=("ridge, same 36 inputs" if est == "linear" else "rolling 252-day beta"))
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("validation: mean corr with realised beta")
    ax[0].set_title("Beta denoiser: validation accuracy per epoch", loc="left"); ax[0].legend(fontsize=7)
    for tag, lab, c in (("policy_val", "policy fitted 2015-16", "#F47230"),
                        ("policy_train", "policy fitted 2004-14", "#257DE0")):
        h = pd.read_csv(CKPT_DIR / f"{tag}_history.csv")
        h = h[h["epoch"] >= 0]
        ax[1].plot(h["epoch"], h["Sharpe fit"], color=c, lw=1.2, ls="--", label=f"{lab}: fit period")
        ax[1].plot(h["epoch"], h["Sharpe select"], color=c, lw=1.8, label=f"{lab}: selection period")
    ax[1].axhline(0, color="#555555", lw=0.8)
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("net Sharpe")
    ax[1].set_title("End-to-end policy: fit vs selection Sharpe", loc="left"); ax[1].legend(fontsize=7)
    fig.savefig(FIG_DIR / "fig_overfit_beta.png"); plt.close(fig)
    fig2.savefig(FIG_DIR / "fig_overfit_policy.png"); plt.close(fig2)


def fig_beta_accuracy():
    acc = pd.read_csv(FIG_DIR / "betas_accuracy.csv")
    cols = [c for c in acc.columns if c.startswith("corr")]
    ests = [("raw", "rolling 252-day", "#8C8C8C"), ("vasicek", "Vasicek shrinkage", "#B8860B"),
            ("linear", "ridge (36 inputs)", "#257DE0"), ("network", "transformer (residual)", "#00A07F")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
    for a, period in zip(ax, ("val", "test")):
        x = np.arange(len(cols))
        for k, (e, lab, c) in enumerate(ests):
            v = acc[(acc["period"] == period) & (acc["estimator"] == e)][cols].values[0]
            a.bar(x + (k - 1.5) * 0.2, v, 0.19, color=c, label=lab)
        a.set_xticks(x, [c.replace("corr ", "") for c in cols])
        a.set_title({"val": "Validation 2015-2018", "test": "Test Nov 2018 - Nov 2020"}[period], loc="left")
    ax[0].set_ylabel("corr with realised next-63-day beta"); ax[0].legend(fontsize=7, loc="upper left")
    ax[0].set_ylim(0, 0.8)
    fig.savefig(FIG_DIR / "fig_beta_accuracy.png"); plt.close(fig)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_overfit()
    fig_beta_accuracy()
    fig_rmt()
    fig_training()
    fig_beta()
    fig_equity()
