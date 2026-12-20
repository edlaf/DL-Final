"""End-to-end portfolio policy (in the spirit of Guijarro-Ordonez, Pelger & Zanotti, "Deep Learning Statistical
Arbitrage"): the alpha network, fed with its own inputs plus the four members' forecasts, outputs portfolio weights
and is trained on the net Sharpe ratio.

    python -m dlfinal.policy [train|val]

Network: the same AlphaTransformer (time attention, correlation-biased stock attention, same inputs: 63 stock
features over the last 40 days, the two RMT-filtered correlation matrices, 19 market features, sectors). Each time
token also gets the four members' z-scored forecasts of that day (4 extra features, known at the close of that day).
It is initialised from pub_idio_5d (the selected member; the new input columns start at zero, so before training
the score is that member's forecast) and fine-tuned.

Weights: the score is made dollar- and factor-neutral by projecting out [1, FF5 betas] (the hard version of the
phi = 1000 mandate) and scaled to unit gross exposure: this is the target book. The traded book moves a learned
share gamma of the way towards it each day (Garleanu-Pedersen partial adjustment), and is projected again. Loss: minus the Sharpe ratio, over 63-day windows, of
    w_t . r_{t+1} - COST * |w_t - w_{t-1}|_1.

Data: the members' forecasts are in-sample on 2004-2014, so the policy is fitted on 2015-2016, its epoch is chosen
on 2017 - Oct 2018 (rest of the validation period), and the test period is evaluated once with that epoch.
Everything (epochs, learning rate, window, seed) is fixed in advance.
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

from .backtest import COST, STACK, model_z, perf
from .config import BETAS, CKPT_DIR, DATA_DIR, FIG_DIR, Config
from .dataset import load_data
from .model import AlphaTransformer
from .train import get_device

VARIANTS = {
    # fitted on the first half of validation (out-of-sample forecasts), all four members, from the selected member
    "val": {"init": "pub_idio_5d", "inputs": STACK, "fit": "val"},
    # fitted on 2004-2014: the members' forecasts are in-sample there, but the 1-day members barely overfit
    # (train IC 0.030 / 0.025 vs validation 0.023 / 0.023; the 5-day members 0.08 vs 0.03), so only those are used
    "train": {"init": "pub_idio_1d", "inputs": ["pub_idio_1d", "pub_xs_1d"], "fit": "train"},
}
EPOCHS = 30
WINDOW = 63                                  # days per training sample (Sharpe of one quarter)
BATCH = 2                                    # windows per step
LR, WD = 1e-4, 0.05
FIT_END = pd.Timestamp("2016-12-31")          # variant "val": fit 2015-2016, select 2017 - Oct 2018
SEED = 42
GAMMA0 = 0.1                                 # initial trading speed (share of the gap to the target traded per day)
# Regularisation against the overfitting of v2 (fit Sharpe up, selection Sharpe down):
FREEZE = True                                # train only the output head, the forecast-input columns and gamma
NO_MARKET = True                             # market features set to zero (they let the network recognise the period)
DELTA = 0.005                                # soft clip of the daily P&L, delta*tanh(r/delta) (about 2 daily vols)
LR_HEAD, LR_GAMMA = 1e-3, 1e-2


def project(s: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Scores (T, N) -> weights orthogonal to the columns of B (T, N, 6), unit gross exposure."""
    Bt = B.transpose(1, 2)
    eye = torch.eye(B.shape[-1], device=B.device)
    coef = torch.linalg.solve(Bt @ B + 1e-6 * eye, Bt @ s.unsqueeze(-1))       # least squares, normal equations
    w = s - (B @ coef).squeeze(-1)
    return w / w.abs().sum(-1, keepdim=True).clamp_min(1e-8)


def trade(target: torch.Tensor, B: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """Partial adjustment towards the target book (Garleanu-Pedersen aim portfolio), from flat:
    w_t = proj((1 - gamma) w_{t-1} + gamma target_t), re-made neutral to the day's betas, unit gross."""
    out, w = [], torch.zeros_like(target[0])
    for t in range(len(target)):
        w = project(((1 - gamma) * w + gamma * target[t])[None], B[t: t + 1])[0]
        out.append(w)
    return torch.stack(out)


def net_returns(w: torch.Tensor, R: torch.Tensor):
    w_prev = torch.cat([torch.zeros_like(w[:1]), w[:-1]], 0)          # the book enters from flat
    turnover = (w - w_prev).abs().sum(-1)
    gross = (w * R).sum(-1)
    return gross - COST * turnover, gross, turnover


def sharpe(x: np.ndarray) -> float:
    return float(x.mean() / x.std() * np.sqrt(252))


class Inputs:
    """Network inputs, neutrality constraints and next-day returns on the validation + test days."""

    def __init__(self, init: str, members, fit_split: str):
        self.members = list(members)
        ck = torch.load(CKPT_DIR / f"{init}.pt", map_location="cpu", weights_only=False)
        self.cfg = Config(**ck["cfg"])
        self.init_state = ck["model"]
        data = self.data = load_data(self.cfg, verbose=False)
        tickers = data.tickers
        splits = (["train"] if fit_split == "train" else []) + ["val", "test"]
        d_all = np.concatenate([data.idx[k] for k in splits])

        rets = pd.read_parquet(DATA_DIR / "returns.parquet").reindex(columns=tickers)
        pos = rets.index.get_indexer(data.dates[d_all])
        keep = pos + 1 < len(rets)                                      # the P&L needs day t+1
        self.d, pos = d_all[keep], pos[keep]
        self.days = data.dates[self.d]
        self.split = {k: np.flatnonzero(np.isin(self.d, data.idx[k])) for k in splits}

        lo = int(data.token_index(self.d[:1]).min())                    # first time token needed
        span = np.arange(lo, self.d[-1] + 1)
        P = np.stack([np.nan_to_num(model_z(t, data.dates[span], tickers)[0]) for t in self.members], -1)
        self.P = np.zeros((len(data.dates), data.n, len(self.members)), np.float32)
        self.P[span] = P                                                # members' z-scores by date index

        feats = pd.read_parquet(DATA_DIR / "features.parquet", columns=BETAS)
        betas = np.stack([feats[b].unstack("ticker").reindex(index=self.days, columns=tickers).values
                          for b in BETAS], -1)
        betas = np.where(np.isfinite(betas), betas, np.nanmean(betas, 1, keepdims=True))
        self.B = torch.from_numpy(np.concatenate([np.ones(betas.shape[:2] + (1,)), betas], -1).astype(np.float32))
        self.R = torch.from_numpy(rets.fillna(0.0).values[pos + 1].astype(np.float32))
        self.sector = torch.as_tensor(data.sector_ids)

    def batch(self, rows: np.ndarray, device):
        """Model inputs for positions `rows` of self.d."""
        d = self.d[rows]
        b = self.data.batch(d, device)
        P = torch.from_numpy(self.P[self.data.token_index(d)].transpose(0, 2, 1, 3)).to(device)   # (B, N, L, 4)
        mkt = torch.zeros_like(b["mkt"]) if NO_MARKET else b["mkt"]
        return torch.cat([b["X"], P], -1), b["corr"], mkt

    def model(self, device) -> AlphaTransformer:
        m = AlphaTransformer(self.cfg, self.data.n_feat + len(self.members), self.data.M.shape[-1],
                             len(self.data.sector_names))
        state = dict(self.init_state)
        W = state["feat_proj.0.weight"]
        state["feat_proj.0.weight"] = torch.cat([W, torch.zeros(W.shape[0], len(self.members))], 1)
        m.load_state_dict(state)
        m.gamma_logit = torch.nn.Parameter(torch.tensor(float(np.log(GAMMA0 / (1 - GAMMA0)))))   # trading speed
        return m.to(device)


def weights(model, inp: Inputs, rows: np.ndarray, device, bs: int = 32) -> torch.Tensor:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            r = rows[i: i + bs]
            out.append(model(*inp.batch(r, device), inp.sector.to(device)).cpu())
        return trade(project(torch.cat(out), inp.B[rows]), inp.B[rows], torch.sigmoid(model.gamma_logit.cpu()))


def evaluate(model, inp, rows, device):
    w = weights(model, inp, rows, device)
    net, gross, turnover = net_returns(w, inp.R[rows])
    return net.numpy(), gross.numpy(), turnover.numpy(), w.abs().sum(-1).numpy(), w.numpy()


def main(variant: str = "train"):
    v = VARIANTS[variant]
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    inp = Inputs(v["init"], v["inputs"], v["fit"])
    device = get_device(inp.cfg)
    days = inp.days
    if v["fit"] == "train":
        fit, sel = inp.split["train"], inp.split["val"]
    else:
        fit = inp.split["val"][days[inp.split["val"]] <= FIT_END]
        sel = inp.split["val"][days[inp.split["val"]] > FIT_END]
    test = inp.split["test"]
    print(f"fit {days[fit[0]].date()}..{days[fit[-1]].date()} ({len(fit)} d) | select {days[sel[0]].date()}.."
          f"{days[sel[-1]].date()} ({len(sel)} d) | test {days[test[0]].date()}..{days[test[-1]].date()} "
          f"({len(test)} d) | device {device} ({time.time()-t0:.0f}s)", flush=True)

    model = inp.model(device)
    sector = inp.sector.to(device)
    if FREEZE:
        n_old = inp.data.n_feat
        for name, prm in model.named_parameters():
            prm.requires_grad = name.startswith("head.") or name in ("gamma_logit", "feat_proj.0.weight")
        W = model.feat_proj[0].weight                                    # only the forecast columns learn
        W.register_hook(lambda g: torch.cat([torch.zeros_like(g[:, :n_old]), g[:, n_old:]], 1))
        groups = [{"params": list(model.head.parameters()), "lr": LR_HEAD, "weight_decay": WD},
                  {"params": [W], "lr": LR_HEAD, "weight_decay": 0.0},
                  {"params": [model.gamma_logit], "lr": LR_GAMMA, "weight_decay": 0.0}]
    else:
        groups = [{"params": [p for n, p in model.named_parameters() if n != "gamma_logit"], "lr": LR},
                  {"params": [model.gamma_logit], "lr": LR_GAMMA, "weight_decay": 0.0}]
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in trainable)} (freeze={FREEZE}, no market={NO_MARKET}, "
          f"P&L soft clip {DELTA})", flush=True)
    opt = torch.optim.AdamW(groups, lr=LR, weight_decay=WD, betas=(0.9, 0.95))
    starts = np.arange(len(fit) - WINDOW + 1)
    n_steps = max(1, len(fit) // (WINDOW * BATCH))                       # about one pass over the fit days
    sr0 = sharpe(evaluate(model, inp, sel, device)[0])
    print(f"variant {variant}: init ({v['init']} forecast, projected): select-period net Sharpe {sr0:.2f}", flush=True)
    hist = [{"epoch": -1, "Sharpe fit": sharpe(evaluate(model, inp, fit, device)[0]), "Sharpe select": sr0}]
    best = (-np.inf, None, None)
    for ep in range(EPOCHS):
        model.train()
        for b0 in np.random.permutation(starts)[: n_steps * BATCH].reshape(n_steps, BATCH):
            loss = 0.0
            for s0 in b0:
                rows = np.arange(s0, s0 + WINDOW)
                s = model(*inp.batch(rows, device), sector)
                Bw = inp.B[rows].to(device)
                w = trade(project(s, Bw), Bw, torch.sigmoid(model.gamma_logit))
                net, _, _ = net_returns(w, inp.R[rows].to(device))
                psi = DELTA * torch.tanh(net / DELTA)                     # extreme days count less
                loss = loss - psi.mean() / (psi.std() + 1e-6)
            opt.zero_grad()
            (loss / BATCH).backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
        sr_fit = sharpe(evaluate(model, inp, fit, device)[0])
        sr_sel = sharpe(evaluate(model, inp, sel, device)[0])
        hist.append({"epoch": ep, "Sharpe fit": sr_fit, "Sharpe select": sr_sel})
        if sr_sel > best[0]:
            best = (sr_sel, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
        print(f"epoch {ep:2d}: net Sharpe fit {sr_fit:5.2f} | select {sr_sel:5.2f} | gamma "
              f"{torch.sigmoid(model.gamma_logit).item():.3f} ({time.time()-t0:.0f}s)",
              flush=True)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hist).to_csv(CKPT_DIR / f"policy_{variant}_history.csv", index=False)
    torch.save({"model": best[1], "epoch": best[2]}, CKPT_DIR / f"policy_{variant}.pt")
    model.load_state_dict(best[1])
    print(f"\nchosen epoch {best[2]} (select-period net Sharpe {best[0]:.2f}); test evaluated once:")
    rows = []
    for name, idx in (("select", sel), ("test", test)):
        net, gross, turnover, lev, w = evaluate(model, inp, idx, device)
        rows.append({"period": name, **perf(net, gross, turnover, lev), "max |w|": float(np.abs(w).max()),
                     "mean max |w|": float(np.abs(w).max(1).mean())})
        if name == "test":
            pd.DataFrame({"net": net, "gross": gross, "turnover": turnover},
                         index=days[idx]).to_csv(FIG_DIR / f"policy_{variant}_test_daily.csv")
    table = pd.DataFrame(rows)
    table.to_csv(FIG_DIR / f"policy_{variant}_results.csv", index=False)
    pd.set_option("display.width", 250)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:2])
