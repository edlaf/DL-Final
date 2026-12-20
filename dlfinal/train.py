"""Training (masked Huber + factor-neutrality penalty, AdamW, warm-up + cosine) and evaluation (rank IC).

    python -m dlfinal.train pub_idio_1d pub_idio_5d ...      (names from config.MEMBERS)

No early stopping: every model trains for cfg.epochs epochs and the LAST epoch is the one used out of sample
(no selection on the test period, none on validation either). Validation / test IC are logged every epoch.
"""
import json
import math
import sys
import time
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats

from .config import ABLATIONS, BETAS, CKPT_DIR, MEMBERS, Config
from .dataset import Data, load_data
from .model import AlphaTransformer

RUNS = {**MEMBERS, **ABLATIONS}


def get_device(cfg: Config) -> torch.device:
    if cfg.device != "auto":
        return torch.device(cfg.device)
    return torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def masked_huber(pred, y, mask, delta):
    l = F.huber_loss(pred, y, reduction="none", delta=delta)
    return (l * mask).sum() / mask.sum().clamp(min=1)


def factor_corr_penalty(sig, X, mask, beta_pos):
    """mean over dates and FF5 betas of corr_xs(forecast, beta)^2, betas of the decision-date token."""
    m = mask.float()
    bt = X[:, :, -1, beta_pos]
    n = m.sum(1, keepdim=True).clamp(min=2)
    s = (sig - (sig * m).sum(1, keepdim=True) / n) * m
    bc = (bt - (bt * m[..., None]).sum(1, keepdim=True) / n[..., None]) * m[..., None]
    c = (s[..., None] * bc).sum(1) / ((s.pow(2).sum(1, keepdim=True).sqrt() * bc.pow(2).sum(1).sqrt()) + 1e-8)
    return c.pow(2).mean()


def factor_corr_weight(cfg: Config, ep: int) -> float:
    x = min(ep / max((cfg.epochs - 1) * cfg.factor_corr_frac, 1e-9), 1.0)
    return 0.5 * cfg.factor_corr_w0 * (1 + math.cos(math.pi * x))


class WarmupCosine:
    """lr = base * linear warm-up, then cosine decay to min_frac * base; stepped every batch."""

    def __init__(self, opt, total_steps, warmup_frac, min_frac):
        self.opt, self.total = opt, max(1, total_steps)
        self.warm, self.min_frac, self.t = max(1, int(warmup_frac * total_steps)), min_frac, 0
        for g in opt.param_groups:
            g["base_lr"] = g["lr"]
        self._apply()

    def _apply(self):
        if self.t < self.warm:
            f = (self.t + 1) / self.warm
        else:
            prog = min(1.0, (self.t - self.warm) / max(1, self.total - self.warm))
            f = self.min_frac + (1 - self.min_frac) * 0.5 * (1 + math.cos(math.pi * prog))
        for g in self.opt.param_groups:
            g["lr"] = g["base_lr"] * f

    def step(self):
        self.t += 1
        self._apply()


def make_optimizer(model, cfg: Config):
    """AdamW; weight decay on >= 2D weights only (not on biases, norms, positional embeddings)."""
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "pos" not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and "pos" not in n)]
    return torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr, betas=(0.9, 0.95))


@torch.no_grad()
def predict(model, data: Data, d_idx: np.ndarray, device, bs: int = 32) -> np.ndarray:
    """Forecast of the forward idio return over the horizon (return units), shape (len(d_idx), N)."""
    model.eval()
    sec = torch.as_tensor(data.sector_ids, device=device)
    out = []
    for i in range(0, len(d_idx), bs):
        b = data.batch(d_idx[i: i + bs], device)
        out.append(model(b["X"], b["corr"], b["mkt"], sec).cpu().numpy())
    return np.concatenate(out) * data.y_scale


def _nw_tstat(x: np.ndarray, lags: int) -> float:
    x = x[np.isfinite(x)]
    T = len(x); xc = x - x.mean()
    var = xc @ xc / T + 2 * sum((1 - l / (lags + 1)) * (xc[l:] @ xc[:-l] / T) for l in range(1, lags + 1))
    return float(x.mean() / np.sqrt(var / T))


def evaluate(fc: np.ndarray, data: Data, d_idx: np.ndarray) -> Dict[str, float]:
    """Daily Spearman rank IC between the forecast and the realised forward idio return (Newey-West t-stat with
    2h lags, h-day targets overlap), mean top-minus-bottom decile spread of forward idio returns, share of days
    with a positive IC."""
    fwd = data.fwd[d_idx]
    ic, ls = [], []
    for t in range(len(d_idx)):
        ok = np.isfinite(fwd[t]) & np.isfinite(fc[t])
        if ok.sum() < 20:
            ic.append(np.nan); ls.append(np.nan); continue
        ic.append(stats.spearmanr(fc[t, ok], fwd[t, ok])[0])
        q = np.quantile(fc[t, ok], [0.1, 0.9])
        ls.append(fwd[t, ok][fc[t, ok] >= q[1]].mean() - fwd[t, ok][fc[t, ok] <= q[0]].mean())
    ic, ls = np.array(ic), np.array(ls)
    lags = 2 * data.cfg.horizon
    return {"IC": np.nanmean(ic), "IC t(NW)": _nw_tstat(ic, lags), "LS decile": np.nanmean(ls),
            "LS t(NW)": _nw_tstat(ls, lags), "IC>0 share": float(np.mean(ic[np.isfinite(ic)] > 0))}


def train_model(data: Data, cfg: Config, device, tag: str, verbose: bool = True):
    """Train for cfg.epochs epochs, log validation / test IC every epoch, save the last epoch and the history."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = AlphaTransformer(cfg, data.n_feat, data.M.shape[-1], len(data.sector_names)).to(device)
    tr_idx = data.idx["train"]
    opt = make_optimizer(model, cfg)
    n_batches = int(np.ceil(len(tr_idx) / cfg.batch_dates))
    sched = WarmupCosine(opt, cfg.epochs * n_batches, cfg.warmup_frac, cfg.min_lr_frac)
    sec = torch.as_tensor(data.sector_ids, device=device)
    beta_pos = [data.feat_names.index(b) for b in BETAS]
    hist = []
    for ep in range(cfg.epochs):
        t0 = time.time()
        lam_f = factor_corr_weight(cfg, ep)
        model.train()
        losses = []
        for d in np.array_split(rng.permutation(tr_idx), n_batches):
            b = data.batch(d, device)
            out = model(b["X"], b["corr"], b["mkt"], sec)
            loss = masked_huber(out, b["y"], b["mask"], cfg.huber_delta)
            if lam_f > 0:
                loss = loss + lam_f * factor_corr_penalty(out, b["X"], b["mask"], beta_pos)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            losses.append(loss.item())
        row = {"epoch": ep, "train_loss": float(np.mean(losses)), "factor_w": lam_f}
        for split in ("val", "test"):
            di = data.idx[split]
            m = evaluate(predict(model, data, di, device), data, di)
            row.update({f"{split}_{k}": v for k, v in m.items()})
        hist.append(row)
        if verbose:
            print(f"ep {ep:2d} loss {row['train_loss']:.4f} (factor w {lam_f:.2f}) | val IC {row['val_IC']:.4f} "
                  f"| test IC {row['test_IC']:.4f} (t {row['test_IC t(NW)']:.2f})  {time.time()-t0:.0f}s", flush=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, CKPT_DIR / f"{tag}.pt")
    pd.DataFrame(hist).to_csv(CKPT_DIR / f"{tag}_history.csv", index=False)
    return model, pd.DataFrame(hist)


def load_model(tag: str, device="cpu"):
    """(model, config, data) of a saved checkpoint."""
    ck = torch.load(CKPT_DIR / f"{tag}.pt", map_location="cpu", weights_only=False)
    cfg = Config(**ck["cfg"])
    data = load_data(cfg, verbose=False)
    m = AlphaTransformer(cfg, data.n_feat, data.M.shape[-1], len(data.sector_names)).to(device)
    m.load_state_dict(ck["model"])
    return m, cfg, data


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        if (CKPT_DIR / f"{tag}.pt").exists():
            print("exists", tag); continue
        cfg = Config(**RUNS[tag])
        data = load_data(cfg)
        print(f"===== {tag}: {json.dumps(RUNS[tag])}")
        train_model(data, cfg, get_device(cfg), tag)
