"""Configuration of the public alpha model (plain transformer with an RMT-filtered correlation bias)."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data"                       # course files (prices parquet, FF5 csv, sector metadata)
DATA_DIR = ROOT / "artifacts" / "data"        # built features / targets / matrices
CKPT_DIR = ROOT / "checkpoints"
FIG_DIR = ROOT / "artifacts" / "figures"
FF_COLS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
BETAS = ["beta_mkt", "beta_smb", "beta_hml", "beta_rmw", "beta_cma"]   # FF5 beta features (same order)
N_MATRICES = 2                                # correlation matrices in the attention bias: idio, total returns


@dataclass
class Config:
    # ---- data (universe rules of the course baseline notebook) ----
    start_date: str = "2000-01-01"
    end_date: str = "2020-11-24"
    universe_top_n: int = 100                 # top 100 by mean dollar volume ...
    universe_selection_end: str = "2018-11-01"  # ... measured strictly before the test period
    min_coverage: float = 0.8
    beta_window: int = 252                    # rolling FF5 regression; betas used for eps_t are those of t-1
    corr_window: int = 63                     # idio / raw-return correlation matrices

    # ---- target ----
    horizon: int = 1                          # 1 or 5 trading days
    target_kind: str = "idio"                 # idio: realised forward FF5-residual return
                                              # idio_xsnorm: idio / cross-sectional mean |idio| of the same day
    target_xs_demean: bool = True             # remove the cross-sectional mean of the target each day

    # ---- splits (decision dates; train targets end before validation starts) ----
    train_start: str = "2004-01-01"
    train_end: str = "2014-12-31"
    val_end: str = "2018-10-31"
    test_start: str = "2018-11-01"

    # ---- inputs ----
    n_time_tokens: int = 8                    # per-stock history tokens ...
    time_stride: int = 5                      # ... every 5 trading days -> last 40 days
    mkt_clip: float = 5.0                     # standardised market features clipped at +-5
    corr_filter: str = "rmt"                  # rmt: Marchenko-Pastur eigenvalue clipping | none
    corr_bias: bool = True                    # False: plain attention across stocks (no correlation bias)

    # ---- model ----
    d_model: int = 32
    n_blocks: int = 3
    n_heads: int = 4
    dropout: float = 0.4
    feat_dropout: float = 0.2                 # drop whole input features (per stock) during training

    # ---- training ----
    batch_dates: int = 16
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup_frac: float = 0.05
    min_lr_frac: float = 0.05
    huber_delta: float = 1.0
    # factor-neutrality penalty: squared cross-sectional correlation of the forecast with each FF5 beta,
    # weight 1 -> 0 (cosine) over the first half of training, 0 afterwards
    factor_corr_w0: float = 1.0
    factor_corr_frac: float = 0.5
    seed: int = 42
    device: str = "auto"


# stack members: same architecture and training, two targets x two horizons
MEMBERS = {
    "pub_idio_1d": dict(horizon=1, target_kind="idio"),
    "pub_idio_5d": dict(horizon=5, target_kind="idio"),
    "pub_xs_1d": dict(horizon=1, target_kind="idio_xsnorm"),
    "pub_xs_5d": dict(horizon=5, target_kind="idio_xsnorm"),
}
# ablations of pub_idio_1d: unfiltered sample correlations in the bias / no correlation bias at all
ABLATIONS = {
    "abl_nofilter_1d": dict(horizon=1, target_kind="idio", corr_filter="none"),
    "abl_nobias_1d": dict(horizon=1, target_kind="idio", corr_bias=False),
}
