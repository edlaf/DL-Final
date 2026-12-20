"""Alpha model: a plain transformer (standard multi-head softmax attention only).

Each block: (1) attention along each stock's time tokens, (2) attention across the stocks at every token position,
with an additive bias b_h(C) = sum_k beta_{h,k} * C_k built from the (filtered) correlation matrices of the
decision date, (3) feed-forward. Pre-LayerNorm, residuals. Output: the decision-date token of each stock.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import N_MATRICES, Config


class MHA(nn.Module):
    """Standard multi-head softmax attention with an optional additive score bias (B, H, Lq, Lk)."""

    def __init__(self, d: int, n_heads: int, dropout: float):
        super().__init__()
        self.h, self.dk = n_heads, d // n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = dropout

    def forward(self, x, bias=None):                                     # x (B, L, d)
        B, L, d = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.drop if self.training else 0.0)
        return self.out(o.transpose(1, 2).reshape(B, L, d))


class Block(nn.Module):
    """Attention along time -> attention across stocks (correlation-biased) -> feed-forward, pre-LN residuals."""

    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.d_model
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.time_attn = MHA(d, cfg.n_heads, cfg.dropout)
        self.stock_attn = MHA(d, cfg.n_heads, cfg.dropout)
        self.corr_bias = cfg.corr_bias
        if self.corr_bias:                                               # per-head weight of each correlation matrix
            self.beta = nn.Parameter(torch.ones(cfg.n_heads, N_MATRICES))
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, C):                                             # x (B, N, L, d), C (B, K, N, N)
        B, N, L, d = x.shape
        h = self.n1(x).reshape(B * N, L, d)
        x = x + self.drop(self.time_attn(h)).view(B, N, L, d)
        if self.corr_bias:
            bias = torch.einsum("hk,bkij->bhij", self.beta, C)           # (B, H, N, N)
            bias = bias[:, None].expand(B, L, *bias.shape[1:]).reshape(B * L, -1, N, N)
        else:
            bias = None
        h = self.n2(x).transpose(1, 2).reshape(B * L, N, d)
        x = x + self.drop(self.stock_attn(h, bias)).view(B, L, N, d).transpose(1, 2)
        return x + self.drop(self.ff(self.n3(x)))


class AlphaTransformer(nn.Module):
    """(features, correlations, market features, sectors) of one date -> forecast for every stock."""

    def __init__(self, cfg: Config, n_feat: int, n_market: int, n_sectors: int, n_out: int = 1):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.feat_proj = nn.Sequential(nn.Linear(n_feat, d), nn.LayerNorm(d))
        self.time_pos = nn.Parameter(torch.randn(cfg.n_time_tokens, d) * 0.02)
        self.sector_emb = nn.Embedding(n_sectors, d)
        nn.init.normal_(self.sector_emb.weight, std=0.1)
        self.market = nn.Sequential(nn.Linear(n_market, d), nn.GELU(), nn.Linear(d, d))
        self.in_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_blocks)])
        self.n_out = n_out
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_out))

    def forward(self, X, corr, mkt, sector):
        """X (B, N, L, F) features, corr (B, 2, N, N), mkt (B, G), sector (N,) -> (B, N) forecast
        ((B, N, n_out) if n_out > 1)."""
        B, N, L, Fd = X.shape
        if self.training and self.cfg.feat_dropout > 0:                  # drop whole features per stock
            keep = (torch.rand(B, N, 1, Fd, device=X.device) > self.cfg.feat_dropout).float()
            X = X * keep / (1 - self.cfg.feat_dropout)
        C = corr * (1.0 - torch.eye(N, device=X.device))                  # off-diagonal correlations
        x = self.feat_proj(X) + self.time_pos
        x = x + self.sector_emb(sector)[None, :, None] + self.market(mkt)[:, None, None]
        x = self.in_drop(x)
        for blk in self.blocks:
            x = blk(x, C)
        out = self.head(x[:, :, -1])                                     # decision-date token
        return out[..., 0] if self.n_out == 1 else out
