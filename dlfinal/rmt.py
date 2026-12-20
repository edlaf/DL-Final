"""Random-matrix-theory filtering of correlation matrices (eigenvalue clipping, Laloux-Cizeau-Bouchaud-Potters).

For a T x n sample of independent series, the eigenvalues of the sample correlation matrix fall below the
Marchenko-Pastur edge lambda+ = (1 + sqrt(n / T))^2. Eigenvalues above the edge carry structure (market, sectors);
the others are indistinguishable from noise and are replaced by their mean (the trace is kept). The unit diagonal
is then restored. Each date's matrix is filtered on its own: no information from other dates.
"""
import numpy as np


def mp_edge(n: int, T: int) -> float:
    return (1 + np.sqrt(n / T)) ** 2


def rmt_filter(C: np.ndarray, T: int) -> np.ndarray:
    """Clip one correlation matrix. Stocks whose row is empty (not yet listed) keep 0 off the diagonal."""
    out = np.zeros_like(C)
    np.fill_diagonal(out, 1.0)
    ok = np.isfinite(C).all(1) & (np.abs(C).sum(1) > 1.0)
    n = int(ok.sum())
    if n < 3:
        return out
    lam, V = np.linalg.eigh(C[np.ix_(ok, ok)].astype(np.float64))
    noise = lam <= mp_edge(n, T)
    if noise.any():
        lam[noise] = lam[noise].mean()
    Fm = (V * lam) @ V.T
    d = np.sqrt(np.clip(np.diag(Fm), 1e-12, None))
    out[np.ix_(ok, ok)] = Fm / d[:, None] / d[None, :]
    return out


def rmt_filter_all(C: np.ndarray, T: int, valid: np.ndarray) -> np.ndarray:
    """(D, n, n) -> filtered copy; dates with no matrix (valid = False) stay at 0."""
    out = np.zeros_like(C, dtype=np.float32)
    for t in np.where(valid)[0]:
        out[t] = rmt_filter(C[t], T)
    return out
