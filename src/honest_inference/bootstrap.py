"""Moving-block bootstrap (autocorrelation-preserving resampling)."""
from __future__ import annotations

import numpy as np


def _resolve_block_len(n: int, block_len: int | None) -> int:
    """Default block_len to ``max(1, round(n**(1/3)))`` and clamp to ``n``. Shared by the bootstrap
    and the max-statistic null so their resampling schemes cannot drift."""
    if block_len is None:
        block_len = max(1, round(n ** (1 / 3)))
    return min(block_len, n)


def block_resample_index(n: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    """Length-n moving-block resample index: ceil(n/block_len) blocks of block_len, with replacement."""
    n_blocks = int(np.ceil(n / block_len))
    offsets = np.arange(block_len)
    starts = rng.integers(0, n - block_len + 1, size=n_blocks)
    return (starts[:, None] + offsets[None, :]).ravel()[:n]


def moving_block_bootstrap(x, statistic, n_iter: int = 1000, block_len: int | None = None, seed: int = 0) -> np.ndarray:
    """Bootstrap distribution of ``statistic(x)`` under a moving-block resample of ``x``.

    Preserves short-range autocorrelation. ``block_len`` defaults to ``max(1, round(n**(1/3)))``.
    ``statistic``: callable(resampled_array) -> float. Deterministic given ``seed``.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    block_len = _resolve_block_len(n, block_len)
    rng = np.random.default_rng(seed)
    out = np.empty(n_iter)
    for i in range(n_iter):
        out[i] = statistic(x[block_resample_index(n, block_len, rng)])
    return out


def bootstrap_ci(boot, alpha: float = 0.05) -> tuple[float, float]:
    """(alpha/2, 1-alpha/2) percentile CI of a bootstrap distribution; NaN-safe."""
    boot = np.asarray(boot, dtype=float)
    if np.all(np.isnan(boot)):
        return float("nan"), float("nan")
    lo = float(np.nanpercentile(boot, 100 * alpha / 2))
    hi = float(np.nanpercentile(boot, 100 * (1 - alpha / 2)))
    return lo, hi
