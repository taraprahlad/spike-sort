"""Haar wavelet features with KS coefficient selection (Quiroga et al. 2004).

convention (easy by hand): one Haar step turns pairs (x0, x1) into
    approximation a = (x0 + x1) / 2      (the pair's average)
    detail        d = (x0 - x1) / 2      (half the pair's difference)
and is undone by x0 = a + d, x1 = a - d.
(the orthonormal version divides by sqrt(2) instead of 2; only the scale differs,
and KS selection standardizes each coefficient, so the choice doesn't matter there.)

multilevel: repeat the step on the approximation only. for 64 samples and 4 levels:
    [a4 (4) | d4 (4) | d3 (8) | d2 (16) | d1 (32)]  -> 64 coefficients, coarse to fine.
all functions work on the last axis, so a (n_spikes, 64) matrix transforms row by row.
"""

import numpy as np
from scipy.stats import norm

LEVELS = 4
N_COEFFS = 10   # Quiroga 2004 kept 10 coefficients


def haar_step(x):
    """one Haar step along the last axis: returns (a, d), each half as long.

    tip: x[..., 0::2] is every even sample, x[..., 1::2] every odd sample.
    """
    x = np.asarray(x, dtype=float)
    if x.shape[-1] % 2:
        raise ValueError("last axis must have even length")
    even = x[..., 0::2]
    odd = x[..., 1::2]
    return (even + odd) / 2, (even - odd) / 2
    


def haar(x, levels=LEVELS):
    """multilevel Haar transform along the last axis: [a_L, d_L, d_(L-1), ..., d_1].

    apply haar_step `levels` times, each time to the previous approximation,
    keep every detail, then join them coarse to fine (np.concatenate(..., axis=-1)).
    the last axis length must be divisible by 2**levels.
    """
    x = np.asarray(x, dtype=float)
    if x.shape[-1] % (2 ** levels):
        raise ValueError(f"last axis length must be divisible by {2 ** levels}")
    a = x
    details = []
    for _ in range(levels):
        a, d = haar_step(a)
        details.append(d)
    return np.concatenate([a] + details[::-1], axis=-1)


def inverse_haar(c, levels=LEVELS):
    """undo haar: rebuild x from [a_L, d_L, ..., d_1] (plumbing, already written)."""
    c = np.asarray(c, dtype=float)
    n = c.shape[-1]
    size = n >> levels
    a = c[..., :size]
    pos = size
    for _ in range(levels):
        d = c[..., pos:pos + size]
        x = np.empty(c.shape[:-1] + (2 * size,))
        x[..., 0::2] = a + d
        x[..., 1::2] = a - d
        a, pos, size = x, pos + size, 2 * size
    return a


def ks_stat(v):
    """Kolmogorov-Smirnov distance between v and a normal with v's own mean and std.

    1. z = standardized v (subtract mean, divide by std); sort it
    2. empirical CDF just after the i-th sorted value is (i + 1) / n,
       just before it is i / n   (i = 0 .. n-1)
    3. normal CDF at each sorted z: norm.cdf(z)   (plumbing)
    4. return the largest gap between the two CDFs, checking both "after" and "before"
    returns 0 for a constant v (std 0).
    """
    v = np.asarray(v, dtype=float)
    n = len(v)
    s = v.std()
    if s == 0:
        return 0.0
    z = np.sort((v - v.mean()) / s)
    F = norm.cdf(z)
    i = np.arange(n)
    after = np.max((i + 1) / n - F)
    before = np.max(F - i / n)
    return max(after, before)


def select_coefficients(C, n_coeffs=N_COEFFS):
    """indices of the n_coeffs columns of C (n_spikes, n_coefficients) that are LEAST normal,
    i.e. have the largest ks_stat, largest first."""
    C = np.asarray(C, dtype=float)
    scores = np.array([ks_stat(C[:, j]) for j in range(C.shape[1])])
    order = np.argsort(-scores, kind="stable")
    return order[:n_coeffs]


def wavelet_features(spikes, n_coeffs=N_COEFFS, levels=LEVELS):
    """Haar-transform every spike, keep the n_coeffs least-normal coefficients (plumbing).

    each kept column is standardized so no coefficient dominates the GMM by scale alone.
    """
    C = haar(spikes, levels)
    idx = select_coefficients(C, n_coeffs)
    F = C[:, idx]
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    return (F - F.mean(axis=0)) / sd, idx
