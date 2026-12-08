"""Compiled kernels of the mean-field model and the Kendall backward equation.

numba is used when installed (strongly recommended); otherwise the same code runs
as plain Python, which gives identical numbers but is much slower.
"""
from __future__ import annotations

import numpy as np

try:  # pragma: no cover - exercised implicitly
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(f=None, **kw):
        return f if f is not None else (lambda g: g)


@njit
def rhs_nb(t, y, S, delay, kmax, ke, A0, hill, sigma, mu, K, g, phi_base, decay, LD, LADS, LLAT, LBST):
    """Right-hand side of the mean-field model.

    State y = (B, BA, BV, BAV, E_1..E_S, V): host types, latent infection stages, free phage.
    """
    B = max(y[0], 0.0); BA = max(y[1], 0.0); BV = max(y[2], 0.0); BAV = max(y[3], 0.0); V = max(y[4 + S], 0.0)
    N = B + BA + BV + BAV; crowd = N / K; gf = 1.0 - crowd
    if gf < 0.0:
        gf = 0.0
    if gf > 1.0:
        gf = 1.0
    phi = phi_base * np.interp(gf, LD, LADS) / LADS[LADS.shape[0] - 1]
    sr = S / (np.interp(gf, LD, LLAT) / 60.0)
    bst = np.interp(gf, LD, LBST)
    kB = 0.0; kAR = 0.0
    if t >= delay:
        A = A0 * np.exp(-ke * (t - delay)); Ah = A ** hill
        kB = kmax * Ah / (Ah + 1.0); kAR = kmax * Ah / (Ah + 8.0 ** hill)
    kV = sigma * kB
    inf = phi * V * (B + BA)
    d = np.empty(5 + S)
    d[0] = B * (1.0 - crowd) - kB * B - phi * V * B - 2.0 * mu * B
    d[1] = BA * (1.0 - crowd) - kAR * BA - phi * V * BA + mu * B - mu * BA
    d[2] = g * BV * (1.0 - crowd) - kV * BV + mu * B - mu * BV
    d[3] = g * BAV * (1.0 - crowd) - kV * BAV + mu * BA + mu * BV
    d[4] = inf - sr * max(y[4], 0.0)
    for j in range(1, S):
        d[4 + j] = sr * (max(y[3 + j], 0.0) - max(y[4 + j], 0.0))
    d[4 + S] = -inf + bst * sr * max(y[3 + S], 0.0) - decay * V
    return d


@njit
def env_nb(grid, Nt, Vt, delay, kmax, ke, A0, hill, K, phi_b, LD, LADS):
    """Time courses of the kill rates (wild type, drug-tolerant) and the force of infection phi*V."""
    n = grid.shape[0]; kB = np.zeros(n); kAR = np.zeros(n); phiV = np.zeros(n)
    for j in range(n):
        t = grid[j]
        if t >= delay:
            A = A0 * np.exp(-ke * (t - delay)); Ah = A ** hill
            kB[j] = kmax * Ah / (Ah + 1.0); kAR[j] = kmax * Ah / (Ah + 8.0 ** hill)
        gf = 1.0 - Nt[j] / K
        if gf < 0.0:
            gf = 0.0
        if gf > 1.0:
            gf = 1.0
        phiV[j] = phi_b * np.interp(gf, LD, LADS) / LADS[LADS.shape[0] - 1] * Vt[j]
    return kB, kAR, phiV


@njit
def back_nb(delt, g, dt):
    """Backward Kendall equation for ell(t) = ln P(a single cell present at t leaves descendants at T).

    d ell / d s = (g - delta(s)) - g exp(ell) integrated backwards from ell(T) = 0 with Heun's
    method, for a linear birth-death process with birth rate g and time-varying death rate delta.
    """
    n = delt.shape[0]; ell = np.empty(n); l = 0.0; ell[n - 1] = 0.0
    for j in range(n - 2, -1, -1):
        f1 = (g - delt[j + 1]) - g * np.exp(l)
        lp = l + dt * f1
        f2 = (g - delt[j]) - g * np.exp(lp)
        l = l + 0.5 * dt * (f1 + f2)
        ell[j] = l
    return ell
