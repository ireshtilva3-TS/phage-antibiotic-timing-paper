"""Deterministic (mean-field) counterpart of the stochastic model, and phage take-off times."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from ._kernels import rhs_nb
from .literature import LIT_ADS, LIT_BST, LIT_D, LIT_LAT, PHI_FAST, f_ads, f_bst, f_lat
from .parameters import DRUG_ADAPTED_FOUNDERS, PHAGE_DECAY, Condition

_LD = np.asarray(LIT_D, float); _LADS = np.asarray(LIT_ADS, float)
_LLAT = np.asarray(LIT_LAT, float); _LBST = np.asarray(LIT_BST, float)


def _args(cond: Condition, delay: float, S: int):
    vol = cond.vol_mL
    return (int(S), float(delay), cond.kmax, np.log(2) / cond.t_half, cond.dose_xMIC, cond.hill, cond.sigma,
            cond.mu, cond.capacity, cond.g, PHI_FAST / vol, PHAGE_DECAY, _LD, _LADS, _LLAT, _LBST)


@dataclass
class Trajectory:
    """Mean-field solution on a regular grid; columns of ``y``: B, BA, BV, BAV, E_1..E_S, V."""

    t: np.ndarray
    y: np.ndarray
    stages: int

    @property
    def hosts(self):
        return self.y[:, :4]

    @property
    def phage(self):
        return self.y[:, 4 + self.stages]


def trajectory(cond: Condition, delay: float, T: float = 72.0, dt: float = 0.01, S: int = 4,
               drug_adapted: float | None = None, founders: float | None = None) -> Trajectory:
    """Integrate the mean-field model (LSODA, rtol 1e-8, atol 1e-10), restarting at the antibiotic onset."""
    AF = float(DRUG_ADAPTED_FOUNDERS if drug_adapted is None else drug_adapted)
    F = float(cond.founders if founders is None else founders)
    y0 = np.concatenate(([cond.n0, AF, F, 0.0], np.zeros(S), [cond.v0_mean]))
    grid = np.arange(0.0, T + 1e-9, dt); d = float(delay); args = _args(cond, d, S)
    Y = np.empty((len(grid), 5 + S)); ycur = y0.copy()
    for (a, b) in [(0.0, d), (d, T)]:
        if b <= a + 1e-12:
            continue
        inner = grid[(grid > a + 1e-9) & (grid < b - 1e-9)]; tg = np.concatenate(([a], inner, [b]))
        s = solve_ivp(lambda t, y: rhs_nb(t, y, *args), (a, b), ycur, t_eval=tg, method='LSODA', rtol=1e-8, atol=1e-10)
        ycur = s.y[:, -1].copy()
        for k, tt in enumerate(tg):
            j = int(round(tt / dt))
            if j < len(grid) and abs(grid[j] - tt) < 1e-9:
                Y[j] = s.y[:, k]
    return Trajectory(grid, np.maximum(Y, 0.0), S)


@dataclass
class PhageTimes:
    """Characteristic times of phage growth in the drug-free mean-field well."""

    takeoff_h: float      #: first time the per-phage adsorption rate phi(t) V reaches 1 per hour
    control_h: float      #: first time phi(t) V = 1 - B/K (phage kill hosts as fast as they grow)
    bk_takeoff: float     #: host density relative to capacity at take-off
    bk_control: float     #: host density relative to capacity at the control time


def phage_times(cond: Condition, t_max: float = 72.0, stages: int = 4) -> PhageTimes:
    """Take-off time and control time of the phage in the drug-free mean-field model."""
    B0n, K, phi, V0 = cond.n0, cond.capacity, PHI_FAST / cond.vol_mL, cond.v0_mean
    decay = PHAGE_DECAY; v = 1.0
    gfun = lambda B: min(max(1.0 - B / K, 0.0), 1.0)

    def rhs(t, y):
        B, V = y[0], y[1]; E = y[2:]; gf = gfun(B); sr = stages / f_lat(gf); inf = phi * f_ads(gf) * B * V
        return np.concatenate(([v * B * (1 - B / K) - inf, -inf + f_bst(gf) * sr * E[-1] - decay * V, inf - sr * E[0]],
                               sr * (E[:-1] - E[1:])))

    def e_take(t, y): return phi * f_ads(gfun(y[0])) * y[1] - 1.0
    def e_ctrl(t, y): return phi * f_ads(gfun(y[0])) * y[1] - v * (1.0 - y[0] / K)
    e_take.terminal = True; e_take.direction = 1; e_ctrl.terminal = False; e_ctrl.direction = 1
    y0 = np.concatenate(([B0n, V0], np.zeros(stages)))
    if e_take(0.0, y0) >= 0:
        return PhageTimes(0.0, 0.0, B0n / K, B0n / K)
    c0 = e_ctrl(0.0, y0)
    s = solve_ivp(rhs, (0, t_max), y0, events=[e_take, e_ctrl], rtol=1e-6, atol=1e-9, method='LSODA')
    tk = float(s.t_events[0][0]) if s.t_events[0].size else np.inf
    bk_tk = float(s.y_events[0][0][0] / K) if s.t_events[0].size else np.nan
    if c0 >= 0:
        return PhageTimes(tk, 0.0, bk_tk, B0n / K)
    tcv = float(s.t_events[1][0]) if s.t_events[1].size else np.inf
    bk_tc = float(s.y_events[1][0][0] / K) if s.t_events[1].size else np.nan
    return PhageTimes(tk, tcv, bk_tk, bk_tc)
