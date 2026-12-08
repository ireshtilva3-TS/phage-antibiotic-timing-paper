"""Vectorised tau-leaping simulator of phage, antibiotic and four host types.

Host types: B (wild type), BA (drug-tolerant, phage-sensitive), BV (phage-resistant),
BAV (both). Phage infection passes through ``stages`` latent stages (an Erlang
latent period) before a burst. Every well is an independent stochastic replicate;
wells are simulated in parallel as numpy vectors.

``tau_leap`` is the simulator used for every stochastic result of the study,
kept numerically identical (including the order of random draws) so that a given
seed reproduces the published numbers. ``simulate_wells`` is the convenience
wrapper that builds the wells of one :class:`~phagetiming.parameters.Condition`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .literature import PHI_FAST, f_ads, f_bst, f_down, f_lat
from .parameters import DRUG_ADAPTED_FOUNDERS, I0, K_PER_ML, MIC_FOLD_AR, PHAGE_DECAY, Condition
from .stats import wilson_interval


def tau_leap(P, delay, R=1, t_max=120.0, tau=0.005, seed=0, stages=4, latent=True, w=1.0, mic_fold_ar=None,
             B0=1e6, BA0=10, BV0=10, I0=1e5, block_BA=False, block_BV=False, infected_kill=False, eps=0.0,
             const=None, lag=0.0, gdep_burst=False, gdep_latent=False, gdep_kill=False,
             lit=False, phi_mode=None):
    """Low-level tau-leaping engine.

    Parameters
    ----------
    P : dict of arrays (one entry per well)
        ``kmax, half_life, A, sigma, mu, gamma, burst, latent, phi, V0, decay``.
    delay : float or array
        Antibiotic start time per well (hours after phage addition).
    lit : bool
        Use the growth-dependent T4 burst size and latent period (``literature``).
    phi_mode : {None, 'up', 'down'}
        Growth dependence of adsorption ('up' = as measured).
    BA0, BV0 : int or array
        Initial drug-tolerant and phage-resistant cells per well.

    Returns
    -------
    dict with ``cleared`` (bool per well: no host cell left at ``t_max``) and the final
    counts ``B, BA, BV, BAV, V``.
    """
    c0 = dict(v=1.0, K=1e9, cost_ar=1.0, cost_vr=0.95, MIC=1.0, h=2, s=10.0, r=1e4, h_im=1e6, d=0.5)
    if const:
        c0.update(const)
    v, K, cost_ar, cost_vr, MIC, h = (c0[k] for k in ('v', 'K', 'cost_ar', 'cost_vr', 'MIC', 'h'))
    s_i, r_i, h_im, d_i = c0['s'], c0['r'], c0['h_im'], c0['d']
    rng_ = np.random.default_rng(seed)
    S = len(P['kmax']); M = S * R
    X = {k: np.repeat(np.asarray(x, dtype=float), R) for k, x in P.items()}
    dly = np.broadcast_to(np.asarray(delay, dtype=float), (M,)).copy()
    ke = np.log(2) / X['half_life']
    B = np.full(M, B0, dtype=np.int64); BA = np.full(M, BA0, dtype=np.int64)
    BV = np.full(M, BV0, dtype=np.int64); BAV = np.zeros(M, dtype=np.int64)
    V = X['V0'].astype(np.int64); I = np.full(M, I0)
    E = np.zeros((stages, M), dtype=np.int64); srate0 = stages / X['latent']
    anyg = gdep_burst or gdep_latent or gdep_kill or lit or (phi_mode is not None)
    for step in range(int(round(t_max / tau))):
        t = step * tau
        on = t >= dly
        A = np.where(on, X['A'] * np.exp(-ke * np.where(on, t - dly, 0.0)), 0.0)
        kB = X['kmax'] * A**h / (A**h + MIC**h)
        kAR = np.zeros(M) if mic_fold_ar is None else X['kmax'] * A**h / (A**h + (MIC * mic_fold_ar)**h)
        vg = v if t >= lag else 0.0
        Nn = B + BA + BV + BAV
        crowd = Nn / K
        phi_t = X['phi']
        if anyg:
            gf = np.clip(vg * (1 - crowd) / v, 0.0, 1.0)
            if gdep_kill:
                fk = 0.1 + 0.9 * gf; kB = kB * fk; kAR = kAR * fk
            if phi_mode == 'up':
                phi_t = X['phi'] * f_ads(gf)
            elif phi_mode == 'down':
                phi_t = X['phi'] * f_down(gf)
        kVR = kB * X['sigma']; kAVR = w * kVR + (1 - w) * kAR
        gI = X['gamma'] * I; Vf = V.astype(float)
        comps = [(B, 1.0, kB, True), (BA, cost_ar, kAR, True), (BV, cost_vr, kVR, False), (BAV, cost_ar * cost_vr, kAVR, False)]
        new = []; inf_total = np.zeros(M, dtype=np.int64)
        for Xc, c, k, ps in comps:
            Xf = Xc.astype(float)
            birth = rng_.poisson(vg * c * Xf * tau)
            dead = rng_.poisson((vg * c * crowd + gI + k) * Xf * tau)
            inf = rng_.poisson(phi_t * Vf * Xf * tau) if ps else np.zeros(M, dtype=np.int64)
            loss = dead + inf
            if np.any(loss > Xc):
                sc = np.where(loss > Xc, Xc / np.maximum(loss, 1), 1.0)
                dead = np.floor(dead * sc).astype(np.int64); inf = np.floor(inf * sc).astype(np.int64)
            inf_total += inf
            new.append(Xc + birth - dead - inf)
        Bn, BAn, BVn, BAVn = new
        m1 = np.minimum(rng_.poisson(X['mu'] * Bn.astype(float) * tau), Bn)
        m2 = np.minimum(rng_.poisson(X['mu'] * Bn.astype(float) * tau), Bn - m1)
        m3 = np.minimum(rng_.poisson(X['mu'] * BAn.astype(float) * tau), BAn)
        m4 = np.minimum(rng_.poisson(X['mu'] * BVn.astype(float) * tau), BVn)
        if block_BA:
            m3 = m3 * 0
        if block_BV:
            m4 = m4 * 0
        B, BA, BV, BAV = Bn - m1 - m2, BAn + m1 - m3, BVn + m2 - m4, BAVn + m3 + m4
        if latent:
            if lit:
                srate = stages / f_lat(gf)
            elif gdep_latent:
                srate = stages / (X['latent'] * (1 + 2 * (1 - gf)))
            else:
                srate = srate0
            moves = [np.minimum(rng_.poisson(srate * E[j].astype(float) * tau), E[j]) for j in range(stages)]
            for j in range(stages):
                E[j] -= moves[j]
                if j + 1 < stages:
                    E[j + 1] += moves[j]
            if infected_kill and np.any(kB > 0):
                frac = B / np.maximum(B + BA, 1)
                for j in range(stages):
                    E[j] -= np.minimum(rng_.poisson(kB * frac * E[j].astype(float) * tau), E[j])
            E[0] += inf_total
            bm = 1.0 - eps * A / (A + MIC)
            if lit:
                bsz = f_bst(gf)
            elif gdep_burst:
                bsz = X['burst'] * (0.1 + 0.9 * gf)
            else:
                bsz = X['burst']
            released = np.rint(bsz * bm * moves[-1]).astype(np.int64)
            V = np.maximum(V - inf_total + released - rng_.poisson(X['decay'] * Vf * tau), 0)
        else:
            V = np.maximum(V + np.rint((X['burst'] - 1) * inf_total).astype(np.int64) - rng_.poisson(X['decay'] * Vf * tau), 0)
        N = B + BA + BV + BAV
        I = I + tau * (s_i + r_i * N / (N + h_im) - d_i * I)
    failed = (B + BA + BV + BAV) > 0
    return dict(cleared=~failed, B=B, BA=BA, BV=BV, BAV=BAV, V=V)


@dataclass
class ClearanceResult:
    """Outcome of :func:`simulate_wells` for one delay."""

    delay_h: float
    wells: int
    cleared: int

    @property
    def fraction(self) -> float:
        return self.cleared / self.wells

    def interval(self, level: float = 0.95):
        """Wilson score interval for the cleared fraction."""
        return wilson_interval(self.cleared, self.wells, level)


def simulate_wells(cond: Condition, delays, wells: int = 100, seed: int = 0, t_max: float = 72.0,
                   tau: float = 0.005, volume_fraction: float = 1.0, ablate=(), return_raw: bool = False):
    """Simulate ``wells`` independent wells of ``cond`` at each antibiotic delay.

    Parameters
    ----------
    delays : float or sequence of float
        Antibiotic start times (h after phage).
    volume_fraction : float
        Simulate a sub-volume m of the well: cells, capacity and phage scale with m,
        adsorption with 1/m, and the standing resistant cells are Binomial(count, m).
    ablate : iterable of {'F', 'A', 'mu'}
        Remove standing phage-resistant founders ('F'), drug-tolerant starters ('A')
        or de novo mutation ('mu').

    Returns
    -------
    list of :class:`ClearanceResult` (one per delay), plus the raw engine output if
    ``return_raw``.

    Notes
    -----
    With one delay, ``volume_fraction=1`` and no ablation, the random-number stream is
    identical to the per-cell runs of the study for the same seed.
    """
    delays = np.atleast_1d(np.asarray(delays, dtype=float))
    m = float(volume_fraction)
    if wells < 1:
        raise ValueError("wells must be at least 1")
    if not (0 < m <= 1):
        raise ValueError("volume_fraction must be in (0, 1]")
    if np.any(~np.isfinite(delays)) or np.any(delays < 0):
        raise ValueError("delays must be finite and non-negative")
    if not (0 < tau < t_max):
        raise ValueError("tau must be positive and smaller than t_max")
    unknown = set(ablate) - {'F', 'A', 'mu'}
    if unknown:
        raise ValueError(f"unknown ablation(s) {sorted(unknown)}; use 'F', 'A' and/or 'mu'")
    rng = np.random.default_rng(seed)
    vol = cond.vol_mL * m
    N0 = cond.B0_per_mL * vol
    S_ = wells * len(delays)
    dly = np.repeat(delays, wells)
    one = lambda x: np.full(S_, float(x))
    V0 = rng.poisson(max(cond.moi * N0, 1.0), size=S_)
    F = int(cond.founders)
    if m >= 1.0:
        bv = np.full(S_, F, dtype=np.int64); ba = np.full(S_, DRUG_ADAPTED_FOUNDERS, dtype=np.int64)
    else:
        bv = rng.binomial(F, m, size=S_).astype(np.int64)
        ba = rng.binomial(DRUG_ADAPTED_FOUNDERS, m, size=S_).astype(np.int64)
    ablate = set(ablate)
    if 'F' in ablate:
        bv[:] = 0
    if 'A' in ablate:
        ba[:] = 0
    mu = 0.0 if 'mu' in ablate else cond.mu
    P = dict(kmax=one(cond.kmax), half_life=one(cond.t_half), A=one(cond.dose_xMIC), sigma=one(cond.sigma), mu=one(mu),
             gamma=one(0.0), burst=one(50.0), latent=one(0.5), phi=one(PHI_FAST / vol), V0=V0.astype(float),
             decay=one(PHAGE_DECAY))
    o = tau_leap(P, dly, R=1, t_max=t_max, tau=tau, seed=seed, B0=N0, BA0=ba, BV0=bv, I0=I0, mic_fold_ar=MIC_FOLD_AR,
                 const=dict(K=K_PER_ML * vol, cost_vr=cond.g, h=cond.hill), lit=True, phi_mode='up')
    cl = np.asarray(o['cleared']).reshape(len(delays), wells)
    res = [ClearanceResult(float(d), wells, int(cl[i].sum())) for i, d in enumerate(delays)]
    return (res, o) if return_raw else res
