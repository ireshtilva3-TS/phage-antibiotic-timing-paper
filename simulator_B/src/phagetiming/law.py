"""Semi-analytic clearance law: probability that a well is cleared, without simulation.

The mean-field model supplies the environment (crowding, antibiotic kill rates and the
force of infection phi(t) V(t)). Every host lineage is then treated as an independent
linear birth-death process in that environment, whose extinction probability follows
from the backward Kendall equation. The well is cleared when every lineage dies out:

    ln P(clear) = F ln(1 - s_V(0))                      standing phage-resistant founders
                 - int (B + BA) mu s_V dt               new phage-resistant mutants
                 + N0 ln(1 - s_B(0)) + A_F ln(1 - s_A(0))  sensitive cells present at t = 0
                 - int B mu s_A dt                      new drug-tolerant mutants

where s_X(t) is the survival probability (to the end time T) of one cell of type X born at t.

The law inherits the limits of its mean-field environment (see docs/MODEL.md, "Known
limitations"): it is accurate over most of the parameter space but can fail in narrow
delay bands where the outcome is decided by well-to-well variation of the phage path.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._kernels import back_nb, env_nb
from .literature import LIT_ADS, LIT_D, PHI_FAST
from .meanfield import trajectory
from .parameters import DRUG_ADAPTED_FOUNDERS, Condition

_LD = np.asarray(LIT_D, float); _LADS = np.asarray(LIT_ADS, float)


def _trap(y, x):
    return float(np.trapezoid(y, x)) if hasattr(np, 'trapezoid') else float(np.trapz(y, x))


@dataclass
class LawResult:
    delay_h: float
    p_clear: float        #: predicted probability that the well is cleared at T
    ln_p: float
    ln_p_founders: float  #: contribution of standing phage-resistant cells
    m_mutants: float      #: expected surviving phage-resistant mutant lineages
    m_sensitive: float    #: expected surviving phage-sensitive lineages


def clearance_law(cond: Condition, delays, T: float = 72.0, dt: float = 0.01, S: int = 4,
                  drug_adapted: float | None = None) -> list[LawResult]:
    """Predicted clearing probability of ``cond`` for each antibiotic delay (hours).

    To switch off a source of failure use ``dataclasses.replace(cond, founders=0)`` or
    ``replace(cond, mu=0.0)``, and ``drug_adapted=0`` for the drug-tolerant starters.
    """
    AF = float(DRUG_ADAPTED_FOUNDERS if drug_adapted is None else drug_adapted)
    K = cond.capacity; N0 = cond.n0; ke = np.log(2) / cond.t_half; phi_b = PHI_FAST / cond.vol_mL
    F = float(cond.founders); mu = cond.mu; g = cond.g; sg = cond.sigma
    out = []
    for d in np.atleast_1d(np.asarray(delays, dtype=float)):
        tr = trajectory(cond, float(d), T=T, dt=dt, S=S, drug_adapted=AF)
        grid, Yc = tr.t, tr.y
        Nt = Yc[:, 0] + Yc[:, 1] + Yc[:, 2] + Yc[:, 3]
        kB_t, kAR_t, phiV_t = env_nb(grid, Nt, Yc[:, 4 + S], float(d), cond.kmax, ke, cond.dose_xMIC, cond.hill, K, phi_b, _LD, _LADS)
        crowd_t = Nt / K
        s_V = np.exp(back_nb(g * crowd_t + sg * kB_t, g, dt))
        s_B = np.exp(back_nb(crowd_t + kB_t + phiV_t, 1.0, dt))
        s_A = np.exp(back_nb(crowd_t + kAR_t + phiV_t, 1.0, dt))
        lnPf = F * np.log1p(-min(s_V[0], 1 - 1e-15))
        M_mut = _trap((Yc[:, 0] + Yc[:, 1]) * mu * s_V, grid)
        lnP_B0 = N0 * np.log1p(-min(s_B[0], 1 - 1e-15)); lnP_A0 = AF * np.log1p(-min(s_A[0], 1 - 1e-15))
        M_A = _trap(Yc[:, 0] * mu * s_A, grid)
        Msens = float(-(lnP_B0 + lnP_A0) + M_A)
        lnP = float(lnPf - M_mut - Msens)
        out.append(LawResult(float(d), float(np.exp(lnP)), lnP, float(lnPf), float(M_mut), Msens))
    return out


def kendall_survival(birth: float, death: float, T: float) -> float:
    """Closed-form survival to time T of a linear birth-death process with constant rates (one ancestor)."""
    r = birth - death
    if abs(r) < 1e-12:
        return 1.0 / (1.0 + birth * T)
    return r / (birth - death * np.exp(-r * T))


__all__ = ['LawResult', 'clearance_law', 'kendall_survival']
