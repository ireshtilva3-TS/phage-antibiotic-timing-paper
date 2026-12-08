"""Timing window for adding the antibiotic after the phage, and the combined dosing rule.

Two quantities bound the window:

* the **lower edge** ``lo = max(takeoff - 1.1 h, 0)``: dosing earlier stops the phage before it
  has grown (``takeoff`` from :func:`phagetiming.meanfield.phage_times`; the 1.1 h offset was
  calibrated once on simulated data and then tested on fresh conditions);
* the **upper edge**: the latest delay at which the standing phage-resistant founders, growing
  as a Yule process until the antibiotic arrives and then facing a decaying drug as a
  birth-death process, are still cleared with probability >= 0.5 (``refined_edge``).

The combined rule chooses a delay inside the window from its width ``w = edge - lo``.
All of this is a statement about the model; it has not been tested against laboratory data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .meanfield import phage_times
from .parameters import Condition

DT_SURV = 0.002
LOWER_OFFSET_H = 1.1
STEP_FRACTION = 0.1
STEP_CAP_H = 1.1
NARROW_MIN_H = 0.05
NARROW_MAX_H = 0.6
NARROW_LEAD_H = 0.5


def surv_table(kmax, t12, A0, sigma, g, H, T, dt=DT_SURV):
    """Cumulative integral I(tau) used for the survival of a resistant lineage exposed to the drug for tau hours."""
    s = np.arange(0.0, T + 1.0, dt); A = A0 * np.exp(-np.log(2) / t12 * s); d = sigma * kmax * A**H / (A**H + 1.0)
    rho = np.cumsum(d - g) * dt
    return np.cumsum(d * np.exp(rho)) * dt


def p_clear_founders(I, g, VF, K, dly, T, dt=DT_SURV):
    """Probability that all VF phage-resistant founders' lineages are extinct by T when the drug starts at ``dly``."""
    tau = T - dly; S = 1.0 / (1.0 + I[min(int(max(tau, 0.0) / dt), len(I) - 1)]); p = np.exp(-g * dly)
    if VF / p < K:
        return float(np.exp(VF * (np.log(p) + np.log1p(-S) - np.log(p + S - p * S))))
    return float(np.exp(K * np.log1p(-S)))


def refined_edge(cond: Condition, T: float = 72.0, dt: float = DT_SURV) -> float:
    """Upper edge of the window (h): last delay with founder-clearing probability >= 0.5.

    Returns ``nan`` if no delay reaches 0.5 and ``inf`` if every delay up to 60 h does.
    Delays are scanned on a 0.05 h grid up to 60 h, so ``T`` should be at least 60 h.
    """
    I = surv_table(cond.kmax, cond.t_half, cond.dose_xMIC, cond.sigma, cond.g, cond.hill, T, dt)
    fine = np.arange(0.0, 60.01, 0.05)
    pc = np.array([p_clear_founders(I, cond.g, cond.founders, cond.capacity, d, T, dt) for d in fine])
    okk = np.where(pc >= 0.5)[0]
    if len(okk) == 0:
        return float('nan')
    if okk[-1] >= len(fine) - 1:
        return float('inf')
    return float(fine[okk[-1]] + (pc[okk[-1]] - 0.5) / (pc[okk[-1]] - pc[okk[-1] + 1]) * 0.05)


@dataclass
class WindowRecommendation:
    takeoff_h: float
    control_h: float
    lower_edge_h: float
    upper_edge_h: float
    width_h: float
    narrow: bool
    recommended_delay_h: float
    in_tested_domain: bool

    def summary(self) -> str:
        fmt = lambda x: 'none' if np.isnan(x) else ('unbounded' if np.isinf(x) else f'{x:.2f} h')
        return (f"phage take-off {fmt(self.takeoff_h)}; window {fmt(self.lower_edge_h)} to {fmt(self.upper_edge_h)} "
                f"(width {fmt(self.width_h)}{', narrow' if self.narrow else ''}); "
                f"recommended antibiotic delay {fmt(self.recommended_delay_h)}"
                + ('' if self.in_tested_domain or not np.isfinite(self.takeoff_h)
                   else ' [outside the tested domain: width < 0.05 h]')
                + ('' if np.isfinite(self.takeoff_h) else ' [the phage does not take off within the horizon]'))


def window_parts(takeoff_h: float, edge_h: float, f: float = STEP_FRACTION):
    """(delay of the single-step rule, lower edge, width) for a take-off time and an upper edge."""
    lo = max(takeoff_h - LOWER_OFFSET_H, 0.0)
    w = 0.0 if np.isnan(edge_h) else (np.inf if np.isinf(edge_h) else max(edge_h - lo, 0.0))
    st = 0.0 if (w == 0.0 or f == 0) else (STEP_CAP_H if np.isinf(w) else min(STEP_CAP_H, f * w))
    return lo + st, lo, w


def window_rule(cond: Condition, T: float = 72.0) -> WindowRecommendation:
    """Combined dosing rule.

    If 0.05 <= w < 0.6 h (narrow window): dose at max(lo - 0.5 h, 0).
    Otherwise: dose at lo + min(1.1 h, 0.1 w) (lo + 1.1 h when the window is unbounded).
    Windows narrower than 0.05 h were not tested.
    """
    pt = phage_times(cond, t_max=T)
    edge = refined_edge(cond, T)
    if not np.isfinite(pt.takeoff_h):
        # the phage never takes off within T: no window can be defined
        nan = float('nan')
        return WindowRecommendation(pt.takeoff_h, pt.control_h, nan, edge, nan, False, nan, False)
    single, lo, w = window_parts(pt.takeoff_h, edge)
    narrow = bool(np.isfinite(w) and NARROW_MIN_H <= w < NARROW_MAX_H)
    delay = max(lo - NARROW_LEAD_H, 0.0) if narrow else single
    tested = not (0.0 <= w < NARROW_MIN_H)
    return WindowRecommendation(pt.takeoff_h, pt.control_h, lo, edge, w, narrow, delay, tested)
