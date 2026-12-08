"""Checks against closed-form results and basic properties of the model."""
import numpy as np
import pytest

import phagetiming as pt
from phagetiming._kernels import back_nb


@pytest.mark.parametrize("b,d", [(1.0, 0.5), (1.0, 1.0), (0.7, 2.0)])
def test_backward_kendall_matches_closed_form(b, d):
    T, dt = 10.0, 0.001
    ell = back_nb(np.full(int(round(T / dt)) + 1, d), b, dt)
    assert np.exp(ell[0]) == pytest.approx(pt.kendall_survival(b, d, T), rel=1e-5)


def test_no_phage_no_drug_never_clears():
    c = pt.Condition(kmax=0.0, t_half=3.0, dose_xMIC=3.0, sigma=2.0, g=0.9, hill=2.0, founders=0,
                     vol_mL=1.0, B0_per_mL=1e5, moi=1e-12, mu=0.0)
    r = pt.simulate_wells(c, 1.0, wells=4, seed=1, t_max=4.0)
    assert r[0].cleared == 0


def test_mean_field_hosts_grow_exponentially_before_phage_takeoff():
    c = pt.Condition(kmax=0.0, t_half=3.0, dose_xMIC=3.0, sigma=2.0, g=0.9, hill=2.0, founders=0,
                     vol_mL=1.0, B0_per_mL=1e5, moi=1e-12, mu=0.0)
    tr = pt.trajectory(c, 100.0, T=4.0)
    j = int(round(3.0 / 0.01))
    assert tr.hosts[j].sum() == pytest.approx(c.n0 * np.exp(3.0), rel=0.01)


def test_law_is_a_probability():
    for r in pt.clearance_law(pt.EXAMPLE, [0.0, 3.0, 8.0], T=72.0):
        assert 0.0 <= r.p_clear <= 1.0


def test_window_rule_branches():
    from phagetiming.window import window_parts
    d, lo, w = window_parts(5.0, np.inf); assert (lo, w, d) == (pytest.approx(3.9), np.inf, pytest.approx(5.0))
    d, lo, w = window_parts(5.0, 13.9); assert d == pytest.approx(3.9 + 1.0)
    d, lo, w = window_parts(5.0, np.nan); assert d == pytest.approx(3.9) and w == 0.0
    rec = pt.window_rule(pt.EXAMPLE)
    assert np.isfinite(rec.takeoff_h) and rec.lower_edge_h >= 0.0
    if rec.narrow:
        assert rec.recommended_delay_h == pytest.approx(max(rec.lower_edge_h - 0.5, 0.0))


def test_wilson_interval():
    lo, hi = pt.wilson_interval(50, 100)
    assert lo < 0.5 < hi and hi - lo == pytest.approx(0.192, abs=0.005)
