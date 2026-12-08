"""The package must reproduce the study code exactly (same seeds -> same numbers)."""
import numpy as np
import pytest
from scipy.stats import qmc

import phagetiming as pt
from phagetiming.parameters import LHS_LOWER, LHS_UPPER

import reference_study_code as ref

SMALL = pt.Condition(kmax=2.5, t_half=3.0, dose_xMIC=3.0, sigma=2.0, g=0.9, hill=2.0, founders=5,
                     vol_mL=1.0, B0_per_mL=1e5, moi=1e-3, mu=1e-7)


@pytest.mark.parametrize("m,ablate", [(1.0, ()), (0.5, ()), (1.0, ('F', 'mu')), (0.25, ('A',))])
def test_simulator_matches_study(m, ablate):
    res, o = pt.simulate_wells(SMALL, 1.5, wells=8, seed=12345, t_max=6.0, volume_fraction=m, ablate=ablate, return_raw=True)
    r = ref.run_cell(SMALL.to_dict(), 1.5, 8, 12345, m, zero=ablate, TT=6.0)
    for k in ('cleared', 'B', 'BA', 'BV', 'BAV', 'V'):
        assert np.array_equal(np.asarray(o[k]), np.asarray(r[k])), k
    assert res[0].cleared == int(np.asarray(r['cleared']).sum())


def test_law_matches_study():
    new = pt.clearance_law(SMALL, [0.5, 2.0], T=24.0)
    old = ref.law_curve(SMALL.to_dict(), [0.5, 2.0], T=24.0)
    for a, b in zip(new, old):
        assert a.ln_p == pytest.approx(b['lnP'], rel=0, abs=1e-12)
        assert a.m_sensitive == pytest.approx(b['M_sens'], rel=0, abs=1e-12)


def test_phage_times_match_study():
    c = pt.EXAMPLE
    p = pt.phage_times(c)
    tk, tc, bk1, bk2 = ref.ode_times(c.n0, c.capacity, pt.PHI_FAST / c.vol_mL, c.v0_mean)
    assert (p.takeoff_h, p.control_h) == (tk, tc)


def test_refined_edge_matches_study():
    for c in pt.sample_conditions(5, seed=7800):
        e1 = pt.refined_edge(c)
        e2 = ref.refined_edge(c.kmax, c.t_half, c.dose_xMIC, c.sigma, c.g, c.hill, c.founders, c.capacity, 72.0)
        assert (np.isnan(e1) and np.isnan(e2)) or e1 == e2


def test_sampler_matches_study():
    Y = ref.LO + qmc.LatinHypercube(d=11, seed=7800).random(4) * (ref.HI - ref.LO)
    for y, c in zip(Y, pt.sample_conditions(4, seed=7800)):
        d = ref.decode(y)
        assert c.founders == d['founders']
        for k in ('kmax', 't_half', 'dose_xMIC', 'sigma', 'g', 'hill', 'vol_mL', 'B0_per_mL', 'moi', 'mu'):
            assert getattr(c, k) == pytest.approx(d[k], rel=1e-15)
    assert np.allclose(LHS_LOWER, ref.LO) and np.allclose(LHS_UPPER, ref.HI)


def _P(n, phi=1e-8):
    one = lambda x: np.full(n, float(x))
    return dict(kmax=one(2.5), half_life=one(3.0), A=one(3.0), sigma=one(2.0), mu=one(1e-6), gamma=one(0.0),
                burst=one(50.0), latent=one(0.5), phi=one(phi), V0=np.arange(10, 10 + n, dtype=float), decay=one(0.1))


@pytest.mark.parametrize("opts", [
    dict(),
    dict(lit=True, phi_mode='up'),
    dict(lit=True, phi_mode='down'),
    dict(lag=1.0, gdep_kill=True),
    dict(gdep_burst=True, gdep_latent=True),
    dict(infected_kill=True, eps=0.3, mic_fold_ar=8),
    dict(latent=False),
    dict(block_BA=True, block_BV=True, w=0.5, mic_fold_ar=8),
])
def test_every_simulator_option_matches_study(opts):
    kw = dict(R=2, t_max=3.0, seed=99, B0=1e5, BA0=3, BV0=4, I0=1e5, const=dict(K=1e9, cost_vr=0.9, h=2.0))
    a = pt.tau_leap(_P(3), np.array([0.5, 1.0, 2.0, 0.5, 1.0, 2.0]), **kw, **opts)
    b = ref.sim5(_P(3), np.array([0.5, 1.0, 2.0, 0.5, 1.0, 2.0]), **kw, **opts)
    for k in ('cleared', 'B', 'BA', 'BV', 'BAV', 'V'):
        assert np.array_equal(a[k], b[k]), k


def test_law_ablations_match_study():
    import dataclasses
    c = dataclasses.replace(SMALL, founders=0, mu=0.0)
    new = pt.clearance_law(c, [1.0], T=24.0, drug_adapted=0)[0]
    old = ref.law_curve(c.to_dict(), [1.0], T=24.0, af=0)[0]
    assert new.ln_p == pytest.approx(old['lnP'], rel=0, abs=1e-12)
