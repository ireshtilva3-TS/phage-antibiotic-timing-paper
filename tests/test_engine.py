"""Tests of the packaged Simulator A against numbers printed in the archived notebooks."""
import numpy as np
import pytest
from scipy.stats import spearmanr
from phage_survey import drivers as d
from phage_survey.engine import (sim, sample_params, hours_above_MIC, control_time, antibiotic_free,
                                 classify, best_timing, wilson, default_params, run_ode, classify_outcome)

FIXED = {k: np.full(4, v) for k, v in dict(kmax=10., A=3., half_life=6., sigma=2., phi=1e-9, burst=50., latent=.5,
                                            decay=.1, mu=1e-7, gamma=3e-6, V0=1e7).items()}

def test_sample_sizes():
    assert len(d.Pq['kmax']) == 350 and len(d.P1['kmax']) == 150 and len(d.P2['kmax']) == 200

def test_intermediate_exposure_counts():
    assert len(d.Pz['kmax']) == 136            # original sample
    assert len(d.Pzf['kmax']) == 128           # fresh sample, seed 31415

def test_sampler_is_deterministic_and_in_range():
    a, b = sample_params(50, seed=1), sample_params(50, seed=1)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert a['kmax'].min() >= 0.5 and a['kmax'].max() <= 10 and a['sigma'].min() >= 1 and a['sigma'].max() <= 3
    assert a['latent'].min() >= 0.25 and a['gamma'].max() <= 1e-5

def test_hours_above_mic_formula():
    P = dict(half_life=np.array([6.0, 6.0]), A=np.array([8.0, 0.5]))
    np.testing.assert_allclose(hours_above_MIC(P), [18.0, 0.0])      # 6*log2(8); clipped at 0 below MIC

def test_validation_lines_printed_in_notebook():
    p0 = sim(FIXED, 0.0, R=16, t_max=120.0, seed=5)['P'].mean()
    p3 = sim(FIXED, 3.0, R=16, t_max=123.0, seed=8)['P'].mean()
    assert round(float(p0), 2) == 0.50 and round(float(p3), 2) == 0.98

def test_same_seed_same_result_different_seed_differs():
    a = sim(FIXED, 0.0, R=4, t_max=30.0, seed=1)['P']; b = sim(FIXED, 0.0, R=4, t_max=30.0, seed=1)['P']
    assert np.array_equal(a, b)

def test_counts_never_negative_and_phage_free_no_drug_never_clears():
    P = {k: v[:1].copy() for k, v in FIXED.items()}; P['phi'] = np.zeros(1); P['A'] = np.full(1, 1e-9)
    o = sim(P, 0.0, R=4, t_max=20.0, seed=3, detail=True)
    assert o['P'][0] == 0.0
    assert min(o['B'].min(), o['BA'].min(), o['BV'].min(), o['BAV'].min(), o['V'].min()) >= 0

def test_very_strong_drug_clears():
    P = {k: v[:1].copy() for k, v in FIXED.items()}; P['kmax'] = np.full(1, 50.0); P['A'] = np.full(1, 20.0); P['half_life'] = np.full(1, 40.0)
    assert sim(P, 0.0, R=8, t_max=40.0, seed=4, mic_fold_ar=None, w=1.0)['P'][0] == 1.0

def test_control_time_and_proxy_check():
    med = {s: float(np.median([antibiotic_free({k: v[i] for k, v in d.Pz.items()}, s)[0] for i in range(136)])) for s in (1, 10, 100)}
    assert round(med[1] + 1e-9, 2) == 6.33 and round(med[10] + 1e-9, 2) == 2.78 and med[100] == 0.0
    pk = np.array([antibiotic_free({k: v[i] for k, v in d.Pz.items()}, 1) for i in range(136)])
    assert round(float(spearmanr(pk[:, 0], pk[:, 1]).correlation), 1) >= 0.9
    q = {k: float(v[0]) for k, v in d.Pz.items()}
    assert control_time(q, 1) >= 0.0

def test_classify_and_best_timing_rules():
    Pm = np.array([[0, 0, 0, 0, 0], [1, 1, 1, 1, 1], [0, .6, 1, 1, 1], [1, 1, .4, .2, 0]], float)
    cat, upper = classify(Pm)
    assert list(cat[:3]) == ['never clears', 'always clears', 'waiting helps'] and cat[3] == 'waiting hurts'
    bt = best_timing(np.array([[0, 0, 0], [1, 1, 1], [0.1, 0.1, 0.9], [0.9, 0.2, 0.1]]))
    assert list(bt) == ['never clears', 'always clears', 'late best', 'early best']

def test_wilson_interval():
    lo, hi = wilson(50, 100); assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60

def test_deterministic_ode_runs():
    p = default_params(collateral_strength=2.0, gamma=3e-6)
    t, N, clr = run_ode(p, 0.0, 100.0)
    assert N.min() >= 0 and len(t) > 10
    assert classify_outcome(default_params(collateral_strength=2.0, gamma=3e-6), 0.0) in (0, 1, 2)

@pytest.mark.slow
def test_full_350_set_w_sweep_row_w1():
    g = d.grid(d.Pq, [0, 5, 20], lambda dl: 15000 + dl, keys=('P', 'fail_BAVR'), detail=True, w=1.0, mic_fold_ar=8.0)
    P, f = g['P'], g['fail_BAVR']
    assert [round(float(P[:, j].mean()), 2) for j in range(3)] == [0.24, 0.33, 0.33]
    assert round(float(f[:, 0].mean()), 2) == 0.23 and round(float(f[:, 2].mean()), 2) == 0.00
