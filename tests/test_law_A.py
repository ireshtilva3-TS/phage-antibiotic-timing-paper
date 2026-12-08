"""Tests of the extinction law rebuilt for Simulator A (src/phage_survey/law_A.py). Wiring and mathematics only:
they say nothing about whether the law predicts Simulator A (that is audit 5)."""
import numpy as np
from phage_survey.law_A import _backward, law_P

def test_riccati_matches_closed_form_supercritical():
    L = _backward(np.full(20000, 1.0), np.full(20000, 0.4), 0.01)           # u* = 1 - d/b
    assert abs(np.exp(-L[0]) - 0.6) < 1e-9

def test_riccati_matches_closed_form_subcritical():
    L = _backward(np.full(2000, 1.0), np.full(2000, 1.5), 0.01)             # T = 20, b = 1, d = 1.5
    a = 0.5; T = 20.0
    assert abs(L[0] - (a * T + np.log(1 + (1 / a) * (1 - np.exp(-a * T))))) < 1e-9

def test_no_antibiotic_no_phage_lineage_survives():
    L = _backward(np.full(1000, 1.0), np.full(1000, 0.1), 0.01)
    assert 0.85 < np.exp(-L[0]) < 0.91

Q = dict(kmax=0.85461314, A=6.3108069, half_life=7.0245954, sigma=2.9264952, phi=1.0201821e-09, burst=110.31753,
         latent=0.72454405, decay=0.055157497, mu=1.8068516e-08, gamma=1.4076512e-06, V0=2873780.7)

def test_floor_prevents_regrowth_artefact():
    assert law_P(Q, 5.0, floor=1.0) > 0.99                                  # hosts die out, phage + drug
    assert law_P(Q, 5.0, floor=0.0) < 1e-6                                  # literal transfer regrows from a fraction of a cell

def test_probability_range():
    p = law_P(Q, 0.0); assert 0.0 <= p <= 1.0
