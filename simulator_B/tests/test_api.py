"""Interface behaviour: validation, round trips, determinism, edge cases."""
import dataclasses

import numpy as np
import pytest

import phagetiming as pt

SMALL = pt.Condition(kmax=2.5, t_half=3.0, dose_xMIC=3.0, sigma=2.0, g=0.9, hill=2.0, founders=5,
                     vol_mL=1.0, B0_per_mL=1e5, moi=1e-3, mu=1e-7)


@pytest.mark.parametrize("field,value", [("t_half", 0.0), ("vol_mL", -1.0), ("g", 1.5), ("g", 0.0),
                                         ("founders", -1), ("mu", -1e-8), ("B0_per_mL", 2e9), ("moi", float("nan"))])
def test_invalid_conditions_are_rejected(field, value):
    with pytest.raises(ValueError):
        dataclasses.replace(SMALL, **{field: value})


def test_from_mapping_round_trip():
    d = SMALL.to_dict(); d["extra_column"] = "ignored"; d["founders"] = 5.0
    assert pt.Condition.from_mapping(d) == SMALL


@pytest.mark.parametrize("kw", [dict(wells=0), dict(volume_fraction=0.0), dict(volume_fraction=2.0),
                                dict(ablate=("X",)), dict(tau=0.0)])
def test_invalid_simulation_arguments_are_rejected(kw):
    args = dict(wells=2, seed=1, t_max=1.0); args.update(kw)
    with pytest.raises(ValueError):
        pt.simulate_wells(SMALL, 0.5, **args)
    with pytest.raises(ValueError):
        pt.simulate_wells(SMALL, -1.0, wells=2, seed=1, t_max=1.0)


def test_simulation_is_deterministic_and_shaped():
    a = pt.simulate_wells(SMALL, [0.5, 1.0, 2.0], wells=5, seed=7, t_max=3.0)
    b = pt.simulate_wells(SMALL, [0.5, 1.0, 2.0], wells=5, seed=7, t_max=3.0)
    assert [r.delay_h for r in a] == [0.5, 1.0, 2.0]
    assert all(r.wells == 5 and 0 <= r.cleared <= 5 for r in a)
    assert [r.cleared for r in a] == [r.cleared for r in b]


def test_no_takeoff_gives_no_window():
    c = dataclasses.replace(SMALL, moi=1e-5)
    rec = pt.window_rule(c, T=0.5)
    assert not np.isfinite(rec.takeoff_h)
    assert np.isnan(rec.recommended_delay_h) and np.isnan(rec.lower_edge_h)
    assert "does not take off" in rec.summary()


def test_law_switches_reduce_failure_sources():
    full = pt.clearance_law(SMALL, [1.0], T=24.0)[0]
    nofounders = pt.clearance_law(dataclasses.replace(SMALL, founders=0), [1.0], T=24.0)[0]
    assert nofounders.ln_p_founders == 0.0
    assert full.ln_p_founders <= 0.0
