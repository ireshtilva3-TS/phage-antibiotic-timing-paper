"""Validation: how well does the clearance law agree with the stochastic simulator?

Draws conditions from the study's parameter space (Latin hypercube), evaluates the clearance law
and simulates independent wells at a set of antibiotic delays, then reports per delay whether
the law lies inside the 95% Wilson interval of the simulated fraction, and overall agreement.

Run (several minutes to hours depending on --n and --wells; numba recommended):

    python validation/law_vs_simulation.py --n 20 --wells 200 --seed 1 --out law_vs_sim.csv

The seed fixes both the conditions and the simulations, so a run can be repeated exactly.
Results are model-internal: they test the law against the simulator, not against experiments.
"""
import argparse
import csv
import os
import time

import numpy as np

import phagetiming as pt

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--n", type=int, default=20, help="number of conditions")
ap.add_argument("--wells", type=int, default=200, help="wells per delay")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--delays", default="0,1,2,3,4,6,8,12", help="comma-separated delays (h)")
ap.add_argument("--tmax", type=float, default=72.0)
ap.add_argument("--out", default="law_vs_sim.csv")
a = ap.parse_args()
if os.environ.get("PHAGETIMING_QUICK") == "1":
    a.n, a.wells, a.tmax, a.delays = 2, 6, 6.0, "0,2"
delays = [float(x) for x in a.delays.split(",")]

rows = []; t0 = time.time()
for i, c in enumerate(pt.sample_conditions(a.n, seed=a.seed)):
    law = pt.clearance_law(c, delays, T=a.tmax)
    sim = pt.simulate_wells(c, delays, wells=a.wells, seed=a.seed * 100000 + i, t_max=a.tmax)
    for L, S in zip(law, sim):
        lo, hi = S.interval()
        rows.append(dict(cid=i, delay_h=L.delay_h, law=L.p_clear, sim=S.fraction, cleared=S.cleared, wells=S.wells,
                         ci_low=lo, ci_high=hi, inside=lo <= L.p_clear <= hi, **c.to_dict()))
    print(f"condition {i + 1}/{a.n} done ({time.time() - t0:.0f} s)", flush=True)

with open(a.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
d = np.array([r["law"] - r["sim"] for r in rows]); inside = np.mean([r["inside"] for r in rows])
print(f"\n{len(rows)} (condition, delay) pairs: law inside the simulator's 95% interval in {100 * inside:.0f}%; "
      f"mean |law - simulation| = {np.abs(d).mean():.3f}; largest |difference| = {np.abs(d).max():.3f}. Wrote {a.out}.")
