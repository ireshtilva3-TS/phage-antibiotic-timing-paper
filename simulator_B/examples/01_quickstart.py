"""Quick start: dosing window, clearance law and stochastic simulation for one condition.

Run:  python examples/01_quickstart.py
Set PHAGETIMING_QUICK=1 for a few-second smoke run (numbers then not meaningful).
"""
import os
import time

import phagetiming as pt

QUICK = os.environ.get("PHAGETIMING_QUICK") == "1"
cond = pt.EXAMPLE
print("Condition:", cond)

# 1. Where is the timing window, and when should the antibiotic be added?
rec = pt.window_rule(cond)
print("\nWindow rule:", rec.summary())

# 2. Semi-analytic clearance probability (no simulation, about a second per delay with numba)
delays = [0.0, rec.lower_edge_h, rec.recommended_delay_h, 12.0]
print("\nClearance law:")
for r in pt.clearance_law(cond, delays):
    print(f"  antibiotic at {r.delay_h:5.2f} h -> P(clear) = {r.p_clear:.3f}")

# 3. Stochastic check: independent wells simulated by tau-leaping
wells = 8 if QUICK else 100
t_max = 6.0 if QUICK else 72.0
t0 = time.time()
res = pt.simulate_wells(cond, delays, wells=wells, seed=2026, t_max=t_max)
print(f"\nStochastic simulation ({wells} wells per delay, {t_max:g} h, {time.time() - t0:.0f} s):")
for r in res:
    lo, hi = r.interval()
    print(f"  antibiotic at {r.delay_h:5.2f} h -> {r.cleared}/{r.wells} wells cleared "
          f"({r.fraction:.2f}, 95% CI {lo:.2f}-{hi:.2f})")
