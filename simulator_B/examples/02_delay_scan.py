"""Clearing probability against antibiotic delay: clearance law versus stochastic simulation.

Run:  python examples/02_delay_scan.py [--wells 100] [--seed 1] [--out delay_scan]
Writes <out>.csv and, if matplotlib is installed, <out>.png.
"""
import argparse
import csv
import os

import numpy as np

import phagetiming as pt

ap = argparse.ArgumentParser()
ap.add_argument("--wells", type=int, default=100)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", default="delay_scan")
ap.add_argument("--tmax", type=float, default=72.0)
a = ap.parse_args()
if os.environ.get("PHAGETIMING_QUICK") == "1":
    a.wells, a.tmax = 6, 6.0

cond = pt.EXAMPLE
delays = np.round(np.arange(0.0, 12.01, 1.0), 2)
law = pt.clearance_law(cond, delays, T=a.tmax)
sim = pt.simulate_wells(cond, delays, wells=a.wells, seed=a.seed, t_max=a.tmax)
rec = pt.window_rule(cond, T=a.tmax)

with open(f"{a.out}.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["delay_h", "law_p_clear", "sim_cleared", "sim_wells", "sim_fraction", "ci_low", "ci_high"])
    for L, S in zip(law, sim):
        lo, hi = S.interval(); w.writerow([L.delay_h, f"{L.p_clear:.6f}", S.cleared, S.wells, f"{S.fraction:.4f}", f"{lo:.4f}", f"{hi:.4f}"])
print(f"Wrote {a.out}.csv. {rec.summary()}")

try:
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib not installed: skipping the figure")
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ci = np.array([s.interval() for s in sim])
ax.fill_between(delays, ci[:, 0], ci[:, 1], color="#2a78d6", alpha=0.2, lw=0, label="simulation, 95% CI")
ax.plot(delays, [s.fraction for s in sim], "o-", color="#2a78d6", label=f"simulation ({a.wells} wells per delay)")
ax.plot(delays, [l.p_clear for l in law], "--", color="#52514e", label="clearance law")
if np.isfinite(rec.recommended_delay_h):
    ax.axvline(rec.recommended_delay_h, color="#c97a00", lw=1, label="window rule")
ax.set_xlabel("antibiotic delay after phage (h)"); ax.set_ylabel("fraction of wells cleared"); ax.set_ylim(-0.03, 1.03)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(f"{a.out}.png", dpi=150)
print(f"Wrote {a.out}.png")
