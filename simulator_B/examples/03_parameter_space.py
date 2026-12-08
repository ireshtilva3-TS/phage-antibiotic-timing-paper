"""Window rule across the parameter space (no stochastic simulation).

Run:  python examples/03_parameter_space.py [--n 50] [--seed 1] [--out window_table.csv]
Draws conditions by Latin hypercube sampling over the study's ranges and tabulates the
phage take-off time, the window edges and the recommended antibiotic delay.
"""
import argparse
import csv
import os
from dataclasses import asdict

import phagetiming as pt

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", default="window_table.csv")
a = ap.parse_args()
if os.environ.get("PHAGETIMING_QUICK") == "1":
    a.n = 3

rows = []
for i, c in enumerate(pt.sample_conditions(a.n, seed=a.seed)):
    rec = pt.window_rule(c)
    rows.append(dict(cid=i, **asdict(c), **asdict(rec)))
with open(a.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"Wrote {len(rows)} conditions to {a.out}")
