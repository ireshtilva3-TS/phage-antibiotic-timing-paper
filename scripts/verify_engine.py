#!/usr/bin/env python3
"""Fast check that the packaged Simulator A reproduces numbers printed in the archived notebooks.

Each row compares a value recomputed here with the value printed in the notebook listing
(CBIO02 code-and-outputs archive).  Takes about 70 s.  Exit status 1 if any row fails.

    python scripts/verify_engine.py
"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.environ.setdefault('PHAGE_CACHE', os.path.join(ROOT, 'phage_cache'))
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from phage_survey import drivers as d
from phage_survey.engine import sim, control_time, antibiotic_free

rows = []
def row(what, got, printed, tol, source):
    rows.append(dict(check=what, recomputed=got, printed=printed, ok=abs(got - printed) <= tol, notebook_output=source))

row('intermediate-exposure sets, seeds 2026 + 77', len(d.Pz['kmax']), 136, 0, 'R3 setup: "intermediate-exposure sets: 136"')
row('intermediate-exposure sets, fresh seed 31415', len(d.Pzf['kmax']), 128, 0, 'R6 rule test sample (128 sets)')
row('total sets in the survey', len(d.Pq['kmax']), 350, 0, '150 + 200')

fixed = {k: np.full(4, v) for k, v in dict(kmax=10., A=3., half_life=6., sigma=2., phi=1e-9, burst=50., latent=.5,
                                           decay=.1, mu=1e-7, gamma=3e-6, V0=1e7).items()}
for dl, pr in [(0, 0.50), (3, 0.98)]:
    got = sim(fixed, float(dl), R=16, t_max=dl + 120.0, seed=5 + dl)['P'].mean()
    row(f'fixed-set validation, delay {dl} h (4 sets x 16 replicates)', round(float(got), 2), pr, 1e-9, 'R3 VALIDATION line')

tc = {s: [antibiotic_free({k: v[i] for k, v in d.Pz.items()}, s)[0] for i in range(len(d.Pz['kmax']))] for s in (1, 10, 100)}
for s, pr in [(1, 6.33), (10, 2.78), (100, 0.00)]:
    row(f'median t_c on 0.05 h grid, phi x{s}', round(float(np.median(tc[s])) + 1e-9, 2), pr, 0.006, 'proxy check, groupby("scale").median()')

pk = []
for s in (1, 10, 100):
    for i in range(len(d.Pz['kmax'])):
        a, b = antibiotic_free({k: v[i] for k, v in d.Pz.items()}, s); pk.append((a, b))
pk = np.array(pk)
row('Spearman(t_c, first bacterial peak)', round(float(spearmanr(pk[:, 0], pk[:, 1]).correlation), 2), 0.97, 1e-9, 'proxy check')
row('median (peak - t_c), h', round(float(np.median(pk[:, 1] - pk[:, 0])), 2), -0.10, 1e-9, 'proxy check')

# Table 2 anchor cells (fresh 128 sets, phi x3, simultaneous dosing, R = 16): the archived 0.38 (w = 1) and 0.30 (w = 0) are
# reproduced at MIC fold 16, the default of the original notebook's simulator, and NOT at fold 8 (0.39 and 0.34).
for w, pr in [(1.0, 0.38), (0.0, 0.30)]:
    P = d.cell(d.Pzf, f'verify_mic16_phi3_w{w}_d0', 0, w, 16.0, 60000 + 100 * d.W2.index(w) + 0, scale=3)
    row(f'Table 2 cell: fixed 0 h, phi x3, w = {w:g}, MIC fold 16', round(float(P.mean()), 2), pr, 1e-9, 'R6 rule test table, "fixed 0 h"')

out = pd.DataFrame(rows)
print(out.to_string(index=False))
os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
out.to_csv(os.path.join(ROOT, 'results', 'engine_verification.csv'), index=False)
print('\nALL MATCH' if out.ok.all() else '\nMISMATCH')
sys.exit(0 if out.ok.all() else 1)
