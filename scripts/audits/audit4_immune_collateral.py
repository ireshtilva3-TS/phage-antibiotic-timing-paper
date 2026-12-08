"""AUDIT-4: immune strength and collateral sensitivity re-examined

Recovered from the archived Colab notebook cell 81 (the printed notebook listing
was the only copy of this cell; line-wrap damage in that listing was repaired
by hand and the file was checked to parse). Needs the survey drivers
(``phage_survey.drivers``) and, for some steps, cached cells in $PHAGE_CACHE.
Run from the repository root:  python scripts/audits/audit4_immune_collateral.py
Outputs go to results/audits/ (CSV files) and the cache folder.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src'))
OUT = os.path.join(HERE, '..', '..', 'results', 'audits'); os.makedirs(OUT, exist_ok=True)
os.environ.setdefault('PHAGE_CACHE', os.path.join(HERE, '..', '..', 'phage_cache'))
os.chdir(OUT)
from phage_survey.engine import *                      # noqa
from phage_survey.engine import _free_rhs              # noqa
from phage_survey.drivers import *                     # noqa
from phage_survey.drivers import _R, _T, _S            # noqa
from phage_survey.drivers import CACHE                 # noqa
# ------------------------------------------------------------------ original cell
# AUDIT-4 — re-examine first-version immune-strength and collateral-sensitivity claims in the current stochastic model.
# Needs M1 then M3 (SMOKE=False). ~10 min, resumable (phage_cache/audit4_d*.npz). Baseline = Table B2 set, latent 0.5 h, drug t1/2 6 h, B_AR fully resistant (as v1).
import numpy as np, pandas as pd, time, os
prereg('audit4', "WRITE YOUR OWN PREDICTIONS HERE BEFORE RUNNING.")
SMOKE = False
G = [1e-6, 2e-6, 3e-6, 4e-6, 6e-6, 8e-6, 1e-5, 1.5e-5]; SG = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]; DL4 = [0, 3, 5, 8, 12, 20]; R4 = 40
gg, ss = np.meshgrid(G, SG, indexing='ij'); S = gg.size
base = dict(kmax=0.7, A=8.0, half_life=6.0, phi=1e-9, burst=50.0, latent=0.5, decay=0.1, mu=1e-7, V0=1e7)
P4 = {k: np.full(S, v, dtype=float) for k, v in base.items()}; P4['gamma'] = gg.ravel(); P4['sigma'] = ss.ravel()
KEYS = ['P', 'fail_B', 'fail_BAR', 'fail_BVR', 'fail_BAVR']; res = {}
for d in DL4:
    path = f"{CACHE}/audit4_d{d}.npz"
    if os.path.exists(path):
        z = np.load(path); res[d] = {k: z[k] for k in KEYS}; continue
    t0 = time.time(); o = sim(P4, float(d), R=R4, t_max=d + 150.0, tau=0.005, seed=400000 + d, detail=True)
    res[d] = {k: o[k] for k in KEYS}; np.savez(path, **res[d]); print(f"delay {d} h done ({time.time()-t0:.0f} s)", flush=True)
nG, nS = len(G), len(SG)
Pm = np.stack([res[d]['P'] for d in DL4], 1).reshape(nG, nS, len(DL4))
best = Pm.max(2); bestd = np.array(DL4)[Pm.argmax(2)]
rl, cl = [f"g={g:.0e}" for g in G], [f"s={s}" for s in SG]
fmt = lambda M: pd.DataFrame(M, index=rl, columns=cl)
print("A. P(clear), simultaneous dosing (0 h)"); display(fmt(Pm[:, :, 0]).round(2))
print("B. P(clear), best of tested delays (max of 6 noisy estimates: slightly optimistic)"); display(fmt(best).round(2))
print("C. best delay (h)"); display(fmt(bestd))
def g50(p):
    if not (p >= 0.5).any(): return f">{G[-1]:.1e}"
    i = int(np.argmax(p >= 0.5))
    if i == 0: return f"<={G[0]:.1e}"
    lg = np.log10(G); x = lg[i-1] + (0.5 - p[i-1]) * (lg[i] - lg[i-1]) / max(p[i] - p[i-1], 1e-9)
    return f"{10**x:.1e}"
print("D. immune strength (gamma) giving 50% clearance"); display(pd.DataFrame({'sigma': SG, '0 h': [g50(Pm[:, k, 0]) for k in range(nS)],'best delay': [g50(best[:, k]) for k in range(nS)]}))
sat = []
for i, g in enumerate(G):
    p = best[i]; rise = p.max() - p[0]
    sat.append(dict(gamma=g, P_at_sigma1=round(float(p[0]), 2), P_at_sigma3=round(float(p[-1]), 2), gain=round(float(rise), 2),
                    sigma_reaching_90pct_of_gain=(SG[int(np.argmax(p >= p[0] + 0.9 * rise))] if rise >= 0.1 else '-')))
print("E. collateral-sensitivity saturation (best delay)"); display(pd.DataFrame(sat))



for d in [0, 5, 20]:
    tot = (1 - res[d]['P']).reshape(nG, nS).sum(0)
    print(f"F. delay {d} h: share of failed replicates by dominant survivor, per sigma (pooled over gamma)")
    display(pd.DataFrame({k: (res[d][k].reshape(nG, nS).sum(0) / np.maximum(tot, 1e-9)).round(2) for k in KEYS[1:]}, index=cl).T)
print("G. value of timing by immune strength (mean over sigma)")
display(pd.DataFrame({'gamma': G, 'P 0 h': Pm[:, :, 0].mean(1).round(2), 'P best delay': best.mean(1).round(2), 'gain from timing': (best - Pm[:, :, 0]).mean(1).round(2)}))
