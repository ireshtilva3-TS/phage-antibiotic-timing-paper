"""AUDIT-4b: immune strength vs t_c / load-back cues

Recovered from the archived Colab notebook cell 82 (the printed notebook listing
was the only copy of this cell; line-wrap damage in that listing was repaired
by hand and the file was checked to parse). Needs the survey drivers
(``phage_survey.drivers``) and, for some steps, cached cells in $PHAGE_CACHE.
Run from the repository root:  python scripts/audits/audit4b_immune_cues.py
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
# AUDIT-4b — (i) at what immune strength does immune killing start to clear resistant survivors? (ii) do t_c / load-back track the best delay across immune strength?
# Needs M1 then M3 (SMOKE=False). ~7 min, resumable (phage_cache/audit4b_d*.npz). Reuses AUDIT-4 cache.
import numpy as np, pandas as pd, time, os
from scipy.integrate import solve_ivp
prereg('audit4b', "WRITE YOUR OWN PREDICTIONS HERE BEFORE RUNNING.")
SMOKE = False
G = [1e-6, 2e-6, 3e-6, 4e-6, 6e-6, 8e-6, 1e-5, 1.5e-5]; SG = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]; DL4 = [0, 3, 5, 8, 12, 20]; R4 = 40
GX = [2e-5, 3e-5, 5e-5, 7e-5, 1e-4, 2e-4]; SX = [1.0, 1.5, 2.0, 2.5, 3.0]
base = dict(kmax=0.7, A=8.0, half_life=6.0, phi=1e-9, burst=50.0, latent=0.5, decay=0.1, mu=1e-7, V0=1e7)
Pm = np.stack([np.load(f"{CACHE}/audit4_d{d}.npz")['P'] for d in DL4], 1).reshape(len(G), len(SG), len(DL4))
gg, ss = np.meshgrid(GX, SX, indexing='ij'); S = gg.size
P4x = {k: np.full(S, v, dtype=float) for k, v in base.items()}; P4x['gamma'] = gg.ravel(); P4x['sigma'] = ss.ravel()
resx = {}
for d in DL4:
    path = f"{CACHE}/audit4b_d{d}.npz"
    if os.path.exists(path): resx[d] = np.load(path)['P']; continue
    t0 = time.time(); resx[d] = sim(P4x, float(d), R=R4, t_max=d + 150.0, tau=0.005, seed=410000 + d)['P']
    np.savez(path, P=resx[d]); print(f"delay {d} h done ({time.time()-t0:.0f} s)", flush=True)
Pmx = np.stack([resx[d] for d in DL4], 1).reshape(len(GX), len(SX), len(DL4))
fmt = lambda M: pd.DataFrame(M, index=[f"g={g:.0e} (kill~{2e4*g:.2f}/h)" for g in GX], columns=[f"s={s}" for s in SX])
print("A. P(clear), simultaneous dosing (0 h), high immune strengths"); display(fmt(Pmx[:, :, 0]).round(2))
print("B. P(clear), best tested delay"); display(fmt(Pmx.max(2)).round(2))
print("C. best delay (h)"); display(fmt(np.array(DL4)[Pmx.argmax(2)]))
def free_obs(q, s=1, t_max=40.0):
    phi, rhs = _free_rhs(q, s)
    sol = solve_ivp(rhs, [0, t_max], [1e6, 10, 10, 0, q['V0'], 1e5] + [0.0]*STAGES, method='LSODA', rtol=1e-6, atol=1e-6,
                    t_eval=np.arange(0, t_max + 1e-9, 0.05), max_step=0.1)
    t, N = sol.t, sol.y[:4].sum(0); dn = np.diff(N) <= 0; ipk = int(np.argmax(dn)) if dn.any() else len(t) - 1
    back = (N <= 1e6) & (np.arange(len(t)) > ipk)
    return float(t[ipk]), (float(t[np.argmax(back)]) if back.any() else t_max)
rows = []
for g in G + GX:
    q = dict(base); q['gamma'] = g; q['sigma'] = 2.0
    tc = control_time(q, 1); tpk, tback = free_obs(q, 1)
    M, sig = (Pm[G.index(g)], SG) if g in G else (Pmx[GX.index(g)], SX)
    msk = np.array(sig) >= 2.0; mbd = M[msk].mean(0)
    rows.append(dict(gamma=g, immune_kill_per_h=round(2e4 * g, 2), t_c=round(tc, 1), peak_load=round(tpk, 1), load_back=round(tback, 1),
                     best_delay_sigma_ge2=DL4[int(mbd.argmax())], P_0h=round(float(M[msk, 0].mean()), 2), P_best=round(float(mbd.max()),
2)))
print("D. timing cues vs best delay across immune strength (sigma >= 2; antibiotic-free cues computed at sigma-independent model)")
tab = pd.DataFrame(rows); display(tab); tab.to_csv(f"{CACHE}/audit4b_cues.csv", index=False)
