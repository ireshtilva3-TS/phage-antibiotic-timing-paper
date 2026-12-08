"""AUDIT-3c: out-of-sample check of the load-back-to-inoculum cue

Recovered from the archived Colab notebook cell 78 (the printed notebook listing
was the only copy of this cell; line-wrap damage in that listing was repaired
by hand and the file was checked to parse). Needs the survey drivers
(``phage_survey.drivers``) and, for some steps, cached cells in $PHAGE_CACHE.
Run from the repository root:  python scripts/audits/audit3c_load_back_oos.py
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
# AUDIT-3c — out-of-sample check of the "load back to inoculum" cue on the ORIGINAL 136-set sample (phi x1, x10, x100; MIC 16x; w=1, 0).
# Needs M1 then M3 (SMOKE=False). Uses cached phi-test cells (phi_cell); any missing cell is simulated and cached (~1 min each).
import numpy as np, pandas as pd
from scipy.integrate import solve_ivp
prereg('audit3c', "WRITE YOUR OWN PREDICTIONS HERE BEFORE RUNNING.")
SMOKE = False; n = len(Pz['kmax']); darr = np.array(PHI_DELS, float)
def free_obs(q, s, t_max=40.0):
    phi, rhs = _free_rhs(q, s)
    sol = solve_ivp(rhs, [0, t_max], [1e6, 10, 10, 0, q['V0'], 1e5] + [0.0]*STAGES, method='LSODA', rtol=1e-6, atol=1e-6,
                    t_eval=np.arange(0, t_max + 1e-9, 0.05), max_step=0.1)
    t, N = sol.t, sol.y[:4].sum(0); dn = np.diff(N) <= 0; ipk = int(np.argmax(dn)) if dn.any() else len(t) - 1
    back = (N <= 1e6) & (np.arange(len(t)) > ipk)
    return float(t[ipk]), (float(t[np.argmax(back)]) if back.any() else t_max)
O = {}
for s in PHI_SCALES:
    rows_ = []
    for i in range(n):
        q = {k: v[i] for k, v in Pz.items()}; rows_.append([control_time(q, s), *free_obs(q, s)])
    O[s] = np.array(rows_)
rows = []
for w in PHI_W:
    Pm = {s: np.array([phi_cell(s, w, d) for d in PHI_DELS]).T for s in PHI_SCALES}
    for scope in PHI_SCALES + ['pooled']:
        Pa = np.vstack([Pm[s] for s in PHI_SCALES]) if scope == 'pooled' else Pm[scope]
        Oa = np.vstack([O[s] for s in PHI_SCALES]) if scope == 'pooled' else O[scope]




        N_ = len(Pa); fm = Pa.mean(0); bf = int(fm.argmax())
        cues = {'t_c (in-sample here)': Oa[:, 0], 'peak load': Oa[:, 1], 'load back to inoculum (TEST)': Oa[:, 2]}
        r = {'w': w, 'phi': scope, 'best fixed': f"{fm[bf]:.2f} ({PHI_DELS[bf]} h)", 'simultaneous 0 h': round(float(fm[0]), 2)}
        for cn, tt in cues.items():
            rp = Pa[np.arange(N_), np.abs(darr[None, :] - tt[:, None]).argmin(1)]
            r[cn + ' - best fixed'] = ci(rp - Pa[:, bf])
        rp = Pa[np.arange(N_), np.abs(darr[None, :] - Oa[:, 2][:, None]).argmin(1)]
        r['load back - 0 h'] = ci(rp - Pa[:, 0]); r['median load-back time (h)'] = round(float(np.median(Oa[:, 2])), 1)
        rows.append(r)
tab = pd.DataFrame(rows).set_index(['w', 'phi']); display(tab); tab.to_csv(f"{CACHE}/audit3c_loadback.csv")
print("Delay grid here is coarser (0,1,2,4,8,20 h) than the rule test, so nearest-delay rounding is cruder.")
