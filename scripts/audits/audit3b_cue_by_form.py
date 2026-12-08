"""AUDIT-3b: which timing cue works under each model form (cache only)

Recovered from the archived Colab notebook cell 77 (the printed notebook listing
was the only copy of this cell; line-wrap damage in that listing was repaired
by hand and the file was checked to parse). Needs the survey drivers
(``phage_survey.drivers``) and, for some steps, cached cells in $PHAGE_CACHE.
Run from the repository root:  python scripts/audits/audit3b_cue_by_form.py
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
# AUDIT-3b — which timing cue works under each model form? Cache only (~1 min). Needs M1 then M3 (SMOKE=False).
import numpy as np, pandas as pd
from scipy.integrate import solve_ivp
prereg('audit3b', "WRITE YOUR OWN PREDICTIONS HERE BEFORE RUNNING.")
SMOKE = False; W3 = 1.0; n = len(Pzf['kmax']); darr = np.array(DELS2, float)



def free_obs(q, s, t_max=40.0):
    phi, rhs = _free_rhs(q, s)
    sol = solve_ivp(rhs, [0, t_max], [1e6, 10, 10, 0, q['V0'], 1e5] + [0.0]*STAGES, method='LSODA', rtol=1e-6, atol=1e-6,
                    t_eval=np.arange(0, t_max + 1e-9, 0.05), max_step=0.1)
    t, N = sol.t, sol.y[:4].sum(0); dn = np.diff(N) <= 0; ipk = int(np.argmax(dn)) if dn.any() else len(t) - 1
    back = (N <= 1e6) & (np.arange(len(t)) > ipk)
    return float(t[ipk]), (float(t[np.argmax(back)]) if back.any() else t_max)
O = {}
for s in SCALES2:
    rows_ = []
    for i in range(n):
        q = {k: v[i] for k, v in Pzf.items()}; rows_.append([control_time(q, s), *free_obs(q, s)])
    O[s] = np.array(rows_)
Oa = np.vstack([O[s] for s in SCALES2])
CUES = {'t_c (paper rule)': Oa[:, 0], '1.5 x t_c': 1.5 * Oa[:, 0], '2 x t_c': 2.0 * Oa[:, 0],
        'peak bacterial load': Oa[:, 1], 'load back to inoculum': Oa[:, 2]}
def load(tag):
    f = (lambda s, d: f"{CACHE}/rule_mic{int(MIC_RULE)}_phi{s}_w{W3}_d{d}.npz") if tag == 'base' else (lambda s, d: f"{CACHE}/audit3_mic{int(MIC_RULE)}_{tag}_phi{s}_w{W3}_d{d}.npz")
    return np.vstack([np.array([np.load(f(s, d))['P'] for d in DELS2]).T for s in SCALES2])
rows = []
for tag, label in [('base', 'paper model'), ('PAS', 'antibiotic boosts burst'), ('block', 'antibiotic blocks burst'), ('infkill', 'antibiotic kills infected cells')]:
    Pa = load(tag); N_ = len(Pa); fm = Pa.mean(0); bf = int(fm.argmax())
    r = {'model': label, 'best fixed': f"{fm[bf]:.2f} ({DELS2[bf]} h)", 'oracle (upper bound)': round(float(Pa.max(1).mean()), 2)}
    for cn, tt in CUES.items():
        rp = Pa[np.arange(N_), np.abs(darr[None, :] - tt[:, None]).argmin(1)]
        r[cn] = ci(rp - Pa[:, bf])
    rows.append(r)
tab = pd.DataFrame(rows).set_index('model'); display(tab); tab.to_csv(f"{CACHE}/audit3b_cues.csv")
print("Each cue cell = cue minus best fixed delay (chosen after the fact); 95% bootstrap over 256 set x phi cases.")
