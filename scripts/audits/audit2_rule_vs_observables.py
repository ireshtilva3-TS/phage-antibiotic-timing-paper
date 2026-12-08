"""AUDIT-2: rule vs alternative observables, oracle bound, replicate-noise share

Recovered from the archived Colab notebook cell 75 (the printed notebook listing
was the only copy of this cell; line-wrap damage in that listing was repaired
by hand and the file was checked to parse). Needs the survey drivers
(``phage_survey.drivers``) and, for some steps, cached cells in $PHAGE_CACHE.
Run from the repository root:  python scripts/audits/audit2_rule_vs_observables.py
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
# AUDIT-2 — rule vs alternative observables, oracle bound, and replicate-noise share of the headline contrast.
# Needs M1 then M3 (SMOKE=False). Reads phage_cache/rule_mic16_phi{3,30}_w{1.0,0.0}_d*.npz (fresh 128-set sample, MIC 16x as in R6_rule_test; the original notebook labelled it 8x by mistake).
import numpy as np, pandas as pd, time
from scipy.integrate import solve_ivp
prereg('audit2', "WRITE YOUR OWN PREDICTIONS HERE BEFORE RUNNING.")
SMOKE = False
Pzz = Pzf; n = len(Pzz['kmax']); darr = np.array(DELS2, float)
def observables(q, s, t_max=40.0):
    phi, rhs = _free_rhs(q, s)
    sol = solve_ivp(rhs, [0, t_max], [1e6, 10, 10, 0, q['V0'], 1e5] + [0.0]*STAGES, method='LSODA', rtol=1e-6, atol=1e-6,
                    t_eval=np.arange(0, t_max + 1e-9, 0.05), max_step=0.1)
    t, N, V = sol.t, sol.y[:4].sum(0), sol.y[4]
    first = lambda m: float(t[np.argmax(m)]) if m.any() else t_max
    dn = np.diff(N) <= 0; ipk = int(np.argmax(dn)) if dn.any() else len(t) - 1
    return first(phi * V >= 1.0), float(t[ipk]), first((N <= 1e6) & (np.arange(len(t)) > ipk)), first(V >= 10 * q['V0'])
t0 = time.time(); OBS = {}
for s in SCALES2:
    rows_ = []
    for i in range(n):
        q = {k: v[i] for k, v in Pzz.items()}; rows_.append([control_time(q, s), *observables(q, s)])
    OBS[s] = np.array(rows_)
print(f"observables computed ({time.time()-t0:.0f} s)")
# columns: 0 t_c (event, = paper rule) 1 t_c (0.05 h grid) 2 first peak of bacterial load 3 load back to inoculum 4 phage reaches 10x dose
RULES = {'t_c (paper rule)': lambda o: o[:, 0], 'peak bacterial load (wet-lab proxy)': lambda o: o[:, 2],
         'load back to inoculum': lambda o: o[:, 3], 'phage reaches 10x dose': lambda o: o[:, 4],
         '0.5 x t_c': lambda o: 0.5 * o[:, 0], '2 x t_c': lambda o: 2.0 * o[:, 0]}
nearest = lambda tt: np.abs(darr[None, :] - tt[:, None]).argmin(1)
rows, summ = [], []
for w in W2:
    Pm = {s: np.array([cell(Pzf, f'rule_mic{int(MIC_RULE)}_phi{s}_w{w}_d{d}', d, w, MIC_RULE, 60000 + 1000 * si + 100 * W2.index(w) + d, scale=s) for d in DELS2]).T
          for si, s in enumerate(SCALES2)}
    Pa = np.vstack([Pm[s] for s in SCALES2]); O = np.vstack([OBS[s] for s in SCALES2]); N_ = len(Pa)
    bf = int(Pa.mean(0).argmax()); best_fixed = Pa[:, bf]; oracle = Pa.max(1)
    for name, f in RULES.items():
        rp = Pa[np.arange(N_), nearest(f(O))]
        rows.append({'w': w, 'timing': name, 'mean P': round(float(rp.mean()), 3), f'minus best fixed': ci(rp - best_fixed),
                     'share of oracle gain': round(float((rp.mean() - best_fixed.mean()) / max(oracle.mean() - best_fixed.mean(), 1e-9)),2)})
    rows.append({'w': w, 'timing': f'best fixed ({DELS2[bf]} h, chosen after the fact)', 'mean P': round(float(best_fixed.mean()), 3)})
    rows.append({'w': w, 'timing': 'oracle: per-set best delay (upper bound, noise-inflated)', 'mean P': round(float(oracle.mean()), 3)})
    pick = nearest(O[:, 0]); rp = Pa[np.arange(N_), pick]; D = rp - best_fixed
    nv = np.where(pick == bf, 0.0, rp * (1 - rp) / 16 + best_fixed * (1 - best_fixed) / 16)
    noise, tot = float(nv.mean()), float(D.var(ddof=1))
    hw = lambda R: round(1.96 * np.sqrt(max(tot - noise + noise * 16 / R, 0) / N_), 3)
    summ.append(dict(w=w, n=N_, contrast=ci(D), var_total=round(tot, 4), var_replicate=round(noise, 4), replicate_share=round(noise / tot,2),
                     CI_halfwidth_R16=hw(16), projected_R64=hw(64), projected_R_inf=hw(1e9)))



tab = pd.DataFrame(rows); display(tab); tab.to_csv(f"{CACHE}/audit2_rules.csv", index=False)
sm = pd.DataFrame(summ); display(sm); sm.to_csv(f"{CACHE}/audit2_noise.csv", index=False)
print("CHECK vs paper Table 2 (pooled): rule 0.71 (w=1) / 0.70 (w=0); rule - best fixed +0.08")
