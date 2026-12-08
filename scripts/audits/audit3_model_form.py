"""AUDIT-3: does the t_c rule survive changes in model form

Recovered from the archived Colab notebook cell 76 (the printed notebook listing
was the only copy of this cell; line-wrap damage in that listing was repaired
by hand and the file was checked to parse). Needs the survey drivers
(``phage_survey.drivers``) and, for some steps, cached cells in $PHAGE_CACHE.
Run from the repository root:  python scripts/audits/audit3_model_form.py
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
# AUDIT-3 — does the t_c rule survive changes in model FORM (mechanisms the rule does not know about)?
# Needs M1 then M3 (SMOKE=False). Resumable: each cell cached as phage_cache/audit3_*.npz. ~20 min per variant.
import numpy as np, pandas as pd, os, time
prereg('audit3', "WRITE YOUR OWN PREDICTIONS HERE BEFORE RUNNING.")
# NOTE: the original notebook ran the three variants at MIC fold 8 but read the baseline from cached rule-test cells that had been
# simulated at 16, so Table 3 of the first manuscript mixed the two. Here every row uses MIC_RULE (16), the fold of Table 2.
SMOKE = False; W3, MIC3 = 1.0, MIC_RULE; n = len(Pzf['kmax']); darr = np.array(DELS2, float)
VARIANTS = [('PAS', 'antibiotic boosts burst up to 2x (eps=-1)', dict(eps=-1.0)),
            ('block', 'antibiotic blocks burst (eps=0.9)', dict(eps=0.9)),
            ('infkill', 'antibiotic kills infected cells', dict(infected_kill=True))]
def vcell(tag, kw, s, d, seed):
    path = f"{CACHE}/audit3_mic{int(MIC3)}_{tag}_phi{s}_w{W3}_d{d}.npz"
    if os.path.exists(path): return np.load(path)['P']
    Ps = dict(Pzf); Ps['phi'] = Ps['phi'] * s; t0 = time.time()
    o = sim(Ps, float(d), R=16, t_max=d + 120.0, seed=seed, w=W3, mic_fold_ar=MIC3, **kw)
    np.savez(path, P=o['P']); print(f"    {tag} phi x{s} delay {d} h done ({time.time()-t0:.0f} s)", flush=True); return o['P']
Tc = {s: np.array([control_time({k: v[i] for k, v in Pzf.items()}, s) for i in range(n)]) for s in SCALES2}
pick = np.concatenate([np.abs(darr[None, :] - Tc[s][:, None]).argmin(1) for s in SCALES2])
def summarise(label, Pa):
    rp = Pa[np.arange(len(Pa)), pick]; fm = Pa.mean(0); bf = int(fm.argmax())
    return {'model': label, 'rule': round(float(rp.mean()), 3), 'best fixed': f"{fm[bf]:.3f} ({DELS2[bf]} h)",
            'rule - best fixed': ci(rp - Pa[:, bf]), 'rule - 0 h': ci(rp - Pa[:, 0]), 'rule - 8 h': ci(rp - Pa[:, DELS2.index(8)])}
base = np.vstack([np.array([cell(Pzf, f'rule_mic{int(MIC_RULE)}_phi{s}_w{W3}_d{d}', d, W3, MIC_RULE, 60000 + 1000 * si + 100 * W2.index(W3) + d, scale=s) for d in DELS2]).T
                  for si, s in enumerate(SCALES2)])
rows = [summarise('baseline (paper model)', base)]; print(pd.DataFrame(rows).to_string(index=False), flush=True)
for vi, (tag, label, kw) in enumerate(VARIANTS):
    print(f"--- {label}", flush=True)
    Pa = np.vstack([np.array([vcell(tag, kw, s, d, 70000 + 1000 * vi + 100 * si + d) for d in DELS2]).T for si, s in enumerate(SCALES2)])
    rows.append(summarise(label, Pa)); tab = pd.DataFrame(rows); display(tab); tab.to_csv(f"{CACHE}/audit3_summary.csv", index=False)
