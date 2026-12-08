#!/usr/bin/env python3
"""Recompute the chain-test numbers quoted in the paper from the archived per-cell tables.

Reads simulator_B/phage-clearing-chain/results/{n29,n30,n32}/*.csv and prints, for each
quoted number, the recomputed value, the value stated in the paper and PASS/FAIL
(absolute tolerance 0.0006 unless noted).  The N31 per-cell table was not archived
(see simulator_B/phage-clearing-chain/results/n31/N31_printed_scoring_summary.md), so
the N31 column of Table 6 cannot be recomputed here and is reported as NOT CHECKABLE.

Exit status 0 if every checkable number matches, 1 otherwise.
"""
import os, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'simulator_B', 'phage-clearing-chain', 'results')
TOL = 6e-4
rows = []

def chk(label, got, paper, tol=TOL):
    ok = abs(got - paper) <= tol
    rows.append((label, got, paper, 'PASS' if ok else 'FAIL'))

def load(n):
    return pd.read_csv(os.path.join(RES, n, f'step90{n}_cells.csv'))

# ---- N29: closure and draws against states from simulated wells (m = 1) ----
c29 = load('n29'); inf29 = c29[c29.informative.astype(bool)]
chk('N29 cells (all)', len(c29), 48, 0)
chk('N29 informative cells', len(inf29), 26, 0)
chk('N29 rule C: mean |diff|, informative cells', inf29.diff_C.abs().mean(), 0.0159)
chk('N29 rule C: max |diff|, all 48 cells', c29.diff_C.abs().max(), 0.0661)
chk('N29 Gaussian draws only: mean |diff|, informative', inf29.diff_A.abs().mean(), 0.044, 1.5e-3)
chk('N29 log-normal draws only: mean |diff|, informative', inf29.diff_B.abs().mean(), 0.0133)

# ---- N30 and N32: whole chain (Table 6) ----
spec = [('N30', 'n30', dict(inf=25, mE=0.0205, maxE=0.0793, mD=0.0110, z3=0, auc=0.828, bw=0.0864, bc=0.1498, sE=None)),
        ('N32', 'n32', dict(inf=28, mE=0.0300, maxE=0.0682, mD=0.0129, z3=2, auc=0.902, bw=None, bc=None, sE=-0.0019))]
for name, n, p in spec:
    c = load(n); inf = c[c.informative.astype(bool)]
    chk(f'{name} informative cells', len(inf), p['inf'], 0)
    chk(f'{name} mean |E|', inf.E.abs().mean(), p['mE'])
    chk(f'{name} max |E|', inf.E.abs().max(), p['maxE'])
    chk(f'{name} mean |D|', inf.D.abs().mean(), p['mD'])
    chk(f'{name} cells with |z| > 3', int((inf.z.abs() > 3).sum()), p['z3'], 0)
    chk(f'{name} mean within-cell AUC', inf.auc_within.mean(), p['auc'])
    if p['bw'] is not None:
        chk(f'{name} Brier, per-well probabilities', inf.brier_well.mean(), p['bw'])
        chk(f'{name} Brier, cell-mean probability', inf.brier_cellmean.mean(), p['bc'])
    if p['sE'] is not None:
        chk(f'{name} mean E (signed)', inf.E.mean(), p['sE'])
    cr = pd.read_csv(os.path.join(RES, n, f'step90{n}_criteria.csv'))
    chk(f'{name} criteria passed (of {len(cr)})', int((cr.outcome == 'PASS').sum()), len(cr), 0)

def worst(n):
    c = load(n); c = c[c.informative.astype(bool)].assign(a=lambda d: d.E.abs())
    return c.sort_values('a').iloc[-1]
w = worst('n30')
rows.append(('N30 worst cell (condition, delay h)', f"{int(w.cid)}, {w.delay_h}", 'cond. 25, 3.55 h',
             'PASS' if (int(w.cid), round(float(w.delay_h), 2)) == (25, 3.55) else 'FAIL'))
w = worst('n32')
rows.append(('N32 worst cell (condition, delay h)', f"{int(w.cid)}, {w.delay_h}", 'cond. 40, 1.35 h',
             'PASS' if (int(w.cid), round(float(w.delay_h), 2)) == (40, 1.35) else 'FAIL'))
rows.append(('N31 column of Table 6', 'per-cell table not archived', 'printed run summary', 'NOT CHECKABLE'))

# ---- link test of Result 13 (law rebuilt for Simulator A): C1-C5 recomputed from the archived per-cell table ----
import json
import numpy as np
from scipy.stats import binom
AUD = os.path.join(ROOT, 'results', 'audits')
cells = pd.read_csv(os.path.join(AUD, 'audit5_cells.csv'))
summ = json.load(open(os.path.join(AUD, 'audit5_summary.json')))['results']
PAPER5 = {'fresh': dict(C1=0.058, C2=0.891, C3=0.865, Bl=0.063, Bp=0.207, reg=0.071, fix=0.230, n=179, bias=-0.051, z=0.81, lo10=0.84, big=13, gap=0.159),
          'original': dict(C1=0.057, C2=0.905, C3=0.883, Bl=0.064, Bp=0.210, reg=0.034, fix=0.231, n=172, bias=-0.050, z=0.88, lo10=0.91, big=5, gap=None)}
for smp, q in PAPER5.items():
    g = cells[cells['sample'] == smp]; L = g.law.clip(0, 1).to_numpy(); K = g.k_of_16.to_numpy(); ps = g.sim_P.to_numpy()
    chk(f'link test {smp}: cells', len(g), 2800, 0)
    chk(f'link test {smp} C1 mean |law - simulated|', float(np.abs(L - ps).mean()), q['C1'])
    chk(f'link test {smp} C2 share within 0.15', float((np.abs(L - ps) <= 0.15).mean()), q['C2'], 6e-4)
    lo = binom.ppf(0.025, 16, L); hi = binom.ppf(0.975, 16, L)
    chk(f'link test {smp} C3 coverage', float(((K >= lo) & (K <= hi)).mean()), q['C3'], 6e-4)
    brier = lambda p: (K * (1 - p) ** 2 + (16 - K) * p ** 2) / 16
    pooled = g.groupby('delay_h').sim_P.transform('mean').to_numpy()
    chk(f'link test {smp} C4 Brier, law', float(brier(L).mean()), q['Bl'])
    chk(f'link test {smp} C4 Brier, per-delay pooled mean', float(brier(pooled).mean()), q['Bp'])
    chk(f'link test {smp} mean signed error (law - simulated)', float((L - ps).mean()), q['bias'])
    sim = g.pivot(index='set', columns='delay_h', values='sim_P'); lw = g.pivot(index='set', columns='delay_h', values='law').clip(0, 1)
    inf = (sim.max(axis=1) - sim.min(axis=1)) >= 0.30
    reg = []; fixed = {d: [] for d in sim.columns}
    for sset in sim.index[inf]:
        lv = lw.loc[sset].to_numpy(); pick = int(np.flatnonzero(lv >= lv.max() - 0.001)[0]); best = sim.loc[sset].max()
        reg.append(best - sim.loc[sset].to_numpy()[pick])
        for j, d in enumerate(sim.columns): fixed[d].append(best - sim.loc[sset].to_numpy()[j])
    reg = np.array(reg); bestfix = min(np.mean(v) for v in fixed.values())
    chk(f'link test {smp} C5 informative sets', len(reg), q['n'], 0)
    chk(f'link test {smp} C5 regret of the law-ranked delay', float(reg.mean()), q['reg'])
    chk(f'link test {smp} C5 regret of the best fixed delay', float(bestfix), q['fix'])
    chk(f'link test {smp} share of sets with zero regret', float((reg < 1e-9).mean()), q['z'], 6e-3)
    chk(f'link test {smp} share of sets with regret <= 0.10', float((reg <= 0.10).mean()), q['lo10'], 6e-3)
    chk(f'link test {smp} sets with regret >= 0.5', int((reg >= 0.5).sum()), q['big'], 0)
    if q['gap'] is not None:
        chk(f'link test {smp} best fixed minus law regret', float(bestfix - reg.mean()), q['gap'])
    chk(f'link test {smp} verdicts as in summary (C1-C6 met count)', sum(v == 'MET' for v in summ[smp]['verdict'].values()), 5 if smp == 'fresh' else 6, 0)
rows.append(('link test C6 class agreement (fresh 0.766, original 0.814)', 'taken from audit5_summary.json (needs the Simulator A classifier)', 'Table 7', 'NOT RECOMPUTED'))

out = pd.DataFrame(rows, columns=['quantity', 'recomputed', 'paper', 'status'])
fmt = lambda x: f'{x:.4f}' if isinstance(x, float) else str(x)
print(out.to_string(index=False, formatters={'recomputed': fmt, 'paper': fmt}))
os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
out.to_csv(os.path.join(ROOT, 'results', 'paper_number_check.csv'), index=False)
bad = int((out.status == 'FAIL').sum())
print(f"\n{int((out.status == 'PASS').sum())} PASS, {bad} FAIL, {int(out.status.isin(['NOT CHECKABLE', 'NOT RECOMPUTED']).sum())} not checkable")
sys.exit(1 if bad else 0)
