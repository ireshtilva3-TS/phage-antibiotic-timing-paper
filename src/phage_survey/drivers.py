"""Simulator A drivers: the survey of randomly sampled parameter sets (Results 3-8).

This is the "M3 drivers" cell of the original Colab notebooks. The numerical
content (seeds, delays, replicate counts, classification rules) is unchanged.
Three edits were made for use outside Colab, none of which touches a number:

* the cache folder is taken from the environment variable ``PHAGE_CACHE``
  (default ``./phage_cache``), instead of Google Drive;
* ``SMOKE`` can be switched on with the environment variable ``PHAGE_SMOKE=1``
  (2 replicates, t_max 3 h, 6 sets: a wiring test, not a result);
* the Colab ``drive.mount`` call was removed.

Each function writes its CSV to the current working directory, as before; the
scripts in ``scripts/`` change to a results folder first.
"""
import numpy as np, pandas as pd, os, time, datetime
from scipy.stats import spearmanr
from .engine import *            # noqa: F401,F403  (sim, sample_params, classify, ...)
from .engine import _free_rhs    # noqa: F401

SMOKE = os.environ.get('PHAGE_SMOKE', '0') == '1'
try: display
except NameError: display = print
CACHE = os.environ.get('PHAGE_CACHE', './phage_cache')
os.makedirs(CACHE, exist_ok=True)
_R = lambda R: 2 if SMOKE else R                                   # SMOKE: 2 replicates, t_max 3 h, 6 sets
_T = lambda d: 3.0 if SMOKE else d + 120.0
_S = lambda P: {k: v[:6] for k, v in P.items()} if SMOKE else P
def prereg(name, text="WRITE YOUR OWN PREDICTIONS HERE BEFORE RUNNING."):
    open(f'preregistered_{name}.txt', 'w').write(f"{datetime.datetime.now()}\n{text}\n"); print(text)

# ---------- shared sample sets (seeds locked) ----------
P1 = sample_params(150, seed=2026); P2 = sample_params(200, seed=77)
Pq = {k: np.concatenate([P1[k], P2[k]]) for k in P1}                # 350 sets
def mid_sets(P):                                                   # intermediate exposure: 3.6 < hours_above_MIC <= 15
    ix = np.where((hours_above_MIC(P) > 3.6) & (hours_above_MIC(P) <= 15))[0]
    return {k: v[ix] for k, v in P.items()}
Pz = mid_sets(Pq)                                                  # original 136 sets
Pf = sample_params(350, seed=31415); Pzf = mid_sets(Pf)            # fresh independent sample (128 intermediate)
def zones(P): return pd.cut(hours_above_MIC(P), [-0.1, 3.6, 15, 1e9], labels=['<3.6 h', '3.6-15 h', '>15 h'])
DEL5 = [0, 2, 5, 10, 20]

def grid(P, delays, seed, R=16, keys=('P',), **kw):
    """sim over delays (t_max=d+120). seed: d->int. Returns {key: array(sets, delays)}."""
    outs = [sim(_S(P), float(d), R=_R(R), t_max=_T(d), seed=seed(d), **kw) for d in delays]
    return {k: np.column_stack([o[k] for o in outs]) for k in keys}
DET = ('P', 'fail_B', 'fail_BAR', 'fail_BVR', 'fail_BAVR')

# ================= R3: global sweep (350 sets) =================
def load_Pall():                                                   # RESTORE: Pall.csv cache else rerun (R=16, seeds 1000+d / 2000+d)
    if SMOKE: return np.random.default_rng(0).choice([0., .25, .5, .75, 1.], (350, 5))
    if os.path.exists('Pall.csv'): return pd.read_csv('Pall.csv').values
    Pm = grid(P1, DEL5, lambda d: 1000 + d)['P']; Pm2 = grid(P2, DEL5, lambda d: 2000 + d)['P']
    Pall = np.vstack([Pm, Pm2]); pd.DataFrame(Pall, columns=[f'P_{d}h' for d in DEL5]).to_csv('Pall.csv', index=False); return Pall
def R3_global():
    prereg('global', "H1 waiting helps (>=0.5) in 10-40% of space; H2 intermediate effective kill + short time above MIC; H3 always-clears = strong kill + long exposure; H4 real upper edge <10%")
    fixed = {k: np.full(4, v) for k, v in dict(kmax=10., A=3., half_life=6., sigma=2., phi=1e-9, burst=50., latent=.5, decay=.1, mu=1e-7, gamma=3e-6, V0=1e7).items()}
    for d in [0, 3]: print('VALIDATION', d, sim(fixed, float(d), R=_R(16), t_max=_T(d), seed=5 + d)['P'].mean(), '(expect ~0.55 at 0 h, 1.00 at 3 h)')
    Pall = load_Pall(); cs, us = classify(Pall)
    print(pd.Series(cs).value_counts(normalize=True).round(2).to_string(), '\nupper edge', us.mean().round(2))
    c1, u1 = classify(Pall[:150]); c2, u2 = classify(Pall[150:])
    print(pd.DataFrame({'run1': pd.Series(c1).value_counts(normalize=True), 'run2': pd.Series(c2).value_counts(normalize=True)}).reindex(CATS).fillna(0).round(2))
    rng = np.random.default_rng(0); n = len(Pall); bt = {c: [] for c in CATS}; bu = []
    for _ in range(1000):
        cc, uu = classify(Pall[rng.integers(0, n, n)])
        for c in CATS: bt[c].append((cc == c).mean())
        bu.append(uu.mean())
    for c in CATS: print(f"  {c:16s} {np.mean(bt[c]):.2f} [{np.percentile(bt[c], 2.5):.2f}, {np.percentile(bt[c], 97.5):.2f}]")
    print(f"  real upper edge  {np.mean(bu):.2f} [{np.percentile(bu, 2.5):.2f}, {np.percentile(bu, 97.5):.2f}]")
    for thr in [.3, .4, .5, .6, .7]:
        cc, uu = classify(Pall, thr); print(f"thr={thr}: waiting helps {(cc == 'waiting helps').mean():.2f} upper edge {uu.mean():.2f}")
    df = pd.DataFrame(Pq); df['hours_above_MIC'] = hours_above_MIC(Pq); df['category'] = cs; df['zone'] = zones(Pq)
    for j, d in enumerate(DEL5): df[f'P_{d}h'] = Pall[:, j]
    df['eff_kill'] = df.kmax * df.A**2 / (df.A**2 + 1); df['phage_r0'] = (df.burst - 1) * df.phi * 1e6 - df.decay
    print(pd.crosstab(df.zone, df.category, normalize='index').reindex(columns=CATS).round(2))
    print('zone table run2 only (out-of-sample cutoffs):'); r2 = df.iloc[150:]; print(pd.crosstab(r2.zone, r2.category, normalize='index').reindex(columns=CATS).round(2))
    df['benefit'] = Pall[:, 1:].max(1) - Pall[:, 0]
    cols = ['kmax', 'A', 'half_life', 'sigma', 'phi', 'burst', 'latent', 'decay', 'mu', 'gamma', 'V0', 'eff_kill', 'hours_above_MIC', 'phage_r0']
    print(pd.Series({c: spearmanr(df[c], df.benefit)[0] for c in cols}).sort_values(key=abs, ascending=False).round(2).to_string())
    try:
        from sklearn.tree import DecisionTreeClassifier, export_text
        X = df[cols].copy()
        for c in ['phi', 'decay', 'mu', 'gamma', 'V0', 'half_life', 'kmax', 'A']: X[c] = np.log10(X[c])
        print(export_text(DecisionTreeClassifier(max_depth=3, min_samples_leaf=8, random_state=0).fit(X, df.category), feature_names=list(X.columns)))
    except Exception as e: print('tree skipped', e)
    df.to_csv('global_sweep_combined.csv', index=False); return df
def R3b_det_vs_stoch():                                            # deterministic (latent+decay+1-cell floor) vs stochastic; agreement 84% (54% where 0.1<P<0.9)
    Pall = load_Pall(); n = len(Pall) if not SMOKE else 6; Pdet = np.zeros((n, 5))
    for i in range(n):
        q = {k: float(v[i]) for k, v in Pq.items()}
        for j, d in enumerate(DEL5): Pdet[i, j] = det_cleared(q, float(d), d + (3.0 if SMOKE else 120.0))
    pd.DataFrame(Pdet, columns=[f'det_{d}h' for d in DEL5]).to_csv('Pdet.csv', index=False)
    Pa = Pall[:n]; sb = (Pa >= .5).astype(float); inter = (Pa > .1) & (Pa < .9)
    print('cell agreement', (Pdet == sb).mean().round(2), '| intermediate cells', inter.mean().round(2), 'agreement there', (Pdet == sb)[inter].mean().round(2) if inter.any() else None)
    cd, ud = classify(Pdet); cs, us = classify(Pa)
    print(pd.DataFrame({'det': pd.Series(cd).value_counts(normalize=True), 'stoch': pd.Series(cs).value_counts(normalize=True)}).reindex(CATS).fillna(0).round(2))
    print('upper edge det', ud.mean().round(2), 'stoch', us.mean().round(2), '| category agreement', (cd == cs).mean().round(2)); return Pdet
def R3c_replication():                                             # 10 sets/class re-measured at R=100 (seed 7000+d)
    Pall = load_Pall(); cs, _ = classify(Pall); rng = np.random.default_rng(5); idx = {}
    for c in ['waiting hurts', 'mixed / partial', 'waiting helps']:
        pool = np.where(cs == c)[0]; idx[c] = rng.choice(pool, size=min(10, len(pool)), replace=False)
    sel = np.concatenate(list(idx.values())); Psub = {k: v[sel] for k, v in Pq.items()}
    Pn = grid(Psub, DEL5, lambda d: 7000 + d, R=100)['P']; sel = sel[:len(Pn)]; cn, _ = classify(Pn); co = cs[sel]
    display(pd.crosstab(pd.Series(co, name='original'), pd.Series(cn, name='re-measured')))
    for c in idx: print(c, 'retained', np.mean(cn[co == c] == c).round(2))
    print('mean |dP|', np.abs(Pn - Pall[sel]).mean().round(3)); return Pn

# ================= R4: founders / knockouts / route share / structure =================
def _sel_hurt_help():
    cs, _ = classify(load_Pall()); rng = np.random.default_rng(11)
    sel = {c: rng.choice(np.where(cs == c)[0], size=min(20, int((cs == c).sum())), replace=False) for c in ['waiting hurts', 'waiting helps']}
    ix = np.concatenate(list(sel.values())); lab = np.concatenate([[c] * len(sel[c]) for c in sel])
    return sel, {k: v[ix] for k, v in Pq.items()}, lab
def R4_founders():                                                 # BA0=BV0=f in [0,1,10,100]; delays 0/5/20; R=32; seed 9000+d+f
    prereg('founder_test'); sel, Psub, lab = _sel_hurt_help(); rows = []
    for f in [0, 1, 10, 100]:
        for d in [0, 5, 20]:
            o = sim(_S(Psub), float(d), R=_R(32), t_max=_T(d), seed=9000 + d + f, BA0=f, BV0=f, detail=True)
            for c in sel:
                m = (lab == c)[:len(o['P'])]; rows.append(dict(founders=f, set_class=c, delay_h=d, P_clear=o['P'][m].mean(), **{k: o[k][m].mean() for k in DET[1:]}))
    tab = pd.DataFrame(rows); tab.to_csv('founder_test.csv', index=False); display(tab); return tab
def R4_knockouts():                                                # R=32, seed 12000+d
    prereg('knockouts'); sel, Psub, lab = _sel_hurt_help(); rows = []
    conds = {'baseline': {}, 'BV0=0': dict(BV0=0), 'BA0=0': dict(BA0=0), 'block both ->BAV': dict(block_BA=True, block_BV=True), 'block BA->BAV': dict(block_BA=True)}
    for name, kw in conds.items():
        for d in [0, 5, 20]:
            o = sim(_S(Psub), float(d), R=_R(32), t_max=_T(d), seed=12000 + d, detail=True, **kw)
            for c in sel:
                m = (lab == c)[:len(o['P'])]; rows.append(dict(condition=name, set_class=c, delay_h=d, P_clear=o['P'][m].mean(), fail_BVR=o['fail_BVR'][m].mean(),
                                                               fail_BAVR=o['fail_BAVR'][m].mean(), fail_other=(o['fail_B'] + o['fail_BAR'])[m].mean()))
    tab = pd.DataFrame(rows); tab.to_csv('knockouts.csv', index=False); display(tab); return tab
def R4_route_share():                                              # all 350 sets, R=16, seed 13000+d; + zone-wise knockout effects (cell 63)
    prereg('route_share'); conds = {'baseline': {}, 'no BV founders': dict(BV0=0), 'block BA->BAV': dict(block_BA=True)}; res = {}
    for name, kw in conds.items(): res[name] = grid(Pq, [0, 5, 20], lambda d: 13000 + d, keys=DET, detail=True, **kw)
    base = res['baseline']; np.save('route_share_baseline.npy', base['P'])
    for j, d in enumerate([0, 5, 20]):
        tot = (1 - base['P'][:, j]).sum()
        if tot: print(f"delay {d}: BVR {base['fail_BVR'][:, j].sum() / tot:.2f} BAVR {base['fail_BAVR'][:, j].sum() / tot:.2f}")
    n = len(base['P']); zn = zones(_S(Pq)); late = base['P'][:, 2] < .5; early = base['P'][:, 0] < .5
    rl = late & (res['no BV founders']['P'][:, 2] >= .5); re_ = early & (res['block BA->BAV']['P'][:, 0] >= .5)
    rows = []
    for z in list(zn.categories) + ['ALL']:
        m = np.ones(n, bool) if z == 'ALL' else np.asarray(zn == z)
        rows.append(dict(zone=z, n=int(m.sum()), late_fail=int((late & m).sum()), rescued_noBV=int((rl & m).sum()), early_fail=int((early & m).sum()), rescued_blockBA=int((re_ & m).sum())))
    display(pd.DataFrame(rows).set_index('zone'))
    dBV = res['no BV founders']['P'] - base['P']; dBA = res['block BA->BAV']['P'] - base['P']; rows = []
    for z in list(zn.categories) + ['ALL']:
        m = np.ones(n, bool) if z == 'ALL' else np.asarray(zn == z)
        if m.sum() > 1: rows.append({'zone': z, 'n': int(m.sum()), 'noBV dP@5h': boot(dBV[m, 1], 1000, 0, sign='+'), 'noBV dP@20h': boot(dBV[m, 2], 1000, 0, sign='+'),
                                     'blockBA dP@0h': boot(dBA[m, 0], 1000, 0, sign='+'), 'blockBA dP@5h': boot(dBA[m, 1], 1000, 0, sign='+')})
    display(pd.DataFrame(rows).set_index('zone')); return res
def R4_structure():                                                # 60 sets from 3.6-15 h zone via default_rng(21); R=24; seed 14000+d
    prereg('structure_test'); pool = np.where((hours_above_MIC(Pq) > 3.6) & (hours_above_MIC(Pq) <= 15))[0]
    ix = np.random.default_rng(21).choice(pool, size=60, replace=False); Ps = {k: v[ix] for k, v in Pq.items()}
    variants = {'baseline': {}, 'B_AR MIC 8x': dict(mic_fold_ar=8.0), 'B_AVR fully drug-resistant': dict(w=0.0), 'both: B_AR 8x, B_AVR like B_AR': dict(mic_fold_ar=8.0, w=0.0)}
    rows = []
    for name, kw in variants.items():
        g = grid(Ps, [0, 5, 20], lambda d: 14000 + d, R=24, keys=('P', 'fail_BVR', 'fail_BAVR'), detail=True, **kw); Pn = g['P']; ben = np.maximum(Pn[:, 1], Pn[:, 2]) - Pn[:, 0]
        rows.append(dict(variant=name, P_0h=Pn[:, 0].mean(), P_5h=Pn[:, 1].mean(), P_20h=Pn[:, 2].mean(), mean_benefit=ben.mean(), share_helps=(ben >= .3).mean(),
                         fail_BVR_0h=g['fail_BVR'][:, 0].mean(), fail_BAVR_0h=g['fail_BAVR'][:, 0].mean(), fail_BVR_20h=g['fail_BVR'][:, 2].mean(), fail_BAVR_20h=g['fail_BAVR'][:, 2].mean()))
    tab = pd.DataFrame(rows).set_index('variant'); tab.to_csv('structure_test.csv'); display(tab.round(2)); return tab

# ================= R5: w / MIC-fold / decision grid =================
def R5_w_sweep():                                                  # 350 sets, mic_fold 8, w in [1,.5,0], delays 0/5/20, seed 15000+d
    prereg('w_sweep'); ws = [1.0, 0.5, 0.0]; res = {}
    for w in ws: g = grid(Pq, [0, 5, 20], lambda d: 15000 + d, keys=('P', 'fail_BAVR'), detail=True, w=w, mic_fold_ar=8.0); res[w] = (g['P'], g['fail_BAVR'])
    pd.DataFrame({f'P{d}_w{w}': res[w][0][:, j] for w in ws for j, d in enumerate([0, 5, 20])}).to_csv('w_sweep.csv', index=False)
    order = ['never clears', 'early best', 'middle best', 'late best', 'always clears', 'no clear best']
    display(pd.DataFrame({f'w={w}': pd.Series(best_timing(res[w][0])).value_counts(normalize=True) for w in ws}).reindex(order).fillna(0).round(2))
    display(pd.DataFrame({f'w={w}': dict(P_0h=res[w][0][:, 0].mean(), P_5h=res[w][0][:, 1].mean(), P_20h=res[w][0][:, 2].mean(), BAVR_fail_0h=res[w][1][:, 0].mean(), BAVR_fail_20h=res[w][1][:, 2].mean()) for w in ws}).T.round(2))
    zn = zones(_S(Pq))
    for w in [1.0, 0.0]: display(pd.crosstab(pd.Series(zn, name='zone'), pd.Series(best_timing(res[w][0]), name='best'), normalize='index').reindex(columns=order).fillna(0).round(2))
    return res
def R5_fine_w():                                                   # 136 mid sets, ws below, seed 16000+d (mic 8)
    prereg('fine_w', "mine: late-dosing success drops sharply between w=0.3 and w=0"); rows = []
    for w in [1.0, .7, .5, .3, .15, 0.0]:
        g = grid(Pz, [0, 5, 20], lambda d: 16000 + d, keys=('P', 'fail_BAVR'), detail=True, w=w, mic_fold_ar=8.0); Pm = g['P']; cat = best_timing(Pm)
        rows.append(dict(w=w, P_0h=Pm[:, 0].mean(), P_5h=Pm[:, 1].mean(), P_20h=Pm[:, 2].mean(), BAVR_fail_20h=g['fail_BAVR'][:, 2].mean(), late_best=(cat == 'late best').mean(),
                         middle_best=(cat == 'middle best').mean(), early_best=(cat == 'early best').mean(), never=(cat == 'never clears').mean()))
    tab = pd.DataFrame(rows).set_index('w'); tab.to_csv('fine_w_partial.csv'); display(tab.round(2)); return tab
def R5_robust(PART=1):                                             # PART 1: mic 8 x w[1,.3,.15,0]; PART 2: mic[4,16] x w[1,.15,0]; seed 17000+101*PART+7k+d
    prereg(f'robust_part{PART}'); combos = [(8.0, w) for w in [1.0, .3, .15, 0.0]] if PART == 1 else [(m, w) for m in [4.0, 16.0] for w in [1.0, .15, 0.0]]; rows = []
    for k, (mic, w) in enumerate(combos):
        g = grid(Pz, [0, 5, 20], lambda d: 17000 + 101 * PART + 7 * k + d, keys=('P', 'fail_BAVR'), detail=True, w=w, mic_fold_ar=mic); Pm = g['P']; cat = best_timing(Pm)
        rows.append({'MIC_fold': mic, 'w': w, 'P_0h': boot_ci(Pm[:, 0]), 'P_5h': boot_ci(Pm[:, 1]), 'P_20h': boot_ci(Pm[:, 2]), 'P5_minus_P20': boot_ci(Pm[:, 1] - Pm[:, 2]),
                     'BAVR_fail_20h': round(float(g['fail_BAVR'][:, 2].mean()), 2), 'late_best': round(float((cat == 'late best').mean()), 2), 'middle_best': round(float((cat == 'middle best').mean()), 2)})
    tab = pd.DataFrame(rows).set_index(['MIC_fold', 'w']); tab.to_csv(f'robust_part{PART}.csv'); display(tab); return tab

MIC_ALL = [2.0, 4.0, 8.0, 16.0, 32.0]; W_ALL = [1.0, 0.3, 0.0]; DELAYS3 = [0, 5, 20]
def cell(Pset, fn, d, w, mic, seed, scale=1):
    """npz-cached, resumable sim cell (file in CACHE). Returns P per set. phi scaled by `scale`."""
    path = f"{CACHE}/{'smoke_' if SMOKE else ''}{fn}.npz"
    if os.path.exists(path): return np.load(path)['P']
    Ps = dict(_S(Pset)); Ps['phi'] = Ps['phi'] * scale; t0 = time.time()
    o = sim(Ps, float(d), R=_R(16), t_max=_T(d), seed=seed, w=w, mic_fold_ar=mic, detail=True)
    np.savez(path, P=o['P'], f=o['fail_BAVR']); print(f"{fn} done ({time.time() - t0:.0f} s)", flush=True); return o['P']
def gseed(base, mic, w, d): return base + 1000 * MIC_ALL.index(mic) + 100 * W_ALL.index(w) + d
def gname(tag, mic, w, d): return f"{tag}mic{mic}_w{w}_d{d}"
def R5_decision_grid():                                            # 5 MIC folds x 3 w x delays 0/5/20 on 136 sets, seed 18000+1000*mi+100*wi+d; resumable (45 cells)
    prereg('grid'); rows = []
    for mic in MIC_ALL:
        for w in W_ALL:
            Pm = np.column_stack([cell(Pz, gname('', mic, w, d), d, w, mic, gseed(18000, mic, w, d)) for d in DELAYS3])
            rows.append({'MIC_fold': mic, 'w': w, 'P_0h': boot_ci(Pm[:, 0]), 'P_5h': boot_ci(Pm[:, 1]), 'P_20h': boot_ci(Pm[:, 2]),
                         'benefit max(P5,P20)-P0 [BIASED metric]': boot_ci(np.maximum(Pm[:, 1], Pm[:, 2]) - Pm[:, 0]), 'P5_minus_P20': boot_ci(Pm[:, 1] - Pm[:, 2])})
    tab = pd.DataFrame(rows).set_index(['MIC_fold', 'w']); tab.to_csv('decision_grid_table.csv'); display(tab); return tab
def R5_contrasts_regret():                                         # paired contrasts (ci: B=2000 seed 1) + regret, from cached grid
    rows = []; mean_P = {}
    for mic in MIC_ALL:
        for w in W_ALL:
            P0, P5, P20 = (cell(Pz, gname('', mic, w, d), d, w, mic, gseed(18000, mic, w, d)) for d in DELAYS3); mean_P[(mic, w)] = (P0.mean(), P5.mean(), P20.mean())
            rows.append({'MIC_fold': mic, 'w': w, 'P5-P0': ci(P5 - P0), 'P20-P0': ci(P20 - P0), 'P5-P20': ci(P5 - P20)})
    tab = pd.DataFrame(rows).set_index(['MIC_fold', 'w']); tab.to_csv('paired_contrasts.csv'); display(tab)
    reg = {d: [max(v) - v[i] for v in mean_P.values()] for i, d in enumerate(DELAYS3)}
    print('worst regret', {f'{d} h': round(max(v), 2) for d, v in reg.items()}, '| mean regret', {f'{d} h': round(float(np.mean(v)), 2) for d, v in reg.items()})
    display(pd.DataFrame({f'{d} h': [max(max(mean_P[(m, w)]) - mean_P[(m, w)][i] for w in W_ALL) for m in MIC_ALL] for i, d in enumerate(DELAYS3)}, index=MIC_ALL).round(2)); return tab

# ================= R6: robustness / phi / control time / rule / proxy =================
def R6_robust():                                                   # Part A fresh sample (base 40000, tag fresh_), Part B delays [0,2,5,8,12,20,40] @ MIC16 (retracts "5 h robust": best delay 8 h at 16x MIC)
    prereg('robustness'); rows = []
    for mic, w in [(4.0, 1.0), (4.0, 0.0), (16.0, 1.0), (16.0, 0.0)]:
        for lab, Pset, tag, base in [('original 136', Pz, '', 18000), ('fresh', Pzf, 'fresh_', 40000)]:
            P0, P5, P20 = (cell(Pset, gname(tag, mic, w, d), d, w, mic, gseed(base, mic, w, d)) for d in DELAYS3)
            rows.append({'MIC_fold': mic, 'w': w, 'sample': lab, 'n_sets': len(P0), 'P5-P0': ci(P5 - P0), 'P20-P0': ci(P20 - P0), 'P5-P20': ci(P5 - P20)})
    tA = pd.DataFrame(rows).set_index(['MIC_fold', 'w', 'sample']); display(tA); tA.to_csv('robust_partA.csv')
    DELS = [0, 2, 5, 8, 12, 20, 40]; rB = []
    for w in [1.0, 0.0]:
        M_ = np.array([cell(Pz, gname('', 16.0, w, d), d, w, 16.0, gseed(18000, 16.0, w, d)) for d in DELS]); mn = M_.mean(1)
        rB.append(dict(w=w, **{f'P_{d}h': round(float(m), 2) for d, m in zip(DELS, mn)}, best_delay_h=DELS[int(mn.argmax())], regret_of_5h=round(float(mn.max() - mn[DELS.index(5)]), 3)))
    tB = pd.DataFrame(rB).set_index('w'); display(tB); tB.to_csv('robust_partB.csv'); return tA, tB
PHI_SCALES = [1, 10, 100]; PHI_W = [1.0, 0.0]; PHI_DELS = [0, 1, 2, 4, 8, 20]
def phi_cell(scale, w, d):                                         # scale 1 reuses decision-grid cache (mic 16)
    if scale == 1: return cell(Pz, gname('', 16.0, w, d), d, w, 16.0, gseed(18000, 16.0, w, d))
    return cell(Pz, gname(f'phi{scale}_', 16.0, w, d), d, w, 16.0, 50000 + 1000 * PHI_SCALES.index(scale) + 100 * PHI_W.index(w) + d, scale=scale)
def R6_phi_test():                                                 # best delay 8 h (x1), 4 h (x10), 0 h (x100) at w=1; late harm at w=0 is phi-independent
    prereg('phi_test'); rows = []
    for s in PHI_SCALES:
        for w in PHI_W:
            mn = np.array([phi_cell(s, w, d) for d in PHI_DELS]).mean(1)
            rows.append(dict(phi_scale=s, w=w, **{f'P_{d}h': round(float(m), 2) for d, m in zip(PHI_DELS, mn)}, best_delay_h=PHI_DELS[int(mn.argmax())]))
    tab = pd.DataFrame(rows).set_index(['phi_scale', 'w']); tab.to_csv('phi_test.csv'); display(tab); return tab
def R6_control_bins():                                             # sets grouped by antibiotic-free control time t_c; bin edges below
    Tk = {s: np.array([control_time({k: v[i] for k, v in _S(Pz).items()}, s) for i in range(len(next(iter(_S(Pz).values()))))]) for s in PHI_SCALES}
    print('median t_c', {s: round(float(np.median(Tk[s])), 1) for s in PHI_SCALES}); T_all = np.concatenate([Tk[s] for s in PHI_SCALES])
    edges = [-1.0, .5, 2.0, 4.0, 6.0, 10.0, 1e9]; labels = ['<=0.5 h', '0.5-2 h', '2-4 h', '4-6 h', '6-10 h', '>10 h']; bid = np.digitize(T_all, edges[1:-1])
    for w in PHI_W:
        Pm = np.concatenate([np.array([phi_cell(s, w, d) for d in PHI_DELS]).T for s in PHI_SCALES], axis=0); rows = []
        for b in range(6):
            m = bid == b
            if m.sum() < 5: continue
            mn = Pm[m].mean(0); rows.append(dict(control_time_bin=labels[b], n=int(m.sum()), median_tc=round(float(np.median(T_all[m])), 2), **{f'P_{d}h': round(float(x), 2) for d, x in zip(PHI_DELS, mn)}, best_delay_h=PHI_DELS[int(mn.argmax())]))
        t = pd.DataFrame(rows).set_index('control_time_bin'); print('w =', w); display(t); t.to_csv(f'control_bins_w{w}.csv')
SCALES2 = [3, 30]; W2 = [1.0, 0.0]; DELS2 = [0, 1, 2, 4, 6, 8, 12, 20]
# MIC fold of the drug-resistant type in the rule test (Table 2) and the audits built on it. The original notebook cell called
# simulate_batch_w without mic_fold_ar, whose default was 16; the packaged driver first used 8 by mistake (found on re-running:
# the archived 0.38 / 0.30 at 0 h are reproduced at 16, not at 8). The manuscript was corrected accordingly.
MIC_RULE = float(os.environ.get('PHAGE_MIC_RULE', '16'))
def R6_rule_test():                                                # RULE: antibiotic at tested delay nearest to t_c. Fresh sample 31415 (128 sets), phi x3, x30, MIC fold 16 (the default of the original notebook's simulate_batch_w). Result: rule - best fixed +0.08 [0.05,0.11] pooled
    prereg('rule_test', "RULE (fixed before running): give the antibiotic at the tested delay nearest to the antibiotic-free phage control time t_c."); Pzz = _S(Pzf); n = len(Pzz['kmax'])
    Tc = {s: np.array([control_time({k: v[i] for k, v in Pzz.items()}, s) for i in range(n)]) for s in SCALES2}; print('median t_c', {s: round(float(np.median(Tc[s])), 1) for s in SCALES2})
    darr = np.array(DELS2, float); rows = []
    for w in W2:
        pr, pf = [], {d: [] for d in DELS2}
        for si, s in enumerate(SCALES2):
            Pmat = np.array([cell(Pzf, f'rule_mic{int(MIC_RULE)}_phi{s}_w{w}_d{d}', d, w, MIC_RULE, 60000 + 1000 * si + 100 * W2.index(w) + d, scale=s) for d in DELS2]).T
            pick = np.abs(darr[None, :] - Tc[s][:, None]).argmin(1); rP = Pmat[np.arange(n), pick]; fm = Pmat.mean(0); bf = int(fm.argmax())
            rows.append({'phi_scale': s, 'w': w, 'rule': round(float(rP.mean()), 2), 'fixed 0 h': round(float(fm[0]), 2), 'fixed 8 h': round(float(fm[DELS2.index(8)]), 2),
                         f'best fixed ({DELS2[bf]} h)': round(float(fm[bf]), 2), 'rule-best fixed': ci(rP - Pmat[:, bf]), 'rule-fixed 0': ci(rP - Pmat[:, 0]), 'rule-fixed 8': ci(rP - Pmat[:, DELS2.index(8)])})
            pr.append(rP); [pf[d].append(Pmat[:, j]) for j, d in enumerate(DELS2)]
        a = np.concatenate(pr); fx = {d: np.concatenate(v) for d, v in pf.items()}; bd = max(fx, key=lambda d: fx[d].mean())
        rows.append({'phi_scale': 'pooled', 'w': w, 'rule': round(float(a.mean()), 2), 'fixed 0 h': round(float(fx[0].mean()), 2), 'fixed 8 h': round(float(fx[8].mean()), 2),
                     f'best fixed ({bd} h)': round(float(fx[bd].mean()), 2), 'rule-best fixed': ci(a - fx[bd]), 'rule-fixed 0': ci(a - fx[0]), 'rule-fixed 8': ci(a - fx[8])})
    tab = pd.DataFrame(rows).set_index(['phi_scale', 'w']); tab.to_csv('rule_test.csv'); display(tab); return tab
def R6_proxy_check():                                              # peak-load proxy: first peak of total bacteria vs t_c. Spearman 0.97, median -0.10 h
    rows = []
    for s in PHI_SCALES:
        for i in range(len(next(iter(_S(Pz).values())))):
            tc, tp = antibiotic_free({k: v[i] for k, v in _S(Pz).items()}, s); rows.append(dict(scale=s, t_c=tc, t_peak=tp))
    df = pd.DataFrame(rows); r = spearmanr(df.t_c, df.t_peak); dd = df.t_peak - df.t_c
    print(f"Spearman {r.correlation:.2f}; median(peak-tc) {dd.median():+.2f} h; 10-90%: [{dd.quantile(.1):+.2f}, {dd.quantile(.9):+.2f}]"); display(df.groupby('scale').median().round(2)); df.to_csv('proxy_check.csv', index=False); return df

# ================= early deterministic work =================
def D_cost_collateral_heatmap():                                   # kmax=2.0, gamma=9e-6, t_max=72, 15x15; final N (log10) over cost_ar x collateral
    cr = np.linspace(.7, 1, 15); co = np.linspace(1, 5, 15); G = np.zeros((15, 15))
    for i, c in enumerate(co):
        for j, k in enumerate(cr): G[i, j] = run_ode(default_params(cost_ar=k, collateral_strength=c, kmax=2.0, gamma=9e-6), 0.0, 72)[1][-1]
    return np.log10(G + 1)
def D_phase_map():                                                 # gamma linspace(1e-7,9e-6,12) x collateral linspace(1,3,12); 0 chronic 1 relapsing 2 cleared
    gs = np.linspace(1e-7, 9e-6, 12); cs_ = np.linspace(1, 3, 12)
    return np.array([[classify_outcome(default_params(collateral_strength=c, gamma=g), 0.0) for c in cs_] for g in gs])
def D_timed(): [print(f"delay={d}h outcome={classify_outcome(default_params(collateral_strength=2.0, gamma=3e-6), d)}") for d in [0, 6, 12, 24, 36, 48, 72]]
def D_sensitivity_10pct():                                         # trough (t_max 100, no floor) vs phi/gamma +-10%
    for lab, o in [('baseline', {}), ('phi-10%', dict(phi=.9e-9)), ('phi+10%', dict(phi=1.1e-9)), ('gamma-10%', dict(gamma=2.7e-6)), ('gamma+10%', dict(gamma=3.3e-6))]:
        print(lab); [print(f"  delay={d}h trough={run_ode(default_params(**{**dict(collateral_strength=2.0, gamma=3e-6), **o}), d, 100)[1].min():.2e}") for d in [0, 6, 12, 18, 24, 36, 48]]
