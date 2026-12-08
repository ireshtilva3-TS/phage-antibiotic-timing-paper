# bench_and_scan.py -- post-hoc analysis script (NOT one of the pre-registered tests N29-N32).
# Usage (Python with numpy, pandas, scipy, numba; from the repository root or from phage-clearing-chain/code):
#     python phage-clearing-chain/code/bench_and_scan.py
# Writes timing_table.csv and baseline_meanstate.csv into ./bench_out.
# Part A: time to obtain one clearing probability with the parameter-only chain versus simulating wells, for one cell.
# Part B: clearing probability against antibiotic delay for one condition (off by default; takes hours at the reference step).
# Part C: the tail law applied to the single mean-field 4 h state (no spread) for every cell of the archived N30 table.
# Nothing in the archived cell files is changed; their definitions are loaded and the test runs are NOT executed.
import os, sys, time, shutil, numpy as np, pandas as pd

CFG = dict(
    CID=3,                      # condition to use (3 = the worked example in the paper)
    DELAY_A=4.00,               # Part A: delay (h)
    WELLS_TIME=20,              # Part A: wells simulated to measure time per well (then scaled)
    N_DRAWS=1000,               # Part A and B: log-normal draws used by the chain
    TAUS=(0.005, 0.00015625),   # Part A: coarse step and the paper's reference step
    SCAN_DELAYS=tuple(np.round(np.arange(3.90, 4.301, 0.05), 2)),   # Part B delays (h)
    SCAN_WELLS=300,             # Part B: simulated wells per delay
    SCAN_TAU=0.00015625,        # Part B: simulator step (the paper's reference step)
    DO_A=True, DO_B=False, DO_C=True,   # Part B (a fresh delay scan) takes hours and is not needed: Fig 2 comes from the archived N30 table
)
if 'CFG_OVERRIDE' in globals(): CFG.update(CFG_OVERRIDE)

here = os.getcwd()
code_dir = here if os.path.exists(os.path.join(here, 'cell6prep_sim5.py')) else os.path.join(here, 'phage-clearing-chain', 'code')
assert os.path.exists(os.path.join(code_dir, 'cell6prep_sim5.py')), 'run from the repository or from phage-clearing-chain/code'
data_csv = os.path.join(code_dir, '..', 'data', 'step45_predictions.csv')
out = os.path.join(here, 'bench_out'); os.makedirs(out, exist_ok=True)
shutil.copy(data_csv, os.path.join(out, 'step45_predictions.csv'))
g = {'__name__': '__main__', 'OUT': out, 'OUT6': out}
exec(compile(open(os.path.join(code_dir, 'cell6prep_sim5.py')).read(), 'cell6prep_sim5.py', 'exec'), g)
src = open(os.path.join(code_dir, 'step90n30_cell.py')).read()
cut = src.index('# ---------------- Q0 (i)')
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):        # silence the N30 banner; only the definitions are needed
    exec(compile(src[:cut], 'step90n30_cell_defs', 'exec'), g)
PANI, closure_at, prop_at, tail_M, integrate, env_sB = g['PANI'], g['closure_at'], g['prop_at'], g['tail_M'], g['integrate'], g['env_sB']
build_cell, sim5t, TSTAR, TT = g['build_cell'], g['sim5t'], g['TSTAR'], g['TT']
c = PANI.loc[CFG['CID']].to_dict()

def chain(d, n):
    """parameter-only chain: closure -> log-normal draws -> exact tail law. Returns p, SE of p (draw noise), seconds."""
    t0 = time.time()
    p, mC, CC, prop, mf_ok, psd_ok = closure_at(c, d); t_cl = time.time() - t0
    Cs = (CC + CC.T) / 2; Sl = np.log1p(Cs / np.outer(mC, mC)); Sl = (Sl + Sl.T) / 2; ml = np.log(mC) - 0.5 * np.diag(Sl)
    X = np.exp(np.random.default_rng(12345).multivariate_normal(ml, Sl, size=n, method='eigh'))
    t1 = time.time(); M, ok = tail_M(p, prop, TSTAR, X[:, 0], X[:, 1], X[:, 2]); t_tail = time.time() - t1
    pv = np.exp(-M[ok]); return float(pv.mean()), float(pv.std(ddof=1) / np.sqrt(len(pv))), t_cl, t_tail

def meanfield(d):
    """tail law applied to the single mean-field 4 h state (no spread)"""
    p, prop = prop_at(c, d)
    y0 = np.concatenate(([p['N0'], 0.0, 0.0, 0.0], np.zeros(4), [p['V0']])); tg, Y = integrate(p, 0.0, y0, TSTAR)
    y4 = Y[-1]; M, ok = tail_M(p, prop, TSTAR, np.array([y4[0]]), np.array([y4[4:8].sum()]), np.array([y4[8]]))
    return float(np.exp(-M[0])) if ok[0] else np.nan

def simulate(d, wells, tau, seed):
    t0 = time.time(); P, dl, kw = build_cell(c, d, wells, seed, 1.0, tau)
    o = sim5t(P, dl, t_max=TT, **dict(kw, rec_steps=[int(round(TSTAR / tau))]))
    cl = np.asarray(o['cleared']).ravel().astype(float)[:wells]; return float(cl.mean()), int(cl.sum()), time.time() - t0

def wilson(k, n, z=1.96):
    ph = k / n; den = 1 + z * z / n; ce = (ph + z * z / (2 * n)) / den; hw = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return ce - hw, ce + hw

# warm-up so that compilation time is not counted in any timing below
_ = chain(CFG['DELAY_A'], 5); _ = simulate(CFG['DELAY_A'], 2, 0.005, 1)
print('warm-up done', flush=True)

if CFG['DO_A']:
    d = CFG['DELAY_A']; n = CFG['N_DRAWS']; rows = []
    pC, seC, t_cl, t_tail = chain(d, n)
    rows.append(dict(method=f'parameter-only chain ({n} log-normal draws)', seconds_per_cell=t_cl + t_tail, p=pC, note=f'closure {t_cl:.1f} s + tails {t_tail:.1f} s; SE from draws {seC:.4f}'))
    for tau in CFG['TAUS']:
        w = CFG['WELLS_TIME']; ph, k, ts = simulate(d, w, tau, 9970000)
        rows.append(dict(method=f'simulator, tau={tau}, 700 wells (scaled from {w} wells)', seconds_per_cell=ts / w * 700, p=ph, note=f'{ts / w:.3f} s per well; SE of 700-well estimate about {np.sqrt(max(ph,0.01)*(1-max(ph,0.01))/700):.4f}'))
    A = pd.DataFrame(rows); pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 90)
    print('\n=== PART A: time to get one clearing probability (cid %d, delay %.2f h, 1 CPU core) ===' % (CFG['CID'], d)); print(A.to_string(index=False))
    A.to_csv(os.path.join(out, 'timing_table.csv'), index=False)
    # wells the simulator needs to match the chain's Monte-Carlo-free precision at p = pC (binomial SE = sqrt(p(1-p)/n) <= 0.005)
    print('wells needed for a simulated SE of 0.005 at p = %.3f: %d' % (pC, int(np.ceil(pC * (1 - pC) / 0.005 ** 2))))
    print('wells needed to see a clearing probability of 0.001 at all (about 3 cleared wells): 3000')

if CFG['DO_B']:
    rows = []; n = CFG['N_DRAWS']; W = CFG['SCAN_WELLS']
    for i, d in enumerate(CFG['SCAN_DELAYS']):
        t0 = time.time(); pC, seC, a, b = chain(d, n); pm = meanfield(d); ph, k, ts = simulate(d, W, CFG['SCAN_TAU'], 9970100 + i)
        lo, hi = wilson(k, W); rows.append(dict(delay_h=d, p_meanfield=pm, p_chain=pC, p_sim=ph, sim_lo=lo, sim_hi=hi, wells=W, sec_chain=a + b, sec_sim=ts))
        print(f'  delay {d:.2f} h: mean-field {pm:.4f}  chain {pC:.4f}  simulated {ph:.4f} [{lo:.3f},{hi:.3f}]   ({time.time() - t0:.0f} s)', flush=True)
    B = pd.DataFrame(rows); B.to_csv(os.path.join(out, 'delay_scan.csv'), index=False)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=200)
    ax.errorbar(B.delay_h, B.p_sim, yerr=[B.p_sim - B.sim_lo, B.sim_hi - B.p_sim], fmt='o', color='black', ms=4, capsize=2, lw=1, label=f'simulator ({W} wells, 95% interval)')
    ax.plot(B.delay_h, B.p_chain, '-s', color='#1a7fb8', ms=4, lw=1.6, label='parameter-only chain')
    ax.plot(B.delay_h, B.p_meanfield, '--^', color='#d95f02', ms=4, lw=1.3, label='tail law on the mean state only')
    ax.set_xlabel('antibiotic delay after phage (h)'); ax.set_ylabel('probability the well is cleared at 72 h')
    ax.set_ylim(-0.03, 1.03); ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False, fontsize=8, loc='best')
    ax.set_title(f'Condition {CFG["CID"]}: clearing against delay', fontsize=10, loc='left'); fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig_delay_scan.png')); print('saved', os.path.join(out, 'fig_delay_scan.png'))

if CFG.get('DO_C', True):
    # Part C: the tail law applied to the single mean-field 4 h state (no spread), for every cell of the archived N30 table.
    N30 = pd.read_csv(os.path.join(code_dir, '..', 'results', 'n30', 'step90n30_cells.csv'))
    rows = []
    for _, r in N30.iterrows():
        c = PANI.loc[int(r.cid)].to_dict(); globals()['c'] = c
        pm = meanfield(float(r.delay_h))
        rows.append(dict(cid=int(r.cid), delay_h=r.delay_h, p_meanstate=pm, p_chain=r.p_C_N29, ybar=r.ybar_72h, informative=bool(r.informative)))
        print(f'  cid {int(r.cid):2d} delay {r.delay_h:.2f}: mean-state {pm:.4f}  chain {r.p_C_N29:.4f}  simulated {r.ybar_72h:.4f}', flush=True)
    C = pd.DataFrame(rows); C['E_meanstate'] = C.ybar - C.p_meanstate; C['E_chain'] = C.ybar - C.p_chain
    Ci = C[C.informative]
    print('\n=== PART C: informative N30 cells (%d) ===' % len(Ci))
    print('mean |E| chain      : %.4f' % Ci.E_chain.abs().mean()); print('mean |E| mean-state : %.4f' % Ci.E_meanstate.abs().mean())
    print('max  |E| mean-state : %.4f' % Ci.E_meanstate.abs().max()); print('mean-state beats chain in %d of %d cells' % ((Ci.E_meanstate.abs() < Ci.E_chain.abs()).sum(), len(Ci)))
    C.to_csv(os.path.join(out, 'baseline_meanstate.csv'), index=False)
print('\nFiles are in', out, '(timing_table.csv and baseline_meanstate.csv; delay_scan.csv and fig_delay_scan.png only if DO_B is True).')
