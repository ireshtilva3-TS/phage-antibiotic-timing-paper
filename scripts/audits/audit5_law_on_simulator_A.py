"""Audit 5: does the extinction law, rebuilt for Simulator A's rate structure, predict Simulator A?

Criteria are fixed in CRITERIA below (and in docs/PREREG_law_on_simulator_A.md) before any Simulator A result
for this test was looked at.  Their SHA-256 is printed first.  Nothing here is fitted to Simulator A.

Environment variables:  AUDIT5_SMOKE=1 (8 sets, delays 0 and 5, wiring test only)   AUDIT5_OUT=<folder for caches/results>
Run time: on a free Colab runtime (2 cores) expect roughly 1 to 1.5 hours for both samples at 8 delays (the simulator is
the slow part, a few minutes per delay per 350 sets; the law takes about 10-15 min).  Caches make a re-run resume where it stopped.
"""
import os, sys, time, json, hashlib
import numpy as np, pandas as pd
from scipy.stats import binom

try:                                                              # package layout (repo) ...
    from phage_survey.engine import sim, sample_params, hours_above_MIC, classify
    from phage_survey.law_A import law_P
except ImportError:                                               # ... or all in one namespace (Colab cell)
    pass

SMOKE = os.environ.get('AUDIT5_SMOKE', '0') == '1'
OUT = os.environ.get('AUDIT5_OUT', './audit5_out') + ('_smoke' if SMOKE else ''); os.makedirs(OUT, exist_ok=True)   # smoke and full runs never share a cache
DELS = [0, 5] if SMOKE else [0, 1, 2, 4, 6, 8, 12, 20]
R = 16; MIC = 16.0; W = 1.0; KEYS = ['kmax', 'A', 'half_life', 'sigma', 'phi', 'burst', 'latent', 'decay', 'mu', 'gamma', 'V0']

CRITERIA = """## Criteria (computed over the set-by-delay cells of one sample; PRIMARY sample = fresh seed 31415, 350 sets)
* C1 calibration: mean |law - simulated| <= 0.10.
* C2 closeness: at least 80% of cells with |law - simulated| <= 0.15.
* C3 coverage: at least 80% of cells where the simulated count k of 16 lies inside the central 95% binomial
  interval for n = 16 and p = law (smallest k with cdf >= 0.025 to smallest k with cdf >= 0.975).
* C4 skill: Brier score of the law (against the 0/1 outcomes of the 16 replicates of each cell) at most half the
  Brier score of the per-delay pooled mean (the same constant p for every set at a given delay, taken in-sample).
* C5 guidance: over sets whose simulated P varies by at least 0.30 across delays, the mean regret of the delay the
  law ranks best (earliest delay among those within 0.001 of the law's maximum) is at most 0.05 and no larger than
  the mean regret of the best single fixed delay (regret = best simulated P across delays minus simulated P at the
  chosen delay).
* C6 class agreement: the five-way class of Simulator A's `classify` (never clears / waiting helps / mixed /
  waiting hurts / always clears), computed on the law's curve over the delays, equals that of the simulated
  curve for at least 75% of the sets.
* C7 (descriptive, no threshold): the same statistics in the intermediate zone (3.6 < hours above MIC <= 15 h),
  the ten sets with the largest mean |law - simulated|, the sampling-noise floor of C1 at R = 16, and C1 and C2 for
  the literal transfer of Simulator B's construction (no one-cell floor).
"""
CRIT_SHA = hashlib.sha256(CRITERIA.encode()).hexdigest()

def samples():
    P1 = sample_params(150, seed=2026); P2 = sample_params(200, seed=77)
    orig = {k: np.concatenate([P1[k], P2[k]]) for k in P1}
    fresh = sample_params(350, seed=31415)
    if SMOKE:
        orig = {k: v[:8] for k, v in orig.items()}; fresh = {k: v[:8] for k, v in fresh.items()}
    return {'fresh': (fresh, 72000), 'original': (orig, 71000)}

def run_sim(P, base, tag):
    S = len(P['kmax']); K = np.zeros((S, len(DELS)), int)
    for j, d in enumerate(DELS):
        f = f'{OUT}/sim_{tag}_d{d}.npy'
        if os.path.exists(f):
            a = np.load(f)
            if a.shape == (S,): K[:, j] = a; continue            # a cache of another size is ignored, not loaded
        t0 = time.time()
        o = sim(P, float(d), R=R, t_max=d + 120.0, tau=0.005, seed=base + d, mic_fold_ar=MIC, w=W)
        K[:, j] = o['cleared'].reshape(S, R).sum(1); np.save(f, K[:, j])
        print(f'  sim {tag} delay {d} h done in {time.time() - t0:.0f} s; mean P = {K[:, j].mean() / R:.3f}', flush=True)
    return K

_G = {}
def _law_row(i):
    P, floor = _G['P'], _G['floor']; q = {k: float(P[k][i]) for k in KEYS}
    return [law_P(q, d, mic_fold=MIC, w=W, floor=floor) for d in DELS]

def run_law(P, tag, floor):
    S = len(P['kmax']); f = f'{OUT}/law_{tag}_floor{int(floor)}.npy'
    if os.path.exists(f):
        a = np.load(f)
        if a.shape == (S, len(DELS)): return a
    t0 = time.time(); _G.update(P=P, floor=floor); law_P({k: float(P[k][0]) for k in KEYS}, 0)       # compile numba before forking
    try:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(max(1, min(2, os.cpu_count() or 1))) as pool:
            L = np.array(pool.map(_law_row, range(S), chunksize=5))
    except Exception as e:                                           # no fork (Windows/macOS spawn): sequential
        print('  (sequential law:', type(e).__name__, ')'); L = np.array([_law_row(i) for i in range(S)])
    print(f'  law {tag} floor={floor}: {S} sets x {len(DELS)} delays in {time.time() - t0:.0f} s', flush=True)
    np.save(f, L); return L

def brier(p, k):                                                  # p, k: (S, D); k of R replicates
    return float(np.mean((k * (p - 1) ** 2 + (R - k) * p ** 2) / R))

def evaluate(P, L, K, tag, Lnofl=None):
    S, D = L.shape; ps = K / R; err = np.abs(L - ps); res = {}
    lo = binom.ppf(0.025, R, np.clip(L, 0, 1)); hi = binom.ppf(0.975, R, np.clip(L, 0, 1))
    pbar = np.tile(K.sum(0) / (S * R), (S, 1))
    res['C1_mean_abs_err'] = float(err.mean()); res['C2_share_within_0.15'] = float((err <= 0.15).mean())
    res['C3_coverage'] = float(((K >= lo) & (K <= hi)).mean())
    bl, bb = brier(L, K), brier(pbar, K); res['C4_brier_law'] = bl; res['C4_brier_pooled'] = bb; res['C4_ratio'] = bl / bb
    vary = (ps.max(1) - ps.min(1)) >= 0.30; res['C5_n_sets'] = int(vary.sum())
    if vary.any():
        pick = np.array([int(np.argmax(L[i] >= L[i].max() - 1e-3)) for i in range(S)])
        reg_law = (ps.max(1) - ps[np.arange(S), pick])[vary].mean()
        reg_fixed = [(ps.max(1) - ps[:, j])[vary].mean() for j in range(D)]
        res['C5_regret_law'] = float(reg_law); res['C5_regret_best_fixed'] = float(min(reg_fixed)); res['C5_best_fixed_delay'] = DELS[int(np.argmin(reg_fixed))]
    cl, _ = classify(L); cs, _ = classify(ps); res['C6_class_agreement'] = float((cl == cs).mean())
    mid = (hours_above_MIC(P) > 3.6) & (hours_above_MIC(P) <= 15); res['C7_n_intermediate'] = int(mid.sum())
    if mid.any():
        res['C7_mid_mean_abs_err'] = float(err[mid].mean()); res['C7_mid_share_within_0.15'] = float((err[mid] <= 0.15).mean())
        res['C7_mid_coverage'] = float(((K >= lo) & (K <= hi))[mid].mean())
    rng = np.random.default_rng(0); kk = rng.binomial(R, np.clip(L, 0, 1)[None], size=(200,) + L.shape) / R
    res['C7_noise_floor_mean_abs_err'] = float(np.abs(kk - L[None]).mean())
    if Lnofl is not None:
        e2 = np.abs(Lnofl - ps); res['C7_literal_B_transfer_mean_abs_err'] = float(e2.mean()); res['C7_literal_B_transfer_share_within_0.15'] = float((e2 <= 0.15).mean())
    ok = dict(C1=res['C1_mean_abs_err'] <= 0.10, C2=res['C2_share_within_0.15'] >= 0.80, C3=res['C3_coverage'] >= 0.80, C4=res['C4_ratio'] <= 0.5,
              C5=bool(vary.any() and res['C5_regret_law'] <= 0.05 and res['C5_regret_law'] <= res['C5_regret_best_fixed']), C6=res['C6_class_agreement'] >= 0.75)
    res['verdict'] = {k: ('MET' if v else 'NOT MET') for k, v in ok.items()}; res['all_met'] = bool(all(ok.values()))
    worst = np.argsort(-err.mean(1))[:10]
    tab = pd.DataFrame({'set': worst, 'mean_abs_err': err.mean(1)[worst].round(3), 'hours_above_MIC': hours_above_MIC(P)[worst].round(1),
                        'phi': P['phi'][worst], 'V0': P['V0'][worst]})
    long = pd.DataFrame([dict(sample=tag, set=i, delay_h=DELS[j], law=L[i, j], k_of_16=int(K[i, j]), sim_P=ps[i, j]) for i in range(S) for j in range(D)])
    return res, tab, long

def main():
    print('criteria SHA-256:', CRIT_SHA, '| SMOKE =', SMOKE, '| delays', DELS, flush=True)
    S = samples(); allres = {}; longs = []
    for tag in ['fresh', 'original']:
        P, base = S[tag]; print(f'== sample {tag}: {len(P["kmax"])} sets ==', flush=True)
        L = run_law(P, tag, 1.0); Ln = run_law(P, tag, 0.0); K = run_sim(P, base, tag)
        res, tab, long = evaluate(P, L, K, tag, Ln); allres[tag] = res; longs.append(long)
        print(json.dumps(res, indent=1)); print('ten worst sets:'); print(tab.to_string(index=False), flush=True)
    pd.concat(longs).to_csv(f'{OUT}/audit5_cells.csv', index=False)
    json.dump(dict(criteria_sha256=CRIT_SHA, results=allres), open(f'{OUT}/audit5_summary.json', 'w'), indent=1)
    print('\nPRIMARY (fresh) all of C1-C6 met:', allres['fresh']['all_met'], '| original all met:', allres['original']['all_met'])
    print('Files written to', OUT)

if __name__ == '__main__': main()
