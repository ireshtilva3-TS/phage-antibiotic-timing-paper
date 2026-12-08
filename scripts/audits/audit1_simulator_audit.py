"""AUDIT-1: simulator audit (reproducibility, step size, competing events / mutation order)

Recovered from the archived Colab notebook cell 74 (the printed notebook listing
was the only copy of this cell; line-wrap damage in that listing was repaired
by hand and the file was checked to parse). Needs the survey drivers
(``phage_survey.drivers``) and, for some steps, cached cells in $PHAGE_CACHE.
Run from the repository root:  python scripts/audits/audit1_simulator_audit.py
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
# AUDIT-1 — simulator audit: (A) reproducibility, (B) step size, (C) competing events / mutation order
# Needs M1 then M3 (SMOKE=False) in this runtime. Uses cached decision-grid cells on Drive (MIC 16x, w=1).
import numpy as np, pandas as pd, time, os

def sim2(P, delay, R=16, t_max=120.0, tau=0.005, seed=0, stages=4, w=1.0, mic_fold_ar=None,
         B0=1e6, BA0=10, BV0=10, I0=1e5, binomial=False):
    """Audit copy of M1 sim() (latent model, eps=0, no infected_kill). binomial=False must reproduce sim() bit-for-bit.
    binomial=True: exits ~ Binomial(n, 1-exp(-total hazard*tau)) split death/infection by hazard share;
    mutations, latent-stage moves and phage decay also binomial (no rescaling, no draw-order bias)."""
    v, K, cost_ar, cost_vr, MIC, h = 1.0, 1e9, 1.0, 0.95, 1.0, 2
    s_i, r_i, h_im, d_i = 10.0, 1e4, 1e6, 0.5
    rng = np.random.default_rng(seed)
    S = len(P['kmax']); M = S * R
    X = {k: np.repeat(np.asarray(x, dtype=float), R) for k, x in P.items()}
    ke = np.log(2) / X['half_life']
    B = np.full(M, B0, dtype=np.int64); BA = np.full(M, BA0, dtype=np.int64)
    BV = np.full(M, BV0, dtype=np.int64); BAV = np.zeros(M, dtype=np.int64)
    V = X['V0'].astype(np.int64); I = np.full(M, I0)
    E = np.zeros((stages, M), dtype=np.int64); srate = stages / X['latent']
    pexit = lambda rate: -np.expm1(-rate * tau)
    for step in range(int(round(t_max / tau))):
        t = step * tau
        if t >= delay:
            A = X['A'] * np.exp(-ke * (t - delay))
            kB = X['kmax'] * A**h / (A**h + MIC**h)
            kAR = np.zeros(M) if mic_fold_ar is None else X['kmax'] * A**h / (A**h + (MIC * mic_fold_ar)**h)
        else:
            A = np.zeros(M); kB = np.zeros(M); kAR = np.zeros(M)
        kVR = kB * X['sigma']; kAVR = w * kVR + (1 - w) * kAR
        N = B + BA + BV + BAV
        crowd = N / K; gI = X['gamma'] * I; Vf = V.astype(float)
        comps = [(B, 1.0, kB, True), (BA, cost_ar, kAR, True), (BV, cost_vr, kVR, False), (BAV, cost_ar * cost_vr, kAVR, False)]
        new = []; inf_total = np.zeros(M, dtype=np.int64)
        for Xc, c, k, ps in comps:
            Xf = Xc.astype(float)
            birth = rng.poisson(v * c * Xf * tau)
            if not binomial:



                dead = rng.poisson((v * c * crowd + gI + k) * Xf * tau)
                inf = rng.poisson(X['phi'] * Vf * Xf * tau) if ps else np.zeros(M, dtype=np.int64)
                loss = dead + inf
                if np.any(loss > Xc):
                    sc = np.where(loss > Xc, Xc / np.maximum(loss, 1), 1.0)
                    dead = np.floor(dead * sc).astype(np.int64); inf = np.floor(inf * sc).astype(np.int64)
            else:
                hd = v * c * crowd + gI + k
                hi = X['phi'] * Vf if ps else np.zeros(M)
                ht = hd + hi
                n_exit = rng.binomial(Xc, pexit(ht))
                inf = rng.binomial(n_exit, np.where(ht > 0, hi / np.maximum(ht, 1e-300), 0.0))
                dead = n_exit - inf
            inf_total += inf
            new.append(Xc + birth - dead - inf)
        Bn, BAn, BVn, BAVn = new
        if not binomial:
            m1 = np.minimum(rng.poisson(X['mu'] * Bn.astype(float) * tau), Bn)
            m2 = np.minimum(rng.poisson(X['mu'] * Bn.astype(float) * tau), Bn - m1)
            m3 = np.minimum(rng.poisson(X['mu'] * BAn.astype(float) * tau), BAn)
            m4 = np.minimum(rng.poisson(X['mu'] * BVn.astype(float) * tau), BVn)
        else:
            mB = rng.binomial(Bn, pexit(2 * X['mu'])); m1 = rng.binomial(mB, 0.5); m2 = mB - m1
            m3 = rng.binomial(BAn, pexit(X['mu'])); m4 = rng.binomial(BVn, pexit(X['mu']))
        B, BA, BV, BAV = Bn - m1 - m2, BAn + m1 - m3, BVn + m2 - m4, BAVn + m3 + m4
        if not binomial:
            moves = [np.minimum(rng.poisson(srate * E[j].astype(float) * tau), E[j]) for j in range(stages)]
        else:
            moves = [rng.binomial(E[j], pexit(srate)) for j in range(stages)]
        for j in range(stages):
            E[j] -= moves[j]
            if j + 1 < stages: E[j + 1] += moves[j]
        E[0] += inf_total
        released = np.rint(X['burst'] * moves[-1]).astype(np.int64)
        dec = rng.poisson(X['decay'] * Vf * tau) if not binomial else rng.binomial(V, pexit(X['decay']))
        V = np.maximum(V - inf_total + released - dec, 0)
        N = B + BA + BV + BAV
        I = I + tau * (s_i + r_i * N / (N + h_im) - d_i * I)
    return 1 - ((B + BA + BV + BAV) > 0).reshape(S, R).mean(axis=1)

prereg('audit1', "WRITE YOUR OWN PREDICTIONS HERE BEFORE RUNNING.")
SMOKE = False; R_AUD = 100; MICf, W = 16.0, 1.0; DL = [0, 5, 20]
OUT = f"{CACHE}/audit1_results.csv"

# ---- A1: archived cell reproduces bit-for-bit ----
cached = {d: np.load(f"{CACHE}/{gname('', MICf, W, d)}.npz")['P'] for d in DL}
t0 = time.time()
rerun5 = sim(Pz, 5.0, R=16, t_max=125.0, seed=gseed(18000, MICf, W, 5), w=W, mic_fold_ar=MICf, detail=True)['P']
print(f"A1 archived cell (5 h) reproduces exactly: {np.array_equal(cached[5], rerun5)} | max |diff| {np.abs(cached[5]-rerun5).max():.3f} |{time.time()-t0:.0f} s", flush=True)

# ---- pick 12 near-threshold (set, delay) pairs from the archive ----
rng = np.random.default_rng(3); pairs = []
for d in DL:
    cand = np.where((cached[d] >= 0.2) & (cached[d] <= 0.8))[0]
    for i in sorted(rng.choice(cand, size=min(4, len(cand)), replace=False)): pairs.append((d, int(i), float(cached[d][i])))
print(len(pairs), "near-threshold pairs:", [(d, i) for d, i, _ in pairs])

# ---- A2: audit copy == engine (small subset, same seed) ----
d0 = pairs[0][0]; ix0 = [i for d, i, _ in pairs if d == d0]; Ps0 = {k: v[ix0] for k, v in Pz.items()}
a = sim(Ps0, float(d0), R=16, t_max=d0 + 120.0, seed=4242, w=W, mic_fold_ar=MICf)['P']
b = sim2(Ps0, float(d0), R=16, t_max=d0 + 120.0, seed=4242, w=W, mic_fold_ar=MICf)
print("A2 sim2 == sim (binomial off):", np.array_equal(a, b), flush=True)

# ---- B/C: step size and competing-event scheme ----
SCHEMES = {'ref tau .005': dict(tau=0.005), 'tau .0025': dict(tau=0.0025), 'tau .01': dict(tau=0.01),
           'binomial tau .005': dict(tau=0.005, binomial=True)}
res = {}
for si, (name, kw) in enumerate(SCHEMES.items()):
    for d in DL:
        ix = [i for dd, i, _ in pairs if dd == d]
        if not ix: continue
        t0 = time.time()
        p = sim2({k: v[ix] for k, v in Pz.items()}, float(d), R=R_AUD, t_max=d + 120.0, seed=300000 + 1000 * si + d, w=W, mic_fold_ar=MICf, **kw)
        res.update({(name, d, i): float(x) for i, x in zip(ix, p)})
        print(f" {name:18s} delay {d:2d} h: {time.time()-t0:.0f} s", flush=True)

tab = pd.DataFrame([{'delay_h': d, 'set': i, 'archived R16': round(p16, 2), **{n: round(res[(n, d, i)], 2) for n in SCHEMES}} for d, i, p16 in pairs])
display(tab); tab.to_csv(OUT, index=False)
ref = tab['ref tau .005'].values
for name in ['archived R16'] + list(SCHEMES)[1:]:
    x = tab[name].values; n2 = 16 if name == 'archived R16' else R_AUD
    se = np.sqrt(ref * (1 - ref) / R_AUD + x * (1 - x) / n2 + 1e-12)
    print(f"{name:18s} - ref: mean {ci(x - ref)} | pairs beyond 2 SE: {(np.abs(x - ref) > 2 * se).sum()}/{len(x)}")
print("saved", OUT)
