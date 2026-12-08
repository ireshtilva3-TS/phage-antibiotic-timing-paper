import numpy as np, pandas as pd, time, os, hashlib, math
from scipy.integrate import solve_ivp
from scipy.stats import spearmanr
from numba import njit
for _n in ('PHI_FAST', 'LIT_D', 'LIT_ADS', 'LIT_LAT', 'LIT_BST', 'sim5', 'f_ads', 'f_lat', 'f_bst', 'f_down'):
    if _n not in globals(): raise RuntimeError(f"'{_n}' is missing: run the Cell 6-PREP cell first in this session.")
SMOKE29 = False      # True = tiny check that the cell runs (3 cells, 30 wells, 10 draws; results then not meaningful)
S29 = '_SMOKE' if SMOKE29 else ''
pd.set_option('display.width', 280); pd.set_option('display.max_rows', 800); pd.set_option('display.max_columns', 60)
OUT29 = globals().get('OUT6', globals().get('OUT', '/content/drive/MyDrive/phage_timing_step11'))
if not os.path.isdir(OUT29):
    try:
        from google.colab import drive; drive.mount('/content/drive')
    except Exception as _e: print('Could not mount Drive automatically:', _e)
if not os.path.isdir(OUT29): raise RuntimeError(f'Folder {OUT29} not found.')
T0 = time.time()
PREDICTION = """
STEP 90-N29: DOES A FIXED RULE FOR THE SHAPE OF THE DRAWN 4 h STATE (GAUSSIAN, OR LOG-NORMAL WHERE THE GAUSSIAN DISCARDS MANY DRAWS) GIVE THE SIMULATED-STATE CLEARING PROBABILITY AT DELAYS IT WAS NOT BUILT ON? (closure-plus-draw step only: reference wells and draws go through the SAME exact tail law p = exp(-M), so a tail-law error cancels and is not tested)
WHY: N25b (condition 41) and N27 (56 conditions, each at its closure-chosen decision delay d*) found the Gaussian draws of the closed 4 h state miss the clearing level in a few conditions (N27 informative conditions: Gaussian mean |diff| 0.054, driven by cid 25 at -0.278 and cid 41 at -0.208; the other ten average 0.017). Log-normal draws (N27 information column, not scored) cut those two to -0.038 and -0.037 but pushed the other ten slightly high (mean |diff| 0.026, bias up to +0.08 at cid 3). The two bad conditions have few cells at 4 h (V0 floor 50 and 112) and the highest Gaussian discard shares (0.154, 0.062; every other informative condition below 0.003). The rule below is built from those numbers, so at the N27 delays it is in-sample; N29 uses NEW delays and fresh seeds.
DESIGN (fixed now). Conditions: the 12 N27-informative conditions (0.05 < p_ref < 0.95), cids 3, 11, 13, 15, 18, 19, 23, 25, 32, 40, 41, 44, with their N27 decision delays d* = 4.10, 1.90, 2.50, 3.20, 4.15, 1.10, 3.70, 3.60, 2.90, 1.35, 3.20, 2.05 h. Delays: d* - 0.10, d* - 0.05, d* + 0.05 and d* + 0.10 h, so 48 cells (m 1, wild-type arm, 4 h state; k = 0..47). Reference: 700 simulated wells per cell at tau 0.00015625 (fresh seeds 9970000 + 10 k), each 4 h state taken through the exact tail law 4-72 h (DT 0.01 h, a well with no sensitive cells counts as cleared). Closure: the N21 second-order closure at 4 h (cells, infected cells, free phage). Draws: 700 per arm per cell (fresh seeds 9972000 + 10 k). Arm A = Gaussian draws, components <= 0 discarded (3500 raw draws taken, first 700 positive kept). Arm B = moment-matched log-normal draws. Arm C = rule: arm B where the Gaussian discards more than 5% of the raw draws in that cell, else arm A. diff = p_arm - p_ref per cell. Informative cell = p_ref in [0.05, 0.95] (a property of the reference side only). Seed block 9970000-9979999 (Q0 seed 9979990); the blocks used before are 9580000-9589999, 9590000-9599999, 9600000-9669990, 9700000-9769990, 9780000-9799999, 9800000-9869990, 9880000-9889999, 9900000-9969990.
SCALE: simulation 48 x 700 wells (about 20 min at 0.035 s per well in my sandbox); tails 100,800 at about 0.045 s each in my sandbox (about 1.3 h); allow 2-4 h on Colab. Resumable (step90n29_k<k>_c<cid>_run.npz, step90n29_draws.csv).
WHAT I HAD ALREADY SEEN (disclosed): everything in N21, N25b and N27 (all 56 N27 rows, including the log-normal information column and the Gaussian discard shares); the N26C finest-step states and a state-only pilot of their clearing (about 1 at the N26C delays); the N25b log-normal information at condition 41 (8 delays). Rule C was written after seeing those numbers. Also seen while building this cell (disclosed): (a) a closure-only scan of the closed-mean clearing p_cm at d* -0.10, -0.05, 0, +0.05, +0.10 for the 12 conditions (it is erratic in delay, e.g. cid 3 0.39, 0.00, 0.58, 1.00; cid 40 0.83, 0.00, 0.59, 0.05, 0.99); (b) a 3-cell smoke test with 30 wells (cid 3 at 4.00 h p_ref 0.29, at 4.20 h 1.00; cid 11 at 1.80 h 0.00); (c) a timing run of 200 simulated wells (seed 9979000, outside the design seeds) through the tail law at cid 25, 3.55 h (p 0.73) and 3.65 h (0.51), cid 41, 3.25 h (0.48), cid 44, 2.00 h (0.44). No other N29 number has been seen.
CRITERIA AND STATED PROBABILITIES (written before any run; failures are not re-scored; arm C and the 5% threshold are fixed here and not changed after the results):
  Q0 [0.80] code and data: (i) sim5t equals sim5 at tau 0.00015625 (6 wells, 0.5 h, cond 41, delay 3.34, seed 9979990) and the 4 h state of a 4 h run equals that of a 5 h run; (ii) all cells have the designed wells, BA = BV = BAV = 0 and finite non-negative states; (iii) for every cell the closure's mean-field path equals the full LSODA solve at 4 h (rel 1e-5), its covariance is symmetric and PSD, and the closure solved; (iv) seeds distinct and inside the block; (v) at most 2% of the tails fail; (vi) at least 15 of the 48 cells are informative.
  P1 [0.60] level: arm C mean |diff| over informative cells <= 0.04.
  P2 [0.40] no gross miss: arm C max |diff| over all 48 cells <= 0.12.
  P3 [0.65] the rule helps: over informative cells, arm A mean |diff| minus arm C mean |diff| >= 0.01.
  P4 [0.55] the rule is not beaten by log-normal everywhere: over informative cells, arm B mean |diff| >= arm C mean |diff|.
CORRELATION (stated now): P1, P2 are one event (the level of arm C); P3 and P4 depend on the same few small-count cells; all four passing has probability about 0.12.
MEANING FIXED IN ADVANCE: Q0 FAIL -> stop, nothing interpreted. P1 and P2 PASS -> with the rule, the closure's drawn state reproduces the simulated-state clearing level at new delays within 0.04 on average and 0.12 at worst, for this arm; with P3 PASS the improvement over plain Gaussian draws is at least 0.01. P2 FAIL with P1 PASS -> good on average but a gross miss remains in at least one cell (listed). P3 FAIL -> the rule does not beat plain Gaussian draws at new delays. P4 FAIL -> plain log-normal draws are at least as good as the rule.
LIMITS (stated now): wild-type arm; m 1; 12 conditions chosen because they were informative at d* in N27 (the reference side), so the test says nothing about conditions whose clearing is 0 or 1 there; reference = tau-leaping states at tau 0.00015625 (a residual first-order step dependence); the clearing probability is the tail law applied to a 4 h state, not a simulated 72 h outcome; tail-law error cancels; no outside data; novelty is not tested here.
"""
print(PREDICTION, flush=True)
@njit
def rhs_nb(t, y, S, delay, kmax, ke, A0, hill, sigma, mu, muV, K, g, phi_base, decay, LD, LADS, LLAT, LBST):
    B = max(y[0], 0.0); BA = max(y[1], 0.0); BV = max(y[2], 0.0); BAV = max(y[3], 0.0); V = max(y[4 + S], 0.0)
    N = B + BA + BV + BAV; crowd = N / K; gf = 1.0 - crowd
    if gf < 0.0: gf = 0.0
    if gf > 1.0: gf = 1.0
    phi = phi_base * np.interp(gf, LD, LADS) / LADS[LADS.shape[0] - 1]
    sr = S / (np.interp(gf, LD, LLAT) / 60.0); bst = np.interp(gf, LD, LBST); kB = 0.0; kAR = 0.0
    if t >= delay:
        A = A0 * np.exp(-ke * (t - delay)); Ah = A ** hill; kB = kmax * Ah / (Ah + 1.0); kAR = kmax * Ah / (Ah + 8.0 ** hill)
    kV = sigma * kB; inf = phi * V * (B + BA); d = np.empty(5 + S)
    d[0] = B * (1.0 - crowd) - kB * B - phi * V * B - (mu + muV) * B
    d[1] = BA * (1.0 - crowd) - kAR * BA - phi * V * BA + mu * B - muV * BA
    d[2] = g * BV * (1.0 - crowd) - kV * BV + muV * B - mu * BV
    d[3] = g * BAV * (1.0 - crowd) - kV * BAV + muV * BA + mu * BV
    d[4] = inf - sr * max(y[4], 0.0)
    for j in range(1, S): d[4 + j] = sr * (max(y[3 + j], 0.0) - max(y[4 + j], 0.0))
    d[4 + S] = -inf + bst * sr * max(y[3 + S], 0.0) - decay * V
    return d
@njit
def env_nb(grid, Nt, Vt, delay, kmax, ke, A0, hill, K, phi_b, LD, LADS):
    n = grid.shape[0]; kB = np.zeros(n); kAR = np.zeros(n); phiV = np.zeros(n)
    for j in range(n):
        t = grid[j]
        if t >= delay:
            A = A0 * np.exp(-ke * (t - delay)); Ah = A ** hill; kB[j] = kmax * Ah / (Ah + 1.0); kAR[j] = kmax * Ah / (Ah + 8.0 ** hill)
        gf = 1.0 - Nt[j] / K
        if gf < 0.0: gf = 0.0
        if gf > 1.0: gf = 1.0
        phiV[j] = phi_b * np.interp(gf, LD, LADS) / LADS[LADS.shape[0] - 1] * Vt[j]
    return kB, kAR, phiV
@njit
def back_nb(delt, g, dt):
    n = delt.shape[0]; ell = np.empty(n); l = 0.0; ell[n - 1] = 0.0
    for j in range(n - 2, -1, -1):
        f1 = (g - delt[j + 1]) - g * np.exp(l); lp = l + dt * f1
        f2 = (g - delt[j]) - g * np.exp(lp); l = l + 0.5 * dt * (f1 + f2); ell[j] = l
    return ell


IDX = [0, 4, 5, 6, 7, 8]      # B, E1..E4, V inside the 9-dim rhs_nb state (BA, BV, BAV stay 0 in the wild-type arm)
def make_closure(par, rhs_nb, LD, LADS, LLAT, LBST, args):
    S = 4; K = par['K']; d = par['d']; kmax = par['kmax']; ke = par['ke']; A0 = par['A0']; hill = par['hill']; decay = 0.1
    def kB_of(t):
        if t < d: return 0.0
        A = A0 * np.exp(-ke * (t - d)); Ah = A ** hill; return kmax * Ah / (Ah + 1.0)
    def coeffs(B):
        gf = min(max(1.0 - B / K, 0.0), 1.0); phi = par['phi_b'] * np.interp(gf, LD, LADS) / LADS[-1]
        sr = S / (np.interp(gf, LD, LLAT) / 60.0); bst = np.interp(gf, LD, LBST); return phi, sr, bst
    def f_red(t, m):
        y = np.zeros(9); y[IDX] = m; return rhs_nb(t, y, *args)[IDX]
    def jac(t, m):
        B, E1, E2, E3, E4, V = m; phi, sr, bst = coeffs(B); kB = kB_of(t); J = np.zeros((6, 6))
        J[0, 0] = 1.0 - 2.0 * B / K - kB - phi * V; J[0, 5] = -phi * B
        J[1, 0] = phi * V; J[1, 5] = phi * B; J[1, 1] = -sr
        for j in (2, 3, 4): J[j, j - 1] = sr; J[j, j] = -sr
        J[5, 0] = -phi * V; J[5, 5] = -phi * B - decay; J[5, 4] = bst * sr
        gf = 1.0 - B / K                                    # the rate coefficients depend on B through the crowding factor gf (piecewise-linear tables): add that derivative
        if 0.0 < gf < 1.0:
            h = 1e-7; sl = lambda tab: (np.interp(gf + h, LD, tab) - np.interp(gf - h, LD, tab)) / (2 * h) * (-1.0 / K)
            dphi = par['phi_b'] * sl(LADS) / LADS[-1]; lat = np.interp(gf, LD, LLAT) / 60.0; dsr = -S * sl(LLAT) / 60.0 / lat ** 2; dbst = sl(LBST)
            J[0, 0] += -dphi * V * B; J[1, 0] += dphi * V * B - dsr * E1
            J[2, 0] += dsr * (E1 - E2); J[3, 0] += dsr * (E2 - E3); J[4, 0] += dsr * (E3 - E4)
            J[5, 0] += -dphi * V * B + (dbst * sr + bst * dsr) * E4
        return J
    def diff(t, m):
        B, E1, E2, E3, E4, V = [max(x, 0.0) for x in m]; phi, sr, bst = coeffs(B); kB = kB_of(t); D = np.zeros((6, 6))
        def add(a, v): D[:, :] += a * np.outer(v, v)
        e = np.eye(6)
        add(B, e[0]); add(B * B / K, -e[0]); add(kB * B, -e[0]); add(phi * V * B, -e[0] + e[1] - e[5])
        add(sr * E1, -e[1] + e[2]); add(sr * E2, -e[2] + e[3]); add(sr * E3, -e[3] + e[4]); add(sr * E4, -e[4] + bst * e[5]); add(decay * V, -e[5])
        return D
    def rhs_z(t, z, corr, sc):
        m = z[:6] * sc[0]; C = z[6:].reshape(6, 6) * sc[1]; phi, sr, bst = coeffs(max(m[0], 0.0)); J = jac(t, m)
        dm = f_red(t, m)
        if corr:
            dm = dm.copy(); cbv = C[0, 5]; dm[0] += -C[0, 0] / K - phi * cbv; dm[1] += phi * cbv; dm[5] += -phi * cbv
        dC = J @ C + C @ J.T + diff(t, m)
        return np.concatenate((dm / sc[0], dC.ravel() / sc[1]))
    class _Budget(Exception): pass
    def run(tend, ck, V0, N0, corr=True, sc=(1e6, 1e12), budget=None):
        """Returns {t: (mean, cov)} for the checkpoints reached; a checkpoint not reached within `budget` seconds (wall clock, total) is left out. None only if the first one fails."""
        z = np.zeros(42); z[0] = N0 / sc[0]; z[5] = V0 / sc[0]; C0 = np.zeros((6, 6)); C0[5, 5] = V0; z[6:] = C0.ravel() / sc[1]
        pts = sorted(set([float(x) for x in ck] + ([float(d)] if d > 0 else []) + [float(tend)])); keep = set(float(x) for x in ck)
        atol = np.concatenate((np.full(6, 1e-12), np.full(36, 1e-24))); T00 = time.time(); out = {}; t0 = 0.0
        def f(t, zz):
            if budget is not None and time.time() - T00 > budget: raise _Budget()
            return rhs_z(t, zz, corr, sc)
        for b in pts:
            if b <= t0: continue
            try: s = solve_ivp(f, (t0, b), z, method='LSODA', rtol=1e-9, atol=atol)
            except _Budget: break
            if not s.success: break
            z = s.y[:, -1]; t0 = b
            if b in keep: out[b] = (z[:6] * sc[0], z[6:].reshape(6, 6) * sc[1])
        return out if out else None
    return dict(run=run, f_red=f_red, jac=jac, diff=diff, coeffs=coeffs)

# ---------------- sim5t: the project's sim5 with RECORDING added (same random-number stream: recording draws nothing) ----------------
def sim5t(P, delay, R=1, t_max=120.0, tau=0.005, seed=0, stages=4, latent=True, w=1.0, mic_fold_ar=None,
          B0=1e6, BA0=10, BV0=10, I0=1e5, block_BA=False, block_BV=False, infected_kill=False, eps=0.0,
          const=None, lag=0.0, gdep_burst=False, gdep_latent=False, gdep_kill=False,
          lit=False, phi_mode=None, rec_steps=None, vrec_every=None):
    c0 = dict(v=1.0, K=1e9, cost_ar=1.0, cost_vr=0.95, MIC=1.0, h=2, s=10.0, r=1e4, h_im=1e6, d=0.5)
    if const: c0.update(const)
    v, K, cost_ar, cost_vr, MIC, h = (c0[k] for k in ('v', 'K', 'cost_ar', 'cost_vr', 'MIC', 'h'))
    s_i, r_i, h_im, d_i = c0['s'], c0['r'], c0['h_im'], c0['d']
    rng_ = np.random.default_rng(seed)
    S = len(P['kmax']); M = S * R
    X = {k: np.repeat(np.asarray(x, dtype=float), R) for k, x in P.items()}
    dly = np.broadcast_to(np.asarray(delay, dtype=float), (M,)).copy()
    ke = np.log(2) / X['half_life']
    B = np.full(M, B0, dtype=np.int64); BA = np.full(M, BA0, dtype=np.int64)
    BV = np.full(M, BV0, dtype=np.int64); BAV = np.zeros(M, dtype=np.int64)
    V = X['V0'].astype(np.int64); I = np.full(M, I0)
    E = np.zeros((stages, M), dtype=np.int64); srate0 = stages / X['latent']
    anyg = gdep_burst or gdep_latent or gdep_kill or lit or (phi_mode is not None)
    rec_set = set(int(x) for x in rec_steps) if rec_steps is not None else None
    CNT = []; VREC = []; RT = []
    if rec_set is not None and 0 in rec_set:
        CNT.append(np.stack([B, BA, BV, BAV, E.sum(0), V]).astype(np.int64)); RT.append(0)
    if vrec_every: VREC.append(V.astype(np.float32))
    for step in range(int(round(t_max / tau))):
        t = step * tau
        on = t >= dly
        A = np.where(on, X['A'] * np.exp(-ke * np.where(on, t - dly, 0.0)), 0.0)
        kB = X['kmax'] * A**h / (A**h + MIC**h)
        kAR = np.zeros(M) if mic_fold_ar is None else X['kmax'] * A**h / (A**h + (MIC * mic_fold_ar)**h)
        vg = v if t >= lag else 0.0
        Nn = B + BA + BV + BAV
        crowd = Nn / K
        phi_t = X['phi']
        if anyg:
            gf = np.clip(vg * (1 - crowd) / v, 0.0, 1.0)
            if gdep_kill: fk = 0.1 + 0.9 * gf; kB = kB * fk; kAR = kAR * fk
            if phi_mode == 'up': phi_t = X['phi'] * f_ads(gf)
            elif phi_mode == 'down': phi_t = X['phi'] * f_down(gf)
        kVR = kB * X['sigma']; kAVR = w * kVR + (1 - w) * kAR
        gI = X['gamma'] * I; Vf = V.astype(float)
        comps = [(B, 1.0, kB, True), (BA, cost_ar, kAR, True), (BV, cost_vr, kVR, False), (BAV, cost_ar * cost_vr, kAVR, False)]
        new = []; inf_total = np.zeros(M, dtype=np.int64)
        for Xc, c, k, ps in comps:
            Xf = Xc.astype(float)
            birth = rng_.poisson(vg * c * Xf * tau)
            dead = rng_.poisson((vg * c * crowd + gI + k) * Xf * tau)
            inf = rng_.poisson(phi_t * Vf * Xf * tau) if ps else np.zeros(M, dtype=np.int64)
            loss = dead + inf
            if np.any(loss > Xc):
                sc = np.where(loss > Xc, Xc / np.maximum(loss, 1), 1.0)
                dead = np.floor(dead * sc).astype(np.int64); inf = np.floor(inf * sc).astype(np.int64)
            inf_total += inf
            new.append(Xc + birth - dead - inf)
        Bn, BAn, BVn, BAVn = new
        m1 = np.minimum(rng_.poisson(X['mu'] * Bn.astype(float) * tau), Bn)
        m2 = np.minimum(rng_.poisson(X['mu'] * Bn.astype(float) * tau), Bn - m1)
        m3 = np.minimum(rng_.poisson(X['mu'] * BAn.astype(float) * tau), BAn)
        m4 = np.minimum(rng_.poisson(X['mu'] * BVn.astype(float) * tau), BVn)
        if block_BA: m3 = m3 * 0
        if block_BV: m4 = m4 * 0
        B, BA, BV, BAV = Bn - m1 - m2, BAn + m1 - m3, BVn + m2 - m4, BAVn + m3 + m4
        if latent:
            if lit: srate = stages / f_lat(gf)
            elif gdep_latent: srate = stages / (X['latent'] * (1 + 2 * (1 - gf)))
            else: srate = srate0
            moves = [np.minimum(rng_.poisson(srate * E[j].astype(float) * tau), E[j]) for j in range(stages)]
            for j in range(stages):
                E[j] -= moves[j]
                if j + 1 < stages: E[j + 1] += moves[j]
            if infected_kill and np.any(kB > 0):
                frac = B / np.maximum(B + BA, 1)
                for j in range(stages):
                    E[j] -= np.minimum(rng_.poisson(kB * frac * E[j].astype(float) * tau), E[j])
            E[0] += inf_total
            bm = 1.0 - eps * A / (A + MIC)
            if lit: bsz = f_bst(gf)
            elif gdep_burst: bsz = X['burst'] * (0.1 + 0.9 * gf)
            else: bsz = X['burst']
            released = np.rint(bsz * bm * moves[-1]).astype(np.int64)
            V = np.maximum(V - inf_total + released - rng_.poisson(X['decay'] * Vf * tau), 0)
        else:
            V = np.maximum(V + np.rint((X['burst'] - 1) * inf_total).astype(np.int64) - rng_.poisson(X['decay'] * Vf * tau), 0)
        N = B + BA + BV + BAV
        I = I + tau * (s_i + r_i * N / (N + h_im) - d_i * I)
        ns = step + 1
        if rec_set is not None and ns in rec_set:
            CNT.append(np.stack([B, BA, BV, BAV, E.sum(0), V]).astype(np.int64)); RT.append(ns)
        if vrec_every and ns % vrec_every == 0: VREC.append(V.astype(np.float32))
    failed = (B + BA + BV + BAV) > 0
    out = dict(cleared=~failed, B=B, BA=BA, BV=BV, BAV=BAV, V=V)
    if rec_set is not None: out['rec_t'] = np.asarray(RT, float) * tau; out['cnt'] = np.asarray(CNT)
    if vrec_every: out['vrec'] = np.asarray(VREC); out['vrec_t'] = np.arange(len(VREC)) * vrec_every * tau
    return out


# ---------------- closure and tail law (as N25/N26) ----------------
def make_par(c, d):
    vol = float(c['vol_mL']) * M29; N0 = float(c['B0_per_mL']) * vol
    return dict(S=4, d=float(d), kmax=float(c['kmax']), ke=np.log(2) / float(c['t_half']), A0=float(c['dose_xMIC']), hill=float(c['hill']), sg=float(c['sigma']), g=float(c['g']), K=1e9 * vol, N0=float(N0), V0=max(1.0, float(c['moi']) * N0), phi_b=PHI_FAST / vol)
def argsof(p): return (p['S'], p['d'], p['kmax'], p['ke'], p['A0'], p['hill'], p['sg'], 0.0, 0.0, p['K'], p['g'], p['phi_b'], 0.1, LD, LADS, LLAT, LBST)
def integrate(p, t0, y0, tend):
    d = p['d']; args = argsof(p); n = int(round((tend - t0) / DT)); tg = t0 + DT * np.arange(n + 1); tg[-1] = tend
    segs = [(t0, tend)] if t0 >= d - 1e-9 else [(t0, d), (d, tend)]
    Y = np.full((len(tg), len(y0)), np.nan); ycur = np.array(y0, float)
    for (a, b) in segs:
        if b <= a + 1e-12: continue
        inner = tg[(tg > a + 1e-9) & (tg < b - 1e-9)]; te = np.concatenate(([a], inner, [b]))
        try: s = solve_ivp(lambda t, y: rhs_nb(t, y, *args), (a, b), ycur, t_eval=te, method='LSODA', rtol=1e-8, atol=1e-10)
        except Exception: return tg, None
        if (not s.success) or s.y.shape[1] != len(te) or (not np.isfinite(s.y).all()): return tg, None
        ycur = s.y[:, -1].copy()
        for k, tt_ in enumerate(te):
            j = int(round((tt_ - t0) / DT))
            if j < len(tg) and abs(tg[j] - tt_) < 1e-9: Y[j] = s.y[:, k]
    if not np.isfinite(Y).all(): return tg, None
    return tg, np.maximum(Y, 0.0)
Mfun = lambda B, s: -B * np.log1p(-np.minimum(s, 1 - 1e-15))
def env_sB(p, tg, Y):
    S = p['S']; Nt = Y[:, :4].sum(1); Vt = Y[:, 4 + S]
    kB, kAR, phiV = env_nb(tg, Nt, Vt, p['d'], p['kmax'], p['ke'], p['A0'], p['hill'], p['K'], p['phi_b'], LD, LADS)
    return float(np.exp(back_nb(Nt / p['K'] + kB + phiV, 1.0, DT))[0])
def tail_M(p, prop, t, Bw, Iw, Vw):
    n = len(Bw); M = np.zeros(n); ok = np.ones(n, bool)
    for w in range(n):
        if Bw[w] <= 0: continue
        y0 = np.concatenate(([float(Bw[w]), 0.0, 0.0, 0.0], float(Iw[w]) * prop, [float(Vw[w])])); tg, Y = integrate(p, float(t), y0, TT)
        if Y is None: ok[w] = False; M[w] = np.nan
        else: M[w] = float(Mfun(float(Bw[w]), env_sB(p, tg, Y)))
    return M, ok
Amat = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 1]], float)
def psd(C): return bool(np.allclose(C, C.T, rtol=1e-6, atol=1e-9 * np.abs(C).max()) and np.linalg.eigvalsh((C + C.T) / 2).min() >= -1e-6 * np.linalg.eigvalsh((C + C.T) / 2).max())
def build_cell(c, d, wells, seed, m, tau):
    rng = np.random.default_rng(seed); vol = float(c['vol_mL']) * m; N0 = float(c['B0_per_mL']) * vol; S_ = wells
    one = lambda x: np.full(S_, float(x)); V0 = rng.poisson(max(float(c['moi']) * N0, 1.0), size=S_)
    bv = np.zeros(S_, dtype=np.int64); ba = np.zeros(S_, dtype=np.int64)
    P = dict(kmax=one(c['kmax']), half_life=one(c['t_half']), A=one(c['dose_xMIC']), sigma=one(c['sigma']), mu=one(0.0), gamma=one(0.), burst=one(50.), latent=one(0.5), phi=one(PHI_FAST / vol), V0=V0.astype(float), decay=one(0.1))
    kw = dict(R=1, tau=tau, seed=seed, B0=N0, BA0=ba, BV0=bv, I0=1e5, mic_fold_ar=8, const=dict(K=1e9 * vol, cost_vr=float(c['g']), h=float(c['hill'])), lit=True, phi_mode='up')
    return P, np.full(S_, float(d)), kw
def closure_at(c, d):
    """closed and mean-field 4 h state at delay d: returns (p, closure dict, mC(3), CC(3x3), mean-field stage proportions, mf_ok, psd_ok)"""
    p = make_par(c, d); cl = make_closure(p, rhs_nb, LD, LADS, LLAT, LBST, argsof(p))
    co = cl['run'](TSTAR, [TSTAR], p['V0'], p['N0'], True, budget=120.0); mo = cl['run'](TSTAR, [TSTAR], p['V0'], p['N0'], False, budget=120.0)
    if co is None or mo is None or float(TSTAR) not in co or float(TSTAR) not in mo: raise RuntimeError('closure did not reach 4 h')
    (mC6, CC6), (mF6, _) = co[float(TSTAR)], mo[float(TSTAR)]
    if not (np.isfinite(mC6).all() and np.isfinite(CC6).all() and np.isfinite(mF6).all()): raise RuntimeError('non-finite closure output')
    y0 = np.concatenate(([p['N0'], 0.0, 0.0, 0.0], np.zeros(4), [p['V0']])); tg_, Y_ = integrate(p, 0.0, y0, TSTAR)
    if Y_ is None: raise RuntimeError('mean-field full solve failed')
    stg = Y_[-1][4:8]; prop = stg / stg.sum() if stg.sum() > 0 else np.full(4, 0.25)
    return p, Amat @ mC6, Amat @ CC6 @ Amat.T, prop, bool(np.allclose(mF6, Y_[-1][IDX], rtol=1e-5, atol=1e-6)), psd(CC6)


# ---------------- design ----------------
TSTAR = 4.0; DT = 0.01; TT = 72.0; M29 = 1.0; TAUF = 0.00015625
WELLS = 30 if SMOKE29 else 700; N_G = 10 if SMOKE29 else 700; N_LN = 10 if SMOKE29 else 700; N_REF = WELLS; RULE_DROP = 0.05
LD, LADS, LLAT, LBST = LIT_D, LIT_ADS, LIT_LAT, LIT_BST
def fp(df): return hashlib.sha256(df.round(8).to_csv(index=False).encode()).hexdigest()
fn45 = f'{OUT29}/step45_predictions.csv'
if not os.path.exists(fn45): raise RuntimeError('step45_predictions.csv not found in ' + OUT29)
C45 = pd.read_csv(fn45); PANI = C45.set_index('cid')
DSTAR27 = {3: 4.10, 11: 1.90, 13: 2.50, 15: 3.20, 18: 4.15, 19: 1.10, 23: 3.70, 25: 3.60, 32: 2.90, 40: 1.35, 41: 3.20, 44: 2.05}
CELLS = [(cid, round(DSTAR27[cid] + off, 2)) for cid in sorted(DSTAR27) for off in (-0.10, -0.05, 0.05, 0.10)]
if SMOKE29: CELLS = CELLS[:3]
NK = len(CELLS); SEEDS = {k: 9970000 + 10 * k for k in range(NK)}; SEEDG = {k: 9972000 + 10 * k for k in range(NK)}; SEEDQ = 9979990
PLAN = pd.DataFrame([dict(k=k, cid=CELLS[k][0], delay_h=CELLS[k][1], wells=WELLS, tau=TAUF, n_gauss=N_G, n_lognormal=N_LN, seed_sim=SEEDS[k], seed_gauss=SEEDG[k], t_h=TSTAR, rule_drop=RULE_DROP) for k in range(NK)])
PLAN['criteria_sha'] = hashlib.sha256(PREDICTION.encode()).hexdigest()
DESIGN_FP = fp(PLAN)
print(f'DESIGN FINGERPRINT: {DESIGN_FP[:16]}   ({NK} cells = 12 conditions x (d* -0.10, -0.05, +0.05, +0.10) h, {WELLS} simulated wells at tau {TAUF}, {N_G} Gaussian and {N_LN} log-normal draws per cell, rule C: log-normal where the Gaussian discards more than {RULE_DROP:.0%}, seeds 9970000 + 10 k (simulation), 9972000 + 10 k (draws), Q0 {SEEDQ}; binds the criteria text)', flush=True)
print('     >>> copy this fingerprint into an email to yourself NOW, before the scoring is read <<<', flush=True)


# ---------------- Q0 (i): sim5t equals sim5 at the finest step ----------------
c41 = C45.set_index('cid').loc[41].to_dict()
P_, dl_, kw_ = build_cell(c41, 3.34, 6, SEEDQ, 1.0, TAUF); oa = sim5t(P_, dl_, t_max=0.5, **kw_); ob = sim5(P_, dl_, t_max=0.5, **kw_)
q_i = all(np.array_equal(oa[k], ob[k]) for k in ('cleared', 'B', 'BA', 'BV', 'BAV', 'V'))
P_, dl_, kw_ = build_cell(c41, 3.34, 6, SEEDQ, 1.0, TAUF); rs = [int(round(TSTAR / TAUF))]
oa = sim5t(P_, dl_, t_max=TSTAR, **dict(kw_, rec_steps=rs)); ob = sim5t(P_, dl_, t_max=5.0, **dict(kw_, rec_steps=rs)); q_i = q_i and np.array_equal(oa['cnt'], ob['cnt'])
q_seed = len(set(SEEDS.values()) | set(SEEDG.values())) == 2 * NK and min(SEEDS.values()) >= 9970000 and max(SEEDG.values()) + 5 < 9980000 and SEEDQ < 9980000
print(f'Q0 (i) sim5t equals sim5 at tau {TAUF} and the 4 h state of a 4 h run equals that of a 5 h run: {q_i}; (iv) seeds distinct and inside 9970000-9979999: {q_seed}', flush=True)
if not (q_i and q_seed): raise RuntimeError('Q0 (i) or the seed check FAILED: stop here and send me this output; nothing was simulated.')

# ---------------- closure and simulation per cell ----------------
CL = {}; PARS = {}; PROP = {}
for k in range(NK):
    cid, d = CELLS[k]; rec = dict(ok=False, mC=None, CC=None, mf_ok=None, psd_ok=None, msg='')
    try:
        p, mC, CC, prop, mfo, pso = closure_at(PANI.loc[cid].to_dict(), d); PARS[k] = p; PROP[k] = prop; rec.update(ok=True, mC=mC, CC=CC, mf_ok=mfo, psd_ok=pso)
    except Exception as e: rec['msg'] = str(e)[:120]
    CL[k] = rec
print(f'Closure solved for {sum(r["ok"] for r in CL.values())} of {NK} cells; failures: {[(CELLS[k], CL[k]["msg"]) for k in range(NK) if not CL[k]["ok"]]}', flush=True)
RUN = {}; tsim0 = time.time()
for k in range(NK):
    cid, d = CELLS[k]; fn = f'{OUT29}/step90n29_k{k}_c{cid}_run{S29}.npz'; got = None
    if os.path.exists(fn):
        try:
            z = np.load(fn)
            if str(z['design_fp']) == DESIGN_FP and abs(float(z['d']) - d) < 1e-9: got = {kk: z[kk] for kk in z.files}
        except Exception as e: print('    could not read', fn, e)
    if got is None:
        P_, dl_, kw_ = build_cell(PANI.loc[cid].to_dict(), d, WELLS, SEEDS[k], M29, TAUF)
        o = sim5t(P_, dl_, t_max=TSTAR, **dict(kw_, rec_steps=[int(round(TSTAR / TAUF))])); cn = np.asarray(o['cnt'])[0]
        got = dict(design_fp=np.array(DESIGN_FP), d=np.array(d), cells=cn[0].astype(np.float64), inf=cn[4].astype(np.float64), V=cn[5].astype(np.float64), extra=np.array([cn[1].sum() + cn[2].sum() + cn[3].sum(), cn.shape[1]]))
        np.savez_compressed(fn, **got)
    RUN[k] = got
    if (k + 1) % 4 == 0 or k == NK - 1: print(f'  simulated {k + 1} of {NK} cells ({(time.time() - tsim0) / 60:.1f} min in the simulation part, {(time.time() - T0) / 60:.1f} min since start)', flush=True)
q_ii = all(RUN[k]['cells'].shape == (WELLS,) and all(np.isfinite(RUN[k][kk]).all() and (RUN[k][kk] >= 0).all() for kk in ('cells', 'inf', 'V')) and float(RUN[k]['extra'][0]) == 0.0 for k in RUN)
q_iii = all(CL[k]['ok'] and CL[k]['mf_ok'] and CL[k]['psd_ok'] for k in range(NK))
STATE_FP = hashlib.sha256(b''.join(np.ascontiguousarray(np.column_stack([RUN[k]['cells'], RUN[k]['inf'], RUN[k]['V']])).tobytes() for k in sorted(RUN))).hexdigest()
print(f'Q0 (ii) designed wells, BA = BV = BAV = 0, finite non-negative states: {q_ii}; (iii) closure solved with mean-field path and PSD checks in all {NK} cells: {q_iii}', flush=True)
print(f'\nSTATE FINGERPRINT (sha256 of the simulated 4 h states, printed BEFORE scoring): {STATE_FP[:16]}   (design {DESIGN_FP[:16]})', flush=True)
REF = {k: np.column_stack([RUN[k]['cells'], RUN[k]['inf'], RUN[k]['V']]) for k in RUN}
if not (q_ii and q_iii): raise RuntimeError('Q0 (ii) or (iii) FAILED: stop here and send me this output; nothing is interpreted.')

# ---------------- clearing: reference wells, Gaussian draws, log-normal draws (resumable) ----------------
fdr = f'{OUT29}/step90n29_draws{S29}.csv'
DR = pd.read_csv(fdr) if os.path.exists(fdr) else pd.DataFrame(columns=['kind', 'k', 'w', 'M', 'ok']); doneD = set(zip(DR.kind, DR.k)); td0 = time.time(); dropped = {}
for k in range(NK):
    mC, CC = CL[k]['mC'], CL[k]['CC']; rng = np.random.default_rng(SEEDG[k]); Cs = (CC + CC.T) / 2
    X = rng.multivariate_normal(mC, Cs, size=5 * N_G, method='eigh'); keep = (X > 0).all(1); dropped[k] = float(1 - keep.mean()); X = X[keep][:N_G]
    if len(X) < N_G: print(f'  WARNING: only {len(X)} positive draws at cell {k} (cid {CELLS[k][0]}, delay {CELLS[k][1]})', flush=True)
    Sl = np.log1p(Cs / np.outer(mC, mC)); Sl = (Sl + Sl.T) / 2; ml = np.log(mC) - 0.5 * np.diag(Sl); XL = np.exp(np.random.default_rng(SEEDG[k] + 5).multivariate_normal(ml, Sl, size=N_LN, method='eigh'))
    for kind, XX in (('ref', REF[k][:N_REF]), ('draw', X), ('ln', XL)):
        if (kind, k) in doneD: continue
        M, okv = tail_M(PARS[k], PROP[k], TSTAR, XX[:, 0], XX[:, 1], XX[:, 2])
        DR = pd.concat([DR, pd.DataFrame(dict(kind=kind, k=k, w=np.arange(len(XX)), M=M, ok=okv))], ignore_index=True); DR.to_csv(fdr, index=False)
    print(f'  cell {k + 1} of {NK} (cid {CELLS[k][0]}, delay {CELLS[k][1]}) done ({(time.time() - td0) / 60:.1f} min in the clearing part, {(time.time() - T0) / 60:.1f} min since start)', flush=True)
DR['M'] = pd.to_numeric(DR.M); DR['ok'] = DR.ok.astype(bool); DR['p'] = np.where(DR.ok, np.exp(-DR.M), np.nan)
rows = []
for k in range(NK):
    g_ = lambda kind: DR[(DR.kind == kind) & (DR.k == k)].p.dropna().values
    b, a, l_ = g_('ref'), g_('draw'), g_('ln'); pr = float(b.mean()); pA = float(a.mean()); pB = float(l_.mean()); useB = dropped[k] > RULE_DROP; pC = pB if useB else pA
    se = lambda x: float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan
    rows.append(dict(k=k, cid=CELLS[k][0], delay_h=CELLS[k][1], V0_floor=float(PANI.loc[CELLS[k][0]]['V0_floor']), p_ref=pr, se_ref=se(b), p_A_gauss=pA, se_A=se(a), p_B_lognormal=pB, se_B=se(l_), arm_C=('B' if useB else 'A'), p_C=pC, diff_A=pA - pr, diff_B=pB - pr, diff_C=pC - pr, frac_draws_dropped=dropped[k], failed_tails=int((~DR[DR.k == k].ok).sum()), mean_cells_ref=float(REF[k][:, 0].mean()), informative=bool(0.05 < pr < 0.95)))
TB = pd.DataFrame(rows)
print('\n=== A. PER CELL: simulated-state clearing p_ref, Gaussian arm A, log-normal arm B, rule arm C (all through the same tail law) ===\n' + TB.round(4).to_string(index=False), flush=True)
nt = len(DR); fail_share = float((~DR.ok).mean()); inf_ = TB.informative.values; n_inf = int(inf_.sum())
mAe = lambda col: float(np.abs(TB[col].values[inf_]).mean()) if n_inf else np.nan
sc = []
def add(name, p, outcome, note=''): sc.append(dict(criterion=name, P=p, outcome=('PASS' if outcome else 'FAIL') if outcome is not None else 'VOID', brier=(None if outcome is None else (p - float(bool(outcome))) ** 2), note=note))
q0 = bool(q_i and q_ii and q_iii and q_seed and fail_share <= 0.02 and n_inf >= 15)
add('Q0', 0.80, q0, f'sim5t=sim5 {q_i}; designed wells {q_ii}; closure checks {q_iii}; seeds {q_seed}; failed tails {fail_share:.4f} (limit 0.02); informative cells {n_inf} (need >= 15)')
if q0:
    add('P1', 0.60, mAe('diff_C') <= 0.04, f'arm C mean |diff| over {n_inf} informative cells = {mAe("diff_C"):.4f} (limit 0.04)')
    add('P2', 0.40, float(np.abs(TB.diff_C).max()) <= 0.12, f'arm C max |diff| = {float(np.abs(TB.diff_C).max()):.4f} at cid {int(TB.cid[np.abs(TB.diff_C).idxmax()])} delay {TB.delay_h[np.abs(TB.diff_C).idxmax()]} (limit 0.12)')
    add('P3', 0.65, (mAe('diff_A') - mAe('diff_C')) >= 0.01, f'arm A mean |diff| {mAe("diff_A"):.4f} minus arm C {mAe("diff_C"):.4f} = {mAe("diff_A") - mAe("diff_C"):.4f} (need >= 0.01)')
    add('P4', 0.55, mAe('diff_B') >= mAe('diff_C'), f'arm B mean |diff| {mAe("diff_B"):.4f} vs arm C {mAe("diff_C"):.4f}')
S = pd.DataFrame(sc); print('\n=== SCORING (criteria and probabilities fixed before the run; failures are not re-scored) ===\n' + S.to_string(index=False), flush=True)
done_ = S[S.outcome != 'VOID']; print(f'\n{int((done_.outcome == "PASS").sum())} of {len(done_)} PASS; Brier sum {done_.brier.sum():.3f} (stated P sum {done_.P.sum():.2f}). Arm means over informative cells: A {mAe("diff_A"):.4f}, B {mAe("diff_B"):.4f}, C {mAe("diff_C"):.4f}; signed bias A {float(TB.diff_A.values[inf_].mean()):+.4f}, B {float(TB.diff_B.values[inf_].mean()):+.4f}, C {float(TB.diff_C.values[inf_].mean()):+.4f}.', flush=True)
TB.to_csv(f'{OUT29}/step90n29_cells{S29}.csv', index=False); S.to_csv(f'{OUT29}/step90n29_criteria{S29}.csv', index=False)
print(f'\nSaved step90n29_cells/criteria{S29}.csv in {OUT29}. Total {(time.time() - T0) / 60:.1f} min. Copy the whole output back to me. DESIGN FINGERPRINT {DESIGN_FP[:16]}; STATE FINGERPRINT {STATE_FP[:16]}.', flush=True)

