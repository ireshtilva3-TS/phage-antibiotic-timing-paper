import numpy as np, pandas as pd, time, os, hashlib, math
from scipy.integrate import solve_ivp
from scipy.stats import spearmanr
from numba import njit
for _n in ('PHI_FAST', 'LIT_D', 'LIT_ADS', 'LIT_LAT', 'LIT_BST', 'sim5', 'f_ads', 'f_lat', 'f_bst', 'f_down'):
    if _n not in globals(): raise RuntimeError(f"'{_n}' is missing: run the Cell 6-PREP cell first in this session.")
SMOKE30 = False      # True = tiny check that the cell runs (3 cells, 30 wells; results then not meaningful)
S30 = '_SMOKE' if SMOKE30 else ''
pd.set_option('display.width', 280); pd.set_option('display.max_rows', 800); pd.set_option('display.max_columns', 60)
OUT30 = globals().get('OUT6', globals().get('OUT', '/content/drive/MyDrive/phage_timing_step11'))
if not os.path.isdir(OUT30):
    try:
        from google.colab import drive; drive.mount('/content/drive')
    except Exception as _e: print('Could not mount Drive automatically:', _e)
if not os.path.isdir(OUT30): raise RuntimeError(f'Folder {OUT30} not found.')
T0 = time.time()
PREDICTION = """
STEP 90-N30: DOES THE EXACT TAIL LAW, APPLIED TO EACH WELL'S OWN 4 h STATE, PREDICT THAT WELL'S SIMULATED 72 h OUTCOME? (the first test where the tail law is NOT on both sides: N27 and N29 sent reference wells and drawn states through the same tail law p = exp(-M), so a tail-law error cancelled there; here every well is simulated to 72 h and its outcome is compared with the tail-law probability computed from its own 4 h state)
WHY: the closure-plus-draw step now reproduces the tail-law clearing level at new delays (N29: arm C mean |diff| 0.016 over 26 informative cells, max 0.066), but both sides of that comparison used the same tail law, so N29 says nothing about whether the tail law itself is right. The only earlier test of the tail law (N8b: 8 cells, conditions 41 and 19, FULL arm, tau 0.005) found |D| <= 0.05 everywhere (max 0.032) and a small underestimate of clearing in the three mid-clearing condition-41 cells (z 1.7, 2.7, 2.5). N30 uses the wild-type arm, the finest step (tau 0.00015625), 12 conditions and full 72 h wells. A second, end-to-end reading compares the simulated 72 h clearing frequency with the closure-plus-draw prediction arm C of N29 (closure, draws and tail law together).
DESIGN (fixed now). Cells: the 26 cells of N29 that were informative there (p_ref in [0.05, 0.95]): cid 3 at 4.00, 4.05, 4.15; cid 15 at 3.10, 3.15, 3.25; cid 18 at 4.05, 4.10, 4.20, 4.25; cid 19 at 1.05; cid 25 at 3.50, 3.55, 3.65, 3.70; cid 32 at 2.95; cid 40 at 1.25, 1.40; cid 41 at 3.10, 3.15, 3.25, 3.30; cid 44 at 1.95, 2.00, 2.10, 2.15 h (k = 0..25 in that order; m 1, wild-type arm). Each cell: 700 wells simulated to 72 h at tau 0.00015625 with the project's sim5 (recording twin sim5t: the 4 h state is recorded, the random stream is unchanged), fresh seeds 9980000 + 10 k (Q0 seed 9989990, smoke test 9988000 + 10 k). A well's 4 h state (cells, infected cells, free phage) goes through the exact tail law 4-72 h (DT 0.01 h; infected stages split by the mean-field proportions at 4 h; a well with no sensitive cell counts as cleared, p = 1): p_w = exp(-M_w). The well's outcome y_w = 1 if no bacterium is alive at 72 h in the simulation. Per cell: pbar = mean p_w, ybar = mean y_w, D = ybar - pbar, SE = sqrt(sum p_w (1 - p_w)) / n, z = D / SE (a Poisson-binomial standard error under the hypothesis that p_w is the true conditional probability). Informative cell = pbar in [0.05, 0.95] (defined on the predicted side, from the 4 h states only). Wells whose tail solve fails are dropped from that cell's means and counted. Within-cell AUC = AUC of p_w for y_w in a cell with at least 20 cleared and 20 failed wells. End-to-end value p_C = the arm C prediction of N29 for that cell (the N29 table, p_ref + diff_C, to 4 decimals, embedded in the cell; no new draws). Seed block 9980000-9989999; blocks used before: 9580000-9589999, 9590000-9599999, 9600000-9669990, 9700000-9769990, 9780000-9799999, 9800000-9869990, 9880000-9889999, 9900000-9969990, 9970000-9979999.
SCALE: 26 x 700 wells x 72 h (about 3.5 min per cell in my sandbox, 1.5 h), tails about 18,000 solves (about 15-45 min); allow 4-7 h on Colab or about 2-3 h on the Mac queue. Resumable (step90n30_k<k>_c<cid>_run.npz, step90n30_tails.csv).
WHAT I HAD ALREADY SEEN (disclosed): everything in N8, N8b, N21, N25b, N27 and N29, including the full N29 table of 48 cells (p_ref and all arm differences); the 26 cells were chosen from the N29 informative flag (a selection on the tail-law reference of N29, not on any N30 outcome); a timing run of 1 h simulations at 300 and 700 wells (cid 25, delay 3.55, seed 9979001; only run times were read, no state or outcome); the earlier N29 timing run of 200 wells through the tail law (cid 25 at 3.55 and 3.65, cid 41 at 3.25, cid 44 at 2.00; p about 0.73, 0.51, 0.48, 0.44). No N30 well outcome has been seen. A 3-cell, 30-well smoke test (seeds 9988000 + 10 k, outside the design) is run before delivery and what I saw of it is disclosed in the results document.
CRITERIA AND STATED PROBABILITIES (written before any run; failures are not re-scored; the thresholds below are fixed and not changed after the results):
  Q0 [0.85] code and data: (i) sim5t equals sim5 at tau 0.00015625 (6 wells, 0.5 h, cond 41, delay 3.34, seed 9989990) and the 4 h state of a 4 h run equals that of a 5 h run; (ii) all cells have the designed wells, BA = BV = BAV = 0 at 4 h, finite non-negative states, and every well with no bacteria at 4 h is cleared at 72 h; (iii) seeds distinct and inside the block; (iv) at most 2% of the tail solves fail; (v) at least 15 of the 26 cells are informative.
  P1 [0.50] level of the tail law: mean |D| over informative cells <= 0.02.
  P2 [0.50] no cell strongly rejects: at most 2 informative cells have |z| > 3.
  P3 [0.50] no net bias: |mean of D over informative cells| <= 0.01.
  P4 [0.70] per-well information: mean within-cell AUC >= 0.80 over informative cells that qualify (at least 8 such cells are needed, else FAIL).
  E1 [0.60] end-to-end level: mean |ybar - p_C| over informative cells <= 0.04.
  E2 [0.50] end-to-end worst cell: max |ybar - p_C| over informative cells <= 0.12.
CORRELATION (stated now): P1, P2 and P3 are largely one event (the size of the tail-law error) and E1 and E2 add the closure-and-draw error of N29 (mean 0.016, max 0.066, largest at conditions 25 and 41); the chance that P1, P2 and P3 all pass is about 0.30 and that all six pass is about 0.15. Noise alone (700 wells, SE about 0.015 per mid-clearing cell) gives a mean |D| of about 0.011 and, at 26 cells, a maximum near 0.04.
MEANING FIXED IN ADVANCE: Q0 FAIL -> stop, nothing interpreted. P1 to P3 PASS -> the exact tail law, applied to each well's own 4 h state, reproduces that well's simulated 72 h clearing in the wild-type arm at these 26 cells within about 0.02 on average with no net bias, so the tail-law error is small beside the error N27 and N29 measured; P3 FAIL -> a net bias of the tail law (sign and size reported; N8b suggested a small underestimate of clearing); P2 FAIL with P1 PASS -> a few cells carry a real error (listed with their conditions and delays); P1 FAIL -> the tail law is off by more than 0.02 on average. P4 PASS -> the per-well state carries the information the law uses (not merely the cell mean); P4 FAIL -> the law's per-well ranking is weak. E1 and E2 PASS -> closure, draws and tail law together predict the simulated 72 h clearing frequency within 0.04 on average and 0.12 at worst; if P1 to P3 PASS and E1 or E2 FAIL the error sits in the closure-and-draw step; if P1 to P3 FAIL and E1 and E2 PASS the two errors cancel and the end-to-end result is not to be read as a tail-law result.
LIMITS (stated now): wild-type arm; m 1; 26 cells chosen because they were informative in N29, so nothing is said about cells whose clearing is 0 or 1; both the 4 h states and the 72 h outcomes come from the same tau-leaping simulator at the finest step (a residual first-order step dependence), so a gap between that simulator and a true exact process is not tested; the outcome is no bacterium alive at 72 h; p_C is the N29 arm C table at 4 decimals; no outside data and no wet-lab data; novelty is not tested here.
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
    vol = float(c['vol_mL']) * M30; N0 = float(c['B0_per_mL']) * vol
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
TSTAR = 4.0; DT = 0.01; TT = 72.0; M30 = 1.0; TAUF = 0.00015625
WELLS = 30 if SMOKE30 else 700
LD, LADS, LLAT, LBST = LIT_D, LIT_ADS, LIT_LAT, LIT_BST
def fp(df): return hashlib.sha256(df.round(8).to_csv(index=False).encode()).hexdigest()
fn45 = f'{OUT30}/step45_predictions.csv'
if not os.path.exists(fn45): raise RuntimeError('step45_predictions.csv not found in ' + OUT30)
C45 = pd.read_csv(fn45); PANI = C45.set_index('cid')
CELL_TABLE = [(3, 4.00, 0.3075), (3, 4.05, 0.0868), (3, 4.15, 0.9036), (15, 3.10, 0.9371), (15, 3.15, 0.8241), (15, 3.25, 0.9449), (18, 4.05, 0.9304), (18, 4.10, 0.6773), (18, 4.20, 0.6681), (18, 4.25, 0.9396), (19, 1.05, 0.0415), (25, 3.50, 0.8839), (25, 3.55, 0.8222), (25, 3.65, 0.5262), (25, 3.70, 0.6341), (32, 2.95, 0.0887), (40, 1.25, 0.7785), (40, 1.40, 0.0694), (41, 3.10, 0.9108), (41, 3.15, 0.8099), (41, 3.25, 0.4425), (41, 3.30, 0.3122), (44, 1.95, 0.5999), (44, 2.00, 0.4200), (44, 2.10, 0.7048), (44, 2.15, 0.9381)]   # (cid, delay h, arm C prediction of N29 = p_ref + diff_C)
CELLS = [(c, d) for c, d, _ in CELL_TABLE]; PC29 = [p for _, _, p in CELL_TABLE]
if SMOKE30: CELLS = CELLS[:3]; PC29 = PC29[:3]
NK = len(CELLS); SEED0 = 9988000 if SMOKE30 else 9980000; SEEDS = {k: SEED0 + 10 * k for k in range(NK)}; SEEDQ = 9989990
PLAN = pd.DataFrame([dict(k=k, cid=CELLS[k][0], delay_h=CELLS[k][1], p_C_N29=PC29[k], wells=WELLS, tau=TAUF, seed_sim=SEEDS[k], t_h=TSTAR, t_end_h=TT) for k in range(NK)])
PLAN['criteria_sha'] = hashlib.sha256(PREDICTION.encode()).hexdigest()
DESIGN_FP = fp(PLAN)
print(f'DESIGN FINGERPRINT: {DESIGN_FP[:16]}   ({NK} cells = the 26 N29-informative cells, {WELLS} wells each simulated to {TT:g} h at tau {TAUF}, tail law from each well own {TSTAR:g} h state, seeds 9980000 + 10 k, Q0 {SEEDQ}; binds the criteria text)', flush=True)
print('     >>> copy this fingerprint into an email to yourself NOW, before the scoring is read <<<', flush=True)

def prop_at(c, d):
    """exact-tail parameters and the mean-field infected-stage proportions at 4 h (as closure_at, without the closure)"""
    p = make_par(c, d); y0 = np.concatenate(([p['N0'], 0.0, 0.0, 0.0], np.zeros(4), [p['V0']])); tg_, Y_ = integrate(p, 0.0, y0, TSTAR)
    if Y_ is None: raise RuntimeError('mean-field full solve failed')
    stg = Y_[-1][4:8]; return p, (stg / stg.sum() if stg.sum() > 0 else np.full(4, 0.25))

# ---------------- Q0 (i): sim5t equals sim5 at the finest step ----------------
c41 = C45.set_index('cid').loc[41].to_dict()
P_, dl_, kw_ = build_cell(c41, 3.34, 6, SEEDQ, 1.0, TAUF); oa = sim5t(P_, dl_, t_max=0.5, **kw_); ob = sim5(P_, dl_, t_max=0.5, **kw_)
q_i = all(np.array_equal(oa[k], ob[k]) for k in ('cleared', 'B', 'BA', 'BV', 'BAV', 'V'))
P_, dl_, kw_ = build_cell(c41, 3.34, 6, SEEDQ, 1.0, TAUF); rs = [int(round(TSTAR / TAUF))]
oa = sim5t(P_, dl_, t_max=TSTAR, **dict(kw_, rec_steps=rs)); ob = sim5t(P_, dl_, t_max=5.0, **dict(kw_, rec_steps=rs)); q_i = q_i and np.array_equal(oa['cnt'], ob['cnt'])
q_seed = len(set(SEEDS.values())) == NK and min(SEEDS.values()) >= 9980000 - (2000 if SMOKE30 else 0) and max(SEEDS.values()) + 5 < 9990000 and SEEDQ < 9990000 and (SMOKE30 or min(SEEDS.values()) >= 9980000)
print(f'Q0 (i) sim5t equals sim5 at tau {TAUF} and the 4 h state of a 4 h run equals that of a 5 h run: {q_i}; (iii) seeds distinct and inside the block: {q_seed}', flush=True)
if not (q_i and q_seed): raise RuntimeError('Q0 (i) or the seed check FAILED: stop here and send me this output; nothing was simulated.')

# ---------------- simulation to 72 h per cell (resumable) ----------------
PARS = {}; PROP = {}; RUN = {}; tsim0 = time.time()
for k in range(NK):
    cid, d = CELLS[k]; PARS[k], PROP[k] = prop_at(PANI.loc[cid].to_dict(), d)
    fn = f'{OUT30}/step90n30_k{k}_c{cid}_run{S30}.npz'; got = None
    if os.path.exists(fn):
        try:
            z = np.load(fn)
            if str(z['design_fp']) == DESIGN_FP and abs(float(z['d']) - d) < 1e-9: got = {kk: z[kk] for kk in z.files}
        except Exception as e: print('    could not read', fn, e)
    if got is None:
        P_, dl_, kw_ = build_cell(PANI.loc[cid].to_dict(), d, WELLS, SEEDS[k], M30, TAUF)
        o = sim5t(P_, dl_, t_max=TT, **dict(kw_, rec_steps=[int(round(TSTAR / TAUF))])); cn = np.asarray(o['cnt'])[0]
        got = dict(design_fp=np.array(DESIGN_FP), d=np.array(d), cells=cn[0].astype(np.float64), inf=cn[4].astype(np.float64), V=cn[5].astype(np.float64), extra=np.array([cn[1].sum() + cn[2].sum() + cn[3].sum(), cn.shape[1]]), cleared=np.asarray(o['cleared'], dtype=np.int8))
        np.savez_compressed(fn, **got)
    RUN[k] = got
    print(f'  simulated cell {k + 1} of {NK} (cid {cid}, delay {d}) ({(time.time() - tsim0) / 60:.1f} min in the simulation part, {(time.time() - T0) / 60:.1f} min since start)', flush=True)
q_ii = all(RUN[k]['cells'].shape == (WELLS,) and RUN[k]['cleared'].shape == (WELLS,) and all(np.isfinite(RUN[k][kk]).all() and (RUN[k][kk] >= 0).all() for kk in ('cells', 'inf', 'V')) and float(RUN[k]['extra'][0]) == 0.0 and bool((RUN[k]['cleared'][RUN[k]['cells'] <= 0] == 1).all()) for k in RUN)
STATE_FP = hashlib.sha256(b''.join(np.ascontiguousarray(np.column_stack([RUN[k]['cells'], RUN[k]['inf'], RUN[k]['V']])).tobytes() for k in sorted(RUN))).hexdigest()
print(f'Q0 (ii) designed wells, BA = BV = BAV = 0, finite non-negative 4 h states, every well with no bacteria at 4 h cleared at {TT:g} h: {q_ii}', flush=True)
print(f'\nSTATE FINGERPRINT (sha256 of the simulated 4 h states, printed BEFORE the tail law or any outcome is looked at): {STATE_FP[:16]}   (design {DESIGN_FP[:16]})', flush=True)
if not q_ii: raise RuntimeError('Q0 (ii) FAILED: stop here and send me this output; nothing is interpreted.')

# ---------------- tail law from each well own 4 h state (resumable) ----------------
fdr = f'{OUT30}/step90n30_tails{S30}.csv'
DR = pd.read_csv(fdr) if os.path.exists(fdr) else pd.DataFrame(columns=['k', 'w', 'M', 'ok']); doneD = set(DR.k); td0 = time.time()
for k in range(NK):
    if k in doneD: continue
    M, okv = tail_M(PARS[k], PROP[k], TSTAR, RUN[k]['cells'], RUN[k]['inf'], RUN[k]['V'])
    DR = pd.concat([DR, pd.DataFrame(dict(k=k, w=np.arange(WELLS), M=M, ok=okv))], ignore_index=True); DR.to_csv(fdr, index=False)
    print(f'  tail law cell {k + 1} of {NK} (cid {CELLS[k][0]}, delay {CELLS[k][1]}) done ({(time.time() - td0) / 60:.1f} min in the tail part, {(time.time() - T0) / 60:.1f} min since start)', flush=True)
DR['M'] = pd.to_numeric(DR.M); DR['ok'] = DR.ok.astype(bool); DR['p'] = np.where(DR.ok, np.exp(-DR.M), np.nan)
def auc(p, y):
    from scipy.stats import rankdata
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(p); return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
rows = []; PW = {}
for k in range(NK):
    g = DR[DR.k == k].sort_values('w'); ok = g.ok.values; p = g.p.values[ok]; y = RUN[k]['cleared'][ok].astype(float); n = len(p)
    pbar = float(p.mean()); ybar = float(y.mean()); sd = float(np.sqrt((p * (1 - p)).sum())); se = sd / n if n else np.nan; D = ybar - pbar
    ncl = int(y.sum()); nfl = int(n - ncl); a = auc(p, y) if (ncl >= 20 and nfl >= 20) else np.nan
    PW[k] = (p, y)
    rows.append(dict(k=k, cid=CELLS[k][0], delay_h=CELLS[k][1], n_wells=n, failed_tails=int((~ok).sum()), frac_B0_at_4h=float((RUN[k]['cells'] <= 0).mean()), pbar_tail=pbar, ybar_72h=ybar, D=D, SE=se, z=(D / se if se > 0 else np.nan), n_cleared=ncl, n_failed=nfl, auc_within=a, p_C_N29=PC29[k], E=ybar - PC29[k], informative=bool(0.05 <= pbar <= 0.95), brier_well=float(((p - y) ** 2).mean()), brier_cellmean=float(((pbar - y) ** 2).mean())))
TB = pd.DataFrame(rows)
print('\n=== A. PER CELL: tail-law probability from each well own 4 h state (pbar) against the simulated 72 h clearing (ybar); D = ybar - pbar; z with the Poisson-binomial SE; E = ybar - p_C (N29 closure-and-draw prediction, arm C) ===\n' + TB.round(4).to_string(index=False), flush=True)
nt = len(DR); fail_share = float((~DR.ok).mean()); inf_ = TB.informative.values; n_inf = int(inf_.sum())
sc = []
def add(name, p, outcome, note=''): sc.append(dict(criterion=name, P=p, outcome=('PASS' if outcome else 'FAIL') if outcome is not None else 'VOID', brier=(None if outcome is None else (p - float(bool(outcome))) ** 2), note=note))
q0 = bool(q_i and q_ii and q_seed and fail_share <= 0.02 and n_inf >= 15)
add('Q0', 0.85, q0, f'sim5t=sim5 {q_i}; designed wells and B0 cleared {q_ii}; seeds {q_seed}; failed tails {fail_share:.4f} (limit 0.02); informative cells {n_inf} (need >= 15)')
absD = np.abs(TB.D.values[inf_]) if n_inf else np.array([np.nan]); zz = TB.z.values[inf_] if n_inf else np.array([np.nan]); EE = np.abs(TB.E.values[inf_]) if n_inf else np.array([np.nan])
if q0:
    n_big = int((np.abs(zz) > 3).sum()); aucs = TB.auc_within.values[inf_]; aucs = aucs[np.isfinite(aucs)]
    add('P1', 0.50, float(absD.mean()) <= 0.02, f'mean |D| over {n_inf} informative cells = {absD.mean():.4f} (limit 0.02)')
    add('P2', 0.50, n_big <= 2, f'{n_big} informative cells with |z| > 3 (limit 2): ' + str([(int(TB.cid[i]), float(TB.delay_h[i]), round(float(TB.z[i]), 2)) for i in np.where(inf_ & (np.abs(TB.z.fillna(0).values) > 3))[0]]))
    add('P3', 0.50, abs(float(TB.D.values[inf_].mean())) <= 0.01, f'mean D (signed) = {TB.D.values[inf_].mean():+.4f} (limit |0.01|)')
    add('P4', 0.70, (len(aucs) >= 8) and float(aucs.mean()) >= 0.80, f'mean within-cell AUC {aucs.mean() if len(aucs) else float("nan"):.3f} over {len(aucs)} qualifying informative cells (need >= 8 cells and >= 0.80)')
    add('E1', 0.60, float(EE.mean()) <= 0.04, f'mean |ybar - p_C| over {n_inf} informative cells = {EE.mean():.4f} (limit 0.04)')
    add('E2', 0.50, float(EE.max()) <= 0.12, f'max |ybar - p_C| = {EE.max():.4f} (limit 0.12)')
S = pd.DataFrame(sc); print('\n=== SCORING (criteria and probabilities fixed before the run; failures are not re-scored) ===\n' + S.to_string(index=False), flush=True)
done_ = S[S.outcome != 'VOID']; print(f'\n{int((done_.outcome == "PASS").sum())} of {len(done_)} PASS; Brier sum {done_.brier.sum():.3f} (stated P sum {done_.P.sum():.2f}).', flush=True)

# ---------------- C. information only (not scored) ----------------
pp = np.concatenate([PW[k][0] for k in range(NK) if inf_[k]]) if n_inf else np.array([]); yy = np.concatenate([PW[k][1] for k in range(NK) if inf_[k]]) if n_inf else np.array([])
if len(pp):
    bins = [0, 0.05, 0.2, 0.5, 0.8, 0.95, 1.0000001]; cut = np.digitize(pp, bins) - 1; rel = []
    for b in range(len(bins) - 1):
        m = cut == b
        if m.any(): rel.append(dict(p_bin=f'[{bins[b]:.2f}, {min(bins[b + 1], 1.0):.2f})', n=int(m.sum()), mean_p=float(pp[m].mean()), obs_freq=float(yy[m].mean()), D=float(yy[m].mean() - pp[m].mean())))
    print('\n=== C. INFORMATION ONLY (not scored): pooled reliability of the tail-law p_w over wells of informative cells ===\n' + pd.DataFrame(rel).round(4).to_string(index=False), flush=True)
    print(f'Pooled over {len(pp)} wells in {n_inf} informative cells: mean p {pp.mean():.4f}, observed {yy.mean():.4f}; Brier of p_w {np.mean((pp - yy) ** 2):.4f} vs Brier of the cell-mean p {TB.brier_cellmean.values[inf_].mean():.4f} (mean over cells); by condition (informative cells): ' + str({int(c): (round(float(TB[(TB.cid == c) & inf_].D.mean()), 4)) for c in sorted(TB.cid.unique()) if ((TB.cid == c) & inf_).any()}), flush=True)
TB.to_csv(f'{OUT30}/step90n30_cells{S30}.csv', index=False); S.to_csv(f'{OUT30}/step90n30_criteria{S30}.csv', index=False)
print(f'\nSaved step90n30_cells/criteria{S30}.csv in {OUT30}. Total {(time.time() - T0) / 60:.1f} min. Copy the whole output back to me. DESIGN FINGERPRINT {DESIGN_FP[:16]}; STATE FINGERPRINT {STATE_FP[:16]}.', flush=True)

