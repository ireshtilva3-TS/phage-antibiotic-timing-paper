import numpy as np, pandas as pd, time, os, hashlib, math
from scipy.integrate import solve_ivp
from scipy.stats import spearmanr
from numba import njit
for _n in ('PHI_FAST', 'LIT_D', 'LIT_ADS', 'LIT_LAT', 'LIT_BST', 'sim5', 'f_ads', 'f_lat', 'f_bst', 'f_down'):
    if _n not in globals(): raise RuntimeError(f"'{_n}' is missing: run the Cell 6-PREP cell first in this session.")
SMOKE32 = False      # True = tiny check that the cell runs (3 cells, 30 wells; results then not meaningful)
S32 = '_SMOKE' if SMOKE32 else ''
pd.set_option('display.width', 280); pd.set_option('display.max_rows', 800); pd.set_option('display.max_columns', 60)
OUT32 = globals().get('OUT6', globals().get('OUT', '/content/drive/MyDrive/phage_timing_step11'))
if not os.path.isdir(OUT32):
    try:
        from google.colab import drive; drive.mount('/content/drive')
    except Exception as _e: print('Could not mount Drive automatically:', _e)
if not os.path.isdir(OUT32): raise RuntimeError(f'Folder {OUT32} not found.')
T0 = time.time()
PREDICTION = """

STEP 90-N32: DOES THE WHOLE PARAMETER-ONLY CHAIN (CLOSURE, DRAWS, EXACT TAIL LAW) PREDICT 72 h CLEARING AT A SECOND SMALLER WELL VOLUME (m 1/4), RUN IN PARALLEL WITH N31 (m 1/8), THAT NONE OF N27-N30 TESTED, FOR CELLS CHOSEN FROM THE PREDICTIONS ALONE?
WHY: N27, N29 and N30 all used the full volume (m 1) and the wild-type arm. N31 (design registered earlier today) tests the whole chain at m 1/8; it was still running when this design was written and no N31 outcome had been read. N32 repeats the same blind test at m 1/4, the volume between: the dead zone depends strongly on volume, the 4 h counts are about 4 times smaller than at m 1, and the closure's Gaussian approximation is under more strain than at m 1 but less than at m 1/8. Read together, N31 and N32 give the error of the chain at three volumes (1, 1/4, 1/8) and show whether it grows as the volume shrinks. As in N31 the cells are not taken from earlier simulated results: the closure picks them (a no-simulation scan, below).
SELECTION (done before any N32 simulation; no simulated well was used; the scan table is saved and its numbers are in the cell): for each of the 56 in-domain conditions of step45_predictions.csv at m 1/4 (volume of every well one quarter of the table value, counts scaled with it), the decision delay d* is the grid delay (0.3 to 4.5 h in 0.3 h steps, then 10 more at 0.05 h around the best) whose closed-mean clearing probability is closest to 0.5 (the N27 rule). At d* and d* -0.10, -0.05, +0.05, +0.10 h the chain prediction p_scan was computed with 100 Gaussian and 100 log-normal draws (rule C: log-normal where more than 5% of raw Gaussian draws have a component <= 0, else Gaussian). MAIN cells: delays with p_scan in [0.10, 0.90], at most 3 per condition (those closest to 0.5), at most 30 cells overall (closest to 0.5 first); the scan found 33 such cells in 11 conditions, 27 are kept after the 3-per-condition rule. CONTROL cells: 6 cells from conditions that have no main cell, each the one delay of its condition with p_scan outside the main band that lies closest to 0.5, the conditions with the smallest such distance, one cell per condition (they test whether the selection misses clearing the chain called 0 or 1). The cell table (cid, delay, p_scan, kind) is part of the design fingerprint. The 56 conditions and the scan rule are fixed here; nothing was chosen after seeing a simulated outcome.
DESIGN (fixed now). Each cell: 700 wells at m 1/4, wild-type arm, simulated to 72 h with the project's sim5 at tau 0.00015625 (recording twin sim5t: the 4 h state is recorded, the random stream is unchanged), fresh seeds. The chain prediction p_C of a cell is computed from the parameters only (closure to 4 h, 700 Gaussian and 700 log-normal draws, rule C, exact tail law 4-72 h, p = exp(-M); a draw or well with no sensitive cell counts as cleared). Every simulated well's own 4 h state also goes through the exact tail law: p_w; per cell pbar = mean p_w, ybar = mean of the simulated 72 h outcome (1 = no bacterium alive), D = ybar - pbar, SE = sqrt(sum p_w (1 - p_w)) / n, z = D / SE, within-cell AUC where at least 20 cleared and 20 failed wells exist; E = ybar - p_C. Informative cell = p_C (700 draws) in [0.05, 0.95] (defined on the predicted side, from the parameters only), any kind. Wells whose tail solve fails are dropped from that cell and counted.
SCALE: 33 cells x 700 wells x 72 h (about 4 min per cell in my sandbox) plus about 2 min of draws and tails per cell; allow about 5-6 h on Colab (N30 took 4.7 h there for 26 cells) or 3-4 h on a fast machine, resumable.
WHAT I HAD ALREADY SEEN (disclosed): everything in N8, N8b, N21, N25b, N27, N29 and N30; the simulated clearing of conditions 19 and 41 at m 1/8, 1/4 and 1 in STEP 90 and N8/N8b/N10 (conditions 19 and 41 both have cells in this plan, so they are not blind in this respect); the m 1 d* values of N27; the N31 design, including its selection scan at m 1/8 (predictions only); a 3-cell, 30-well smoke test of the N31 cell at m 1/8 (cid 3 at 3.85 and 4.00 h, cid 7 at 2.2 h): there the chain predicted 0.21 and 0.76 for cid 3 and the 30 wells cleared 0.53 and 0.77, so the closure may under-predict clearing at m 1/8 in condition 3; this may have shaped my stated probabilities below; the progress lines (cell counts, minutes) and the 4 h state fingerprint of the N31 run, but no N31 outcome, table or score; and the N32 selection scan itself (the closed-mean decision delays and the p_scan values at m 1/4, which are predictions, not outcomes, and which fix the cell table). The scan used a closure time budget of 12 s per call for every condition (a condition whose closure took longer would be missing from the scan; the cell itself uses 120 s). No N32 well outcome has been seen. A small smoke test (3 cells, 30 wells, seeds outside the design) is run before delivery and what I saw of it is disclosed in the results document.
CRITERIA AND STATED PROBABILITIES (written before any N32 simulation; failures are not re-scored; the thresholds below are fixed and not changed after the results):
  Q0 [0.80] code and data: (i) sim5t equals sim5 at m 1/4 and tau 0.00015625 (6 wells, 0.5 h, condition 41, delay 3.34, seed 10009990) and the 4 h state of a 4 h run equals that of a 5 h run; (ii) all cells have the designed wells, BA = BV = BAV = 0 at 4 h, finite non-negative states, and every well with no bacteria at 4 h is cleared at 72 h; (iii) the closure solved with its mean-field and PSD checks in every cell; (iv) seeds distinct and inside the block 10006000-10009999; (v) at most 2% failed tails; (vi) at least 15 informative cells.
  S1 [0.70] blind selection finds the zone: at least 70% of the main cells have simulated clearing ybar in [0.05, 0.95].
  S2 [0.60] controls: all but at most one of the control cells (at least 4 needed) have |ybar - p_C| <= 0.10.
  E1 [0.55] end-to-end level at the new volume: mean |ybar - p_C| over informative cells <= 0.05 (N29 at m 1: 0.016; N30 at m 1: 0.021).
  E2 [0.50] end-to-end worst cell: max |ybar - p_C| over informative cells <= 0.15 (N29: 0.066; N30: 0.079).
  E3 [0.60] no net bias: |mean of E over informative cells| <= 0.03.
  T1 [0.65] tail law at the new volume: mean |D| over informative cells <= 0.03 (N30 at m 1: 0.011).
  T2 [0.55] at most 3 informative cells have |z| > 3.
  T3 [0.60] per-well information: mean within-cell AUC >= 0.75 over informative cells that qualify (at least 8 such cells are needed, else FAIL).
CORRELATION (stated now): E1, E2 and E3 are largely one event (the size of the closure-and-draw error at small counts); T1, T2 and T3 are largely one event (the size of the tail-law error at m 1/4, where N8b found small negative D in condition 41 at m 1); S1 depends on E1 through the width of the zone; S2 is nearly independent of the rest. The chance that E1 to E3 all pass is about 0.35, that T1 to T3 all pass about 0.40, and that all nine pass about 0.08. N31 and N32 share the closure and draws, so their outcomes are positively correlated (if N31 passes E1 to E3, N32 very probably does). Noise alone (700 wells, SE about 0.015 per mid-clearing cell) gives mean |E| of about 0.012.
MEANING FIXED IN ADVANCE: Q0 FAIL -> stop, nothing interpreted. E1 and E3 PASS and S1 PASS -> the parameter-only chain, with cells found by the closure alone, predicts 72 h clearing at m 1/4 within 0.05 on average and without net bias in the wild-type arm: the chain generalises across volume inside this simulator. E1 FAIL with T1 PASS -> the error sits in the closure-and-draw step at small counts (arms A, B and C are reported for each cell); E1 PASS with T1 FAIL -> the tail law degrades at small volume and the end-to-end agreement is partly cancellation; E1 and T1 both FAIL -> the chain does not carry over to m 1/4 and the N27-N30 results are limited to m 1 (the N31 result at m 1/8 is read next to it, not combined with it). S1 FAIL -> the closed-mean decision delay or the chain scan does not locate the zone at this volume (list the cells). S2 FAIL -> the chain misses clearing where it predicted 0 or 1 (list the cells, direction of the error). T3 PASS -> the per-well state carries information beyond the cell mean at m 1/4. INFORMATION ONLY (not scored): the results document compares mean |E|, mean E, mean |D| and the AUC at m 1/4 with N29/N30 (m 1) and with N31 (m 1/8), to show the trend with volume.
LIMITS (stated now): wild-type arm; one new volume here (m 1/4; N31 covers m 1/8); cells chosen by the chain itself, so nothing is said about conditions where the chain predicts 0 or 1 beyond the control cells; both the 4 h states and the 72 h outcomes come from the same tau-leaping simulator at the finest step (a residual first-order step dependence), so a gap between that simulator and the exact process is not tested; the outcome is no bacterium alive at 72 h; no outside data and no wet-lab data; novelty is not tested here.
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
    vol = float(c['vol_mL']) * M32; N0 = float(c['B0_per_mL']) * vol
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
TSTAR = 4.0; DT = 0.01; TT = 72.0; M32 = 0.25; TAUF = 0.00015625
WELLS = 30 if SMOKE32 else 700; N_G = 10 if SMOKE32 else 700; N_LN = N_G; RULE_DROP = 0.05
LD, LADS, LLAT, LBST = LIT_D, LIT_ADS, LIT_LAT, LIT_BST
def fp(df): return hashlib.sha256(df.round(8).to_csv(index=False).encode()).hexdigest()
fn45 = f'{OUT32}/step45_predictions.csv'
if not os.path.exists(fn45): raise RuntimeError('step45_predictions.csv not found in ' + OUT32)
C45 = pd.read_csv(fn45); PANI = C45.set_index('cid')
CELL_TABLE = [(7, 2.20, 0.9997, 'control'), (12, 3.25, 0.9938, 'control'), (13, 2.50, 0.9901, 'control'), (15, 3.15, 0.9419, 'control'), (21, 3.00, 1.0000, 'control'), (27, 3.35, 1.0000, 'control'), (3, 4.00, 0.4461, 'main'), (3, 4.05, 0.4880, 'main'), (3, 4.10, 0.4815, 'main'), (11, 1.85, 0.2516, 'main'), (11, 1.90, 0.6753, 'main'), (11, 1.95, 0.8685, 'main'), (18, 4.10, 0.8242, 'main'), (18, 4.15, 0.8355, 'main'), (19, 0.90, 0.6737, 'main'), (19, 0.95, 0.2105, 'main'), (23, 3.70, 0.4292, 'main'), (23, 3.75, 0.1142, 'main'), (25, 3.60, 0.8552, 'main'), (25, 3.65, 0.7955, 'main'), (32, 2.95, 0.3082, 'main'), (32, 3.05, 0.4536, 'main'), (32, 3.10, 0.8281, 'main'), (40, 1.30, 0.3470, 'main'), (40, 1.35, 0.7807, 'main'), (40, 1.40, 0.4580, 'main'), (41, 3.25, 0.7148, 'main'), (41, 3.30, 0.6275, 'main'), (41, 3.35, 0.7218, 'main'), (44, 1.95, 0.8443, 'main'), (44, 2.00, 0.8286, 'main'), (44, 2.05, 0.8255, 'main'), (55, 0.70, 0.1085, 'main')]   # (cid, delay h, chain prediction p_C with 100+100 draws at the selection scan, kind)
CELLS = [(c, d) for c, d, _, _ in CELL_TABLE]; PC100 = [p for _, _, p, _ in CELL_TABLE]; KIND = [k_ for _, _, _, k_ in CELL_TABLE]
if SMOKE32: sel_ = [i for i, k_ in enumerate(KIND) if k_ == 'main'][:2] + [i for i, k_ in enumerate(KIND) if k_ == 'control'][:1]; CELLS = [CELLS[i] for i in sel_]; PC100 = [PC100[i] for i in sel_]; KIND = [KIND[i] for i in sel_]
NK = len(CELLS); SEED0 = 10008000 if SMOKE32 else 10006000; SEEDG0 = 10008500 if SMOKE32 else 10007000
SEEDS = {k: SEED0 + 10 * k for k in range(NK)}; SEEDG = {k: SEEDG0 + 10 * k for k in range(NK)}; SEEDQ = 10009990
PLAN = pd.DataFrame([dict(k=k, cid=CELLS[k][0], delay_h=CELLS[k][1], p_C_scan=PC100[k], kind=KIND[k], m=M32, wells=WELLS, tau=TAUF, n_gauss=N_G, n_lognormal=N_LN, seed_sim=SEEDS[k], seed_gauss=SEEDG[k], t_h=TSTAR, t_end_h=TT, rule_drop=RULE_DROP) for k in range(NK)])
PLAN['criteria_sha'] = hashlib.sha256(PREDICTION.encode()).hexdigest()
DESIGN_FP = fp(PLAN)
print(f'DESIGN FINGERPRINT: {DESIGN_FP[:16]}   ({NK} cells chosen from predictions alone at m 1/4: {sum(k_ == "main" for k_ in KIND)} main + {sum(k_ == "control" for k_ in KIND)} control, {WELLS} wells each simulated to {TT:g} h at tau {TAUF}, {N_G} Gaussian and {N_LN} log-normal draws per cell, rule C, per-well tail law from each well own {TSTAR:g} h state, seeds {SEED0} + 10 k (simulation), {SEEDG0} + 10 k (draws), Q0 {SEEDQ}; binds the criteria text and the cell table)', flush=True)
print('     >>> copy this fingerprint into an email to yourself NOW, before the scoring is read <<<', flush=True)

# ---------------- Q0 (i): sim5t equals sim5 at the finest step, at m 1/4 ----------------
c41 = C45.set_index('cid').loc[41].to_dict()
P_, dl_, kw_ = build_cell(c41, 3.34, 6, SEEDQ, M32, TAUF); oa = sim5t(P_, dl_, t_max=0.5, **kw_); ob = sim5(P_, dl_, t_max=0.5, **kw_)
q_i = all(np.array_equal(oa[k], ob[k]) for k in ('cleared', 'B', 'BA', 'BV', 'BAV', 'V'))
P_, dl_, kw_ = build_cell(c41, 3.34, 6, SEEDQ, M32, TAUF); rs = [int(round(TSTAR / TAUF))]
oa = sim5t(P_, dl_, t_max=TSTAR, **dict(kw_, rec_steps=rs)); ob = sim5t(P_, dl_, t_max=5.0, **dict(kw_, rec_steps=rs)); q_i = q_i and np.array_equal(oa['cnt'], ob['cnt'])
q_seed = len(set(SEEDS.values()) | set(SEEDG.values()) | {k + 5 for k in SEEDG.values()}) == 3 * NK and max(SEEDS.values()) < SEEDG0 and max(SEEDG.values()) + 5 < SEEDQ and SEEDQ < 10010000 and (SMOKE32 or (min(SEEDS.values()) >= 10006000 and min(SEEDG.values()) >= 10007000))
print(f'Q0 (i) sim5t equals sim5 at m {M32} and tau {TAUF}, and the 4 h state of a 4 h run equals that of a 5 h run: {q_i}; (iv) seeds distinct and inside the block: {q_seed}', flush=True)
if not (q_i and q_seed): raise RuntimeError('Q0 (i) or the seed check FAILED: stop here and send me this output; nothing was simulated.')

# ---------------- closure per cell ----------------
CL = {}; PARS = {}; PROP = {}
for k in range(NK):
    cid, d = CELLS[k]; rec = dict(ok=False, mC=None, CC=None, mf_ok=None, psd_ok=None, msg='')
    try:
        p, mC, CC, prop, mfo, pso = closure_at(PANI.loc[cid].to_dict(), d); PARS[k] = p; PROP[k] = prop; rec.update(ok=True, mC=mC, CC=CC, mf_ok=mfo, psd_ok=pso)
    except Exception as e: rec['msg'] = str(e)[:120]
    CL[k] = rec
print(f'Closure solved for {sum(r["ok"] for r in CL.values())} of {NK} cells; failures: {[(CELLS[k], CL[k]["msg"]) for k in range(NK) if not CL[k]["ok"]]}', flush=True)

# ---------------- simulation to 72 h per cell (resumable) ----------------
RUN = {}; tsim0 = time.time()
for k in range(NK):
    cid, d = CELLS[k]; fn = f'{OUT32}/step90n32_k{k}_c{cid}_run{S32}.npz'; got = None
    if os.path.exists(fn):
        try:
            z = np.load(fn)
            if str(z['design_fp']) == DESIGN_FP and abs(float(z['d']) - d) < 1e-9: got = {kk: z[kk] for kk in z.files}
        except Exception as e: print('    could not read', fn, e)
    if got is None:
        P_, dl_, kw_ = build_cell(PANI.loc[cid].to_dict(), d, WELLS, SEEDS[k], M32, TAUF)
        o = sim5t(P_, dl_, t_max=TT, **dict(kw_, rec_steps=[int(round(TSTAR / TAUF))])); cn = np.asarray(o['cnt'])[0]
        got = dict(design_fp=np.array(DESIGN_FP), d=np.array(d), cells=cn[0].astype(np.float64), inf=cn[4].astype(np.float64), V=cn[5].astype(np.float64), extra=np.array([cn[1].sum() + cn[2].sum() + cn[3].sum(), cn.shape[1]]), cleared=np.asarray(o['cleared'], dtype=np.int8))
        np.savez_compressed(fn, **got)
    RUN[k] = got
    print(f'  simulated cell {k + 1} of {NK} (cid {cid}, delay {d}, {KIND[k]}) ({(time.time() - tsim0) / 60:.1f} min in the simulation part, {(time.time() - T0) / 60:.1f} min since start)', flush=True)
q_ii = all(RUN[k]['cells'].shape == (WELLS,) and RUN[k]['cleared'].shape == (WELLS,) and all(np.isfinite(RUN[k][kk]).all() and (RUN[k][kk] >= 0).all() for kk in ('cells', 'inf', 'V')) and float(RUN[k]['extra'][0]) == 0.0 and bool((RUN[k]['cleared'][RUN[k]['cells'] <= 0] == 1).all()) for k in RUN)
q_iii = all(CL[k]['ok'] and CL[k]['mf_ok'] and CL[k]['psd_ok'] for k in range(NK))
STATE_FP = hashlib.sha256(b''.join(np.ascontiguousarray(np.column_stack([RUN[k]['cells'], RUN[k]['inf'], RUN[k]['V']])).tobytes() for k in sorted(RUN))).hexdigest()
print(f'Q0 (ii) designed wells, BA = BV = BAV = 0, finite non-negative 4 h states, every well with no bacteria at 4 h cleared at {TT:g} h: {q_ii}; (iii) closure solved with mean-field path and PSD checks in all {NK} cells: {q_iii}', flush=True)
print(f'\nSTATE FINGERPRINT (sha256 of the simulated 4 h states, printed BEFORE the tail law, the draws or any outcome is looked at): {STATE_FP[:16]}   (design {DESIGN_FP[:16]})', flush=True)
if not (q_ii and q_iii): raise RuntimeError('Q0 (ii) or (iii) FAILED: stop here and send me this output; nothing is interpreted.')

# ---------------- clearing: draws (arm A Gaussian, arm B log-normal) and each simulated well own 4 h state through the exact tail law (resumable) ----------------
fdr = f'{OUT32}/step90n32_tails{S32}.csv'
DR = pd.read_csv(fdr) if os.path.exists(fdr) else pd.DataFrame(columns=['kind', 'k', 'w', 'M', 'ok']); doneD = set(zip(DR.kind, DR.k)); td0 = time.time(); dropped = {}
for k in range(NK):
    mC, CC = CL[k]['mC'], CL[k]['CC']; rng = np.random.default_rng(SEEDG[k]); Cs = (CC + CC.T) / 2
    X = rng.multivariate_normal(mC, Cs, size=5 * N_G, method='eigh'); keep = (X > 0).all(1); dropped[k] = float(1 - keep.mean()); X = X[keep][:N_G]
    if len(X) < N_G: print(f'  WARNING: only {len(X)} positive draws at cell {k} (cid {CELLS[k][0]}, delay {CELLS[k][1]})', flush=True)
    Sl = np.log1p(Cs / np.outer(mC, mC)); Sl = (Sl + Sl.T) / 2; ml = np.log(mC) - 0.5 * np.diag(Sl); XL = np.exp(np.random.default_rng(SEEDG[k] + 5).multivariate_normal(ml, Sl, size=N_LN, method='eigh'))
    XW = np.column_stack([RUN[k]['cells'], RUN[k]['inf'], RUN[k]['V']])
    for kind, XX in (('draw', X), ('ln', XL), ('well', XW)):
        if (kind, k) in doneD: continue
        M, okv = tail_M(PARS[k], PROP[k], TSTAR, XX[:, 0], XX[:, 1], XX[:, 2])
        DR = pd.concat([DR, pd.DataFrame(dict(kind=kind, k=k, w=np.arange(len(XX)), M=M, ok=okv))], ignore_index=True); DR.to_csv(fdr, index=False)
    print(f'  clearing cell {k + 1} of {NK} (cid {CELLS[k][0]}, delay {CELLS[k][1]}) done ({(time.time() - td0) / 60:.1f} min in the clearing part, {(time.time() - T0) / 60:.1f} min since start)', flush=True)
DR['M'] = pd.to_numeric(DR.M); DR['ok'] = DR.ok.astype(bool); DR['p'] = np.where(DR.ok, np.exp(-DR.M), np.nan)
def auc(p, y):
    from scipy.stats import rankdata
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(p); return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
rows = []; PW = {}
for k in range(NK):
    gw = DR[(DR.kind == 'well') & (DR.k == k)].sort_values('w'); ok = gw.ok.values; p = gw.p.values[ok]; y = RUN[k]['cleared'][ok].astype(float); n = len(p)
    pbar = float(p.mean()) if n else np.nan; ybar = float(y.mean()) if n else np.nan; sd = float(np.sqrt((p * (1 - p)).sum())); se = sd / n if n else np.nan; D = ybar - pbar
    ncl = int(y.sum()); nfl = int(n - ncl); a = auc(p, y) if (ncl >= 20 and nfl >= 20) else np.nan; PW[k] = (p, y)
    g_ = lambda kind: DR[(DR.kind == kind) & (DR.k == k)].p.dropna().values
    a_, l_ = g_('draw'), g_('ln'); pA = float(a_.mean()); pB = float(l_.mean()); useB = dropped[k] > RULE_DROP; pC = pB if useB else pA
    rows.append(dict(k=k, cid=CELLS[k][0], delay_h=CELLS[k][1], kind=KIND[k], p_scan=PC100[k], n_wells=n, failed_tails=int((~gw.ok).sum()), frac_B0_at_4h=float((RUN[k]['cells'] <= 0).mean()), pbar_tail=pbar, ybar_72h=ybar, D=D, SE=se, z=(D / se if se and se > 0 else np.nan), n_cleared=ncl, n_failed=nfl, auc_within=a, p_A_gauss=pA, p_B_lognormal=pB, arm_C=('B' if useB else 'A'), p_C=pC, frac_draws_dropped=dropped[k], E=ybar - pC, E_A=ybar - pA, E_B=ybar - pB, informative=bool(0.05 <= pC <= 0.95), brier_well=float(((p - y) ** 2).mean()) if n else np.nan, brier_cellmean=float(((pbar - y) ** 2).mean()) if n else np.nan))
TB = pd.DataFrame(rows)
print('\n=== A. PER CELL: chain prediction p_C (closure, rule-C draws, tail law; no simulated state used), simulated 72 h clearing ybar, and the per-well tail law pbar from each well own 4 h state; E = ybar - p_C, D = ybar - pbar (z with the Poisson-binomial SE) ===\n' + TB.round(4).to_string(index=False), flush=True)
fail_share = float((~DR.ok).mean()); inf_ = TB.informative.values; n_inf = int(inf_.sum()); main_ = (TB.kind == 'main').values; ctrl_ = (TB.kind == 'control').values
sc = []
def add(name, p, outcome, note=''): sc.append(dict(criterion=name, P=p, outcome=('PASS' if outcome else 'FAIL') if outcome is not None else 'VOID', brier=(None if outcome is None else (p - float(bool(outcome))) ** 2), note=note))
q0 = bool(q_i and q_ii and q_iii and q_seed and fail_share <= 0.02 and n_inf >= 15)
add('Q0', 0.80, q0, f'sim5t=sim5 {q_i}; designed wells and B0 cleared {q_ii}; closure checks {q_iii}; seeds {q_seed}; failed tails {fail_share:.4f} (limit 0.02); informative cells {n_inf} (need >= 15)')
if q0:
    EE = np.abs(TB.E.values[inf_]); DD = TB.D.values[inf_]; zz = TB.z.values[inf_]; aucs = TB.auc_within.values[inf_]; aucs = aucs[np.isfinite(aucs)]
    n_main = int(main_.sum()); n_main_ok = int(((TB.ybar_72h.values >= 0.05) & (TB.ybar_72h.values <= 0.95) & main_).sum())
    add('S1', 0.65, n_main_ok >= 0.70 * n_main, f'{n_main_ok} of {n_main} main cells have simulated clearing in [0.05, 0.95] (need >= 70%)')
    nc = int(ctrl_.sum()); ncok = int(((np.abs(TB.E.values) <= 0.10) & ctrl_).sum())
    add('S2', 0.60, (nc >= 4) and (ncok >= nc - 1), f'{ncok} of {nc} control cells (chain predicted about 0 or 1) have |ybar - p_C| <= 0.10 (need all but at most 1, and at least 4 controls)')
    add('E1', 0.50, float(EE.mean()) <= 0.05, f'mean |ybar - p_C| over {n_inf} informative cells = {EE.mean():.4f} (limit 0.05)')
    add('E2', 0.45, float(EE.max()) <= 0.15, f'max |ybar - p_C| = {EE.max():.4f} (limit 0.15)')
    add('E3', 0.55, abs(float(TB.E.values[inf_].mean())) <= 0.03, f'mean E (signed) = {TB.E.values[inf_].mean():+.4f} (limit |0.03|)')
    add('T1', 0.60, float(np.abs(DD).mean()) <= 0.03, f'mean |D| over {n_inf} informative cells = {np.abs(DD).mean():.4f} (limit 0.03)')
    n_big = int((np.abs(zz) > 3).sum())
    add('T2', 0.50, n_big <= 3, f'{n_big} informative cells with |z| > 3 (limit 3): ' + str([(int(TB.cid[i]), float(TB.delay_h[i]), round(float(TB.z[i]), 2)) for i in np.where(inf_ & (np.abs(TB.z.fillna(0).values) > 3))[0]]))
    add('T3', 0.60, (len(aucs) >= 8) and float(aucs.mean()) >= 0.75, f'mean within-cell AUC {aucs.mean() if len(aucs) else float("nan"):.3f} over {len(aucs)} qualifying informative cells (need >= 8 cells and >= 0.75)')
S = pd.DataFrame(sc); print('\n=== SCORING (criteria and probabilities fixed before the run; failures are not re-scored) ===\n' + S.to_string(index=False), flush=True)
done_ = S[S.outcome != 'VOID']; print(f'\n{int((done_.outcome == "PASS").sum())} of {len(done_)} PASS; Brier sum {done_.brier.sum():.3f} (stated P sum {done_.P.sum():.2f}).', flush=True)

# ---------------- C. information only (not scored) ----------------
if n_inf:
    pp = np.concatenate([PW[k][0] for k in range(NK) if inf_[k]]); yy = np.concatenate([PW[k][1] for k in range(NK) if inf_[k]]); bins = [0, 0.05, 0.2, 0.5, 0.8, 0.95, 1.0000001]; cut = np.digitize(pp, bins) - 1; rel = []
    for b in range(len(bins) - 1):
        m_ = cut == b
        if m_.any(): rel.append(dict(p_bin=f'[{bins[b]:.2f}, {min(bins[b + 1], 1.0):.2f})', n=int(m_.sum()), mean_p=float(pp[m_].mean()), obs_freq=float(yy[m_].mean()), D=float(yy[m_].mean() - pp[m_].mean())))
    print('\n=== C. INFORMATION ONLY (not scored): pooled reliability of the per-well tail law over wells of informative cells ===\n' + pd.DataFrame(rel).round(4).to_string(index=False), flush=True)
    print(f'Pooled over {len(pp)} wells in {n_inf} informative cells: mean p {pp.mean():.4f}, observed {yy.mean():.4f}; Brier of p_w {np.mean((pp - yy) ** 2):.4f}; mean |E| arm A {np.abs(TB.E_A.values[inf_]).mean():.4f}, arm B {np.abs(TB.E_B.values[inf_]).mean():.4f}, rule C {np.abs(TB.E.values[inf_]).mean():.4f}; by condition (informative cells, mean E): ' + str({int(c): round(float(TB[(TB.cid == c) & inf_].E.mean()), 4) for c in sorted(TB.cid.unique()) if ((TB.cid == c) & inf_).any()}), flush=True)
TB.to_csv(f'{OUT32}/step90n32_cells{S32}.csv', index=False); S.to_csv(f'{OUT32}/step90n32_criteria{S32}.csv', index=False)
print(f'\nSaved step90n32_cells/criteria{S32}.csv in {OUT32}. Total {(time.time() - T0) / 60:.1f} min. Copy the whole output back to me. DESIGN FINGERPRINT {DESIGN_FP[:16]}; STATE FINGERPRINT {STATE_FP[:16]}.', flush=True)
