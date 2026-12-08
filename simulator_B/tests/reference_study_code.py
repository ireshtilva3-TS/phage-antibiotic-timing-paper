"""Reference copies of the functions exactly as they were used in the study's analysis notebooks.

The package refactors these into documented modules; the regression tests check that the
refactored code returns identical numbers. (The compiled kernels rhs_nb, env_nb and
back_nb were already self-contained in the study code and are imported unchanged.)
"""
import numpy as np
from scipy.integrate import solve_ivp

from phagetiming._kernels import back_nb, env_nb, rhs_nb

LIT_D = np.array([0.06, 0.13, 0.26, 0.50, 0.60, 0.73, 0.82, 0.98])
LIT_ADS = np.array([2.6, 2.0, 1.1, 0.81, 0.53, 0.42, 0.50, 0.52])
LIT_LAT = np.array([80., 60., 41., 36., 31., 29., 27., 27.])
LIT_BST = np.array([8., 13., 20., 33., 59., 66., 75., 89.])
PHI_FAST = LIT_ADS[-1] * 1e-9 * 60
f_ads = lambda gf: np.interp(gf, LIT_D, LIT_ADS) / LIT_ADS[-1]
f_down = lambda gf: 1.0 - 0.5 * (1.0 - gf)
f_bst = lambda gf: np.interp(gf, LIT_D, LIT_BST)
f_lat = lambda gf: np.interp(gf, LIT_D, LIT_LAT) / 60.0
LD, LADS, LLAT, LBST = LIT_D, LIT_ADS, LIT_LAT, LIT_BST
A_F = 3
DT = 0.002


def sim5(P, delay, R=1, t_max=120.0, tau=0.005, seed=0, stages=4, latent=True, w=1.0, mic_fold_ar=None,
         B0=1e6, BA0=10, BV0=10, I0=1e5, block_BA=False, block_BV=False, infected_kill=False, eps=0.0,
         const=None, detail=False, record_every=None, lag=0.0, gdep_burst=False, gdep_latent=False, gdep_kill=False,
         lit=False, phi_mode=None):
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
    failed = (B + BA + BV + BAV) > 0
    return dict(cleared=~failed, B=B, BA=BA, BV=BV, BAV=BAV, V=V)


def run_cell(c, d, wells, seed, m, zero=(), TT=72.0, TAU90=0.005):
    rng = np.random.default_rng(seed); vol = float(c['vol_mL']) * m; N0 = float(c['B0_per_mL']) * vol; S_ = wells
    one = lambda x: np.full(S_, float(x)); V0 = rng.poisson(max(float(c['moi']) * N0, 1.0), size=S_); F = int(c['founders'])
    if m >= 1.0: bv = np.full(S_, F, dtype=np.int64); ba = np.full(S_, A_F, dtype=np.int64)
    else: bv = rng.binomial(F, m, size=S_).astype(np.int64); ba = rng.binomial(A_F, m, size=S_).astype(np.int64)
    if 'F' in zero: bv[:] = 0
    if 'A' in zero: ba[:] = 0
    mu = 0.0 if 'mu' in zero else float(c['mu'])
    P = dict(kmax=one(c['kmax']), half_life=one(c['t_half']), A=one(c['dose_xMIC']), sigma=one(c['sigma']), mu=one(mu), gamma=one(0.), burst=one(50.), latent=one(0.5), phi=one(PHI_FAST / vol), V0=V0.astype(float), decay=one(0.1))
    o = sim5(P, np.full(S_, float(d)), R=1, t_max=TT, tau=TAU90, seed=seed, B0=N0, BA0=ba, BV0=bv, I0=1e5, mic_fold_ar=8, const=dict(K=1e9 * vol, cost_vr=float(c['g']), h=float(c['hill'])), lit=True, phi_mode='up')
    return o


def _trap(y, x): return float(np.trapezoid(y, x)) if hasattr(np, 'trapezoid') else float(np.trapz(y, x))


def law_curve(c, delays, S=4, T=72.0, dt=0.01, af=None):
    vol = float(c['vol_mL']); K = 1e9 * vol; N0 = float(c['B0_per_mL']) * vol; V0 = max(1.0, float(c['moi']) * N0)
    kmax = float(c['kmax']); ke = np.log(2) / float(c['t_half']); A0 = float(c['dose_xMIC']); hill = float(c['hill'])
    sg = float(c['sigma']); mu = float(c['mu']); g = float(c['g']); phi_b = PHI_FAST / vol; F = float(c['founders'])
    AF = float(A_F) if af is None else float(af); y0 = np.concatenate(([N0, AF, F, 0.0], np.zeros(S), [V0])); grid = np.arange(0.0, T + 1e-9, dt); out = []
    for d in np.atleast_1d(delays):
        d = float(d); args = (int(S), d, kmax, ke, A0, hill, sg, mu, K, g, phi_b, 0.1, LD, LADS, LLAT, LBST)
        Y = np.empty((len(grid), 5 + S)); ycur = y0.copy()
        for (a, b) in [(0.0, d), (d, T)]:
            if b <= a + 1e-12: continue
            inner = grid[(grid > a + 1e-9) & (grid < b - 1e-9)]; tg = np.concatenate(([a], inner, [b]))
            s = solve_ivp(lambda t, y: rhs_nb(t, y, *args), (a, b), ycur, t_eval=tg, method='LSODA', rtol=1e-8, atol=1e-10)
            ycur = s.y[:, -1].copy()
            for k, tt in enumerate(tg):
                j = int(round(tt / dt))
                if j < len(grid) and abs(grid[j] - tt) < 1e-9: Y[j] = s.y[:, k]
        Yc = np.maximum(Y, 0.0); Nt = Yc[:, 0] + Yc[:, 1] + Yc[:, 2] + Yc[:, 3]
        kB_t, kAR_t, phiV_t = env_nb(grid, Nt, Yc[:, 4 + S], d, kmax, ke, A0, hill, K, phi_b, LD, LADS); crowd_t = Nt / K
        s_V = np.exp(back_nb(g * crowd_t + sg * kB_t, g, dt))
        s_B = np.exp(back_nb(crowd_t + kB_t + phiV_t, 1.0, dt))
        s_A = np.exp(back_nb(crowd_t + kAR_t + phiV_t, 1.0, dt))
        lnPf = F * np.log1p(-min(s_V[0], 1 - 1e-15))
        M_mut = _trap((Yc[:, 0] + Yc[:, 1]) * mu * s_V, grid)
        lnP_B0 = N0 * np.log1p(-min(s_B[0], 1 - 1e-15)); lnP_A0 = AF * np.log1p(-min(s_A[0], 1 - 1e-15)); M_A = _trap(Yc[:, 0] * mu * s_A, grid)
        Msens = float(-(lnP_B0 + lnP_A0) + M_A)
        out.append(dict(delay=d, lnP=lnPf - M_mut - Msens, lnP_found=lnPf, M_mut=M_mut, M_sens=Msens))
    return out


def ode_times(B0n, K, phi, V0, decay=0.1, v=1.0, stages=4, t_max=72.0):
    gfun = lambda B: min(max(1.0 - B / K, 0.0), 1.0)
    def rhs(t, y):
        B, V = y[0], y[1]; E = y[2:]; gf = gfun(B); sr = stages / f_lat(gf); inf = phi * f_ads(gf) * B * V
        return np.concatenate(([v * B * (1 - B / K) - inf, -inf + f_bst(gf) * sr * E[-1] - decay * V, inf - sr * E[0]], sr * (E[:-1] - E[1:])))
    def e_take(t, y): return phi * f_ads(gfun(y[0])) * y[1] - 1.0
    def e_ctrl(t, y): return phi * f_ads(gfun(y[0])) * y[1] - v * (1.0 - y[0] / K)
    e_take.terminal = True; e_take.direction = 1; e_ctrl.terminal = False; e_ctrl.direction = 1
    y0 = np.concatenate(([B0n, V0], np.zeros(stages)))
    if e_take(0.0, y0) >= 0: return 0.0, 0.0, B0n / K, B0n / K
    c0 = e_ctrl(0.0, y0)
    s = solve_ivp(rhs, (0, t_max), y0, events=[e_take, e_ctrl], rtol=1e-6, atol=1e-9, method='LSODA')
    tk = float(s.t_events[0][0]) if s.t_events[0].size else np.inf; bk_tk = float(s.y_events[0][0][0] / K) if s.t_events[0].size else np.nan
    if c0 >= 0: return tk, 0.0, bk_tk, B0n / K
    tcv = float(s.t_events[1][0]) if s.t_events[1].size else np.inf; bk_tc = float(s.y_events[1][0][0] / K) if s.t_events[1].size else np.nan
    return tk, tcv, bk_tk, bk_tc


def surv_table(kmax, t12, A0, sigma, g, H, T):
    s = np.arange(0.0, T + 1.0, DT); A = A0 * np.exp(-np.log(2) / t12 * s); d = sigma * kmax * A**H / (A**H + 1.0)
    rho = np.cumsum(d - g) * DT; return np.cumsum(d * np.exp(rho)) * DT


def p_clear(I, g, VF, K, dly, T):
    tau = T - dly; S = 1.0 / (1.0 + I[min(int(max(tau, 0.0) / DT), len(I) - 1)]); p = np.exp(-g * dly)
    if VF / p < K: return float(np.exp(VF * (np.log(p) + np.log1p(-S) - np.log(p + S - p * S))))
    return float(np.exp(K * np.log1p(-S)))


def refined_edge(kmax, t12, A0, sg, g, H, VF, KCAP, T):
    I = surv_table(kmax, t12, A0, sg, g, H, T); fine = np.arange(0.0, 60.01, 0.05)
    pc = np.array([p_clear(I, g, VF, KCAP, d, T) for d in fine]); okk = np.where(pc >= 0.5)[0]
    if len(okk) == 0: return np.nan
    if okk[-1] >= len(fine) - 1: return np.inf
    return float(fine[okk[-1]] + (pc[okk[-1]] - 0.5) / (pc[okk[-1]] - pc[okk[-1] + 1]) * 0.05)


L = np.log
LO = np.array([1.2, L(1.5), L(1.3), 1.2, 0.70, 1.0, L(3), L(1), L(1e5), L(1e-5), L(1e-9)])
HI = np.array([4.0, L(8), L(7), 3.2, 1.00, 3.0, L(30), L(100), L(1e7), L(1e-3), L(1e-7)])


def decode(y): return dict(kmax=y[0], t_half=np.exp(y[1]), dose_xMIC=np.exp(y[2]), sigma=y[3], g=y[4], hill=y[5], founders=int(round(np.exp(y[6]))), vol_mL=np.exp(y[7]), B0_per_mL=np.exp(y[8]), moi=np.exp(y[9]), mu=np.exp(y[10]))
