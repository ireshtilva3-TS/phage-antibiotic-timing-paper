import numpy as np
LIT_D   = np.array([0.06, 0.13, 0.26, 0.50, 0.60, 0.73, 0.82, 0.98])
LIT_ADS = np.array([2.6, 2.0, 1.1, 0.81, 0.53, 0.42, 0.50, 0.52])
LIT_LAT = np.array([80., 60., 41., 36., 31., 29., 27., 27.])
LIT_BST = np.array([8., 13., 20., 33., 59., 66., 75., 89.])
PHI_FAST = LIT_ADS[-1] * 1e-9 * 60
f_ads = lambda gf: np.interp(gf, LIT_D, LIT_ADS) / LIT_ADS[-1]
f_down = lambda gf: 1.0 - 0.5 * (1.0 - gf)
f_bst = lambda gf: np.interp(gf, LIT_D, LIT_BST)
f_lat = lambda gf: np.interp(gf, LIT_D, LIT_LAT) / 60.0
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
