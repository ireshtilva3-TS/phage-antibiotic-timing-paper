"""Simulator A engine: stochastic tau-leaping model of phage + antibiotic timing.

Four bacterial types (B sensitive, B_AR drug-resistant, B_VR phage-resistant,
B_AVR resistant to both), free phage, Erlang latent stages, an immune
compartment, a Hill-type decaying antibiotic, collateral sensitivity (sigma),
and double-mutant kill retention (w).

This file is the "M1 engine" of the original Colab notebooks, copied without
changes to the numerical code. The order of random-number draws inside ``sim``
is part of reproducibility: do not reorder them.

All results in the paper that come from Simulator A are results about this
model only. No laboratory data are involved.
"""
import numpy as np
from scipy.integrate import solve_ivp

# ---------- parameters ----------
def default_params(**o):
    p = dict(v=1.0, K=1e9, mu=1e-7, cost_ar=1.0, cost_vr=0.95, A=8.0, kmax=0.7, MIC=1.0, h=2,
             collateral_strength=2.0, phi=1e-9, burst=50, phage_decay=0.1, gamma=3e-6,
             s=10, r=1e4, h_immune=1e6, d=0.5, mic_fold_ar=None, pk_half_life=None)
    p.update(o); return p
Y0 = (1e6, 10, 10, 0, 1e7, 1e5)                       # B, B_AR, B_VR, B_AVR, V, I
def hill(A, p, mic): return p['kmax'] * A**p['h'] / (A**p['h'] + mic**p['h'])

def sample_params(S, seed=0):                          # global-sweep sampler (log-uniform 'lu', else uniform)
    rng = np.random.default_rng(seed)
    lu = lambda lo, hi: np.exp(rng.uniform(np.log(lo), np.log(hi), S))
    return dict(kmax=lu(0.5, 10.0), A=lu(0.5, 8.0), half_life=lu(1.5, 12.0), sigma=rng.uniform(1.0, 3.0, S),
                phi=lu(3e-10, 3e-9), burst=rng.uniform(20, 150, S), latent=rng.uniform(0.25, 1.0, S),
                decay=lu(0.05, 0.3), mu=lu(1e-9, 1e-6), gamma=lu(1e-6, 1e-5), V0=lu(1e6, 1e8))
def hours_above_MIC(P): return np.clip(P['half_life'] * np.log2(np.maximum(P['A'], 1e-9)), 0, None)
def from_p(p, V0=None):                                # default_params dict -> 1-set batch dict for sim()
    hl = np.inf if p.get('pk_half_life') is None else p['pk_half_life']
    return {k: np.array([x], float) for k, x in dict(kmax=p['kmax'], A=p['A'], half_life=hl, sigma=p['collateral_strength'],
            phi=p['phi'], burst=p['burst'], latent=0.5, decay=p['phage_decay'], mu=p['mu'], gamma=p['gamma'],
            V0=Y0[4] if V0 is None else V0).items()}

# ---------- unified stochastic engine (tau-leaping; replaces all simulate*/simulate_batch* variants) ----------
def sim(P, delay, R=16, t_max=120.0, tau=0.005, seed=0, stages=4, latent=True, w=1.0, mic_fold_ar=None,
        B0=1e6, BA0=10, BV0=10, I0=1e5, block_BA=False, block_BV=False, infected_kill=False, eps=0.0,
        const=None, detail=False, record_every=None):
    """P: dict of per-set arrays (see sample_params; half_life=inf -> constant drug). R replicates per set.
    latent=False -> instant burst (paper model). w: double-mutant kill = w*kVR+(1-w)*kAR. mic_fold_ar=None -> kAR=0.
    eps: antibiotic suppression of burst (bm=1-eps*A/(A+MIC)). Returns dict(P=clear prob per set, ...)."""
    c0 = dict(v=1.0, K=1e9, cost_ar=1.0, cost_vr=0.95, MIC=1.0, h=2, s=10.0, r=1e4, h_im=1e6, d=0.5)
    if const: c0.update(const)
    v, K, cost_ar, cost_vr, MIC, h = (c0[k] for k in ('v', 'K', 'cost_ar', 'cost_vr', 'MIC', 'h'))
    s_i, r_i, h_im, d_i = c0['s'], c0['r'], c0['h_im'], c0['d']
    rng = np.random.default_rng(seed)
    S = len(P['kmax']); M = S * R
    X = {k: np.repeat(np.asarray(x, dtype=float), R) for k, x in P.items()}
    ke = np.log(2) / X['half_life']
    B = np.full(M, B0, dtype=np.int64); BA = np.full(M, BA0, dtype=np.int64)
    BV = np.full(M, BV0, dtype=np.int64); BAV = np.zeros(M, dtype=np.int64)
    V = X['V0'].astype(np.int64); I = np.full(M, I0)
    E = np.zeros((stages, M), dtype=np.int64); srate = stages / X['latent']
    traj = []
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
            dead = rng.poisson((v * c * crowd + gI + k) * Xf * tau)
            inf = rng.poisson(X['phi'] * Vf * Xf * tau) if ps else np.zeros(M, dtype=np.int64)
            loss = dead + inf
            if np.any(loss > Xc):                                  # never remove more cells than exist
                sc = np.where(loss > Xc, Xc / np.maximum(loss, 1), 1.0)
                dead = np.floor(dead * sc).astype(np.int64); inf = np.floor(inf * sc).astype(np.int64)
            inf_total += inf
            new.append(Xc + birth - dead - inf)
        Bn, BAn, BVn, BAVn = new
        m1 = np.minimum(rng.poisson(X['mu'] * Bn.astype(float) * tau), Bn)           # B  -> B_AR
        m2 = np.minimum(rng.poisson(X['mu'] * Bn.astype(float) * tau), Bn - m1)      # B  -> B_VR
        m3 = np.minimum(rng.poisson(X['mu'] * BAn.astype(float) * tau), BAn)         # B_AR -> B_AVR
        m4 = np.minimum(rng.poisson(X['mu'] * BVn.astype(float) * tau), BVn)         # B_VR -> B_AVR
        if block_BA: m3 = m3 * 0
        if block_BV: m4 = m4 * 0
        B, BA, BV, BAV = Bn - m1 - m2, BAn + m1 - m3, BVn + m2 - m4, BAVn + m3 + m4
        if latent:
            moves = [np.minimum(rng.poisson(srate * E[j].astype(float) * tau), E[j]) for j in range(stages)]
            for j in range(stages):
                E[j] -= moves[j]
                if j + 1 < stages: E[j + 1] += moves[j]
            if infected_kill and np.any(kB > 0):
                frac = B / np.maximum(B + BA, 1)
                for j in range(stages):
                    E[j] -= np.minimum(rng.poisson(kB * frac * E[j].astype(float) * tau), E[j])
            E[0] += inf_total
            bm = 1.0 - eps * A / (A + MIC)
            released = np.rint(X['burst'] * bm * moves[-1]).astype(np.int64)
            V = np.maximum(V - inf_total + released - rng.poisson(X['decay'] * Vf * tau), 0)
        else:
            V = np.maximum(V + np.rint((X['burst'] - 1) * inf_total).astype(np.int64) - rng.poisson(X['decay'] * Vf * tau), 0)
        N = B + BA + BV + BAV
        I = I + tau * (s_i + r_i * N / (N + h_im) - d_i * I)
        if record_every and step % record_every == 0: traj.append((t, N.copy(), V.copy()))
    failed = (B + BA + BV + BAV) > 0
    rs = lambda a: a.reshape(S, R).mean(axis=1)
    out = dict(P=1 - rs(failed.astype(float)), cleared=~failed, traj=traj)
    if detail:
        dom = np.argmax(np.stack([B, BA, BV, BAV]), axis=0)            # 0=B 1=B_AR 2=B_VR 3=B_AVR
        out.update(B=B, BA=BA, BV=BV, BAV=BAV, V=V,
                   fail_B=rs((failed & (dom == 0)).astype(float)), fail_BAR=rs((failed & (dom == 1)).astype(float)),
                   fail_BVR=rs((failed & (dom == 2)).astype(float)), fail_BAVR=rs((failed & (dom == 3)).astype(float)))
    return out

def pc(p, delay, R=20, seed=0, latent_h=None, t_max=None, tau=0.01, V0=None, **kw):
    """Single default_params set -> clearance probability. latent_h=None: instant burst; else Erlang latent period (h)."""
    P = from_p(p, V0); P['latent'] = np.array([latent_h or 0.5], float)
    kw.setdefault('mic_fold_ar', p['mic_fold_ar'])
    c = dict(K=p['K'], cost_ar=p['cost_ar'], cost_vr=p['cost_vr'], MIC=p['MIC'], h=p['h'], v=p['v'], s=p['s'], r=p['r'], h_im=p['h_immune'], d=p['d'])
    return sim(P, delay, R=R, t_max=delay + 150 if t_max is None else t_max, tau=tau, seed=seed,
               latent=latent_h is not None, const=c, **kw)

# ---------- deterministic ODEs ----------
def ode_rhs(t, y, p, delay):                                      # instant burst; optional finite MIC for B_AR
    A = p['A'] if t >= delay else 0.0
    B, BA, BV, BAV, V, I = y
    N = B + BA + BV + BAV; g = p['v'] * (1 - N / p['K'])
    kB = hill(A, p, p['MIC']); kVR = kB * p['collateral_strength']
    kAR = 0.0 if p['mic_fold_ar'] is None else hill(A, p, p['MIC'] * p['mic_fold_ar'])
    mu, phi, gam = p['mu'], p['phi'], p['gamma']
    return [g*B - mu*B - phi*B*V - kB*B - gam*I*B,
            g*p['cost_ar']*BA + mu*B - phi*BA*V - kAR*BA - gam*I*BA,
            g*p['cost_vr']*BV + mu*B - kVR*BV - gam*I*BV,
            g*p['cost_ar']*p['cost_vr']*BAV + mu*(BA+BV) - kVR*BAV - gam*I*BAV,
            (p['burst']-1)*phi*(B+BA)*V - p['phage_decay']*V,
            p['s'] + p['r']*N/(N + p['h_immune']) - p['d']*I]
ode_rhs_paper = ode_rhs                                           # identical when mic_fold_ar=None

def run_ode(p, delay, t_max=300, y0=Y0, floor=False, atol=1e-6, max_step=0.5):
    """floor=True stops at N<1 cell (extinction event; removes the 'atto-fox' regrowth artifact). Returns t, N, cleared."""
    ev = None
    if floor:
        ev = lambda t, y, pp, d: (y[0]+y[1]+y[2]+y[3]) - 1.0
        ev.terminal = True; ev.direction = -1
    sol = solve_ivp(ode_rhs, [0, t_max], list(y0), args=(p, float(delay)), method='LSODA', rtol=1e-8, atol=atol,
                    max_step=max_step, events=ev)
    return sol.t, np.clip(sol.y[:4].sum(0), 0, None), bool(floor and sol.t_events[0].size > 0)

def classify_outcome(p, delay=0.0, t_max=300):                    # 2=cleared 1=relapsing 0=chronic
    t, N, clr = run_ode(p, delay, t_max, floor=True, max_step=1.0)
    if clr: return 2
    return 1 if N[t > t_max * 0.5].min() < 500 else 0

STAGES = 4
def rhs_full(t, y, q, delay):                                     # latent Erlang stages + drug decay; q=1 set from sample_params
    B, BA, BV, BAV, V, I = y[:6]; E = y[6:6 + STAGES]
    N = B + BA + BV + BAV; g = 1.0 - N / 1e9
    if t >= delay:
        A = q['A'] * np.exp(-np.log(2) / q['half_life'] * (t - delay)); kB = q['kmax'] * A**2 / (A**2 + 1.0)
    else:
        kB = 0.0
    kVR = kB * q['sigma']; mu, phi, gam = q['mu'], q['phi'], q['gamma']
    infB, infBA = phi*B*V, phi*BA*V; sr = STAGES / q['latent']
    return [g*B - 2*mu*B - infB - kB*B - gam*I*B, g*BA + mu*B - mu*BA - infBA - gam*I*BA,
            0.95*g*BV + mu*B - mu*BV - kVR*BV - gam*I*BV, 0.95*g*BAV + mu*(BA+BV) - kVR*BAV - gam*I*BAV,
            -(infB+infBA) + q['burst']*sr*E[-1] - q['decay']*V, 10.0 + 1e4*N/(N + 1e6) - 0.5*I,
            ] + [infB + infBA - sr*E[0]] + [sr*(E[j-1] - E[j]) for j in range(1, STAGES)]
def _floor(t, y, q, d): return y[0] + y[1] + y[2] + y[3] - 1.0
_floor.terminal = True; _floor.direction = -1
def det_cleared(q, delay, t_end):                                 # deterministic-with-floor outcome for one sample_params set
    y0 = [1e6, 10, 10, 0, q['V0'], 1e5] + [0.0] * STAGES; t0 = 0.0
    if delay > 0:
        s = solve_ivp(rhs_full, [0, delay], y0, args=(q, 0.0), method='LSODA', rtol=1e-6, atol=1e-6, max_step=0.25, events=_floor)
        if s.t_events[0].size > 0: return 1
        y0 = list(s.y[:, -1]); t0 = delay
    s = solve_ivp(rhs_full, [t0, t_end], y0, args=(q, delay), method='LSODA', rtol=1e-6, atol=1e-6, max_step=0.25, events=_floor)
    return int(s.t_events[0].size > 0)

def _free_rhs(q, scale):
    phi = q['phi'] * scale; sr = STAGES / q['latent']
    def rhs(t, y):                                                # antibiotic-free model
        B, BA, BV, BAV, V, I = y[:6]; E = y[6:]
        N = B + BA + BV + BAV; g = 1 - N / 1e9; inf = phi * (B + BA) * V; mu, gam = q['mu'], q['gamma']
        return [g*B - 2*mu*B - phi*B*V - gam*I*B, g*BA + mu*B - mu*BA - phi*BA*V - gam*I*BA,
                0.95*g*BV + mu*B - mu*BV - gam*I*BV, 0.95*g*BAV + mu*(BA+BV) - gam*I*BAV,
                -inf + q['burst']*sr*E[-1] - q['decay']*V, 10 + 1e4*N/(N + 1e6) - 0.5*I,
                ] + [inf - sr*E[0]] + [sr*(E[j-1] - E[j]) for j in range(1, STAGES)]
    return phi, rhs
def control_time(q, scale=1, t_max=40.0):
    """t_c = first antibiotic-free time with phi*V >= 1/h (phage kill rate = host growth rate). Event-based."""
    phi, rhs = _free_rhs(q, scale)
    if phi * q['V0'] >= 1.0: return 0.0
    ev = lambda t, y: phi * y[4] - 1.0
    ev.terminal = True; ev.direction = 1
    sol = solve_ivp(rhs, [0, t_max], [1e6, 10, 10, 0, q['V0'], 1e5] + [0.0]*STAGES, method='LSODA', rtol=1e-6, atol=1e-6, events=ev, max_step=0.1)
    return float(sol.t_events[0][0]) if sol.t_events[0].size else t_max
def antibiotic_free(q, scale=1, t_max=40.0):
    """(t_c on 0.05 h grid, time of first peak of total bacteria) - the wet-lab proxy check (Spearman 0.97)."""
    phi, rhs = _free_rhs(q, scale)
    sol = solve_ivp(rhs, [0, t_max], [1e6, 10, 10, 0, q['V0'], 1e5] + [0.0]*STAGES, method='LSODA', rtol=1e-6, atol=1e-6,
                    t_eval=np.arange(0, t_max + 1e-9, 0.05), max_step=0.1)
    N = sol.y[:4].sum(0); ctl = np.where(phi * sol.y[4] >= 1.0)[0]; down = np.where(np.diff(N) <= 0)[0]
    return (float(sol.t[ctl[0]]) if ctl.size else t_max), (float(sol.t[down[0]]) if down.size else t_max)

# ---------- statistics / classification ----------
def wilson(k, n, z=1.96):
    ph = k / n; den = 1 + z*z/n; c = (ph + z*z/(2*n)) / den
    h = z * np.sqrt(ph*(1-ph)/n + z*z/(4*n*n)) / den
    return max(0.0, c - h), min(1.0, c + h)
def boot(x, B=1000, seed=0, fmt='.2f', sign=''):
    r = np.random.default_rng(seed); m = [x[r.integers(0, len(x), len(x))].mean() for _ in range(B)]
    f = lambda a: format(a, sign + fmt)
    return f"{f(x.mean())} [{f(np.percentile(m, 2.5))}, {f(np.percentile(m, 97.5))}]"
boot_ci = lambda x: boot(x, 1000, 0)                              # B=1000, seed 0, '.2f'
ci = lambda x: boot(x, 2000, 1, sign='+')                         # paired contrasts: B=2000, seed 1, '+.2f'
CATS = ['never clears', 'waiting helps', 'mixed / partial', 'waiting hurts', 'always clears']
def classify(Pm, thr=0.5):                                        # Pm: (sets, delays[0,2,5,10,20]) clearance probs
    ben = Pm[:, 1:].max(1) - Pm[:, 0]; late = Pm[:, 1:].max(1) - Pm[:, -1]
    cat = np.where(Pm.min(1) >= 0.9, 'always clears', np.where(Pm.max(1) <= 0.1, 'never clears',
          np.where(ben >= thr, 'waiting helps', np.where(Pm[:, 0] - Pm[:, 1:].min(1) >= thr, 'waiting hurts', 'mixed / partial'))))
    return cat, (ben >= thr) & (late >= thr)                      # (category, has_upper_edge)
def best_timing(Pm, margin=0.3):                                  # Pm: (sets, 3) for delays 0,5,20
    p0, p5, p20 = Pm[:, 0], Pm[:, 1], Pm[:, 2]
    cat = np.full(len(Pm), 'no clear best', dtype=object)
    cat[Pm.max(1) <= 0.1] = 'never clears'; cat[Pm.min(1) >= 0.9] = 'always clears'
    rest = cat == 'no clear best'
    cat[rest & (p0 >= np.maximum(p5, p20) + margin)] = 'early best'
    cat[rest & (p5 >= np.maximum(p0, p20) + margin)] = 'middle best'
    cat[rest & (p20 >= np.maximum(p0, p5) + margin)] = 'late best'
    return cat
