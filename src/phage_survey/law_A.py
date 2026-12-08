"""The extinction law rebuilt for Simulator A's rate structure (audit 5).

Simulator B's clearance law treats every host lineage as an independent
time-inhomogeneous birth-death process inside a mean-field environment, finds each
lineage's survival probability from the backward Kendall (Riccati) equation, and
combines them in the Poisson limit.  Here the same construction is applied to
Simulator A's own model, with A's own constants, so that nothing is fitted to A.

Environment (deterministic mean field of A's model, the same rates as ``engine.sim``):
    B, B_AR, B_VR, B_AVR, free phage V, immune I, four Erlang latent stages E1..E4.
Lineages (per cell; v = 1/h growth, crowding = N / K):
    B      birth v          death v*crowd + gamma*I + kB(t) + phi*V
    B_AR   birth c_ar*v     death c_ar*v*crowd + gamma*I + kAR(t) + phi*V
    B_VR   birth c_vr*v     death c_vr*v*crowd + gamma*I + kVR(t)
    B_AVR  birth c_vr*v     death c_vr*v*crowd + gamma*I + kAVR(t)     (c_ar = 1)
with kB = kmax A^h/(A^h+MIC^h), kAR = same with MIC*fold, kVR = sigma*kB,
kAVR = w*kVR + (1-w)*kAR, A(t) = A0 exp(-ln2 (t-delay)/half_life) for t >= delay.
Survival u_x(s) = P(a lineage of type x alive at s still has a descendant alive at T):
    du/ds = -(b-d) u + b u^2,   u(T) = 1.
Clearance: ln P = sum_x N0_x ln(1-u_x(0)) - int mu [B (u_AR+u_VR) + (B_AR+B_VR) u_AVR] dt.
T = delay + t_horizon (the survey's t_max).

Nothing here uses Simulator A's output.  Function ``law_P`` is the only entry point.
"""
import numpy as np
from scipy.integrate import solve_ivp
from numba import njit

C0 = dict(v=1.0, K=1e9, cost_ar=1.0, cost_vr=0.95, MIC=1.0, h=2, s=10.0, r=1e4, h_im=1e6, d=0.5)
STAGES = 4


def _rhs(t, y, q, delay, c, mic_fold, w):
    B, BA, BV, BAV = max(y[0], 0.0), max(y[1], 0.0), max(y[2], 0.0), max(y[3], 0.0); V, I = max(y[4], 0.0), max(y[5], 0.0)
    E = y[6:6 + STAGES]
    N = B + BA + BV + BAV; crowd = N / c['K']; g = 1.0 - crowd
    if t >= delay:
        A = q['A'] * np.exp(-np.log(2) / q['half_life'] * (t - delay)); Ah = A ** c['h']
        kB = q['kmax'] * Ah / (Ah + c['MIC'] ** c['h'])
        kAR = q['kmax'] * Ah / (Ah + (c['MIC'] * mic_fold) ** c['h'])
    else:
        kB = kAR = 0.0
    kVR = kB * q['sigma']; kAVR = w * kVR + (1 - w) * kAR
    mu, phi, gam = q['mu'], q['phi'], q['gamma']; gI = gam * I
    sr = STAGES / q['latent']; inf = phi * V * (B + BA)
    d = [g * B - 2 * mu * B - phi * V * B - kB * B - gI * B,
         c['cost_ar'] * g * BA + mu * B - mu * BA - phi * V * BA - kAR * BA - gI * BA,
         c['cost_vr'] * g * BV + mu * B - mu * BV - kVR * BV - gI * BV,
         c['cost_vr'] * g * BAV + mu * (BA + BV) - kAVR * BAV - gI * BAV,
         -inf + q['burst'] * sr * E[-1] - q['decay'] * V,
         c['s'] + c['r'] * N / (N + c['h_im']) - c['d'] * I,
         inf - sr * E[0]]
    d += [sr * (E[j - 1] - E[j]) for j in range(1, STAGES)]
    return d


def environment(q, delay, T, dt=0.01, B0=1e6, BA0=10, BV0=10, I0=1e5, mic_fold=16.0, w=1.0, const=None, floor=1.0):
    """Mean-field trajectory on the grid t_i = i*dt (states, shape (n+1, 10)).

    floor: the one-cell floor of Simulator A's deterministic comparison (``engine.det_cleared``). When the expected
    total number of host cells first falls below ``floor`` the four host densities are set to zero and the rest of
    the system (free phage, latent stages, immune compartment, antibiotic) is carried on without hosts, so the
    mean field cannot regrow from a fraction of a cell. ``floor=0`` switches this off (the literal transfer of
    Simulator B's construction). Returns (grid, states, constants, t_floor or None)."""
    c = dict(C0); c.update(const or {})
    n = int(round(T / dt)); tg = np.arange(n + 1) * dt
    y = np.array([B0, BA0, BV0, 0.0, q['V0'], I0] + [0.0] * STAGES, float)
    Y = np.zeros((n + 1, 10)); Y[0] = y
    cuts = sorted({0.0, float(delay), float(T)}); tf = None
    ev = lambda t, yy, *a: yy[0] + yy[1] + yy[2] + yy[3] - floor
    ev.terminal = True; ev.direction = -1
    i0 = 0; kseg = 0
    while kseg < len(cuts) - 1:
        a, b = cuts[kseg], cuts[kseg + 1]; ia, ib = int(round(a / dt)), int(round(b / dt))
        te = tg[ia:ib + 1]
        use_ev = (floor > 0) and (tf is None)
        sol = solve_ivp(_rhs, [a, b], y, t_eval=te, args=(q, delay, c, mic_fold, w), method='LSODA', rtol=1e-7, atol=1e-6,
                        max_step=0.25, events=ev if use_ev else None)
        m = sol.y.shape[1]; Y[ia:ia + m] = sol.y.T
        if use_ev and sol.t_events[0].size:
            tf = float(sol.t_events[0][0]); yf = sol.y_events[0][0].copy(); yf[:4] = 0.0
            kf = int(np.ceil(tf / dt - 1e-9))                       # first grid node at or after the floor
            Y[ia + m:ib + 1] = 0.0                                   # nodes after the event are re-solved below
            if kf < ib + 1:
                # carry the host-free system from the event time to the end of this segment, then on
                sol2 = solve_ivp(_rhs, [tf, b], yf, t_eval=tg[kf:ib + 1], args=(q, delay, c, mic_fold, w), method='LSODA',
                                 rtol=1e-7, atol=1e-6, max_step=0.25)
                Y[kf:kf + sol2.y.shape[1]] = sol2.y.T
                Y[kf:ib + 1, :4] = 0.0
            y = Y[ib].copy(); y[:4] = 0.0
        else:
            y = sol.y[:, -1].copy()
        kseg += 1
    return tg, np.maximum(Y, 0.0), c, tf


@njit
def _backward(b, d, h):
    """Backward Riccati in L = ln(1/u), exact over each step for piecewise-constant (b, d).
    With w = 1/u, dw/ds = a w - b (a = b - d), so over one step back
        w_new = w e^{-a h} + b (1 - e^{-a h}) / a,   i.e.  L_new = L - a h + ln(1 + b e^{-L} (e^{a h} - 1)/a),
    written with expm1/log1p so that it neither overflows nor loses precision for any sign of a.
    b, d: coefficients on the n steps (midpoint values). Returns L at the n+1 grid nodes (L[n] = 0)."""
    n = b.shape[0]; L = np.zeros(n + 1)
    for i in range(n - 1, -1, -1):
        bi = b[i]; a = bi - d[i]; Lc = L[i + 1]; ah = a * h
        if abs(ah) < 1e-7:
            g = h * (1.0 + 0.5 * ah)
        else:
            g = np.expm1(ah) / a
        L[i] = Lc - ah + np.log1p(bi * np.exp(-Lc) * g)
    return L


def law_P(q, delay, t_horizon=120.0, dt=0.01, B0=1e6, BA0=10, BV0=10, I0=1e5, mic_fold=16.0, w=1.0, const=None, floor=1.0, detail=False):
    """Predicted P(all host cells gone at T = delay + t_horizon) for one parameter set q (dict of floats)."""
    T = float(delay) + t_horizon
    tg, Y, c, tf = environment(q, delay, T, dt, B0, BA0, BV0, I0, mic_fold, w, const, floor)
    n = len(tg) - 1
    Ym = 0.5 * (Y[1:] + Y[:-1]); tm = 0.5 * (tg[1:] + tg[:-1])         # midpoint environment
    N = Ym[:, :4].sum(1); crowd = N / c['K']; V = Ym[:, 4]; I = Ym[:, 5]
    on = tm >= delay
    A = np.where(on, q['A'] * np.exp(-np.log(2) / q['half_life'] * np.maximum(tm - delay, 0.0)), 0.0)
    Ah = A ** c['h']
    kB = np.where(on, q['kmax'] * Ah / (Ah + c['MIC'] ** c['h']), 0.0)
    kAR = np.where(on, q['kmax'] * Ah / (Ah + (c['MIC'] * mic_fold) ** c['h']), 0.0)
    kVR = kB * q['sigma']; kAVR = w * kVR + (1 - w) * kAR; gI = q['gamma'] * I; pk = q['phi'] * V
    v = c['v']; ca, cv = c['cost_ar'], c['cost_vr']
    LB = _backward(np.full(n, v), v * crowd + gI + kB + pk, dt)
    LA = _backward(np.full(n, ca * v), ca * v * crowd + gI + kAR + pk, dt)
    LV = _backward(np.full(n, cv * v), cv * v * crowd + gI + kVR, dt)
    LX = _backward(np.full(n, cv * v), cv * v * crowd + gI + kAVR, dt)
    u = lambda L: np.exp(-L)
    lnq = lambda L0: np.log(max(-np.expm1(-max(L0, 1e-300)), 1e-300)) if L0 > 1e-300 else -700.0   # ln(1-u(0))
    founders = B0 * lnq(LB[0]) + BA0 * lnq(LA[0]) + BV0 * lnq(LV[0])
    mu = q['mu']; Bn, BAn, BVn = Y[:, 0], Y[:, 1], Y[:, 2]
    flux = mu * (Bn * (u(LA) + u(LV)) + (BAn + BVn) * u(LX))          # per hour at the grid nodes
    imm = np.trapezoid(flux, dx=dt) if hasattr(np, 'trapezoid') else np.trapz(flux, dx=dt)
    lnP = founders - imm
    P = float(np.exp(max(lnP, -700.0)))
    if detail:
        return dict(P=P, lnP=lnP, founders=founders, immigration=imm, uB0=float(u(LB)[0]), uA0=float(u(LA)[0]),
                    uV0=float(u(LV)[0]), uX0=float(u(LX)[0]), t_floor=tf, N_end=float(Y[-1, :4].sum()))
    return P
