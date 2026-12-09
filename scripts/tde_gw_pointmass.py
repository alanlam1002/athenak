#!/usr/bin/env python3
"""R-304 P8 (user 2026-12-04: "implement the remaining offline diagnostic scripts"): the point-mass (geodesic)
reference waveform of a TDE encounter, and the matter-minus-point-mass difference (the disruption's imprint on the
burst); also R-297 D5 (tde_gw.py's validation: before pericentre the matter waveform must match the point mass).

Point mass: a body of rest mass M* (--mstar; or the run's H_M at its first row, --mstar-from-run) on the geodesic
of the analytic trumpet background (hole frame, hole at the origin, G = c = M_BH = 1):
  - metric and integrator: tde_elliptical_orbit_ic.geodesic_rhs (H(x, p) with covariant p_i; dx^i/dt =
    alpha gamma^ij p_j/W - beta^i, tde_elliptical_orbit_ic.py:246-266), RK4 as tde_parabolic_orbit_ic.integrate
    (tde_parabolic_orbit_ic.py:75-88) but keeping z and p (that function returns only t, x, y, r_iso, R);
  - release state, default: tde_parabolic_orbit_ic.solve_ic(x0, r_p) (Stage A, E = 1, L^2 = 2 r_p^2/(r_p - 2);
    tde_parabolic_orbit_ic.py:45-72), released at (x0, 0, 0) relative to the hole, as the science decks;
    --deck: the deck's star_center_x* - <cfc> puncture_x* and its coordinate-mode V = star_vel_x* (star_vel_mode =
    coordinate: V = alpha0 v - beta0), converted to p_i: w = V + beta0, W = 1/sqrt(1 - psi0^4 |w|^2/alpha0^2),
    p_i = psi0^4 W w_i/alpha0 (inverting dx/dt above);
  - --kerr-track CSV (t x y z ...; the Kerr session's reference tracks, star - hole, e.g. t4_track_a0.60_tilt.csv):
    the track instead (spin pair); positions by cubic spline, velocities its derivative; t_p from the header
    ("t_p = ...") unless --tp-ref.
Moments of the point mass in tde_reductions.hpp's H-frame convention (X = x - x_BH, v the hole-frame coordinate
velocity; tde_reductions.hpp TDEMoments: Sym2d/Sym3d of D v with X, Curr = m X^a (X x v)^b): dI/dt = M (v X + X v),
dI3/dt = M (v X X + X v X + X X v), S_raw^ab = M X^a (X x v)^b; then exactly tde_gw.py's pipeline (stf2, stf3,
current2, deriv, tt_project imported from tde_gw.py; the strain/luminosity lines are tde_gw.py:115-143 applied to
both, so the conventions are identical: Thorne 1980 eq. 4.8 l = 2 mass + l = 3 mass + l = 2 current, the same
polarisation basis tde_gw.py:132-137, --qcorr M_BH/(M_BH + M*)).
The matter waveform is tde_gw.py's from the run's tde_moments .red segments (--variant D|S as tde_gw.py). The
point mass is evaluated on a fine uniform grid (--dt) and its moment derivatives interpolated onto the run's
output times; the difference waveform and its luminosity use (matter - point mass) moment derivatives.

D5 agreement (R-297): rms(h_matter - h_pm)/rms(|h_pm|) (|h| = sqrt(h+^2 + hx^2) of the observer) over t - t_p in [--d5-t0, --d5-t1] (default the run's first
time + 20 .. t_p - 50), per observer and polarisation, for the full (l <= 3) and the l = 2 mass-only strain.

    tde_gw_pointmass.py --red RUNDIR/..tde_moments.red[,SEG2...] --tp 491.1 --rp 18 --out DIR
                        [--x0 82] [--deck DECK] [--kerr-track CSV] [--mstar 7.47e-5 | --mstar-from-run]
                        [--obs 0:0,90:0] [--variant D] [--qcorr] [--dt 0.05] [--t-end T] [--label L]
Outputs: DIR/<label>_gw_pm.png (h+, hx per observer: matter, point mass, difference; luminosities and E_rad),
DIR/<label>_gw_pm.json (E_rad matter / point mass / difference, D5 metrics, peak |h|), DIR/<label>_gw_pm.npz."""
import argparse, json, math, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tde_gw as G                                     # noqa: E402
import tde_parabolic_orbit_ic as PIC                   # noqa: E402
import tde_elliptical_orbit_ic as EIC                  # noqa: E402

EPS = np.zeros((3, 3, 3))
EPS[0, 1, 2] = EPS[1, 2, 0] = EPS[2, 0, 1] = 1
EPS[0, 2, 1] = EPS[2, 1, 0] = EPS[1, 0, 2] = -1


# ---------------------------------------------------------------------------------------------- the track
def rk4_track(y0, t_end, dt):
    """RK4 of EIC.geodesic_rhs from y0 = [x, y, z, p_x, p_y, p_z]; returns t, X (n,3), V = dx/dt (n,3)."""
    n = int(round(t_end / dt)) + 1
    T = np.arange(n) * dt
    X = np.zeros((n, 3)); V = np.zeros((n, 3))
    y = list(y0)
    for k in range(n):
        d = EIC.geodesic_rhs(T[k], y)
        X[k] = y[:3]; V[k] = d[:3]
        if k == n - 1:
            break
        k1 = d
        k2 = EIC.geodesic_rhs(T[k] + 0.5 * dt, [y[i] + 0.5 * dt * k1[i] for i in range(6)])
        k3 = EIC.geodesic_rhs(T[k] + 0.5 * dt, [y[i] + 0.5 * dt * k2[i] for i in range(6)])
        k4 = EIC.geodesic_rhs(T[k] + dt, [y[i] + dt * k3[i] for i in range(6)])
        y = [y[i] + dt / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(6)]
    return T, X, V


def deck_state(deck):
    """release X (star - hole) and covariant p from a deck in star_vel_mode = coordinate."""
    txt = open(deck).read()
    blk, kv = None, {}
    for line in txt.splitlines():
        m = re.match(r'^<([^>]+)>', line)
        if m:
            blk = m.group(1); continue
        m = re.match(r'^\s*([A-Za-z0-9_]+)\s*=\s*([^#\s]+)', line)
        if m and blk:
            kv[(blk, m.group(1))] = m.group(2)
    g = lambda b, k: float(kv.get((b, k), 0.0))  # noqa: E731
    X = np.array([g('problem', f'star_center_x{i}') - g('cfc', f'puncture_x{i}') for i in (1, 2, 3)])
    V = np.array([g('problem', f'star_vel_x{i}') for i in (1, 2, 3)])
    mode = kv.get(('problem', 'star_vel_mode'), 'eulerian')
    psi0, alpha0, beta0 = EIC.metric_at(*X)
    if mode == 'coordinate':
        w = V + np.array(beta0)
        W = 1.0 / math.sqrt(1.0 - psi0 ** 4 * (w @ w) / alpha0 ** 2)
        p = psi0 ** 4 * W * w / alpha0
    else:                                              # Eulerian v^i: u^i = W v^i, p_i = psi0^4 u^i
        W = 1.0 / math.sqrt(1.0 - psi0 ** 4 * (V @ V))
        p = psi0 ** 4 * W * V
    return X, p, mode


def kerr_track(csv, dt):
    from scipy.interpolate import CubicSpline
    tp = None
    for line in open(csv):
        if line.startswith('#'):
            m = re.search(r't_p = ([0-9.]+)', line)
            if m:
                tp = float(m.group(1))
    A = np.loadtxt(csv)
    cs = CubicSpline(A[:, 0], A[:, 1:4], axis=0)
    T = np.arange(A[0, 0], A[-1, 0] + 1e-9, dt)
    return T, cs(T), cs(T, 1), tp


# ---------------------------------------------------------------------------------------------- moments
def pm_moments(X, V, m):
    """the point mass's dI/dt (raw), dI3/dt (raw), S_raw in tde_reductions.hpp's H-frame convention"""
    I1 = m * (np.einsum('ta,tb->tab', V, X) + np.einsum('ta,tb->tab', X, V))
    I3d = m * (np.einsum('ta,tb,tc->tabc', V, X, X) + np.einsum('ta,tb,tc->tabc', X, V, X)
               + np.einsum('ta,tb,tc->tabc', X, X, V))
    L = np.cross(X, V)
    Sr = m * np.einsum('ta,tb->tab', X, L)
    return I1, I3d, Sr


def derivs(t, I1, I3d, Sraw, q):
    """tde_gw.py:115-120 on tensors (the STF parts, the reduced-mass factor, the derivative orders)"""
    I1 = G.stf2(I1) * q
    I3d = G.stf3(I3d) * q
    S = G.stf2(0.5 * (Sraw + Sraw.transpose(0, 2, 1))) * q         # = tde_gw.current2
    return dict(Idd=G.deriv(I1, t, 1), Iddd=G.deriv(I1, t, 2), I3ddd=G.deriv(I3d, t, 2),
                I3dddd=G.deriv(I3d, t, 3), Sdd=G.deriv(S, t, 2), Sddd=G.deriv(S, t, 3))


def run_moments(R, variant):
    I1 = G.tensor2(R, 'H_Id_' + variant + '_')
    I3d = G.tensor3(R, 'H_I3d_' + variant + '_')
    Sraw = np.zeros((len(R['time']), 3, 3))
    for a in range(3):
        for b in range(3):
            Sraw[:, a, b] = R['H_Jq_D_' + G.AX[a] + G.AX[b]]
    return I1, I3d, Sraw


def strain(D, n, dist=1.0):
    """tde_gw.py:126-137 (h_jk, TT projection, the polarisation basis); returns h+, hx (l<=3) and h+, hx (l=2 mass)"""
    cur = np.einsum('pqj,tkp,q->tjk', EPS, D['Sdd'], n)
    cur = 0.5 * (cur + cur.transpose(0, 2, 1))
    h = (2.0 / dist) * (D['Idd'] + np.einsum('tjkl,l->tjk', D['I3ddd'], n) / 3.0 + 4.0 / 3.0 * cur)
    h2 = (2.0 / dist) * D['Idd']
    ez = n
    ex = np.cross([0, 0, 1], ez) if abs(ez[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
    ex = ex / np.linalg.norm(ex); ey = np.cross(ez, ex)
    out = []
    for hh in (h, h2):
        H = G.tt_project(hh, n)
        out.append(0.5 * (np.einsum('i,tij,j->t', ex, H, ex) - np.einsum('i,tij,j->t', ey, H, ey)))
        out.append(np.einsum('i,tij,j->t', ex, H, ey))
    return out   # hp, hx, hp_l2, hx_l2


def lum(D):
    """tde_gw.py:138-139"""
    return (np.einsum('tij,tij->t', D['Iddd'], D['Iddd']) / 5.0
            + np.einsum('tijk,tijk->t', D['I3dddd'], D['I3dddd']) / 189.0
            + 16.0 / 45.0 * np.einsum('tij,tij->t', D['Sddd'], D['Sddd']))


def interp(tq, t, A):
    sh = A.shape[1:]
    B = A.reshape(len(t), -1)
    return np.stack([np.interp(tq, t, B[:, j]) for j in range(B.shape[1])], 1).reshape((len(tq),) + sh)


def rel_l2(a, b, sel, ref):
    """rms(a - b)/rms(ref) over sel; ref = the point mass's |h| = sqrt(h+^2 + hx^2) of the same observer, so a
    polarisation that vanishes for the point mass (hx edge-on to a planar orbit) is not divided by ~0"""
    den = np.sqrt(np.mean(ref[sel] ** 2))
    return float(np.sqrt(np.mean((a[sel] - b[sel]) ** 2)) / den) if sel.sum() > 2 and den > 0 else None


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--red', default='', help='comma list of the run tde_moments .red segments (optional)')
    ap.add_argument('--tp', type=float, required=True, help="the run's t_p (the comparison's time origin)")
    ap.add_argument('--rp', type=float, default=None, help='areal periapsis for the default (Stage A) release state')
    ap.add_argument('--x0', type=float, default=82.0)
    ap.add_argument('--deck', default=None)
    ap.add_argument('--kerr-track', default=None)
    ap.add_argument('--tp-ref', type=float, default=None, help="the reference track's own t_p (Kerr track header)")
    ap.add_argument('--mstar', type=float, default=7.47e-5)
    ap.add_argument('--mstar-from-run', action='store_true')
    ap.add_argument('--obs', default='0:0,90:0', help='observer directions theta:phi in degrees')
    ap.add_argument('--variant', choices=['D', 'S'], default='D')
    ap.add_argument('--qcorr', action='store_true')
    ap.add_argument('--dt', type=float, default=0.05)
    ap.add_argument('--t-end', type=float, default=None, help='point-mass track end (default: the run end or t_p + 300)')
    ap.add_argument('--d5-t0', type=float, default=None, help='t - t_p start of the D5 window (default run start + 20)')
    ap.add_argument('--d5-t1', type=float, default=-50.0)
    ap.add_argument('--label', default='run')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = G.load(a.red.split(',')) if a.red else None
    t_end = a.t_end or ((R['time'][-1] + 5.0) if R is not None else a.tp + 300.0)
    summ = dict(label=a.label, tp=a.tp, variant=a.variant, qcorr=a.qcorr)
    # --- the point-mass track
    if a.kerr_track:
        T, X, V, tph = kerr_track(a.kerr_track, a.dt)
        tp_ref = a.tp_ref if a.tp_ref is not None else tph
        summ.update(source='kerr_track', track=a.kerr_track, tp_ref=tp_ref)
    else:
        if a.deck:
            X0, p0, mode = deck_state(a.deck)
            summ.update(source='deck', deck=a.deck, star_vel_mode=mode)
        else:
            s = PIC.solve_ic(a.x0, a.rp)
            X0, p0 = np.array([a.x0, 0.0, 0.0]), np.array([s['px'], s['py'], 0.0])
            summ.update(source='stage_A', x0=a.x0, rp=a.rp, E=s['E'], L=s['L'])
        T, X, V = rk4_track(list(X0) + list(p0), t_end, a.dt)
        Rar = np.array([EIC.trumpet_iso_to_areal(r) for r in np.linalg.norm(X, axis=1)])
        k = int(np.argmin(Rar))
        tp_ref = float(T[k])
        summ.update(X0=X0.tolist(), p0=p0.tolist(), rp_track=float(Rar[k]))
    summ['tp_track'] = tp_ref
    tpm = T - tp_ref                                     # the point mass on its own t - t_p
    m = a.mstar
    if a.mstar_from_run and R is not None:
        m = float(R['H_M'][0])
    summ['mstar'] = m
    q = 1.0 / (1.0 + m) if a.qcorr else 1.0
    Dpm = derivs(T, *pm_moments(X, V, m), q)
    Lpm = lum(Dpm)
    summ['E_rad_pm'] = float(np.trapezoid(Lpm, T))
    obs = []
    for o in a.obs.split(','):
        th, ph = (float(x) for x in o.split(':'))
        obs.append((th, ph, np.array([np.sin(np.radians(th)) * np.cos(np.radians(ph)),
                                      np.sin(np.radians(th)) * np.sin(np.radians(ph)), np.cos(np.radians(th))])))
    Hpm = {(th, ph): strain(Dpm, n) for th, ph, n in obs}
    res = dict(T=T, tpm=tpm, X=X, V=V, Lpm=Lpm)
    # --- the run and the difference
    if R is not None:
        t = R['time']; tm = t - a.tp
        Dm = derivs(t, *run_moments(R, a.variant), q)
        sel_pm = (tm >= tpm[0]) & (tm <= tpm[-1])
        t, tm = t[sel_pm], tm[sel_pm]
        Dm = {k: v[sel_pm] for k, v in Dm.items()}
        Dp = {k: interp(tm, tpm, v) for k, v in Dpm.items()}
        Dd = {k: Dm[k] - Dp[k] for k in Dm}
        Lm, Lp, Ld = lum(Dm), lum(Dp), lum(Dd)
        summ.update(E_rad_matter=float(np.trapezoid(Lm, t)), E_rad_pm_on_run=float(np.trapezoid(Lp, t)),
                    E_rad_diff=float(np.trapezoid(Ld, t)), run_t=[float(t[0]), float(t[-1])])
        d5t0 = a.d5_t0 if a.d5_t0 is not None else float(tm[0] + 20.0)
        sel = (tm >= d5t0) & (tm <= a.d5_t1)
        summ['d5_window'] = [d5t0, a.d5_t1]
        summ['d5'] = {}
        res.update(t=t, tm=tm, Lm=Lm, Lp=Lp, Ld=Ld)
        for th, ph, n in obs:
            hm, hp_ = strain(Dm, n), strain(Dp, n)
            key = f'th{th:g}_ph{ph:g}'
            names = ['hp', 'hx', 'hp_l2', 'hx_l2']
            ref = np.hypot(hp_[0], hp_[1]); ref2 = np.hypot(hp_[2], hp_[3])
            summ['d5'][key] = {nm: rel_l2(hm[i], hp_[i], sel, ref if i < 2 else ref2) for i, nm in enumerate(names)}
            summ['d5'][key]['peak_abs_h_pm'] = float(np.max(np.abs(hp_[0])))
            summ['d5'][key]['peak_abs_h_matter'] = float(np.max(np.abs(hm[0])))
            summ['d5'][key]['peak_abs_h_diff'] = float(np.max(np.abs(hm[0] - hp_[0])))
            res[f'h_{key}_matter'] = np.array(hm); res[f'h_{key}_pm'] = np.array(hp_)
    np.savez(os.path.join(a.out, f'{a.label}_gw_pm.npz'), **{k: v for k, v in res.items()})
    json.dump(summ, open(os.path.join(a.out, f'{a.label}_gw_pm.json'), 'w'), indent=1, default=float)
    # --- figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    nobs = len(obs)
    fig, ax = plt.subplots(nobs + 1, 2, figsize=(14, 3.2 * (nobs + 1)), squeeze=False)
    for i, (th, ph, n) in enumerate(obs):
        key = f'th{th:g}_ph{ph:g}'
        for j, pol in enumerate(['h+', 'hx']):
            x = ax[i, j]
            x.plot(tpm, Hpm[(th, ph)][j], 'k-', lw=1, label='point mass (l<=3)')
            if R is not None:
                x.plot(res['tm'], res[f'h_{key}_matter'][j], 'C0-', lw=1, label='matter (tde_gw)')
                x.plot(res['tm'], res[f'h_{key}_matter'][j] - res[f'h_{key}_pm'][j], 'C3-', lw=1, label='matter - pm')
                x.axvspan(*summ['d5_window'], color='0.92')
            x.set_title(f'{a.label}: {pol} D/M, observer theta={th:g} phi={ph:g}', fontsize=9)
            x.set_xlim(tpm[0] if R is None else res['tm'][0], (tpm[-1] if R is None else res['tm'][-1]))
            x.legend(fontsize=7)
    x = ax[nobs, 0]
    x.semilogy(tpm, Lpm, 'k-', label='point mass')
    if R is not None:
        x.semilogy(res['tm'], np.abs(res['Lm']), 'C0-', label='matter')
        x.semilogy(res['tm'], np.abs(res['Ld']), 'C3-', label='difference')
    x.set_title('dE/dt (l=2 mass + l=3 mass + l=2 current)', fontsize=9); x.legend(fontsize=7)
    x.set_xlabel('t - t_p [M]')
    x = ax[nobs, 1]
    x.plot(X[:, 0], X[:, 1], 'k-', lw=1, label='point-mass track (hole frame)')
    if R is not None and 'xc_x' in R:
        x.plot(R['xc_x'] - R['xBH_x'], R['xc_y'] - R['xBH_y'], 'C0--', lw=1, label='run C-frame centroid')
    x.plot([0], [0], 'ko'); x.set_aspect('equal'); x.legend(fontsize=7); x.set_title('orbit (x, y)', fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f'{a.label}_gw_pm.png'), dpi=90); plt.close(fig)
    print(json.dumps(summ, indent=1, default=float))


if __name__ == '__main__':
    main()
