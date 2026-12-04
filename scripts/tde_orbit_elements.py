#!/usr/bin/env python3
"""R-304 P4(b): the remnant's orbital elements against t and its kick, from the in-run red files (offline).

Input per output time (tde_lag preferred, else tde_moments; src/pgen/dyn_grmhd/tde_reductions.hpp): the hole
position x_BH (xBH_*), the remnant centroid x_c (xc_*: the local region's D-weighted centroid, tde_moments pass A)
and v_c (vc_*: its D-weighted mean HOLE-FRAME COORDINATE velocity, v^i = alpha u~^i/W - (beta'^i - xidot^i)).
X = x_c - x_BH, V = v_c = dX/dt of the remnant's mean motion.

Schwarzschild (proj/tde runs; the analytic trumpet background, tde_elliptical_orbit_ic.metric_at = the code's
cfc_puncture.hpp TrumpetIsoToAreal / background): with gamma_ij = psi0^4 delta_ij, alpha0, beta0^i at X,
  u^t = 1/sqrt(alpha^2 - psi^4 |V + beta|^2),  u_i = psi^4 u^t (V + beta)_i,
  E = -u_t = alpha^2 u^t - beta^i u_i,   L_i = eps_ijk X^j u_k (rotations about the hole are Killing: the trumpet is
  spherically symmetric about x_BH),  L = |L|,  Q = L^2 - L_z^2 (Schwarzschild's Carter constant about z),
  cos(iota) = L_z/L; and the areal radius R_sch(|X|).
  The background only (the remnant's own field and the debris' are ignored: argued, ~M*/R* ~ 1e-4 in alpha).
Kerr (--kerr A [--theta T --phi P], the spin pair): the Kerr session's code/kerr/v3/kerr_elq.py (its tables,
  E = -u_t, L = J.s_hat, Q and Q_r from the BL equations), called on the same (t, X, V).
The kick (2601.13113's relation; the Kanpur definition): de(t) = E(t) - E(t_ref) (t_ref = --tref, default the first
  row after t_p - 50), v_kick = sign(de) sqrt(2 |de|); against the asymmetric mass loss through L1 and L2,
  dM_asym = (M_beyondL1_all - M_beyondL2_all)(t) - (same at t_ref) over the Hill-sphere mass m(<r_H) (tde_lag).
  Plus dL(t), and E, L at release (row 0) as the conservation check before the tidal interaction.

    tde_orbit_elements.py LABEL=SEG1[,SEG2]:T_P [...] --out DIR [--kerr 0.6 --theta 44.94 --phi 81.32] [--tref -50]
Outputs: DIR/orbit_elements.csv (t, t - t_p, X, V, E, L, L_z, Q, iota, R, de, v_kick, dM_asym), orbit_elements.png,
orbit_elements_summary.json."""
import argparse, csv, json, os, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tde_red_dashboard import load_red  # noqa: E402
KERR_ELQ = '/home/tlam/athenak_tde_project/code/kerr/v3/kerr_elq.py'
PY = '/opt/aurora/26.181.0/frameworks/aurora_frameworks-2026.1.0/bin/python3'


def schw_elements(X, V):
    import tde_elliptical_orbit_ic as ic
    out = []
    for x, v in zip(X, V):
        psi, al, be = ic.metric_at(*x)
        be = np.array(be, dtype=float)
        w = v + be
        p4 = psi ** 4
        a2 = al * al - p4 * np.dot(w, w)
        if not a2 > 0:
            out.append([np.nan] * 6); continue
        ut = 1.0 / np.sqrt(a2)
        ui = p4 * ut * w
        E = al * al * ut - np.dot(be, ui)
        Lv = np.cross(x, ui)
        L = np.linalg.norm(Lv)
        R = ic.trumpet_iso_to_areal(np.linalg.norm(x))
        out.append([E, L, Lv[2], L * L - Lv[2] ** 2, np.degrees(np.arccos(np.clip(Lv[2] / L, -1, 1))) if L > 0 else np.nan, R])
    return np.array(out)


def kerr_elements(t, X, V, a, th, ph, work):
    fin, fout = f'{work}_in.csv', f'{work}_out.csv'
    np.savetxt(fin, np.column_stack([t, X, V]), delimiter=',')
    cmd = [PY, KERR_ELQ, fin, fout, '--a', str(a)]
    if th is not None:
        cmd += ['--theta', str(th), '--phi', str(ph)]
    subprocess.run(cmd, check=True, capture_output=True)
    D = np.genfromtxt(fout, names=True, delimiter=None, dtype=float)
    n = D.dtype.names
    get = lambda k: D[k] if k in n else np.full(len(t), np.nan)  # noqa: E731
    # columns per kerr_elq.py: t E L Q Q_r r_BL th_BL u_x u_y u_z u^t
    return np.column_stack([get('E'), get('L'), get('L'), get('Q'), np.full(len(t), np.nan), get('r_BL')])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='LABEL=SEG1[,SEG2]:T_P')
    ap.add_argument('--out', required=True)
    ap.add_argument('--kerr', type=float, default=None)
    ap.add_argument('--theta', type=float, default=None)
    ap.add_argument('--phi', type=float, default=None)
    ap.add_argument('--tref', type=float, default=-50.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    rows, summ = [], {}
    for ir, s in enumerate(a.runs):
        lab, rest = s.split('=', 1); segs, tp = rest.rsplit(':', 1); tp = float(tp)
        dirs = segs.split(',')
        R = load_red(dirs, 'tde_lag')
        src = 'tde_lag'
        if R is None:
            R = load_red(dirs, 'tde_moments'); src = 'tde_moments'
        if R is None:
            print(f'{lab}: no tde_lag/tde_moments rows'); continue
        t = R['time']; tt = t - tp
        X = np.column_stack([R['xc_' + q] - R['xBH_' + q] for q in 'xyz'])
        V = np.column_stack([R['vc_' + q] for q in 'xyz'])
        if a.kerr is None:
            El = schw_elements(X, V)
        else:
            El = kerr_elements(t, X, V, a.kerr, a.theta, a.phi, f'{a.out}/{lab}')
        E, L, Lz, Q, inc, Rr = El.T
        iref = int(np.argmax(tt >= a.tref)) if np.any(tt >= a.tref) else 0
        de = E - E[iref]
        vk = np.sign(de) * np.sqrt(2 * np.abs(de))
        if src == 'tde_lag':
            asym = (R['M_beyondL1_all'] - R['M_beyondL2_all']) - (R['M_beyondL1_all'][iref] - R['M_beyondL2_all'][iref])
            mH = np.where(R['m_rH'] > 0, R['m_rH'], np.nan)
            dmas = asym / mH
        else:
            dmas = np.full(len(t), np.nan)
        for i in range(len(t)):
            rows.append([lab, t[i], tt[i], *X[i], *V[i], E[i], L[i], Lz[i], Q[i], inc[i], Rr[i], de[i], vk[i], dmas[i]])
        c = f'C{ir}'
        ax[0, 0].plot(tt, E - 1, c, label=lab); ax[0, 1].plot(tt, L, c, label=lab)
        ax[0, 2].plot(tt, inc if a.kerr is None else Q, c, label=lab)
        ax[1, 0].plot(tt, de, c, label=lab); ax[1, 1].plot(tt, vk, c, label=lab)
        ax[1, 2].plot(dmas, de, c + '.', ms=2, label=lab)
        summ[lab] = dict(source=src, rows=len(t), t_ref=float(tt[iref]), E0=float(E[0]), L0=float(L[0]),
                         E_ref=float(E[iref]), E_last=float(E[-1]), L_last=float(L[-1]), de_last=float(de[-1]),
                         v_kick_last=float(vk[-1]), dM_asym_last=float(dmas[-1]) if np.isfinite(dmas[-1]) else None,
                         background='Schwarzschild trumpet' if a.kerr is None else f'Kerr a={a.kerr} (kerr_elq.py)')
    for q, ttl in zip(ax.flat, ['E - 1 = -u_t - 1', 'L', 'inclination [deg]' if a.kerr is None else 'Carter Q',
                                'de = E - E(t_ref)', 'v_kick = sign(de) sqrt(2|de|)', 'de vs (dM_L1 - dM_L2)/m_H']):
        q.set_title(ttl); q.grid(alpha=.3); q.legend(fontsize=7)
    for q in list(ax[0]) + [ax[1, 0], ax[1, 1]]:
        q.set_xlabel('t - t_p [M]')
    fig.tight_layout(); fig.savefig(f'{a.out}/orbit_elements.png', dpi=90); plt.close(fig)
    with open(f'{a.out}/orbit_elements.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['run', 't', 't_minus_tp', 'X', 'Y', 'Z', 'Vx', 'Vy', 'Vz', 'E', 'L', 'L_z', 'Q', 'iota_deg', 'R',
                    'de', 'v_kick', 'dM_asym_over_mH'])
        w.writerows(rows)
    json.dump(summ, open(f'{a.out}/orbit_elements_summary.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
