#!/usr/bin/env python3
"""R-297 item 5: GW strain, radiated energy/angular momentum and the tidal spin-up from the in-run moments
(<basename>.tde_moments.red, src/pgen/dyn_grmhd/tde_reductions.hpp; G = c = M_BH = 1).

Moments are raw (not trace-free); the STF parts are taken here. Time derivatives: the first comes from the
momentum integrals (the H_Id_*, H_I3d_* columns: no differencing); higher ones by finite differences of those
(np.gradient on the output times; one smooth derivative per order). Rows on duplicate times (a restarted
segment) keep the later one.

  strain (Thorne 1980 RMP eq. 4.8, the l = 2 mass, l = 3 mass and l = 2 current terms), observer at distance
  dist (in M) along n = (sin th cos ph, sin th sin ph, cos th):
     h_jk^TT = (2/dist) [ Idd_jk + (1/3) Iddd_jkl n_l + (4/3) eps_pq(j Sdd_k)p n_q ]^TT
  with I_jk, I_jkl the STF mass moments and S_jk = STF sum D x^j (x x v)^k (the current quadrupole).
  luminosities: dE/dt = (1/5) I3_jk^2 + (1/189) I4_jkl^2 + (16/45) S3_jk^2 (overdots = derivative order),
     dJ_i/dt = (2/5) eps_ijk Idd_ja Iddd_ka (quadrupole only).
  The moments are about the hole, not the barycentre: the orbital part carries the factor M_BH/(M_BH + M*)
  (option --qcorr applies it to the H-frame moments; R-297 item 5).
  Spin-up: J_spin(t) (the C-frame local region, L_Jspin_D_* and L_Jspin_S_*) and its change normalised by
  M* sqrt(M* R*) beta^{9/2} (2212.10891 eq. 57), --mstar --rstar --beta.

    tde_gw.py RUNDIR/..tde_moments.red [more segments...] --dist 1e6 --theta 0 --phi 0 --out DIR
"""
import argparse
import os
import re
import numpy as np
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_star import R_STAR, RT, DE, dmde_scale  # noqa: E402  (R-310: the TOV star)


def load(files):
    lab, rows = None, []
    for fn in files:
        for line in open(fn):
            if line.startswith('#  [1]'):
                lab = [m.group(1) for m in re.finditer(r'\[\d+\]=(\S+)', line)]
            elif not line.startswith('#') and line.strip():
                rows.append([float(x) for x in line.split()])
    A = np.array(rows)
    # later rows win on duplicate times (restarted segments): keep the last occurrence, sorted by time
    _, idx = np.unique(A[::-1, 0], return_index=True)
    A = A[::-1][idx]
    return {k: A[:, i] for i, k in enumerate(lab)}


IJ = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
IJK = [(0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 1, 1), (0, 1, 2), (0, 2, 2), (1, 1, 1), (1, 1, 2), (1, 2, 2), (2, 2, 2)]
AX = 'xyz'


def tensor2(R, pre):
    T = np.zeros((len(R['time']), 3, 3))
    for a, b in IJ:
        T[:, a, b] = T[:, b, a] = R[pre + AX[a] + AX[b]]
    return T


def tensor3(R, pre):
    T = np.zeros((len(R['time']), 3, 3, 3))
    for a, b, c in IJK:
        v = R[pre + AX[a] + AX[b] + AX[c]]
        for p in {(a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)}:
            T[:, p[0], p[1], p[2]] = v
    return T


def stf2(T):
    tr = np.trace(T, axis1=1, axis2=2)
    return T - tr[:, None, None] * np.eye(3)[None] / 3.0


def stf3(T):
    d = np.eye(3)
    v = np.einsum('tkkj->tj', T)   # T_ijk symmetric: the trace over any pair
    return T - (np.einsum('ij,tk->tijk', d, v) + np.einsum('ik,tj->tijk', d, v)
                + np.einsum('jk,ti->tijk', d, v)) / 5.0


def current2(R, pre):
    """S_jk = STF of sum D x^j (x x v)^k (raw 9 components in the file)."""
    T = np.zeros((len(R['time']), 3, 3))
    for a in range(3):
        for b in range(3):
            T[:, a, b] = R[pre + AX[a] + AX[b]]
    T = 0.5 * (T + T.transpose(0, 2, 1))
    return stf2(T)


def deriv(y, t, n=1):
    for _ in range(n):
        y = np.gradient(y, t, axis=0, edge_order=2)
    return y


def tt_project(h, n):
    P = np.eye(3) - np.outer(n, n)
    hp = np.einsum('ia,tab,bj->tij', P, h, P)
    return hp - 0.5 * P[None] * np.einsum('tab,ab->t', hp, P)[:, None, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('red', nargs='+')
    ap.add_argument('--dist', type=float, default=1.0)
    ap.add_argument('--theta', type=float, default=0.0)
    ap.add_argument('--phi', type=float, default=0.0)
    ap.add_argument('--variant', choices=['D', 'S'], default='D', help='Idot from D v (D) or S_i/h (S)')
    ap.add_argument('--qcorr', action='store_true', help='multiply the H-frame moments by M_BH/(M_BH+M*)')
    ap.add_argument('--mstar', type=float, default=7.47e-5)
    ap.add_argument('--rstar', type=float, default=R_STAR)
    ap.add_argument('--beta', type=float, default=None, help='penetration factor r_t/r_p for the spin-up scaling')
    ap.add_argument('--out', default='.')
    a = ap.parse_args()
    R = load(a.red)
    t = R['time']
    q = 1.0 / (1.0 + a.mstar) if a.qcorr else 1.0
    I1 = stf2(deriv(tensor2(R, 'H_Id_' + a.variant + '_'), t, 0)) * q          # dI/dt (momentum form)
    I3d = stf3(tensor3(R, 'H_I3d_' + a.variant + '_')) * q                     # dI3/dt
    S = current2(R, 'H_Jq_D_') * q
    Idd, Iddd = deriv(I1, t, 1), deriv(I1, t, 2)
    I3dd, I3ddd, I3dddd = deriv(I3d, t, 1), deriv(I3d, t, 2), deriv(I3d, t, 3)
    Sdd, Sddd = deriv(S, t, 2), deriv(S, t, 3)
    th, ph = a.theta, a.phi
    n = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    eps = np.zeros((3, 3, 3))
    eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1
    eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1
    cur = np.einsum('pqj,tkp,q->tjk', eps, Sdd, n)
    cur = 0.5 * (cur + cur.transpose(0, 2, 1))
    h = (2.0 / a.dist) * (Idd + np.einsum('tjkl,l->tjk', I3ddd, n) / 3.0 + 4.0 / 3.0 * cur)
    h2 = (2.0 / a.dist) * Idd
    H, H2 = tt_project(h, n), tt_project(h2, n)
    # polarisation basis
    ez = n
    ex = np.cross([0, 0, 1], ez) if abs(ez[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
    ex = ex / np.linalg.norm(ex); ey = np.cross(ez, ex)
    hp = 0.5 * (np.einsum('i,tij,j->t', ex, H, ex) - np.einsum('i,tij,j->t', ey, H, ey))
    hx = np.einsum('i,tij,j->t', ex, H, ey)
    hp2 = 0.5 * (np.einsum('i,tij,j->t', ex, H2, ex) - np.einsum('i,tij,j->t', ey, H2, ey))
    dEdt = (np.einsum('tij,tij->t', Iddd, Iddd) / 5.0 + np.einsum('tijk,tijk->t', I3dddd, I3dddd) / 189.0
            + 16.0 / 45.0 * np.einsum('tij,tij->t', Sddd, Sddd))
    dEdt2 = np.einsum('tij,tij->t', Iddd, Iddd) / 5.0
    dJdt = 0.4 * np.einsum('ijk,tja,tka->ti', eps, Idd, Iddd)
    Erad = np.concatenate([[0.0], np.cumsum(0.5 * (dEdt[1:] + dEdt[:-1]) * np.diff(t))])
    Jrad = np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (dJdt[1:] + dJdt[:-1]) * np.diff(t)[:, None], 0)])
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, 'tde_gw.npz'), t=t, hp=hp, hx=hx, hp_l2=hp2, dEdt=dEdt, dEdt_l2=dEdt2,
             Erad=Erad, dJdt=dJdt, Jrad=Jrad, n=n, dist=a.dist, variant=a.variant)
    print(f'{len(t)} rows, t = {t[0]:.3f}..{t[-1]:.3f}; E_rad = {Erad[-1]:.4e} (l=2 mass only: '
          f'{np.trapz(dEdt2, t):.4e}); J_rad = {Jrad[-1]}')
    # spin-up (C frame, local region)
    if 'L_Jspin_D_x' in R:
        Js = np.stack([R['L_Jspin_D_' + c] for c in AX], 1)
        JsS = np.stack([R['L_Jspin_S_' + c] for c in AX], 1)
        norm = a.mstar * np.sqrt(a.mstar * a.rstar) * (a.beta ** 4.5 if a.beta else 1.0)
        np.savez(os.path.join(a.out, 'tde_spin.npz'), t=t, Jspin_D=Js, Jspin_S=JsS, norm=norm,
                 ML=R['L_M'], corr=np.stack([R['L_corr_DY_' + c] for c in AX], 1))
        dJ = Js[-1] - Js[0]
        print(f'J_spin(D): start {Js[0]}, end {Js[-1]}; |dJ|/norm = {np.linalg.norm(dJ) / norm:.4e}'
              f'{"" if a.beta else " (no --beta: norm without beta^4.5)"}')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
        ax[0].plot(t, hp * a.dist, label='h+ D (l<=3)'); ax[0].plot(t, hp2 * a.dist, '--', label='h+ D (l=2 mass)')
        ax[0].plot(t, hx * a.dist, label='hx D'); ax[0].legend(); ax[0].set_ylabel('h D / M')
        ax[1].semilogy(t, np.abs(dEdt), label='dE/dt'); ax[1].semilogy(t, np.abs(dEdt2), '--', label='l=2 mass')
        ax[1].legend(); ax[1].set_ylabel('dE/dt')
        if 'L_Jspin_D_x' in R:
            for i, c in enumerate(AX):
                ax[2].plot(t, (Js[:, i] - Js[0, i]) / norm, label=f'dJspin_{c} (D)')
            ax[2].legend(); ax[2].set_ylabel(r'$\Delta J_{spin}/(M_*\sqrt{M_*R_*}\beta^{9/2})$')
        ax[2].set_xlabel('t [M]')
        fig.tight_layout(); fig.savefig(os.path.join(a.out, 'tde_gw.png'), dpi=120)
    except ImportError:
        pass


if __name__ == '__main__':
    main()
