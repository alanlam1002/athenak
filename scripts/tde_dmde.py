#!/usr/bin/env python3
"""T-8 / M2: debris energy distribution dM/dE from AthenaK restart files (full 3D state).

Restart layout (src/outputs/restart.cpp): header (rst_tree.read_tree) + lloc/cost lists +
data_size (size_t), then per MeshBlock (gid order) a record of data_size bytes:
  MHD conserved  [nmhd = 5 + nscalars][nout3][nout2][nout1]  (densitized by sqrt(gamma))
  B faces        x1f [nout3][nout2][nout1+1], x2f [nout3][nout2+1][nout1], x3f [...]
  ADM            [17][nout3][nout2][nout1]: gxx gxy gxz gyy gyz gzz, Kij (6), psi4,
                 alpha, betax, betay, betaz
nout = nx + 2 ng. Interior cells only.

Per cell: undensitise, recover (rho, P, W) for the ideal gas (Gamma = 5/3) by bisection
in P, then (R-002 conventions)
  E   = -u_t - 1 = alpha W - beta^i u_i - 1,  u_i = S_i/(D h)      (primary)
  E_B = -h u_t - 1                                                   (Bernoulli)
  dM  = sqrt(gamma) D dV.
Cells with r_BH < rcut are excluded. Default rcut = 0 since 2026-12-09 (R-308 item 1: the in-run
tde_dmde masks the excision itself, and a 3 M cut drops real debris in the deep encounters R66/R50);
pass --rcut 3 to reproduce analyses made before that date. The accreted mass is reported separately
(tde_tier1 M_acc_rest; the user history). E is normalised by dE = R_*/r_t^2 (geometric,
G = c = M_BH = 1).

    tde_dmde.py RST [RST ...] [--rcut 0] [--rstar R_STAR] [--rt RT] (tde_star.py: the TOV star) [--out f.npz]
"""
import argparse
import os
import re
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rst_tree as R   # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_star import R_STAR, RT, DE, dmde_scale  # noqa: E402  (R-310: the TOV star)

GAM = 5.0 / 3.0


def header(fn):
    t = R.read_tree(fn)
    with open(fn, 'rb') as f:
        head = f.read(1 << 20)
        k = head.index(b'<par_end>') + len('<par_end>')
        if head[k:k + 1] == b'\n':   # exactly the one newline the writer emits (parameter_input.cpp:792);
            k += 1                      # the int32 nmb_total that follows can itself start with 0x0a or 0x0d
        off = k + 8 + 72 + 2 * 76 + 16 + 4 + t['nmb'] * 20   # through lloc + cost lists
        f.seek(off)
        dsize, = struct.unpack('Q', f.read(8))
        t['data_off'] = off + 8
    t['dsize'] = dsize
    t['par'] = head[:k].decode(errors='ignore')
    return t


def c2p(D, Ssq, tau):
    """ideal-gas inversion: P with (Gamma-1) rho eps(P) = P; vectorised bisection"""
    lo = np.zeros_like(D)
    hi = np.maximum((GAM - 1.0) * (tau + D) * 2.0, 1e-300)
    for _ in range(80):
        P = 0.5 * (lo + hi)
        Q = tau + D + P
        v2 = np.clip(Ssq / (Q * Q), 0.0, 1.0 - 1e-15)
        W = 1.0 / np.sqrt(1.0 - v2)
        rho = D / W
        eps = (tau + D * (1.0 - W) + P * (1.0 - W * W)) / (D * W)
        f = (GAM - 1.0) * rho * eps - P
        lo = np.where(f > 0, P, lo)
        hi = np.where(f > 0, hi, P)
    P = 0.5 * (lo + hi)
    Q = tau + D + P
    v2 = np.clip(Ssq / (Q * Q), 0.0, 1.0 - 1e-15)
    W = 1.0 / np.sqrt(1.0 - v2)
    rho = D / W
    h = 1.0 + GAM / (GAM - 1.0) * P / np.maximum(rho, 1e-300)
    return rho, P, W, h


def energies(fn, rcut=3.0, nscal=1):
    c = cells(fn, rcut, nscal)
    return c['t'], c['E'], c['EB'], c['dM']


def frame_state(par, time):
    """(x_BH(t), xidot) from a restart's parameter copy. BH frame: zeros. Comoving gauge
    with <cfc> puncture_moving: x_BH = puncture_x - xi(t), with xi from the frame-controller
    state (frame_ctrl_*) or the analytic frame_vel/frame_accel."""
    def get(key, default=0.0):
        m = re.search(rf'^{key}\s*=\s*([-+.\deE]+)', par, re.M)
        return float(m.group(1)) if m else default
    moving = re.search(r'^puncture_moving\s*=\s*true', par, re.M) is not None
    ctrl = re.search(r'^frame_controller\s*=\s*true', par, re.M) is not None
    xb, xd = np.zeros(3), np.zeros(3)
    for a in range(3):
        n = str(a + 1)
        if ctrl:
            xd[a] = get('frame_ctrl_xidot' + n)
            xi = get('frame_ctrl_xi' + n) + xd[a] * (time - get('frame_ctrl_t', time))
        else:
            v0, a0 = get('frame_vel' + n), get('frame_accel' + n)
            xd[a] = v0 + a0 * time
            xi = v0 * time + 0.5 * a0 * time * time
        xb[a] = (get('puncture_x' + n) - xi) if moving else 0.0
    return xb, xd


def cells(fn, rcut=3.0, nscal=1):
    """per-cell E, E_B, dM, rho, P outside r_BH < rcut (rcut=0: all cells); also position
    (grid coordinates), Eulerian v^i, covariant u_i and the MeshBlock level above the root
    (lev), the ADM psi4 and alpha (slots 12, 13) and the coordinate cell volume dV.
    Comoving-gauge restarts: r_BH is measured from x_BH(t) (returned as xbh), and E is
    the BH-frame Killing energy, -u_t = alpha W - (beta'^i - xidot^i) u_i, since the stored
    shift beta' carries xidot (the slicing is unchanged by the frame)."""
    t = header(fn)
    nmb, root = t['nmb'], t['root']
    x1min, x2min, x3min, x1max, x2max, x3max = t['size'][:6]
    ng, nmhd = 4, 5 + nscal
    # the MeshBlock size: the first of 16, 32, 8, 64 whose record layout fits data_size (c330: 32^3)
    for nx in (16, 32, 8, 64):
        no = nx + 2 * ng
        ncc = no**3
        bsz = (no + 1) * no * no * 3
        exp = (nmhd * ncc + bsz + 17 * ncc) * 8
        if t['dsize'] >= exp and (t['dsize'] - exp) % (ncc * 8) == 0:
            break
    # base6+ restarts append <job> restart_state (nstate cell arrays) after u_adm (restart.cpp)
    if t['dsize'] < exp or (t['dsize'] - exp) % (ncc * 8):
        raise SystemExit(f'data_size {t["dsize"]} != expected {exp} + k x {ncc * 8} (nscal={nscal}?)')
    # c362: read whole groups of MeshBlocks with one sequential read (~1 GiB); a per-block np.memmap view page-faulted
    # Lustre at ~23 MB/s (R50H 00012, 524 GB). The bytes are the same; only the read pattern changes.
    rlen = t['dsize'] // 8
    kch = max(1, (1 << 30) // (rlen * 8))
    fh = open(fn, 'rb'); buf, b0 = None, -1
    ll, lev = t['ll'], t['ll'][:, 3]
    w = np.array([x1max - x1min, x2max - x2min, x3max - x3min])
    lo = np.array([x1min, x2min, x3min])
    Es, EBs, dMs, rhos, Ps = [], [], [], [], []
    Bxs, Bys, Bzs = [], [], []   # the stored shift beta'^i (grid coordinates; carries xidot)
    Xs, Ys, Zs, Vx, Vy, Vz = [], [], [], [], [], []
    Ls, Ux, Uy, Uz = [], [], [], []
    Ps4, Als, dVs = [], [], []
    s = slice(ng, ng + nx)
    ic = (np.arange(nx) + 0.5)
    xbh, xdot = frame_state(t['par'], t['time'])
    for b in range(nmb):
        if b // kch != b0:
            b0 = b // kch; n = min(kch, nmb - b0 * kch)
            fh.seek(t['data_off'] + b0 * kch * rlen * 8)
            buf = np.fromfile(fh, dtype=np.float64, count=n * rlen).reshape(n, rlen)
        rec = buf[b - b0 * kch]
        cons = rec[:nmhd * ncc].reshape(nmhd, no, no, no)[:, s, s, s]
        adm = rec[nmhd * ncc + bsz:nmhd * ncc + bsz + 17 * ncc].reshape(17, no, no, no)[:, s, s, s]
        ext = w / 2.0**lev[b]
        dx = ext / nx
        x = lo[0] + ll[b, 0] * ext[0] + ic * dx[0]
        y = lo[1] + ll[b, 1] * ext[1] + ic * dx[1]
        z = lo[2] + ll[b, 2] * ext[2] + ic * dx[2]
        Z, Y, X = np.meshgrid(z, y, x, indexing='ij')
        keep = np.sqrt((X - xbh[0])**2 + (Y - xbh[1])**2 + (Z - xbh[2])**2) >= rcut
        if rcut <= 0:
            keep = np.ones_like(X, dtype=bool)
        if not keep.any():
            continue
        g = adm[:6]
        gxx, gxy, gxz, gyy, gyz, gzz = g
        det = (gxx * (gyy * gzz - gyz * gyz) - gxy * (gxy * gzz - gyz * gxz)
               + gxz * (gxy * gyz - gyy * gxz))
        sg = np.sqrt(det)
        ixx = (gyy * gzz - gyz * gyz) / det; ixy = (gxz * gyz - gxy * gzz) / det
        ixz = (gxy * gyz - gxz * gyy) / det; iyy = (gxx * gzz - gxz * gxz) / det
        iyz = (gxy * gxz - gxx * gyz) / det; izz = (gxx * gyy - gxy * gxy) / det
        D = cons[0] / sg
        Sx, Sy, Sz = cons[1] / sg, cons[2] / sg, cons[3] / sg
        tau = cons[4] / sg
        Ssq = (ixx * Sx * Sx + iyy * Sy * Sy + izz * Sz * Sz
               + 2 * (ixy * Sx * Sy + ixz * Sx * Sz + iyz * Sy * Sz))
        ok = keep & (D > 0) & np.isfinite(tau)
        D, Ssq, tau = D[ok], Ssq[ok], np.maximum(tau[ok], 0.0)
        rho, P, W, h = c2p(D, Ssq, tau)
        alpha = adm[13][ok]
        bx, by, bz = adm[14][ok] - xdot[0], adm[15][ok] - xdot[1], adm[16][ok] - xdot[2]
        ut_neg = alpha * W - (bx * Sx[ok] + by * Sy[ok] + bz * Sz[ok]) / (D * h)
        Es.append(ut_neg - 1.0)
        EBs.append(h * ut_neg - 1.0)
        dMs.append(cons[0][ok] * dx.prod())
        rhos.append(rho); Ps.append(P)
        Xs.append(X[ok]); Ys.append(Y[ok]); Zs.append(Z[ok])
        # Eulerian 3-velocity v^i = gamma^ij u_j / W, u_j = S_j/(D h)
        uj = [Sx[ok] / (D * h), Sy[ok] / (D * h), Sz[ok] / (D * h)]
        gi = [[ixx[ok], ixy[ok], ixz[ok]], [ixy[ok], iyy[ok], iyz[ok]], [ixz[ok], iyz[ok], izz[ok]]]
        Vx.append(sum(gi[0][j] * uj[j] for j in range(3)) / W)
        Vy.append(sum(gi[1][j] * uj[j] for j in range(3)) / W)
        Vz.append(sum(gi[2][j] * uj[j] for j in range(3)) / W)
        Ux.append(uj[0]); Uy.append(uj[1]); Uz.append(uj[2])
        Ls.append(np.full(len(uj[0]), lev[b] - root))
        Ps4.append(adm[12][ok]); Als.append(alpha); dVs.append(np.full(len(alpha), dx.prod()))
        Bxs.append(adm[14][ok]); Bys.append(adm[15][ok]); Bzs.append(adm[16][ok])
    cat = np.concatenate
    return dict(t=t['time'], E=cat(Es), EB=cat(EBs), dM=cat(dMs), rho=cat(rhos), P=cat(Ps),
                par=t['par'], x=cat(Xs), y=cat(Ys), z=cat(Zs), vx=cat(Vx), vy=cat(Vy),
                vz=cat(Vz), ux=cat(Ux), uy=cat(Uy), uz=cat(Uz), lev=cat(Ls), xbh=xbh,
                psi4=cat(Ps4), alpha=cat(Als), dV=cat(dVs), betax=cat(Bxs), betay=cat(Bys),
                betaz=cat(Bzs), xdot=xdot)


def captured(c, mbh=None):
    """R-308 item 2 (as the in-run tde_dmde's hEcap, tde_reductions.hpp SchwCaptured): per cell, captured by the
    hole in Schwarzschild. e = 1 + E = -u_t; L = |X x u| (u_i covariant, X relative to x_BH); areal R = sqrt(g_xx) r
    (psi^4 = g_xx, conformally flat); inward: X . v < 0 with v^i = alpha V^i - beta_H^i the hole-frame coordinate
    velocity. Captured if L < sqrt(12) M, or e^2 >= V_max(L) and (e < 1 or inward), or R < R_max(L) and e^2 < V_max.
    mbh: the hole's mass (default: <cfc> puncture_mass of the restart's parameter copy, else 1)."""
    if mbh is None:
        m = re.search(r'^puncture_mass\s*=\s*([-+.\deE]+)', c['par'], re.M)
        mbh = float(m.group(1)) if m else 1.0
    X = c['x'] - c['xbh'][0]; Y = c['y'] - c['xbh'][1]; Z = c['z'] - c['xbh'][2]
    r = np.sqrt(X * X + Y * Y + Z * Z)
    lx = Y * c['uz'] - Z * c['uy']; ly = Z * c['ux'] - X * c['uz']; lz = X * c['uy'] - Y * c['ux']
    L = np.sqrt(lx * lx + ly * ly + lz * lz)
    R = r * np.sqrt(c['psi4'])
    vx = c['alpha'] * c['vx'] - (c['betax'] - c['xdot'][0])
    vy = c['alpha'] * c['vy'] - (c['betay'] - c['xdot'][1])
    vz = c['alpha'] * c['vz'] - (c['betaz'] - c['xdot'][2])
    inward = (X * vx + Y * vy + Z * vz) < 0.0
    e = 1.0 + c['E']; l2 = L * L; lc2 = 12.0 * mbh * mbh
    cap = ~(l2 >= lc2)
    with np.errstate(invalid='ignore', divide='ignore'):
        rmx = (l2 - L * np.sqrt(np.maximum(l2 - lc2, 0.0))) / (2.0 * mbh)
        vmx = (1.0 - 2.0 * mbh / rmx) * (1.0 + l2 / (rmx * rmx))
    over = e * e >= vmx
    cap |= (~cap) & over & ((e < 1.0) | inward)
    cap |= (l2 >= lc2) & (~over) & (R < rmx)
    return cap, mbh


def hist(E, dM, dE, edges):
    hm, _ = np.histogram(E / dE, bins=edges, weights=dM)
    return hm / dM.sum() / np.diff(edges)          # (1/M) dM/d(E/dE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rst', nargs='+')
    ap.add_argument('--rcut', type=float, default=0.0)   # R-308 item 1 (was 3.0)
    ap.add_argument('--rstar', type=float, default=R_STAR)
    ap.add_argument('--rt', type=float, default=RT)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    dE = a.rstar / a.rt**2
    edges = np.linspace(-4, 4, 81)
    res = {}
    for fn in a.rst:
        c = cells(fn, a.rcut)
        tt, E, EB, dM = c['t'], c['E'], c['EB'], c['dM']
        cap, mbh = captured(c)
        H, HB = hist(E, dM, dE, edges), hist(EB, dM, dE, edges)
        fb, fbB = dM[E < 0].sum() / dM.sum(), dM[EB < 0].sum() / dM.sum()
        core = dM[np.abs(E / dE) < 0.25].sum() / dM.sum()
        print(f'{fn.split("/")[-2]}/{fn.split("/")[-1]}: t={tt:.2f} M_in={dM.sum():.6e} '
              f'bound {fb:.4f} (Bernoulli {fbB:.4f}) |E|<0.25dE {core:.4f}')
        fcap = dM[cap].sum() / dM.sum(); fcapb = dM[cap & (E < 0)].sum() / dM.sum()
        print(f'    R-308 split (M_BH {mbh:.10g}): captured {fcap:.4e} (of it bound {fcapb:.4e}); '
              f'fallback-eligible (E<0, not captured) {fb - fcapb:.4f}; escaping {1 - fb - (fcap - fcapb):.4f}')
        Hc = np.histogram(E[cap] / dE, bins=edges, weights=dM[cap])[0] / dM.sum() / np.diff(edges)
        res[fn] = dict(t=tt, H=H, HB=HB, Hcap=Hc, fb=fb, fbB=fbB, fcap=fcap, fcapb=fcapb, M=dM.sum())
    if a.out:
        np.savez(a.out, edges=edges, dE=dE, **{f'{k}_{i}': v for i, (fn, r) in
                 enumerate(res.items()) for k, v in r.items()})


if __name__ == '__main__':
    main()
