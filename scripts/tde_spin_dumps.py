#!/usr/bin/env python3
"""R-304 P5 (R-302 6(a) standing): c142's self-bound remnant analysis (B row: M_rem, K_rem, Hill masses, J_rem,
J/J_breakup, Omega_rem/Omega_p; per-shell Omega/Omega_K, Omega/Omega_p) at every prim_3d dump of a run, not only at
the full-3D restarts. Read-only on the runs; login node, one dump at a time.

A prim_3d dump (mhd_w_bcc) holds rho, P and u~^i (velx..z = W v^i) but no metric. The metric is the ANALYTIC
TRUMPET BACKGROUND about x_BH(t) (tde_elliptical_orbit_ic.metric_at = the code's TrumpetIsoToAreal background,
tabulated on a log-spaced 1D radial grid and interpolated: spherically symmetric, beta0^i = beta_r(r) X^i/r), plus
the frame velocity xidot from the hst (frame_vel_x*): psi = psi0, alpha = alpha0, the stored shift beta' = beta0 +
xidot, W = sqrt(1 + psi^4 |u~|^2), v = u~/W, dM = psi^6 rho W dV. The matter's own metric correction is dropped
(argued: |delta alpha| ~ M*/R* ~ 1e-4 at the remnant; checked against c142 on a restart at the same time, --check).
x_BH(t) from the hst frame_disp columns (c160_coldmax.xbh). Cells with r_BH < 3 are dropped (as c142's rcut), and
only cells within --rball M of the densest cell outside r_BH < 3 are kept (the remnant's neighbourhood; default 40).
Proj/tde trumpet runs only: for a Kerr run use its restarts (c142_remnant.py).

    tde_spin_dumps.py OUT RUNDIR[,RUNDIR2] --tp T_P --rp R_P [--t0 -10] [--t1 1e9] [--every 1] [--label L]
                      [--rball 40] [--check RST] [--files D1,D2]
-> OUT/c142_B.csv, OUT/c142_spin.csv (c142_remnant.py's columns, one row per dump), OUT/spin_dumps.png"""
import argparse, csv, glob, os, re, sys, types
import numpy as np

sys.modules.setdefault('h5py', types.ModuleType('h5py'))
sys.path.insert(0, '/lus/flare/projects/CompactBinaryMerger/tlam/athenak_tde_worktrees/riemann_frame/vis/python')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bin_convert as bc               # noqa: E402
import c142_remnant as C               # noqa: E402
from c160_coldmax import xbh as xbh_at  # noqa: E402


def frame_vel(run, t):
    f = glob.glob(f'{run}/*.user.hst')[0]
    hdr = open(f).readlines()[1]
    if 'frame_vel_x1' not in hdr:
        return np.zeros(3)
    h = np.loadtxt(f)
    c = [int(re.search(rf'\[(\d+)\]=frame_vel_x{a}', hdr).group(1)) - 1 for a in (1, 2, 3)]
    i = np.argmin(np.abs(h[:, 0] - t))
    return h[i, c]


class Trumpet:
    """psi0, alpha0, beta_r on a log grid in r_iso (spherical symmetry of the analytic background)"""
    def __init__(self, r0=0.3, r1=2000.0, n=6000):
        import tde_elliptical_orbit_ic as ic
        self.lr = np.linspace(np.log(r0), np.log(r1), n)
        tab = np.array([ic.metric_at(np.exp(l), 0.0, 0.0) for l in self.lr], dtype=object)
        self.psi = np.array([float(x[0]) for x in tab]); self.al = np.array([float(x[1]) for x in tab])
        self.br = np.array([float(np.asarray(x[2])[0]) for x in tab])   # beta^x at (r, 0, 0) = beta_r

    def __call__(self, r):
        l = np.log(np.maximum(r, 1e-6))
        return (np.interp(l, self.lr, self.psi), np.interp(l, self.lr, self.al), np.interp(l, self.lr, self.br))


def dump_cells(f, runs, TB, rball):
    P = bc.read_binary(f); t = float(P['time'])
    run = next(r for r in runs if f.startswith(r))
    g = np.asarray(P['mb_geometry'], float); n = P['nx1_out_mb']
    xb = np.asarray(xbh_at(run, t), float); xd = frame_vel(run, t)
    # cheap pass: the densest cell outside r_BH < 3, then keep only the blocks touching the ball
    best, seed = -1.0, None
    for q in range(len(g)):
        d = np.asarray(P['mb_data']['dens'][q])
        c = [0.5 * (np.linspace(g[q, 2 * k], g[q, 2 * k + 1], n + 1)[1:] + np.linspace(g[q, 2 * k], g[q, 2 * k + 1], n + 1)[:-1]) for k in range(3)]
        zz, yy, xx = np.meshgrid(c[2], c[1], c[0], indexing='ij')
        rr = np.sqrt((xx - xb[0])**2 + (yy - xb[1])**2 + (zz - xb[2])**2)
        dd = np.where(rr >= 3.0, d, -1.0)
        i = np.unravel_index(np.argmax(dd), dd.shape)
        if dd[i] > best:
            best, seed = dd[i], np.array([xx[i], yy[i], zz[i]])
    out = {k: [] for k in ('x', 'y', 'z', 'rho', 'P', 'vx', 'vy', 'vz', 'betax', 'betay', 'betaz', 'alpha', 'dM')}
    for q in range(len(g)):
        lo, hi = g[q, 0::2], g[q, 1::2]
        if np.any(seed + rball < lo) or np.any(seed - rball > hi):
            continue
        c = [0.5 * (np.linspace(g[q, 2 * k], g[q, 2 * k + 1], n + 1)[1:] + np.linspace(g[q, 2 * k], g[q, 2 * k + 1], n + 1)[:-1]) for k in range(3)]
        zz, yy, xx = np.meshgrid(c[2], c[1], c[0], indexing='ij')
        X = np.stack([xx.ravel() - xb[0], yy.ravel() - xb[1], zz.ravel() - xb[2]])
        r = np.linalg.norm(X, axis=0)
        ds = np.sqrt((xx.ravel() - seed[0])**2 + (yy.ravel() - seed[1])**2 + (zz.ravel() - seed[2])**2)
        keep = (r >= 3.0) & (ds < rball)
        if not keep.any():
            continue
        dV = np.prod((hi - lo) / n)
        rho = np.asarray(P['mb_data']['dens'][q]).ravel()[keep]
        pr = np.asarray(P['mb_data']['press'][q]).ravel()[keep]
        u = np.stack([np.asarray(P['mb_data'][k][q]).ravel()[keep] for k in ('velx', 'vely', 'velz')])
        psi, al, br = TB(r[keep])
        p4 = psi**4
        W = np.sqrt(1.0 + p4 * (u**2).sum(0))
        v = u / W
        beta = br * X[:, keep] / r[keep] + xd[:, None]
        out['x'].append(xx.ravel()[keep]); out['y'].append(yy.ravel()[keep]); out['z'].append(zz.ravel()[keep])
        out['rho'].append(rho); out['P'].append(pr)
        out['vx'].append(v[0]); out['vy'].append(v[1]); out['vz'].append(v[2])
        out['betax'].append(beta[0]); out['betay'].append(beta[1]); out['betaz'].append(beta[2])
        out['alpha'].append(al); out['dM'].append(psi**6 * rho * W * dV)
    c = {k: np.concatenate(v) for k, v in out.items()}
    c.update(xbh=xb, xdot=xd, t=t)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('runs')
    ap.add_argument('--tp', type=float, required=True); ap.add_argument('--rp', type=float, required=True)
    ap.add_argument('--t0', type=float, default=-10.0); ap.add_argument('--t1', type=float, default=1e9)
    ap.add_argument('--every', type=int, default=1); ap.add_argument('--label', default=None)
    ap.add_argument('--rball', type=float, default=40.0); ap.add_argument('--check', default=None)
    ap.add_argument('--files', default=None, help='explicit comma list of dumps (skips the glob; reading a dump for its time is not cheap)')
    a = ap.parse_args()
    runs = a.runs.split(','); lab = a.label or os.path.basename(runs[0].rstrip('/'))
    os.makedirs(a.out, exist_ok=True)
    fs = a.files.split(',') if a.files else sorted(f for r in runs for f in glob.glob(f'{r}/bin/*.prim_3d.*.bin'))
    TB = Trumpet()
    B, prof, seen = [], [], set()
    for f in fs[::a.every]:
        c = dump_cells(f, runs, TB, a.rball)
        if not (a.t0 <= c['t'] - a.tp <= a.t1) or round(c['t'], 6) in seen:
            continue
        seen.add(round(c['t'], 6))
        row, pr = C.analyze(c, f'{lab}_{os.path.basename(f).split(".")[-2]}', a.tp, rp=a.rp)
        B.append(row); prof += pr
    if a.check:
        import tde_dmde as T
        row, _ = C.analyze(T.cells(a.check, rcut=3.0), f'{lab}_rst_check', a.tp, rp=a.rp)
        row['label'] += '(restart)'
        B.append(row)
    for name, rows in (('c142_B', B), ('c142_spin', prof)):
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(f'{a.out}/{name}.csv', 'w', newline='') as fh:
                w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    if B:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        dm = [r for r in B if not r['label'].endswith('(restart)')]
        tt = [r['t_minus_tp'] for r in dm]
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
        ax[0].plot(tt, [r['M_rem'] for r in dm], 'o-', label='M_rem/M*'); ax[0].plot(tt, [r['M_Hsc'] for r in dm], 's-', label='M_Hsc/M*')
        ax[1].plot(tt, [r['J_over_breakup'] for r in dm], 'o-', label='J_rem/J_breakup')
        ax[1].plot(tt, [r.get('Omega_rem_over_p', np.nan) for r in dm], 's-', label='Omega_rem/Omega_p')
        ax[2].plot(tt, [r['K_rem'] for r in dm], 'o-', label='<K/K0 - 1> bound set')
        for q in ax:
            q.set_xlabel('t - t_p [M]'); q.legend(fontsize=8); q.grid(alpha=.3)
        fig.suptitle(f'{lab}: self-bound remnant at the prim_3d dumps (background metric)')
        fig.tight_layout(); fig.savefig(f'{a.out}/spin_dumps.png', dpi=90); plt.close(fig)
    print(f'{lab}: {len(B)} rows -> {a.out}')


if __name__ == '__main__':
    main()
