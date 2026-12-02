#!/usr/bin/env python3
"""R-297/R-298 tests D2-type and "in-run against tde_dmde.py": recompute columns of the in-run
reductions (file_type = red; src/pgen/dyn_grmhd/tde_reductions.hpp) independently from a restart
written at the same time, with tde_dmde.cells (its own C2P from the conserved variables, so the
agreement is to the C2P tolerance, not bitwise), and print the relative differences.

Exclusion as in tde_reductions.hpp: rho < red_rho_exclude (default 100 dfloor), the zone and the
zone shell (rho below their thresholds within their radii of x_BH). The excision mask itself is
not in the restart; excised cells hold rho = dexcise < red_rho_exclude, so they drop out anyway.

    tde_red_check.py RST RUNDIR/BASENAME.tde_tier1.red [RUNDIR/BASENAME.tde_moments.red] [...tde_dmde.red]
"""
import re
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import tde_dmde as T   # noqa: E402


def red_row(fn, t):
    lab, rows = None, []
    for line in open(fn):
        if line.startswith('#  [1]'):
            lab = [m.group(1) for m in re.finditer(r'\[\d+\]=(\S+)', line)]
        elif not line.startswith('#') and line.strip():
            rows.append([float(x) for x in line.split()])
    A = np.array(rows)
    i = int(np.argmin(np.abs(A[:, 0] - t)))
    if abs(A[i, 0] - t) > 1e-9 * max(1.0, abs(t)):
        raise SystemExit(f'{fn}: no row at t = {t} (nearest {A[i, 0]})')
    return dict(zip(lab, A[i]))


def par(p, blk, key, default=None):
    m = re.search(r'<' + blk + r'>(.*?)(?=\n<|\Z)', p, re.S)
    if m:
        k = re.search(r'^\s*' + key + r'\s*=\s*(\S+)', m.group(1), re.M)
        if k:
            return k.group(1)
    return default


def main():
    rst, reds = sys.argv[1], sys.argv[2:]
    c = T.cells(rst, rcut=0.0)
    p = c['par']
    gam = float(par(p, 'mhd', 'gamma', 5/3)); kap = float(par(p, 'problem', 'kappa', 1))
    rhoc = float(par(p, 'problem', 'rhoc', 1))
    rex = float(par(p, 'problem', 'red_rho_exclude', 100 * float(par(p, 'mhd', 'dfloor', 0))))
    xb = np.asarray(c['xbh']); X = np.stack([c['x'], c['y'], c['z']], 1) - xb
    r = np.linalg.norm(X, axis=1)
    rho, P, dM = c['rho'], c['P'], c['dM']
    ex = ~(rho >= rex)
    if str(par(p, 'mhd', 'atmosphere_zone', 'false')).lower() == 'true':
        zr = float(par(p, 'mhd', 'atmosphere_zone_radius')); zrho = float(par(p, 'mhd', 'atmosphere_zone_rho'))
        ex |= (r < zr) & (rho < zrho)
        if str(par(p, 'mhd', 'atmosphere_zone_shell', 'false')).lower() == 'true':
            sr = float(par(p, 'mhd', 'atmosphere_zone_shell_radius', 2 * zr))
            ex |= (r < sr) & (rho < float(par(p, 'mhd', 'atmosphere_zone_shell_rho')))
    ok = ~ex
    K = P / rho**gam / kap
    # hole-frame coordinate velocity: alpha v_E - beta_H
    vE = np.stack([c['vx'], c['vy'], c['vz']], 1)
    bH = np.stack([c['betax'], c['betay'], c['betaz']], 1) - np.asarray(c['xdot'])
    v = c['alpha'][:, None] * vE - bH
    h = 1 + gam / (gam - 1) * P / rho
    S = np.stack([c['ux'], c['uy'], c['uz']], 1) * (dM / c['dV'] * h)[:, None]   # S_i = D h u_i (densitized)
    m = dM * ok; SdV = S * c['dV'][:, None] * ok[:, None]
    mine = {'M': m.sum(), 'M_excl': (dM * ex).sum(), 'P_x': SdV[:, 0].sum(), 'P_y': SdV[:, 1].sum(),
            'P_z': SdV[:, 2].sum(), 'L_z': (X[:, 0] * SdV[:, 1] - X[:, 1] * SdV[:, 0]).sum(),
            'M_bound_E': (m * (c['E'] < 0)).sum(), 'M_bound_EB': (m * (c['EB'] < 0)).sum()}
    for b, f in zip(['1e-3', '1e-2', '0.1', '1', '2'], [1e-3, 1e-2, 0.1, 1, 2]):
        s = ok & (rho >= f * rhoc)
        mine['M_rho_ge_' + b] = dM[s].sum()
        mine['Kmw_rho_ge_' + b] = (dM[s] * K[s]).sum() / max(dM[s].sum(), 1e-300)
    mine['rho_max'] = rho[ok].max()
    # H frame moments (a subset)
    mom = {'H_M': m.sum()}
    ax = 'xyz'
    for a in range(3):
        mom['H_DX_' + ax[a]] = (m * X[:, a]).sum()
        mom['H_P_Dv_' + ax[a]] = (m * v[:, a]).sum()
    for a, b in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]:
        mom['H_I_' + ax[a] + ax[b]] = (m * X[:, a] * X[:, b]).sum()
        mom['H_Id_D_' + ax[a] + ax[b]] = (m * (v[:, a] * X[:, b] + X[:, a] * v[:, b])).sum()
    J = np.cross(X, SdV).sum(0); Ld = np.cross(X, m[:, None] * v).sum(0)
    for a in range(3):
        mom['H_J_S_' + ax[a]] = J[a]; mom['H_L_D_' + ax[a]] = Ld[a]
    print(f'{rst}: t = {c["t"]:.6f}, cells {len(rho)}, excluded mass {(dM * ex).sum():.6e}')
    # tde_dmde: the 1D core bins [-4, 4) in 0.1 of E/dE and E_B/dE over the non-excluded cells with r >= rcut
    dmh = {}
    rs = float(par(p, 'problem', 'red_rstar', 0.677)); rt = float(par(p, 'problem', 'red_rt', 16.4))
    rcut = float(par(p, 'problem', 'red_hist_rcut', 3.0)); dE = rs / rt**2
    sel = ok & (r >= rcut)
    edges = -4 + 0.1 * np.arange(81)
    for nm, e in (('hE', c['E']), ('hEB', c['EB'])):
        hh, _ = np.histogram(e[sel] / dE, bins=edges, weights=dM[sel])
        for b in range(80):
            dmh[f'{nm}[{edges[b]:.1f},{edges[b + 1]:.1f})'] = hh[b]
    for fn in reds:
        row = red_row(fn, c['t'])
        ref = mine if 'tier1' in fn else (dmh if 'dmde' in fn else mom)
        print(f'== {fn}')
        for k, val in ref.items():
            if k in row:
                d = row[k] - val
                rel = abs(d) / max(abs(val), 1e-300)
                print(f'  {k:18s} in-run {row[k]: .12e}  offline {val: .12e}  rel {rel:.2e}')


if __name__ == '__main__':
    main()
