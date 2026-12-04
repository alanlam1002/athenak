#!/usr/bin/env python3
"""R-304 P9(b): the debris stream's density ridge line and its width against arc length, from the prim_3d dumps
(offline, read-only). Definitions: research/notes/TDE_DEBRIS_SPEC.md §4 (the centreline = the density ridge; the
width w(s) = the FWHM of the transverse density profile; N_perp(s) = w/dx; the density along the ridge). The
cross-check of the in-run tde_stream H_z(r) (R-304 P9(a)).

Per dump (one at a time; t - t_p in [--t0, --t1], every --every-th dump):
  hole and frame: x_BH = puncture_x - frame_disp(t) (c160_coldmax.xbh, the user.hst columns); X = x - x_BH.
  energy: E = alpha0 W - beta0_H.u - 1 (-u_t - 1 in the hole frame, tde_dmde.py's definition) with the ANALYTIC trumpet
    background (tde_elliptical_orbit_ic.trumpet_background, tabulated in r_iso): u_i = psi0^4 u~^i, W = sqrt(1 +
    psi0^4 |u~|^2), u~^i = the dumped velx/y/z (the Eulerian u~^i = W v^i: frame-independent, so only beta needs the
    hole frame, and the background's beta0 is that). The matter's metric corrections are omitted (|dpsi| ~ 1e-4 near
    the remnant: E to ~1e-4, i.e. ~5% of dE = R*/r_t^2 = 2.5e-3; only the bound/unbound split right at E ~ 0 moves).
  remnant and Hill sphere: as c253_stream.py (lines 44-67): the centroid x_c of rho >= 0.01 rho_c (else of rho >= 0.01
    of the dump's rho_max outside r_BH < 3), r_H = r (M_H/3)^(1/3) iterated with the mass M_H inside it. No remnant
    (r_H -> 0, a full disruption) is allowed: the seed is then the densest stream cell.
  stream cells: rho >= --rho-min rho_c (default 1e-6, c253's lower bound; no upper bound so the dense early stream
    counts), |x - x_c| >= --excl-rh r_H (default 1), r_BH >= 3. Arms: bound (E < 0) and unbound (E >= 0) separately.
  plane: n = the stream's total angular-momentum direction sum m X x u (the orbital plane's normal; z' = X.n).
  ridge (tracing, per arm): start at p0 = x_c + max(--excl-rh r_H, 1 M) e0, e0 = the mass-weighted mean direction of the
    arm's cells within 3 r_H + 2 M of x_c (from x_c); then repeat: the slab |(x - p).T| < ds/2 with transverse distance
    < R_s from p (R_s = clip(4 w_prev, --rs-min, --rs-max)); its mass-weighted centroid c is the ridge point; the
    new tangent T = (c - c_prev)/|.| (blended 50/50 with the old one for stability); p = c + ds T. Stops when the slab
    mass < --mfrac of the arm's mass, after --nmax steps, at r_BH < 3, when T turns by > 90 deg in one step, when the
    trace returns toward its seed (closer than its start, or 3 ds inside its farthest point), or loops (within R_s/2 of
    an earlier point; c327 t_p + 961 curled back without these). The stop reason is printed per arm.
  widths at each ridge point (cells of the slab): z = (x - c).n (out of plane), w = (x - c).(T x n) (in plane):
    moment FWHM = 2.3548 sigma (mass-weighted; c253's "moment width"), and the half-maximum width of the transverse
    peak-density profile (bins of the slab's finest dx; the outermost bins with rho >= rho_peak/2) -- both reported;
    dx = the slab's mass-weighted cell size, N_perp = FWHM/dx; rho_ridge = the slab's peak rho; dm/ds = slab mass/ds.
Outputs: OUT/ridge_<run>_<dumpidx>.csv per dump (t, t_tp, arm, step, s, x, y, z, r_BH, wz_mom, wz_hm, wip_mom, wip_hm,
  dx, Nz, Nip, rho_ridge/rho_c, dmds, K/K0, Rs), OUT/ridge_<label>_summary.png (w vs s and vs r_BH per dump), and
  with --red, OUT/ridge_<label>_vs_red.png: the in-run tde_stream 2.3548 H_zL(r) (sigma -> FWHM) against the ridge's
  wz_mom binned in the same r_BH bins at the nearest red time (scripts/tde_lagstream.py's reader).

    tde_ridge.py OUT RUNDIR T_P [--label L] [--t0 50] [--t1 1e9] [--every 1] [--dt 12] [--ds 1.0] [--rho-min 1e-6]
                 [--red RUNDIR[,RUNDIR2]] [--nmax 2000] [--par DECK]
"""
import argparse, csv, glob, os, sys, time, types
import numpy as np

sys.modules.setdefault('h5py', types.ModuleType('h5py'))
sys.path.insert(0, '/lus/flare/projects/CompactBinaryMerger/tlam/athenak_tde_worktrees/riemann_frame/vis/python')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bin_convert as bc                      # noqa: E402
import re                                     # noqa: E402
import tde_elliptical_orbit_ic as ic          # noqa: E402

GAM, RC, K0, MS = 5/3, 3.24e-4, 1.2346626297e-2, 7.47e-5
FW = 2.3548


def xbh(run, parf, t):
    """x_BH(t) = puncture_x - frame_disp(t) (as c160_coldmax.xbh, with the deck given explicitly)"""
    txt = open(parf).read()
    p0 = np.array([float((re.search(rf'^\s*puncture_x{q}\s*=\s*([-+.\deE]+)', txt, re.M) or [0, 0])[1])
                   for q in (1, 2, 3)])
    f = glob.glob(f'{run}/*.user.hst')[0]
    hdr = open(f).readlines()[1]
    if 'frame_disp_x1' not in hdr:
        return p0
    h = np.loadtxt(f, ndmin=2)
    c = [int(re.search(rf'\[(\d+)\]=frame_disp_x{q}', hdr).group(1)) - 1 for q in (1, 2, 3)]
    i = np.argmin(np.abs(h[:, 0] - t))
    return p0 - h[i, c]


def trumpet_table():
    """psi0, alpha0, b(r) (beta0 = b(r) X) on a log grid in r_iso (M = 1), from the code's own port"""
    r = np.geomspace(0.05, 5.0e3, 4000)
    ps, al, bb = [], [], []
    for x in r:
        p, a, b = ic.metric_at(x, 0.0, 0.0)
        ps.append(p); al.append(a); bb.append(b[0] / x)
    lr = np.log(r)
    return lambda q: (np.interp(np.log(q), lr, ps), np.interp(np.log(q), lr, al), np.interp(np.log(q), lr, bb))


def load_dump(f, rho_floor):
    """cells with rho >= rho_floor: positions, cell size, rho, P, u~ (vectorised over MeshBlocks)"""
    P = bc.read_binary(f)
    g = np.asarray(P['mb_geometry'], float); n = P['nx1_out_mb']
    D = P['mb_data']
    rho = np.array([np.asarray(D['dens'][b]) for b in range(len(g))], dtype=float)   # (nmb, k, j, i)
    sel = rho >= rho_floor
    b, k, j, i = np.nonzero(sel)
    h = (g[b, 1] - g[b, 0]) / n
    x = g[b, 0] + (i + 0.5) * h; y = g[b, 2] + (j + 0.5) * (g[b, 3] - g[b, 2]) / n
    z = g[b, 4] + (k + 0.5) * (g[b, 5] - g[b, 4]) / n
    get = lambda q: np.array([np.asarray(D[q][bb]) for bb in range(len(g))], dtype=float)[sel]  # noqa: E731
    C = dict(x=x, y=y, z=z, h=h, rho=rho[sel], P=get('press'), ux=get('velx'), uy=get('vely'), uz=get('velz'))
    return P['time'], C


def hill(C, xb):
    """c253_stream.py's remnant and Hill sphere (lines 44-67)"""
    X = np.stack([C['x'], C['y'], C['z']], 1); m = C['m']
    rbh = np.linalg.norm(X - xb, axis=1)
    d1 = C['rho'] >= 0.01 * RC
    if not d1.any():
        out = rbh >= 3.0
        d1 = out & (C['rho'] >= 0.01 * np.where(out, C['rho'], 0).max())
    xc = (X[d1] * m[d1, None]).sum(0) / m[d1].sum(); MH = m[d1].sum()
    r = np.linalg.norm(xc - xb); dc = np.linalg.norm(X - xc, axis=1)
    rH = 0.0
    for _ in range(40):
        rH = r * (MH / 3.0) ** (1 / 3); MHn = m[dc < rH].sum()
        if abs(MHn - MH) <= 1e-10 * max(MH, 1e-300):
            break
        MH = MHn
    return xc, rH, MH, dc, rbh


def trace(Xs, m, rho, h, K, start, e0, n, a, ref, rhoc=RC):
    """ridge tracing along one arm (Xs: the arm's cells, hole-frame positions)"""
    rows = []
    T = e0 / np.linalg.norm(e0); p = start.copy(); cprev = None; wprev = 1.0; s = 0.0
    mtot = m.sum(); why = 'nmax'
    for step in range(a.nmax):
        Rs = float(np.clip(4.0 * wprev, a.rs_min, a.rs_max))
        d = Xs - p
        along = d @ T
        perp = d - along[:, None] * T
        q = (np.abs(along) < 0.5 * a.ds) & (np.einsum('ij,ij->i', perp, perp) < Rs * Rs)
        mq = m[q].sum()
        if mq < a.mfrac * mtot or q.sum() < 3:
            why = f'slab mass {mq / MS:.2e} M* (arm {mtot / MS:.2e})'; break
        c = (Xs[q] * m[q, None]).sum(0) / mq
        if np.linalg.norm(c) < 3.0:
            why = 'r_BH < 3'; break
        # c327 t_p + 961 (unbound): without these the trace curled back along the other side of the arm to the
        # remnant (a tip hook: successive < 90 deg turns). Stop on a return toward the start (the distance from the
        # seed falls below its maximum by > 3 ds,
        # or below the starting distance), or on coming within R_s of an earlier ridge point (a loop).
        dref = np.linalg.norm(c - ref)
        dmax = max([r_['dref'] for r_ in rows], default=0.0)
        if rows and (dref < rows[0]['dref'] or dref < dmax - 3.0 * a.ds):
            why = 'returning toward the seed'; break
        kback = int(3.0 * Rs / a.ds) + 2   # only points well behind along the arc
        if len(rows) > kback and min(np.linalg.norm(np.array([r_['x'], r_['y'], r_['z']]) - c)
                                     for r_ in rows[:-kback]) < 0.5 * Rs:
            why = 'loop'; break
        if cprev is not None:
            Tn = c - cprev
            if np.linalg.norm(Tn) > 0:
                Tn /= np.linalg.norm(Tn)
                if Tn @ T < 0:
                    why = 'tangent reversed'; break
                T = 0.5 * (T + Tn); T /= np.linalg.norm(T)
            s += np.linalg.norm(c - cprev)
        cprev = c
        b2 = np.cross(T, n); b2 /= np.linalg.norm(b2)
        dz = (Xs[q] - c) @ n; dw = (Xs[q] - c) @ b2; wq = m[q]
        sz = np.sqrt(max(np.average(dz ** 2, weights=wq) - np.average(dz, weights=wq) ** 2, 0.0))
        sw = np.sqrt(max(np.average(dw ** 2, weights=wq) - np.average(dw, weights=wq) ** 2, 0.0))
        hmin = h[q].min(); dxm = np.average(h[q], weights=wq)

        def hm(u):
            e = np.arange(u.min() - hmin, u.max() + 2 * hmin, hmin)
            if len(e) < 2:
                return hmin
            idx = np.clip(np.digitize(u, e) - 1, 0, len(e) - 2)
            pk = np.zeros(len(e) - 1); np.maximum.at(pk, idx, rho[q])
            ok = np.nonzero(pk >= 0.5 * pk.max())[0]
            return (ok[-1] - ok[0] + 1) * hmin
        wz_hm, wip_hm = hm(dz), hm(dw)
        wprev = max(FW * sw, FW * sz, a.rs_min / 4)
        rows.append(dict(step=step, s=s, x=c[0], y=c[1], z=c[2], r_BH=float(np.linalg.norm(c)), wz_mom=FW * sz,
                         wz_hm=wz_hm, wip_mom=FW * sw, wip_hm=wip_hm, dx=dxm, Nz=FW * sz / dxm, Nip=FW * sw / dxm,
                         rho_ridge=rho[q].max() / rhoc, dmds=mq / a.ds / MS, K=np.average(K[q], weights=wq), Rs=Rs,
                         dref=float(dref)))
        p = c + a.ds * T
    return rows, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('run'); ap.add_argument('tp', type=float)
    ap.add_argument('--label', default=None)
    ap.add_argument('--par', default=None, help='the deck (default RUNDIR/parfile.par): puncture_x*')
    ap.add_argument('--t0', type=float, default=50.0); ap.add_argument('--t1', type=float, default=1e9)
    ap.add_argument('--every', type=int, default=1); ap.add_argument('--dt', type=float, default=12.0)
    ap.add_argument('--ds', type=float, default=1.0); ap.add_argument('--rho-min', type=float, default=1e-6)
    ap.add_argument('--excl-rh', type=float, default=1.0)
    ap.add_argument('--rs-min', type=float, default=1.0); ap.add_argument('--rs-max', type=float, default=10.0)
    ap.add_argument('--mfrac', type=float, default=1e-5); ap.add_argument('--nmax', type=int, default=2000)
    ap.add_argument('--red', default=None, help='RUNDIR[,RUNDIR2] with .tde_stream.red (in-run H_z(r))')
    a = ap.parse_args()
    lab = a.label or os.path.basename(a.run.rstrip('/'))
    os.makedirs(a.out, exist_ok=True)
    met = trumpet_table()
    fs = sorted(glob.glob(f'{a.run}/bin/*.prim_3d.0*.bin'))
    if a.dt > 0:   # pre-filter on the dump index (dump i at t ~ i dt; --dt 0 reads every dump's time instead)
        fs = [f for f in fs if a.t0 - a.dt <= int(f.split('.')[-2]) * a.dt - a.tp <= a.t1 + a.dt]
    fs = fs[::a.every]
    allrows = []
    for f in fs:
        t0w = time.time()
        t, C = load_dump(f, 1e-8 * RC)
        if not (a.t0 <= t - a.tp <= a.t1):
            continue
        xb = xbh(a.run, a.par or f'{a.run}/parfile.par', t)
        C['m'] = C['rho'] * C['h'] ** 3
        xc, rH, MH, dc, rbh = hill(C, xb)
        X = np.stack([C['x'], C['y'], C['z']], 1) - xb
        r = np.maximum(np.linalg.norm(X, axis=1), 1e-6)
        psi, alp, bf = met(r)
        U = np.stack([C['ux'], C['uy'], C['uz']], 1)
        p4 = psi ** 4
        W = np.sqrt(1.0 + p4 * np.einsum('ij,ij->i', U, U))
        ul = p4[:, None] * U
        E = alp * W - bf * np.einsum('ij,ij->i', X, ul) - 1.0
        K = C['P'] / C['rho'] ** GAM / K0
        st = (C['rho'] >= a.rho_min * RC) & (dc >= a.excl_rh * rH) & (rbh >= 3.0)
        Lv = (np.cross(X[st], ul[st]) * C['m'][st, None]).sum(0)
        n = Lv / np.linalg.norm(Lv)
        xcH = xc - xb
        rows = []; stops = {}
        for arm, sel in (('bound', st & (E < 0)), ('unbound', st & (E >= 0))):
            if C['m'][sel].sum() <= 0:
                continue
            Xs, m = X[sel], C['m'][sel]
            if rH > 0:
                near = np.linalg.norm(Xs - xcH, axis=1) < 3 * rH + 2.0
                ref = xcH
            else:   # full disruption: seed at the arm's densest cell
                ref = Xs[np.argmax(C['rho'][sel])]; near = np.linalg.norm(Xs - ref, axis=1) < 2.0
            if m[near].sum() <= 0:
                near = np.ones(len(m), bool)
            e0 = ((Xs[near] - ref) * m[near, None]).sum(0)
            if np.linalg.norm(e0) == 0:
                continue
            e0 /= np.linalg.norm(e0)
            start = ref + max(a.excl_rh * rH, 1.0) * e0
            rr, why = trace(Xs, m, C['rho'][sel], C['h'][sel], K[sel], start, e0, n, a, ref)
            stops[arm] = why
            for rw in rr:
                rows.append(dict(t=t, t_tp=t - a.tp, arm=arm, **rw))
        di = f.split('.')[-2]
        if rows:
            with open(f'{a.out}/ridge_{lab}_{di}.csv', 'w', newline='') as fo:
                wr = csv.DictWriter(fo, list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
        nb = sum(1 for q in rows if q['arm'] == 'bound'); nu = len(rows) - nb
        print(f'{lab} dump {di} t-tp {t - a.tp:7.1f}: r_rem {np.linalg.norm(xcH):6.1f} r_H {rH:5.2f} M_H/M* '
              f'{MH / MS:.3f}  ridge points bound {nb} unbound {nu}  stop {stops}  ({time.time() - t0w:.0f} s)', flush=True)
        allrows += rows
        del C, X, U
    if not allrows:
        print('no ridge points'); return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tts = sorted(set(r['t_tp'] for r in allrows))
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    for it, tt in enumerate(tts):
        for arm, ls in (('bound', '-'), ('unbound', '--')):
            R = [r for r in allrows if r['t_tp'] == tt and r['arm'] == arm]
            if not R:
                continue
            g = lambda k: np.array([r[k] for r in R])  # noqa: E731
            col = f'C{it % 10}'; lb = f't-tp={tt:.0f} {arm}'
            ax[0, 0].plot(g('s'), g('wz_mom'), ls, color=col, label=lb)
            ax[0, 1].plot(g('s'), g('wip_mom'), ls, color=col, label=lb)
            ax[0, 2].semilogy(g('s'), g('rho_ridge'), ls, color=col, label=lb)
            ax[1, 0].loglog(g('r_BH'), g('wz_mom'), ls, color=col, label=lb)
            ax[1, 1].plot(g('s'), g('Nz'), ls, color=col, label=lb)
            ax[1, 2].plot(g('x'), g('y'), ls, color=col, label=lb)
    for q, tl in zip(ax.flat, ['w_z FWHM (moment) vs s', 'w_in-plane FWHM (moment) vs s', 'rho_ridge/rho_c vs s',
                               'w_z vs r_BH', 'N_perp,z = w_z/dx vs s', 'ridge in x-y (hole frame)']):
        q.set_title(tl, fontsize=10); q.grid(alpha=.3)
    for q in (ax[0, 0], ax[0, 1], ax[0, 2], ax[1, 1]):
        q.set_xlabel('s [M] (from the Hill sphere)')
    ax[1, 0].set_xlabel('r_BH [M]'); ax[1, 2].set_aspect('equal'); ax[1, 2].plot(0, 0, 'k*')
    ax[0, 0].legend(fontsize=6)
    fig.suptitle(f'{lab}: stream ridge (TDE_DEBRIS_SPEC §4)'); fig.tight_layout()
    fig.savefig(f'{a.out}/ridge_{lab}_summary.png', dpi=90); plt.close(fig)
    if a.red:
        from tde_red_dashboard import load_red
        from tde_lagstream import stream_bins
        S = load_red(a.red.split(','), 'tde_stream')
        if S is not None:
            bins = stream_bins(S)
            fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
            for jc, (c, arm) in enumerate((('b', 'bound'), ('u', 'unbound'))):
                for it, tt in enumerate(tts):
                    i = int(np.argmin(np.abs(S['time'] - a.tp - tt)))
                    rr, hh, rw, ww = [], [], [], []
                    R = [r for r in allrows if r['t_tp'] == tt and r['arm'] == arm]
                    Mc = sum(S[q + 'M'][i] for _, _, q in bins[c])
                    for lo, hi, pfx in bins[c]:
                        M = S[pfx + 'M'][i]
                        if M > 1e-4 * Mc:   # skip the near-empty bins (hot trace gas: H meaningless)
                            mu = lambda k: S[pfx + k][i] / M  # noqa: E731
                            rr.append(np.sqrt(lo * hi)); hh.append(FW * np.sqrt(max(mu('MzLzL') - mu('MzL') ** 2, 0)))
                        sel = [r for r in R if lo <= r['r_BH'] < hi]
                        if sel:
                            wt = np.array([r['dmds'] for r in sel])
                            rw.append(np.sqrt(lo * hi)); ww.append(np.average([r['wz_mom'] for r in sel], weights=wt))
                    col = f'C{it % 10}'
                    ax[jc].loglog(rr, hh, 'o-', color=col, ms=3, label=f'in-run 2.3548 H_zL t-tp={S["time"][i] - a.tp:.0f}')
                    ax[jc].loglog(rw, ww, 's--', color=col, ms=3, label=f'ridge w_z t-tp={tt:.0f}')
                ax[jc].set_title(f'{arm}: thickness FWHM, in-run (per r bin, whole bin) vs ridge'); ax[jc].legend(fontsize=6)
                ax[jc].set_xlabel('r_BH [M]')
            fig.tight_layout(); fig.savefig(f'{a.out}/ridge_{lab}_vs_red.png', dpi=90); plt.close(fig)
    print(f'wrote {a.out}/ridge_{lab}_*.csv, ridge_{lab}_summary.png')


if __name__ == '__main__':
    main()
