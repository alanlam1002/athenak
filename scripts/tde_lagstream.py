#!/usr/bin/env python3
"""Offline reader for the R-304 in-run reductions tde_stream (P9(a): the stream's thickness profile) and tde_lag
(P4(a): the remnant's Hill sphere and L1/L2 fluxes); src/pgen/dyn_grmhd/tde_reductions.hpp is authoritative for
the columns. Read-only on the runs. One or more runs (LABEL=SEG1[,SEG2]:T_P), overlaid at matched t - t_p, so the
1/32 vs 1/64 pair is the convergence test of R-304 P9(c).

stream, per run, class (b = bound E < 0, u = unbound), radial bin, output time:
  M, <r>, H_z0 = sqrt(<z0^2> - <z0>^2) (about the initial orbit's plane), H_zL (about the debris' L plane),
  W = sqrt(<w^2> - <w>^2) (in-plane transverse width about the bin's ridge direction), <K/K0>; the angle nL vs n0.
  Bins with M < --mmin (default 1e-6 of the run's mass in the range) are blank.
lag: r_H (status 0 self-consistent / 1 key / 2 none), m(<r_H), M_Hill, M_bound_Hill; L1/L2 outward/inward rest-mass
  rates and their time integrals (trapezoid over the output cadence), and the exact cross-check
  d/dt M_beyondL{1,2} (disc cylinder) against Fout - Fin of the same plane (they agree only to the slab's
  thin-shell error and the plane's motion; reported, not asserted).

    tde_lagstream.py c340_32=/path/P32:459.8 c340_64=/path/P64:459.8 --out DIR [--times 50,100,150]
                     [--mmin 1e-6] [--class b,u]
Outputs: DIR/stream_Hz.png (H_z0, H_zL, W against r at the times; one column per class), stream_Hz_ratio.png (run k /
run 0 at matched times and bins: the convergence ratio), lag.png, lagstream_summary.json."""
import argparse, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_red_dashboard import load_red  # noqa: E402


def stream_bins(R):
    """{class: [(lo, hi, prefix), ...]} from the column names 'b07[lo,hi)_M'"""
    out = {'b': [], 'u': []}
    for k in R:
        if k.endswith(')_M') and k[0] in 'bu' and '[' in k:
            p = k[:-1]
            lo, hi = p[p.index('[') + 1:p.index(')')].split(',')
            out[k[0]].append((float(lo), float(hi), p))
    for c in out:
        out[c].sort()
    return out


def stream_profile(R, i, cls, bins, mmin):
    """per bin at row i: r_mean, M, H_z0, H_zL, W, K"""
    rows = []
    for lo, hi, p in bins[cls]:
        M = R[p + 'M'][i]
        if not (M > mmin):
            rows.append([np.sqrt(lo * hi), M] + [np.nan] * 4)
            continue
        mu = lambda q: R[p + q][i] / M  # noqa: E731
        var = lambda a, b: max(mu(b) - mu(a) ** 2, 0.0)  # noqa: E731
        rows.append([mu('Mr'), M, np.sqrt(var('Mz0', 'Mz0z0')), np.sqrt(var('MzL', 'MzLzL')),
                     np.sqrt(var('Mw', 'Mww')), mu('MK')])
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='LABEL=SEG1[,SEG2]:T_P')
    ap.add_argument('--out', required=True)
    ap.add_argument('--times', default='50,100,150')
    ap.add_argument('--mmin', type=float, default=1e-6, help='relative to the run mass in the radial range')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = []
    for s in a.runs:
        lab, rest = s.split('=', 1)
        segs, tp = rest.rsplit(':', 1)
        dirs = segs.split(',')
        runs.append(dict(label=lab, tp=float(tp), S=load_red(dirs, 'tde_stream'), L=load_red(dirs, 'tde_lag')))
    times = [float(x) for x in a.times.split(',')]
    summ = {}
    # ---- stream
    fig, ax = plt.subplots(3, 2, figsize=(13, 12), sharex=True)
    prof = {}
    for ir, r in enumerate(runs):
        S = r['S']
        if S is None:
            continue
        bins = stream_bins(S)
        tt = S['time'] - r['tp']
        summ[r['label']] = dict(stream_rows=len(tt), t_range=[float(tt.min()), float(tt.max())])
        ang = np.degrees(np.arccos(np.clip(S['nL_x'] * S['n0_x'] + S['nL_y'] * S['n0_y'] + S['nL_z'] * S['n0_z'], -1, 1)))
        summ[r['label']]['angle_nL_n0_last_deg'] = float(ang[-1])
        for it, t in enumerate(times):
            i = int(np.argmin(np.abs(tt - t)))
            if abs(tt[i] - t) > 1.0:
                continue
            for jc, c in enumerate(['b', 'u']):
                Mtot = sum(S[p + 'M'][i] for _, _, p in bins[c])
                P = stream_profile(S, i, c, bins, a.mmin * max(Mtot, 1e-300))
                prof[(r['label'], t, c)] = P
                ls = ['-', '--', ':', '-.'][ir % 4]
                col = f'C{it}'
                lab = f'{r["label"]} t-tp={tt[i]:.0f}'
                ax[0, jc].loglog(P[:, 0], P[:, 2], ls, color=col, label=lab)
                ax[1, jc].loglog(P[:, 0], P[:, 3], ls, color=col, label=lab)
                ax[2, jc].loglog(P[:, 0], P[:, 4], ls, color=col, label=lab)
                summ[r['label']][f'{c}_t{t:g}'] = dict(r=P[:, 0].tolist(), M=P[:, 1].tolist(), Hz0=P[:, 2].tolist(),
                                                       HzL=P[:, 3].tolist(), W=P[:, 4].tolist(), K=P[:, 5].tolist())
    for jc, c in enumerate(['bound (E<0)', 'unbound']):
        ax[0, jc].set_title(f'{c}: H_z about the initial orbit plane')
        ax[1, jc].set_title(f'{c}: H_z about the debris L plane')
        ax[2, jc].set_title(f'{c}: in-plane transverse width W')
        ax[2, jc].set_xlabel('r [M]')
        for q in range(3):
            ax[q, jc].set_ylabel('[M]'); ax[q, jc].grid(alpha=.3)
        ax[0, jc].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f'{a.out}/stream_Hz.png', dpi=90); plt.close(fig)
    # ---- convergence ratio run k / run 0 (H_zL)
    if len(runs) > 1:
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        conv = {}
        for k in range(1, len(runs)):
            for it, t in enumerate(times):
                for jc, c in enumerate(['b', 'u']):
                    A, B = prof.get((runs[0]['label'], t, c)), prof.get((runs[k]['label'], t, c))
                    if A is None or B is None or len(A) != len(B):
                        continue
                    rat = B[:, 3] / A[:, 3]
                    ax[jc].semilogx(A[:, 0], rat, ['-', '--', ':'][(k - 1) % 3], color=f'C{it}',
                                    label=f'{runs[k]["label"]}/{runs[0]["label"]} t-tp={t:g}')
                    ok = np.isfinite(rat)
                    conv[f'{runs[k]["label"]}/{runs[0]["label"]}_{c}_t{t:g}'] = dict(
                        median=float(np.median(rat[ok])) if ok.any() else None,
                        max_dev=float(np.max(np.abs(rat[ok] - 1))) if ok.any() else None)
        for jc, c in enumerate(['bound', 'unbound']):
            ax[jc].axhline(1, color='k', lw=.5); ax[jc].axhspan(0.8, 1.2, color='0.9')
            ax[jc].set_title(f'{c}: H_zL ratio (R-304 P9(c): > 20% asks for 1/128)'); ax[jc].set_xlabel('r [M]')
            ax[jc].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(f'{a.out}/stream_Hz_ratio.png', dpi=90); plt.close(fig)
        summ['convergence_HzL'] = conv
    # ---- lag
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for ir, r in enumerate(runs):
        L = r['L']
        if L is None:
            continue
        t = L['time']; tt = t - r['tp']
        ok = L['rH_status'] < 2
        ax[0, 0].plot(tt, np.where(ok, L['r_H'], np.nan), label=f'{r["label"]} r_H')
        ax[0, 1].plot(tt, L['m_rH'], label=f'{r["label"]} m(<r_H)')
        ax[0, 1].plot(tt, L['M_bound_Hill'], '--', label=f'{r["label"]} bound in r_H')
        res = {}
        # the planes are anchored on c, which moves at dc/dt, not exactly at v_c (the local region's membership
        # changes; c341b: 1.8e-4 along n at P18 C1); in-run rates are relative to v_c, so correct by the slab's
        # surface density: F -> F - sigma (dc/dt - v_c).e_out, sigma = M_slab/dw, e_out = -n (L1), +n (L2)
        X = np.array([L['xc_' + q] - L['xBH_' + q] for q in 'xyz']).T
        vc = np.array([L['vc_' + q] for q in 'xyz']).T
        nn = X / np.maximum(np.linalg.norm(X, axis=1), 1e-300)[:, None]
        dn = ((np.gradient(X, t, axis=0) - vc) * nn).sum(1) if len(t) > 2 else np.zeros_like(t)
        res['dcdt_minus_vc_along_n_mean'] = float(np.mean(dn))
        for p in ['L1', 'L2']:
            sgn = -1.0 if p == 'L1' else 1.0
            net = L[f'{p}_Fout'] - L[f'{p}_Fin'] - L[f'{p}_M_slab'] / L['dw'] * dn * sgn
            cum = np.concatenate([[0.0], np.cumsum(0.5 * (net[1:] + net[:-1]) * np.diff(t))])
            ax[1, 0].plot(tt, L[f'{p}_Fout'], label=f'{r["label"]} {p} out')
            ax[1, 0].plot(tt, L[f'{p}_Fin'], ':', label=f'{r["label"]} {p} in')
            ax[1, 1].plot(tt, cum, label=f'{r["label"]} {p} int(Fout-Fin)')
            ax[1, 1].plot(tt, L[f'M_beyond{p}'] - L[f'M_beyond{p}'][0], '--', label=f'{r["label"]} dM_beyond{p}')
            res[p] = dict(cum_net_last=float(cum[-1]), dM_beyond_last=float(L[f'M_beyond{p}'][-1] - L[f'M_beyond{p}'][0]))
            if f'{p}_Fout_all' in L and len(t) > 2:
                # closure: d/dt M_beyond_all = Fout_all - Fin_all - (M_slab_all/dw) dr_H/dt (the plane's drift)
                lhs = np.gradient(L[f'M_beyond{p}_all'], t)
                rhs = (L[f'{p}_Fout_all'] - L[f'{p}_Fin_all']
                       - L[f'{p}_M_slab_all'] / L['dw'] * (np.gradient(L['r_H'], t) + dn * sgn))
                ok = (L['rH_status'] < 2)
                if ok.sum() > 2:
                    res[p]['closure_int_lhs'] = float(np.trapezoid(lhs[ok], t[ok]))
                    res[p]['closure_int_rhs'] = float(np.trapezoid(rhs[ok], t[ok]))
                    res[p]['closure_rel_rms'] = float(np.sqrt(np.mean((lhs[ok] - rhs[ok]) ** 2))
                                                      / max(np.sqrt(np.mean(rhs[ok] ** 2)), 1e-300))
        summ.setdefault(r['label'], {})['lag'] = dict(rows=len(t), rH_last=float(L['r_H'][-1]),
                                                      rH_status_last=int(L['rH_status'][-1]),
                                                      m_rH_last=float(L['m_rH'][-1]), planes=res)
    for q, ttl in zip(ax.flat, ['r_H [M]', 'mass in the Hill sphere', 'L1/L2 rest-mass rates', 'cumulative transfer']):
        q.set_title(ttl); q.legend(fontsize=7); q.grid(alpha=.3)
    for q in ax[1]:
        q.set_xlabel('t - t_p [M]')
    fig.tight_layout(); fig.savefig(f'{a.out}/lag.png', dpi=90); plt.close(fig)
    json.dump(summ, open(f'{a.out}/lagstream_summary.json', 'w'), indent=1, default=float)
    print(f'wrote {a.out}: stream_Hz.png lag.png' + (' stream_Hz_ratio.png' if len(runs) > 1 else '') + ' lagstream_summary.json')


if __name__ == '__main__':
    main()
