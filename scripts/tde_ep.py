#!/usr/bin/env python3
"""tde_ep.py (R-309 item 4, A8, user-approved 2026-12-10): the bound debris' orbital eccentricity e and semi-latus rectum p,
from the in-run (E, l_z) histogram of tde_dmde (hEl_e<i>_l<j>; tde_reductions.hpp DmdeLabels), every row.

Per (E, l_z) bin (centres; E in units of the row's own `dE` column, converted to M_BH = 1 units), Schwarzschild, equatorial
(|l_z| taken as the total specific angular momentum L; for these orbits the debris stays near the orbital plane, |cos iota|
~ 1 in the hEc histogram): eps = 1 + E, the radial turning points from (eps^2 - 1) R^3 + 2 R^2 - L^2 R + 2 L^2 = 0
(c258_rI.cubic_roots: R3 <= R1 <= R2 areal), r_p = R1, r_a = R2,
    e = (r_a - r_p)/(r_a + r_p),  p = 2 r_a r_p/(r_a + r_p).
Classes (labelled, never dropped): 'bound' (E < 0 with two outer turning points), 'captured' (E < 0 with no outer pair, or
L < sqrt(12)), 'unbound' (E >= 0), 'outside' (the histogram's overflow bins: E beyond +-4 dE or |l_z| >= 8).
Note: the 2D grid is coarse (0.2 dE in E, 0.5 in l_z) and the class test here uses bin centres; the in-run hEcap split
(R-308, per cell) is the exact captured mass, this one is the orbit-shape distribution.
Output: OUT/<label>_ep.png (e and p distributions at chosen t - t_p; median e, p and class fractions against time) and
OUT/<label>_ep.json.
    tde_ep.py RUN[,RUN...] --out DIR [--times -50,0,50,150,last]   (RUN = a tde_analysis.py registry name)"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from tde_red_dashboard import load_red          # noqa: E402
from tde_analysis import RUNS                   # noqa: E402
from tde_star import DE                         # noqa: E402
from c258_rI import cubic_roots                 # noqa: E402

KE, KL = 42, 34   # E coarse bins (40 + below + above), l_z bins (32 + below + above)
EC = -4 + 0.2 * (np.arange(40) + 0.5)          # E/dE_row centres
LC = -8 + 0.5 * (np.arange(32) + 0.5)          # l_z centres


def orbit_grid(de_row):
    """per (E bin, l bin): class (0 bound, 1 captured, 2 unbound, 3 outside), e, p"""
    cls = np.full((KE, KL), 3, int); e = np.full((KE, KL), np.nan); p = np.full((KE, KL), np.nan)
    for i in range(40):
        E = EC[i] * de_row
        for j in range(32):
            L = abs(LC[j])
            if E >= 0:
                cls[i, j] = 2; continue
            if L < np.sqrt(12.0):
                cls[i, j] = 1; continue
            R3, R1, R2, three = cubic_roots(np.array([1.0 + E]), np.array([L]))
            if not three[0] or not (R1[0] > R3[0]) or not np.isfinite(R2[0]):
                cls[i, j] = 1; continue
            cls[i, j] = 0; e[i, j] = (R2[0] - R1[0]) / (R2[0] + R1[0]); p[i, j] = 2 * R1[0] * R2[0] / (R1[0] + R2[0])
    return cls, e, p


def wq(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o]); return float(np.interp(q * c[-1], c, x[o])) if c[-1] > 0 else np.nan


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('runs'); ap.add_argument('--out', required=True)
    ap.add_argument('--times', default='-50,0,50,150,last'); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    for n in a.runs.split(','):
        r = RUNS[n]; tp = r['tp']; D = load_red(r['segs'].split(','), 'tde_dmde')
        if D is None or 'hEl_e0_l0' not in D:
            print(f'{n}: no tde_dmde (E, l_z) rows'); continue
        keys = [[f'hEl_e{i}_l{j}' for j in range(KL)] for i in range(KE)]
        ok = np.array([np.all([np.isfinite(D[keys[i][0]][k]) for i in range(KE)]) for k in range(len(D['time']))])
        T = D['time'] - tp; de = D['dE'] if 'dE' in D else np.full(len(T), 0.677 / 16.4 ** 2)
        series = []; cache = {}
        for k in np.where(ok)[0]:
            H = np.array([[D[keys[i][j]][k] for j in range(KL)] for i in range(KE)])
            if (H < 0).any() or H.sum() <= 0: continue
            dk = float(de[k])
            if dk not in cache: cache[dk] = orbit_grid(dk)
            cls, e, p = cache[dk]; tot = H.sum()
            fr = [float(H[cls == c].sum() / tot) for c in range(4)]
            b = cls == 0
            series.append(dict(t=float(T[k]), f_bound=fr[0], f_captured=fr[1], f_unbound=fr[2], f_outside=fr[3],
                               e_med=wq(e[b], H[b], 0.5), e_10=wq(e[b], H[b], 0.1), e_90=wq(e[b], H[b], 0.9),
                               p_med=wq(p[b], H[b], 0.5), p_10=wq(p[b], H[b], 0.1), p_90=wq(p[b], H[b], 0.9), row=int(k)))
        if not series:
            print(f'{n}: no usable rows'); continue
        ts = np.array([s['t'] for s in series])
        fig, ax = plt.subplots(1, 4, figsize=(22, 4.8))
        for tt in a.times.split(','):
            k = len(ts) - 1 if tt == 'last' else int(np.argmin(abs(ts - float(tt))))
            if tt != 'last' and abs(ts[k] - float(tt)) > 2.5: continue
            s = series[k]; row = s['row']; dk = float(de[row]); cls, e, p = cache[dk]
            H = np.array([[D[keys[i][j]][row] for j in range(KL)] for i in range(KE)]); b = cls == 0
            ax[0].hist(e[b], bins=np.linspace(0, 1, 41), weights=H[b] / H.sum(), histtype='step', label=f't-t_p={s["t"]:.0f}')
            pp = p[b]; ax[1].hist(np.log10(pp[pp > 0]), bins=40, weights=(H[b] / H.sum())[pp > 0], histtype='step', label=f't-t_p={s["t"]:.0f}')
        ax[0].set_xlabel('e (bound, Schwarzschild, equatorial)'); ax[0].set_ylabel('dM/M per bin')
        ax[1].set_xlabel(r'log$_{10}$ p [M]')
        ax[2].plot(ts, [s['e_med'] for s in series], label='e median'); ax[2].fill_between(ts, [s['e_10'] for s in series], [s['e_90'] for s in series], alpha=.25)
        ax[2].set_ylabel('e'); ax[2].set_xlabel('t - t_p')
        for c in ('f_bound', 'f_captured', 'f_unbound', 'f_outside'):
            ax[3].plot(ts, [s[c] for s in series], label=c.replace('f_', ''))
        ax[3].set_yscale('log'); ax[3].set_ylim(1e-5, 1.2); ax[3].set_xlabel('t - t_p'); ax[3].set_ylabel('mass fraction (bin-centre classes)')
        for q in ax: q.grid(alpha=.3); q.legend(fontsize=7)
        fig.suptitle(f'{n}: orbit shapes of the debris from the in-run (E, l_z) histogram (r_p {r["rp"]:g}, dx {r["dx"]})')
        fig.tight_layout(); fig.savefig(f'{a.out}/{n}_ep.png', dpi=95); plt.close(fig)
        json.dump(dict(run=n, tp=tp, dE_ref=DE, series=series), open(f'{a.out}/{n}_ep.json', 'w'))
        s = series[-1]
        print(f'{n}: rows {len(series)}; last t-t_p {s["t"]:.1f}: bound {s["f_bound"]:.4f} captured {s["f_captured"]:.4f} '
              f'unbound {s["f_unbound"]:.4f} outside {s["f_outside"]:.2e}; e median {s["e_med"]:.4f} [{s["e_10"]:.4f}, {s["e_90"]:.4f}], '
              f'p median {s["p_med"]:.2f} [{s["p_10"]:.2f}, {s["p_90"]:.2f}]')


if __name__ == '__main__':
    main()
