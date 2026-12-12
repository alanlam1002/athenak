#!/usr/bin/env python3
"""R-304 P2: the debris' energy spread and when it freezes, from the in-run dM/dE (tde_dmde .red; bins in units of
dE = red_rstar/red_rt^2 (the row's `dE` column; converted to tde_star.DE = R*/r_t^2 of the TOV star, R-310), src/pgen/dyn_grmhd/tde_reductions.hpp tde_dmde: core [-4, 4) in 0.1, octave wings, the
same layout for E = -u_t - 1 and E_B = -h u_t - 1). Read-only on the runs.

Per output row and for E and E_B:
  quantiles q01, q10, q50, q90, q99 of the mass distribution in x = E/dE (the CDF is linear inside a bin; the open-
  ended outermost bins are given their inner edge), the 98% width W98 = q99 - q01 (Tejeda et al.'s measure) and the
  80% width W80 = q90 - q10, in dE units; the bound fraction (x < 0).
Freezing time (per run): the first t after t_p from which every one of (W98, q10, q50, q90) stays within --tol (dE
  units) of its value --window M later (default 0.05 dE over 20 M; R-304: "less than the c330/c332 resolution spread
  over 20 M" -- pass that spread as --tol once measured).
The impulse estimate (Schwarzschild, beside the measurement): the spread of -u_t across the star's initial extent at
  the tidal radius, for a star moving rigidly on the parabolic (E = 1) geodesic of pericentre r_p: at areal radius
  r = r_t +- R* with the centre's dr/dt and tangential speed r dphi/dt, -u_t = (1 - 2/r) u^t, u^t from u.u = -1;
  half-spread dE_S = (E(r_t + R*) - E(r_t - R*))/2, against the Newtonian dE_N = M R*/r_t^2 (Stone, Sari & Loeb
  2013). Areal r_p and r_t; G = c = M_BH = 1. (Argued: an estimate of the frozen width's scale, not a prediction of
  its shape.)

    tde_espread.py LABEL=SEG1[,SEG2]:T_P:R_P [...] --out DIR [--window 20] [--tol 0.05] [--rt RT] [--rstar R_STAR]
Outputs: DIR/espread.png (W98, W80, quantiles against t - t_p per run; the final W98 against beta), espread.csv
(every row), espread_summary.json (per run: the freezing time, the values at t_p + 50, t_p + 150 and the last, and
dE_S/dE_N)."""
import argparse, csv, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_red_dashboard import load_red  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_star import R_STAR, RT, DE, dmde_scale  # noqa: E402  (R-310: the TOV star)

QS = [0.01, 0.10, 0.50, 0.90, 0.99]


def bin_edges(labels, prefix):
    """(lo, hi, label) per 1D bin of hE / hEB from the labels '[a,b)' / '(a,b]' / '[4096,inf)' / '(-inf,-4096]'"""
    out = []
    for k in labels:
        if not k.startswith(prefix + '[') and not k.startswith(prefix + '('):
            continue
        body = k[len(prefix):]
        a, b = body[1:-1].split(',')
        lo = -np.inf if a == '-inf' else float(a)
        hi = np.inf if b == 'inf' else float(b)
        out.append((lo, hi, k))
    out.sort(key=lambda z: (z[0], z[1]))
    return out


def quantiles(h, edges):
    """mass quantiles with a CDF linear inside each bin; infinite bins take their finite edge"""
    tot = h.sum()
    if not tot > 0:
        return [np.nan] * len(QS)
    c = np.concatenate([[0.0], np.cumsum(h)]) / tot
    lo = np.array([e[0] for e in edges]); hi = np.array([e[1] for e in edges])
    lo = np.where(np.isfinite(lo), lo, hi); hi = np.where(np.isfinite(hi), hi, lo)
    res = []
    for q in QS:
        i = int(np.searchsorted(c, q, side='left')) - 1
        i = min(max(i, 0), len(h) - 1)
        f = 0.0 if h[i] <= 0 else (q - c[i]) / (c[i + 1] - c[i])
        res.append(lo[i] + f * (hi[i] - lo[i]))
    return res


def impulse_estimate(rp, rt, rs):
    """Schwarzschild: the half-spread of -u_t across r_t +- R* for a rigid star on the E = 1, L(r_p) geodesic"""
    L = np.sqrt(2.0 * rp ** 2 / (rp - 2.0))      # parabolic: L^2 = 2 r_p^2/(r_p - 2) (areal, E = 1)
    r = rt
    f = 1.0 - 2.0 / r
    ut = 1.0 / f                                  # E = f u^t = 1
    uphi = L / r ** 2
    ur2 = 1.0 - f * (1.0 + L ** 2 / r ** 2)       # E^2 - f (1 + L^2/r^2)
    drdt = -np.sqrt(max(ur2, 0.0)) / ut           # ingoing at r_t
    vt = r * uphi / ut                            # tangential coordinate speed r dphi/dt
    def E(rr):
        ff = 1.0 - 2.0 / rr
        # -1 = (u^t)^2 [ -ff + (dr/dt)^2/ff + (r dphi/dt)^2 ]  (the same dr/dt and r dphi/dt as the centre)
        a = ff - drdt ** 2 / ff - vt ** 2
        return ff / np.sqrt(a)
    dES = 0.5 * (E(rt + rs) - E(rt - rs))     # > 0: the outer side is less bound
    return dES, rs / rt ** 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='LABEL=SEG1[,SEG2]:T_P:R_P')
    ap.add_argument('--out', required=True)
    ap.add_argument('--window', type=float, default=20.0)
    ap.add_argument('--tol', type=float, default=0.05)
    ap.add_argument('--rt', type=float, default=RT)
    ap.add_argument('--rstar', type=float, default=R_STAR)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, summ = [], {}
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    fin = []
    for ir, s in enumerate(a.runs):
        lab, rest = s.split('=', 1)
        segs, tp, rp = rest.rsplit(':', 2); tp, rp = float(tp), float(rp)
        R = load_red(segs.split(','), 'tde_dmde')
        if R is None:
            print(f'{lab}: no tde_dmde rows'); continue
        t = R['time']; tt = t - tp
        ser = {}
        for kind, pre in [('E', 'hE'), ('EB', 'hEB')]:
            ed = bin_edges(R.keys(), pre)
            H = np.array([R[e[2]] for e in ed]).T            # rows x bins
            bad = (H < 0).any(axis=1)                         # C-306: pre-c2bfd8a9 overflow rows
            Q = np.array([quantiles(H[i], ed) if not bad[i] else [np.nan] * len(QS) for i in range(len(t))])
            # R-310: the bins are in units of each row's own dE column; report in tde_star.DE (the TOV star's R*/r_t^2)
            sc = np.array([dmde_scale(x) for x in R['dE']]) if 'dE' in R else np.full(len(t), dmde_scale(0.677 / 16.4 ** 2))
            Q = Q * sc[:, None]
            lo = np.array([e[0] for e in ed])
            fb = np.array([H[i][lo < 0].sum() / H[i].sum() if H[i].sum() > 0 and not bad[i] else np.nan
                           for i in range(len(t))])
            ser[kind] = dict(Q=Q, W98=Q[:, 4] - Q[:, 0], W80=Q[:, 3] - Q[:, 1], fb=fb, bad=int(bad.sum()))
        # freezing (E): every metric within tol of its value `window` later, from then on
        S = ser['E']; ok = np.isfinite(S['W98'])
        mets = np.stack([S['W98'], S['Q'][:, 1], S['Q'][:, 2], S['Q'][:, 3]], 1)
        tf = None
        for i in np.where((tt >= 0) & ok)[0]:
            later = (t >= t[i]) & ok
            good = True
            for j in np.where(later)[0]:
                k = np.where((t >= t[j] + a.window - 1e-9) & ok)[0]
                if len(k) == 0:
                    break
                if np.any(np.abs(mets[k[0]] - mets[j]) > a.tol):
                    good = False; break
            if good and np.any(t >= t[i] + a.window):
                tf = float(tt[i]); break
        dES, dEN = impulse_estimate(rp, a.rt, a.rstar)
        def at(x, w):
            i = int(np.argmin(np.abs(tt - w))) if w is not None else len(tt) - 1
            return float(x[i]) if abs(tt[i] - (w if w is not None else tt[i])) < 3 else None
        summ[lab] = dict(t_p=tp, r_p=rp, beta=a.rt / rp, rows=len(t), dropped_negative=ser['E']['bad'],
                         freeze_t_minus_tp=tf, window=a.window, tol=a.tol,
                         dE_S_over_dE_N=dES / dEN,
                         **{f'{k}_{w}': {'W98': at(ser[k]['W98'], v), 'W80': at(ser[k]['W80'], v),
                                         'q50': at(ser[k]['Q'][:, 2], v), 'f_bound': at(ser[k]['fb'], v)}
                            for k in ['E', 'EB'] for w, v in [('tp50', 50.0), ('tp150', 150.0), ('last', None)]})
        for i in range(len(t)):
            rows.append([lab, t[i], tt[i]] + [x for k in ['E', 'EB'] for x in
                                              list(ser[k]['Q'][i]) + [ser[k]['W98'][i], ser[k]['W80'][i], ser[k]['fb'][i]]])
        c = f'C{ir}'
        ax[0, 0].plot(tt, ser['E']['W98'], c, label=f'{lab} W98'); ax[0, 0].plot(tt, ser['E']['W80'], c + '--')
        ax[0, 1].plot(tt, ser['E']['Q'][:, 1], c + ':'); ax[0, 1].plot(tt, ser['E']['Q'][:, 2], c, label=lab)
        ax[0, 1].plot(tt, ser['E']['Q'][:, 3], c + ':')
        ax[0, 2].plot(tt, ser['EB']['W98'], c, label=f'{lab} (E_B)')
        ax[1, 0].plot(tt, ser['E']['fb'], c, label=lab)
        if tf is not None:
            for q in ax[0]:
                q.axvline(tf, color=c, lw=.6)
        fin.append((a.rt / rp, summ[lab]['E_last']['W98'], None, lab, dES / dEN))
    for q, ttl in zip([ax[0, 0], ax[0, 1], ax[0, 2], ax[1, 0]],
                      ['E: W98 (solid), W80 (dashed) [dE]', 'E: q10, q50, q90 [dE]', 'E_B: W98 [dE]', 'bound fraction (E < 0)']):
        q.set_title(ttl); q.set_xlabel('t - t_p [M]'); q.legend(fontsize=7); q.grid(alpha=.3)
    if fin:
        fin.sort()
        b = [f[0] for f in fin]
        ax[1, 1].plot(b, [f[1] for f in fin], 'o-', label='W98 (last)')
        for f in fin:
            ax[1, 1].annotate(f[3], (f[0], f[1]), fontsize=7)
        ax[1, 1].set_xlabel('beta'); ax[1, 1].set_title('final width against beta'); ax[1, 1].legend(fontsize=7)
        ax[1, 2].plot(b, [f[4] for f in fin], 'o-'); ax[1, 2].set_xlabel('beta')
        ax[1, 2].set_title('Schwarzschild impulse dE_S / Newtonian dE_N')
    fig.tight_layout(); fig.savefig(f'{a.out}/espread.png', dpi=90); plt.close(fig)
    hdr = ['run', 't', 't_minus_tp'] + [f'{k}_{n}' for k in ['E', 'EB'] for n in
                                       ['q01', 'q10', 'q50', 'q90', 'q99', 'W98', 'W80', 'f_bound']]
    with open(f'{a.out}/espread.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    json.dump(summ, open(f'{a.out}/espread_summary.json', 'w'), indent=1, default=float)
    print(json.dumps({k: dict(freeze=v['freeze_t_minus_tp'], W98_last=v['E_last']['W98'], dES_dEN=v['dE_S_over_dE_N'])
                      for k, v in summ.items()}, indent=1))


if __name__ == '__main__':
    main()
