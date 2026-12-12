#!/usr/bin/env python3
"""tde_selfint.py (R-309 item 6, A8, user-approved 2026-12-10): the stream's self-intersection, predicted against measured.

Predicted (Schwarzschild geodesics; c258_rI.r_cross for the radius): from the in-run (E, l_z) histogram (tde_dmde hEl) at the
last row, for the bound non-captured debris (bin centres, |l_z| as L, as tde_ep.py):
  - r_I(E) (areal and isotropic) for the most-bound 1 % and 10 % of the bound mass and at the median;
  - the return time of that debris, t_ret = t_p + T_r with T_r the Kepler period 2 pi a^(3/2), a = (R1 + R2)/2 from the
    turning points [A: a Newtonian period on the relativistic turning points]; the first crossing follows its first return.
Measured: the first strong heating of debris away from the remnant, from tde_stream (bound class; the remnant's 3 r_H is already
excluded there) per radial bin: the mass-weighted K/K0 = MK/M; an event is a bin with M >= --mmin M* whose K/K0 grew by more than
--fac over --window M (both its time and radius reported); plus tde_tier1's E_th_debris(t) where the run has it.
Within the present runs (t_p + 50 to + 500) the predicted crossings are later than the run ends for the beta <= 3.3 debris; then
the tool reports 'no crossing expected in the window' and any measured event is a candidate for something else (e.g. the remnant).
    tde_selfint.py RUN[,RUN...] --out DIR [--fac 2] [--window 20] [--mmin 1e-3]"""
import argparse, json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from tde_red_dashboard import load_red          # noqa: E402
from tde_analysis import RUNS                   # noqa: E402
from tde_star import M_STAR                     # noqa: E402
from c258_rI import r_cross, iso                # noqa: E402
from tde_ep import KE, KL, EC, LC, orbit_grid   # noqa: E402


def predicted(D, k, de_row):
    H = np.array([[D[f'hEl_e{i}_l{j}'][k] for j in range(KL)] for i in range(KE)])
    cls, e, p = orbit_grid(de_row)
    rows = []
    for i in range(40):
        for j in range(32):
            if cls[i, j] == 0 and H[i, j] > 0:
                rows.append((EC[i] * de_row, abs(LC[j]), H[i, j]))
    if not rows:
        return None
    E, L, w = map(np.array, zip(*rows)); o = np.argsort(E); E, L, w = E[o], L[o], w[o]
    c = np.cumsum(w) / w.sum()
    out = {}
    for name, q in (('most-bound 1%', 0.01), ('most-bound 10%', 0.10), ('median', 0.5)):
        m = int(np.searchsorted(c, q)); m = min(m, len(E) - 1)
        rc = r_cross(np.array([1.0 + E[m]]), np.array([L[m]]))
        R1, R2, RI = float(rc['R1'][0]), float(rc['R2'][0]), float(rc['RI'][0])
        a = 0.5 * (R1 + R2) if np.isfinite(R2) else np.nan
        out[name] = dict(E=float(E[m]), L=float(L[m]), R_p=R1, R_a=R2, r_I_areal=RI, r_I_iso=float(iso(RI)) if np.isfinite(RI) else None,
                         dw=float(rc['dw'][0]), T_r=float(2 * np.pi * a ** 1.5) if np.isfinite(a) else None)
    return out


def measured(S, tp, fac, window, mmin):
    bins = sorted({m.group(0) for k in S for m in [re.match(r'b\d\d\[[^)]*\)', k)] if m})
    t = S['time']; ev = []
    for b in bins:
        M = S[b + '_M']; K = np.where(M > 0, S[b + '_MK'] / np.where(M > 0, M, 1), np.nan); R = np.where(M > 0, S[b + '_Mr'] / np.where(M > 0, M, 1), np.nan)
        for n in range(len(t)):
            if not (M[n] >= mmin * M_STAR) or not np.isfinite(K[n]) or t[n] < tp: continue
            j = np.searchsorted(t, t[n] - window)
            if j >= n or not np.isfinite(K[j]) or not (M[j] >= mmin * M_STAR) or K[j] <= 0: continue
            if K[n] / K[j] > fac:
                ev.append(dict(t=float(t[n] - tp), bin=b, r=float(R[n]), K=float(K[n]), K_before=float(K[j]), M=float(M[n] / M_STAR))); break
    ev.sort(key=lambda x: x['t'])
    return ev


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('runs'); ap.add_argument('--out', required=True)
    ap.add_argument('--fac', type=float, default=2.0); ap.add_argument('--window', type=float, default=20.0)
    ap.add_argument('--mmin', type=float, default=1e-3); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    for n in a.runs.split(','):
        r = RUNS[n]; tp = r['tp']; segs = r['segs'].split(',')
        D = load_red(segs, 'tde_dmde'); S = load_red(segs, 'tde_stream'); T = load_red(segs, 'tde_tier1')
        if D is None or S is None:
            print(f'{n}: missing tde_dmde or tde_stream'); continue
        k = len(D['time']) - 1
        de = float(D['dE'][k]) if 'dE' in D else 0.677 / 16.4 ** 2
        pred = predicted(D, k, de); ev = measured(S, tp, a.fac, a.window, a.mmin)
        t_end = float(D['time'][k] - tp)
        res = dict(run=n, t_p=tp, t_end=t_end, predicted=pred, measured_events=ev[:10])
        if T is not None and 'E_th_debris' in T:
            w = np.isfinite(T['E_th_debris']); res['E_th_debris'] = dict(t=(T['time'][w] - tp).tolist(), v=T['E_th_debris'][w].tolist())
        json.dump(res, open(f'{a.out}/{n}_selfint.json', 'w'), default=float)
        print(f'== {n} (r_p {r["rp"]:g}; rows to t - t_p = {t_end:.0f})')
        for name, d in (pred or {}).items():
            tr = d['T_r']; when = f't_p + {tr:.0f} M' if tr else 'n/a'
            flag = '' if tr is None else ('  <- within the run' if tr <= t_end else '  (after the run ends)')
            ri = f"{d['r_I_areal']:.1f} M (iso {d['r_I_iso']:.1f})" if d['r_I_areal'] == d['r_I_areal'] else 'none (no crossing before apocentre)'
            print(f"   predicted {name:14s}: E {d['E']:+.3e} L {d['L']:.2f}  R_p {d['R_p']:.2f} R_a {d['R_a']:.0f}  r_I {ri}  return {when}{flag}")
        if ev:
            for e in ev[:3]:
                print(f"   measured event: t - t_p {e['t']:+.1f}, r {e['r']:.1f} M, K/K0 {e['K_before']:.2f} -> {e['K']:.2f} ({e['bin']}, M {e['M']:.2e} M*)")
        else:
            print(f'   measured: no bound stream bin heated by > {a.fac}x within {a.window} M (M >= {a.mmin} M*)')
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
        bins = sorted({m.group(0) for kk in S for m in [re.match(r'b\d\d\[[^)]*\)', kk)] if m})
        for b in bins:
            M = S[b + '_M']; K = np.where(M > 0, S[b + '_MK'] / np.where(M > 0, M, 1), np.nan)
            if np.nanmax(M) >= a.mmin * M_STAR:
                ax[0].plot(S['time'] - tp, K, lw=0.8, label=b.split('[')[1].rstrip(')'))
        ax[0].set_yscale('log'); ax[0].set_xlabel('t - t_p'); ax[0].set_ylabel('bound stream K/K0 per radial bin'); ax[0].legend(fontsize=5, ncol=2)
        if 'E_th_debris' in res:
            ax[1].plot(res['E_th_debris']['t'], res['E_th_debris']['v']); ax[1].set_ylabel('E_th_debris (tier1)')
        for e in ev[:5]: ax[0].axvline(e['t'], color='r', lw=0.6)
        for q in ax: q.grid(alpha=.3); q.set_xlabel('t - t_p')
        fig.suptitle(f'{n}: self-intersection, predicted vs measured'); fig.tight_layout(); fig.savefig(f'{a.out}/{n}_selfint.png', dpi=95); plt.close(fig)


if __name__ == '__main__':
    main()
