#!/usr/bin/env python3
"""R-304 P1: the mass loss against the penetration factor, DeltaM(beta), and the critical / partial betas.
Read-only on the runs; login node.

Per run, the self-bound remnant at a common t - t_p (--tmatch; linear interpolation in t - t_p between the rows
on either side, else the nearest row within --ttol):
  M_rem (remnant.py's iterative Newtonian bound mass, as c142_remnant.py and c258_remnant_cmp.py write it) and
  M_Hsc (the self-consistent Hill mass) as fractions of M*; DeltaM/M* = 1 - M_rem.
  Optional: the in-run bound/unbound fractions (tde_tier1 M_bound_E/M, M_bound_EB/M) at the same time (--red).
Sources per run (LABEL:BETA:SRC):
  SRC = a CSV with columns label, t_minus_tp, M_rem[, M_Hsc] (c142_B.csv, c258_*.csv); 'CSV#PREFIX' keeps rows
        whose label starts with PREFIX;
  SRC = RST1[,RST2...]@T_P: restarts, analysed here with c142_remnant.one (minutes per restart).
Fit (>= 3 runs): a logistic in ln beta, DeltaM/M* = 1/(1 + exp(-(ln beta - ln beta_h)/w)); reported:
  beta_h (half the star lost), beta_partial (DeltaM/M* = 0.01, the onset) and beta_c (0.99, full disruption).
  With 2 runs the fit is not attempted (the table and figure only). The Newtonian Gamma = 5/3 beta_c ~ 0.9
  (research's number, R-304 P1) is marked; --ref JSON {"name": [[beta, dM], ...]} overlays analytic curves
  (research supplies the Coughlin & Nixon 2022 / Bandopadhyay et al. 2026 formulas).
Caveat (argued): the runs differ in resolution and configuration unless chosen from one grid (G1/G2); the table
records dx and t_match so a mixed set is visible.

    tde_massloss.py LABEL:BETA:SRC [...] --out DIR [--tmatch 150] [--ttol 30] [--red LABEL=SEG1,SEG2:T_P ...]
                    [--rt RT] [--ref curves.json]
Outputs: DIR/massloss.csv, massloss.png, massloss_summary.json"""
import argparse, csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_star import R_STAR, RT, DE, dmde_scale  # noqa: E402  (R-310: the TOV star)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def rows_from_csv(spec):
    fn, _, pre = spec.partition('#')
    out = []
    for r in csv.DictReader(open(fn)):
        if pre and not r['label'].startswith(pre):
            continue
        out.append(dict(t=float(r['t_minus_tp']), M_rem=float(r['M_rem']),
                        M_Hsc=float(r['M_Hsc']) if r.get('M_Hsc') not in (None, '') else np.nan,
                        K_rem=float(r['K_rem']) if r.get('K_rem') not in (None, '') else np.nan))
    return out


def rows_from_rst(spec, lab):
    import c142_remnant
    files, tp = spec.rsplit('@', 1)
    out = []
    for i, f in enumerate(files.split(',')):
        row, _ = c142_remnant.one((f'{lab}_{i}', f, float(tp)))
        out.append(dict(t=float(row['t_minus_tp']), M_rem=float(row['M_rem']), M_Hsc=float(row['M_Hsc']),
                        K_rem=float(row['K_rem'])))
    return out


def at(rows, t, tol):
    rows = sorted(rows, key=lambda r: r['t'])
    ts = np.array([r['t'] for r in rows])
    if len(ts) == 0:
        return None
    lo = np.where(ts <= t)[0]; hi = np.where(ts >= t)[0]
    if len(lo) and len(hi) and ts[hi[0]] > ts[lo[-1]]:
        a, b = rows[lo[-1]], rows[hi[0]]; f = (t - a['t']) / (b['t'] - a['t'])
        return {k: a[k] + f * (b[k] - a[k]) for k in a} | {'t': t, 'how': 'interp'}
    i = int(np.argmin(np.abs(ts - t)))
    if abs(ts[i] - t) <= tol:
        return dict(rows[i], how='nearest')
    return None


def logistic_fit(b, d):
    lb = np.log(b); d = np.clip(d, 1e-4, 1 - 1e-4)
    best = None
    for w in np.linspace(0.02, 1.5, 300):
        for lh in np.linspace(lb.min() - 1, lb.max() + 1, 400):
            m = 1 / (1 + np.exp(-(lb - lh) / w))
            e = np.sum((m - d) ** 2)
            if best is None or e < best[0]:
                best = (e, lh, w)
    _, lh, w = best
    inv = lambda y: np.exp(lh + w * np.log(y / (1 - y)))  # noqa: E731
    return dict(beta_h=float(np.exp(lh)), width_lnbeta=float(w), beta_partial=float(inv(0.01)),
                beta_c=float(inv(0.99)), rss=float(best[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='LABEL:BETA:SRC')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tmatch', type=float, default=150.0)
    ap.add_argument('--ttol', type=float, default=30.0)
    ap.add_argument('--red', nargs='*', default=[], help='LABEL=SEG1,SEG2:T_P (tde_tier1)')
    ap.add_argument('--ref', default=None)
    ap.add_argument('--rt', type=float, default=RT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    red = {}
    if a.red:
        from tde_red_dashboard import load_red
        for s in a.red:
            lab, rest = s.split('=', 1); segs, tp = rest.rsplit(':', 1)
            R = load_red(segs.split(','), 'tde_tier1')
            if R is not None:
                red[lab] = (R, float(tp))
    table = []
    for s in a.runs:
        lab, beta, src = s.split(':', 2)
        rows = rows_from_rst(src, lab) if '@' in src else rows_from_csv(src)
        r = at(rows, a.tmatch, a.ttol)
        e = dict(run=lab, beta=float(beta), r_p=a.rt / float(beta), t_match=a.tmatch, n_rows=len(rows))
        if r:
            e.update(M_rem=r['M_rem'], dM=1 - r['M_rem'], M_Hsc=r['M_Hsc'], K_rem=r['K_rem'], how=r['how'])
        if lab in red:
            R, tp = red[lab]; tt = R['time'] - tp; i = int(np.argmin(np.abs(tt - a.tmatch)))
            if abs(tt[i] - a.tmatch) <= a.ttol and R['M'][i] > 0:
                e.update(f_bound_E=float(R['M_bound_E'][i] / R['M'][i]), f_bound_EB=float(R['M_bound_EB'][i] / R['M'][i]))
        table.append(e)
    table.sort(key=lambda e: e['beta'])
    keys = sorted({k for e in table for k in e}, key=lambda k: ['run', 'beta', 'r_p', 't_match', 'M_rem', 'dM'].index(k)
                  if k in ['run', 'beta', 'r_p', 't_match', 'M_rem', 'dM'] else 99)
    with open(f'{a.out}/massloss.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(table)
    ok = [e for e in table if 'dM' in e]
    fit = logistic_fit(np.array([e['beta'] for e in ok]), np.array([e['dM'] for e in ok])) if len(ok) >= 3 else None
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    if ok:
        b = np.array([e['beta'] for e in ok])
        ax[0].plot(b, [e['dM'] for e in ok], 'o', label='1 - M_rem (iterative bound mass)')
        ax[0].plot(b, [1 - e['M_Hsc'] for e in ok], 's', mfc='none', label='1 - M_Hsc (self-consistent Hill mass)')
        for e in ok:
            ax[0].annotate(e['run'], (e['beta'], e['dM']), fontsize=7)
        if fit:
            bb = np.exp(np.linspace(np.log(b.min()) - .3, np.log(b.max()) + .3, 200))
            ax[0].plot(bb, 1 / (1 + np.exp(-(np.log(bb) - np.log(fit['beta_h'])) / fit['width_lnbeta'])), 'k-',
                       label=f"logistic: beta_h {fit['beta_h']:.2f}, beta_c {fit['beta_c']:.2f}")
    ax[0].axvline(0.9, color='0.5', ls=':', label='Newtonian Gamma=5/3 beta_c ~ 0.9')
    if a.ref:
        for name, pts in json.load(open(a.ref)).items():
            p = np.array(pts); ax[0].plot(p[:, 0], p[:, 1], '--', label=name)
    ax[0].set_xscale('log'); ax[0].set_xlabel('beta = r_t/r_p'); ax[0].set_ylabel('DeltaM / M*')
    ax[0].set_title(f'mass loss at t - t_p = {a.tmatch:g}'); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
    for e in table:
        if 'f_bound_E' in e:
            ax[1].plot(e['beta'], e['f_bound_E'], 'o', color='C0'); ax[1].plot(e['beta'], e['f_bound_EB'], 's', color='C1')
    ax[1].set_xscale('log'); ax[1].set_xlabel('beta'); ax[1].set_title('in-run bound fraction (o: E<0, s: E_B<0)')
    fig.tight_layout(); fig.savefig(f'{a.out}/massloss.png', dpi=90); plt.close(fig)
    summ = dict(t_match=a.tmatch, runs=table, fit=fit,
                note='logistic in ln beta; beta_partial at dM = 0.01, beta_c at 0.99' if fit else 'fewer than 3 runs: no fit')
    json.dump(summ, open(f'{a.out}/massloss_summary.json', 'w'), indent=1, default=float)
    print(json.dumps(dict(fit=fit, runs=[{k: e.get(k) for k in ('run', 'beta', 'dM', 'M_Hsc', 'how')} for e in table]),
                     indent=1, default=float))


if __name__ == '__main__':
    main()
