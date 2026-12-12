#!/usr/bin/env python3
"""Cross-model comparison figures from the in-run reductions (tde_dmde, tde_tier1), for the runs registered in
tde_analysis.py (RUNS) that have .red outputs. Read-only on the runs.

  dmde_all.png    (1/M) dM/d(E/dE) of every model at t - t_p = +50, +150 and the model's last time (one panel each);
  dmde_row.png / dmde_col.png  one panel per model in a row / a column, each at t - t_p = -50, 0, +50, +150 and the last time;
                  dE = R*/r_t^2 of the TOV star (tde_star.DE; in-run rows converted with their own dE column, R-310), M = the histogram's own mass (r_BH >= red_hist_rcut).
  jspin_D.png     J_spin,z (D form) of the 2 M local region and of the rho > 0.1 rho_max core, every model.
  rhomax_all.png  rho_max/rho_c0 against t - t_p for every model (log and linear panels); rhomax_peri.png the linear one alone.

    tde_compare.py OUTDIR [--runs a,b,...] [--rhoc 3.24e-4]
Default runs: every red run in RUNS except the superseded c336_R50 (its post-pericentre rows are the pre-guard
blow-up, C-317; c350_R50_fine replaces it)."""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tde_red_dashboard import load_red   # noqa: E402
from tde_analysis import RUNS, has_red   # noqa: E402
from tde_star import RT, dmde_scale   # noqa: E402  (R-310: the TOV star)

EDGES = -4 + 0.1*np.arange(81)


def dmde_rows(dirs):
    D = load_red(dirs, 'tde_dmde')
    if D is None:
        return None
    hk = [k for k in D if k.startswith('hE[') or k.startswith('hE(')]   # '(a,b]' = the E < -4 dE wings (bins 91-101); omitted before 2026-12-09
    H1 = np.array([D[k] for k in hk]).T
    HB = np.array([D[k] for k in D if k.startswith('hEB[') or k.startswith('hEB(')]).T
    keep = ~((H1 < 0).any(1) | (HB < 0).any(1))   # fixred overflow rows of old binaries (C-306)
    core = np.array([D[f'hE[{EDGES[b]:.1f},{EDGES[b + 1]:.1f})'][keep] for b in range(80)]).T
    tot = H1[keep].sum(1)
    # R-310: each row's bins are in its own dE column's unit; sc converts x = E/dE_row into E/tde_star.DE
    sc = np.array([dmde_scale(x) for x in D['dE'][keep]]) if 'dE' in D else np.full(int(keep.sum()), dmde_scale(0.677 / 16.4 ** 2))
    return D['time'][keep], core/np.maximum(tot[:, None], 1e-300), sc


def per_model(names, out, layout):
    n_ = len(names)
    if layout == 'row':
        fig, ax = plt.subplots(1, n_, figsize=(4.2*n_, 4.8), sharey=True, squeeze=False); axs = ax[0]
    else:
        fig, ax = plt.subplots(n_, 1, figsize=(7.5, 3.0*n_), sharex=True, squeeze=False); axs = ax[:, 0]
    tcol = plt.get_cmap('plasma')
    for q, n in zip(axs, names):
        r = RUNS[n]; tp = r['tp']; R = dmde_rows(r['segs'].split(','))
        if R is not None:
            td, hn, sc = R
            want = [-50.0, 0.0, 50.0, 150.0, None]
            for k, dtp in enumerate(want):
                tt = td[-1] if dtp is None else tp + dtp
                if not (td[0] - 1 <= tt <= td[-1] + 1):
                    continue
                i = int(np.argmin(np.abs(td - tt)))
                if abs(td[i] - tt) > 2.5 or (dtp is not None and dtp >= td[-1] - tp - 5):
                    continue
                q.step(EDGES[:-1]*sc[i], np.maximum(hn[i]/(0.1*sc[i]), 1e-6), where='post', color=tcol(0.85*k/(len(want) - 1)), lw=1.3,
                       label=f't-t_p={td[i] - tp:.0f}')
        q.set_yscale('log'); q.set_ylim(1e-3, 3); q.set_xlim(-3, 3); q.grid(alpha=.3); q.axvline(0, color='k', lw=0.6)
        ttl = f"{n} (r_p {r['rp']:g}, beta {RT/r['rp']:.2f}, dx {r['dx']})"
        if layout == 'row':
            q.set_title(ttl.replace(' (', '\n('), fontsize=9); q.set_xlabel(r'$E/\Delta E$'); q.legend(fontsize=7, loc='lower center')
        else:
            q.set_title(ttl, fontsize=9); q.set_ylabel(r'$(1/M)\,dM/d(E/\Delta E)$', fontsize=8)
            q.legend(fontsize=7, loc='center left', bbox_to_anchor=(1.01, 0.5))
    if layout == 'row':
        axs[0].set_ylabel(r'$(1/M)\,dM/d(E/\Delta E)$')
    else:
        axs[-1].set_xlabel(r'$E/\Delta E$  ($\Delta E = R_*/r_t^2$)')
    fig.suptitle('dM/dE per model (in-run, r_BH >= 3; dE = R*/r_t^2), ordered by beta')
    fig.tight_layout(rect=(0, 0, 1, 0.985 if layout == 'col' else 0.95)); fig.savefig(f'{out}/dmde_{layout}.png', dpi=95); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--runs', default=None); ap.add_argument('--rhoc', type=float, default=3.24e-4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names = a.runs.split(',') if a.runs else [n for n, r in RUNS.items() if has_red(r['segs']) and n != 'c336_R50']
    names.sort(key=lambda n: (-RUNS[n]['rp'], RUNS[n]['dx']))
    cmap = plt.get_cmap('viridis')
    betas = sorted({RT/RUNS[n]['rp'] for n in names})
    col = {n: cmap(0.9*betas.index(RT/RUNS[n]['rp'])/max(len(betas) - 1, 1)) for n in names}
    ls = {n: (':' if RUNS[n]['dx'] == '1/32' and any(RUNS[m]['rp'] == RUNS[n]['rp'] and RUNS[m]['dx'] == '1/64' for m in names)
              else '-') for n in names}

    # dM/dE
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2), sharey=True)
    for n in names:
        r = RUNS[n]; dirs = r['segs'].split(','); tp = r['tp']
        R = dmde_rows(dirs)
        if R is None:
            continue
        td, hn, sc = R
        lab = f"{n} (r_p {r['rp']:g}, beta {RT/r['rp']:.2f}, dx {r['dx']})"
        for k, dtp in enumerate([50.0, 150.0, None]):
            tt = td[-1] if dtp is None else tp + dtp
            if not (td[0] - 1 <= tt <= td[-1] + 1):
                continue
            i = int(np.argmin(np.abs(td - tt)))
            if abs(td[i] - tt) > 2.5:
                continue
            ax[k].step(EDGES[:-1]*sc[i], np.maximum(hn[i]/(0.1*sc[i]), 1e-6), where='post', color=col[n], ls=ls[n], lw=1.4,
                       label=f"{lab}" + (f": t-t_p={td[i] - tp:.0f}" if dtp is None else ''))
    for k, ttl in enumerate(['t - t_p = +50', 't - t_p = +150', "each model's last time"]):
        ax[k].set_yscale('log'); ax[k].set_ylim(1e-3, 3); ax[k].set_xlim(-3, 3); ax[k].grid(alpha=.3)
        ax[k].set_xlabel(r'$E/\Delta E$  ($\Delta E = R_*/r_t^2$)'); ax[k].set_title(ttl)
        ax[k].axvline(0, color='k', lw=0.6)
        ax[k].legend(fontsize=6.5, loc='lower center')
    ax[0].set_ylabel(r'$(1/M)\,dM/d(E/\Delta E)$  (in-run, $r_{BH} \geq 3$)')
    fig.suptitle('dM/dE of every model (E = -u_t - 1 in the hole frame; dotted = the 1/32 partner of a 1/64 run)')
    fig.tight_layout(); fig.savefig(f'{a.out}/dmde_all.png', dpi=95); plt.close(fig)

    # dM/dE, one panel per model in a row (each: t - t_p = -50, 0, +50, +150 and its last time); also as a column
    for layout in ('row', 'col'):
        per_model(names, a.out, layout)

    # rho_max
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.2))
    for n in names:
        r = RUNS[n]; T = load_red(r['segs'].split(','), 'tde_tier1')
        if T is None:
            continue
        lab = f"{n} (r_p {r['rp']:g}, beta {RT/r['rp']:.2f}, dx {r['dx']})"
        for q in ax:
            q.plot(T['time'] - r['tp'], T['rho_max']/a.rhoc, color=col[n], ls=ls[n], lw=1.3, label=lab)
    ax[0].set_yscale('log'); ax[0].set_ylim(1e-3, 3)
    ym = 1.9
    for ln in ax[1].get_lines():
        xd, yd = ln.get_data(); w = (np.asarray(xd) >= -60) & (np.asarray(xd) <= 200)
        if w.any(): ym = max(ym, 1.05*float(np.nanmax(np.asarray(yd)[w])))
    ax[1].set_xlim(-60, 200); ax[1].set_ylim(0, ym)
    for q in ax:
        q.axvline(0, color='k', lw=0.6); q.grid(alpha=.3); q.set_xlabel(r'$t - t_p$ [M]'); q.set_ylabel(r'$\rho_{max}/\rho_{c,0}$')
    ax[0].legend(fontsize=7); ax[0].set_title('maximum density, whole run (log)'); ax[1].set_title('around pericentre (linear)')
    fig.suptitle('rho_max evolution of every model (in-run tde_tier1; dotted = the 1/32 partner of a 1/64 run)')
    fig.tight_layout(); fig.savefig(f'{a.out}/rhomax_all.png', dpi=95); plt.close(fig)

    # the right panel alone: rho_max around pericentre (linear)
    fig, q = plt.subplots(figsize=(9, 5.6))
    for n in names:
        r = RUNS[n]; T = load_red(r['segs'].split(','), 'tde_tier1')
        if T is None:
            continue
        q.plot(T['time'] - r['tp'], T['rho_max']/a.rhoc, color=col[n], ls=ls[n], lw=1.5,
               label=f"{n} (r_p {r['rp']:g}, beta {RT/r['rp']:.2f}, dx {r['dx']})")
    ymax = 1.9
    for ln in q.get_lines():
        xd, yd = ln.get_data(); w = (np.asarray(xd) >= -60) & (np.asarray(xd) <= 200)
        if w.any(): ymax = max(ymax, 1.05*float(np.nanmax(np.asarray(yd)[w])))
    q.set_xlim(-60, 200); q.set_ylim(0, ymax); q.axvline(0, color='k', lw=0.6); q.grid(alpha=.3)
    q.set_xlabel(r'$t - t_p$ [M]'); q.set_ylabel(r'$\rho_{max}/\rho_{c,0}$'); q.legend(fontsize=8)
    q.set_title('maximum density around pericentre (in-run tde_tier1)')
    fig.tight_layout(); fig.savefig(f'{a.out}/rhomax_peri.png', dpi=110); plt.close(fig)
    # J_spin (D form) about the region's own centroid, z = the orbit normal: the 2 M local region (tde_moments L) and the
    # remnant core rho > 0.1 rho_max within 4 M (tde_spin_core), each against t - t_p
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.4), sharey=True)
    for q, (var, key, ttl) in zip(ax, [('tde_moments', 'L_Jspin_D_z', 'local region |x - x_m| < 2 M (tde_moments)'),
                                       ('tde_spin_core', 'rho1e-1_Jspin_D_z', r'core: $\rho > 0.1\,\rho_{max}$ within 4 M (tde_spin_core)')]):
        for n in names:
            r = RUNS[n]; R = load_red(r['segs'].split(','), var)
            if R is None or key not in R:
                continue
            ok = np.isfinite(R[key])
            q.plot(R['time'][ok] - r['tp'], R[key][ok], color=col[n], ls=ls[n], lw=1.4,
                   label=f"{n} (r_p {r['rp']:g}, beta {RT/r['rp']:.2f}, dx {r['dx']})")
        q.set_yscale('log'); q.set_ylim(1e-11, None); q.axvline(0, color='k', lw=0.6); q.grid(alpha=.3)   # J > 0 except t = 0 round-off
        q.set_xlabel(r'$t - t_p$ [M]'); q.set_title(ttl, fontsize=10)
    ax[0].set_ylabel(r'$J_{spin,z}$ (D form: $\sum (x-c)\times D\,(v-v_c)\,dV$) [M$^2$]'); ax[0].legend(fontsize=8)
    fig.suptitle('spin angular momentum of the remnant region (in-run, D form)')
    fig.tight_layout(); fig.savefig(f'{a.out}/jspin_D.png', dpi=100); plt.close(fig)
    print('models:', ', '.join(names)); print('->', f'{a.out}/dmde_all.png', f'{a.out}/dmde_row.png', f'{a.out}/dmde_col.png', f'{a.out}/rhomax_all.png', f'{a.out}/rhomax_peri.png')


if __name__ == '__main__':
    main()
