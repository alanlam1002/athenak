#!/usr/bin/env python3
"""Per-run dashboard of the in-run reductions (<basename>.<id>.red, src/pgen/dyn_grmhd/tde_reductions.hpp): whatever of
tde_tier1, tde_dmde, tde_spin, tde_moments, tde_ham exist in the run's segment directories. Read-only on the run.

Figures (OUT/<label>_<name>.png, t - t_p on the x axis):
  tier1   rho_max/rho_c and its distance from the hole; K/K0 at rho_max and max K/K0 (dense gas); <K/K0> per density
          band; the bound fractions M(E<0)/M, M(E_B<0)/M; the mass inside r_m and the inflow at the two shells; the
          relative drift of M, E_Killing, L_z; the excluded mass; the excision/accretion tallies (per-segment counters
          summed over segments).
  dmde    (1/M) dM/d(E/dE) at a set of times; the bound fraction from the histogram; the "frozen" metric
          F(t) = 0.5 sum |h(t) - h(t - window)| (h normalised; R-298 Tier 2: S2 stage end when F < --frozen-tol);
          the (E, l_z) and (E, cos iota) maps at the last time.
  spin    J_spin,z (D form) per tde_spin region, the region masses, the spin axis' angle to z.
  moments the H-frame centroid track, M, P, J_z; the C-frame J_spin (D and S forms) and its correction column.
  ham     L2 of H for the xCFC / kcfc / kcfc_bg Ahat in star and far, the matter term, |dAhat|/|Ahat|, and
          (Ahat_X^2/8)/matter in the star (how much the extrinsic curvature matters at all); the background check.
Summary: OUT/<label>_summary.json (numbers at the last time and at t_p - 50, t_p, t_p + 50; the dM/dE freeze time;
rows dropped and why).

Rows: later segments win on duplicate times. tde_dmde rows with a negative bin (the fixred::ToReal overflow before
proj/tde c2bfd8a9, C-306 §3) are dropped and counted.
    tde_red_dashboard.py SEG1[,SEG2...] --tp 491.1 --label c332 --out DIR [--rhoc 3.24e-4] [--frozen-window 50]
                         [--frozen-tol 0.01] [--mstar 7.47e-5]"""
import argparse, glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_star import dmde_scale  # noqa: E402  (R-310)


def load_red(dirs, var):
    """all rows of <var>.red over the segment dirs; each '#  [1]=' header line starts a block with its own columns (a binary
    swap can add columns mid-file, e.g. wip/mass-budget); a column absent from a block is NaN there. Later rows win on
    duplicate times."""
    order, rows = [], []          # rows: (time, dict)
    lab = None
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, f'*.{var}.red'))):
            for l in open(f):
                if l.startswith('#  [1]'):
                    lab = [m.group(1) for m in re.finditer(r'\[\d+\]=(\S+)', l)]
                    for k in lab:
                        if k not in order:
                            order.append(k)
                elif not l.startswith('#') and l.strip():
                    v = l.split()
                    if lab and len(v) == len(lab):
                        rows.append(dict(zip(lab, (float(x) for x in v))))
    if not rows:
        return None
    A = np.array([[r.get(k, np.nan) for k in order] for r in rows])
    _, i = np.unique(A[::-1, 0], return_index=True)
    A = A[::-1][i]
    return {k: A[:, j] for j, k in enumerate(order)}


def at(R, key, t):
    if R is None or key not in R or len(R['time']) == 0:
        return None
    i = int(np.argmin(np.abs(R['time'] - t)))
    return float(R[key][i]) if abs(R['time'][i] - t) < 5.0 else None


def segsum(R, key):
    """per-segment running totals (reset at a restart): sum each segment's last value; a segment ends where the
    counter drops in magnitude"""
    x = R[key]
    out = np.zeros_like(x); base = 0.0
    for n in range(len(x)):
        if n > 0 and abs(x[n]) < abs(x[n - 1]) * 0.999 and abs(x[n - 1]) > 0:
            base += x[n - 1]
        out[n] = base + x[n]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('segs'); ap.add_argument('--tp', type=float, required=True)
    ap.add_argument('--label', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--rhoc', type=float, default=3.24e-4); ap.add_argument('--mstar', type=float, default=7.47e-5)
    ap.add_argument('--frozen-window', type=float, default=50.0); ap.add_argument('--frozen-tol', type=float, default=0.01)
    a = ap.parse_args()
    dirs = a.segs.split(','); tp = a.tp; os.makedirs(a.out, exist_ok=True)
    T, D, S, M, H = (load_red(dirs, v) for v in ('tde_tier1', 'tde_dmde', 'tde_spin', 'tde_moments', 'tde_ham'))
    summ = {'label': a.label, 'segments': dirs, 't_p': tp, 'have': {k: v is not None for k, v in
            zip(('tier1', 'dmde', 'spin', 'moments', 'ham'), (T, D, S, M, H))}, 'figures': []}
    tsel = {'tp-50': tp - 50, 'tp': tp, 'tp+50': tp + 50}

    def save(fig, name):
        p = os.path.join(a.out, f'{a.label}_{name}.png')
        fig.tight_layout(); fig.savefig(p, dpi=100); plt.close(fig); summ['figures'].append(p)

    def xl(ax):
        for x in np.ravel(ax):
            x.axvline(0, color='0.75', lw=0.8); x.set_xlabel(r'$t-t_p$ [M]')

    # ---- tier1
    if T is not None:
        t = T['time'] - tp
        fig, ax = plt.subplots(2, 4, figsize=(19, 8))
        ax[0, 0].plot(t, T['rho_max'] / a.rhoc); ax[0, 0].set_ylabel(r'$\rho_{max}/\rho_c$')
        r = np.sqrt(T['X_rhomax_x']**2 + T['X_rhomax_y']**2 + T['X_rhomax_z']**2)
        ax2 = ax[0, 0].twinx(); ax2.plot(t, r, 'C1', lw=0.8); ax2.set_ylabel(r'$|X_{\rho max}|$ from the hole [M]', color='C1')
        ax[0, 1].plot(t, T['K_at_rhomax'], label=r'at $\rho_{max}$'); ax[0, 1].plot(t, T['K_max_dense'], label=r'max ($\rho\geq10^{-3}\rho_c$)')
        ax[0, 1].set_yscale('log'); ax[0, 1].set_ylabel(r'$K/K_0$'); ax[0, 1].legend(fontsize=8)
        for b in ['1e-3', '1e-2', '0.1', '1']:
            if T['M_rho_ge_' + b].max() > 0:
                ax[0, 2].plot(t, T['Kmw_rho_ge_' + b] - 1, label=r'$\rho\geq$' + b)
        ax[0, 2].set_yscale('symlog', linthresh=1e-4); ax[0, 2].set_ylabel(r'$\langle K/K_0\rangle_m-1$'); ax[0, 2].legend(fontsize=8)
        ax[0, 3].plot(t, T['M_bound_E'] / T['M'], label='E<0'); ax[0, 3].plot(t, T['M_bound_EB'] / T['M'], label=r'$E_B$<0')
        ax[0, 3].set_ylabel('bound fraction'); ax[0, 3].legend(fontsize=8)
        ax[1, 0].plot(t, T['M_in_rm'] / a.mstar, label='M(r<r_m)/M*'); ax[1, 0].set_ylabel('M(r<r_m)/M*')
        ax3 = ax[1, 0].twinx(); ax3.plot(t, T['mdot_in_r1'], 'C1', lw=0.8, label='r1'); ax3.plot(t, T['mdot_in_r2'], 'C2', lw=0.8, label='r2')
        ax3.set_ylabel('inflow rate (shells)'); ax3.legend(fontsize=8, loc='upper right')
        for k in ['M', 'E_Killing', 'L_z']:
            x = T[k]; ax[1, 1].plot(t, x / x[0] - 1, label=k)
        ax[1, 1].set_yscale('symlog', linthresh=1e-10); ax[1, 1].set_ylabel('relative drift'); ax[1, 1].legend(fontsize=8)
        ax[1, 2].plot(t, T['M_excl'] / a.mstar); ax[1, 2].set_yscale('symlog', linthresh=1e-14); ax[1, 2].set_ylabel('excluded mass / M*')
        for k in [c for c in T if c.endswith('_seg') or c == 'exc_absorbed_rf_seg']:
            if 'mom' in k:
                continue
            ax[1, 3].plot(t, segsum(T, k), label=k.replace('_seg', ' (summed)'))
        if 'M_BH' in T:
            ax4 = ax[1, 3].twinx(); ax4.plot(t, T['M_BH'] - T['M_BH'][0], 'k:', lw=0.8); ax4.set_ylabel(r'$M_{BH}-M_{BH}(0)$')
        ax[1, 3].set_yscale('symlog', linthresh=1e-16); ax[1, 3].legend(fontsize=7); ax[1, 3].set_ylabel('accreted / absorbed')
        xl(ax); fig.suptitle(f'{a.label}: Tier 1'); save(fig, 'tier1')
        summ['tier1'] = {nm: {k: at(T, k, tt) for k in ('rho_max', 'K_at_rhomax', 'K_max_dense', 'M_bound_E', 'M_bound_EB', 'M',
                              'Kmw_rho_ge_0.1', 'Kmw_rho_ge_1e-3', 'M_in_rm')} for nm, tt in {**tsel, 'last': T['time'][-1]}.items()}
        summ['tier1']['drift'] = {k: float(T[k][-1] / T[k][0] - 1) for k in ('M', 'E_Killing', 'L_z')}
    # ---- dmde
    if D is not None:
        hk = [k for k in D if k.startswith('hE[') or k.startswith('hE(')]   # '(a,b]' = the E < -4 dE wings (bins 91-101); omitted before 2026-12-09
        H1 = np.array([D[k] for k in hk]).T
        HB = np.array([D[k] for k in D if k.startswith('hEB[') or k.startswith('hEB(')]).T
        bad = (H1 < 0).any(1) | (HB < 0).any(1)
        summ['dmde_rows_dropped_negative'] = int(bad.sum())
        keep = ~bad
        td = D['time'][keep]; H1 = H1[keep]
        edges = -4 + 0.1 * np.arange(81)
        core = np.array([D[f'hE[{edges[b]:.1f},{edges[b + 1]:.1f})'][keep] for b in range(80)]).T
        tot = H1.sum(1)
        hn = core / np.maximum(tot[:, None], 1e-300)
        fb = np.array([hn[n, :40].sum() for n in range(len(td))]) + np.array([H1[n, 91:].sum() / tot[n] for n in range(len(td))])
        F = np.full(len(td), np.nan)
        for n in range(len(td)):
            j = np.searchsorted(td, td[n] - a.frozen_window)
            if j < n and abs(td[j] - (td[n] - a.frozen_window)) < 2.5:
                F[n] = 0.5 * np.abs(hn[n] - hn[j]).sum()
        froz = [float(td[n]) for n in range(len(td)) if np.isfinite(F[n]) and F[n] < a.frozen_tol and td[n] > tp]
        summ['dmde_frozen'] = {'window': a.frozen_window, 'tol': a.frozen_tol, 't_first': froz[0] if froz else None,
                               'F_last': float(F[-1]) if len(F) and np.isfinite(F[-1]) else None}
        fig, ax = plt.subplots(1, 4, figsize=(20, 4.6))
        drawn = []
        for tt in [tp - 50, tp, tp + 50, tp + 100, tp + 150, td[-1]]:
            if td[0] <= tt <= td[-1] and all(abs(tt - d) > 2.5 for d in drawn):   # the last time can coincide with a fixed one
                drawn.append(tt)
                n = int(np.argmin(np.abs(td - tt)))
                sc = dmde_scale(D['dE'][keep][n]) if 'dE' in D else dmde_scale(0.677 / 16.4 ** 2)   # R-310: into tde_star.DE
                ax[0].step(edges[:-1] * sc, hn[n] / (0.1 * sc), where='post', label=f't-t_p={td[n] - tp:.0f}')
        ax[0].set_yscale('log'); ax[0].set_ylim(1e-3, 3); ax[0].set_xlabel(r'$E/\Delta E$  ($\Delta E = R_*/r_t^2$, TOV star)'); ax[0].set_ylabel(r'$(1/M)dM/d(E/\Delta E)$')
        ax[0].legend(fontsize=7); ax[0].set_title('dM/dE (in-run, r>=rcut)')
        ax[1].plot(td - tp, F); ax[1].axhline(a.frozen_tol, color='r', ls=':'); ax[1].set_yscale('log')
        ax[1].set_title(f'frozen metric (window {a.frozen_window:.0f} M)'); ax[1].set_xlabel(r'$t-t_p$')
        n = len(td) - 1
        for name, off, nb2, ylab, ext in [('hEl', 204, 34, r'$l_z$ bin (0.5 from -8)', 2), ('hEc', 1632, 20, r'cos $\iota$ bin', 3)]:
            Z = np.array([[D[f'{name}_e{e}_{"l" if name == "hEl" else "c"}{c}'][keep][n] for c in range(nb2)] for e in range(42)])
            ax[ext].imshow(np.log10(np.maximum(Z.T / tot[n], 1e-6)), origin='lower', aspect='auto', vmin=-5, vmax=0, cmap='magma')
            ax[ext].set_xlabel('E bin (0.2 dE from -4; 40, 41 = below, above)'); ax[ext].set_ylabel(ylab)
            ax[ext].set_title(f'{name} at t-t_p={td[n] - tp:.0f} (log10 dM/M)')
        save(fig, 'dmde')
        summ['dmde'] = {'t_last': float(td[-1]), 'bound_fraction_last': float(fb[-1])}
    # ---- spin
    if S is not None:
        t = S['time'] - tp
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
        for r, lb in [('r1', '1 M'), ('r2', '2 M'), ('r3', '4 M'), ('rho', r'$\rho>10^{-3}\rho_{max}$')]:
            ax[0].plot(t, S[r + '_Jspin_D_z'], label=lb); ax[1].plot(t, S[r + '_M'] / a.mstar, label=lb)
            J = np.stack([S[r + '_Jspin_D_' + c] for c in 'xyz'], 1)
            ax[2].plot(t, np.degrees(np.arccos(np.clip(J[:, 2] / np.maximum(np.linalg.norm(J, axis=1), 1e-300), -1, 1))), label=lb)
        ax[0].set_ylabel(r'$J_{spin,z}$'); ax[1].set_ylabel('region mass / M*'); ax[2].set_ylabel('spin axis to z [deg]')
        for x in ax:
            x.legend(fontsize=7)
        xl(ax); save(fig, 'spin')
        summ['spin'] = {nm: {r: at(S, r + '_Jspin_D_z', tt) for r in ('r1', 'r2', 'r3', 'rho')} for nm, tt in {**tsel, 'last': S['time'][-1]}.items()}
    # ---- moments
    if M is not None:
        t = M['time'] - tp
        fig, ax = plt.subplots(1, 4, figsize=(20, 4.4))
        cx, cy = M['H_DX_x'] / M['H_M'], M['H_DX_y'] / M['H_M']
        ax[0].plot(cx, cy); ax[0].plot(0, 0, 'ko'); ax[0].set_aspect('equal'); ax[0].set_title('centroid about the hole (H frame)')
        ax[1].plot(t, M['H_J_S_z'], label='J_z (S)'); ax[1].plot(t, M['H_L_D_z'], label='L_z (D v)'); ax[1].legend(fontsize=8); ax[1].set_title('angular momentum about the hole')
        ax[2].plot(t, M['L_Jspin_D_z'], label='J_spin (D)'); ax[2].plot(t, M['L_Jspin_S_z'], label='J_spin (S)')
        if 'L_Jspin_Sc_z' in M:
            ax[2].plot(t, M['L_Jspin_Sc_z'], ls='--', label='J_spin (S, bulk u removed)'); ax[2].legend(fontsize=8); ax[2].set_title('local region (2 M) spin')
        ax[3].plot(t, np.abs(M['L_corr_DY_x']) + 1e-40); ax[3].set_yscale('log'); ax[3].set_title('|residual first moment| (precision)')
        xl(ax[1:]); save(fig, 'moments')
    # ---- ham
    if H is not None:
        t = H['time'] - tp
        fig, ax = plt.subplots(1, 4, figsize=(20, 4.4))
        for reg, ls in [('star', '-'), ('far', '--')]:
            for q, c in [('HX', 'C0'), ('HLb', 'C1'), ('HLbbg', 'C2')]:
                ax[0].plot(t, H[f'L2_{q}_{reg}'], ls=ls, color=c, label=f'{q} {reg}')
        ax[0].plot(t, H['L2_Hbg_far'], 'k:', label='H_bg far (check)'); ax[0].set_yscale('log'); ax[0].legend(fontsize=7); ax[0].set_title('L2 Hamiltonian constraint')
        ax[1].plot(t, H['L2_matter_star'], label='matter star'); ax[1].plot(t, H['L2_HX_star'], label='H_X star'); ax[1].set_yscale('log'); ax[1].legend(fontsize=8)
        ax[1].set_title('H against its matter source')
        ax[2].plot(t, H['L2_dAhat_Lbbg_star'] / np.maximum(H['L2_AhatX_star'], 1e-300), label='star'); ax[2].plot(t, H['L2_dAhat_Lbbg_far'] / np.maximum(H['L2_AhatX_far'], 1e-300), label='far')
        ax[2].set_yscale('log'); ax[2].legend(fontsize=8); ax[2].set_title(r'$|\hat A_{kcfc\_bg}-\hat A_X|/|\hat A_X|$')
        ax[3].plot(t, H['L2_AhatX_star']**2 / 8 / np.maximum(H['L2_matter_star'], 1e-300)); ax[3].set_yscale('log')
        ax[3].set_title(r'$(\hat A_X^2/8)/(2\pi\tilde U/\psi)$ in the star')
        xl(ax); save(fig, 'ham')
        summ['ham'] = {nm: {k: at(H, k, tt) for k in ('L2_HX_star', 'L2_HLbbg_star', 'L2_matter_star', 'L2_AhatX_star',
                            'L2_dAhat_Lbbg_star', 'L2_HX_far', 'max_HX_far')} for nm, tt in {**tsel, 'last': H['time'][-1]}.items()}
    json.dump(summ, open(os.path.join(a.out, f'{a.label}_summary.json'), 'w'), indent=1, default=float)
    print(f'{a.label}: ' + ', '.join(k for k, v in summ['have'].items() if v) + f'; {len(summ["figures"])} figures -> {a.out}')


if __name__ == '__main__':
    main()
