#!/usr/bin/env python3
"""R-300 analysis figures: a dx-1/64 32^3 run (c332) against its dx-1/32 16^3 twin (c327), t - t_p on the x axis.
  (a) rho_max/rho_c (user.hst rho-max, both runs);
  (b) the bound fractions M(E<0)/M and M(E_B<0)/M (c332 in-run tde_tier1; c327 offline points from --c327-dmde);
  (c) the mass-weighted K/K0 per density band (c332 tde_tier1);
  (d) J_spin,z in the four tde_spin regions (c332);
  (e) the mass-weighted K/K0 of the core (rho >= 0.1 rho_c) and the outer layers (1e-3..1e-2 rho_c) at each c332
      prim_3d dump paired with the nearest c327 dump within 0.3 M (c329_item1.kstats; cached in --cache);
  (f) dM/dE at C1: c332's in-run tde_dmde histogram against c327's tde_dmde.py npz (--c327-npz), per unit mass.
    c332_plots.py RUN332 RUN327 --tp 491.1 --out DIR [--c327-npz F.npz] [--cache kcache.json] [--kevery 4]"""
import argparse, glob, json, os, re, sys, types
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.modules.setdefault('h5py', types.ModuleType('h5py'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
RC = 3.24e-4
B = 'cfc_tde_wd_imbh_parabolic_tracker'


def red(run, var):
    lab, rows = None, []
    f = f'{run}/{B}.{var}.red'
    if not os.path.exists(f):
        return None
    for l in open(f):
        if l.startswith('#  [1]'):
            lab = [m.group(1) for m in re.finditer(r'\[\d+\]=(\S+)', l)]
        elif not l.startswith('#') and l.strip():
            rows.append([float(x) for x in l.split()])
    A = np.array(rows)
    _, i = np.unique(A[::-1, 0], return_index=True)
    A = A[::-1][i]
    return {k: A[:, j] for j, k in enumerate(lab)}


def hst(run):
    f = glob.glob(f'{run}/*.user.hst')[0]
    lab = None
    rows = []
    for l in open(f):
        if l.startswith('#  [1]'):
            lab = [m.group(1) for m in re.finditer(r'\[\d+\]=(\S+)', l)]
        elif not l.startswith('#') and l.strip():
            rows.append([float(x) for x in l.split()])
    A = np.array(rows)
    _, i = np.unique(A[::-1, 0], return_index=True)
    A = A[::-1][i]
    return {k: A[:, j] for j, k in enumerate(lab)}


def dump_times(run):
    out = {}
    for f in sorted(glob.glob(f'{run}/bin/*.prim_3d.*.bin')):
        h = open(f, 'rb').read(4096).decode('latin1')
        m = re.search(r'time=([0-9.eE+-]+)', h)
        if m:
            out[round(float(m.group(1)), 6)] = f
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run332'); ap.add_argument('run327')
    ap.add_argument('--tp', type=float, default=491.1)
    ap.add_argument('--out', default='.')
    ap.add_argument('--c327-npz', default=None)
    ap.add_argument('--cache', default=None)
    ap.add_argument('--kevery', type=int, default=4, help='use every Nth shared 3D dump before C0 (all after)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tp = a.tp
    T = red(a.run332, 'tde_tier1'); S = red(a.run332, 'tde_spin'); D = red(a.run332, 'tde_dmde')
    H2, H3 = hst(a.run332), hst(a.run327)
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    # (a)
    ax[0, 0].plot(H3['time'] - tp, H3['rho-max'] / RC, label='c327 dx 1/32, 16$^3$')
    ax[0, 0].plot(H2['time'] - tp, H2['rho-max'] / RC, label='c332 dx 1/64, 32$^3$')
    ax[0, 0].set_ylabel(r'$\rho_{max}/\rho_c$'); ax[0, 0].legend(); ax[0, 0].set_title('(a) peak density')
    # (b)
    ax[0, 1].plot(T['time'] - tp, T['M_bound_E'] / T['M'], label='c332 E<0 (in-run)')
    ax[0, 1].plot(T['time'] - tp, T['M_bound_EB'] / T['M'], label='c332 E$_B$<0 (in-run)')
    if a.c327_npz and os.path.exists(a.c327_npz):
        z = np.load(a.c327_npz, allow_pickle=True)
        for k in z.files:
            if k.startswith('t_'):
                i = k[2:]
                ax[0, 1].plot(float(z[k]) - tp, float(z['fb_' + i]), 'ko', ms=5)
                ax[0, 1].plot(float(z[k]) - tp, float(z['fbB_' + i]), 'ks', ms=5, mfc='none')
        ax[0, 1].plot([], [], 'ko', label='c327 offline E<0 (r>=3)'); ax[0, 1].plot([], [], 'ks', mfc='none', label='c327 offline E$_B$<0')
    ax[0, 1].set_ylabel('bound fraction'); ax[0, 1].set_ylim(0.4, 1.02); ax[0, 1].legend(fontsize=8)
    ax[0, 1].set_title('(b) bound mass')
    # (c)
    for b in ['1e-3', '1e-2', '0.1']:
        ax[0, 2].plot(T['time'] - tp, T['Kmw_rho_ge_' + b], label=r'$\rho\geq$' + b + r' $\rho_c$')
    ax[0, 2].set_ylabel(r'$\langle K/K_0\rangle_m$'); ax[0, 2].legend(); ax[0, 2].set_title('(c) c332 K/K0 by density band')
    # (d)
    for r, lab in [('r1', '1 M'), ('r2', '2 M'), ('r3', '4 M'), ('rho', r'$\rho>10^{-3}\rho_{max}$')]:
        ax[1, 0].plot(S['time'] - tp, S[r + '_Jspin_D_z'], label=lab)
    ax[1, 0].set_ylabel(r'$J_{spin,z}$ (D form)'); ax[1, 0].legend(); ax[1, 0].set_title('(d) c332 spin by region')
    # (e)
    cache = {}
    if a.cache and os.path.exists(a.cache):
        cache = json.load(open(a.cache))
    d2, d3 = dump_times(a.run332), dump_times(a.run327)
    # pairs: each c332 dump with the nearest c327 dump within 0.3 M (output times overshoot the
    # nominal ones by up to a step, so exact matches are rare)
    t3s = np.array(sorted(d3))
    pairs = {}
    for t in sorted(d2):
        j = int(np.argmin(np.abs(t3s - t)))
        if abs(t3s[j] - t) < 0.3:
            pairs[t] = float(t3s[j])
    shared = sorted(pairs)
    pre = [t for t in shared if t < 441.0][::a.kevery]
    sel = sorted(set(pre + [t for t in shared if t >= 441.0]))
    import c329_item1 as I
    for t in sel:
        key = f'{t:.6f}'
        if key not in cache:
            cache[key] = {'332': I.kstats(d2[t]), '327': I.kstats(d3[pairs[t]])}
            if a.cache:
                json.dump(cache, open(a.cache, 'w'), indent=1)
    ts = np.array(sorted(float(k) for k in cache))
    def col(run, q):
        return np.array([cache[f'{t:.6f}'][run][q] for t in ts])
    ax[1, 1].plot(ts - tp, col('327', 'K_core') - 1, 'o-', label='core c327')
    ax[1, 1].plot(ts - tp, col('332', 'K_core') - 1, 's-', label='core c332')
    ax[1, 1].plot(ts - tp, col('327', 'K_outer') - 1, 'o--', label='outer c327')
    ax[1, 1].plot(ts - tp, col('332', 'K_outer') - 1, 's--', label='outer c332')
    ax[1, 1].set_yscale('symlog', linthresh=1e-4); ax[1, 1].set_ylabel(r'$\langle K/K_0\rangle_m - 1$')
    ax[1, 1].legend(fontsize=8); ax[1, 1].set_title('(e) heating at shared 3D dumps')
    # (f)
    if D is not None:
        i = int(np.argmin(np.abs(D['time'] - 541.1)))
        dE = D['dE'][i]
        edges = -4 + 0.1 * np.arange(81)
        h = np.array([D[f'hE[{edges[b]:.1f},{edges[b + 1]:.1f})'][i] for b in range(80)])
        tot = sum(D[k][i] for k in D if k.startswith('hE['))
        ax[1, 2].step(edges[:-1], h / tot / 0.1, where='post', label=f'c332 in-run t={D["time"][i]:.1f}')
    if a.c327_npz and os.path.exists(a.c327_npz):
        z = np.load(a.c327_npz, allow_pickle=True)
        e = z['edges']
        for k in z.files:
            if k.startswith('H_'):
                j = k[2:]
                ax[1, 2].step(e[:-1], z[k], where='post', label=f'c327 offline t={float(z["t_" + j]):.1f}')
    ax[1, 2].set_yscale('log'); ax[1, 2].set_ylim(1e-3, 3); ax[1, 2].set_xlabel(r'$E/\Delta E$')
    ax[1, 2].set_ylabel(r'$(1/M)\,dM/d(E/\Delta E)$'); ax[1, 2].legend(fontsize=8); ax[1, 2].set_title('(f) dM/dE at C1')
    xmax = T['time'][-1] - tp + 20
    ax[0, 0].set_xlim(-tp - 10, xmax)
    for x in ax.flat[:5]:
        x.set_xlabel(r'$t - t_p$ [M]'); x.axvline(0, color='0.7', lw=0.8)
    fig.suptitle(f'R-300: P18 at dx 1/64 (c332) vs dx 1/32 (c327); t_p = {tp}')
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'c332_vs_c327.png'), dpi=110)
    with open(os.path.join(a.out, 'c332_vs_c327_kstats.txt'), 'w') as f:
        f.write('t  Kcore327 Kcore332 Kouter327 Kouter332 rhomax327 rhomax332\n')
        for t in ts:
            c = cache[f'{t:.6f}']
            f.write(f"{t:.3f} {c['327']['K_core']:.6f} {c['332']['K_core']:.6f} {c['327']['K_outer']:.6f} "
                    f"{c['332']['K_outer']:.6f} {c['327']['rho_max']:.6e} {c['332']['rho_max']:.6e}\n")
    print('wrote', os.path.join(a.out, 'c332_vs_c327.png'), len(ts), 'shared dumps')


if __name__ == '__main__':
    main()
