#!/usr/bin/env python3
"""TDE analysis driver (skill tde-analysis-update): for every run in RUNS, the in-run-reduction dashboard
(tde_red_dashboard.py), optionally the global+local animation (anim_global_local.py), and a cross-run table and figure
against the penetration factor beta (the atlas view). Read-only on the runs; login node, nice.

Outputs:
  <code>/results/tde_analysis/<run>/            dashboard PNGs + <run>_summary.json (git-tracked, small)
  <flare>/analysis/tde/<run>/                    animations (large; not in git)
  <code>/results/tde_analysis/manifest.json      one entry per run: beta, r_p, t_p, the summary's key numbers
  <code>/results/tde_analysis/atlas.png, atlas.csv  key numbers against beta at t_p - 50, t_p, t_p + 50, the last time

    tde_analysis.py [--runs a,b,...] [--anim] [--skip-dash] [--list]

Adding a run: append to RUNS (segments in time order; t_p from the deck/IC; r_p areal; label = the directory's name
unless given). A run without .red outputs (before proj/tde cd2f3cad) gets only the animation."""
import argparse, json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_star import R_STAR, RT, DE, dmde_scale  # noqa: E402  (R-310: the TOV star)

HERE = os.path.dirname(os.path.abspath(__file__))
R = '/lus/flare/projects/CompactBinaryMerger/tlam/athenak_run/cfc'
CODE = '/home/tlam/athenak_tde_project/code/results/tde_analysis'
ANIM = '/lus/flare/projects/CompactBinaryMerger/tlam/analysis/tde'
PY = '/opt/aurora/26.181.0/frameworks/aurora_frameworks-2026.1.0/bin/python3'

# name: segments (comma list), t_p, r_p (areal), dx (finest), note
RUNS = {
    'c332_P18_dx64': dict(segs=f'{R}/c332_r300/P64', tp=491.1, rp=18.0, dx='1/64', note='R-300, 32^3, 8 nodes; red from t=0 (tde_dmde before C1 corrupt, dropped), tde_ham from C1'),
    'c336_R66': dict(segs=f'{R}/c336_deep/R66', tp=448.25, rp=6.6, dx='1/32', note='deep-encounter test (user 2026-12-04), tde_ham 0.5 M'),
    'c336_R50': dict(segs=f'{R}/c336_deep/R50', tp=448.90, rp=5.0, dx='1/32', note='deep-encounter test (user 2026-12-04), tde_ham 0.5 M'),
    'c340_P10_dx32': dict(segs=f'{R}/c340_p10/P32', tp=459.8, rp=10.0, dx='1/32', note='R-303 (iii): P10 science deck, 1/32 partner of c340_P10_dx64, 2 nodes'),
    'c340_P10_dx64': dict(segs=f'{R}/c340_p10/P64', tp=459.8, rp=10.0, dx='1/64', note='R-303 (iii): P10 at dx 1/64 with 32^3 (same tree), 8 nodes'),
    'c350_R50_fine': dict(segs='/lus/flare/projects/CompactBinaryMerger/tlam/analysis/tde/c350_R50_fine/shadow/R50pre,/lus/flare/projects/CompactBinaryMerger/tlam/analysis/tde/c350_R50_fine/shadow/A1', tp=448.90, rp=5.0, dx='1/32',
                          note='R50 from P with the fine hole (amr_level_bh 5) + dual_energy_excision_guard (C-317/C-318); c336 R50 cut at P (mirror R50pre: hst from checkpoints/P, red rows t <= t_p, dumps before P), then c350 A1 (mirror: its deck as parfile.par)'),
    'c353_R66_fine': dict(segs='/lus/flare/projects/CompactBinaryMerger/tlam/analysis/tde/c353_R66_fine/shadow/R66pre,/lus/flare/projects/CompactBinaryMerger/tlam/athenak_run/cfc/c353_r66fine/A1', tp=448.25, rp=6.6, dx='1/32',
                          note='R66 rerun from P with the debris-aware fine hole + excision guard (c353, run in the c285 chain); c336 R66 cut at P (mirror R66pre), then c353 A1'),
    'c356_R66_dx64': dict(segs=f'{R}/c356_deep64/R66H', tp=448.25, rp=6.6, dx='1/64',
                          note='R66 at 1/64 (32^3) with the excision guard + debris-aware fine hole from t = 0 (c356); in progress to t_p + 50'),
    'c356_R50_dx64': dict(segs=f'{R}/c356_deep64/R50H', tp=448.9, rp=5.0, dx='1/64',
                          note='R50 at 1/64 (32^3) with the excision guard + debris-aware fine hole from t = 0 (c356); in progress to t_p + 50'),
    'c327_P18': dict(segs=f'{R}/c327_p18sci/P18S', tp=491.1, rp=18.0, dx='1/32', note='P18 reference (no red outputs; animation only)'),
    'c338_T4a0': dict(segs='/lus/flare/projects/CompactBinaryMerger/tlam/analysis/tde/c338_T4a0/shadow/s1,/lus/flare/projects/CompactBinaryMerger/tlam/analysis/tde/c338_T4a0/shadow/s2,/lus/flare/projects/CompactBinaryMerger/tlam/analysis/tde/c338_T4a0/shadow/s3', tp=512.78, rp=49.2, dx='1/32', anim_periapsis=0.0,
                      note='a = 0 twin of Kerr K-033 T4 (V5c flyby, beta 0.33, tilted into x-y), wip/kerr b35/b37; red outputs from s3; no trumpet geodesic overlay'),
    'c203_P10': dict(segs=f'{R}/c203_chain/L32_P10_r82', tp=459.8, rp=10.0, dx='1/32', note='P10 (no red outputs; animation only)'),
}


def has_red(segs):
    import glob
    return any(glob.glob(os.path.join(s, '*.red')) for s in segs.split(','))


def run(cmd, log):
    with open(log, 'w') as f:
        return subprocess.call(['nice'] + cmd, stdout=f, stderr=subprocess.STDOUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default=''); ap.add_argument('--anim', action='store_true')
    ap.add_argument('--skip-dash', action='store_true'); ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    names = [n for n in (a.runs.split(',') if a.runs else RUNS)]
    if a.list:
        for n, r in RUNS.items():
            print(f'{n:16s} r_p {r["rp"]:5.1f} beta {RT / r["rp"]:.2f} t_p {r["tp"]:7.2f} dx {r["dx"]:5s} red={has_red(r["segs"])}  {r["note"]}')
        return
    os.makedirs(CODE, exist_ok=True)
    man = json.load(open(f'{CODE}/manifest.json')) if os.path.exists(f'{CODE}/manifest.json') else {}
    for n in names:
        r = RUNS[n]; out = f'{CODE}/{n}'; os.makedirs(out, exist_ok=True)
        ent = dict(r, beta=RT / r['rp'])
        if not a.anim:   # keep the last animation's record when only the dashboards are refreshed
            ent.update({k: v for k, v in man.get(n, {}).items() if k.startswith('anim_')})
        if has_red(r['segs']) and not a.skip_dash:
            rc = run([PY, f'{HERE}/tde_red_dashboard.py', r['segs'], '--tp', str(r['tp']), '--label', n, '--out', out], f'{out}/dashboard.log')
            ent['dashboard_rc'] = rc
            sp = f'{out}/{n}_summary.json'
            if os.path.exists(sp):
                ent['summary'] = json.load(open(sp))
        if a.anim:
            ad = f'{ANIM}/{n}'; os.makedirs(ad, exist_ok=True)
            rc = run([PY, f'{HERE}/anim_global_local.py', r['segs'], '--label', n, '--half', '40', '--rt', str(RT),
                      '--periapsis', str(r.get('anim_periapsis', r['rp'])), '--mesh', '0.4', '--out', ad], f'{ad}/anim.log')
            ent['anim_rc'] = rc; ent['anim_dir'] = ad
        man[n] = ent
        print(f'{n}: dashboard_rc={ent.get("dashboard_rc")} anim_rc={ent.get("anim_rc")}')
    json.dump(man, open(f'{CODE}/manifest.json', 'w'), indent=1, default=float)
    atlas(man)


def atlas(man):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = []
    keys = [('bound E<0', 'tier1', 'M_bound_E', 'M'), ('Kmw(rho>=0.1rc)-1', 'tier1', 'Kmw_rho_ge_0.1', None),
            ('Kmw(rho>=1e-3rc)-1', 'tier1', 'Kmw_rho_ge_1e-3', None), ('rho_max/rho_c', 'tier1', 'rho_max', 3.24e-4),
            ('J_spin,z (rho region)', 'spin', 'rho', None), ('H_X star', 'ham', 'L2_HX_star', None),
            ('Ahat^2/8 / matter (star)', 'ham', 'ratio', None), ('|dAhat|/|Ahat| (star)', 'ham', 'dA', None)]
    for n, e in man.items():
        s = e.get('summary')
        if not s:
            continue
        for when in ('tp-50', 'tp', 'tp+50', 'last'):
            row = {'run': n, 'beta': e['beta'], 'when': when}
            for lab, blk, k, norm in keys:
                b = s.get(blk, {}).get(when) if isinstance(s.get(blk), dict) else None
                v = None
                if b:
                    if blk == 'ham' and k == 'ratio':
                        if b.get('L2_AhatX_star') and b.get('L2_matter_star'):
                            v = b['L2_AhatX_star']**2 / 8 / b['L2_matter_star']
                    elif blk == 'ham' and k == 'dA':
                        if b.get('L2_AhatX_star'):
                            v = b['L2_dAhat_Lbbg_star'] / b['L2_AhatX_star']
                    else:
                        v = b.get(k)
                        if v is not None and norm == 'M':
                            v = v / b['M'] if b.get('M') else None
                        elif v is not None and isinstance(norm, float):
                            v = v / norm
                        elif v is not None and lab.startswith('Kmw'):
                            v = v - 1
                row[lab] = v
            rows.append(row)
    if not rows:
        return
    import csv
    with open(f'{CODE}/atlas.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    labs = [k[0] for k in keys]
    fig, ax = plt.subplots(2, 4, figsize=(18, 8))
    for i, lab in enumerate(labs):
        x = ax.flat[i]
        for when, mk in [('tp-50', 's'), ('tp', 'o'), ('tp+50', '^'), ('last', 'D')]:
            pts = [(r['beta'], r[lab]) for r in rows if r['when'] == when and r.get(lab) is not None]
            if pts:
                b, v = zip(*sorted(pts)); x.plot(b, v, mk + '-', label=when)
        x.set_xlabel(r'$\beta = r_t/r_p$'); x.set_title(lab, fontsize=10)
        if lab.startswith(('H_X', 'Ahat', '|dAhat', 'Kmw')):
            x.set_yscale('symlog' if lab.startswith('Kmw') else 'log', **({'linthresh': 1e-5} if lab.startswith('Kmw') else {}))
        x.legend(fontsize=7)
    fig.suptitle('TDE runs against beta (in-run reductions)'); fig.tight_layout()
    fig.savefig(f'{CODE}/atlas.png', dpi=100); plt.close(fig)
    print(f'atlas: {len(rows)} rows -> {CODE}/atlas.png, atlas.csv')


if __name__ == '__main__':
    main()
