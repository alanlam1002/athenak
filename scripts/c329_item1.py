#!/usr/bin/env python3
"""c329 (R-294 item 1): per block-size arm, from out.log, mem.log, user.hst and the prim_3d dumps:
  blocks and refined volume per level (the last 3D dump's block geometry), s per cycle (wall between cycles 20 and
  the last, excluding the start-up), node-h per M (nodes x wall/sim time over the same cycles), the MG share
  (PHASE_TIMERS mg / wall, summed), peak xpu-smi memory per tile, and against the reference arm at matched t:
  rho_max (user.hst, interpolated), and the mass-weighted K/K0 (K = P/rho^Gamma, K0 = kappa) of the core
  (rho >= 0.1 rho_c) and the outer layers (1e-3 <= rho/rho_c < 1e-2) from the 3D dumps at the same output times.
    c329_item1.py RUNDIR ARM [ARM ...] [--ref a16] [--nodes 2] [--json out.json]"""
import argparse, glob, json, os, re, sys, types
import numpy as np
sys.modules.setdefault('h5py', types.ModuleType('h5py'))
sys.path.insert(0, '/lus/flare/projects/CompactBinaryMerger/tlam/athenak_tde_worktrees/riemann_frame/vis/python')
import bin_convert as bc   # noqa: E402
RC, KAP, GAM, H, DX0 = 3.24e-4, 1.2346626297e-2, 5.0/3.0, 128.0, 2.0


def logstats(d):
    el = [(int(c), float(t), float(e)) for e, c, t in
          re.findall(r'elapsed=([0-9.e+]+) cycle=([0-9]+) time=([0-9.e+-]+)', open(f'{d}/out.log').read())]
    el = sorted({c: (c, t, e) for c, t, e in el}.values())
    c0 = next((x for x in el if x[0] >= 20), el[0]); c1 = el[-1]
    wall = c1[2] - c0[2]; sim = c1[1] - c0[1]; ncyc = c1[0] - c0[0]
    pt = re.findall(r'PHASE_TIMERS cycle=\d+ time=\S+ cycles=(\d+) wall=([0-9.e+]+) .*? mg=([0-9.e+]+)', open(f'{d}/out.log').read())
    mg = sum(float(m) for _, _, m in pt); pw = sum(float(w) for _, w, _ in pt)
    init = el[0][2]
    return dict(s_per_cycle=wall/ncyc, cycles=ncyc, sim_M=sim, wall_s=wall, init_s=init, mg_share=(mg/pw if pw else None),
                t_end=c1[1])


def memstats(d):
    v = [float(x) for x in re.findall(r'Tile \d+: ([0-9.]+)', open(f'{d}/mem.log').read())] if os.path.exists(f'{d}/mem.log') else []
    return dict(mem_peak_tile_MiB=max(v) if v else None)


def mesh(d):
    f = sorted(glob.glob(f'{d}/bin/*.prim_3d.*.bin'))[-1]; P = bc.read_binary(f)
    g = np.asarray(P['mb_geometry'], float); n = P['nx1_out_mb']; w = g[:, 1] - g[:, 0]
    lev = np.round(np.log2(DX0*n/w)).astype(int)
    out = {int(l): dict(blocks=int((lev == l).sum()), vol=float((w[lev == l]**3).sum())) for l in np.unique(lev)}
    return dict(nb=int(n), t_mesh=float(P['time']), levels=out, blocks=int(len(g)), Mcells=len(g)*n**3/1e6)


def kstats(f):
    P = bc.read_binary(f)
    g = np.asarray(P['mb_geometry'], float); n = P['nx1_out_mb']; h = (g[:, 1] - g[:, 0])/n
    rho = np.concatenate([np.asarray(P['mb_data']['dens'][b]).ravel() for b in range(len(g))]).astype(float)
    pr = np.concatenate([np.asarray(P['mb_data']['press'][b]).ravel() for b in range(len(g))]).astype(float)
    dv = np.repeat(h**3, n**3); m = rho*dv; K = pr/np.maximum(rho, 1e-300)**GAM/KAP
    def mw(s): return float((K[s]*m[s]).sum()/m[s].sum()) if s.any() else None
    return dict(t=float(P['time']), rho_max=float(rho.max()), K_core=mw(rho >= 0.1*RC),
                K_outer=mw((rho >= 1e-3*RC) & (rho < 1e-2*RC)), M=float(m.sum()))


def hst(d):
    f = glob.glob(f'{d}/*.user.hst')[0]
    A = np.array([[float(x) for x in l.split()] for l in open(f) if l.strip() and not l.startswith('#')])
    return A[:, 0], A[:, 2]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('arms', nargs='+')
    ap.add_argument('--ref', default='a16'); ap.add_argument('--nodes', type=int, default=2); ap.add_argument('--json')
    a = ap.parse_args(); R = {}
    for arm in a.arms:
        d = f'{a.run}/{arm}'
        s = dict(logstats(d)); s.update(memstats(d)); s.update(mesh(d))
        s['nh_per_M'] = a.nodes*s['wall_s']/3600/s['sim_M']
        s['k'] = {os.path.basename(f).split('.')[-2]: kstats(f) for f in sorted(glob.glob(f'{d}/bin/*.prim_3d.*.bin'))}
        R[arm] = s
    ref = R[a.ref]; th, rh = hst(f'{a.run}/{a.ref}')
    for arm, s in R.items():
        t, r = hst(f'{a.run}/{arm}'); tm = min(t[-1], th[-1])
        s['drhomax_rel_at_tmin'] = float(np.interp(tm, t, r)/np.interp(tm, th, rh) - 1.0); s['t_cmp'] = float(tm)
        for idx, kk in s['k'].items():
            kr = ref['k'].get(idx)
            if kr and abs(kr['t'] - kk['t']) < 1e-6:
                kk['dK_core'] = (kk['K_core'] - kr['K_core']) if kk['K_core'] and kr['K_core'] else None
                kk['dK_outer'] = (kk['K_outer']/kr['K_outer'] - 1) if kk['K_outer'] and kr['K_outer'] else None
                kk['drho_max'] = kk['rho_max']/kr['rho_max'] - 1
    for arm, s in R.items():
        print(f"== {arm}: nb {s['nb']}  blocks {s['blocks']} ({s['Mcells']:.1f} M cells, t {s['t_mesh']:.2f})  "
              f"s/cycle {s['s_per_cycle']:.3f}  nh/M {s['nh_per_M']:.4f}  speed vs ref {R[a.ref]['nh_per_M']/s['nh_per_M']:.2f}x  "
              f"MG share {s['mg_share']}  init {s['init_s']:.0f} s  mem peak/tile {s['mem_peak_tile_MiB']} MiB")
        print('   levels: ' + ' '.join(f"L{l}:{v['blocks']}/{v['vol']:.0f}M^3" for l, v in sorted(s['levels'].items())))
        print(f"   rho_max vs ref at t={s['t_cmp']:.2f}: {s['drhomax_rel_at_tmin']:+.2e}; dumps: " +
              ' '.join(f"t={k['t']:.1f} Kc={k['K_core']:.5f} Ko={k['K_outer']} dKc={k.get('dK_core')} dKo={k.get('dK_outer')}"
                       for k in s['k'].values()))
    if a.json: json.dump(R, open(a.json, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
