#!/usr/bin/env python3
"""c329 (R-294 item 0): offline emulator of the tde_track refinement (dyngr_tov.cpp TDERefineTracker) plus the
2:1 nesting (meshblock_tree.cpp MeshBlockTree::Refine), for a MeshBlock size nb, from a run's prim_3d density.

What the source does (dyngr_tov.cpp:1469-1668), and what is emulated here:
  - every criterion is per BLOCK: a block's own maximum density (block_rho_max, :1486-1499) against the cuts
    rho_frac*rho_max / rho_frac_fine*rho_max; with amr_buffer > 0, a block wants the debris level when its AABB
    lies within `buffer` (in M, strict <, AABB-to-AABB, :1590-1601) of any block above the cut;
  - the hole: AABB-to-puncture distance < amr_radius_bh -> amr_level_bh (:1574-1576);
  - the pin: a block overlapping |x_i| < amr_pin_box -> >= amr_pin_level (:1606-1611);
  - a block refines while its level < want (:1657-1660); 8 siblings derefine together.
  - 2:1 nesting: refining a level-l block creates its 26 level-l neighbours (meshblock_tree.cpp:152 ff.), i.e. the
    parent of every neighbour of a refined level-l block is refined at level l-1.
Not emulated: the derefinement hysteresis (amr_deref_frac*; a growing region is unaffected), the refinement cadence.
Hot blocks are taken at the cut's own target level (amr_level_debris / _fine), the steady state.

Lengths: box +-H (default 128), root dx = 2H/nroot_cells (128 cells -> dx 2); level l: dx_l = dx0/2^l, block width
w_l = nb*dx_l.
    c329_blocksize_emu.py PRIM3D RUNDIR --nb 16 32 64 [--keys k=v,...] [--label L] [--json out.json]
keys (defaults = the science deck): frac=1e-2 frac_fine=1e-2 lev_deb=5 lev_fine=6 buf=1.0 buf_fine=1.0 rbh=2.0
lev_bh=3 pin=1 pinbox=64 lmax=6"""
import argparse, json, sys, types, os, itertools
import numpy as np
sys.modules.setdefault('h5py', types.ModuleType('h5py'))
sys.path.insert(0, '/lus/flare/projects/CompactBinaryMerger/tlam/athenak_tde_worktrees/riemann_frame/vis/python')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bin_convert as bc   # noqa: E402
from c160_coldmax import xbh as XBH   # noqa: E402

DEF = dict(frac=1e-2, frac_fine=1e-2, lev_deb=5, lev_fine=6, buf=1.0, buf_fine=1.0, rbh=2.0, lev_bh=3,
           pin=1, pinbox=64.0, lmax=6, H=128.0, nroot=128)


def load(prim):
    P = bc.read_binary(prim)
    g = np.asarray(P['mb_geometry'], float); n = P['nx1_out_mb']; h = (g[:, 1] - g[:, 0])/n
    rho = np.stack([np.asarray(P['mb_data']['dens'][b]) for b in range(len(g))]).astype(float)
    ax = lambda lo: g[:, lo][:, None] + (np.arange(n) + 0.5)[None, :]*h[:, None]
    X = np.broadcast_to(ax(0)[:, None, None, :], rho.shape); Y = np.broadcast_to(ax(2)[:, None, :, None], rho.shape)
    Z = np.broadcast_to(ax(4)[:, :, None, None], rho.shape)
    return P['time'], g, n, h, rho, X, Y, Z


def actual_mesh(g, n, k):
    dx0 = 2*k['H']/k['nroot']; w = g[:, 1] - g[:, 0]
    lev = np.round(np.log2(dx0*n/w)).astype(int)
    out = {}
    for l in np.unique(lev):
        s = lev == l; out[int(l)] = dict(blocks=int(s.sum()), vol=float((w[s]**3).sum()))
    return out


def emulate(nb, k, cells, rho_max, xb):
    H = k['H']; dx0 = 2*H/k['nroot']; L = k['lmax']
    w = [nb*dx0/2**l for l in range(L + 1)]
    nlat = [int(round(2*H/w[l])) for l in range(L + 1)]
    X, Y, Z, rho = cells
    def hot_set(cut, lev):
        s = rho > cut
        i = np.floor((np.stack([X[s], Y[s], Z[s]], 1) + H)/w[lev]).astype(int)
        return np.unique(i, axis=0)
    cuts = [(k['frac']*rho_max, k['lev_deb'], k['buf'])]
    if k['lev_fine'] >= 0:
        cuts.append((k['frac_fine']*rho_max, k['lev_fine'], k['buf_fine']))
    hots = [(hot_set(c, lv), lv, b) for c, lv, b in cuts]
    R = [set() for _ in range(L + 1)]   # R[l]: level-l blocks that refine (want > l)
    def aabb(lev, idx):
        lo = np.asarray(idx)*w[lev] - H; return lo, lo + w[lev]
    for l in range(L):
        # the hole and the pin
        if k['lev_bh'] > l:
            r = k['rbh']; lo = np.floor((np.asarray(xb) - r + H)/w[l]).astype(int); hi = np.floor((np.asarray(xb) + r + H)/w[l]).astype(int)
            for i in itertools.product(*[range(max(0, a), min(nlat[l] - 1, b) + 1) for a, b in zip(lo, hi)]):
                a, b = aabb(l, i); c = np.clip(xb, a, b)
                if ((np.asarray(xb) - c)**2).sum() < r*r: R[l].add(i)
        if k['pin'] > l:
            lo = int(np.floor((-k['pinbox'] + H)/w[l])); hi = int(np.ceil((k['pinbox'] + H)/w[l])) - 1
            for i in itertools.product(range(max(0, lo), min(nlat[l] - 1, hi) + 1), repeat=3): R[l].add(i)
        # the debris cuts
        for hs, lv, b in hots:
            if lv <= l or len(hs) == 0: continue
            hlo = hs*w[lv] - H; hhi = hlo + w[lv]
            if b <= 0.0:   # own maximum only: the level-l block contains a hot cell
                for i in np.unique(np.floor((hlo + 0.5*w[lv] + H)/w[l]).astype(int), axis=0): R[l].add(tuple(i))
                continue
            cand = set()
            for a, c in zip(np.floor((hlo - b + H)/w[l]).astype(int), np.floor((hhi + b + H)/w[l]).astype(int)):
                for i in itertools.product(*[range(max(0, p), min(nlat[l] - 1, q) + 1) for p, q in zip(a, c)]):
                    cand.add(i)
            if not cand: continue
            C = np.array(sorted(cand)); clo = C*w[l] - H; chi = clo + w[l]
            ok = np.zeros(len(C), bool)
            for j in range(0, len(hs), 4096):   # AABB-AABB distance < b (strict)
                hl, hh = hlo[j:j+4096], hhi[j:j+4096]
                d = np.maximum(0.0, np.maximum(hl[None] - chi[:, None], clo[:, None] - hh[None]))
                ok |= ((d**2).sum(2) < b*b).any(1)
            for i in C[ok]: R[l].add(tuple(i))
    # 2:1 nesting, fine to coarse: the parent of every 26-neighbour of a refined level-l block refines at l-1
    for l in range(L - 1, 0, -1):
        for i in list(R[l]):
            for o in itertools.product((-1, 0, 1), repeat=3):
                j = tuple(a + d for a, d in zip(i, o))
                if all(0 <= x < nlat[l] for x in j): R[l - 1].add(tuple(x//2 for x in j))
    # existence: a refined level-l block needs its parent refined (fine to coarse already closed by the dilation)
    out = {}
    nroot = nlat[0]**3
    leaves0 = nroot - len(R[0]); out[0] = dict(blocks=leaves0, vol=leaves0*w[0]**3)
    for l in range(1, L + 1):
        kids = 8*len(R[l - 1]); ref = len(R[l]) if l < L else 0
        out[l] = dict(blocks=kids - ref, vol=(kids - ref)*w[l]**3)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('prim'); ap.add_argument('rundir')
    ap.add_argument('--nb', type=int, nargs='+', default=[16, 32, 64]); ap.add_argument('--keys', default='')
    ap.add_argument('--label', default=''); ap.add_argument('--json', default=None)
    a = ap.parse_args()
    k = dict(DEF)
    for kv in filter(None, a.keys.split(',')):
        key, v = kv.split('='); k[key] = type(DEF[key])(float(v)) if isinstance(DEF[key], int) else float(v)
    t, g, n, h, rho, X, Y, Z = load(a.prim)
    xb = list(XBH(a.rundir, t))
    rho_max = float(rho.max())
    res = dict(t=float(t), xbh=xb, rho_max=rho_max, keys=k, label=a.label, actual=actual_mesh(g, n, k), emu={})
    print(f'{a.label} t={t:.2f} x_BH={np.round(xb, 2).tolist()} rho_max={rho_max:.4e} keys={k}')
    act = res['actual']
    print('  actual (the run, nb=%d): ' % n + ' '.join(f'L{l}:{v["blocks"]}' for l, v in sorted(act.items())) +
          f'  total {sum(v["blocks"] for v in act.values())} blocks, {sum(v["blocks"] for v in act.values())*n**3/1e6:.1f} M cells')
    for nb in a.nb:
        e = emulate(nb, k, (X, Y, Z, rho), rho_max, xb); res['emu'][nb] = e
        nbk = sum(v['blocks'] for v in e.values())
        print(f'  emu nb={nb:2d}: ' + ' '.join(f'L{l}:{v["blocks"]}' for l, v in sorted(e.items())) +
              f'  total {nbk} blocks, {nbk*nb**3/1e6:.1f} M cells; fine-level volume (L>=5): '
              + ' '.join(f'L{l} {e[l]["vol"]:.1f}' for l in (5, 6) if l in e))
    if a.json: json.dump(res, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
