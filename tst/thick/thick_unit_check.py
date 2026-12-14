#!/usr/bin/env python3
"""amr_thick (R-321): compare the C++ host estimator (tde_thick_estimator.hpp, via thick_unit_test) with the offline
emulator r321_emulate.py (block_stats + req_level, variant 'cal') on synthetic blocks:
  tilted thin Gaussian layers, layers centred on a block face (mirror rule), smooth blobs that span the block
  (contained rule), a top-hat slab, and random tilted layers; for nx = 32 and 16.
    module load frameworks; thick_unit_check.py BIN WORKDIR   (R321_DIR: the emulator's directory)
Exit 1 if a required level, the contained / one-face flags differ, or sigma differs by more than 1e-8 (relative)."""
import os, subprocess, sys
import numpy as np

R321 = os.environ.get('R321_DIR', os.path.expanduser('~/athenak_tde_project/code/results/r321'))
sys.path.insert(0, R321)
import r321_emulate as E   # noqa: E402

BIN, WORK = sys.argv[1], sys.argv[2]
os.makedirs(WORK, exist_ok=True)
DX0, NW, L, TOP = 0.5, 8.0, 3, 6          # root cell 0.5; blocks at level 3; cap level 6


def cases(nx, rng):
    w = 32*DX0/2**L                          # block width (lattice level L, nb = 32 root cells per block side)
    h = w/nx
    c = (np.arange(nx) + 0.5)*h
    Z, Y, X = np.meshgrid(c, c, c, indexing='ij')   # rho[k, j, i]
    P = np.stack([X, Y, Z], -1)
    out = []

    def layer(nrm, p0, sig, prof='gauss', bg=1e-3):
        n = np.asarray(nrm, float); n /= np.linalg.norm(n)
        d = (P - np.asarray(p0)) @ n
        f = np.exp(-0.5*(d/sig)**2) if prof == 'gauss' else (np.abs(d) < sig).astype(float)
        return f + bg
    mid = [w/2]*3
    out.append(('tilted layer 1.5 cells', layer([0.25, 0.35, 1.0], mid, 1.5*h)))
    out.append(('tilted layer 0.6 cells', layer([0.25, 0.35, 1.0], mid, 0.6*h)))
    out.append(('tilted layer 4 cells', layer([-0.4, 0.2, 1.0], mid, 4.0*h)))
    out.append(('layer on the low z face, 3 cells', layer([0, 0, 1.0], [w/2, w/2, 0.0], 3.0*h)))
    out.append(('tilted layer on the low z face', layer([0.1, 0.05, 1.0], [w/2, w/2, 0.0], 2.0*h)))
    out.append(('layer on the high x face', layer([1.0, 0.1, 0.0], [w, w/2, w/2], 1.2*h)))
    out.append(('top-hat slab 5 cells, tilted', layer([0.3, 1.0, 0.2], mid, 2.5*h, 'tophat')))
    r2 = ((P - np.asarray(mid))**2).sum(-1)
    out.append(('smooth blob spanning the block', np.exp(-0.5*r2/(0.5*w)**2)))
    S = np.array([0.6, 0.6, 0.15])*w
    out.append(('elongated blob, interior', np.exp(-0.5*(((P - np.asarray(mid))/S)**2).sum(-1)) + 1e-4))
    out.append(('wide layer spanning along its normal', layer([0.2, 0.1, 1.0], mid, 0.4*w)))
    for q in range(24):
        n = rng.normal(size=3)
        p0 = rng.uniform(0.0, w, 3)
        sig = h*np.exp(rng.uniform(np.log(0.4), np.log(8.0)))
        out.append((f'random layer {q}', layer(n, p0, sig, bg=10**rng.uniform(-5, -2))))
    return out, w, h


def run(nx, rng):
    cs, w, h = cases(nx, rng)
    fn = f'{WORK}/blocks_nx{nx}.bin'
    with open(fn, 'wb') as fp:
        np.array([len(cs), nx], np.int32).tofile(fp)
        np.array([h, DX0, NW, E.CAL], np.float64).tofile(fp)
        np.array([TOP], np.int32).tofile(fp)
        for _, rho in cs:
            np.ascontiguousarray(rho, np.float64).tofile(fp)
    res = subprocess.run([BIN, fn], capture_output=True, text=True, check=True).stdout.split('\n')
    cpp = [ln.split() for ln in res if ln.strip()]
    # emulator: block b at lattice index (64 + 2 (b % 8), 64 + 2 (b // 8), 64) of level L, all cells at once
    lat = E.Lattice(32, DX0, L)
    xs, ys, zs, rr = [], [], [], []
    c = (np.arange(nx) + 0.5)*h
    Z, Y, X = np.meshgrid(c, c, c, indexing='ij')
    for b, (_, rho) in enumerate(cs):
        xs.append((X + 2*(b % 8)*w).ravel()); ys.append((Y + 2*(b//8)*w).ravel()); zs.append(Z.ravel()); rr.append(rho.ravel())
    C = dict(x=np.concatenate(xs), y=np.concatenate(ys), z=np.concatenate(zs), rho=np.concatenate(rr))
    C['h'] = np.full(len(C['x']), h)
    st = E.block_stats(lat, L, C)
    bb = np.arange(len(cs))
    keys = lat.key(L, 2*(bb % 8)*w + w/2, 2*(bb//8)*w + w/2, np.full(len(cs), w/2))
    idx = np.searchsorted(st['keys'], keys)
    req_e = E.req_level(st['sigm']/E.CAL, NW, DX0, TOP)
    bad = 0
    print(f'nx = {nx} (B = weight bits; block width {w}, cell {h}, dx0 {DX0}, N_w {NW}, cal {E.CAL}, cap level {TOP})')
    print(f'  {"case":40s} {"sigma_emu":>12s} {"sigma_cpp":>12s} {"rel.diff":>9s} {"spans e/c":>9s} '
          f'{"1face e/c":>9s} {"req e/c":>7s}')
    for b, (name, _) in enumerate(cs):
        k = idx[b]
        _, ok, sig, sigm, spans, t1, ax, fwhm, req = cpp[b]
        sig, sigm, spans, t1, req = float(sig), float(sigm), int(spans), int(t1), int(req)
        se, sme = st['sig'][k], st['sigm'][k]
        rel = abs(sig - se)/max(se, 1e-300)
        sp_e, t1_e, rq_e = int(st['spans'][k]), int(st['touch1'][k]), int(req_e[k])
        # the criterion's own want: none for a contained block, else the required level
        okk = rel < 1e-8 and spans == sp_e and t1 == t1_e and req == rq_e and abs(sigm - sme)/max(sme, 1e-300) < 1e-8
        bad += 0 if okk else 1
        print(f'  {name:40s} {se:12.6e} {sig:12.6e} {rel:9.1e} {sp_e:>4d}/{spans:<4d} {t1_e:>4d}/{t1:<4d} '
              f'{rq_e:>3d}/{req:<3d} {"" if okk else "  <-- MISMATCH"}')
    return bad, len(cs)


rng = np.random.default_rng(321)
tot_bad = tot = 0
for nx in (32, 16):
    b, n = run(nx, rng)
    tot_bad += b; tot += n
print(f'{tot - tot_bad}/{tot} blocks agree -> {"PASS" if tot_bad == 0 else "FAIL"}')
sys.exit(1 if tot_bad else 0)
