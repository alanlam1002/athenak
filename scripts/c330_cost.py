#!/usr/bin/env python3
"""c330 (R-294 item 2): per-phase cost of a chain run from out.log PHASE_TIMERS (cumulative per launch; a drop in
`cycles` = a new launch). Where launches overlap in t (a rerun from an earlier restart), the later launch wins.
Per phase [t0,t1): wall, sim time, node-h per M, MG share, mean nmb and cells, s/cycle.
    c330_cost.py OUT.LOG NB [--nodes 2] [--phases 0,200,441.1,491.1,541.1,641.1]"""
import argparse, re
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('log'); ap.add_argument('nb', type=int)
ap.add_argument('--nodes', type=int, default=2); ap.add_argument('--phases', default='0,200,441.1,491.1,541.1,641.1')
a = ap.parse_args()
pat = re.compile(r'PHASE_TIMERS cycle=(\d+) time=(\S+) cycles=(\d+) wall=(\S+) .*? mg=(\S+) .*?nmb=(\d+)')
launches, cur, prev = [], [], None
for l in open(a.log):
    m = pat.search(l)
    if not m: continue
    c, t, n, w, mg, nmb = int(m[1]), float(m[2]), int(m[3]), float(m[4]), float(m[5]), int(m[6])
    if prev is not None and n < prev: launches.append(cur); cur = []
    cur.append((c, t, n, w, mg, nmb)); prev = n
launches.append(cur)
rec = []   # intervals: (t0, t1, cycles, wall, mg, nmb at end)
for L in launches:
    for p, q in zip(L[:-1], L[1:]):
        rec.append([p[1], q[1], q[2]-p[2], q[3]-p[3], q[4]-p[4], q[5], len(rec)])
# later launch wins: drop records from earlier launches whose t1 > a later launch's first t0
starts = [(L[0][1], i) for i, L in enumerate(launches) if len(L) > 1]
keep = []; k = 0
for i, L in enumerate(launches):
    lt0 = [s for s, j in starts if j > i]
    later = min(lt0) if lt0 else np.inf
    for p, q in zip(L[:-1], L[1:]):
        if q[1] <= later + 1e-9: keep.append((p[1], q[1], q[2]-p[2], q[3]-p[3], q[4]-p[4], q[5]))
ph = [float(x) for x in a.phases.split(',')]
print(f'{a.log}: nb {a.nb}, {len(launches)} launches, {len(keep)} intervals')
print(f'{"phase":>16} {"sim M":>7} {"wall s":>8} {"nh":>6} {"nh/M":>7} {"s/cyc":>6} {"MG":>5} {"nmb":>6} {"Mcell":>6}')
tot = 0
for t0, t1 in zip(ph[:-1], ph[1:]):
    s = [r for r in keep if r[0] >= t0 - 1e-9 and r[1] <= t1 + 1e-6]
    if not s: continue
    sim = sum(r[1]-r[0] for r in s); wall = sum(r[3] for r in s); cyc = sum(r[2] for r in s); mg = sum(r[4] for r in s)
    nmb = sum(r[5]*r[2] for r in s)/cyc; nh = a.nodes*wall/3600; tot += nh
    print(f'{t0:7.1f}-{t1:7.1f} {sim:7.1f} {wall:8.0f} {nh:6.2f} {nh/sim:7.4f} {wall/cyc:6.3f} {mg/wall:5.2f} {nmb:6.0f} {nmb*a.nb**3/1e6:6.1f}')
print(f'total {tot:.2f} nh (timed cycles only; excludes init/IO outside PHASE_TIMERS)')
