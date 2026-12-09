#!/usr/bin/env python3
"""R-302 3(a): the exact reference for fixred_unit_test.cpp. Per case: S = sum trunc(x 2^(128 - e)) over the rows
of each bin (Python integers: exact), the C++ limbs L = l2 2^76 + l1 2^38 + l0 must equal S exactly, and
ToReal must be within 1 ulp of S 2^(e - 128) (it is assembled limb by limb in double).
    fixred_unit_check.py DIR   (exit 1 on any failure)"""
import glob, math, sys
from fractions import Fraction

bad = 0
for rows in sorted(glob.glob(f'{sys.argv[1]}/*.rows')):
    name = rows[:-5].rsplit('/', 1)[1]
    fh = open(rows); e, nbin, n = map(int, fh.readline().split())
    S = [0] * nbin
    for line in fh:
        b, x = line.split()
        v = Fraction(float.fromhex(x)) * Fraction(2) ** (128 - e)
        S[int(b)] += math.trunc(v)
    worst_ulp, nbad = 0.0, 0
    for n_, line in enumerate(open(rows[:-5] + '.limbs')):
        l0, l1, l2, r = line.split()
        L = int(l2) * 2 ** 76 + int(l1) * 2 ** 38 + int(l0)
        if L != S[n_]:
            nbad += 1
            continue
        exact = Fraction(S[n_]) * Fraction(2) ** (e - 128)
        got = float.fromhex(r)
        if exact != 0:
            ulp = math.ulp(float(exact))
            worst_ulp = max(worst_ulp, float(abs(Fraction(got) - exact) / Fraction(ulp)))
        elif got != 0.0:
            nbad += 1
    ok = nbad == 0 and worst_ulp <= 1.0
    bad += 0 if ok else 1
    tot = sum(S)
    print(f'{name}: bins {nbin}, limb mismatches {nbad}, ToReal worst {worst_ulp:.3f} ulp, '
          f'|sum|/max row ~ 2^{math.log2(abs(tot)) - (128 - 14) if tot else float("-inf"):.1f} -> {"PASS" if ok else "FAIL"}')
sys.exit(1 if bad else 0)
