#!/usr/bin/env python3
"""M2g (D-035): X3 derivatives of axisymmetric fields on the X3 = 0 plane (mesh comps).

Mesh (X1, X2, X3) = (x, z, -y) (D-017); symmetry axis = X2. An axisymmetric field is a
plane field (functions of X1, X2 on X3 = 0, X1 > 0) rotated about X2:
  X = R(t) (rho, X2, 0),  V(X) = R V0(rho, X2),  T(X) = R T0(rho, X2) R^T,
with rho = sqrt(X1^2 + X3^2), R(t) = [[c,0,-s],[0,1,0],[s,0,c]], (c,s) = (X1,X3)/rho.
Derivatives d3, d33, d13, d23 at X3 = 0 are taken symbolically and expressed through
the plane values and their in-plane derivatives. Output: the table, a check of
chat/0029's list
translated verbatim (y -> X3, z -> X2), and (with --emit) C++ for the device function.
"""
import sys
import sympy as sp

X1, X2, X3 = sp.symbols('X1 X2 X3', real=True)
x = sp.Symbol('x', positive=True)
rho = sp.sqrt(X1**2 + X3**2)
c, s = X1 / rho, X3 / rho
R = sp.Matrix([[c, 0, -s], [0, 1, 0], [s, 0, c]])
SYM = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]


def plane(name):
    return sp.Function(name)(rho, X2)


def at_plane(e):
    """X3 = 0, X1 = x > 0; plane-function derivatives -> symbols."""
    e = sp.simplify(e.doit().subs(X3, 0).subs(X1, x))
    return e


S = plane('f')
V0 = [plane(f'V{a}') for a in range(3)]
T0 = sp.zeros(3, 3)
for a, b in SYM:
    T0[a, b] = T0[b, a] = plane(f'T{a}{b}')
V = R * sp.Matrix(V0)
T = R * T0 * R.T


def derivs(F):
    return {'d3': sp.diff(F, X3), 'd33': sp.diff(F, X3, 2),
            'd13': sp.diff(F, X1, X3), 'd23': sp.diff(F, X2, X3)}


# readable names for plane quantities: f, d1f, d11f, d2f, ...
def pretty(e, names):
    reps = {}
    for nm in names:
        F = sp.Function(nm)
        reps[F(x, X2)] = sp.Symbol(nm)
        reps[sp.Derivative(F(x, X2), x)] = sp.Symbol('d1' + nm)
        reps[sp.Derivative(F(x, X2), X2)] = sp.Symbol('d2' + nm)
        reps[sp.Derivative(F(x, X2), x, X2)] = sp.Symbol('d12' + nm)
        reps[sp.Derivative(F(x, X2), (x, 2))] = sp.Symbol('d11' + nm)
    return sp.simplify(e.subs(reps))


def clean(e):
    # derivatives of f(rho, X2) at X3=0 come out as
    # Subs(Derivative(f(_xi, X2)), _xi, x)
    return e.replace(lambda q: isinstance(q, sp.Subs), lambda q: q.doit())


names = ['f'] + [f'V{a}' for a in range(3)] + [f'T{a}{b}' for a, b in SYM]
res = {}
for kind, comp, F in ([('S', '', S)] + [('V', str(a), V[a]) for a in range(3)] +
                      [('T', f'{a}{b}', T[a, b]) for a, b in SYM]):
    for k, e in derivs(F).items():
        res[(kind, comp, k)] = pretty(clean(at_plane(e)), names)

for (kind, comp, k), e in res.items():
    print(f'{k:4s} {kind}{comp:3s} = {e}')

# chat/0029 list, physical -> verbatim y->3, z->2 (x stays 1). V^x=V0,
# V^y->V2 (mesh 3rd), V^z->V1; T_xy->T02, T_yy->T22, T_xz->T01, T_yz->T12, T_zz->T11.
SYMNAMES = ['V0', 'V1', 'V2', 'T00', 'T01', 'T02', 'T11', 'T12', 'T22',
            'd1V0', 'd1V1', 'd1V2', 'd2V0', 'd2V2', 'd1T00', 'd1T02',
            'd1T22', 'd1T01', 'd1T12', 'd1T11', 'd2T02', 'd2T00',
            'd2T22', 'f', 'd1f']
sym = {n: sp.Symbol(n) for n in SYMNAMES}
g = sym.get
chat = {
    ('S', '', 'd3'): 0, ('S', '', 'd33'): g('d1f') / x,
    ('V', '0', 'd3'): -g('V2') / x, ('V', '2', 'd3'): g('V0') / x, ('V', '1', 'd3'): 0,
    ('V', '0', 'd33'): g('d1V0') / x - g('V0') / x**2,
    ('V', '2', 'd33'): g('d1V2') / x - g('V2') / x**2,
    ('V', '1', 'd33'): g('d1V1') / x,
    ('V', '0', 'd13'): -g('d1V2') / x + g('V2') / x**2,
    ('V', '2', 'd13'): g('d1V0') / x - g('V0') / x**2,
    ('V', '0', 'd23'): -g('d2V2') / x, ('V', '2', 'd23'): g('d2V0') / x,
    ('T', '00', 'd3'): -2 * g('T02') / x, ('T', '22', 'd3'): 2 * g('T02') / x,
    ('T', '02', 'd3'): (g('T00') - g('T22')) / x,
    ('T', '01', 'd3'): -g('T12') / x, ('T', '12', 'd3'): g('T01') / x,
    ('T', '11', 'd3'): 0,
    ('T', '00', 'd33'): g('d1T00') / x - 2 * (g('T00') - g('T22')) / x**2,
    ('T', '22', 'd33'): g('d1T22') / x + 2 * (g('T00') - g('T22')) / x**2,
    ('T', '02', 'd33'): g('d1T02') / x - 4 * g('T02') / x**2,
    ('T', '01', 'd33'): g('d1T01') / x - g('T01') / x**2,
    ('T', '12', 'd33'): g('d1T12') / x - g('T12') / x**2,
    ('T', '11', 'd33'): g('d1T11') / x,
    ('T', '00', 'd13'): -2 * (g('d1T02') / x - g('T02') / x**2),
    ('T', '02', 'd13'): (g('d1T00') - g('d1T22')) / x - (g('T00') - g('T22')) / x**2,
    ('T', '00', 'd23'): -2 * g('d2T02') / x,
    ('T', '02', 'd23'): (g('d2T00') - g('d2T22')) / x,
}
bad = [k for k, e in chat.items() if sp.simplify(res[k] - e) != 0]
print(f'\nchat/0029 list ({len(chat)} entries) verbatim in mesh components: '
      f'{len(chat) - len(bad)} agree, {len(bad)} differ {bad}')
nz = sum(1 for e in res.values() if e != 0)
print(f'total entries {len(res)}, nonzero {nz}')

if '--emit' in sys.argv:
    import pickle
    pickle.dump({k: sp.srepr(v) for k, v in res.items()},
                open(sys.argv[sys.argv.index('--emit') + 1], 'wb'))
