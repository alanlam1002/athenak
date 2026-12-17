"""
Shared driver for the Z4c Cartoon fill unit tests (test_z4c_cartoon_cpu/_gpu.py).

The pgen (src/pgen/unit_tests/z4c_cartoon_test.cpp) does the work on a 2D
coord=cylindrical_axisym mesh and exits nonzero if an exact check fails: the axis
boundary on u0, the pi-copy vs direct interpolation at x < 0, and the position helper vs
the analytic midpoints. Here we scan resolution and check convergence orders from its
CARTOON_RESULT lines:
  * npt = 2*ng+1 (production): ghost values at about the interpolation order npt, and
    d_y, d_yy, d_xy, d_yz at y = 0 at the FD order 2(ng-1);
  * npt = 2*ng-1: the second derivatives d_yy, d_xy lose about one order
    (O(dx^(2ng-3)), chat/0004), which shows the order is set by the stencil width;
  * a deliberately wrong parity entry (beta^y as even) must make the run fail.
M2a (chat/0009), same runs with the production stencil:
  * ADMToZ4c on rotating analytic data: the pointwise part is an exact gate in the pgen;
    Gamma-tilde^i = -d_j g-tilde^ij converges at the FD order 2(ng-1);
  * H (Schwarzschild, Kerr-Schild with spin, D-017 mapping) and M_i, Z (Kerr) from the
    Cartoon-aware ADM constraints converge to 0 at the FD order; Z (Schwarzschild,
    conformally flat) stays at round-off;
  * negative control: K's odd-y components with the wrong sign must spoil M_i.
M2f (chat/0010, chat/0013): the FastFlow Cartoon point evaluation at rho = 0.03 ... 10 dx1
against the analytic field: g, K at order 2 ng, d_k g at 2 ng - 1, the near-axis
(rho < dx1) derivative error no larger than twice the error away from the axis.
M2e B2 (chat/0023): r psi4 from Z4cWeyl on Schwarzschild and Kerr-Schild data (hole off
the tetrad origin) against a physical-frame electric/magnetic-Weyl reference: Re and Im
at the FD order 2(ng-1); Im psi4 = 0 for Schwarzschild.
M2e B3 (chat/0023): psi4 extraction (WaveExtr) of an analytic field with l = 2 ... 8
(m = 0 modes at the interpolation order 2 ng, m != 0 at round-off), and of a linear
l = 2, m = 0 wave through Z4cWeyl (FD order 2(ng-1) against the closed form).
M2e B4 (chat/0023): trackers on the axis: velocity -beta^x2 at the interpolation order
2 ng; transverse components and the position update exact; off-axis positions, walk
mode, drift control and horizon dumps stop the run.
M2e B5a (chat/0023): H of two Brill-Lindquist punctures converges at the FD order
2(ng-1); a product of the two conformal factors (not a solution) does not converge.
Measured orders (N = 32 -> 64; CPU and PVC agree to round-off) are in the 1C report;
the thresholds below sit 0.3-0.6 under them.
"""

import math
import subprocess

DECK = "inputs/ut_z4c_cartoon.athinput"
NS = (16, 32, 64)
DERIVS = ("err_dy", "err_dyy", "err_dxy", "err_dyz")


def run(ng, npt, n, extra=()):
    b = n // 2
    flags = [f"mesh/nghost={ng}", f"mesh/nx1={n}", f"mesh/nx2={n}",
             f"meshblock/nx1={b}", f"meshblock/nx2={b}", f"problem/npt={npt}"]
    proc = subprocess.run(["./athena", "-i", DECK] + flags + list(extra),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    res = {}
    for ln in proc.stdout.splitlines():
        if ln.startswith("CARTOON_RESULT"):
            t = ln.split()
            try:
                res[t[1]] = float(t[2])
            except ValueError:
                pass
    return proc.returncode, proc.stdout, res


def orders(ng, npt):
    """Run the three resolutions; return {key: order on the finest pair}."""
    rs = []
    for n in NS:
        rc, out, res = run(ng, npt, n)
        assert rc == 0, out[-3000:]
        assert "CARTOON_TEST PASS" in out, out[-3000:]
        rs.append(res)
    return {k: math.log2(rs[1][k] / rs[2][k])
            for k in ("err_ghost_int",) + DERIVS}


def check_production(ng):
    npt = 2 * ng + 1
    o = orders(ng, npt)
    assert o["err_ghost_int"] >= npt - 0.6, o
    for k in DERIVS:
        assert o[k] >= 2 * (ng - 1) - 0.3, (k, o)


def check_narrow_stencil(ng):
    npt = 2 * ng - 1
    o = orders(ng, npt)
    for k in ("err_dyy", "err_dxy"):
        assert o[k] >= 2 * ng - 3 - 0.5, (k, o)
        assert o[k] <= 2 * (ng - 1) - 0.5, (k, o)


def check_wrong_parity_fails(ng):
    rc, out, _ = run(ng, 2 * ng + 1, 32, ["problem/wrong_parity=z4c_betaz"])
    assert rc != 0, out[-3000:]
    assert "CARTOON_TEST FAIL" in out, out[-3000:]


M2A_KEYS = ("err_gam", "err_H_schw", "err_H_kerr", "err_M_kerr", "err_Z_kerr")


def check_m2a(ng):
    """ADMToZ4c and ADM constraints under Cartoon (production stencil)."""
    npt = 2 * ng + 1
    rs = []
    for n in NS:
        rc, out, res = run(ng, npt, n)
        assert rc == 0, out[-3000:]
        assert "CARTOON_TEST PASS" in out, out[-3000:]
        rs.append(res)
    o = {k: math.log2(rs[1][k] / rs[2][k]) for k in M2A_KEYS}
    for k in M2A_KEYS:
        assert o[k] >= 2 * (ng - 1) - 0.3, (k, o)
    for r in rs:
        assert r["err_adm2z4c"] <= 1e-12, r
        assert r["err_Z_schw"] <= 1e-12, r


def check_m2a_sign_control(ng):
    """An inconsistent sign on K's odd-y components is an O(1) error in the data: the
    momentum constraint stays far above the correct-data value and does not converge."""
    npt = 2 * ng + 1
    rc0, out0, good = run(ng, npt, 32)
    rc1, out1, bad = run(ng, npt, 32, ["problem/kerr_flip_k_odd=true"])
    rc2, out2, bad2 = run(ng, npt, 64, ["problem/kerr_flip_k_odd=true"])
    assert rc0 == 0 and rc1 == 0 and rc2 == 0, (out0[-2000:], out1[-2000:], out2[-2000:])
    assert bad["err_M_kerr"] > 1.0e4 * good["err_M_kerr"], (
        good["err_M_kerr"], bad["err_M_kerr"])
    assert math.log2(bad["err_M_kerr"] / bad2["err_M_kerr"]) < 0.5, (bad, bad2)


M2F_KEYS = ("err_ffg", "err_ffK", "err_ffdg_far", "err_ffdg_axis")


def check_m2f_point(ng):
    """FastFlow Cartoon point evaluation (z4c/fastflow_cartoon.hpp, chat/0013): g, K at
    the interpolation order 2 ng, d_k g at 2 ng - 1, and near the axis (rho < dx1,
    where the out-of-plane derivative has a 1/rho) no worse than away from it."""
    npt = 2 * ng + 1
    rs = []
    for n in NS:
        rc, out, res = run(ng, npt, n)
        assert rc == 0 and "CARTOON_TEST PASS" in out, out[-3000:]
        rs.append(res)
    o = {k: math.log2(rs[1][k] / rs[2][k]) for k in M2F_KEYS}
    for k in ("err_ffg", "err_ffK"):
        assert o[k] >= 2 * ng - 0.5, (k, o)
    for k in ("err_ffdg_far", "err_ffdg_axis"):
        assert o[k] >= 2 * ng - 1 - 0.5, (k, o)
    # measured axis/far at N = 64: 0.91 (ng 2), 0.92 (3), 0.93 (4)
    assert rs[2]["err_ffdg_axis"] <= 2.0 * rs[2]["err_ffdg_far"], rs[2]


M2E_WEYL_KEYS = ("err_psi4re_schw", "err_psi4re_kerr", "err_psi4im_kerr")


def check_m2e_weyl(ng):
    """Z4cWeyl under Cartoon: FD order against the reference. The reference must not be
    small (Im psi4 for Kerr tests the handedness of the tetrad and of K).
    For ng = 4 the errors at N = 64 are 3e-12 ... 8e-12, at the noise floor of the kernel
    and the reference (N = 128 does not reduce them by 2^6: 1e-12 ... 7e-12), so the order
    is taken from N = 16 -> 32 and the N = 64 error has an absolute bound."""
    npt = 2 * ng + 1
    rs = []
    for n in NS:
        rc, out, res = run(ng, npt, n)
        assert rc == 0 and "CARTOON_TEST PASS" in out, out[-3000:]
        rs.append(res)
    c = 0 if ng == 4 else 1
    o = {k: math.log2(rs[c][k] / rs[c + 1][k]) for k in M2E_WEYL_KEYS}
    for k in M2E_WEYL_KEYS:
        assert o[k] >= 2 * (ng - 1) - 0.3, (k, o)
    for k in M2E_WEYL_KEYS:
        ref = rs[2][k.replace("err_", "max_")]
        assert ref > 1.0e-4 and rs[2][k] < 1.0e-2 * ref, (k, rs[2])
    assert rs[2]["err_psi4im_schw"] <= 1.0e-10, rs[2]
    if ng == 4:
        assert max(rs[2][k] for k in M2E_WEYL_KEYS) <= 3.0e-11, rs[2]


def check_m2e_wave(ng):
    """psi4 extraction under Cartoon. m != 0 modes and axis ghosts are also exact gates in
    the pgen. Linear wave, ng = 4 (a = amplitude, w = frequency): the part of the error
    that does not converge is 0.13 a^2 for a = 1e-2 and 1e-3 at w = 5, i.e. 1.3e-9 at
    a = 1e-4, where N = 128 gives 1.4e-9. Smaller a is worse at N = 128 (6e-9 at 1e-5,
    3e-8 at 1e-6). w = 5 keeps the N = 64 error (3.4e-8) above that; at w = 3 it is
    5e-9 and does not fall at N = 128. w = 6 is avoided: the E and B parts of psi4
    nearly cancel on the sphere."""
    npt = 2 * ng + 1
    rs = []
    for n in NS:
        rc, out, res = run(ng, npt, n)
        assert rc == 0 and "CARTOON_TEST PASS" in out, out[-3000:]
        rs.append(res)
    o = {k: math.log2(rs[1][k] / rs[2][k])
         for k in ("err_wx_l0", "err_wx_axis", "err_wx_teuk")}
    for k in ("err_wx_l0", "err_wx_axis"):
        assert o[k] >= 2 * ng - 0.5, (k, o, rs)
    assert o["err_wx_teuk"] >= 2 * (ng - 1) - 0.3, (o, rs)
    for r in rs:
        assert r["max_wx_m"] <= 1.0e-12, r
        assert r["err_wx_ghost"] <= 1.0e-12, r
        assert r["max_wx_teuk"] > 0.1, r


def check_m2e_track(ng):
    """Trackers under Cartoon (the exact parts are gates in the pgen), and the fatals."""
    npt = 2 * ng + 1
    rs = []
    for n in NS:
        rc, out, res = run(ng, npt, n)
        assert rc == 0 and "CARTOON_TEST PASS" in out, out[-3000:]
        rs.append(res)
    o = math.log2(rs[1]["err_trk_vel"] / rs[2]["err_trk_vel"])
    assert o >= 2 * ng - 0.5, (o, rs)
    assert rs[2]["max_trk_vel"] > 1.0e-2, rs[2]
    with open("ut_z4c_cartoon.co_0.txt") as fh:
        lines = fh.read().splitlines()
    assert "physical (x, y, z) = mesh (x1, -x3, x2)" in lines[1], lines
    row = [float(v) for v in lines[-1].split()]
    # physical x = y = 0, z = the tracker's mesh x2 (0.31 + dt v)
    assert row[2] == row[3] == row[5] == row[6] == 0.0 and abs(row[4] - 0.31) < 0.01, row


def check_m2e_track_fatals():
    """Deck variants: each must stop, with its own message."""
    with open(DECK) as fh:
        deck = fh.read()
    cases = (("co_0_x = 0.1", "on the symmetry axis"),
             ("co_0_z = 0.1", "on the symmetry axis"),
             ("tracker_mode = walk", "tracker_mode = ode"),
             ("enable_driftcontrol = true", "drift control is not supported"),
             ("dump_horizon_0 = true", "horizon dumps"))
    for line, msg in cases:
        name = "ut_z4c_cartoon_fatal.athinput"
        with open(name, "w") as fh:
            fh.write(deck.replace("co_0_type = BH\n", f"co_0_type = BH\n{line}\n", 1))
        proc = subprocess.run(["./athena", "-i", name], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True)
        assert proc.returncode != 0 and msg in proc.stdout, (line, proc.stdout[-2000:])


def check_m2e_bl(ng):
    """Constraints of two-puncture data: FD order, M_i = 0, and a control (not a solution)
    whose H stays at O(1e-3). Measured orders (CPU): 1.97, 3.97, 5.75 for ng = 2, 3, 4."""
    npt = 2 * ng + 1
    rs = []
    for n in NS:
        rc, out, res = run(ng, npt, n)
        assert rc == 0 and "CARTOON_TEST PASS" in out, out[-3000:]
        rs.append(res)
    o = {k: math.log2(rs[1][k] / rs[2][k]) for k in ("err_H_bl2", "err_H_blx")}
    assert o["err_H_bl2"] >= 2 * (ng - 1) - 0.3, (o, rs)
    assert all(r["err_M_bl2"] <= 1.0e-12 for r in rs), rs
    assert o["err_H_blx"] < 0.5, (o, rs)
    assert rs[2]["err_H_blx"] > 10.0 * rs[2]["err_H_bl2"], rs[2]


M2G_D = ("err_an_d33", "err_an_d13", "err_an_d23")


def check_m2g(ng):
    """M2g (D-035), cartoon_deriv = analytic: x3 derivatives from the axisymmetric
    identities with FD in-plane derivatives. Away from the axis (x1 >= 0.25) they converge
    at the FD order 2(ng-1); in the first columns 1/x1 ~ 1/dx1 costs at most one order.
    d3 needs the values alone (exact, a gate in the pgen). CalcRHS analytic - interp
    converges to 0 on the same state."""
    npt = 2 * ng + 1
    rs = []
    for n in NS:
        rc, out, res = run(ng, npt, n)
        assert rc == 0 and "CARTOON_TEST PASS" in out, out[-3000:]
        rs.append(res)
    keys = ([k + "_far" for k in M2G_D] + [k + "_c0" for k in M2G_D] + list(M2G_D)
            + ["err_rhs_an", "err_rhs_an_far"])
    o = {k: math.log2(rs[1][k] / rs[2][k]) for k in keys}
    # far orders at N = 32 -> 64 (CPU = PVC), d33 d13 d23: ng 2: 1.93 1.68 1.97 (d13 is
    # 1.85 at 64 -> 128), ng 3: 3.89 3.85 3.96, ng 4: 5.84 5.94 5.93. First column:
    # 2 ng - 3 (0.99, 2.97, 4.93; d23 keeps 2 (ng - 1))
    for k in M2G_D:
        assert o[k + "_far"] >= 2 * (ng - 1) - 0.4, (k, o)
        assert o[k] >= 2 * ng - 3 - 0.3, (k, o)
    assert o["err_rhs_an"] >= 2 * ng - 3 - 0.5, o
    assert o["err_rhs_an_far"] >= 2 * (ng - 1) - 0.5, o
    assert all(r["err_an_d3"] <= 1.0e-12 for r in rs), rs
    assert rs[2]["max_rhs"] > 1.0e-2, rs[2]


def check_m2g_flip_fails(ng):
    """Negative control: the identities with the rotation sense reversed must fail."""
    rc, out, res = run(ng, 2 * ng + 1, 32, ["problem/m2g_flip=true"])
    assert rc != 0 and "CARTOON_TEST FAIL" in out, out[-3000:]
    assert res["err_an_d3"] > 1.0e-3, res


def check_m2g_fatals():
    """cartoon_deriv: an unknown value, and analytic outside 2D Cartoon, are fatal."""
    cases = (("inputs/ut_z4c_cartoon.athinput", "cartoon_deriv = bogus",
              "cartoon_deriv must be interp or analytic"),
             ("inputs/z4c_boosted.athinput", "cartoon_deriv = analytic",
              "cartoon_deriv = analytic needs 2D Cartoon"))
    for deck, line, msg in cases:
        with open(deck) as fh:
            text = fh.read()
        assert "<z4c>\n" in text, deck
        name = "ut_z4c_cartoon_m2g_fatal.athinput"
        with open(name, "w") as fh:
            fh.write(text.replace("<z4c>\n", f"<z4c>\n{line}\n", 1))
        proc = subprocess.run(["./athena", "-i", name, "time/nlim=0"],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.returncode != 0 and msg in proc.stdout, (deck, proc.stdout[-2000:])
