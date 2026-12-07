"""
Flat-space mesh tests of resistive GRMHD on the dyngr path (07_scoping_v2 step 1a):
1D/2D convergence and limits, ideal-limit regression, constraints C1-C5 (C3 with SMR),
CP Alfven, rotor, ideal-gas and tabulated EOS; step 1b sigma(rho) closure, sigma_max
ceiling and sigma_M histogram on the KH layer (inputs/resistive_kh.athinput, T-S2 smoke).
Uses pgen resistive_tests (inputs/resistive_flat.athinput). The tearing and Sweet-
Parker S-scans are heavy (GPU) and run only with RESIST_HEAVY=1;
RESIST_HEAVY_LAUNCHERS="cmd1;cmd2;..." runs the scan members concurrently with one
launcher each.
"""

import glob
import math
import os
import shutil
import subprocess
import pytest

_INPUT = "inputs/resistive_flat.athinput"
# optional launcher prefix, e.g. "mpiexec -n 1 gpu_tile_compact.sh" for GPU builds
_LAUNCH = os.environ.get("ATHENA_LAUNCHER", "").split()


def _cmd(name, extra_keys=(), flags=(), restart=None, launch=None, base=_INPUT):
    with open(base) as f:
        text = f.read()
    text += "".join(k + "\n" for k in extra_keys)
    inp = "resist_" + name + ".athinput"
    with open(inp, "w") as f:
        f.write(text)
    launch = _LAUNCH if launch is None else launch
    if restart is None:
        return launch + ["./athena", "-i", inp, "job/basename=" + name] + list(flags)
    return launch + [os.path.abspath("athena"), "-r", restart]


def _check(proc_out, rc):
    assert rc == 0, proc_out[-3000:]
    assert "resistive c2p failed" not in proc_out, proc_out[-3000:]


def _dat(name, cwd=None):
    dat = os.path.join(cwd or ".", name + ".resist.dat")
    out = {}
    with open(dat) as f:
        for line in f:
            k, v = line.split()
            out[k] = float(v)
    return out


def _run(name, extra_keys=(), flags=(), restart=None, cwd=None):
    """Run athena; new <problem>/<output> keys are appended to a temporary input file
    (new keys cannot be added from the command line). Returns the parsed .resist.dat."""
    proc = subprocess.run(_cmd(name, extra_keys, flags, restart), stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, universal_newlines=True, cwd=cwd)
    _check(proc.stdout, proc.returncode)
    return _dat(name, cwd)


def _state(base):
    d = {}
    for fn in glob.glob(base + ".state.*.txt"):
        with open(fn) as f:
            for line in f:
                p = line.split()
                d[(int(p[0]), int(p[1]), int(p[2]))] = p[3:]
    return d


def _l1(a, b, col):
    keys = sorted(a)
    return sum(abs(float.fromhex(a[k][col]) - float.fromhex(b[k][col]))
               for k in keys)/len(keys)


@pytest.fixture(autouse=True)
def _cleanup():
    yield
    if os.environ.get("RESIST_KEEP", "0") == "1":
        return
    for pat in ["resist_*.athinput", "*.resist.dat", "*.state.*.txt", "rt_*.rst",
                "rst", "rt_rr", "rt_gdupr", "rt_*.hst", "rt_*.log", "rt_*.rhist.txt",
                "rt_*.rdup.txt"]:
        for fn in glob.glob(pat):
            if os.path.isdir(fn):
                shutil.rmtree(fn)
            else:
                os.remove(fn)


def _rate(e1, e2):
    return math.log(e1/e2)/math.log(2.0)


def test_emwave_1d_convergence():
    r = [_run("rt_em%d" % n, flags=["mesh/nx1=%d" % n, "meshblock/nx1=%d" % n])
         for n in (64, 128)]
    assert _rate(r[0]["err_e3"], r[1]["err_e3"]) > 1.9
    assert _rate(r[0]["err_b2"], r[1]["err_b2"]) > 1.9
    assert r[1]["err_e3"] < 3.0e-6
    for x in r:
        assert x["max_divb"] == 0.0 and abs(x["charge"]) < 1e-14


def test_emwave_2d_convergence():
    r = []
    for n in (64, 128):
        r.append(_run("rt_em2d%d" % n, ["amp2 = 5.0e-4"],
                      ["mesh/nx1=%d" % n, "meshblock/nx1=%d" % n,
                       "mesh/nx2=%d" % (n//2), "meshblock/nx2=%d" % (n//2),
                       "mesh/x2max=0.5"]))
    for c in ("err_e1", "err_e2", "err_e3", "err_b1", "err_b2", "err_b3"):
        assert _rate(r[0][c], r[1][c]) > 1.6, c
    for x in r:
        assert x["max_divb"] < 1e-13 and abs(x["charge"]) < 1e-16


@pytest.mark.parametrize("sigma,ecut,rmin", [(1, 2.0e-7, 1.8), (10, 2.0e-8, 1.8),
                                             (1000, 5.0e-9, None)])
def test_telegraph(sigma, ecut, rmin):
    r = [_run("rt_tg%d" % n, flags=["mesh/nx1=%d" % n, "meshblock/nx1=%d" % n,
                                    "problem/test=telegraph",
                                    "mhd/resistive_sigma=%g" % sigma])
         for n in (64, 128)]
    assert r[1]["err_e2"] < ecut and r[1]["err_b3"] < 10*ecut
    if rmin is not None:
        assert _rate(r[0]["err_e2"], r[1]["err_e2"]) > rmin
        assert _rate(r[0]["err_b3"], r[1]["err_b3"]) > rmin
    assert r[1]["newton_fail"] == 0 and r[1]["newton_fallback"] == 0


def test_current_sheet():
    r = _run("rt_cs", flags=["mesh/nx1=200", "meshblock/nx1=200", "mesh/x1min=-1.5",
                             "mesh/x1max=1.5", "mesh/ix1_bc=outflow",
                             "mesh/ox1_bc=outflow", "problem/test=cursheet",
                             "problem/pgas=50", "mhd/resistive_sigma=100",
                             "time/tlim=9"])
    assert r["err_b2"] < 2.0e-3 and r["err_e3"] < 4.0e-4
    assert r["max_divb"] == 0.0 and r["newton_fail"] == 0


_RIEMANN = ["x0 = 0.5", "rho_l = 1", "p_l = 1", "rho_r = 0.125", "p_r = 0.1",
            "bx_l = 0.5", "bx_r = 0.5", "by_l = 1", "by_r = -1"]
_RFLAGS = ["problem/test=riemann", "mhd/gamma=2", "time/tlim=0.4", "mesh/nx1=400",
           "meshblock/nx1=400", "problem/dump_state=true", "mesh/ix1_bc=outflow",
           "mesh/ox1_bc=outflow"]


# Palenzuela et al. (2009, MNRAS 394, 1727) sec. 5.1.3 Brio-Wu variant: B^x = 0
_RIEMANN_P09 = ["x0 = 0.5", "rho_l = 1", "p_l = 1", "rho_r = 0.125", "p_r = 0.1",
                "by_l = 0.5", "by_r = -0.5"]


@pytest.mark.parametrize("keys", [_RIEMANN, _RIEMANN_P09], ids=["bx05", "palenzuela09"])
def test_riemann_ideal_limit(keys):
    _run("rt_rpi", keys, _RFLAGS + ["mhd/resistive=false"])
    ref = _state("rt_rpi")
    d = []
    for s in (10, 100, 1000, 1000000):
        r = _run("rt_rp%d" % s, keys, _RFLAGS + ["mhd/resistive_sigma=%g" % s,
                                                 "mhd/resistive_rsolver=lf"])
        assert r["newton_fail"] == 0 and r["newton_fallback"] == 0
        d.append(_l1(_state("rt_rp%d" % s), ref, 6))     # B^y face (b0.x2f)
    assert all(d[i+1] < 0.5*d[i] for i in range(len(d) - 1)), d
    assert d[-1] < 1.0e-3, d


def _l1_fine(a, fine, col, rf):
    """L1 distance of a 1D state from a 1D reference rf times finer (cell averages)."""
    s = 0.0
    for (k, j, i), v in a.items():
        ref = sum(float.fromhex(fine[(k, j, rf*i + q)][col]) for q in range(rf))/rf
        s += abs(float.fromhex(v[col]) - ref)
    return s/len(a)


def test_riemann_mhllc():
    """Tetrad MHLLC (decision 4): converges to the ideal solution as sigma -> inf and
    is more accurate than the LF fallback against a 8x finer ideal reference."""
    _run("rt_rpf", _RIEMANN, _RFLAGS + ["mhd/resistive=false", "mesh/nx1=3200",
                                        "meshblock/nx1=3200"])
    fine = _state("rt_rpf")
    err = {}
    for rs in ("mhllc", "lf"):
        for s in (100, 1000000):
            name = "rt_rp%s%d" % (rs, s)
            r = _run(name, _RIEMANN, _RFLAGS + ["mhd/resistive_sigma=%g" % s,
                                                "mhd/resistive_rsolver=" + rs])
            assert r["newton_fail"] == 0 and r["newton_fallback"] == 0
            st = _state(name)
            err[(rs, s)] = (_l1_fine(st, fine, 0, 8), _l1_fine(st, fine, 4, 8))
    for c in range(2):                                     # D and tau
        assert err[("mhllc", 1000000)][c] < err[("mhllc", 100)][c], err
        assert err[("mhllc", 1000000)][c] < 0.9*err[("lf", 1000000)][c], err


# Komissarov (2007, MNRAS 382, 995; arXiv:0708.0323) sec. 6.1.1-2 stationary shocks,
# Gamma = 4/3: (rho, p, u = gamma v, B) left/right, tlim
_KOM = {"fast": ((1.0, 10.0, (0.6082, 0, 0), (5.0, 3.511, 0)),
                 (1.485, 17.03, (0.4096, -0.2147, 0), (5.0, 2.287, 0)), 3.0),
        "slow": ((1.0, 10.0, (4.925, 0, 0), (5.0, 15.08, 0)),
                 (7.930, 274.1, (0.6209, 0.1009, 0), (5.0, 28.92, 0)), 4.0)}


@pytest.mark.parametrize("shock", ["fast", "slow"])
@pytest.mark.parametrize("sigma", [100, 1000000])
def test_komissarov_stationary_shock(shock, sigma):
    """Stationary shock stays at x = 0 with the ideal jump states (100 cells on
    [-1, 1]; sigma = 100 is the paper's eta = 0.01)."""
    left, right, tlim = _KOM[shock]
    keys, dens = ["x0 = 0"], []
    for side, (rho, p, u, b) in (("l", left), ("r", right)):
        g = math.sqrt(1.0 + sum(x*x for x in u))
        keys += ["rho_%s = %.17g" % (side, rho), "p_%s = %.17g" % (side, p)]
        keys += ["v%s_%s = %.17g" % (a, side, x/g) for a, x in zip("xyz", u)]
        keys += ["b%s_%s = %.17g" % (a, side, x) for a, x in zip("xyz", b)]
        dens.append(rho*g)
    name = "rt_kom%s%d" % (shock, sigma)
    r = _run(name, keys, ["problem/test=riemann", "time/tlim=%g" % tlim,
                          "mesh/nx1=100", "meshblock/nx1=100", "mesh/x1min=-1",
                          "mesh/x1max=1", "mesh/ix1_bc=outflow", "mesh/ox1_bc=outflow",
                          "problem/dump_state=true", "time/cfl_number=0.3",
                          "mhd/resistive_sigma=%g" % sigma])
    assert r["newton_fail"] == 0 and r["newton_fallback"] == 0
    st = _state(name)
    d = [float.fromhex(st[k][0]) for k in sorted(st)]
    x = [-1.0 + 0.02*(k[2] + 0.5) for k in sorted(st)]
    mid = 0.5*(dens[0] + dens[1])
    xs = [x[i] for i in range(len(d) - 1) if (d[i] - mid)*(d[i+1] - mid) <= 0]
    assert len(xs) == 1 and abs(xs[0]) < 0.05, xs
    assert abs(d[5]/dens[0] - 1) < 0.01 and abs(d[-5]/dens[1] - 1) < 0.01, (d[5], d[-5])


_OT = ["problem/test=orszag_tang", "mesh/nx1=64", "mesh/nx2=64", "time/tlim=0.25",
       "problem/dump_state=true"]


def test_orszag_tang_constraints_and_decomposition():
    """C1 div B, C2 total charge (periodic), C4 MeshBlock invariance, ideal limit."""
    a = _run("rt_ot1", flags=_OT + ["meshblock/nx1=64", "meshblock/nx2=64",
                                    "mhd/resistive_sigma=1e6"])
    b = _run("rt_ot4", flags=_OT + ["meshblock/nx1=32", "meshblock/nx2=16",
                                    "mhd/resistive_sigma=1e6"])
    _run("rt_oti", flags=_OT + ["meshblock/nx1=64", "meshblock/nx2=64",
                                "mhd/resistive=false"])
    for x in (a, b):
        assert x["max_divb"] < 1e-12
        assert abs(x["charge"] - x["charge0"]) < 1e-14
        assert x["newton_fail"] == 0 and x["newton_fallback"] == 0
    sa, sb = _state("rt_ot1"), _state("rt_ot4")
    assert sa == sb, "C4: results differ between MeshBlock decompositions"
    assert _l1(sa, _state("rt_oti"), 0) < 5.0e-3


@pytest.mark.parametrize("d4", ["offset", "average"])
def test_periodic_charge_decomposition(d4):
    """07 v2.15 §4.1 item F-1/F-4: periodic OT with in-plane E (bz_ot = 0.3) on 1x64^2,
    4x32^2 and 16x16^2 MeshBlocks. After 8 and 32 cycles the total charge stays at
    roundoff, and the states are bitwise identical across decompositions (F-A dE_c and
    F-B solve-tuple ghost exchanges)."""
    for nlim in (8, 32):
        ref = None
        for nb in (64, 32, 16):
            name = "rt_pq%s%d_%d" % (d4[0], nb, nlim)
            r = _run(name, ["<problem>", "bz_ot = 0.3", "<mhd>", "resistive_d4 = " + d4],
                     _OT + ["meshblock/nx1=%d" % nb, "meshblock/nx2=%d" % nb,
                            "mhd/resistive_sigma=100", "time/nlim=%d" % nlim])
            assert r["cycle"] == nlim and r["max_abs_q"] > 0.1
            assert abs(r["charge"]) < 1e-14 and abs(r["charge_boundary"]) < 1e-14, name
            assert r["max_divb"] < 1e-12
            assert r["newton_fail"] == 0
            s = _state(name)
            if ref is None:
                ref = s
            else:
                assert s == ref, "%s: state differs from 1 MeshBlock" % name


def _smr(x1, x2):
    return ["<mesh_refinement>", "refinement = static", "<refined_region1>", "level = 1",
            "x1min = %g" % x1[0], "x1max = %g" % x1[1], "x2min = %g" % x2[0],
            "x2max = %g" % x2[1]]


def test_smr_emwave():
    """Step 1a SMR (07 D3): a 2D EM wave on a two-level mesh is more accurate than the
    coarse uniform mesh and less than the fine one; div B and charge stay at roundoff."""
    base = ["mesh/nx2=32", "mesh/x2max=0.5", "meshblock/nx1=16", "meshblock/nx2=16",
            "time/tlim=0.2"]
    u1 = _run("rt_smru1", ["amp2 = 5.0e-4"], base + ["mesh/nx1=64"])
    s = _run("rt_smrs", ["amp2 = 5.0e-4"] + _smr((0.3, 0.7), (0.1, 0.4)),
             base + ["mesh/nx1=64"])
    u2 = _run("rt_smru2", ["amp2 = 5.0e-4"], base[2:] + ["mesh/nx1=128", "mesh/nx2=64",
                                                         "mesh/x2max=0.5"])
    for c in ("err_e1", "err_e2", "err_e3", "err_b1", "err_b2", "err_b3"):
        assert u2[c] < s[c] < 0.7*u1[c], c
    assert s["max_divb"] < 1e-13 and abs(s["charge"]) < 1e-18
    assert s["newton_fail"] == 0 and s["newton_fallback"] == 0


def test_smr_charge_conservation():
    """C3 on the mesh: with in-plane E (B_z != 0) charge is generated locally; the
    shared-face E~ sync keeps the periodic total at roundoff (without the sync the total
    drifts to ~3e-4 on this setup).  div B stays at roundoff."""
    r = _run("rt_smrot", ["bz_ot = 0.3"] + _smr((0.3, 0.6), (0.2, 0.7)),
             _OT[:-1] + ["meshblock/nx1=16", "meshblock/nx2=16",
                         "mhd/resistive_sigma=100"])
    assert r["max_abs_q"] > 0.5
    assert abs(r["charge"]) < 1e-14 and abs(r["charge_boundary"]) < 1e-14
    assert r["max_divb"] < 1e-12
    assert r["newton_fail"] == 0 and r["newton_fallback"] == 0


def test_restart_bitwise():
    """C5: E~ is in the restart file; restarted run is bitwise identical."""
    keys = ["<output1>", "file_type = rst", "dt = 0.125"]
    flags = _OT + ["meshblock/nx1=32", "meshblock/nx2=32", "mhd/resistive_sigma=100"]
    _run("rt_c5", keys, flags)
    os.makedirs("rt_rr", exist_ok=True)
    _run("rt_c5", restart=os.path.abspath("rst/rt_c5.00001.rst"), cwd="rt_rr")
    assert _state("rt_c5") == _state("rt_rr/rt_c5")


def test_restart_format_tag():
    """07 v2.6 R1: the resistive restart block carries a format tag; an untagged block
    (older binary) or a different version aborts with a clear message."""
    keys = ["<output1>", "file_type = rst", "dt = 0.125"]
    flags = _OT + ["meshblock/nx1=32", "meshblock/nx2=32", "mhd/resistive_sigma=100"]
    _run("rt_tag", keys, flags)
    with open("rst/rt_tag.00001.rst", "rb") as f:
        data = f.read()
    assert data.count(b"ATKRESIS") == 1
    i = data.index(b"ATKRESIS")
    os.makedirs("rt_tag", exist_ok=True)
    for name, blob, msg in (
            ("untag", data[:i] + b"\0"*8 + data[i+8:], "has no format tag"),
            ("ver", data[:i+8] + (99).to_bytes(4, "little") + data[i+12:],
             "format mismatch: file version 99")):
        path = os.path.abspath("rt_tag/%s.rst" % name)
        with open(path, "wb") as f:
            f.write(blob)
        proc = subprocess.run(_cmd("rt_tag", restart=path), cwd="rt_tag",
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              universal_newlines=True)
        assert proc.returncode != 0 and msg in proc.stdout, proc.stdout[-2000:]


def test_restart_d4_offset():
    """07 v2.10 §3.2.5(e): under resistive_d4 = offset the cell offset dE_c is restarted
    (restarted run bitwise identical); restarting across offset/average keys aborts.
    Both keys are explicit (offset is the default since DECISIONS 25)."""
    keys = ["<output1>", "file_type = rst", "dt = 0.125"]
    flags = _OT + ["meshblock/nx1=32", "meshblock/nx2=32", "mhd/resistive_sigma=100"]
    _run("rt_off", keys + ["<mhd>", "resistive_d4 = offset"], flags)
    os.makedirs("rt_offr", exist_ok=True)
    _run("rt_off", restart=os.path.abspath("rst/rt_off.00001.rst"), cwd="rt_offr")
    assert _state("rt_off") == _state("rt_offr/rt_off")
    _run("rt_avg", keys + ["<mhd>", "resistive_d4 = average"], flags)
    for name, d4, msg in (("rt_off", "average", "holds persistent cell offset"),
                          ("rt_avg", "offset", "has no persistent cell offset")):
        rst = os.path.abspath("rst/%s.00001.rst" % name)
        proc = subprocess.run(_cmd(name, restart=rst) + ["mhd/resistive_d4=" + d4],
                              cwd="rt_offr", stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, universal_newlines=True)
        assert proc.returncode != 0 and msg in proc.stdout, proc.stdout[-2000:]


def _rlog_max(path, setname, t):
    """Largest 'max' field of rlog set `setname` over the rows of the first output time
    >= t, i.e. the step that crosses t (rlog row: set time cycle magn_bin max counts...).
    Returns (time, max), or (None, None) if there is no such row."""
    rows = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) > 4 and p[0] == setname and float(p[1]) >= t*(1.0 - 1.0e-12):
                rows.append((float(p[1]), float(p[4])))
    if not rows:
        return None, None
    t0 = min(r[0] for r in rows)
    return t0, max(r[1] for r in rows if r[0] == t0)


def test_restart_d4_offset_inplane():
    """07 v2.11 §4.1 item E-1: as test_restart_d4_offset, but with problem/bz_ot = 0.5
    (in-plane E), so the restarted offset dE_c is non-trivial.
    (a) at the restart time t = 0.125, max |dE_c|/|B| (rlog set 'doff') >= 1e-6;
    (b) the restarted run's final state is bitwise identical to the continuous run."""
    keys = ["<output1>", "file_type = rst", "dt = 0.125",
            "<mhd>", "resistive_d4 = offset", "resistive_hist_dt = 0.125",
            "<problem>", "bz_ot = 0.5"]
    flags = _OT + ["meshblock/nx1=32", "meshblock/nx2=32", "mhd/resistive_sigma=100"]
    _run("rt_offz", keys, flags)
    # the rst output and the rlog row are both written by the step that crosses t = 0.125
    trow, doff = _rlog_max("rt_offz.rlog.txt", "doff", 0.125)
    assert doff is not None, "no doff rlog row at or after t = 0.125"
    assert trow < 0.25, "first doff row after the restart time is at t = %g" % trow
    assert doff >= 1.0e-6, "E-1(a): offset trivial at the restart, max |dE_c|/|B| = %g" % doff
    os.makedirs("rt_offzr", exist_ok=True)
    _run("rt_offz", restart=os.path.abspath("rst/rt_offz.00001.rst"), cwd="rt_offzr")
    assert _state("rt_offz") == _state("rt_offzr/rt_offz")


# GR1 (07 step 2): constant sheared/boosted flat metric, alpha = 0.8, beta = (0.3, -0.2,
# 0.1), gamma = M^T M with M lower triangular (all off-diagonal gamma_ij nonzero)
_GR1 = ["gr1 = true", "alpha0 = 0.8", "beta1 = 0.3", "beta2 = -0.2", "beta3 = 0.1",
        "m11 = 1.2", "m21 = 0.3", "m22 = 0.9", "m31 = 0.2", "m32 = -0.25", "m33 = 1.1"]
_GR1_CASES = {
    "em1d": ([], lambda n: ["mesh/nx1=%d" % n, "meshblock/nx1=%d" % n]),
    "em2d": (["amp2 = 5.0e-4"],
             lambda n: ["mesh/nx1=%d" % n, "meshblock/nx1=%d" % (n//2),
                        "mesh/nx2=%d" % (n//2), "meshblock/nx2=%d" % (n//4),
                        "mesh/x2max=0.5"]),
    "telegraph": ([], lambda n: ["mesh/nx1=%d" % n, "meshblock/nx1=%d" % n,
                                 "problem/test=telegraph", "mhd/resistive_sigma=10"]),
    "cpalfven": ([], lambda n: ["problem/test=cpalfven", "problem/amp1=1e-4",
                                "mhd/resistive_sigma=100", "mesh/nx1=%d" % n,
                                "meshblock/nx1=%d" % n]),
}
_ERRS = ("err_e1", "err_e2", "err_e3", "err_b1", "err_b2", "err_b3")


@pytest.mark.parametrize("case", sorted(_GR1_CASES))
def test_gr1_coordinate_invariance(case):
    """GR1: the flat analytic solutions mapped to the sheared/boosted metric converge at
    second order with errors comparable to the flat runs; div B and charge exact."""
    keys, flags = _GR1_CASES[case]
    fl = [_run("rt_g1f%d" % n, keys, flags(n)) for n in (64, 128)]
    gr = [_run("rt_g1g%d" % n, keys + _GR1, flags(n)) for n in (64, 128)]
    # components below 5% of the largest error are round-off or, for cpalfven, the
    # O(amp^2) E^1 that the linear exact solution omits (same in the flat run)
    for c in _ERRS:
        if gr[1][c] > 5.0e-2*max(gr[1][x] for x in _ERRS):
            assert _rate(gr[0][c], gr[1][c]) > 1.6, c
    # same order as flat (densitised M^{-1} components; the pattern moves with beta)
    assert sum(gr[1][c] for c in _ERRS) < 6.0*sum(fl[1][c] for c in _ERRS)
    for x in gr:
        assert x["max_divb"] < 1e-13 and abs(x["charge"] - x["charge0"]) < 1e-16
        assert x["newton_fail"] == 0 and x["newton_fallback"] == 0


def test_gr1_current_sheet():
    """GR1 current sheet (beta^1 = 0 keeps the sheet in the outflow box)."""
    flags = ["mesh/nx1=200", "meshblock/nx1=200", "mesh/x1min=-1.5", "mesh/x1max=1.5",
             "mesh/ix1_bc=outflow", "mesh/ox1_bc=outflow", "problem/test=cursheet",
             "problem/pgas=50", "mhd/resistive_sigma=100", "time/tlim=9"]
    keys = [k for k in _GR1 if not k.startswith("beta1")]
    r = _run("rt_g1cs", keys, flags)
    assert r["err_b2"] < 2.0e-3 and r["err_e3"] < 4.0e-4
    assert r["max_divb"] == 0.0 and r["newton_fail"] == 0


def test_gr1_restart_bitwise():
    """GR1 metric survives restart (pgen-set ADM function, u_adm in the restart file)."""
    keys = ["amp2 = 5.0e-4"] + _GR1 + ["<output1>", "file_type = rst", "dt = 0.5"]
    flags = ["mesh/nx1=64", "meshblock/nx1=32", "mesh/nx2=32", "meshblock/nx2=16",
             "mesh/x2max=0.5", "problem/dump_state=true", "mhd/resistive_sigma=10"]
    _run("rt_g1r", keys, flags)
    os.makedirs("rt_rr", exist_ok=True)
    _run("rt_g1r", restart=os.path.abspath("rst/rt_g1r.00001.rst"), cwd="rt_rr")
    assert _state("rt_g1r") == _state("rt_rr/rt_g1r")


def _rdup_rows(path):
    with open(path) as f:
        return [line.split() for line in f if not line.startswith("#")]


def test_item_g_duplicated_faces():
    """Item G (07 v2.17): duplicated same-level E~/B faces are canonical after the pgen,
    stay identical (drift diagnostic) through the run, and are only checked (0) at a
    restart read. GR1 em2d, 2 x 2 periodic MeshBlocks."""
    keys = (["amp2 = 5.0e-4"] + _GR1 + ["<mhd>", "resistive_dup_diag = true",
            "resistive_hist_dt = 0.1", "<output1>", "file_type = rst", "dt = 0.5"])
    flags = ["mesh/nx1=64", "meshblock/nx1=32", "mesh/nx2=32", "meshblock/nx2=16",
             "mesh/x2max=0.5", "mhd/resistive_sigma=10"]
    proc = subprocess.run(_cmd("rt_gdup", keys, flags), stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, universal_newlines=True)
    _check(proc.stdout, proc.returncode)
    assert "post-sync E~ 0, B 0" in proc.stdout, proc.stdout[-3000:]
    rows = _rdup_rows("rt_gdup.rdup.txt")
    assert len(rows) >= 9
    assert all(r[2] == "0" and r[4] == "0" for r in rows), rows
    os.makedirs("rt_gdupr", exist_ok=True)
    proc = subprocess.run(_cmd("rt_gdup", restart=os.path.abspath(
                          "rst/rt_gdup.00001.rst")), stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, universal_newlines=True,
                          cwd="rt_gdupr")
    _check(proc.stdout, proc.returncode)
    assert "at the restart read: E~ 0, B 0" in proc.stdout, proc.stdout[-3000:]
    rows = _rdup_rows("rt_gdupr/rt_gdup.rdup.txt")
    assert rows and all(r[2] == "0" and r[4] == "0" for r in rows), rows


_TAB = ["table = inputs/tables/SFHo_reduced.athtab", "nscalars = 1", "use_NQT = false"]


def _tab_input(name, extra_flags):
    with open(_INPUT) as f:
        text = f.read()
    text = text.replace("dyn_eos     = ideal", "dyn_eos     = compose")
    text = text.replace("<mhd>\n", "<mhd>\n" + "".join(k + "\n" for k in _TAB), 1)
    text += "".join(k + "\n" for k in
                    ["x0 = 0.5", "rho_l = 1.0e-3", "p_l = 1.0e-5", "rho_r = 1.25e-4",
                     "p_r = 1.0e-6", "bx_l = 0.5e-3", "bx_r = 0.5e-3", "by_l = 1.0e-3",
                     "by_r = -1.0e-3"])
    inp = "resist_" + name + ".athinput"
    with open(inp, "w") as f:
        f.write(text)
    flags = ["problem/test=riemann", "time/tlim=0.4", "mesh/nx1=256",
             "meshblock/nx1=128", "problem/dump_state=true", "mesh/ix1_bc=outflow",
             "mesh/ox1_bc=outflow", "mhd/dfloor=1.28e-13", "mhd/tfloor=0.01",
             "job/basename=" + name] + extra_flags
    proc = subprocess.run(_LAUNCH + ["./athena", "-i", inp] + flags,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True)
    assert proc.returncode == 0, proc.stdout[-3000:]
    assert "resistive c2p failed" not in proc.stdout, proc.stdout[-3000:]
    out = {}
    with open(name + ".resist.dat") as f:
        for line in f:
            k, v = line.split()
            out[k] = float(v)
    return out


def test_tabulated_eos_riemann():
    """Resistive c2p and implicit step with the CompOSE table policy (SFHo)."""
    _tab_input("rt_tabi", ["mhd/resistive=false"])
    r = _tab_input("rt_tab", ["mhd/resistive_sigma=1e6"])
    assert r["newton_fail"] == 0 and r["newton_fallback"] == 0 and r["newton_cells"] > 0
    d = _l1(_state("rt_tab"), _state("rt_tabi"), 7)   # 5 cons + Y_e, then b0 x1, x2
    # |B^y| = 1e-3; the residual is confined to the shocks, where resistive LF
    # (light-speed dissipation) and the ideal solver (cold-plasma wave speeds) differ.
    assert d < 1.0e-5, d


@pytest.mark.parametrize("sigma", [1, 10, 100, 1000000])
def test_cp_alfven(sigma):
    """1D circularly polarised Alfven wave along B_x: exact damped eigenmode of the
    linearised resistive equations (vacuum-like at sigma = 1, strongly damped at 10,
    ideal Alfven at 1e6); second-order convergence and polarisation symmetry."""
    r = [_run("rt_cp%d" % n, flags=["problem/test=cpalfven", "problem/amp1=1e-4",
                                    "mhd/resistive_sigma=%g" % sigma,
                                    "mesh/nx1=%d" % n, "meshblock/nx1=%d" % n])
         for n in (64, 128)]
    for c in ("err_e3", "err_b2", "err_b3"):
        assert _rate(r[0][c], r[1][c]) > 1.7, c
    assert r[1]["err_b2"] < 1.2e-7 and r[1]["err_e3"] < 1.2e-7
    assert abs(r[1]["err_b2"] - r[1]["err_b3"]) < 1e-6*r[1]["err_b2"]
    assert abs(r[1]["err_e3"] - r[1]["err_e2"]) < 1e-6*r[1]["err_e3"]
    assert r[1]["newton_fail"] == 0 and r[1]["newton_fallback"] == 0


_ROT = ["problem/test=rotor", "mhd/gamma=1.6666666666666667", "mesh/nx1=128",
        "mesh/nx2=128", "meshblock/nx1=64", "meshblock/nx2=64", "mesh/x1min=-0.5",
        "mesh/x1max=0.5", "mesh/x2min=-0.5", "mesh/x2max=0.5", "time/tlim=0.4",
        "problem/dump_state=true"]


def test_rotor():
    """Relativistic rotor (Lorentz factor ~10): sigma = 1e6 approaches the ideal run
    (the remaining gap, ~5% in D, is the MHLLC/LLF solver difference and is 3.5x smaller
    than the 128 vs 256 self-convergence error); sigma = 100 departs further; div B,
    charge and the implicit step stay healthy."""
    _run("rt_roti", flags=_ROT + ["mhd/resistive=false"])
    ref = _state("rt_roti")
    norm = sum(abs(float.fromhex(v[0])) for v in ref.values())/len(ref)
    d = {}
    for s in (100, 1000000):
        r = _run("rt_rot%d" % s, flags=_ROT + ["mhd/resistive_sigma=%g" % s])
        assert r["max_divb"] < 1e-11 and abs(r["charge"]) < 1e-14
        assert r["newton_fail"] == 0 and r["newton_fallback"] == 0
        d[s] = _l1(_state("rt_rot%d" % s), ref, 0)/norm
    assert d[1000000] < 0.07 and d[100] > 1.5*d[1000000], d


_HEAVY = os.environ.get("RESIST_HEAVY", "0") == "1"
_HL = [x.split() for x in os.environ.get("RESIST_HEAVY_LAUNCHERS", "").split(";")
       if x.strip()]


def _hist(name):
    rows = [list(map(float, ln.split())) for ln in open(name + ".user.hst")
            if not ln.startswith("#")]
    return [x[0] for x in rows], [x[2] for x in rows], [x[3] for x in rows]


def _scan(names, keys, flags):
    """Run the scan members concurrently (one launcher each) if launchers are given.
    Output goes to <name>.log (a pipe per run would block once its buffer is full)."""
    procs = []
    for n, (name, fl) in enumerate(zip(names, flags)):
        launch = _HL[n % len(_HL)] if _HL else None
        with open(name + ".log", "w") as log:
            procs.append(subprocess.Popen(_cmd(name, keys, fl + ["time/ndiag=100"],
                                               launch=launch),
                                          stdout=log, stderr=subprocess.STDOUT))
        if not _HL:
            procs[-1].wait()
    for name, p in zip(names, procs):
        p.wait()
        with open(name + ".log") as log:
            _check(log.read(), p.returncode)
    return [_dat(n) for n in names]


def _slope(x, y):
    lx = [math.log(v) for v in x]
    ly = [math.log(v) for v in y]
    mx, my = sum(lx)/len(lx), sum(ly)/len(ly)
    return (sum((a - mx)*(b - my) for a, b in zip(lx, ly)) /
            sum((a - mx)**2 for a in lx))


def _fit_growth(t, f, lo, hi):
    """Exponential growth rate of f between f0*lo and min(f0*hi, max(f)/2): least
    squares slope of ln f vs t."""
    top = min(hi*f[0], 0.5*max(f))
    sel = [(a, math.log(b)) for a, b in zip(t, f) if lo*f[0] < b < top]
    assert len(sel) > 5, (t, f)
    ma = sum(a for a, _ in sel)/len(sel)
    mb = sum(b for _, b in sel)/len(sel)
    return (sum((a - ma)*(b - mb) for a, b in sel) /
            sum((a - ma)**2 for a, _ in sel))


_HARRIS_KEYS = ["a_sheet = 0.1", "eps = 1.0e-6", "user_hist = true", "<output1>",
                "file_type = hst", "dt = 0.5", "user_hist_only = true"]
# rho = p = 0.2, gamma = 4/3: h = 1, v_A = b0/sqrt(h + b0^2) = 1/sqrt(2); S = a v_A sigma
_VA = 1.0/math.sqrt(2.0)


def _tearing_linear(s, ka):
    """Linear tearing growth rate gamma tau_A of a Harris sheet from the general
    (FKR/Coppi) inner-layer dispersion relation, Delta' delta = -(pi/8) Q^(5/4)
    Gamma((Q^(3/2) - 1)/4)/Gamma((Q^(3/2) + 5)/4), delta = a (ka S)^(-1/3),
    gamma tau_A = Q (ka)^(2/3) S^(-1/3); Q -> 0 recovers FKR 0.55 (Delta'a)^(4/5)
    (ka)^(2/5) S^(-3/5)."""
    rhs = 2.0*(1.0/ka - ka)*(ka*s)**(-1.0/3.0)

    def f(q):
        x = q**1.5
        return -math.pi/8.0*q**1.25*math.gamma(0.25*(x - 1.0))/math.gamma(0.25*(x + 5.0))

    lo, hi = 1.0e-8, 1.0 - 1.0e-12
    for _ in range(200):
        mid = 0.5*(lo + hi)
        lo, hi = (mid, hi) if f(mid) < rhs else (lo, mid)
    return 0.5*(lo + hi)*ka**(2.0/3.0)*s**(-1.0/3.0)


def test_harris_bxk():
    """bxk user-hst column (tearing gate amplitude, 07 v2.4 4.1): at t = 0 the k-mode
    amplitude of B_x of the tearing perturbation is its analytic maximum 0.5 eps b0 (to
    the row sampling), independent of the meshblock layout."""
    keys = _HARRIS_KEYS[:2] + ["<problem>"] + _HARRIS_KEYS[2:]
    keys[1] = "eps = 1.0e-3"
    lx = 2.0*math.pi/5.0
    amp = []
    for mb in ((16, 128), (8, 32)):
        name = "rt_bxk%d" % mb[1]
        _run(name, keys, ["problem/test=harris", "problem/rho=0.2", "problem/pgas=0.2",
                          "mesh/nx1=16", "mesh/nx2=128", "meshblock/nx1=%d" % mb[0],
                          "meshblock/nx2=%d" % mb[1], "mesh/x1min=%.17g" % (-0.5*lx),
                          "mesh/x1max=%.17g" % (0.5*lx), "mesh/x2min=-0.8",
                          "mesh/x2max=0.8", "mhd/resistive_sigma=1000", "time/tlim=0.01"])
        rows = [ln.split() for ln in open(name + ".user.hst") if not ln.startswith("#")]
        os.remove(name + ".user.hst")
        amp.append(float(rows[0][7]))
    # row sampling: -2.0%; the periodic y-images of the perturbation (07 v2.17 item G)
    # lower it by a further 5e-4 (the nearest image sheet, sech(L_y/(2a)))
    assert abs(amp[0]/5.0e-4 - 1.0) < 0.025 and abs(amp[1]/amp[0] - 1.0) < 1e-5, amp


@pytest.mark.skipif(not _HEAVY, reason="heavy (GPU): set RESIST_HEAVY=1")
def test_tearing_scaling():
    """Resistive tearing of a force-free double Harris sheet (ka = 0.5, a/dy = 32): the
    linear growth rate gamma tau_A tracks the inner-layer dispersion relation over
    S = 250-2000. resistive_freeze_background (eta-compensation) keeps the equilibrium
    from diffusing on the tearing time scale, so the eigenmode rate is fitted after the
    initial transient (psi/psi0 = 10-1000). At these S the inner layer is not thin
    (delta/a ~ 0.1-0.15), so gamma is 0.7-0.95 of the asymptotic rate and approaches it
    monotonically with S; a/dy = 64 agrees within 6% (07 v2.1 4.1)."""
    svals = (250, 500, 1000, 2000)
    names = ["rt_tear%d" % s for s in svals]
    lx = 2.0*math.pi/5.0
    base = ["problem/test=harris", "problem/rho=0.2", "problem/pgas=0.2",
            "mesh/nx1=32", "mesh/nx2=512", "meshblock/nx1=32", "meshblock/nx2=512",
            "mesh/x1min=%.17g" % (-0.5*lx), "mesh/x1max=%.17g" % (0.5*lx),
            "mesh/x2min=-0.8", "mesh/x2max=0.8"]
    tl = {250: 45, 500: 60, 1000: 85, 2000: 120}
    fl = [base + ["mhd/resistive_sigma=%.17g" % (s/(0.1*_VA)), "time/tlim=%g" % tl[s]]
          for s in svals]
    keys = _HARRIS_KEYS[:2] + ["<mhd>", "resistive_freeze_background = true",
                               "<problem>"] + _HARRIS_KEYS[2:]
    res = _scan(names, keys, fl)
    tau = 0.1/_VA
    g, th = [], []
    for s, name, r in zip(svals, names, res):
        assert r["max_divb"] < 1e-10 and r["newton_fail"] == 0
        t, _, psi = _hist(name)
        g.append(_fit_growth(t, psi, 10.0, 1000.0)*tau)
        th.append(_tearing_linear(s, 0.5))
    k = _slope(svals, g)
    ratio = [a/b for a, b in zip(g, th)]
    print("tearing gamma*tau_A", g, "linear theory", th, "ratio", ratio, "slope", k)
    assert all(0.65 < r < 1.1 for r in ratio), ratio
    assert all(b > a - 0.02 for a, b in zip(ratio, ratio[1:])), ratio
    assert -0.7 < k < -0.4, (g, k)


@pytest.mark.skipif(not _HEAVY, reason="heavy (GPU): set RESIST_HEAVY=1")
def test_sweet_parker_scaling():
    """X-point driven reconnection of a double Harris sheet (a = 0.06, 1024^2, eta-
    compensated background): after t ~ 2 the reconnection rate d psi/dt / (b0 v_A) is
    steady to ~10% (Sweet-Parker plateau) and its mean over t = 2-9 scales as S_L^-1/2,
    S_L = L v_A sigma with L = 0.5. delta_SP = L S_L^-1/2 is 4-8 cells here, so the
    slope (-0.42 at 1024^2, -0.25 at 512^2) is resolution-limited: [VERIFY] 2048^2."""
    svals = (1000, 2000, 4000)
    names = ["rt_sp%d" % s for s in svals]
    keys = ["a_sheet = 0.06", "eps = 0.1", "lam = 0.25", "pert = xpoint",
            "<mhd>", "resistive_freeze_background = true", "<problem>",
            "user_hist = true", "<output1>", "file_type = hst", "dt = 0.05",
            "user_hist_only = true"]
    base = ["problem/test=harris", "problem/rho=0.2", "problem/pgas=0.2",
            "mesh/nx1=1024", "mesh/nx2=1024", "meshblock/nx1=1024",
            "meshblock/nx2=1024", "mesh/x1min=-1", "mesh/x1max=1", "mesh/x2min=-1",
            "mesh/x2max=1", "time/tlim=9"]
    fl = [base + ["mhd/resistive_sigma=%.17g" % (s/(0.5*_VA))] for s in svals]
    res = _scan(names, keys, fl)

    def mean_rate(t, psi, lo, hi):
        sel = [(a, b) for a, b in zip(t, psi) if lo <= a <= hi]
        ma = sum(a for a, _ in sel)/len(sel)
        mb = sum(b for _, b in sel)/len(sel)
        return (sum((a - ma)*(b - mb) for a, b in sel) /
                sum((a - ma)**2 for a, _ in sel))/_VA

    rate = []
    for s, name, r in zip(svals, names, res):
        assert r["max_divb"] < 1e-10 and r["newton_fail"] == 0
        t, _, psi = _hist(name)
        r1, r2 = mean_rate(t, psi, 2.0, 5.5), mean_rate(t, psi, 5.5, 9.0)
        assert abs(r2/r1 - 1.0) < 0.15, (s, r1, r2)
        rate.append(mean_rate(t, psi, 2.0, 9.0))
        assert 0.3 < rate[-1]*math.sqrt(s) < 1.0, (s, rate[-1])
    k = _slope(svals, rate)
    print("sweet-parker rate", rate, "slope", k)
    assert -0.65 < k < -0.35, (rate, k)


_KH_FLAGS = ["mesh/nx1=32", "mesh/nx2=64", "meshblock/nx1=32", "meshblock/nx2=32",
             "time/tlim=1.0", "time/ndiag=100"]
_KH_DENSITY = ["resistive_sigma_model = density", "resistive_sigma_in = 1.0e5",
               "resistive_sigma_out = 10.0", "resistive_rho_transition = 0.1",
               "resistive_sigma_width = 0.5", "resistive_hist_dt = 0.5"]


def _rhist(path):
    """rhist rows (time cycle bin log10_lo cells ... continued) keyed by binning."""
    rows = {"sigM": [], "magn": []}
    for ln in open(path):
        if not ln.startswith("#"):
            f = ln.split()
            rows[f[0]].append(list(map(float, f[1:])))
    return rows


def _run_kh(name, mhd_keys, flags=(), extra=()):
    """KH layer (T-S2 setup) with extra <mhd> keys: they are spliced into the <mhd>
    block of inputs/resistive_kh.athinput (new keys cannot be set on the command line);
    extra lines are appended. Returns .resist.dat, sigM rows, user hst, magn rows."""
    with open("inputs/resistive_kh.athinput") as f:
        text = f.read()
    text = text.replace("<mhd>\n", "<mhd>\n" + "".join(k + "\n" for k in mhd_keys))
    text += "".join(k + "\n" for k in extra)
    inp = "resist_" + name + "_kh.athinput"
    with open(inp, "w") as f:
        f.write(text)
    proc = subprocess.run(_cmd(name, flags=list(_KH_FLAGS) + list(flags), base=inp),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True)
    _check(proc.stdout, proc.returncode)
    rows = _rhist(name + ".rhist.txt")
    hst = [list(map(float, ln.split())) for ln in open(name + ".user.hst")
           if not ln.startswith("#")]
    os.remove(name + ".user.hst")
    return _dat(name), rows["sigM"], hst, rows["magn"]


def test_kh_sigma_rho_histogram():
    """Step 1b (07 v2.2 3.2, T-S2 smoke): density-dependent sigma(rho) on the KH layer
    with both implicit residual forms; every cell converges (no retry, continuation or
    fallback), the sigma_M histogram accounts for all interior cells, constraints hold,
    and forms g (c2p) and f (momentum) give the same KH amplitude."""
    dvy = []
    for form in ("c2p", "momentum"):
        r, rows, hst, magn = _run_kh("rt_kh" + form, _KH_DENSITY +
                                     ["resistive_implicit_residual = " + form])
        assert r["newton_fail"] == 0 and r["newton_fallback"] == 0
        assert r["max_divb"] < 1e-12 and abs(r["charge"]) < 1e-14
        cells = sum(x[4] for x in rows)
        assert cells == sum(x[5] for x in rows) and cells > 0
        assert sum(x[6] + x[7] + x[12] for x in rows) == 0     # retry, fallback, cont.
        assert len({x[0] for x in rows}) == 2                   # t = 0.5, 1.0
        # b^2/(rho h) binning (07 v2.5): same events, different bins
        for c in range(4, 13):
            assert sum(x[c] for x in magn) == sum(x[c] for x in rows), c
        assert [x[:4] for x in magn] == [x[:4] for x in rows]
        assert sum(x[4] for x in magn if x[2] >= 1) > 0
        assert abs(hst[-1][6] - r["max_divb"]) <= 1e-5*r["max_divb"]  # divb (07 v2.4)
        assert max(x[6] for x in hst) < 1e-12
        dvy.append(hst[-1][4])
    assert abs(dvy[1]/dvy[0] - 1.0) < 1e-6, dvy



def test_counters_across_restart():
    """07 v2.5 4.1: Newton counters, pending histogram counts and the next histogram
    time survive a restart link; the restarted run reports what an uninterrupted run
    reports (rhist rows after the restart, cumulative Newton counters)."""
    keys = [k for k in _KH_DENSITY if "hist_dt" not in k] + ["resistive_hist_dt = 0.4"]
    rst = ["<output9>", "file_type = rst", "dt = 0.5"]
    r, rows, _, magn = _run_kh("rt_khrs", keys, extra=rst)
    os.makedirs("rt_rr", exist_ok=True)
    proc = subprocess.run(_cmd("rt_khrs", restart=os.path.abspath("rst/rt_khrs.00001.rst")),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True, cwd="rt_rr")
    _check(proc.stdout, proc.returncode)
    rr = _dat("rt_khrs", cwd="rt_rr")
    for k in ("newton_cells", "newton_iter_sum", "newton_iter_max", "newton_fallback",
              "newton_fail"):
        assert rr[k] == r[k], (k, rr[k], r[k])
    h = _rhist("rt_rr/rt_khrs.rhist.txt")
    assert open("rt_rr/rt_khrs.rhist.txt").readline().startswith("# binning")
    assert h["sigM"] == [x for x in rows if x[0] > 0.5] and len(h["sigM"]) == 8
    assert h["magn"] == [x for x in magn if x[0] > 0.5]

def test_sigma_max_ceiling():
    """sigma_max (07 v2.2 3.2) caps b^2/rho at 50 on the KH layer (initially ~200 in the
    light fluid): ceiling events are counted, no cell is left above 10^2, and the run
    keeps div B and charge conservation."""
    r, rows, _, _ = _run_kh("rt_khcap", _KH_DENSITY + ["sigma_max = 50.0"],
                            ["time/tlim=0.5"])
    assert r["newton_fail"] == 0 and r["newton_fallback"] == 0
    assert r["max_divb"] < 1e-12 and abs(r["charge"]) < 1e-14
    assert sum(x[9] for x in rows) > 0
    assert sum(x[4] for x in rows if x[3] >= 2) == 0
