"""The B.1 star, from the code's TOV integration (the single source for r_t, beta and dE; R-310 as resolved 2026-12-09).

Source: the run log's `TOV INITIAL DATA` block (dyngr_tov.cpp), e.g. athenak_run/cfc/c332_r300/P64/out.log:
  Radius (Schwarzschild): 0.690799   (areal surface)   Radius (Isotropic): 0.690724   Mass: 7.46932e-05
The user (2026-12-09): "R* is the TOV surface". r_t = R* (M_BH/M*)^(1/3) = 16.40 M (the old 16.4 stands; the beta labels are
unchanged); dE = R*/r_t^2 = 2.567e-3. Before 2026-12-09 the dM/dE unit was 0.677/16.4^2 = 2.517e-3 (R* = 0.677 was a stale
comment value): in-run tde_dmde rows carry their own `dE` column; convert with dmde_scale(), never assume a constant.

    from tde_star import R_STAR, M_STAR, RT, DE, dmde_scale
"""
import re

M_STAR = 7.46932e-05      # TOV gravitational mass (M_BH = 1)
R_STAR = 0.690799         # TOV areal (Schwarzschild) surface radius
M_BH = 1.0
RT = R_STAR * (M_BH / M_STAR) ** (1.0 / 3.0)    # 16.403
DE = R_STAR / RT ** 2                           # 2.5675e-3
DE_OLD = 0.677 / 16.4 ** 2                      # the pre-2026-12-09 unit (in-run default, tde_dmde.py)


def dmde_scale(de_row):
    """factor that converts an energy in units of the row's dE into units of DE: x_new = x_old * dmde_scale(dE_row)."""
    return float(de_row) / DE


def from_log(path):
    """(R*, M*) from a run log's TOV INITIAL DATA block, or None."""
    try:
        s = open(path, errors='replace').read(2_000_000)
    except OSError:
        return None
    r = re.search(r'Radius \(Schwarzschild\):\s*([0-9.eE+-]+)', s); m = re.search(r'^Mass:\s*([0-9.eE+-]+)', s, re.M)
    return (float(r.group(1)), float(m.group(1))) if r and m else None
