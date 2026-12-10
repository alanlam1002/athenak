//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file resistive_gr_tests.cpp
//! \brief Step 3 gate tests of resistive GRMHD in fixed Kerr-Schild (07_scoping_v2 v2.19
//!        §4.1 "Step 3 gate", A3/A4), 3D Cartesian KS with excision, dyngr path.
//!
//! <problem> test =
//!   wald        Wald (1974) uniform field B0 along z, Q = 0 form, in KS components:
//!               A_mu = (B0/2)(g_{mu phi} + 2 a g_{mu t}), phi^mu = (0, -y, x, 0).
//!               B~ faces from Gauss-Legendre edge line integrals of A (Stokes: exact
//!               discrete div B = 0); E~ faces pointwise, E_i = (d_i A_t - beta^j
//!               F_ij)/alpha, E~^i = sqrt(gamma) gamma^{ij} E_j. Tenuous static
//!               atmosphere rho = rho0 r^rpow, p = p0 r^ppow (u~ = 0). GR2a/GR2b.
//!   bondi_mono  magnetised Bondi-Michel (a = 0): HSW Bondi flow (as gr_bondi.cpp) with
//!               a single-polarity radial monopole B~^i = B0 x^i/R^3, face fluxes from
//!               the exact solid angle; E = 0 (v || B). B0 from sigma_ref = b^2/(rho h)
//!               at r_sigma on the x axis. GR3.
//!   split_mono  gr_monopole.cpp initial data (A_phi = a_norm (1 - cos theta) with the
//!               r < r_ramp ramp, background rho/u of gr_monopole) on the dyngr path,
//!               half domain z >= 0 with <mesh> ix3_bc = user: mirror symmetry at z = 0
//!               (fluid and B~ as the built-in reflect, E~ with the parity of
//!               E = -v x B: tangential odd, normal even). GR4.
//! With <problem> dirichlet = true (A4) every ghost cell/face of a user mesh side is
//! reset to the t = 0 exact state (U, W, bcc, B~ and E~; never the boundary faces).
//! The same pgen runs with <mhd> resistive = false (ideal dyngr reference).
//! History (user_hist = true): charge balance of the excising resistive runs, max|q~|,
//! active div B, errors vs the exact state, |E.B|/B^2, ||dB~/dt||, E^2 > B^2 count,
//! Bondi errors, EM energy flux / Omega_F / hemisphere flux. End of run:
//! <basename>.grtest.dat and, with dump_state = true, <basename>.state.<rank>.txt.

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/cartesian_ks.hpp"
#include "coordinates/cell_locations.hpp"
#include "coordinates/coordinates.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "dyn_grmhd/resistive/resistive_dyngr.hpp"
#include "dyn_grmhd/resistive/resistive_diagnostics.hpp"
#include "pgen/pgen.hpp"
#include "outputs/outputs.hpp"

namespace {

enum GRTType {kWald = 0, kBondiMono = 1, kSplitMono = 2};

struct GRT {
  int type;
  Real spin;
  Real b0;                    // wald B0 / bondi monopole strength
  Real rho0, p0, rpow, ppow;  // wald atmosphere
  // bondi (Hawley, Smarr & Wilson 1984, as gr_bondi.cpp)
  Real n_adi, k_adi, r_crit, c1, c2, temp_min, temp_max, dex, pex;
  // split monopole (gr_monopole.cpp)
  Real sigma_norm, sigma_pow, rhomin, umin, a_norm, r_r, rc;
  Real gm;                    // adiabatic index
  Real r_in, r_out;           // error shell
  Real rho_atm;               // "outside the atmosphere": rho > rho_atm = 10 dfloor
  Real rf, df;                // GR4 flux shell: |R - rf| <= df/2
  Real rom, thom;             // GR4 Omega_F ring
};

GRT gt;
bool dirichlet = false;
bool mirror_z = false;
bool have_saved = false;
DvceArray5D<Real> sv_u, sv_w, sv_bcc;
DvceFaceFld4D<Real> *sv_b = nullptr, *sv_e = nullptr;
// history state
bool hist_first = true;
bool qbud_header = false;
std::string pin_basename;
Real iref = 0.0, qmax0 = 0.0;
bool have_prev = false;
Real t_prev = 0.0;
DvceFaceFld4D<Real> *hb_prev = nullptr;

void GRTBoundary(Mesh *pm);
void GRTBoundaryE(MeshBlockPack *pmbp);
void GRTFinal(ParameterInput *pin, Mesh *pm);
void GRTHistory(HistoryData *pdata, Mesh *pm);
Real NormDivB(MeshBlockPack *pmbp);
constexpr int kNHist = 20;  // NHISTORY_VARIABLES
void SetExactState(MeshBlockPack *pmbp, const GRT &g);
void SaveState(MeshBlockPack *pmbp);

//----------------------------------------------------------------------------------------
// Kerr-Schild r of a Cartesian point
KOKKOS_INLINE_FUNCTION
Real RKS(Real a, Real x, Real y, Real z) {
  const Real r2 = x*x + y*y + z*z, a2 = a*a;
  return sqrt(0.5*(r2 - a2 + sqrt((r2 - a2)*(r2 - a2) + 4.0*a2*z*z)));
}

//----------------------------------------------------------------------------------------
// Wald potential A_mu (covariant, KS Cartesian components)
KOKKOS_INLINE_FUNCTION
void WaldA(const GRT &g, Real x, Real y, Real z, Real A[4]) {
  Real gl[4][4], gu[4][4];
  ComputeMetricAndInverse(x, y, z, false, g.spin, gl, gu);
  for (int mu = 0; mu < 4; ++mu) {
    A[mu] = 0.5*g.b0*(-y*gl[mu][1] + x*gl[mu][2] + 2.0*g.spin*gl[mu][0]);
  }
}

// Wald E~^i = sqrt(gamma) E^i at a point
KOKKOS_INLINE_FUNCTION
void WaldE(const GRT &g, Real x, Real y, Real z, Real et[3]) {
  Real gl[4][4], gu[4][4], d[3][4][4];
  ComputeMetricAndInverse(x, y, z, false, g.spin, gl, gu);
  ComputeMetricDerivatives(x, y, z, false, g.spin, d[0], d[1], d[2]);
  const Real hb = 0.5*g.b0;
  Real dA[3][4];  // dA[i][mu] = d_i A_mu
  for (int i = 0; i < 3; ++i) {
    for (int mu = 0; mu < 4; ++mu) {
      dA[i][mu] = hb*(-y*d[i][mu][1] + x*d[i][mu][2] + 2.0*g.spin*d[i][mu][0]);
    }
  }
  for (int mu = 0; mu < 4; ++mu) {
    dA[0][mu] += hb*gl[mu][2];
    dA[1][mu] -= hb*gl[mu][1];
  }
  const Real alpha = 1.0/sqrt(-gu[0][0]);
  Real beta[3];
  for (int i = 0; i < 3; ++i) beta[i] = -gu[0][i+1]/gu[0][0];
  Real el[3];
  for (int i = 0; i < 3; ++i) {
    Real s = dA[i][0];
    for (int j = 0; j < 3; ++j) s -= beta[j]*(dA[i][j+1] - dA[j][i+1]);
    el[i] = s/alpha;
  }
  const Real sg = sqrt(adm::SpatialDet(gl[1][1], gl[1][2], gl[1][3], gl[2][2],
                                       gl[2][3], gl[3][3]));
  for (int i = 0; i < 3; ++i) {
    Real s = 0.0;
    for (int j = 0; j < 3; ++j) {
      s += (gu[i+1][j+1] + beta[i]*beta[j]/(alpha*alpha))*el[j];  // gamma^{ij}
    }
    et[i] = sg*s;
  }
}

// 8-point Gauss-Legendre integral of A_dir along an edge from (x,y,z) of length len
KOKKOS_INLINE_FUNCTION
Real WaldLine(const GRT &g, int dir, Real x, Real y, Real z, Real len) {
  const Real xg[4] = {0.1834346424956498, 0.5255324099163290, 0.7966664774136267,
                      0.9602898564975363};
  const Real wg[4] = {0.3626837833783620, 0.3137066458778873, 0.2223810344533745,
                      0.1012285362903763};
  Real s = 0.0;
  for (int q = 0; q < 8; ++q) {
    const Real t = 0.5*len*(1.0 + ((q < 4) ? -xg[3-q] : xg[q-4]));
    const Real w = (q < 4) ? wg[3-q] : wg[q-4];
    Real p[3] = {x, y, z};
    p[dir] += t;
    Real A[4];
    WaldA(g, p[0], p[1], p[2], A);
    s += w*A[dir+1];
  }
  s *= 0.5*len;
  return isfinite(s) ? s : 0.0;  // only possible at the ring singularity (excised)
}

//----------------------------------------------------------------------------------------
// gr_monopole.cpp vector potential (KS spherical A_phi transformed to Cartesian KS)
KOKKOS_INLINE_FUNCTION
void MonoKS(Real spin, Real x1, Real x2, Real x3, Real *pr, Real *pth) {
  Real rad = sqrt(x1*x1 + x2*x2 + x3*x3);
  x3 = (rad < 1.0 && fabs(x3) < 1.0e-5) ? 1.0e-5 : x3;
  rad = sqrt(x1*x1 + x2*x2 + x3*x3);
  const Real r = sqrt(rad*rad - spin*spin + sqrt((rad*rad - spin*spin)*(rad*rad -
                      spin*spin) + 4.0*spin*spin*x3*x3))/sqrt(2.0);
  *pr = r;
  *pth = acos(((fabs(x3/r) > 1.0) ? copysign(1.0, x3/r) : x3/r));
}

KOKKOS_INLINE_FUNCTION
Real MonoA(const GRT &g, int dir, Real x1, Real x2, Real x3) {
  const Real spin = g.spin;
  Real rad = sqrt(x1*x1 + x2*x2 + x3*x3);
  if (dir < 2) x3 = (rad < 1.0 && fabs(x3) < 1.0e-5) ? 1.0e-5 : x3;
  Real r, th;
  MonoKS(spin, x1, x2, x3, &r, &th);
  if (dir == 2) {
    x3 = (rad < 1.0 && fabs(x3) < 1.0e-5) ? 1.0e-5 : x3;
  }
  rad = sqrt(x1*x1 + x2*x2 + x3*x3);
  const Real aphi = g.a_norm*(1.0 - cos(th));
  const Real st = 2.0*r*r - rad*rad + spin*spin;
  Real a;
  if (dir == 0) {
    a = aphi*(-x2/(x1*x1 + x2*x2) + spin*x1*r/((spin*spin + r*r)*st));
  } else if (dir == 1) {
    a = aphi*(x1/(x1*x1 + x2*x2) + spin*x2*r/((spin*spin + r*r)*st));
  } else {
    a = aphi*(spin*x3/(r*st));
  }
  if (r < g.r_r) a *= sin(0.5*M_PI*(r/g.r_r)*(r/g.r_r));
  return isfinite(a) ? a : 0.0;
}

//----------------------------------------------------------------------------------------
// Bondi (HSW 1984), as gr_bondi.cpp
KOKKOS_INLINE_FUNCTION
Real TempResidual(const GRT &g, Real t, Real r) {
  return (1.0 + (g.n_adi + 1.0)*t)*(1.0 + (g.n_adi + 1.0)*t)*
         (1.0 - 2.0/r + g.c1*g.c1/(r*r*r*r*pow(t, 2.0*g.n_adi))) - g.c2;
}

KOKKOS_INLINE_FUNCTION
Real TempMin(const GRT &g, Real r, Real t_min, Real t_max) {
  const Real ratio = 0.3819660112501051;
  Real t_mid = t_min + ratio*(t_max - t_min);
  Real res_mid = TempResidual(g, t_mid, r);
  bool larger_to_right = true;
  for (int n = 0; n < 40; ++n) {
    if (res_mid < 0.0) return t_mid;
    Real t_new;
    if (larger_to_right) {
      t_new = t_mid + ratio*(t_max - t_mid);
      Real res_new = TempResidual(g, t_new, r);
      if (res_new < res_mid) {
        t_min = t_mid;
        t_mid = t_new;
        res_mid = res_new;
      } else {
        t_max = t_new;
        larger_to_right = false;
      }
    } else {
      t_new = t_mid - ratio*(t_mid - t_min);
      Real res_new = TempResidual(g, t_new, r);
      if (res_new < res_mid) {
        t_max = t_mid;
        t_mid = t_new;
        res_mid = res_new;
      } else {
        t_min = t_new;
        larger_to_right = true;
      }
    }
  }
  return NAN;
}

KOKKOS_INLINE_FUNCTION
Real TempBisect(const GRT &g, Real r, Real t_min, Real t_max) {
  Real res_min = TempResidual(g, t_min, r);
  Real res_max = TempResidual(g, t_max, r);
  if (fabs(res_min) < 1.0e-12) return t_min;
  if (fabs(res_max) < 1.0e-12) return t_max;
  if ((res_min < 0.0 && res_max < 0.0) || (res_min > 0.0 && res_max > 0.0)) return NAN;
  Real t_mid = 0.5*(t_min + t_max);
  for (int i = 0; i < 40; ++i) {
    t_mid = 0.5*(t_min + t_max);
    if (t_max - t_min < 1.0e-12) return t_mid;
    Real res_mid = TempResidual(g, t_mid, r);
    if (fabs(res_mid) < 1.0e-12) return t_mid;
    if ((res_mid < 0.0 && res_min < 0.0) || (res_mid > 0.0 && res_min > 0.0)) {
      t_min = t_mid;
      res_min = res_mid;
    } else {
      t_max = t_mid;
    }
  }
  return t_mid;
}

// Bondi primitives (rho, p, u~^i) at a Cartesian point (a = 0)
KOKKOS_INLINE_FUNCTION
void BondiPrim(const GRT &g, Real x, Real y, Real z, Real w[5]) {
  const Real r = sqrt(x*x + y*y + z*z);
  if (!(r > 1.0)) {
    w[0] = g.dex;
    w[1] = g.pex;
    w[2] = w[3] = w[4] = 0.0;
    return;
  }
  const Real tneg = TempMin(g, r, g.temp_min, g.temp_max);
  const Real temp = (r <= g.r_crit) ? TempBisect(g, r, g.temp_min, tneg)
                                    : TempBisect(g, r, tneg, g.temp_max);
  const Real rho = pow(temp/g.k_adi, g.n_adi);
  const Real ur = g.c1/(r*r*pow(temp, g.n_adi));
  Real u[4] = {0.0, ur*x/r, ur*y/r, ur*z/r};
  Real gl[4][4], gu[4][4];
  ComputeMetricAndInverse(x, y, z, false, 0.0, gl, gu);
  Real q = 0.0;
  for (int a = 1; a < 4; ++a) {
    for (int b = 1; b < 4; ++b) q += gl[a][b]*u[a]*u[b];
  }
  const Real bb = gl[0][1]*u[1] + gl[0][2]*u[2] + gl[0][3]*u[3];
  u[0] = (-bb - sqrt(fmax(bb*bb - gl[0][0]*(1.0 + q), 0.0)))/gl[0][0];
  w[0] = rho;
  w[1] = temp*rho;
  for (int a = 0; a < 3; ++a) w[2+a] = u[a+1] - gu[0][a+1]/gu[0][0]*u[0];
}

// solid angle of the rectangle {w = w0, u in [u1,u2], v in [v1,v2]} seen from the origin,
// signed with w0 (flux of x^/R^2 through the face oriented along +w)
KOKKOS_INLINE_FUNCTION
Real SolidAngle(Real w0, Real u1, Real u2, Real v1, Real v2) {
  const Real aw = fabs(w0);
  if (!(aw > 0.0)) return 0.0;
  auto F = [aw](Real u, Real v) { return atan(u*v/(aw*sqrt(aw*aw + u*u + v*v))); };
  const Real om = F(u2, v2) - F(u1, v2) - F(u2, v1) + F(u1, v1);
  return (w0 > 0.0) ? om : -om;
}

//----------------------------------------------------------------------------------------
// cell-centred metric helpers (from the ADM arrays)
struct CellMetric {
  Real g[3][3], gi[3][3], alpha, beta[3], sg;
};

KOKKOS_INLINE_FUNCTION
void LoadCell(const adm::ADM::ADM_vars &adm, int m, int k, int j, int i, CellMetric &c) {
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) c.g[a][b] = adm.g_dd(m, a, b, k, j, i);
    c.beta[a] = adm.beta_u(m, a, k, j, i);
  }
  c.alpha = adm.alpha(m, k, j, i);
  const Real det = adm::SpatialDet(c.g[0][0], c.g[0][1], c.g[0][2], c.g[1][1], c.g[1][2],
                                   c.g[2][2]);
  c.sg = sqrt(det);
  c.gi[0][0] = (c.g[1][1]*c.g[2][2] - c.g[1][2]*c.g[1][2])/det;
  c.gi[0][1] = (c.g[0][2]*c.g[1][2] - c.g[0][1]*c.g[2][2])/det;
  c.gi[0][2] = (c.g[0][1]*c.g[1][2] - c.g[0][2]*c.g[1][1])/det;
  c.gi[1][1] = (c.g[0][0]*c.g[2][2] - c.g[0][2]*c.g[0][2])/det;
  c.gi[1][2] = (c.g[0][1]*c.g[0][2] - c.g[0][0]*c.g[1][2])/det;
  c.gi[2][2] = (c.g[0][0]*c.g[1][1] - c.g[0][1]*c.g[0][1])/det;
  c.gi[1][0] = c.gi[0][1];
  c.gi[2][0] = c.gi[0][2];
  c.gi[2][1] = c.gi[1][2];
}

KOKKOS_INLINE_FUNCTION
Real Dot(const CellMetric &c, const Real a[3], const Real b[3]) {
  Real s = 0.0;
  for (int p = 0; p < 3; ++p) {
    for (int q = 0; q < 3; ++q) s += c.g[p][q]*a[p]*b[q];
  }
  return s;
}

// W, u^i, b^2 from u~^i and undensitised B^i
KOKKOS_INLINE_FUNCTION
void FluidB2(const CellMetric &c, const Real ut[3], const Real B[3], Real *pw, Real u[3],
             Real *pb2) {
  const Real W = sqrt(1.0 + Dot(c, ut, ut));
  Real v[3];
  for (int a = 0; a < 3; ++a) {
    u[a] = ut[a] - W*c.beta[a]/c.alpha;
    v[a] = ut[a]/W;
  }
  const Real bv = Dot(c, B, v);
  *pw = W;
  *pb2 = Dot(c, B, B)/(W*W) + bv*bv;
}

// covariant cross product: (a x b)_i = sqrt(gamma) [ijk] a^j b^k
KOKKOS_INLINE_FUNCTION
void CrossLow(const CellMetric &c, const Real a[3], const Real b[3], Real o[3]) {
  o[0] = c.sg*(a[1]*b[2] - a[2]*b[1]);
  o[1] = c.sg*(a[2]*b[0] - a[0]*b[2]);
  o[2] = c.sg*(a[0]*b[1] - a[1]*b[0]);
}

KOKKOS_INLINE_FUNCTION
void Raise(const CellMetric &c, const Real lo[3], Real up[3]) {
  for (int a = 0; a < 3; ++a) {
    up[a] = c.gi[a][0]*lo[0] + c.gi[a][1]*lo[1] + c.gi[a][2]*lo[2];
  }
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::ResistiveGRTests
void ProblemGenerator::ResistiveGRTests(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->pmhd == nullptr || pmbp->pdyngr == nullptr || pmbp->padm == nullptr ||
      pmbp->pcoord->coord_data.is_minkowski || !pmy_mesh_->three_d) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "resistive_gr needs 3D <mhd> on the dyngr path in Kerr-Schild"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  pgen_final_func = GRTFinal;
  user_hist_func = GRTHistory;
  pin_basename = pin->GetString("job", "basename");
  const std::string test = pin->GetString("problem", "test");
  if (test == "wald") {
    gt.type = kWald;
  } else if (test == "bondi_mono") {
    gt.type = kBondiMono;
  } else if (test == "split_mono") {
    gt.type = kSplitMono;
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<problem> test = '" << test << "' unknown" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  auto &coord = pmbp->pcoord->coord_data;
  resistive::ResistiveDynGR *pr = pmbp->pdyngr->presist;
  gt.spin = coord.bh_spin;
  gt.gm = pin->GetReal("mhd", "gamma");
  const Real dfloor = pin->GetOrAddReal("mhd", "dfloor", 0.0);
  gt.rho_atm = 10.0*dfloor;
  const Real texc = coord.bh_excise ? coord.texcise : 1.0;
  const Real dexc = coord.bh_excise ? coord.dexcise : dfloor;
  const Real dx = pmbp->pmb->mb_size.h_view(0).dx1;
  const Real rexc = (pr != nullptr && pr->excise) ? pr->rexc : coord.rexcise;
  gt.r_in = pin->GetOrAddReal("problem", "err_rin", rexc + 2.0*dx);
  gt.r_out = pin->GetOrAddReal("problem", "err_rout", (gt.type == kWald) ? 12.0 : 10.0);
  gt.b0 = pin->GetOrAddReal("problem", "b0", 1.0);
  gt.rho0 = pin->GetOrAddReal("problem", "rho0", 1.0e-4);
  gt.p0 = pin->GetOrAddReal("problem", "p0", 1.0e-6);
  gt.rpow = pin->GetOrAddReal("problem", "rpow", -1.5);
  gt.ppow = pin->GetOrAddReal("problem", "ppow", -2.5);
  gt.rf = pin->GetOrAddReal("problem", "r_flux", 5.0);
  gt.df = pin->GetOrAddReal("problem", "dr_flux", 1.0);
  gt.rom = pin->GetOrAddReal("problem", "r_omega", 5.0);
  gt.thom = pin->GetOrAddReal("problem", "th_omega", 0.25*M_PI);
  if (gt.type == kBondiMono) {
    if (gt.spin != 0.0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "bondi_mono needs <coord> a = 0" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    gt.k_adi = pin->GetReal("problem", "k_adi");
    gt.r_crit = pin->GetReal("problem", "r_crit");
    gt.n_adi = 1.0/(gt.gm - 1.0);
    gt.temp_min = 1.0e-10;
    gt.temp_max = 1.0e1;
    const Real ucsq = 1.0/(2.0*gt.r_crit);
    const Real uc = -sqrt(ucsq);
    const Real tc = gt.n_adi/(gt.n_adi + 1.0)*ucsq/(1.0 - (gt.n_adi + 3.0)*ucsq);
    gt.c1 = pow(tc, gt.n_adi)*uc*gt.r_crit*gt.r_crit;
    gt.c2 = (1.0 + (gt.n_adi + 1.0)*tc)*(1.0 + (gt.n_adi + 1.0)*tc)*
            (1.0 - 3.0/(2.0*gt.r_crit));
    gt.dex = dexc;
    gt.pex = dexc*texc;
    // B0 from sigma_ref = b^2/(rho h) at (r_sigma, 0, 0) (b^2 scales with B0^2)
    const Real sref = pin->GetReal("problem", "sigma_ref");
    const Real rs = pin->GetOrAddReal("problem", "r_sigma", 10.0);
    Real w[5];
    BondiPrim(gt, rs, 0.0, 0.0, w);
    Real gl[4][4], gu[4][4];
    ComputeMetricAndInverse(rs, 0.0, 0.0, false, 0.0, gl, gu);
    CellMetric c;
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) c.g[a][b] = gl[a+1][b+1];
      c.beta[a] = -gu[0][a+1]/gu[0][0];
    }
    c.alpha = 1.0/sqrt(-gu[0][0]);
    c.sg = sqrt(adm::SpatialDet(c.g[0][0], c.g[0][1], c.g[0][2], c.g[1][1], c.g[1][2],
                                c.g[2][2]));
    const Real B[3] = {1.0/(rs*rs*c.sg), 0.0, 0.0};  // B0 = 1
    Real W, u[3], b2;
    FluidB2(c, &w[2], B, &W, u, &b2);
    const Real rhoh = w[0] + gt.gm/(gt.gm - 1.0)*w[1];
    gt.b0 = sqrt(sref*rhoh/b2);
    if (global_variable::my_rank == 0) {
      std::printf("resistive_gr bondi_mono: B0 = %.12e (sigma %.3e at r = %.3f)\n",
                  gt.b0, sref, rs);
    }
  }
  if (gt.type == kSplitMono) {
    gt.sigma_norm = pin->GetOrAddReal("problem", "sigma_norm", 1.0e2);
    gt.sigma_pow = pin->GetOrAddReal("problem", "sigma_pow", -1.0);
    gt.rhomin = pin->GetOrAddReal("problem", "rhomin", 1.0e-6);
    gt.umin = pin->GetOrAddReal("problem", "umin", 1.0e-8);
    gt.a_norm = pin->GetOrAddReal("problem", "a_norm", 1.0);
    gt.r_r = pin->GetOrAddReal("problem", "r_ramp", 1.0);
    gt.rc = 10.0*(1.0 + sqrt(1.0 - gt.spin*gt.spin));
    gt.dex = dexc;
    gt.pex = dexc*texc;
  }
  if (gt.type == kWald) {
    gt.dex = dexc;
    gt.pex = dexc*texc;
  }

  // boundaries
  dirichlet = pin->GetOrAddBoolean("problem", "dirichlet", false);
  mirror_z = (gt.type == kSplitMono);
  bool usr = false;
  for (int f = 0; f < 6; ++f) usr = usr || (pmy_mesh_->mesh_bcs[f] == BoundaryFlag::user);
  if (mirror_z && (pmy_mesh_->mesh_bcs[BoundaryFace::inner_x3] != BoundaryFlag::user ||
                   pmy_mesh_->mesh_size.x3min != 0.0 || dirichlet)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "split_mono needs x3min = 0, ix3_bc = user (mirror), dirichlet = false"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (usr != (dirichlet || mirror_z)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "resistive_gr: user mesh BCs <=> <problem> dirichlet = true (or "
              << "split_mono)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (usr) {
    user_bcs_func = GRTBoundary;
    if (pr != nullptr) pr->user_bc_e = GRTBoundaryE;
  }

  pmbp->padm->SetADMVariables(pmbp);  // analytic KS metric (not in restart files)
  if (!restart) {
    SetExactState(pmbp, gt);
    if (dirichlet) SaveState(pmbp);
    return;
  }
  if (!dirichlet) return;
  // restart: rebuild the exact state without touching the restarted arrays
  auto *pmhd = pmbp->pmhd;
  auto bk_u = Kokkos::create_mirror(DevExeSpace(), pmhd->u0);
  auto bk_w = Kokkos::create_mirror(DevExeSpace(), pmhd->w0);
  auto bk_c = Kokkos::create_mirror(DevExeSpace(), pmhd->bcc0);
  auto bk_t = Kokkos::create_mirror(DevExeSpace(), pmbp->pdyngr->temperature);
  Kokkos::deep_copy(bk_u, pmhd->u0);
  Kokkos::deep_copy(bk_w, pmhd->w0);
  Kokkos::deep_copy(bk_c, pmhd->bcc0);
  Kokkos::deep_copy(bk_t, pmbp->pdyngr->temperature);
  DvceArray4D<Real> bkb[3], bke[3];
  DvceArray5D<Real> bk_emc;
  for (int d = 0; d < 3; ++d) {
    auto &src = (d == 0) ? pmhd->b0.x1f : (d == 1) ? pmhd->b0.x2f : pmhd->b0.x3f;
    bkb[d] = Kokkos::create_mirror(DevExeSpace(), src);
    Kokkos::deep_copy(bkb[d], src);
    if (pr != nullptr) {
      auto &se = (d == 0) ? pr->e0.x1f : (d == 1) ? pr->e0.x2f : pr->e0.x3f;
      bke[d] = Kokkos::create_mirror(DevExeSpace(), se);
      Kokkos::deep_copy(bke[d], se);
    }
  }
  if (pr != nullptr) {
    bk_emc = Kokkos::create_mirror(DevExeSpace(), pr->emc);
    Kokkos::deep_copy(bk_emc, pr->emc);
  }
  SetExactState(pmbp, gt);
  SaveState(pmbp);
  Kokkos::deep_copy(pmhd->u0, bk_u);
  Kokkos::deep_copy(pmhd->w0, bk_w);
  Kokkos::deep_copy(pmhd->bcc0, bk_c);
  Kokkos::deep_copy(pmbp->pdyngr->temperature, bk_t);
  Kokkos::deep_copy(pmhd->b0.x1f, bkb[0]);
  Kokkos::deep_copy(pmhd->b0.x2f, bkb[1]);
  Kokkos::deep_copy(pmhd->b0.x3f, bkb[2]);
  if (pr != nullptr) {
    Kokkos::deep_copy(pr->e0.x1f, bke[0]);
    Kokkos::deep_copy(pr->e0.x2f, bke[1]);
    Kokkos::deep_copy(pr->e0.x3f, bke[2]);
    Kokkos::deep_copy(pr->emc, bk_emc);
  }
}

namespace {

//----------------------------------------------------------------------------------------
// exact t = 0 state on all cells and faces (incl. ghosts)
void SetExactState(MeshBlockPack *pmbp, const GRT &g) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int n1 = nx1 + 2*indcs.ng, n2 = nx2 + 2*indcs.ng, n3 = nx3 + 2*indcs.ng;
  const int nmb = pmbp->nmb_thispack, nmb1 = nmb - 1;
  auto &size = pmbp->pmb->mb_size;
  resistive::ResistiveDynGR *pr = pmbp->pdyngr->presist;
  auto bf = pmbp->pmhd->b0;
  const GRT gg = g;

  // B~ faces
  if (g.type == kBondiMono) {
    par_for("grt_bmono", DevExeSpace(), 0, nmb1, 0, n3, 0, n2, 0, n1,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      auto &s = size.d_view(m);
      const Real xf = LeftEdgeX(i-is, nx1, s.x1min, s.x1max);
      const Real yf = LeftEdgeX(j-js, nx2, s.x2min, s.x2max);
      const Real zf = LeftEdgeX(k-ks, nx3, s.x3min, s.x3max);
      const Real xp = LeftEdgeX(i+1-is, nx1, s.x1min, s.x1max);
      const Real yp = LeftEdgeX(j+1-js, nx2, s.x2min, s.x2max);
      const Real zp = LeftEdgeX(k+1-ks, nx3, s.x3min, s.x3max);
      if (k < n3 && j < n2) {
        bf.x1f(m, k, j, i) = gg.b0*SolidAngle(xf, yf, yp, zf, zp)/(s.dx2*s.dx3);
      }
      if (k < n3 && i < n1) {
        bf.x2f(m, k, j, i) = gg.b0*SolidAngle(yf, zf, zp, xf, xp)/(s.dx3*s.dx1);
      }
      if (j < n2 && i < n1) {
        bf.x3f(m, k, j, i) = gg.b0*SolidAngle(zf, xf, xp, yf, yp)/(s.dx1*s.dx2);
      }
    });
  } else {
    DvceEdgeFld4D<Real> ln("grt_line", nmb, n3, n2, n1);
    par_for("grt_edges", DevExeSpace(), 0, nmb1, 0, n3, 0, n2, 0, n1,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      auto &s = size.d_view(m);
      const Real xf = LeftEdgeX(i-is, nx1, s.x1min, s.x1max);
      const Real yf = LeftEdgeX(j-js, nx2, s.x2min, s.x2max);
      const Real zf = LeftEdgeX(k-ks, nx3, s.x3min, s.x3max);
      const Real xv = CellCenterX(i-is, nx1, s.x1min, s.x1max);
      const Real yv = CellCenterX(j-js, nx2, s.x2min, s.x2max);
      const Real zv = CellCenterX(k-ks, nx3, s.x3min, s.x3max);
      if (i < n1) {
        ln.x1e(m, k, j, i) = (gg.type == kWald) ? WaldLine(gg, 0, xf, yf, zf, s.dx1)
                                                : MonoA(gg, 0, xv, yf, zf)*s.dx1;
      }
      if (j < n2) {
        ln.x2e(m, k, j, i) = (gg.type == kWald) ? WaldLine(gg, 1, xf, yf, zf, s.dx2)
                                                : MonoA(gg, 1, xf, yv, zf)*s.dx2;
      }
      if (k < n3) {
        ln.x3e(m, k, j, i) = (gg.type == kWald) ? WaldLine(gg, 2, xf, yf, zf, s.dx3)
                                                : MonoA(gg, 2, xf, yf, zv)*s.dx3;
      }
    });
    par_for("grt_faces", DevExeSpace(), 0, nmb1, 0, n3, 0, n2, 0, n1,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      auto &s = size.d_view(m);
      if (k < n3 && j < n2) {
        bf.x1f(m, k, j, i) = (ln.x3e(m, k, j+1, i) - ln.x3e(m, k, j, i) -
                              ln.x2e(m, k+1, j, i) + ln.x2e(m, k, j, i))/(s.dx2*s.dx3);
      }
      if (k < n3 && i < n1) {
        bf.x2f(m, k, j, i) = (ln.x1e(m, k+1, j, i) - ln.x1e(m, k, j, i) -
                              ln.x3e(m, k, j, i+1) + ln.x3e(m, k, j, i))/(s.dx3*s.dx1);
      }
      if (j < n2 && i < n1) {
        bf.x3f(m, k, j, i) = (ln.x2e(m, k, j, i+1) - ln.x2e(m, k, j, i) -
                              ln.x1e(m, k, j+1, i) + ln.x1e(m, k, j, i))/(s.dx1*s.dx2);
      }
    });
  }

  // E~ faces
  if (pr != nullptr) {
    auto ef = pr->e0;
    par_for("grt_efaces", DevExeSpace(), 0, nmb1, 0, n3, 0, n2, 0, n1,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      auto &s = size.d_view(m);
      if (gg.type != kWald) {
        if (k < n3 && j < n2) ef.x1f(m, k, j, i) = 0.0;
        if (k < n3 && i < n1) ef.x2f(m, k, j, i) = 0.0;
        if (j < n2 && i < n1) ef.x3f(m, k, j, i) = 0.0;
        return;
      }
      const Real xf = LeftEdgeX(i-is, nx1, s.x1min, s.x1max);
      const Real yf = LeftEdgeX(j-js, nx2, s.x2min, s.x2max);
      const Real zf = LeftEdgeX(k-ks, nx3, s.x3min, s.x3max);
      const Real xv = CellCenterX(i-is, nx1, s.x1min, s.x1max);
      const Real yv = CellCenterX(j-js, nx2, s.x2min, s.x2max);
      const Real zv = CellCenterX(k-ks, nx3, s.x3min, s.x3max);
      Real et[3];
      if (k < n3 && j < n2) {
        WaldE(gg, xf, yv, zv, et);
        ef.x1f(m, k, j, i) = isfinite(et[0]) ? et[0] : 0.0;
      }
      if (k < n3 && i < n1) {
        WaldE(gg, xv, yf, zv, et);
        ef.x2f(m, k, j, i) = isfinite(et[1]) ? et[1] : 0.0;
      }
      if (j < n2 && i < n1) {
        WaldE(gg, xv, yv, zf, et);
        ef.x3f(m, k, j, i) = isfinite(et[2]) ? et[2] : 0.0;
      }
    });
  }

  // fluid and bcc
  auto w0 = pmbp->pmhd->w0;
  auto bcc = pmbp->pmhd->bcc0;
  const Real gm1 = g.gm - 1.0;
  par_for("grt_cells", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    auto &s = size.d_view(m);
    const Real x = CellCenterX(i-is, nx1, s.x1min, s.x1max);
    const Real y = CellCenterX(j-js, nx2, s.x2min, s.x2max);
    const Real z = CellCenterX(k-ks, nx3, s.x3min, s.x3max);
    Real w[5] = {gg.dex, gg.pex, 0.0, 0.0, 0.0};
    if (gg.type == kBondiMono) {
      BondiPrim(gg, x, y, z, w);
    } else if (gg.type == kWald) {
      const Real r = fmax(RKS(gg.spin, x, y, z), 1.0);
      w[0] = gg.rho0*pow(r, gg.rpow);
      w[1] = gg.p0*pow(r, gg.ppow);
    } else {
      Real r, th;
      MonoKS(gg.spin, x, y, z, &r, &th);
      if (r > 1.0) {
        const Real f = pow(r/gg.rc, -gg.sigma_pow)/pow(r, 4.0)/gg.sigma_norm;
        w[0] = gg.rhomin + f;
        w[1] = gm1*(gg.umin + f);
      }
    }
    w0(m, IDN, k, j, i) = w[0];
    w0(m, IPR, k, j, i) = w[1];
    w0(m, IVX, k, j, i) = w[2];
    w0(m, IVY, k, j, i) = w[3];
    w0(m, IVZ, k, j, i) = w[4];
    bcc(m, IBX, k, j, i) = 0.5*(bf.x1f(m, k, j, i) + bf.x1f(m, k, j, i+1));
    bcc(m, IBY, k, j, i) = 0.5*(bf.x2f(m, k, j, i) + bf.x2f(m, k, j+1, i));
    bcc(m, IBZ, k, j, i) = 0.5*(bf.x3f(m, k, j, i) + bf.x3f(m, k+1, j, i));
  });
  pmbp->pdyngr->PrimToConInit(0, n1-1, 0, n2-1, 0, n3-1);
}

void SaveState(MeshBlockPack *pmbp) {
  auto *pmhd = pmbp->pmhd;
  resistive::ResistiveDynGR *pr = pmbp->pdyngr->presist;
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int n1 = indcs.nx1 + 2*indcs.ng, n2 = indcs.nx2 + 2*indcs.ng;
  const int n3 = indcs.nx3 + 2*indcs.ng, nmb = pmbp->nmb_thispack;
  sv_u = Kokkos::create_mirror(DevExeSpace(), pmhd->u0);
  sv_w = Kokkos::create_mirror(DevExeSpace(), pmhd->w0);
  sv_bcc = Kokkos::create_mirror(DevExeSpace(), pmhd->bcc0);
  Kokkos::deep_copy(sv_u, pmhd->u0);
  Kokkos::deep_copy(sv_w, pmhd->w0);
  Kokkos::deep_copy(sv_bcc, pmhd->bcc0);
  if (sv_b == nullptr) sv_b = new DvceFaceFld4D<Real>("grt_svb", nmb, n3, n2, n1);
  Kokkos::deep_copy(sv_b->x1f, pmhd->b0.x1f);
  Kokkos::deep_copy(sv_b->x2f, pmhd->b0.x2f);
  Kokkos::deep_copy(sv_b->x3f, pmhd->b0.x3f);
  if (pr != nullptr) {
    if (sv_e == nullptr) sv_e = new DvceFaceFld4D<Real>("grt_sve", nmb, n3, n2, n1);
    Kokkos::deep_copy(sv_e->x1f, pr->e0.x1f);
    Kokkos::deep_copy(sv_e->x2f, pr->e0.x2f);
    Kokkos::deep_copy(sv_e->x3f, pr->e0.x3f);
  }
  have_saved = true;
}

//----------------------------------------------------------------------------------------
// ghost cell/face outside the active range on a user mesh side ("any user side")
KOKKOS_INLINE_FUNCTION
bool Out(int idx, int lo, int hi, bool ul, bool uh) {
  return (idx < lo && ul) || (idx > hi && uh);
}

struct UserSides {
  bool l[3], h[3];
};

KOKKOS_INLINE_FUNCTION
UserSides Sides(const DualArray2D<BoundaryFlag> &bcs, int m) {
  UserSides u;
  for (int d = 0; d < 3; ++d) {
    u.l[d] = (bcs.d_view(m, 2*d) == BoundaryFlag::user);
    u.h[d] = (bcs.d_view(m, 2*d+1) == BoundaryFlag::user);
  }
  return u;
}

void GRTBoundary(Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke, ng = indcs.ng;
  const int n1 = indcs.nx1 + 2*ng, n2 = indcs.nx2 + 2*ng, n3 = indcs.nx3 + 2*ng;
  const int nmb1 = pmbp->nmb_thispack - 1;
  auto &bcs = pmbp->pmb->mb_bcs;
  auto u0 = pmbp->pmhd->u0;
  auto w0 = pmbp->pmhd->w0;
  auto bcc = pmbp->pmhd->bcc0;
  auto bf = pmbp->pmhd->b0;
  const int nvar = u0.extent_int(1), nw = w0.extent_int(1);
  if (mirror_z) {
    par_for("grt_mirror", DevExeSpace(), 0, nmb1, 0, ng-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      if (bcs.d_view(m, BoundaryFace::inner_x3) != BoundaryFlag::user) return;
      const int kg = ks - k - 1, ka = ks + k;
      for (int n = 0; n < nvar; ++n) {
        u0(m, n, kg, j, i) = (n == IM3) ? -u0(m, n, ka, j, i) : u0(m, n, ka, j, i);
      }
      for (int n = 0; n < nw; ++n) {
        w0(m, n, kg, j, i) = (n == IVZ) ? -w0(m, n, ka, j, i) : w0(m, n, ka, j, i);
      }
      bcc(m, IBX, kg, j, i) = bcc(m, IBX, ka, j, i);
      bcc(m, IBY, kg, j, i) = bcc(m, IBY, ka, j, i);
      bcc(m, IBZ, kg, j, i) = -bcc(m, IBZ, ka, j, i);
      bf.x1f(m, kg, j, i) = bf.x1f(m, ka, j, i);
      if (i == n1-1) bf.x1f(m, kg, j, i+1) = bf.x1f(m, ka, j, i+1);
      bf.x2f(m, kg, j, i) = bf.x2f(m, ka, j, i);
      if (j == n2-1) bf.x2f(m, kg, j+1, i) = bf.x2f(m, ka, j+1, i);
      bf.x3f(m, kg, j, i) = -bf.x3f(m, ka + 1, j, i);
    });
    return;
  }
  if (!have_saved) return;
  auto su = sv_u, sw = sv_w, sc = sv_bcc;
  auto sb = *sv_b;
  par_for("grt_dirichlet", DevExeSpace(), 0, nmb1, 0, n3, 0, n2, 0, n1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const UserSides s = Sides(bcs, m);
    const bool oi = Out(i, is, ie, s.l[0], s.h[0]), oj = Out(j, js, je, s.l[1], s.h[1]);
    const bool ok = Out(k, ks, ke, s.l[2], s.h[2]);
    if (k < n3 && j < n2 && i < n1 && (oi || oj || ok)) {
      for (int n = 0; n < nvar; ++n) u0(m, n, k, j, i) = su(m, n, k, j, i);
      for (int n = 0; n < nw; ++n) w0(m, n, k, j, i) = sw(m, n, k, j, i);
      for (int n = 0; n < 3; ++n) bcc(m, n, k, j, i) = sc(m, n, k, j, i);
    }
    if (k < n3 && j < n2 && (Out(i, is, ie+1, s.l[0], s.h[0]) || oj || ok)) {
      bf.x1f(m, k, j, i) = sb.x1f(m, k, j, i);
    }
    if (k < n3 && i < n1 && (oi || Out(j, js, je+1, s.l[1], s.h[1]) || ok)) {
      bf.x2f(m, k, j, i) = sb.x2f(m, k, j, i);
    }
    if (j < n2 && i < n1 && (oi || oj || Out(k, ks, ke+1, s.l[2], s.h[2]))) {
      bf.x3f(m, k, j, i) = sb.x3f(m, k, j, i);
    }
  });
}

void GRTBoundaryE(MeshBlockPack *pmbp) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke, ng = indcs.ng;
  const int n1 = indcs.nx1 + 2*ng, n2 = indcs.nx2 + 2*ng, n3 = indcs.nx3 + 2*ng;
  const int nmb1 = pmbp->nmb_thispack - 1;
  auto &bcs = pmbp->pmb->mb_bcs;
  auto ef = pmbp->pdyngr->presist->e0;
  if (mirror_z) {
    par_for("grt_mirror_e", DevExeSpace(), 0, nmb1, 0, ng-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      if (bcs.d_view(m, BoundaryFace::inner_x3) != BoundaryFlag::user) return;
      const int kg = ks - k - 1, ka = ks + k;
      ef.x1f(m, kg, j, i) = -ef.x1f(m, ka, j, i);
      if (i == n1-1) ef.x1f(m, kg, j, i+1) = -ef.x1f(m, ka, j, i+1);
      ef.x2f(m, kg, j, i) = -ef.x2f(m, ka, j, i);
      if (j == n2-1) ef.x2f(m, kg, j+1, i) = -ef.x2f(m, ka, j+1, i);
      ef.x3f(m, kg, j, i) = ef.x3f(m, ka + 1, j, i);
    });
    return;
  }
  if (!have_saved) return;
  auto se = *sv_e;
  par_for("grt_dirichlet_e", DevExeSpace(), 0, nmb1, 0, n3, 0, n2, 0, n1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const UserSides s = Sides(bcs, m);
    const bool oi = Out(i, is, ie, s.l[0], s.h[0]), oj = Out(j, js, je, s.l[1], s.h[1]);
    const bool ok = Out(k, ks, ke, s.l[2], s.h[2]);
    if (k < n3 && j < n2 && (Out(i, is, ie+1, s.l[0], s.h[0]) || oj || ok)) {
      ef.x1f(m, k, j, i) = se.x1f(m, k, j, i);
    }
    if (k < n3 && i < n1 && (oi || Out(j, js, je+1, s.l[1], s.h[1]) || ok)) {
      ef.x2f(m, k, j, i) = se.x2f(m, k, j, i);
    }
    if (j < n2 && i < n1 && (oi || oj || Out(k, ks, ke+1, s.l[2], s.h[2]))) {
      ef.x3f(m, k, j, i) = se.x3f(m, k, j, i);
    }
  });
}

//----------------------------------------------------------------------------------------
// Diagnostics over the active cells of this rank (summed/maxed over ranks by the caller)
enum DiagIdx {kDVol = 0, kDErrB, kDErrE, kDVolEB, kDEB, kDVolBdt, kDBdt, kDEgtB,
              kDErho, kDNrho, kDEur, kDNur, kDEb2, kDNb2, kDPem, kDPhi, kDFtth, kDFthp,
              kNDiag};

void Diagnostics(MeshBlockPack *pmbp, Real dsum[kNDiag], Real *divb_act,
                 const Real dt_prev) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmb = pmbp->nmb_thispack;
  const int nkji = nx3*nx2*nx1, nji = nx2*nx1;
  auto &size = pmbp->pmb->mb_size;
  resistive::ResistiveDynGR *pr = pmbp->pdyngr->presist;
  const bool hase = (pr != nullptr);
  const bool excise = hase && pr->excise;
  auto exc = excise ? pr->exc : DvceArray4D<int>("grt_noexc", 1, 1, 1, 1);
  auto adm = pmbp->padm->adm;
  auto w0 = pmbp->pmhd->w0;
  auto bf = pmbp->pmhd->b0;
  auto ef = hase ? pr->e0 : pmbp->pmhd->b0;
  const bool sv = have_saved;
  DvceFaceFld4D<Real> sb = sv ? *sv_b : pmbp->pmhd->b0;
  DvceFaceFld4D<Real> se = (sv && hase) ? *sv_e : ef;
  auto sw = sv ? sv_w : w0;
  auto sc = sv ? sv_bcc : pmbp->pmhd->bcc0;
  const bool hp = have_prev && dt_prev > 0.0;
  DvceFaceFld4D<Real> pb = hp ? *hb_prev : pmbp->pmhd->b0;
  const Real idt = hp ? 1.0/dt_prev : 0.0;
  const GRT g = gt;
  const Real rh = 1.0 + sqrt(1.0 - g.spin*g.spin);
  (void) rh;
  Kokkos::View<Real*> acc("grt_acc", kNDiag);
  Real dmax = 0.0;
  Kokkos::parallel_reduce("grt_diag", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
  KOKKOS_LAMBDA(const int idx, Real &mx) {
    const int m = idx/nkji;
    int rr = idx - m*nkji;
    const int k = rr/nji + ks;
    rr -= (k-ks)*nji;
    const int j = rr/nx1 + js;
    const int i = rr - (j-js)*nx1 + is;
    if (excise && exc(m, k, j, i) == 1) return;
    auto &s = size.d_view(m);
    const Real dv = s.dx1*s.dx2*s.dx3;
    const Real x = CellCenterX(i-is, nx1, s.x1min, s.x1max);
    const Real y = CellCenterX(j-js, nx2, s.x2min, s.x2max);
    const Real z = CellCenterX(k-ks, nx3, s.x3min, s.x3max);
    const Real r = RKS(g.spin, x, y, z);
    const Real R = sqrt(x*x + y*y + z*z);
    const Real divb = (bf.x1f(m, k, j, i+1) - bf.x1f(m, k, j, i))/s.dx1 +
                      (bf.x2f(m, k, j+1, i) - bf.x2f(m, k, j, i))/s.dx2 +
                      (bf.x3f(m, k+1, j, i) - bf.x3f(m, k, j, i))/s.dx3;
    mx = fmax(mx, fabs(divb));
    CellMetric c;
    LoadCell(adm, m, k, j, i, c);
    Real B[3], E[3], ut[3];
    B[0] = 0.5*(bf.x1f(m, k, j, i) + bf.x1f(m, k, j, i+1))/c.sg;
    B[1] = 0.5*(bf.x2f(m, k, j, i) + bf.x2f(m, k, j+1, i))/c.sg;
    B[2] = 0.5*(bf.x3f(m, k, j, i) + bf.x3f(m, k+1, j, i))/c.sg;
    for (int a = 0; a < 3; ++a) ut[a] = w0(m, IVX + a, k, j, i);
    Real W, u[3], b2;
    FluidB2(c, ut, B, &W, u, &b2);
    if (hase) {
      E[0] = 0.5*(ef.x1f(m, k, j, i) + ef.x1f(m, k, j, i+1))/c.sg;
      E[1] = 0.5*(ef.x2f(m, k, j, i) + ef.x2f(m, k, j+1, i))/c.sg;
      E[2] = 0.5*(ef.x3f(m, k, j, i) + ef.x3f(m, k+1, j, i))/c.sg;
    } else {
      // ideal: E = -v x B
      Real v[3] = {ut[0]/W, ut[1]/W, ut[2]/W}, el[3];
      CrossLow(c, v, B, el);
      for (int a = 0; a < 3; ++a) el[a] = -el[a];
      Raise(c, el, E);
    }
    const Real E2 = Dot(c, E, E), B2 = Dot(c, B, B), EB = Dot(c, E, B);
    if (hase && E2 > B2) Kokkos::atomic_add(&acc(kDEgtB), 1.0);
    const bool shell = (r > g.r_in && r < g.r_out);
    if (shell && sv) {
      Kokkos::atomic_add(&acc(kDVol), dv);
      const Real eb = fabs(bf.x1f(m, k, j, i) - sb.x1f(m, k, j, i)) +
                      fabs(bf.x2f(m, k, j, i) - sb.x2f(m, k, j, i)) +
                      fabs(bf.x3f(m, k, j, i) - sb.x3f(m, k, j, i));
      Kokkos::atomic_add(&acc(kDErrB), eb*dv);
      if (hase) {
        const Real ee = fabs(ef.x1f(m, k, j, i) - se.x1f(m, k, j, i)) +
                        fabs(ef.x2f(m, k, j, i) - se.x2f(m, k, j, i)) +
                        fabs(ef.x3f(m, k, j, i) - se.x3f(m, k, j, i));
        Kokkos::atomic_add(&acc(kDErrE), ee*dv);
      }
      if (g.type == kBondiMono) {
        Real Bx[3], utx[3];
        for (int a = 0; a < 3; ++a) {
          Bx[a] = sc(m, a, k, j, i)/c.sg;
          utx[a] = sw(m, IVX + a, k, j, i);
        }
        Real Wx, ux[3], b2x;
        FluidB2(c, utx, Bx, &Wx, ux, &b2x);
        const Real ur = (x*u[0] + y*u[1] + z*u[2])/R;
        const Real urx = (x*ux[0] + y*ux[1] + z*ux[2])/R;
        const Real rhox = sw(m, IDN, k, j, i);
        Kokkos::atomic_add(&acc(kDErho), fabs(w0(m, IDN, k, j, i) - rhox)*dv);
        Kokkos::atomic_add(&acc(kDNrho), fabs(rhox)*dv);
        Kokkos::atomic_add(&acc(kDEur), fabs(ur - urx)*dv);
        Kokkos::atomic_add(&acc(kDNur), fabs(urx)*dv);
        Kokkos::atomic_add(&acc(kDEb2), fabs(b2 - b2x)*dv);
        Kokkos::atomic_add(&acc(kDNb2), fabs(b2x)*dv);
      }
    }
    if (r > 3.0 && r < 12.0) {
      if (w0(m, IDN, k, j, i) > g.rho_atm && B2 > 0.0) {
        Kokkos::atomic_add(&acc(kDVolEB), dv);
        Kokkos::atomic_add(&acc(kDEB), fabs(EB)/B2*dv);
      }
      if (hp) {
        Kokkos::atomic_add(&acc(kDVolBdt), dv);
        const Real d = fabs(bf.x1f(m, k, j, i) - pb.x1f(m, k, j, i)) +
                       fabs(bf.x2f(m, k, j, i) - pb.x2f(m, k, j, i)) +
                       fabs(bf.x3f(m, k, j, i) - pb.x3f(m, k, j, i));
        Kokkos::atomic_add(&acc(kDBdt), d*idt*dv);
      }
    }
    if (g.type == kSplitMono) {
      if (fabs(R - g.rf) <= 0.5*g.df) {
        // Killing energy current J^i = sqrt(-g) (-T^i_t), EM part (Heaviside-Lorentz)
        Real Sl[3], S[3];
        CrossLow(c, E, B, Sl);
        Raise(c, Sl, S);
        Real Eb = 0.0, Bb = 0.0, Sb = 0.0;
        Real El[3], Bl[3];
        for (int a = 0; a < 3; ++a) {
          El[a] = c.g[a][0]*E[0] + c.g[a][1]*E[1] + c.g[a][2]*E[2];
          Bl[a] = c.g[a][0]*B[0] + c.g[a][1]*B[1] + c.g[a][2]*B[2];
          Eb += El[a]*c.beta[a];
          Bb += Bl[a]*c.beta[a];
          Sb += Sl[a]*c.beta[a];
        }
        Real jr = 0.0, br = 0.0;
        const Real xs[3] = {x/R, y/R, z/R};
        Real bt[3] = {B[0]*c.sg, B[1]*c.sg, B[2]*c.sg};
        for (int a = 0; a < 3; ++a) {
          const Real J = c.alpha*c.sg*(c.alpha*S[a] - c.beta[a]*(E2 + B2) +
                         c.beta[a]*Sb/c.alpha + E[a]*Eb + B[a]*Bb);
          jr += J*xs[a];
          br += bt[a]*xs[a];
        }
        Kokkos::atomic_add(&acc(kDPem), jr*dv/g.df);
        Kokkos::atomic_add(&acc(kDPhi), br*dv/g.df);
      }
      const Real th = acos(fmin(fmax(z/r, -1.0), 1.0));
      if (fabs(r - g.rom) <= s.dx1 && fabs(th - g.thom) <= s.dx1/g.rom) {
        const Real ph = atan2(r*y - g.spin*x, g.spin*y + r*x);
        const Real dth[3] = {(r*cos(ph) - g.spin*sin(ph))*cos(th),
                             (r*sin(ph) + g.spin*cos(ph))*cos(th), -r*sin(th)};
        const Real dph[3] = {-y, x, 0.0};
        // F_ij = sqrt(gamma) [ijk] B^k, F_ti = -(alpha E_i + beta^j F_ij)
        Real F[3][3];
        F[0][0] = F[1][1] = F[2][2] = 0.0;
        F[0][1] = c.sg*B[2];
        F[1][2] = c.sg*B[0];
        F[2][0] = c.sg*B[1];
        F[1][0] = -F[0][1];
        F[2][1] = -F[1][2];
        F[0][2] = -F[2][0];
        Real El[3];
        for (int a = 0; a < 3; ++a) {
          El[a] = c.g[a][0]*E[0] + c.g[a][1]*E[1] + c.g[a][2]*E[2];
        }
        Real ftth = 0.0, fthp = 0.0;
        for (int a = 0; a < 3; ++a) {
          Real bfa = 0.0;
          for (int b = 0; b < 3; ++b) {
            bfa += c.beta[b]*F[a][b];
            fthp += F[a][b]*dth[a]*dph[b];
          }
          ftth += -(c.alpha*El[a] + bfa)*dth[a];
        }
        Kokkos::atomic_add(&acc(kDFtth), ftth);
        Kokkos::atomic_add(&acc(kDFthp), fthp);
      }
    }
  }, Kokkos::Max<Real>(dmax));
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), acc);
  for (int n = 0; n < kNDiag; ++n) dsum[n] = h(n);
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, dsum, kNDiag, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &dmax, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  *divb_act = dmax;
}

//----------------------------------------------------------------------------------------
// b^2/(rho h) decade counts (active, non-excised, rho > rho_atm), decades -3..5
constexpr int kNDec = 8;
void SigmaDecades(MeshBlockPack *pmbp, Real cnt[kNDec]) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmb = pmbp->nmb_thispack, nkji = nx3*nx2*nx1, nji = nx2*nx1;
  resistive::ResistiveDynGR *pr = pmbp->pdyngr->presist;
  const bool excise = (pr != nullptr) && pr->excise;
  auto exc = excise ? pr->exc : DvceArray4D<int>("grt_noexc", 1, 1, 1, 1);
  auto adm = pmbp->padm->adm;
  auto w0 = pmbp->pmhd->w0;
  auto bf = pmbp->pmhd->b0;
  const GRT g = gt;
  Kokkos::View<Real*> acc("grt_dec", kNDec);
  par_for("grt_sigdec", DevExeSpace(), 0, nmb*nkji - 1, KOKKOS_LAMBDA(const int idx) {
    const int m = idx/nkji;
    int rr = idx - m*nkji;
    const int k = rr/nji + ks;
    rr -= (k-ks)*nji;
    const int j = rr/nx1 + js;
    const int i = rr - (j-js)*nx1 + is;
    if (excise && exc(m, k, j, i) == 1) return;
    const Real rho = w0(m, IDN, k, j, i);
    if (!(rho > g.rho_atm)) return;
    CellMetric c;
    LoadCell(adm, m, k, j, i, c);
    Real B[3], ut[3];
    B[0] = 0.5*(bf.x1f(m, k, j, i) + bf.x1f(m, k, j, i+1))/c.sg;
    B[1] = 0.5*(bf.x2f(m, k, j, i) + bf.x2f(m, k, j+1, i))/c.sg;
    B[2] = 0.5*(bf.x3f(m, k, j, i) + bf.x3f(m, k+1, j, i))/c.sg;
    for (int a = 0; a < 3; ++a) ut[a] = w0(m, IVX + a, k, j, i);
    Real W, u[3], b2;
    FluidB2(c, ut, B, &W, u, &b2);
    const Real sig = b2/(rho + g.gm/(g.gm - 1.0)*w0(m, IPR, k, j, i));
    const int d = static_cast<int>(fmin(fmax(floor(log10(fmax(sig, 1.0e-300))) + 3.0,
                                              0.0), kNDec - 1.0));
    Kokkos::atomic_add(&acc(d), 1.0);
  });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), acc);
  for (int n = 0; n < kNDec; ++n) cnt[n] = h(n);
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, cnt, kNDec, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
}

//----------------------------------------------------------------------------------------
//! GR2a(ii)/GR3 normalised div B (07 v2.22): max over active cells of |div B~| dx_min,
//! divided by the max |B~| over the faces of active cells.
Real NormDivB(MeshBlockPack *pmbp) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;
  resistive::ResistiveDynGR *pr = pmbp->pdyngr->presist;
  const bool excise = (pr != nullptr) && pr->excise;
  auto exc = excise ? pr->exc : DvceArray4D<int>("grt_noexc", 1, 1, 1, 1);
  auto b1 = pmbp->pmhd->b0.x1f, b2 = pmbp->pmhd->b0.x2f, b3 = pmbp->pmhd->b0.x3f;
  Real dm = 0.0, bm = 0.0;
  Kokkos::parallel_reduce("grt_divbn",
      Kokkos::MDRangePolicy<Kokkos::Rank<4>>(DevExeSpace(), {0, ks, js, is},
                                             {nmb, ke + 1, je + 1, ie + 1}),
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, Real &a, Real &b) {
    if (excise && exc(m, k, j, i) == 1) return;
    auto &s = size.d_view(m);
    const Real dv = (b1(m, k, j, i+1) - b1(m, k, j, i))/s.dx1 +
                    (b2(m, k, j+1, i) - b2(m, k, j, i))/s.dx2 +
                    (b3(m, k+1, j, i) - b3(m, k, j, i))/s.dx3;
    a = fmax(a, fabs(dv)*fmin(s.dx1, fmin(s.dx2, s.dx3)));
    b = fmax(b, fmax(fmax(fabs(b1(m, k, j, i)), fabs(b1(m, k, j, i+1))),
                     fmax(fmax(fabs(b2(m, k, j, i)), fabs(b2(m, k, j+1, i))),
                          fmax(fabs(b3(m, k, j, i)), fabs(b3(m, k+1, j, i))))));
  }, Kokkos::Max<Real>(dm), Kokkos::Max<Real>(bm));
#if MPI_PARALLEL_ENABLED
  Real mx[2] = {dm, bm};
  MPI_Allreduce(MPI_IN_PLACE, mx, 2, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  dm = mx[0];
  bm = mx[1];
#endif
  return (bm > 0.0) ? dm/bm : 0.0;
}

//----------------------------------------------------------------------------------------
void GRTHistory(HistoryData *pdata, Mesh *pm) {
  const char *lab[kNHist] = {"Qact", "qacc0", "qacc1", "qres", "qmax", "qabs",
                              "divb_a", "divb", "errB", "errE", "EdotB", "dBdt", "nEgtB",
                              "erho", "eur", "eb2", "Pem", "OmF", "PhiH", "divbn"};
  pdata->nhist = kNHist;
  for (int n = 0; n < kNHist; ++n) pdata->label[n] = lab[n];
  MeshBlockPack *pmbp = pm->pmb_pack;
  resistive::ResistiveDynGR *pr = pmbp->pdyngr->presist;
  Real q = 0.0, qabs = 0.0, qmax = 0.0, qa[2] = {0.0, 0.0}, res = 0.0, qbud = 0.0;
  if (pr != nullptr) {
    pr->ActiveCharge(&q, &qabs, &qmax);
    qbud = pr->QCBudget(q, qabs);
    // GR2a(iii) budget at this output (the history has no free columns)
    if (pr->qc_mode > 0 && global_variable::my_rank == 0) {
      std::string fn = pin_basename + ".qbud.txt";
      FILE *fb = std::fopen(fn.c_str(), qbud_header ? "a" : "w");
      if (fb != nullptr) {
        if (!qbud_header) {
          std::fprintf(fb, "# time cycle Qact qabs Q0 sum_phi_out sum_phi_exc "
                       "sum_abs_phi_out sum_abs_phi_exc qbud\n");
        }
        std::fprintf(fb, "%.16e %d %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.6e\n",
                     pm->time, pm->ncycle, q, qabs, pr->qc_q0, pr->qc_phi_int[0],
                     pr->qc_phi_int[1], pr->qc_phi_abs[0], pr->qc_phi_abs[1], qbud);
        std::fclose(fb);
      }
    }
    qbud_header = true;
    qa[0] = pr->qacc[0];
    qa[1] = pr->qacc[1];
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, qa, 2, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
    const Real inv = q + qa[0] + qa[1];
    if (hist_first) {
      iref = inv;
      qmax0 = qmax;
      if (global_variable::my_rank == 0) {
        std::printf("resistive_gr: t = %.6e max|q~| = %.6e (first history output)\n",
                    pm->time, qmax);
      }
    }
    const Real nrm = fmax(fmax(fabs(q), fmax(fabs(qa[0]), fabs(qa[1]))), qabs);
    res = (nrm > 0.0) ? (inv - iref)/nrm : 0.0;
  }
  hist_first = false;
  Real d[kNDiag], divb_a;
  Diagnostics(pmbp, d, &divb_a, pm->time - t_prev);
  const Real divb = resistive::MaxDivB(pmbp, pmbp->pmhd->b0);
  // B snapshot for dB~/dt
  auto &indcs = pm->mb_indcs;
  if (hb_prev == nullptr) {
    hb_prev = new DvceFaceFld4D<Real>("grt_hbp", pmbp->nmb_thispack,
                                      indcs.nx3 + 2*indcs.ng, indcs.nx2 + 2*indcs.ng,
                                      indcs.nx1 + 2*indcs.ng);
  }
  Kokkos::deep_copy(hb_prev->x1f, pmbp->pmhd->b0.x1f);
  Kokkos::deep_copy(hb_prev->x2f, pmbp->pmhd->b0.x2f);
  Kokkos::deep_copy(hb_prev->x3f, pmbp->pmhd->b0.x3f);
  have_prev = true;
  t_prev = pm->time;
  auto rat = [](Real a, Real b) { return (b > 0.0) ? a/b : 0.0; };
  const Real rh = 1.0 + sqrt(1.0 - gt.spin*gt.spin);
  const Real omh = gt.spin/(2.0*rh);
  const Real divbn = NormDivB(pmbp);
  Real v[kNHist] = {q, qa[0], qa[1], res, qmax, qabs, divb_a, divb,
                rat(d[kDErrB], d[kDVol]), rat(d[kDErrE], d[kDVol]),
                rat(d[kDEB], d[kDVolEB]), rat(d[kDBdt], d[kDVolBdt]), d[kDEgtB],
                rat(d[kDErho], d[kDNrho]), rat(d[kDEur], d[kDNur]),
                rat(d[kDEb2], d[kDNb2]), d[kDPem],
                (omh > 0.0) ? rat(d[kDFtth], d[kDFthp])/omh : 0.0, d[kDPhi], divbn};
  // everything is global already: rank 0 only (the history writer sums over ranks)
  for (int n = 0; n < kNHist; ++n) {
    pdata->hdata[n] = (global_variable::my_rank == 0) ? v[n] : 0.0;
  }
}

//----------------------------------------------------------------------------------------
void DumpState(ParameterInput *pin, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nmhd = pmbp->pmhd->nmhd + pmbp->pmhd->nscalars;
  auto u0 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), pmbp->pmhd->u0);
  auto b1 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), pmbp->pmhd->b0.x1f);
  auto b2 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), pmbp->pmhd->b0.x2f);
  auto b3 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), pmbp->pmhd->b0.x3f);
  resistive::ResistiveDynGR *pr = pmbp->pdyngr->presist;
  const bool hase = (pr != nullptr);
  auto e1 = Kokkos::create_mirror_view_and_copy(HostMemSpace(),
                                                hase ? pr->e0.x1f : pmbp->pmhd->b0.x1f);
  auto e2 = Kokkos::create_mirror_view_and_copy(HostMemSpace(),
                                                hase ? pr->e0.x2f : pmbp->pmhd->b0.x2f);
  auto e3 = Kokkos::create_mirror_view_and_copy(HostMemSpace(),
                                                hase ? pr->e0.x3f : pmbp->pmhd->b0.x3f);
  std::string fname = pin->GetString("job", "basename") + ".state." +
                      std::to_string(global_variable::my_rank) + ".txt";
  FILE *fp = std::fopen(fname.c_str(), "w");
  for (int m = 0; m < pmbp->nmb_thispack; ++m) {
    auto &lloc = pm->lloc_eachmb[pmbp->gids + m];
    for (int k = 0; k < indcs.nx3; ++k) {
      for (int j = 0; j < indcs.nx2; ++j) {
        for (int i = 0; i < indcs.nx1; ++i) {
          const int64_t gi = lloc.lx1*indcs.nx1 + i;
          const int64_t gj = lloc.lx2*indcs.nx2 + j;
          const int64_t gk = lloc.lx3*indcs.nx3 + k;
          std::fprintf(fp, "%" PRId64 " %" PRId64 " %" PRId64, gk, gj, gi);
          const int kk = k + ks, jj = j + js, ii = i + is;
          for (int n = 0; n < nmhd; ++n) std::fprintf(fp, " %a", u0(m, n, kk, jj, ii));
          std::fprintf(fp, " %a %a %a", b1(m, kk, jj, ii), b2(m, kk, jj, ii),
                       b3(m, kk, jj, ii));
          if (hase) {
            std::fprintf(fp, " %a %a %a", e1(m, kk, jj, ii), e2(m, kk, jj, ii),
                         e3(m, kk, jj, ii));
          }
          std::fprintf(fp, "\n");
        }
      }
    }
  }
  std::fclose(fp);
}

void GRTFinal(ParameterInput *pin, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  if (pin->GetOrAddBoolean("problem", "dump_state", false)) DumpState(pin, pm);
  resistive::ResistiveDynGR *pr = pmbp->pdyngr->presist;
  Real d[kNDiag], divb_a, cnt[kNDec];
  Diagnostics(pmbp, d, &divb_a, 0.0);
  SigmaDecades(pmbp, cnt);
  Real q = 0.0, qabs = 0.0, qmax = 0.0;
  if (pr != nullptr) pr->ActiveCharge(&q, &qabs, &qmax);
  const Real divb = resistive::MaxDivB(pmbp, pmbp->pmhd->b0);
  // release static device views before Kokkos::finalize
  sv_u = DvceArray5D<Real>();
  sv_w = DvceArray5D<Real>();
  sv_bcc = DvceArray5D<Real>();
  delete sv_b;
  delete sv_e;
  delete hb_prev;
  sv_b = sv_e = hb_prev = nullptr;
  have_saved = false;
  have_prev = false;
  if (global_variable::my_rank != 0) return;
  std::string fname = pin->GetString("job", "basename") + ".grtest.dat";
  FILE *fp = std::fopen(fname.c_str(), "w");
  if (fp == nullptr) return;
  auto rat = [](Real a, Real b) { return (b > 0.0) ? a/b : 0.0; };
  std::fprintf(fp, "test %s\n", pin->GetString("problem", "test").c_str());
  std::fprintf(fp, "resistive %d\n", (pr != nullptr) ? 1 : 0);
  std::fprintf(fp, "time %.16e\ncycle %d\n", pm->time, pm->ncycle);
  std::fprintf(fp, "nx1 %d\n", pm->mesh_indcs.nx1);
  std::fprintf(fp, "r_in %.16e\nr_out %.16e\n", gt.r_in, gt.r_out);
  std::fprintf(fp, "errB %.16e\nerrE %.16e\n", rat(d[kDErrB], d[kDVol]),
               rat(d[kDErrE], d[kDVol]));
  std::fprintf(fp, "erho %.16e\neur %.16e\neb2 %.16e\n", rat(d[kDErho], d[kDNrho]),
               rat(d[kDEur], d[kDNur]), rat(d[kDEb2], d[kDNb2]));
  std::fprintf(fp, "EdotB %.16e\nnEgtB %.0f\n", rat(d[kDEB], d[kDVolEB]), d[kDEgtB]);
  std::fprintf(fp, "divb_active %.16e\ndivb_all %.16e\n", divb_a, divb);
  std::fprintf(fp, "divb_norm %.16e\n", NormDivB(pmbp));
  std::fprintf(fp, "qmax %.16e\nqmax0 %.16e\nQact %.16e\nqabs %.16e\n", qmax, qmax0, q,
               qabs);
  std::fprintf(fp, "sigma_decades_from_1e-3");
  for (int n = 0; n < kNDec; ++n) std::fprintf(fp, " %.0f", cnt[n]);
  std::fprintf(fp, "\n");
  std::fclose(fp);
}

}  // namespace
