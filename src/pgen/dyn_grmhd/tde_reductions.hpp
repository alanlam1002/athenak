#ifndef PGEN_DYN_GRMHD_TDE_REDUCTIONS_HPP_
#define PGEN_DYN_GRMHD_TDE_REDUCTIONS_HPP_
//========================================================================================
//! \file tde_reductions.hpp
//! \brief Included by dyngr_tov.cpp. In-run diagnostics for the TDE runs, written by
//! <outputN> file_type = red (outputs/user_reduction.cpp), variable = one of
//!   tde_moments  research R-297: mass multipoles, their momentum-based first time
//!                derivatives, the current quadrupole, linear and angular momentum, about
//!                the hole (H) and about the stellar centroid (C);
//!   tde_tier1    research R-298 Tier 1: compression/heating, bookkeeping and bound scalars;
//!   tde_dmde     research R-298 Tier 2 item 4: dM/dE, dM/dE_B, (E, l_z), (E, cos iota);
//!   tde_spin     research R-299 2(b): J_spin in four regions (balls 1/2/4 M, rho > 1e-3 rho_max);
//!   tde_spin_core R-302 6(b)/R-304 P5: the same in rho > 1e-2 and 1e-1 rho_max within 4 M (the remnant's body);
//!   tde_ham      the CFC Hamiltonian constraint with xCFC / kcfc / kcfc_bg Ahat (user 2026-12-03;
//!                on <cfc> kerr_background its Kerr form, K-034);
//!   tde_lag      research R-304 P4(a): the remnant's Hill sphere, L1/L2 plane fluxes and masses;
//!   tde_stream   research R-304 P9(a): the stream's thickness profile H_z(r), bound/unbound.
//! Off unless such an output block exists. Diagnostic only: everything here READS u0, w0,
//! the ADM metric and the excision mask (no write to any solution array, no C2P, no
//! exchange), so the solution is bitwise the same with the outputs on or off.
//! Every cell sum is fixred::FixSum (utils/fix_reduce.hpp): exact fixed-point limbs, the
//! same bits for any rank count or reduction order, so a restart reproduces each series
//! bitwise. Every max/argmax is exact (fixred::ArgMax, ties to the smallest (gid, k, j, i)).
//!
//! Conventions (source: dyngr_tov.cpp:1824-1844, the hist_flux columns, and tde_dmde.py):
//!  - D = u0(IDN) = sqrt(gamma) rho W, S_i = u0(IM1..3) = sqrt(gamma) S_i (covariant),
//!    tau = u0(IEN); cell volume dV = dx1 dx2 dx3 (coordinate), so D dV is rest mass.
//!  - hole frame (comoving gauge): x_BH = CFC::BHPosition(t) (cfc.hpp:847), f =
//!    padm->frame_vel_u (= xidot, the frame's velocity carried by the stored shift beta'),
//!    beta_H = beta' - f; positions X = x' - x_BH; velocities v^i = alpha u~^i/W - beta_H^i
//!    (u~^i = w0(IVX..IVZ), W = sqrt(1 + g_ij u~^i u~^j)): the coordinate velocity in the
//!    frame where the hole is at rest (x = x' + xi, beta = beta' - xidot: cfc.hpp:697-701).
//!  - u_i = S_i/(D h), h = 1 + Gamma/(Gamma-1) P/rho (ideal gas, <mhd> gamma);
//!    E = -u_t - 1 = alpha W - beta_H^i u_i - 1, E_B = h (alpha W - beta_H^i u_i) - 1
//!    (tde_dmde.py l. 14-15, 110, 170-172).
//!  - K/K0 = P/rho^Gamma / kappa (<problem> kappa); rho_c0 = <problem> rhoc.
//!  - excluded cells (reported as a mass column, never silently dropped): the excision mask
//!    (Coordinates::excision_floor), rho < <problem> red_rho_exclude (default 100 <mhd>
//!    dfloor), and with <mhd> atmosphere_zone (atmosphere_zone_shell) the cells within
//!    atmosphere_zone_radius (_shell_radius) of x_BH with rho < atmosphere_zone_rho
//!    (_shell_rho), i.e. the zone's reset gas.
//!  - the local region L (tde_moments, tde_tier1): |x' - x_m| < <problem> red_rloc
//!    (default 2.0) and rho > <problem> red_rholoc (default 0), about x_m = the position of
//!    rho_max over the non-excluded cells (a deterministic, state-only reference that follows
//!    the remnant after the frame's roll-back). In tde_moments the C-frame sums are taken
//!    relative to the region's own D-weighted centroid c and mean velocity v_c, found by a
//!    first pass relative to (x_m, v_m) (R-297 item 4: no total-minus-orbit cancellation);
//!    the residual first moments sum D (x-c), sum D (v-v_c) are output as the correction size.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "utils/fix_reduce.hpp"
#include "utils/finite_diff.hpp"
#include "eos/mass_closure.hpp"

namespace {

struct TDERedParams {
  bool init = false;
  Real gam = 5.0/3.0, kappa = 1.0, rhoc = 1.0;
  Real rho_excl = 0.0, zone_r = 0.0, zone_rho = 0.0, sh_r = 0.0, sh_rho = 0.0;
  Real rloc = 2.0, rholoc = 0.0;
  Real flux_r1 = 6.0, flux_r2 = 20.0, flux_dr = 2.0, mass_r = 6.0;
  Real hist_rcut = 3.0, hist_dE = 0.677/(16.4*16.4);
  Real spin_r[3] = {1.0, 2.0, 4.0};   // tde_spin balls (M) about x_m
  Real spin_rhofrac = 1.0e-3;         // tde_spin density region: rho > f rho_max, |x-x_m| < 4 M
  Real ham_rho = -1.0, ham_rexcl = 3.0;   // tde_ham: star rho cut (<0: 1e-3 rho_c), hole radius
  Real lag_r = 0.0, lag_disc = 2.0, lag_dw = 0.25;   // tde_lag: r_H override, disc/r_H, slab
  Real stream_rho = 0.0, stream_rexcl = 3.0, stream_rmin = 5.0, stream_rmax = 500.0;
  Real n0[3] = {0.0, 0.0, 1.0};      // the initial orbit's normal (tde_stream)
  Real spin_core[2] = {1.0e-2, 1.0e-1};   // tde_spin_core: rho > f rho_max within red_spin_r3
};
TDERedParams tde_red;

//! the per-cell quantities every reduction uses
struct TDECell {
  bool ok;                  // not excluded
  Real x[3], X[3], r;       // grid position, relative to x_BH, |X|
  Real dV, D, S[3], tau;    // densitized conserved variables (D dV = rest mass)
  Real rho, P, h, W, alpha;
  Real v[3];                // hole-frame coordinate velocity
  Real bH[3];               // hole-frame shift beta' - f
  Real K;                   // K/K0
  Real E, EB;               // -u_t - 1, -h u_t - 1
};

//! device-side access to the state (views copied by value into the kernels)
struct TDECellAccess {
  DvceArray5D<Real> u0, w0;
  AthenaTensor<Real, TensorSymm::NONE, 3, 0> alpha;
  AthenaTensor<Real, TensorSymm::NONE, 3, 1> beta_u;
  AthenaTensor<Real, TensorSymm::SYM2, 3, 2> g_dd;
  DvceArray4D<bool> exc;
  bool use_exc = false;
  DualArray1D<RegionSize> size;
  int is, js, ks, nx1, nx2, nx3;
  Real xb[3], fv[3];
  Real gam, kap, rexcl, zr, zrho, sr, srho;

  KOKKOS_INLINE_FUNCTION void Get(const int m, const int k, const int j, const int i,
                                  TDECell &c) const {
    const auto &sz = size.d_view(m);
    c.x[0] = CellCenterX(i - is, nx1, sz.x1min, sz.x1max);
    c.x[1] = CellCenterX(j - js, nx2, sz.x2min, sz.x2max);
    c.x[2] = CellCenterX(k - ks, nx3, sz.x3min, sz.x3max);
    for (int a = 0; a < 3; ++a) c.X[a] = c.x[a] - xb[a];
    c.r = sqrt(c.X[0]*c.X[0] + c.X[1]*c.X[1] + c.X[2]*c.X[2]);
    c.dV = sz.dx1*sz.dx2*sz.dx3;
    c.D = u0(m, IDN, k, j, i);
    c.S[0] = u0(m, IM1, k, j, i); c.S[1] = u0(m, IM2, k, j, i); c.S[2] = u0(m, IM3, k, j, i);
    c.tau = u0(m, IEN, k, j, i);
    c.rho = w0(m, IDN, k, j, i);
    c.P = w0(m, IPR, k, j, i);
    c.h = 1.0 + gam/(gam - 1.0)*c.P/c.rho;
    const Real ux = w0(m, IVX, k, j, i), uy = w0(m, IVY, k, j, i), uz = w0(m, IVZ, k, j, i);
    const Real usq = g_dd(m,0,0,k,j,i)*ux*ux + g_dd(m,1,1,k,j,i)*uy*uy
                   + g_dd(m,2,2,k,j,i)*uz*uz
                   + 2.0*(g_dd(m,0,1,k,j,i)*ux*uy + g_dd(m,0,2,k,j,i)*ux*uz
                          + g_dd(m,1,2,k,j,i)*uy*uz);
    c.W = sqrt(1.0 + usq);
    c.alpha = alpha(m, k, j, i);
    const Real aw = c.alpha/c.W;
    const Real uu[3] = {ux, uy, uz};
    for (int a = 0; a < 3; ++a) {
      c.bH[a] = beta_u(m, a, k, j, i) - fv[a];
      c.v[a] = aw*uu[a] - c.bH[a];
    }
    c.K = c.P/pow(c.rho, gam)/kap;
    // u_i = S_i/(D h): -u_t = alpha W - beta_H^i u_i
    Real bu = 0.0;
    if (c.D > 0.0) {
      for (int a = 0; a < 3; ++a) bu += c.bH[a]*c.S[a]/(c.D*c.h);
    }
    const Real ut = c.alpha*c.W - bu;
    c.E = ut - 1.0;
    c.EB = c.h*ut - 1.0;
    bool ex = !(c.rho >= rexcl) || !(c.D > 0.0);
    if (use_exc && exc(m, k, j, i)) ex = true;
    if (zr > 0.0 && c.r < zr && c.rho < zrho) ex = true;
    if (sr > 0.0 && c.r < sr && c.rho < srho) ex = true;
    c.ok = !ex;
  }
};

void TDEReductionInit(ParameterInput *pin) {
  tde_red.gam = pin->GetOrAddReal("mhd", "gamma", 5.0/3.0);
  tde_red.kappa = pin->DoesParameterExist("problem", "kappa") ?
                  pin->GetReal("problem", "kappa") : 1.0;
  tde_red.rhoc = pin->DoesParameterExist("problem", "rhoc") ?
                 pin->GetReal("problem", "rhoc") : 1.0;
  const Real dfloor = pin->DoesParameterExist("mhd", "dfloor") ?
                      pin->GetReal("mhd", "dfloor") : 0.0;
  tde_red.rho_excl = pin->GetOrAddReal("problem", "red_rho_exclude", 100.0*dfloor);
  if (pin->DoesParameterExist("mhd", "atmosphere_zone") &&
      pin->GetBoolean("mhd", "atmosphere_zone")) {
    tde_red.zone_r = pin->GetReal("mhd", "atmosphere_zone_radius");
    tde_red.zone_rho = pin->GetReal("mhd", "atmosphere_zone_rho");
    if (pin->DoesParameterExist("mhd", "atmosphere_zone_shell") &&
        pin->GetBoolean("mhd", "atmosphere_zone_shell")) {
      tde_red.sh_r = pin->DoesParameterExist("mhd", "atmosphere_zone_shell_radius") ?
                     pin->GetReal("mhd", "atmosphere_zone_shell_radius") : 2.0*tde_red.zone_r;
      tde_red.sh_rho = pin->GetReal("mhd", "atmosphere_zone_shell_rho");
    }
  }
  tde_red.rloc = pin->GetOrAddReal("problem", "red_rloc", 2.0);
  tde_red.rholoc = pin->GetOrAddReal("problem", "red_rholoc", 0.0);
  tde_red.flux_r1 = pin->GetOrAddReal("problem", "red_flux_r1", 6.0);
  tde_red.flux_r2 = pin->GetOrAddReal("problem", "red_flux_r2", 20.0);
  tde_red.flux_dr = pin->GetOrAddReal("problem", "red_flux_dr", 2.0);
  tde_red.mass_r = pin->GetOrAddReal("problem", "red_mass_r", 6.0);
  tde_red.hist_rcut = pin->GetOrAddReal("problem", "red_hist_rcut", 3.0);
  tde_red.spin_r[0] = pin->GetOrAddReal("problem", "red_spin_r1", 1.0);
  tde_red.spin_r[1] = pin->GetOrAddReal("problem", "red_spin_r2", 2.0);
  tde_red.spin_r[2] = pin->GetOrAddReal("problem", "red_spin_r3", 4.0);
  tde_red.spin_rhofrac = pin->GetOrAddReal("problem", "red_spin_rhofrac", 1.0e-3);
  tde_red.ham_rho = pin->GetOrAddReal("problem", "red_ham_rho_min", 1.0e-3*tde_red.rhoc);
  tde_red.ham_rexcl = pin->GetOrAddReal("problem", "red_ham_rexcl", 3.0);
  // R-304 keys: read without GetOrAdd (absent = default; the restart's parameter copy unchanged)
  auto rd = [&](const char *k, Real d) {
    return pin->DoesParameterExist("problem", k) ? pin->GetReal("problem", k) : d;
  };
  tde_red.lag_r = rd("red_lag_r", 0.0);
  tde_red.lag_disc = rd("red_lag_disc", 2.0);
  tde_red.lag_dw = rd("red_lag_dw", 0.25);
  tde_red.stream_rho = rd("red_stream_rho", 1.0e-8*tde_red.rhoc);
  tde_red.stream_rexcl = rd("red_stream_rexcl", 3.0);
  tde_red.stream_rmin = rd("red_stream_rmin", 5.0);
  tde_red.stream_rmax = rd("red_stream_rmax", 500.0);
  tde_red.spin_core[0] = rd("red_spin_core1", 1.0e-2);
  tde_red.spin_core[1] = rd("red_spin_core2", 1.0e-1);
  {  // the initial orbit's normal: (x_s - x_BH) x V at t = 0 from the deck (+z if absent)
    Real xs[3], V[3], n[3];
    const char *ax[3] = {"1", "2", "3"};
    for (int a = 0; a < 3; ++a) {
      const std::string q = ax[a];
      xs[a] = (pin->DoesParameterExist("problem", "star_center_x" + q) ?
               pin->GetReal("problem", "star_center_x" + q) : 0.0)
            - (pin->DoesParameterExist("cfc", "puncture_x" + q) ?
               pin->GetReal("cfc", "puncture_x" + q) : 0.0);
      V[a] = pin->DoesParameterExist("problem", "star_vel_x" + q) ?
             pin->GetReal("problem", "star_vel_x" + q) : 0.0;
    }
    n[0] = xs[1]*V[2] - xs[2]*V[1]; n[1] = xs[2]*V[0] - xs[0]*V[2];
    n[2] = xs[0]*V[1] - xs[1]*V[0];
    const Real nn = std::sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
    if (nn > 0.0) for (int a = 0; a < 3; ++a) tde_red.n0[a] = n[a]/nn;
  }
  {
    // R-310 as resolved (C-323): defaults = the B.1 TOV star's own surface (log `TOV INITIAL DATA`:
    // areal R* = 0.690799, M* = 7.46932e-5), r_t = R* (M_BH/M*)^(1/3) with M_BH = <cfc> puncture_mass.
    // (Before 2026-12-10 the defaults were 0.677 and 16.4; every row writes its dE.)
    const Real mbh = pin->DoesParameterExist("cfc", "puncture_mass") ?
                     pin->GetReal("cfc", "puncture_mass") : 1.0;
    const Real rs = pin->GetOrAddReal("problem", "red_rstar", 0.690799);
    const Real rt = pin->GetOrAddReal("problem", "red_rt", rs*std::cbrt(mbh/7.46932e-5));
    tde_red.hist_dE = rs/(rt*rt);
  }
  tde_red.init = true;
}

TDECellAccess TDEAccess(Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  TDECellAccess a;
  a.u0 = pmbp->pmhd->u0;
  a.w0 = pmbp->pmhd->w0;
  a.alpha = pmbp->padm->adm.alpha;
  a.beta_u = pmbp->padm->adm.beta_u;
  a.g_dd = pmbp->padm->adm.g_dd;
  a.use_exc = pmbp->pcoord->coord_data.bh_excise;
  a.exc = pmbp->pcoord->excision_floor;
  a.size = pmbp->pmb->mb_size;
  auto &indcs = pm->mb_indcs;
  a.is = indcs.is; a.js = indcs.js; a.ks = indcs.ks;
  a.nx1 = indcs.nx1; a.nx2 = indcs.nx2; a.nx3 = indcs.nx3;
  for (int q = 0; q < 3; ++q) { a.xb[q] = 0.0; a.fv[q] = pmbp->padm->frame_vel_u[q]; }
  if (pmbp->pcfc != nullptr) pmbp->pcfc->BHPosition(pm->time, a.xb);
  a.gam = tde_red.gam; a.kap = tde_red.kappa; a.rexcl = tde_red.rho_excl;
  a.zr = tde_red.zone_r; a.zrho = tde_red.zone_rho; a.sr = tde_red.sh_r;
  a.srho = tde_red.sh_rho;
  return a;
}

//! R-302 3(b): an in-run consistency guard against a recurrence of the fixred::ToReal overflow
//! (C-306): a WARNING on stdout (rank 0; never fatal, no column: the files' formats unchanged)
//! when a sum that must be >= 0 is negative or two exact sums of the same mass differ by more
//! than 1e-10 relative.
void RedWarn(const char *out, const char *what, Real a, Real b, Real t) {
  if (global_variable::my_rank != 0) return;
  std::cout << "### WARNING red " << out << " t=" << t << ": " << what << " (" << a << " vs "
            << b << ")" << std::endl;
}
void RedCheckEq(const char *out, const char *what, Real a, Real b, Real t) {
  const Real sc = std::max(std::fabs(a), std::fabs(b));
  if (!(std::fabs(a - b) <= 1.0e-10*sc)) RedWarn(out, what, a, b, t);
}
void RedCheckNonNeg(const char *out, const std::vector<std::string> &L,
                    const std::vector<Real> &V, Real t) {
  for (size_t n = 0; n < L.size() && n < V.size(); ++n) {
    const std::string &l = L[n];
    const bool mass = l.rfind("M", 0) == 0 || l.rfind("h", 0) == 0 || l.find("_M") != std::string::npos
                      || l.rfind("mcum", 0) == 0;
    if (mass && l.find("Mz") == std::string::npos && l.find("Mw") == std::string::npos
        && l.find("Mr") == std::string::npos && l.find("MK") == std::string::npos
        && !(V[n] >= 0.0)) {
      RedWarn(out, ("negative or NaN mass column " + l).c_str(), V[n], 0.0, t);
    }
  }
}

//! rho_max over the non-excluded cells and, at that cell, x' (3), v (3), K/K0 (exact)
bool TDERhoMaxCell(MeshBlockPack *pmbp, const TDECellAccess &A, Real &rmax, Real out[7]) {
  int64_t key;
  const bool found = fixred::ArgMax(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i) {
    TDECell c; A.Get(m, k, j, i, c);
    return c.ok ? c.rho : -Kokkos::Experimental::infinity<Real>::value;
  }, rmax, key);
  for (int n = 0; n < 7; ++n) out[n] = 0.0;
  if (!found) return false;
  auto gid = pmbp->pmb->mb_gid;
  fixred::FixSum<7>(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i, Real *t) {
    for (int n = 0; n < 7; ++n) t[n] = 0.0;
    if (fixred::CellKey(gid.d_view(m), k, j, i) != key) return;
    TDECell c; A.Get(m, k, j, i, c);
    t[0] = c.x[0]; t[1] = c.x[1]; t[2] = c.x[2];
    t[3] = c.v[0]; t[4] = c.v[1]; t[5] = c.v[2]; t[6] = c.K;
  }, out);
  return true;
}

//------------------------------------------------------------------------------------------
// tde_moments (R-297)
constexpr int kMomA = 7;     // pass A: the local region's centroid and mean velocity
constexpr int kMomB = 141;   // pass B: every moment (+ L_Dh, L_DhY_: the user's J_spin (S) bulk removal, 2026-12-09)

void MomentLabels(std::vector<std::string> &L) {
  const char *ax[3] = {"x", "y", "z"};
  const char *ij[6] = {"xx", "xy", "xz", "yy", "yz", "zz"};
  const char *ijk[10] = {"xxx", "xxy", "xxz", "xyy", "xyz", "xzz", "yyy", "yyz", "yzz", "zzz"};
  auto v3 = [&](const std::string &p) { for (auto a : ax) L.push_back(p + a); };
  auto t6 = [&](const std::string &p) { for (auto a : ij) L.push_back(p + a); };
  auto t10 = [&](const std::string &p) { for (auto a : ijk) L.push_back(p + a); };
  auto t9 = [&](const std::string &p) {
    for (auto a : ax) for (auto b : ax) L.push_back(p + a + b);
  };
  // reference points (not sums)
  v3("xBH_"); v3("xm_"); L.push_back("rho_m"); v3("xc_"); v3("vc_"); L.push_back("ovf");
  // H frame, global
  L.push_back("H_M"); L.push_back("H_Mexcl");
  v3("H_P_S_"); v3("H_P_Dv_"); v3("H_DX_");
  t6("H_I_"); t10("H_I3_"); t6("H_Id_D_"); t6("H_Id_S_"); t10("H_I3d_D_"); t10("H_I3d_S_");
  t9("H_Jq_D_"); v3("H_J_S_"); v3("H_L_D_");
  // C frame, global
  v3("CG_J_S_"); v3("CG_L_D_");
  // C frame, local region L
  L.push_back("L_M"); v3("L_corr_DY_"); v3("L_corr_Du_"); v3("L_P_S_");
  t6("L_I_"); t10("L_I3_"); t6("L_Id_D_"); t10("L_I3d_D_"); t9("L_Jq_D_");
  v3("L_Jspin_D_"); v3("L_Jspin_S_");
  L.push_back("L_Dh"); v3("L_DhY_");
}

KOKKOS_INLINE_FUNCTION void Cross(const Real *a, const Real *b, Real *o) {
  o[0] = a[1]*b[2] - a[2]*b[1]; o[1] = a[2]*b[0] - a[0]*b[2]; o[2] = a[0]*b[1] - a[1]*b[0];
}

//! the symmetric pieces: I (6), I3 (10), Id from w (6), I3d from w (10)
KOKKOS_INLINE_FUNCTION int Sym2(Real *t, int n, const Real m, const Real *X) {
  t[n++] = m*X[0]*X[0]; t[n++] = m*X[0]*X[1]; t[n++] = m*X[0]*X[2];
  t[n++] = m*X[1]*X[1]; t[n++] = m*X[1]*X[2]; t[n++] = m*X[2]*X[2];
  return n;
}
KOKKOS_INLINE_FUNCTION int Sym3(Real *t, int n, const Real m, const Real *X) {
  const int id[10][3] = {{0,0,0},{0,0,1},{0,0,2},{0,1,1},{0,1,2},{0,2,2},{1,1,1},{1,1,2},
                         {1,2,2},{2,2,2}};
  for (int q = 0; q < 10; ++q) t[n++] = m*X[id[q][0]]*X[id[q][1]]*X[id[q][2]];
  return n;
}
//! d/dt of sum m X^i X^j given m dX/dt -> p: p^i X^j + X^i p^j
KOKKOS_INLINE_FUNCTION int Sym2d(Real *t, int n, const Real *p, const Real *X) {
  const int id[6][2] = {{0,0},{0,1},{0,2},{1,1},{1,2},{2,2}};
  for (int q = 0; q < 6; ++q) {
    const int a = id[q][0], b = id[q][1];
    t[n++] = p[a]*X[b] + X[a]*p[b];
  }
  return n;
}
KOKKOS_INLINE_FUNCTION int Sym3d(Real *t, int n, const Real *p, const Real *X) {
  const int id[10][3] = {{0,0,0},{0,0,1},{0,0,2},{0,1,1},{0,1,2},{0,2,2},{1,1,1},{1,1,2},
                         {1,2,2},{2,2,2}};
  for (int q = 0; q < 10; ++q) {
    const int a = id[q][0], b = id[q][1], c = id[q][2];
    t[n++] = p[a]*X[b]*X[c] + X[a]*p[b]*X[c] + X[a]*X[b]*p[c];
  }
  return n;
}
KOKKOS_INLINE_FUNCTION int Curr(Real *t, int n, const Real m, const Real *X, const Real *v) {
  Real l[3]; Cross(X, v, l);
  for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) t[n++] = m*X[a]*l[b];
  return n;
}

void TDEMoments(std::vector<std::string> &L, std::vector<Real> &V, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  const TDECellAccess A = TDEAccess(pm);
  Real rmax, cm[7];
  TDERhoMaxCell(pmbp, A, rmax, cm);
  const Real xm[3] = {cm[0], cm[1], cm[2]}, vm[3] = {cm[3], cm[4], cm[5]};
  const Real rl2 = tde_red.rloc*tde_red.rloc, rhol = tde_red.rholoc;
  // pass A: M_L, sum D (x - x_m), sum D (v - v_m) over L
  Real pa[kMomA];
  int ovf = 0, o2 = 0;
  fixred::FixSum<kMomA>(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i, Real *t) {
    for (int n = 0; n < kMomA; ++n) t[n] = 0.0;
    TDECell c; A.Get(m, k, j, i, c);
    if (!c.ok) return;
    Real Y[3], d2 = 0.0;
    for (int a = 0; a < 3; ++a) { Y[a] = c.x[a] - xm[a]; d2 += Y[a]*Y[a]; }
    if (!(d2 < rl2) || !(c.rho > rhol)) return;
    const Real dm = c.D*c.dV;
    t[0] = dm;
    for (int a = 0; a < 3; ++a) { t[1 + a] = dm*Y[a]; t[4 + a] = dm*(c.v[a] - vm[a]); }
  }, pa, &ovf);
  Real xc[3], vc[3];
  for (int a = 0; a < 3; ++a) {
    xc[a] = xm[a] + (pa[0] > 0.0 ? pa[1 + a]/pa[0] : 0.0);
    vc[a] = vm[a] + (pa[0] > 0.0 ? pa[4 + a]/pa[0] : 0.0);
  }
  // pass B
  Real pb[kMomB];
  fixred::FixSum<kMomB>(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i, Real *t) {
    for (int n = 0; n < kMomB; ++n) t[n] = 0.0;
    TDECell c; A.Get(m, k, j, i, c);
    const Real dm = c.D*c.dV;
    if (!c.ok) { t[1] = dm; return; }
    Real S[3], Sh[3], Dv[3];
    for (int a = 0; a < 3; ++a) {
      S[a] = c.S[a]*c.dV; Sh[a] = S[a]/c.h; Dv[a] = dm*c.v[a];
    }
    int n = 0;
    // H frame, global
    t[n++] = dm; n++;
    for (int a = 0; a < 3; ++a) t[n++] = S[a];
    for (int a = 0; a < 3; ++a) t[n++] = Dv[a];
    for (int a = 0; a < 3; ++a) t[n++] = dm*c.X[a];
    n = Sym2(t, n, dm, c.X);
    n = Sym3(t, n, dm, c.X);
    n = Sym2d(t, n, Dv, c.X);
    n = Sym2d(t, n, Sh, c.X);
    n = Sym3d(t, n, Dv, c.X);
    n = Sym3d(t, n, Sh, c.X);
    n = Curr(t, n, dm, c.X, c.v);
    Real l[3];
    Cross(c.X, S, l); for (int a = 0; a < 3; ++a) t[n++] = l[a];
    Cross(c.X, Dv, l); for (int a = 0; a < 3; ++a) t[n++] = l[a];
    // C frame (about the region centroid c, velocities relative to v_c), global
    Real Y[3], u[3], Du[3], d2 = 0.0;
    for (int a = 0; a < 3; ++a) {
      Y[a] = c.x[a] - xc[a]; u[a] = c.v[a] - vc[a]; Du[a] = dm*u[a];
    }
    Cross(Y, S, l); for (int a = 0; a < 3; ++a) t[n++] = l[a];
    Cross(Y, Du, l); for (int a = 0; a < 3; ++a) t[n++] = l[a];
    // local region L (the same membership as pass A: |x - x_m| < r_loc, rho > rho_loc)
    for (int a = 0; a < 3; ++a) d2 += (c.x[a] - xm[a])*(c.x[a] - xm[a]);
    if (!(d2 < rl2) || !(c.rho > rhol)) return;
    t[n++] = dm;
    for (int a = 0; a < 3; ++a) t[n++] = dm*Y[a];
    for (int a = 0; a < 3; ++a) t[n++] = Du[a];
    for (int a = 0; a < 3; ++a) t[n++] = S[a];
    n = Sym2(t, n, dm, Y);
    n = Sym3(t, n, dm, Y);
    n = Sym2d(t, n, Du, Y);
    n = Sym3d(t, n, Du, Y);
    n = Curr(t, n, dm, Y, u);
    Cross(Y, Du, l); for (int a = 0; a < 3; ++a) t[n++] = l[a];
    Cross(Y, S, l); for (int a = 0; a < 3; ++a) t[n++] = l[a];
    t[n++] = dm*c.h;                                   // sum D h
    for (int a = 0; a < 3; ++a) t[n++] = dm*c.h*Y[a];  // sum D h (x - c)
  }, pb, &o2);
  MomentLabels(L);
  V.clear();
  for (int a = 0; a < 3; ++a) V.push_back(A.xb[a]);
  for (int a = 0; a < 3; ++a) V.push_back(xm[a]);
  V.push_back(rmax);
  for (int a = 0; a < 3; ++a) V.push_back(xc[a]);
  for (int a = 0; a < 3; ++a) V.push_back(vc[a]);
  V.push_back(static_cast<Real>(ovf + o2));
  for (int n = 0; n < kMomB; ++n) V.push_back(pb[n]);
  // J_spin (S) with the bulk covariant velocity removed (user 2026-12-09): Jspin_Sc = J_S - (sum D h (x - c)) x
  // (sum S / sum D h) = sum (x - c) x D h (u - u_c), u_c the (D h)-weighted mean of u_i = S_i/(D h)
  auto at = [&](const std::string &k) {
    for (size_t q = 0; q < L.size(); ++q) if (L[q] == k) return V[q];
    return static_cast<Real>(0.0);
  };
  const char *ax = "xyz";
  Real js[3], dhy[3], ps[3], jsc[3];
  for (int a = 0; a < 3; ++a) {
    js[a] = at(std::string("L_Jspin_S_") + ax[a]); dhy[a] = at(std::string("L_DhY_") + ax[a]);
    ps[a] = at(std::string("L_P_S_") + ax[a]);
  }
  const Real dh = at("L_Dh");
  Real uc[3];
  for (int a = 0; a < 3; ++a) uc[a] = dh > 0.0 ? ps[a]/dh : 0.0;
  Cross(dhy, uc, jsc);
  for (int a = 0; a < 3; ++a) { L.push_back(std::string("L_Jspin_Sc_") + ax[a]); V.push_back(js[a] - jsc[a]); }
}

//------------------------------------------------------------------------------------------
// tde_tier1 (R-298 Tier 1)
constexpr int kT1Bins = 5;            // rho/rho_c0 >= 1e-3, 1e-2, 0.1, 1, 2
constexpr int kT1 = 2*kT1Bins + 15;   // the sums (+ R-309 item 5: E_orb_bound, E_th)

void TDETier1(std::vector<std::string> &L, std::vector<Real> &V, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  const TDECellAccess A = TDEAccess(pm);
  Real rmax, cm[7];
  TDERhoMaxCell(pmbp, A, rmax, cm);
  const Real xm[3] = {cm[0], cm[1], cm[2]};
  const Real rc = tde_red.rhoc;
  const Real th[kT1Bins] = {1.0e-3*rc, 1.0e-2*rc, 0.1*rc, rc, 2.0*rc};
  // maxima over the dense gas (rho >= 1e-3 rho_c0; the floor atmosphere's K is meaningless)
  const Real rdense = th[0];
  Real kmax = 0.0, pmax = 0.0;
  int64_t key;
  fixred::ArgMax(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i) {
    TDECell c; A.Get(m, k, j, i, c);
    return (c.ok && c.rho >= rdense) ? c.K : -Kokkos::Experimental::infinity<Real>::value;
  }, kmax, key);
  fixred::ArgMax(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i) {
    TDECell c; A.Get(m, k, j, i, c);
    return (c.ok && c.rho >= rdense) ? c.P/c.rho
                                     : -Kokkos::Experimental::infinity<Real>::value;
  }, pmax, key);
  const Real rl2 = tde_red.rloc*tde_red.rloc, rhol = tde_red.rholoc;
  const Real r1 = tde_red.flux_r1, r2 = tde_red.flux_r2, hdr = 0.5*tde_red.flux_dr;
  const Real rmas = tde_red.mass_r;
  Real s[kT1];
  int ovf = 0;
  fixred::FixSum<kT1>(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i, Real *t) {
    for (int n = 0; n < kT1; ++n) t[n] = 0.0;
    TDECell c; A.Get(m, k, j, i, c);
    const Real dm = c.D*c.dV;
    int n = 2*kT1Bins;
    if (!c.ok) { t[n + 1] = dm; return; }
    for (int b = 0; b < kT1Bins; ++b) {
      if (c.rho >= th[b]) { t[2*b] = dm; t[2*b + 1] = dm*c.K; }
    }
    t[n++] = dm;                                    // M (non-excluded)
    n++;                                            // M_excl (above)
    // Killing energy (hole frame): sqrt(gamma)(alpha (tau + D) - beta_H^i S_i) dV
    t[n++] = (c.alpha*(c.tau + c.D) - (c.bH[0]*c.S[0] + c.bH[1]*c.S[1] + c.bH[2]*c.S[2]))*c.dV;
    t[n++] = (c.X[0]*c.S[1] - c.X[1]*c.S[0])*c.dV;  // L_z about x_BH
    for (int a = 0; a < 3; ++a) t[n++] = c.S[a]*c.dV;  // P_i
    t[n++] = (c.E < 0.0) ? dm : 0.0;                // bound (E < 0)
    t[n++] = (c.EB < 0.0) ? dm : 0.0;               // bound (Bernoulli)
    Real d2 = 0.0;
    for (int a = 0; a < 3; ++a) d2 += (c.x[a] - xm[a])*(c.x[a] - xm[a]);
    t[n++] = (d2 < rl2 && c.rho > rhol) ? dm : 0.0; // M_L
    // inward rest-mass flux through the shells r1, r2 (width dr) and the mass inside r_m
    // (the hist_flux columns, dyngr_tov.cpp:1824-1852, as exact sums)
    const Real vr = (c.r > 0.0) ? (c.v[0]*c.X[0] + c.v[1]*c.X[1] + c.v[2]*c.X[2])/c.r : 0.0;
    t[n++] = (r1 > 0.0 && c.r >= r1 - hdr && c.r < r1 + hdr) ? -dm*vr : 0.0;
    t[n++] = (r2 > 0.0 && c.r >= r2 - hdr && c.r < r2 + hdr) ? -dm*vr : 0.0;
    t[n++] = (c.r < rmas) ? dm : 0.0;
    // R-309 item 5 (A8): the bound debris' orbital energy sum dm E over E < 0, and the
    // thermal energy sum dm eps, eps = P/((Gamma - 1) rho) (ideal gas), of the included gas
    t[n++] = (c.E < 0.0) ? dm*c.E : 0.0;
    t[n++] = dm*c.P/((A.gam - 1.0)*c.rho);
  }, s, &ovf);
  for (int q = 2*kT1Bins + 10; q < 2*kT1Bins + 12; ++q) s[q] /= tde_red.flux_dr;
  // labels and values
  L.clear(); V.clear();
  const char *bn[kT1Bins] = {"1e-3", "1e-2", "0.1", "1", "2"};
  L.push_back("rho_max"); V.push_back(rmax);
  L.push_back("X_rhomax_x"); V.push_back(cm[0] - A.xb[0]);
  L.push_back("X_rhomax_y"); V.push_back(cm[1] - A.xb[1]);
  L.push_back("X_rhomax_z"); V.push_back(cm[2] - A.xb[2]);
  L.push_back("K_at_rhomax"); V.push_back(cm[6]);
  L.push_back("K_max_dense"); V.push_back(kmax);
  L.push_back("Pdrho_max_dense"); V.push_back(pmax);
  for (int b = 0; b < kT1Bins; ++b) {
    L.push_back(std::string("M_rho_ge_") + bn[b]); V.push_back(s[2*b]);
    L.push_back(std::string("Kmw_rho_ge_") + bn[b]);
    V.push_back(s[2*b] > 0.0 ? s[2*b + 1]/s[2*b] : 0.0);
  }
  const char *nm[15] = {"M", "M_excl", "E_Killing", "L_z", "P_x", "P_y", "P_z",
                        "M_bound_E", "M_bound_EB", "M_L", "mdot_in_r1", "mdot_in_r2",
                        "M_in_rm", "E_orb_bound", "E_th"};
  for (int q = 0; q < 15; ++q) { L.push_back(nm[q]); V.push_back(s[2*kT1Bins + q]); }
  // R-309 item 5: E_th_debris = the thermal energy outside 3 r_H of the remnant (x_m, the
  // rho_max cell), r_H = |x_m - x_BH| (M_rem/(3 M_BH))^(1/3), M_rem = M(rho >= 0.1 rho_c0)
  // (this row's column); no remnant (rho_max < 0.1 rho_c0, or no hole): all of E_th.
  {
    Real mbh = 1.0;
    if (pmbp->pcfc != nullptr) mbh = pmbp->pcfc->puncture_mass_;
    Real dbh2 = 0.0;
    for (int a = 0; a < 3; ++a) dbh2 += (cm[a] - A.xb[a])*(cm[a] - A.xb[a]);
    const Real mrem = s[2*2];
    const bool rem = (rmax >= 0.1*rc) && mrem > 0.0 && mbh > 0.0;
    const Real rh = rem ? std::sqrt(dbh2)*std::cbrt(mrem/(3.0*mbh)) : 0.0;
    Real ed = s[2*kT1Bins + 14];
    if (rem) {
      const Real r3h2 = 9.0*rh*rh;
      Real e1[1];
      fixred::FixSum<1>(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i, Real *t) {
        t[0] = 0.0;
        TDECell c; A.Get(m, k, j, i, c);
        if (!c.ok) return;
        Real d2 = 0.0;
        for (int a = 0; a < 3; ++a) d2 += (c.x[a] - xm[a])*(c.x[a] - xm[a]);
        if (d2 >= r3h2) t[0] = c.D*c.dV*c.P/((A.gam - 1.0)*c.rho);
      }, e1);
      ed = e1[0];
    }
    L.push_back("r_H"); V.push_back(rh);
    L.push_back("E_th_debris"); V.push_back(ed);
  }
  // bookkeeping already reduced over ranks elsewhere (rank-consistent scalars). The _seg
  // columns are running totals of THIS run segment (not in the restart: they restart from
  // 0, c331 D6), so a series sums each segment's last value; M_BH is restored.
  Real abs_rf = 0.0;
  if (pmbp->pdyngr != nullptr) abs_rf = pmbp->pdyngr->exc_abs_total;
  L.push_back("exc_absorbed_rf_seg"); V.push_back(abs_rf);
  if (pmbp->pcfc != nullptr) {
    L.push_back("cfc_accreted_mass_seg"); V.push_back(pmbp->pcfc->accreted_mass_);
    for (int a = 0; a < 3; ++a) {
      L.push_back(std::string("cfc_accreted_mom_") + "xyz"[a] + "_seg");
      V.push_back(pmbp->pcfc->accreted_mom_[a]);
    }
    L.push_back("M_BH"); V.push_back(pmbp->pcfc->puncture_mass_);
  }
  // R-307(b) / R-308 item 3: the rest-mass budget from <mhd> mass_closure (eos/mass_closure.hpp;
  // MCLOSE_RUN's items as running totals of the whole run, restarts included). M_acc_rest* are
  // the rest mass REMOVED by the excision resets (lapse mask; r < r_f), >= 0 normally; the dM_*
  // columns are signed changes of the grid mass (dM_out_bdry: removed through the outer
  // boundary). Closure: R_close_seg = M_grid - M_seg_start - (this segment's items) is MCLOSE's
  // residual, live (round-off); M0_inferred = M_grid + M_acc_rest + dM_out_bdry - dM_floor_add
  // - dM_zone_net - dM_regrid - dM_other_c2p - R_close_seg is the run's starting grid mass the
  // budget implies (compare with the first segment's MCLOSE_START M_start). M_star = <mhd>
  // mass_closure_mstar (the tolerance unit). M_grid must equal M + M_excl (a warning if not).
  mclose::MassClosure *mc = (pmbp->pdyngr != nullptr) ? pmbp->pdyngr->pmclose : nullptr;
  if (mc != nullptr && mc->On()) {
    auto ci = [mc](int n) { return mc->CumItem(n); };
    const Real acc_lapse = -(ci(mclose::iExc0) + ci(mclose::iExc1) + ci(mclose::iExc2)
                             + ci(mclose::iExc3) + ci(mclose::iExc4));
    const Real acc_rf = -ci(mclose::iRf);
    const Real outb = -ci(mclose::iOut);
    const Real fadd = ci(mclose::iFloorStage) + ci(mclose::iFloorInit);
    const Real zone = ci(mclose::iZoneRem) + ci(mclose::iZoneAdd) + ci(mclose::iUnmask);
    const Real rgd = ci(mclose::iRegrid);
    const Real oth = ci(mclose::iCrec) + ci(mclose::iUpdate) + ci(mclose::iRkCoef)
                     + ci(mclose::iRestart) + ci(mclose::iOther);
    const Real mg = mc->MLastEnd();
    Real segsum = 0.0;
    for (int n = 0; n < mclose::kNItem; ++n) {
      if (n == mclose::iRestart || n == mclose::iFexc) continue;
      segsum += mc->SegItem(n);
    }
    const Real rseg = mg - mc->MSegStart() - segsum;
    const Real m0 = mg + (acc_lapse + acc_rf) + outb - fadd - zone - rgd - oth - rseg;
    const char *bl[13] = {"M_grid", "M_acc_rest", "M_acc_rest_lapse", "M_acc_rest_rf",
                          "dM_out_bdry", "dM_floor_add", "dM_zone_net", "dM_regrid",
                          "dM_other_c2p", "R_close_seg", "M0_inferred", "M_star",
                          "F_into_mask"};
    const Real bv[13] = {mg, acc_lapse + acc_rf, acc_lapse, acc_rf, outb, fadd, zone, rgd, oth,
                         rseg, m0, mc->MStar(), ci(mclose::iFexc)};
    for (int q = 0; q < 13; ++q) { L.push_back(bl[q]); V.push_back(bv[q]); }
    RedCheckEq("tde_tier1", "M + M_excl != M_grid (mass_closure)",
               s[2*kT1Bins] + s[2*kT1Bins + 1], mg, pm->time);
  }
  L.push_back("ovf"); V.push_back(static_cast<Real>(ovf));
}

//------------------------------------------------------------------------------------------
// tde_dmde (R-298 Tier 2 item 4): mass histograms (exact sums, fixred::FixHist) of the
// hole-frame E = -u_t - 1 and E_B = -h u_t - 1 in units of dE = red_rstar/red_rt^2 (default
// 0.677/16.4^2, as tde_dmde.py), over the non-excluded cells with r_BH >= red_hist_rcut
// (default 3, tde_dmde.py's --rcut), plus 2D (E, l_z) and (E, cos iota), l = X x u (u_i =
// S_i/(D h), the specific angular momentum about the hole), cos iota = l_z/|l| (the orbit's
// normal is z). Bins (x = E/dE):
//   1D (102): [-4, 4) in 0.1 (80; b = 0..79), then x >= 4 in octaves [4 2^k, 4 2^(k+1)),
//     k = 0..9 (80..89), x >= 4096 (90); x < -4 likewise mirrored (91..100), x < -4096 (101).
//   2D: E coarse [-4, 4) in 0.2 (40) + below (40) + above (41) = 42; l_z [-8, 8) in 0.5 (32)
//     + below (32) + above (33) = 34; cos iota [-1, 1] in 0.1 (20).
//   layout: hE 0..101, hEB 102..203, hEl 204 + 42-major (e*34 + l), hEc 1632 + (e*20 + c).
constexpr int kH1 = 102, kHE = 42, kHL = 34, kHC = 20;
constexpr int kHoffEB = kH1, kHoffEl = 2*kH1, kHoffEc = 2*kH1 + kHE*kHL;
// R-308 item 2: the captured cells' 1D hE and hEB, appended (hEcap, hEBcap; the columns
// above keep their meaning, the sum over all included cells; fallback-eligible = hE - hEcap
// at E < 0, escaping = hE - hEcap at E >= 0)
constexpr int kHoffCap = kHoffEc + kHE*kHC, kHoffCapB = kHoffCap + kH1;
constexpr int kHtot = kHoffCapB + kH1;

//! R-308 item 2, Schwarzschild capture test (M = M_BH; e = -u_t = 1 + E; L = |X x u| the
//! specific angular momentum about the hole; R = areal radius; urneg = moving inward). With
//! V(R; L) = (1 - 2M/R)(1 + L^2/R^2), the barrier top at R_max = [L^2 - L sqrt(L^2 - 12 M^2)]/(2M)
//! (L >= sqrt(12) M; the inner root): captured if (i) L < sqrt(12) M, or (ii) e^2 >= V_max and
//! (e < 1 or inward), or (iii) R < R_max and e^2 < V_max (trapped inside the barrier).
//! Checks: L = 4M gives R_max = 4M, V_max = 1, so e = 1 is captured iff L < 4M (inward).
KOKKOS_INLINE_FUNCTION bool SchwCaptured(const Real e, const Real L, const Real R,
                                         const bool urneg, const Real M) {
  const Real l2 = L*L, lc2 = 12.0*M*M;
  if (!(l2 >= lc2)) return true;
  const Real rmx = (l2 - L*sqrt(l2 - lc2))/(2.0*M);
  const Real vmx = (1.0 - 2.0*M/rmx)*(1.0 + l2/(rmx*rmx));
  const Real e2 = e*e;
  if (e2 >= vmx) return (e < 1.0) || urneg;
  return R < rmx;
}

KOKKOS_INLINE_FUNCTION int BinE1(const Real x) {
  if (!(x == x)) return -1;
  if (x >= -4.0 && x < 4.0) {
    int b = static_cast<int>(Kokkos::floor((x + 4.0)*10.0));
    return b < 0 ? 0 : (b > 79 ? 79 : b);
  }
  const Real a = Kokkos::fabs(x);
  int k = static_cast<int>(Kokkos::floor(Kokkos::log2(a/4.0)));
  if (k < 0) k = 0;
  if (k > 10) k = 10;
  return (x > 0.0 ? 80 : 91) + k;
}
KOKKOS_INLINE_FUNCTION int BinUniform(const Real x, const Real lo, const Real w, const int n) {
  // n bins of width w from lo, then below (n) and above (n + 1)
  if (!(x == x)) return -1;
  if (x < lo) return n;
  int b = static_cast<int>(Kokkos::floor((x - lo)/w));
  return b >= n ? n + 1 : b;
}

void DmdeLabels(std::vector<std::string> &L) {
  auto e1 = [](int b) {
    char buf[48];
    if (b < 80) {
      std::snprintf(buf, sizeof(buf), "[%.1f,%.1f)", -4.0 + 0.1*b, -4.0 + 0.1*(b + 1));
    } else if (b < 91) {
      const int k = b - 80;
      if (k < 10) std::snprintf(buf, sizeof(buf), "[%g,%g)", 4.0*(1 << k), 4.0*(1 << (k + 1)));
      else std::snprintf(buf, sizeof(buf), "[4096,inf)");
    } else {
      const int k = b - 91;
      if (k < 10) std::snprintf(buf, sizeof(buf), "(%g,%g]", -4.0*(1 << (k + 1)), -4.0*(1 << k));
      else std::snprintf(buf, sizeof(buf), "(-inf,-4096]");
    }
    return std::string(buf);
  };
  for (int b = 0; b < kH1; ++b) L.push_back("hE" + e1(b));
  for (int b = 0; b < kH1; ++b) L.push_back("hEB" + e1(b));
  for (int e = 0; e < kHE; ++e) for (int l = 0; l < kHL; ++l) {
    L.push_back("hEl_e" + std::to_string(e) + "_l" + std::to_string(l));
  }
  for (int e = 0; e < kHE; ++e) for (int c = 0; c < kHC; ++c) {
    L.push_back("hEc_e" + std::to_string(e) + "_c" + std::to_string(c));
  }
  for (int b = 0; b < kH1; ++b) L.push_back("hEcap" + e1(b));
  for (int b = 0; b < kH1; ++b) L.push_back("hEBcap" + e1(b));
}

void TDEDmde(std::vector<std::string> &L, std::vector<Real> &V, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  const TDECellAccess A = TDEAccess(pm);
  const Real rcut = tde_red.hist_rcut, idE = 1.0/tde_red.hist_dE;
  std::vector<Real> h;
  Real mbh = 1.0;
  if (pmbp->pcfc != nullptr) mbh = pmbp->pcfc->puncture_mass_;
  fixred::FixHist<6>(pmbp, kHtot, KOKKOS_LAMBDA(int m, int k, int j, int i, int *b, Real *w) {
    for (int q = 0; q < 6; ++q) { b[q] = -1; w[q] = 0.0; }
    TDECell c; A.Get(m, k, j, i, c);
    if (!c.ok || c.r < rcut) return;
    const Real dm = c.D*c.dV;
    const Real x = c.E*idE, xb = c.EB*idE;
    Real u[3];
    for (int a = 0; a < 3; ++a) u[a] = c.S[a]/(c.D*c.h);
    const Real lx = c.X[1]*u[2] - c.X[2]*u[1], ly = c.X[2]*u[0] - c.X[0]*u[2];
    const Real lz = c.X[0]*u[1] - c.X[1]*u[0];
    const Real ll = sqrt(lx*lx + ly*ly + lz*lz);
    const int ec = BinUniform(x, -4.0, 0.2, 40);
    b[0] = BinE1(x); w[0] = dm;
    const int bb = BinE1(xb);
    b[1] = bb < 0 ? -1 : kHoffEB + bb; w[1] = dm;
    const int lb = BinUniform(lz, -8.0, 0.5, 32);
    b[2] = (ec < 0 || lb < 0) ? -1 : kHoffEl + ec*kHL + lb; w[2] = dm;
    if (ll > 0.0) {
      int cb = static_cast<int>(Kokkos::floor((lz/ll + 1.0)*10.0));
      cb = cb < 0 ? 0 : (cb > 19 ? 19 : cb);
      b[3] = ec < 0 ? -1 : kHoffEc + ec*kHC + cb; w[3] = dm;
    }
    // R-308 item 2: areal R = psi^2 r = sqrt(g_xx) r (conformally flat xCFC metric, the
    // cell's own: the trumpet's areal radius plus the debris' small contribution); inward:
    // the hole-frame X.v < 0
    const Real rar = c.r*sqrt(A.g_dd(m, 0, 0, k, j, i));
    const Real xv = c.X[0]*c.v[0] + c.X[1]*c.v[1] + c.X[2]*c.v[2];
    if (SchwCaptured(1.0 + c.E, ll, rar, xv < 0.0, mbh)) {
      const int b0 = BinE1(x);
      b[4] = b0 < 0 ? -1 : kHoffCap + b0; w[4] = dm;
      b[5] = bb < 0 ? -1 : kHoffCapB + bb; w[5] = dm;
    }
  }, h);
  {  // R-302 3(b): the 1D E histogram's total against an exact FixSum of the same cells
    Real mref[1];
    fixred::FixSum<1>(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i, Real *t) {
      t[0] = 0.0;
      TDECell c; A.Get(m, k, j, i, c);
      if (!c.ok || c.r < rcut || BinE1(c.E*idE) < 0) return;
      t[0] = c.D*c.dV;
    }, mref);
    Real hs = 0.0, hb = 0.0;
    for (int b = 0; b < kH1; ++b) { hs += h[b]; hb += h[kHoffEB + b]; }
    RedCheckEq("tde_dmde", "sum hE != M(r >= rcut)", hs, mref[0], pm->time);
    if (!(hb <= mref[0]*(1.0 + 1.0e-10))) RedWarn("tde_dmde", "sum hEB > M", hb, mref[0], pm->time);
  }
  L.clear(); V.clear();
  L.push_back("dE"); V.push_back(tde_red.hist_dE);
  L.push_back("rcut"); V.push_back(rcut);
  L.push_back("M_BH_capture"); V.push_back(mbh);
  DmdeLabels(L);
  for (Real x : h) V.push_back(x);
}

//------------------------------------------------------------------------------------------
// tde_spin (R-299 2(b)): the local spin's sensitivity to the region. Four regions about the
// rho_max cell x_m: balls |x - x_m| < red_spin_r1/r2/r3 (default 1, 2, 4 M) and the density
// region rho > red_spin_rhofrac rho_max (default 1e-3) within the r3 ball. Per region, as
// tde_moments' local region: pass A the D-weighted centroid c_q and mean velocity v_q
// (relative to x_m, v_m), pass B relative to (c_q, v_q): M, the residual first moment
// sum D (x - c) (3), J_spin from D (v - v_c) (3) and from S (3), I^ij about c (6).
constexpr int kSpinA = 7, kSpinB = 23;   // B: + sum S (3), sum D h, sum D h (x - c) (3)

//! the per-region spin sums for NR regions: region q = |x - x_m| < rb[q] and (df[q] <= 0 or rho > df[q] rho_max).
//! tde_spin is NR = 4 (balls r1, r2, r3; the r3 ball with rho > red_spin_rhofrac rho_max); tde_spin_core (R-302 6(b),
//! R-304 P5) is NR = 2 (the r3 ball with rho > red_spin_core1/2 rho_max, default 1e-2 and 1e-1: the remnant's body
//! without most of the tails). The arithmetic per region is the one tde_spin always had.
template <int NR>
void TDESpinRegions(std::vector<std::string> &L, std::vector<Real> &V, Mesh *pm, const Real rb[NR],
                    const Real dfr[NR], const char *const rn[NR]) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  const TDECellAccess A = TDEAccess(pm);
  Real rmax, cm[7];
  TDERhoMaxCell(pmbp, A, rmax, cm);
  const Real xm[3] = {cm[0], cm[1], cm[2]}, vm[3] = {cm[3], cm[4], cm[5]};
  Real r2q[NR], rth[NR];
  for (int q = 0; q < NR; ++q) { r2q[q] = rb[q]*rb[q]; rth[q] = dfr[q]*rmax; }
  bool hasd[NR];
  for (int q = 0; q < NR; ++q) hasd[q] = dfr[q] > 0.0;
  Real pa[NR*kSpinA];
  fixred::FixSum<NR*kSpinA>(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i, Real *t) {
    for (int n = 0; n < NR*kSpinA; ++n) t[n] = 0.0;
    TDECell c; A.Get(m, k, j, i, c);
    if (!c.ok) return;
    Real Y[3], d2 = 0.0;
    for (int a = 0; a < 3; ++a) { Y[a] = c.x[a] - xm[a]; d2 += Y[a]*Y[a]; }
    const Real dm = c.D*c.dV;
    for (int q = 0; q < NR; ++q) {
      if (!(d2 < r2q[q] && (!hasd[q] || c.rho > rth[q]))) continue;
      Real *u = t + q*kSpinA;
      u[0] = dm;
      for (int a = 0; a < 3; ++a) { u[1 + a] = dm*Y[a]; u[4 + a] = dm*(c.v[a] - vm[a]); }
    }
  }, pa);
  Real xc[NR][3], vc[NR][3];
  for (int q = 0; q < NR; ++q) {
    const Real *u = pa + q*kSpinA;
    for (int a = 0; a < 3; ++a) {
      xc[q][a] = xm[a] + (u[0] > 0.0 ? u[1 + a]/u[0] : 0.0);
      vc[q][a] = vm[a] + (u[0] > 0.0 ? u[4 + a]/u[0] : 0.0);
    }
  }
  // flatten for the device lambda
  Real cc[NR*6];
  for (int q = 0; q < NR; ++q) for (int a = 0; a < 3; ++a) {
    cc[6*q + a] = xc[q][a]; cc[6*q + 3 + a] = vc[q][a];
  }
  Real pb[NR*kSpinB];
  fixred::FixSum<NR*kSpinB>(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i, Real *t) {
    for (int n = 0; n < NR*kSpinB; ++n) t[n] = 0.0;
    TDECell c; A.Get(m, k, j, i, c);
    if (!c.ok) return;
    Real d2 = 0.0;
    for (int a = 0; a < 3; ++a) d2 += (c.x[a] - xm[a])*(c.x[a] - xm[a]);
    const Real dm = c.D*c.dV;
    for (int q = 0; q < NR; ++q) {
      if (!(d2 < r2q[q] && (!hasd[q] || c.rho > rth[q]))) continue;
      Real *u = t + q*kSpinB;
      Real Y[3], Du[3], S[3], l[3];
      for (int a = 0; a < 3; ++a) {
        Y[a] = c.x[a] - cc[6*q + a]; Du[a] = dm*(c.v[a] - cc[6*q + 3 + a]); S[a] = c.S[a]*c.dV;
      }
      int n = 0;
      u[n++] = dm;
      for (int a = 0; a < 3; ++a) u[n++] = dm*Y[a];
      Cross(Y, Du, l); for (int a = 0; a < 3; ++a) u[n++] = l[a];
      Cross(Y, S, l); for (int a = 0; a < 3; ++a) u[n++] = l[a];
      n = Sym2(u, n, dm, Y);
      for (int a = 0; a < 3; ++a) u[n++] = S[a];          // sum S
      u[n++] = dm*c.h;                                     // sum D h
      for (int a = 0; a < 3; ++a) u[n++] = dm*c.h*Y[a];  // sum D h (x - c)
    }
  }, pb);
  L.clear(); V.clear();
  const char *ax = "xyz";
  const char *ij[6] = {"xx", "xy", "xz", "yy", "yz", "zz"};
  for (int a = 0; a < 3; ++a) { L.push_back(std::string("xm_") + ax[a]); V.push_back(xm[a]); }
  L.push_back("rho_m"); V.push_back(rmax);
  for (int q = 0; q < NR; ++q) {
    const std::string p = std::string(rn[q]) + "_";
    const Real *u = pb + q*kSpinB;
    for (int a = 0; a < 3; ++a) { L.push_back(p + "xc_" + ax[a]); V.push_back(xc[q][a]); }
    L.push_back(p + "M"); V.push_back(u[0]);
    for (int a = 0; a < 3; ++a) { L.push_back(p + "corr_DY_" + ax[a]); V.push_back(u[1 + a]); }
    for (int a = 0; a < 3; ++a) { L.push_back(p + "Jspin_D_" + ax[a]); V.push_back(u[4 + a]); }
    for (int a = 0; a < 3; ++a) { L.push_back(p + "Jspin_S_" + ax[a]); V.push_back(u[7 + a]); }
    for (int a = 0; a < 6; ++a) { L.push_back(p + "I_" + ij[a]); V.push_back(u[10 + a]); }
    // J_spin (S) with the bulk covariant velocity removed (user 2026-12-09): J_S - (sum D h (x - c)) x (sum S / sum D h)
    Real uc[3], jc[3];
    for (int a = 0; a < 3; ++a) uc[a] = u[19] > 0.0 ? u[16 + a]/u[19] : 0.0;
    Cross(u + 20, uc, jc);
    for (int a = 0; a < 3; ++a) { L.push_back(p + "Jspin_Sc_" + ax[a]); V.push_back(u[7 + a] - jc[a]); }
  }
}

void TDESpin(std::vector<std::string> &L, std::vector<Real> &V, Mesh *pm) {
  const Real rb[4] = {tde_red.spin_r[0], tde_red.spin_r[1], tde_red.spin_r[2], tde_red.spin_r[2]};
  const Real df[4] = {0.0, 0.0, 0.0, tde_red.spin_rhofrac};
  const char *const rn[4] = {"r1", "r2", "r3", "rho"};
  TDESpinRegions<4>(L, V, pm, rb, df, rn);
}

void TDESpinCore(std::vector<std::string> &L, std::vector<Real> &V, Mesh *pm) {
  const Real rb[2] = {tde_red.spin_r[2], tde_red.spin_r[2]};
  const Real df[2] = {tde_red.spin_core[0], tde_red.spin_core[1]};
  const char *const rn[2] = {"rho1e-2", "rho1e-1"};
  TDESpinRegions<2>(L, V, pm, rb, df, rn);
}

//------------------------------------------------------------------------------------------
// The remnant's Hill sphere (shared by tde_lag and tde_stream; research R-304 P4(a), P9(a)).
// c, v_c: the D-weighted centroid and mean velocity of the local region (|x - x_m| < red_rloc,
// rho > red_rholoc; tde_moments' pass A, the same arithmetic), d = |c - x_BH|. The mass
// profile m(<s) about c is one exact pass over log-spaced shells (kHillE edges from
// kHillR0 to kHillR1 M, plus the inner ball and the outside); the self-consistent Hill
// radius is the first s with s = d (m(<s)/(3 M_BH))^(1/3), m(<s) linear in s inside a shell
// (host arithmetic on exact sums: the same bits on every rank). <problem> red_lag_r > 0
// overrides it. Status: 0 self-consistent, 1 the key, 2 none (no crossing in range or no
// mass; the plane and exclusion sums are then zero / off). Background-agnostic: x_BH, the
// hole-frame velocity and E come from TDECell (CFC::BHPosition, padm's alpha/beta/g_dd), so
// the same code runs on the Kerr (wip/kerr) background; M_BH = pcfc->puncture_mass_.
constexpr int kHillE = 49;                   // shell edges
constexpr int kHillN = kHillE + 1;           // [0, e0), [e_{k-1}, e_k) k = 1..48, >= e_48
constexpr Real kHillR0 = 0.02, kHillR1 = 20.0;

struct TDEHill {
  Real xm[3], vm[3], rmax, xc[3], vc[3], ML, d, mbh, rH, mH;
  int status;
  Real edge[kHillE], mcum[kHillE];   // m(< edge_k)
};

KOKKOS_INLINE_FUNCTION Real HillEdge(const int k) {
  return kHillR0*Kokkos::pow(kHillR1/kHillR0, static_cast<Real>(k)/(kHillE - 1));
}

void TDEHillSphere(Mesh *pm, const TDECellAccess &A, TDEHill &H) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  Real cm[7];
  TDERhoMaxCell(pmbp, A, H.rmax, cm);
  for (int a = 0; a < 3; ++a) { H.xm[a] = cm[a]; H.vm[a] = cm[3 + a]; }
  const Real xm[3] = {cm[0], cm[1], cm[2]}, vm[3] = {cm[3], cm[4], cm[5]};
  const Real rl2 = tde_red.rloc*tde_red.rloc, rhol = tde_red.rholoc;
  Real pa[kMomA];
  fixred::FixSum<kMomA>(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i, Real *t) {
    for (int n = 0; n < kMomA; ++n) t[n] = 0.0;
    TDECell c; A.Get(m, k, j, i, c);
    if (!c.ok) return;
    Real Y[3], d2 = 0.0;
    for (int a = 0; a < 3; ++a) { Y[a] = c.x[a] - xm[a]; d2 += Y[a]*Y[a]; }
    if (!(d2 < rl2) || !(c.rho > rhol)) return;
    const Real dm = c.D*c.dV;
    t[0] = dm;
    for (int a = 0; a < 3; ++a) { t[1 + a] = dm*Y[a]; t[4 + a] = dm*(c.v[a] - vm[a]); }
  }, pa);
  H.ML = pa[0];
  Real dd = 0.0;
  for (int a = 0; a < 3; ++a) {
    H.xc[a] = xm[a] + (pa[0] > 0.0 ? pa[1 + a]/pa[0] : 0.0);
    H.vc[a] = vm[a] + (pa[0] > 0.0 ? pa[4 + a]/pa[0] : 0.0);
    dd += (H.xc[a] - A.xb[a])*(H.xc[a] - A.xb[a]);
  }
  H.d = sqrt(dd);
  H.mbh = (pmbp->pcfc != nullptr) ? pmbp->pcfc->puncture_mass_ : 1.0;
  const Real xc[3] = {H.xc[0], H.xc[1], H.xc[2]};
  const Real lr0 = Kokkos::log(kHillR0), dl = Kokkos::log(kHillR1/kHillR0)/(kHillE - 1);
  Real ms[kHillN];
  fixred::FixSum<kHillN>(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i, Real *t) {
    for (int n = 0; n < kHillN; ++n) t[n] = 0.0;
    TDECell c; A.Get(m, k, j, i, c);
    if (!c.ok) return;
    Real d2 = 0.0;
    for (int a = 0; a < 3; ++a) d2 += (c.x[a] - xc[a])*(c.x[a] - xc[a]);
    const Real s = sqrt(d2);
    int b;
    if (s < kHillR0) {
      b = 0;
    } else {
      b = 1 + static_cast<int>(Kokkos::floor((Kokkos::log(s) - lr0)/dl));
      if (b < 1) b = 1;
      // the edges are recomputed exactly as HillEdge (the log may round across one)
      if (b <= kHillE - 1 && s >= HillEdge(b)) b += 1;
      if (b > 1 && s < HillEdge(b - 1)) b -= 1;
      if (b > kHillE) b = kHillE;
    }
    t[b] = c.D*c.dV;
  }, ms);
  Real acc = 0.0;
  for (int k = 0; k < kHillE; ++k) { acc += ms[k]; H.edge[k] = HillEdge(k); H.mcum[k] = acc; }
  // the self-consistent root of f(s) = s - d (m(<s)/(3 M_BH))^(1/3)
  H.status = 2; H.rH = 0.0; H.mH = 0.0;
  if (tde_red.lag_r > 0.0) {
    H.status = 1; H.rH = tde_red.lag_r;
  } else if (H.d > 0.0 && H.mbh > 0.0) {
    auto f = [&](Real s, Real m) { return s - H.d*std::cbrt(m/(3.0*H.mbh)); };
    for (int k = 1; k < kHillE; ++k) {
      const Real s0 = H.edge[k - 1], s1 = H.edge[k], m0 = H.mcum[k - 1], m1 = H.mcum[k];
      if (!(m1 > 0.0)) continue;
      if (f(s0, m0) < 0.0 && f(s1, m1) >= 0.0) {
        Real lo = s0, hi = s1;
        for (int it = 0; it < 60; ++it) {   // bisection: deterministic
          const Real mid = 0.5*(lo + hi);
          const Real mm = m0 + (m1 - m0)*(mid - s0)/(s1 - s0);
          if (f(mid, mm) < 0.0) lo = mid; else hi = mid;
        }
        H.rH = hi; H.status = 0;
        break;
      }
    }
  }
  if (H.rH > 0.0) {   // m(< r_H), linear inside the shell
    if (H.rH < H.edge[0]) {
      H.mH = H.mcum[0]*H.rH/H.edge[0];
    } else {
      H.mH = H.mcum[kHillE - 1];
      for (int k = 1; k < kHillE; ++k) {
        if (H.rH < H.edge[k]) {
          H.mH = H.mcum[k - 1] + (H.mcum[k] - H.mcum[k - 1])*(H.rH - H.edge[k - 1])
                                  /(H.edge[k] - H.edge[k - 1]);
          break;
        }
      }
    }
  }
}

void HillColumns(const TDECellAccess &A, const TDEHill &H, std::vector<std::string> &L,
                 std::vector<Real> &V) {
  const char *ax = "xyz";
  for (int a = 0; a < 3; ++a) { L.push_back(std::string("xBH_") + ax[a]); V.push_back(A.xb[a]); }
  for (int a = 0; a < 3; ++a) { L.push_back(std::string("xm_") + ax[a]); V.push_back(H.xm[a]); }
  L.push_back("rho_m"); V.push_back(H.rmax);
  for (int a = 0; a < 3; ++a) { L.push_back(std::string("xc_") + ax[a]); V.push_back(H.xc[a]); }
  for (int a = 0; a < 3; ++a) { L.push_back(std::string("vc_") + ax[a]); V.push_back(H.vc[a]); }
  L.push_back("M_L"); V.push_back(H.ML);
  L.push_back("d"); V.push_back(H.d);
  L.push_back("M_BH"); V.push_back(H.mbh);
  L.push_back("r_H"); V.push_back(H.rH);
  L.push_back("m_rH"); V.push_back(H.mH);
  L.push_back("rH_status"); V.push_back(static_cast<Real>(H.status));
}

//------------------------------------------------------------------------------------------
// tde_lag (research R-304 P4(a)): the remnant's mass loss through its Lagrange points. The
// line n = (c - x_BH)/d; planes perpendicular to it at s = (x - c).n = -r_H (L1, towards the
// hole) and +r_H (L2), each a disc of radius red_lag_disc r_H (default 2) about the line.
// The planes co-rotate with the hole-remnant line (the Roche frame): a point Y = x - c of a
// plane moves with v_c + Omega x Y, Omega = (X_c x v_c)/d^2 (X_c = c - x_BH; v hole-frame).
// Thin-slab fluxes (as hist_flux's shells): over the cells with |s - s_p| < red_lag_dw/2
// (default 0.25 M), u = v - v_c - Omega x Y (the velocity relative to the moving plane; c341:
// without the rotation term the plane's sweep, ~Omega 2 r_H, exceeds the remnant's escape
// speed), u_out = u.e_p with e_L1 = -n, e_L2 = +n (away from the remnant):
//   Fout = sum dm max(u_out, 0)/dw, Fin = sum dm max(-u_out, 0)/dw (rest-mass rates) in the disc,
//   FEout, FEin the same weighted by E = -u_t - 1 (the carried specific Killing energy),
//   M_slab = sum dm in the slab (disc); Fout_all, Fin_all, M_slab_all over the whole plane.
// Masses: M_Hill (|x - c| < r_H), M_beyondL1 (s < -r_H, in the disc cylinder), M_beyondL2
// (s > r_H, in it), M_beyondL1_all / M_beyondL2_all (the half-spaces, any distance from the line),
// M_bound_Hill (E < 0 inside r_H), M_between (|s| < r_H in the cylinder). Cumulative transfers
// are the time integrals of the rates (offline, at the output cadence). Closure check
// (offline): d/dt M_beyondLp_all = Fout_all - Fin_all - (M_slab_all/dw) dr_H/dt (the plane's
// own drift along n), to the thin-slab error. Plus m(< edge_k) about c on the Hill shells.
constexpr int kLagQ = 8, kLagS = 2*kLagQ + 7;

void TDELag(std::vector<std::string> &L, std::vector<Real> &V, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  const TDECellAccess A = TDEAccess(pm);
  TDEHill H;
  TDEHillSphere(pm, A, H);
  Real s[kLagS], Om[3] = {0.0, 0.0, 0.0};
  for (int n = 0; n < kLagS; ++n) s[n] = 0.0;
  if (H.rH > 0.0 && H.d > 0.0) {
    Real nh[3];
    for (int a = 0; a < 3; ++a) nh[a] = (H.xc[a] - A.xb[a])/H.d;
    const Real xc[3] = {H.xc[0], H.xc[1], H.xc[2]}, vc[3] = {H.vc[0], H.vc[1], H.vc[2]};
    const Real rH = H.rH, rd2 = (tde_red.lag_disc*H.rH)*(tde_red.lag_disc*H.rH);
    const Real hw = 0.5*tde_red.lag_dw, idw = 1.0/tde_red.lag_dw;
    Real Xc[3];
    for (int a = 0; a < 3; ++a) Xc[a] = H.xc[a] - A.xb[a];
    Cross(Xc, H.vc, Om);
    for (int a = 0; a < 3; ++a) Om[a] /= H.d*H.d;
    fixred::FixSum<kLagS>(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i, Real *t) {
      for (int n = 0; n < kLagS; ++n) t[n] = 0.0;
      TDECell c; A.Get(m, k, j, i, c);
      if (!c.ok) return;
      Real Y[3], wY[3], sp = 0.0, un = 0.0, y2 = 0.0;
      for (int a = 0; a < 3; ++a) Y[a] = c.x[a] - xc[a];
      Cross(Om, Y, wY);
      for (int a = 0; a < 3; ++a) {
        sp += Y[a]*nh[a]; un += (c.v[a] - vc[a] - wY[a])*nh[a]; y2 += Y[a]*Y[a];
      }
      const Real rp2 = y2 - sp*sp;             // squared distance from the line
      const bool disc = rp2 < rd2;
      const Real dm = c.D*c.dV;
      for (int p = 0; p < 2; ++p) {            // p = 0: L1 at -r_H (out = -n), 1: L2 at +r_H
        const Real sp0 = (p == 0) ? -rH : rH;
        if (Kokkos::fabs(sp - sp0) < hw) {
          const Real uo = (p == 0) ? -un : un;
          Real *u = t + kLagQ*p;
          if (uo > 0.0) u[5] = dm*uo*idw; else u[6] = -dm*uo*idw;
          u[7] = dm;
          if (disc) {
            if (uo > 0.0) { u[0] = dm*uo*idw; u[2] = dm*c.E*uo*idw; }
            else          { u[1] = -dm*uo*idw; u[3] = -dm*c.E*uo*idw; }
            u[4] = dm;
          }
        }
      }
      int n = 2*kLagQ;
      t[n++] = (y2 < rH*rH) ? dm : 0.0;
      t[n++] = (disc && sp < -rH) ? dm : 0.0;
      t[n++] = (disc && sp > rH) ? dm : 0.0;
      t[n++] = (sp < -rH) ? dm : 0.0;
      t[n++] = (sp > rH) ? dm : 0.0;
      t[n++] = (y2 < rH*rH && c.E < 0.0) ? dm : 0.0;
      t[n++] = (disc && Kokkos::fabs(sp) < rH) ? dm : 0.0;
    }, s);
  }
  L.clear(); V.clear();
  HillColumns(A, H, L, V);
  L.push_back("dw"); V.push_back(tde_red.lag_dw);
  L.push_back("disc"); V.push_back(tde_red.lag_disc);
  for (int a = 0; a < 3; ++a) { L.push_back(std::string("Omega_") + "xyz"[a]); V.push_back(Om[a]); }
  const char *pn[2] = {"L1_", "L2_"};
  const char *qn[kLagQ] = {"Fout", "Fin", "FEout", "FEin", "M_slab", "Fout_all", "Fin_all",
                           "M_slab_all"};
  for (int p = 0; p < 2; ++p) for (int q = 0; q < kLagQ; ++q) {
    L.push_back(std::string(pn[p]) + qn[q]); V.push_back(s[kLagQ*p + q]);
  }
  const char *mn[7] = {"M_Hill", "M_beyondL1", "M_beyondL2", "M_beyondL1_all",
                       "M_beyondL2_all", "M_bound_Hill", "M_between"};
  for (int q = 0; q < 7; ++q) { L.push_back(mn[q]); V.push_back(s[2*kLagQ + q]); }
  for (int k = 0; k < kHillE; ++k) {
    char buf[32]; std::snprintf(buf, sizeof(buf), "mcum_%.4g", H.edge[k]);
    L.push_back(buf); V.push_back(H.mcum[k]);
  }
  // amr_abs_cut (R-315, tde_debris_refine.hpp): the no-remnant switch reads this row's status
  // and M_bound_Hill (exact global sums: the same decision on every rank); no-op when off
  TDEAbsCutUpdate(pm->time, H.status, s[2*kLagQ + 5]);
}

//------------------------------------------------------------------------------------------
// tde_stream (research R-304 P9(a)): the debris stream's thickness profile. The cells:
// not excluded, rho > red_stream_rho (default 1e-8 rho_c), |x - c| >= red_stream_rexcl r_H
// (default 3; no exclusion when r_H has status 2), r_BH in [red_stream_rmin, red_stream_rmax)
// (default 5, 500 M) in kStrB log-spaced bins; each class separately: bound (E < 0, E =
// -u_t - 1 in the hole frame) and unbound. Two plane normals: n0 = the initial orbit's,
// (x_s - x_BH)(t=0) x V from the deck (<problem> star_center_x*, star_vel_x*; <cfc>
// puncture_x*), and nL = the selected debris' total L = sum X x S dV (this output's own
// first pass; n0 if zero). Per bin and class (exact sums):
//   M, sum dm r, sum dm z0, sum dm z0^2, sum dm zL, sum dm zL^2, sum dm w, sum dm w^2, sum dm K,
// z0 = X.n0, zL = X.nL; w = X.e_perp, the in-plane (nL) transverse coordinate about the bin's
// ridge direction e_r = the in-plane part of the bin's mass-weighted mean X (first pass),
// e_perp = nL x e_r. H_z(r) = sqrt(<z^2> - <z>^2), the transverse width sqrt(<w^2> - <w>^2).
// Plus per class the masses below r_min and at/above r_max, and the excluded-near-remnant mass.
// Background-agnostic as tde_lag (the Kerr nodal precession shows as nL drifting from n0).
constexpr int kStrB = 20, kStrQ = 9;
constexpr int kStrP1 = 3 + 2*kStrB*3;                // L (3), per class/bin sum dm X (3)
constexpr int kStrP2 = 2*kStrB*kStrQ + 2*2 + 1;      // + per class M(<rmin), M(>=rmax); M_excl

void TDEStream(std::vector<std::string> &L, std::vector<Real> &V, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  const TDECellAccess A = TDEAccess(pm);
  TDEHill H;
  TDEHillSphere(pm, A, H);
  const Real xc[3] = {H.xc[0], H.xc[1], H.xc[2]};
  const Real rex = (H.rH > 0.0) ? tde_red.stream_rexcl*H.rH : 0.0, rex2 = rex*rex;
  const Real rhos = tde_red.stream_rho;
  const Real rmin = tde_red.stream_rmin, rmax = tde_red.stream_rmax;
  const Real lrmin = Kokkos::log(rmin), idl = kStrB/Kokkos::log(rmax/rmin);
  // the cell's class*kStrB + bin, or -1 (outside the radial range or not selected);
  // -2 below r_min, -3 at/above r_max (selected), -4 excluded near the remnant
  auto sel = KOKKOS_LAMBDA(const TDECell &c, int &cls) -> int {
    cls = (c.E < 0.0) ? 0 : 1;
    if (!c.ok || !(c.rho > rhos)) return -1;
    Real d2 = 0.0;
    for (int a = 0; a < 3; ++a) d2 += (c.x[a] - xc[a])*(c.x[a] - xc[a]);
    if (d2 < rex2) return -4;
    if (c.r < rmin) return -2;
    if (!(c.r < rmax)) return -3;
    int b = static_cast<int>(Kokkos::floor((Kokkos::log(c.r) - lrmin)*idl));
    b = b < 0 ? 0 : (b >= kStrB ? kStrB - 1 : b);
    return cls*kStrB + b;
  };
  std::vector<Real> p1;
  fixred::FixHist<6>(pmbp, kStrP1, KOKKOS_LAMBDA(int m, int k, int j, int i, int *b, Real *w) {
    for (int q = 0; q < 6; ++q) { b[q] = -1; w[q] = 0.0; }
    TDECell c; A.Get(m, k, j, i, c);
    int cls;
    const int cb = sel(c, cls);
    if (cb < 0) return;
    const Real dm = c.D*c.dV;
    Real l[3], S[3];
    for (int a = 0; a < 3; ++a) S[a] = c.S[a]*c.dV;
    Cross(c.X, S, l);
    for (int a = 0; a < 3; ++a) {
      b[a] = a; w[a] = l[a];
      b[3 + a] = 3 + 3*cb + a; w[3 + a] = dm*c.X[a];
    }
  }, p1);
  Real nL[3], n0[3] = {tde_red.n0[0], tde_red.n0[1], tde_red.n0[2]};
  const Real ln = sqrt(p1[0]*p1[0] + p1[1]*p1[1] + p1[2]*p1[2]);
  for (int a = 0; a < 3; ++a) nL[a] = (ln > 0.0) ? p1[a]/ln : n0[a];
  // ridge frames per class/bin: e_perp = nL x (in-plane part of the mean X), normalised
  Real ep[2*kStrB*3];
  for (int q = 0; q < 2*kStrB; ++q) {
    Real x[3], xn = 0.0, e[3], ee = 0.0;
    for (int a = 0; a < 3; ++a) { x[a] = p1[3 + 3*q + a]; xn += x[a]*nL[a]; }
    for (int a = 0; a < 3; ++a) x[a] -= xn*nL[a];
    Cross(nL, x, e);
    for (int a = 0; a < 3; ++a) ee += e[a]*e[a];
    ee = sqrt(ee);
    for (int a = 0; a < 3; ++a) ep[3*q + a] = (ee > 0.0) ? e[a]/ee : 0.0;
  }
  std::vector<Real> p2;
  constexpr int kOff = 2*kStrB*kStrQ;
  fixred::FixHist<kStrQ>(pmbp, kStrP2, KOKKOS_LAMBDA(int m, int k, int j, int i, int *b, Real *w) {
    for (int q = 0; q < kStrQ; ++q) { b[q] = -1; w[q] = 0.0; }
    TDECell c; A.Get(m, k, j, i, c);
    int cls;
    const int cb = sel(c, cls);
    const Real dm = c.D*c.dV;
    if (cb == -1) return;
    if (cb == -2) { b[0] = kOff + 2*cls; w[0] = dm; return; }
    if (cb == -3) { b[0] = kOff + 2*cls + 1; w[0] = dm; return; }
    if (cb == -4) { b[0] = kOff + 4; w[0] = dm; return; }
    Real z0 = 0.0, zL = 0.0, wp = 0.0;
    for (int a = 0; a < 3; ++a) {
      z0 += c.X[a]*n0[a]; zL += c.X[a]*nL[a]; wp += c.X[a]*ep[3*cb + a];
    }
    const Real v[kStrQ] = {dm, dm*c.r, dm*z0, dm*z0*z0, dm*zL, dm*zL*zL, dm*wp, dm*wp*wp, dm*c.K};
    for (int q = 0; q < kStrQ; ++q) { b[q] = kStrQ*cb + q; w[q] = v[q]; }
  }, p2);
  L.clear(); V.clear();
  HillColumns(A, H, L, V);
  const char *ax = "xyz";
  L.push_back("rho_stream"); V.push_back(rhos);
  L.push_back("r_excl"); V.push_back(rex);
  for (int a = 0; a < 3; ++a) { L.push_back(std::string("n0_") + ax[a]); V.push_back(n0[a]); }
  for (int a = 0; a < 3; ++a) { L.push_back(std::string("nL_") + ax[a]); V.push_back(nL[a]); }
  for (int a = 0; a < 3; ++a) { L.push_back(std::string("Ldeb_") + ax[a]); V.push_back(p1[a]); }
  const char *cn[2] = {"b", "u"};
  const char *qn[kStrQ] = {"M", "Mr", "Mz0", "Mz0z0", "MzL", "MzLzL", "Mw", "Mww", "MK"};
  for (int cl = 0; cl < 2; ++cl) for (int bn = 0; bn < kStrB; ++bn) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s%02d[%.4g,%.4g)_", cn[cl], bn,
                  rmin*std::pow(rmax/rmin, static_cast<Real>(bn)/kStrB),
                  rmin*std::pow(rmax/rmin, static_cast<Real>(bn + 1)/kStrB));
    for (int q = 0; q < kStrQ; ++q) {
      L.push_back(std::string(buf) + qn[q]); V.push_back(p2[kStrQ*(cl*kStrB + bn) + q]);
    }
  }
  for (int cl = 0; cl < 2; ++cl) {
    L.push_back(std::string(cn[cl]) + "_M_below_rmin"); V.push_back(p2[kOff + 2*cl]);
    L.push_back(std::string(cn[cl]) + "_M_above_rmax"); V.push_back(p2[kOff + 2*cl + 1]);
  }
  L.push_back("M_excl_remnant"); V.push_back(p2[kOff + 4]);
}

//------------------------------------------------------------------------------------------
// tde_ham (user 2026-12-03, after magweb's 01562323 GrassHamiltonianDiag): the CFC Hamiltonian
// constraint (gamma_ij = psi^4 delta_ij, K = 0) with three choices of the traceless curvature,
// in the RESIDUAL form about the analytic trumpet (psi = psi0 + dpsi; the background satisfies
// Delta psi0 = -Ahat0^2/(8 psi0^7), cfc.hpp:212's identity; only dpsi is finite-differenced,
// so H is finite at the puncture):
//   H = Delta_FD(psi - psi0) + 2 pi Utilde/psi + (Ahat^2 psi^-7 - Ahat0^2 psi0^-7)/8,
//   Utilde = tau + D (densitized, as CFC builds it), Ahat_ij = psi^2 K_ij (flat indices),
//   Ahat^2 = sum_ab Ahat_ab^2, Delta_FD the 7-point stencil (the multigrid operator's).
//   X     : the solver's Ahat = psi^2 adm.vK_dd (= (LX) + its Ahat0 anchor; xCFC, no TT part);
//   Lb    : kcfc, psi^6 (L beta')^flat_FD/(2 alpha) (beta' the stored shift; xidot drops out);
//   Lb_bg : kcfc_bg (the production tau_source_K): Lb with the background's (L beta0)_FD replaced
//           by its identity 2 alpha0 psi0^-6 Ahat0 (dyn_grmhd_killing.cpp:1386-1406).
//   H_bg  : Delta_FD psi0 + Ahat0^2 psi0^-7/8, the background's own discretisation residual
//           (a check of the residual form; reported where r_BH >= red_ham_rexcl).
// psi, alpha, beta, Ahat_X are the metric assembled at this time level (with solve_interval > 1
// the extrapolated solve), Utilde the current state, so H_X also carries the solve's lag.
// Regions (excised cells never): star = rho >= red_ham_rho_min (default 1e-3 rho_c); far =
// r_BH >= red_ham_rexcl (default 3 M); all. Per region: V and sum dV of H_X^2, H_Lb^2, H_Lbbg^2,
// (2 pi Utilde/psi)^2, |Ahat_Lb - Ahat_X|^2, |Ahat_Lbbg - Ahat_X|^2, |Ahat_X|^2, |Ahat_Lbbg|^2;
// written as L2 = sqrt(sum/V); plus max|H_X|, max|H_Lbbg| in star and far, and L2(H_bg) far.
constexpr int kHamR = 3, kHamQ = 9, kHamN = kHamR*kHamQ + 1;

struct TDEHamAccess {
  DvceArray5D<Real> u0, w0, psi0, ap0;
  AthenaTensor<Real, TensorSymm::NONE, 3, 0> alpha, psi4;
  AthenaTensor<Real, TensorSymm::NONE, 3, 1> beta_u, beta0;
  AthenaTensor<Real, TensorSymm::SYM2, 3, 2> vK, a0d;
  DvceArray4D<bool> exc;
  bool use_exc = false;
  DualArray1D<RegionSize> size;
  int is, js, ks, nx1, nx2, nx3;
  Real xb[3], rho_s, r2ex;
  // out: [0..8] the per-cell quantities (H_X, H_Lb, H_Lbbg, mat, dAL2, dAB2, aX2, aB2, H_bg),
  // flags: bit 0 ok (not excised), bit 1 star, bit 2 far
  template <int NG>
  KOKKOS_INLINE_FUNCTION int Get(const int m, const int k, const int j, const int i,
                                 Real *q) const {
    const auto &sz = size.d_view(m);
    const Real idx[3] = {1.0/sz.dx1, 1.0/sz.dx2, 1.0/sz.dx3};
    if (use_exc && exc(m, k, j, i)) return 0;
    auto ps = [&](int kk, int jj, int ii) { return Kokkos::pow(psi4(m, kk, jj, ii), 0.25); };
    auto dp = [&](int kk, int jj, int ii) { return ps(kk, jj, ii) - psi0(m, 0, kk, jj, ii); };
    auto p0 = [&](int kk, int jj, int ii) { return psi0(m, 0, kk, jj, ii); };
    const Real psi = ps(k, j, i), pz = p0(k, j, i);
    const Real d0 = psi - pz;
    const Real lap = (dp(k, j, i+1) + dp(k, j, i-1) - 2.0*d0)*idx[0]*idx[0]
                   + (dp(k, j+1, i) + dp(k, j-1, i) - 2.0*d0)*idx[1]*idx[1]
                   + (dp(k+1, j, i) + dp(k-1, j, i) - 2.0*d0)*idx[2]*idx[2];
    const Real lap0 = (p0(k, j, i+1) + p0(k, j, i-1) - 2.0*pz)*idx[0]*idx[0]
                    + (p0(k, j+1, i) + p0(k, j-1, i) - 2.0*pz)*idx[1]*idx[1]
                    + (p0(k+1, j, i) + p0(k-1, j, i) - 2.0*pz)*idx[2]*idx[2];
    const Real mat = 2.0*M_PI*(u0(m, IEN, k, j, i) + u0(m, IDN, k, j, i))/psi;
    const Real p2 = psi*psi, p6 = p2*p2*p2, ip7 = 1.0/(p6*psi);
    const Real ip0_7 = 1.0/(pz*pz*pz*pz*pz*pz*pz);
    const Real al = alpha(m, k, j, i), ia2 = 0.5/al;
    const Real ap6z = ap0(m, 0, k, j, i)/(pz*pz*pz*pz*pz*pz*pz);   // alpha0 psi0^-6
    Real db[3][3], db0[3][3];
    for (int a = 0; a < 3; ++a) {
      for (int c = 0; c < 3; ++c) {
        db[a][c] = Dx<NG>(a, idx, beta_u, m, c, k, j, i);   // d_a beta^c
        db0[a][c] = Dx<NG>(a, idx, beta0, m, c, k, j, i);
      }
    }
    const Real dv = db[0][0] + db[1][1] + db[2][2], dv0 = db0[0][0] + db0[1][1] + db0[2][2];
    Real aX2 = 0.0, aL2 = 0.0, aB2 = 0.0, dAL = 0.0, dAB = 0.0, a02 = 0.0;
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        const Real lb = db[a][b] + db[b][a] - ((a == b) ? 2.0/3.0*dv : 0.0);
        const Real lb0 = db0[a][b] + db0[b][a] - ((a == b) ? 2.0/3.0*dv0 : 0.0);
        const Real A0 = a0d(m, a, b, k, j, i);
        const Real aX = p2*vK(m, a, b, k, j, i);
        const Real aL = p6*lb*ia2;
        const Real aB = p6*(lb - (lb0 - 2.0*ap6z*A0))*ia2;
        aX2 += aX*aX; aL2 += aL*aL; aB2 += aB*aB; a02 += A0*A0;
        dAL += (aL - aX)*(aL - aX); dAB += (aB - aX)*(aB - aX);
      }
    }
    const Real bgt = 0.125*a02*ip0_7;
    q[0] = lap + mat + 0.125*aX2*ip7 - bgt;
    q[1] = lap + mat + 0.125*aL2*ip7 - bgt;
    q[2] = lap + mat + 0.125*aB2*ip7 - bgt;
    q[3] = mat; q[4] = dAL; q[5] = dAB; q[6] = aX2; q[7] = aB2;
    q[8] = lap0 + bgt;
    const Real x = CellCenterX(i - is, nx1, sz.x1min, sz.x1max) - xb[0];
    const Real y = CellCenterX(j - js, nx2, sz.x2min, sz.x2max) - xb[1];
    const Real z = CellCenterX(k - ks, nx3, sz.x3min, sz.x3max) - xb[2];
    int fl = 1;
    if (w0(m, IDN, k, j, i) >= rho_s) fl |= 2;
    if (x*x + y*y + z*z >= r2ex) fl |= 4;
    return fl;
  }
};

template <int NG>
void TDEHamImpl(std::vector<std::string> &L, std::vector<Real> &V, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  cfc::CFC *pc = pmbp->pcfc;
  TDEHamAccess H;
  H.u0 = pmbp->pmhd->u0; H.w0 = pmbp->pmhd->w0;
  H.psi0 = pc->u_psi0; H.ap0 = pc->u_alpha0_psi0;
  H.alpha = pmbp->padm->adm.alpha; H.psi4 = pmbp->padm->adm.psi4;
  H.beta_u = pmbp->padm->adm.beta_u; H.beta0 = pc->beta0_u;
  H.vK = pmbp->padm->adm.vK_dd; H.a0d = pc->a0_dd;
  H.use_exc = pmbp->pcoord->coord_data.bh_excise;
  H.exc = pmbp->pcoord->excision_floor;
  H.size = pmbp->pmb->mb_size;
  auto &indcs = pm->mb_indcs;
  H.is = indcs.is; H.js = indcs.js; H.ks = indcs.ks;
  H.nx1 = indcs.nx1; H.nx2 = indcs.nx2; H.nx3 = indcs.nx3;
  pc->BHPosition(pm->time, H.xb);
  H.rho_s = tde_red.ham_rho; H.r2ex = tde_red.ham_rexcl*tde_red.ham_rexcl;
  Real s[kHamN];
  fixred::FixSum<kHamN>(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i, Real *t) {
    for (int n = 0; n < kHamN; ++n) t[n] = 0.0;
    Real q[9];
    const int fl = H.template Get<NG>(m, k, j, i, q);
    if (!(fl & 1)) return;
    const auto &sz = H.size.d_view(m);
    const Real dV = sz.dx1*sz.dx2*sz.dx3;
    const Real v[kHamQ] = {dV, q[0]*q[0]*dV, q[1]*q[1]*dV, q[2]*q[2]*dV, q[3]*q[3]*dV,
                           q[4]*dV, q[5]*dV, q[6]*dV, q[7]*dV};
    const bool in[kHamR] = {(fl & 2) != 0, (fl & 4) != 0, true};
    for (int r = 0; r < kHamR; ++r) {
      if (!in[r]) continue;
      for (int n = 0; n < kHamQ; ++n) t[r*kHamQ + n] = v[n];
    }
    if (fl & 4) t[kHamR*kHamQ] = q[8]*q[8]*dV;
  }, s);
  // maxima: |H_X|, |H_Lbbg| over star and far
  Real mx[4];
  int64_t key;
  const int qi[2] = {0, 2}, rb[2] = {2, 4};
  for (int a = 0; a < 2; ++a) {
    for (int b = 0; b < 2; ++b) {
      const int qq = qi[a], rr = rb[b];
      fixred::ArgMax(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i) {
        Real q[9];
        const int fl = H.template Get<NG>(m, k, j, i, q);
        return ((fl & 1) && (fl & rr)) ? Kokkos::fabs(q[qq])
                                       : -Kokkos::Experimental::infinity<Real>::value;
      }, mx[2*a + b], key);
    }
  }
  const char *rn[kHamR] = {"star", "far", "all"};
  const char *qn[kHamQ] = {"V", "HX", "HLb", "HLbbg", "matter", "dAhat_Lb", "dAhat_Lbbg",
                           "AhatX", "AhatLbbg"};
  for (int r = 0; r < kHamR; ++r) {
    const Real vol = s[r*kHamQ];
    for (int n = 0; n < kHamQ; ++n) {
      L.push_back(std::string(n == 0 ? "" : "L2_") + qn[n] + "_" + rn[r]);
      V.push_back(n == 0 ? vol : (vol > 0.0 ? std::sqrt(s[r*kHamQ + n]/vol) : 0.0));
    }
  }
  L.push_back("L2_Hbg_far");
  V.push_back(s[kHamQ] > 0.0 ? std::sqrt(s[kHamR*kHamQ]/s[kHamQ]) : 0.0);
  const char *mn[4] = {"max_HX_star", "max_HX_far", "max_HLbbg_star", "max_HLbbg_far"};
  for (int a = 0; a < 4; ++a) { L.push_back(mn[a]); V.push_back(mx[a] > 0.0 ? mx[a] : 0.0); }
  L.push_back("cfc_solve_interval");
  V.push_back(static_cast<Real>(pc->cfc_solve_interval_));
}

//! K-034 (spin code, user 2026-12-04): tde_ham on the Kerr background (<cfc> kerr_background).
//! The per-cell quantities come from cfc::CFC::KerrHamCells (cfc_kerr.cpp: the Kerr psi
//! equation -Dt^2 u + (Rt/8) u = rhs in the same residual form, Dt^2 the MG's flux operator
//! with gt^ij at the face centres, Ahat contracted with gt, (Lt beta_H) with the hole-frame
//! shift); regions, sums, maxima and the column names are TDEHamImpl's, so the readers of
//! the flat rows read these unchanged. H_bg now includes -(Rt/8) psi0.
void TDEHamKerr(std::vector<std::string> &L, std::vector<Real> &V, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  cfc::CFC *pc = pmbp->pcfc;
  auto &indcs = pm->mb_indcs;
  const int nmb = pmbp->nmb_thispack;
  DvceArray5D<Real> q("tde_ham_kerr", nmb, cfc::CFC::kKerrHamN, indcs.nx3, indcs.nx2,
                      indcs.nx1);
  pc->KerrHamCells(q);
  auto w0 = pmbp->pmhd->w0;
  auto size = pmbp->pmb->mb_size;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  Real xb[3];
  pc->BHPosition(pm->time, xb);
  const Real xb0 = xb[0], xb1 = xb[1], xb2 = xb[2];
  const Real rho_s = tde_red.ham_rho, r2ex = tde_red.ham_rexcl*tde_red.ham_rexcl;
  // flags: bit 0 ok (not excised), bit 1 star, bit 2 far (TDEHamAccess::Get's)
  auto flags = KOKKOS_LAMBDA(int m, int k, int j, int i) -> int {
    if (q(m, 9, k - ks, j - js, i - is) == 0.0) return 0;
    const auto &sz = size.d_view(m);
    const Real x = CellCenterX(i - is, nx1, sz.x1min, sz.x1max) - xb0;
    const Real y = CellCenterX(j - js, nx2, sz.x2min, sz.x2max) - xb1;
    const Real z = CellCenterX(k - ks, nx3, sz.x3min, sz.x3max) - xb2;
    int fl = 1;
    if (w0(m, IDN, k, j, i) >= rho_s) fl |= 2;
    if (x*x + y*y + z*z >= r2ex) fl |= 4;
    return fl;
  };
  Real s[kHamN];
  fixred::FixSum<kHamN>(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i, Real *t) {
    for (int n = 0; n < kHamN; ++n) t[n] = 0.0;
    const int fl = flags(m, k, j, i);
    if (!(fl & 1)) return;
    const int kq = k - ks, jq = j - js, iq = i - is;
    const auto &sz = size.d_view(m);
    const Real dV = sz.dx1*sz.dx2*sz.dx3;
    Real v[kHamQ];
    v[0] = dV;
    for (int n = 0; n < 4; ++n) v[1 + n] = q(m, n, kq, jq, iq)*q(m, n, kq, jq, iq)*dV;
    for (int n = 4; n < 8; ++n) v[1 + n] = q(m, n, kq, jq, iq)*dV;
    const bool in[kHamR] = {(fl & 2) != 0, (fl & 4) != 0, true};
    for (int r = 0; r < kHamR; ++r) {
      if (!in[r]) continue;
      for (int n = 0; n < kHamQ; ++n) t[r*kHamQ + n] = v[n];
    }
    if (fl & 4) t[kHamR*kHamQ] = q(m, 8, kq, jq, iq)*q(m, 8, kq, jq, iq)*dV;
  }, s);
  Real mx[4];
  int64_t key;
  const int qi[2] = {0, 2}, rb[2] = {2, 4};
  for (int a = 0; a < 2; ++a) {
    for (int b = 0; b < 2; ++b) {
      const int qq = qi[a], rr = rb[b];
      fixred::ArgMax(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i) {
        const int fl = flags(m, k, j, i);
        return ((fl & 1) && (fl & rr)) ? Kokkos::fabs(q(m, qq, k - ks, j - js, i - is))
                                       : -Kokkos::Experimental::infinity<Real>::value;
      }, mx[2*a + b], key);
    }
  }
  const char *rn[kHamR] = {"star", "far", "all"};
  const char *qn[kHamQ] = {"V", "HX", "HLb", "HLbbg", "matter", "dAhat_Lb", "dAhat_Lbbg",
                           "AhatX", "AhatLbbg"};
  for (int r = 0; r < kHamR; ++r) {
    const Real vol = s[r*kHamQ];
    for (int n = 0; n < kHamQ; ++n) {
      L.push_back(std::string(n == 0 ? "" : "L2_") + qn[n] + "_" + rn[r]);
      V.push_back(n == 0 ? vol : (vol > 0.0 ? std::sqrt(s[r*kHamQ + n]/vol) : 0.0));
    }
  }
  L.push_back("L2_Hbg_far");
  V.push_back(s[kHamQ] > 0.0 ? std::sqrt(s[kHamR*kHamQ]/s[kHamQ]) : 0.0);
  const char *mn[4] = {"max_HX_star", "max_HX_far", "max_HLbbg_star", "max_HLbbg_far"};
  for (int a = 0; a < 4; ++a) { L.push_back(mn[a]); V.push_back(mx[a] > 0.0 ? mx[a] : 0.0); }
  L.push_back("cfc_solve_interval");
  V.push_back(static_cast<Real>(pc->cfc_solve_interval_));
}

void TDEHam(std::vector<std::string> &L, std::vector<Real> &V, Mesh *pm) {
  L.clear(); V.clear();
  if (pm->pmb_pack->pcfc == nullptr) return;
  if (pm->pmb_pack->pcfc->KerrOn()) { TDEHamKerr(L, V, pm); return; }   // K-034
  switch (pm->mb_indcs.ng) {   // the FD order of the shift derivatives = the ghost width
    case 2: TDEHamImpl<2>(L, V, pm); break;
    case 3: TDEHamImpl<3>(L, V, pm); break;
    case 4: TDEHamImpl<4>(L, V, pm); break;
    default: break;
  }
}

void TDEReduction(const std::string &var, std::vector<std::string> &L, std::vector<Real> &V,
                  Mesh *pm) {
  if (var == "tde_moments") {
    TDEMoments(L, V, pm);
  } else if (var == "tde_tier1") {
    TDETier1(L, V, pm);
  } else if (var == "tde_dmde") {
    TDEDmde(L, V, pm);
  } else if (var == "tde_spin") {
    TDESpin(L, V, pm);
  } else if (var == "tde_spin_core") {
    TDESpinCore(L, V, pm);
  } else if (var == "tde_ham") {
    TDEHam(L, V, pm);
  } else if (var == "tde_lag") {
    TDELag(L, V, pm);
  } else if (var == "tde_stream") {
    TDEStream(L, V, pm);
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "file_type = red: unknown variable '" << var << "' (tde_moments, "
              << "tde_tier1, tde_dmde, tde_spin, tde_spin_core, tde_ham, tde_lag, tde_stream)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  RedCheckNonNeg(var.c_str(), L, V, pm->time);   // R-302 3(b)
}

}  // namespace

#endif  // PGEN_DYN_GRMHD_TDE_REDUCTIONS_HPP_
