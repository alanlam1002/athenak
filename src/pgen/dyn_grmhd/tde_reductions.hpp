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
//!   tde_ham      the CFC Hamiltonian constraint with xCFC / kcfc / kcfc_bg Ahat (user 2026-12-03).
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

#include <cstdio>
#include <string>
#include <vector>

#include "utils/fix_reduce.hpp"
#include "utils/finite_diff.hpp"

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
  {
    const Real rs = pin->GetOrAddReal("problem", "red_rstar", 0.677);
    const Real rt = pin->GetOrAddReal("problem", "red_rt", 16.4);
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
constexpr int kMomB = 137;   // pass B: every moment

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
}

//------------------------------------------------------------------------------------------
// tde_tier1 (R-298 Tier 1)
constexpr int kT1Bins = 5;            // rho/rho_c0 >= 1e-3, 1e-2, 0.1, 1, 2
constexpr int kT1 = 2*kT1Bins + 13;   // the sums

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
  const char *nm[13] = {"M", "M_excl", "E_Killing", "L_z", "P_x", "P_y", "P_z",
                        "M_bound_E", "M_bound_EB", "M_L", "mdot_in_r1", "mdot_in_r2",
                        "M_in_rm"};
  for (int q = 0; q < 13; ++q) { L.push_back(nm[q]); V.push_back(s[2*kT1Bins + q]); }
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
constexpr int kHtot = kHoffEc + kHE*kHC;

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
}

void TDEDmde(std::vector<std::string> &L, std::vector<Real> &V, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  const TDECellAccess A = TDEAccess(pm);
  const Real rcut = tde_red.hist_rcut, idE = 1.0/tde_red.hist_dE;
  std::vector<Real> h;
  fixred::FixHist<4>(pmbp, kHtot, KOKKOS_LAMBDA(int m, int k, int j, int i, int *b, Real *w) {
    for (int q = 0; q < 4; ++q) { b[q] = -1; w[q] = 0.0; }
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
  }, h);
  L.clear(); V.clear();
  L.push_back("dE"); V.push_back(tde_red.hist_dE);
  L.push_back("rcut"); V.push_back(rcut);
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
constexpr int kSpinNR = 4, kSpinA = 7, kSpinB = 16;

void TDESpin(std::vector<std::string> &L, std::vector<Real> &V, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  const TDECellAccess A = TDEAccess(pm);
  Real rmax, cm[7];
  TDERhoMaxCell(pmbp, A, rmax, cm);
  const Real xm[3] = {cm[0], cm[1], cm[2]}, vm[3] = {cm[3], cm[4], cm[5]};
  const Real r2q[3] = {tde_red.spin_r[0]*tde_red.spin_r[0], tde_red.spin_r[1]*tde_red.spin_r[1],
                       tde_red.spin_r[2]*tde_red.spin_r[2]};
  const Real rthr = tde_red.spin_rhofrac*rmax;
  Real pa[kSpinNR*kSpinA];
  fixred::FixSum<kSpinNR*kSpinA>(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i, Real *t) {
    for (int n = 0; n < kSpinNR*kSpinA; ++n) t[n] = 0.0;
    TDECell c; A.Get(m, k, j, i, c);
    if (!c.ok) return;
    Real Y[3], d2 = 0.0;
    for (int a = 0; a < 3; ++a) { Y[a] = c.x[a] - xm[a]; d2 += Y[a]*Y[a]; }
    const bool in[kSpinNR] = {d2 < r2q[0], d2 < r2q[1], d2 < r2q[2], d2 < r2q[2] && c.rho > rthr};
    const Real dm = c.D*c.dV;
    for (int q = 0; q < kSpinNR; ++q) {
      if (!in[q]) continue;
      Real *u = t + q*kSpinA;
      u[0] = dm;
      for (int a = 0; a < 3; ++a) { u[1 + a] = dm*Y[a]; u[4 + a] = dm*(c.v[a] - vm[a]); }
    }
  }, pa);
  Real xc[kSpinNR][3], vc[kSpinNR][3];
  for (int q = 0; q < kSpinNR; ++q) {
    const Real *u = pa + q*kSpinA;
    for (int a = 0; a < 3; ++a) {
      xc[q][a] = xm[a] + (u[0] > 0.0 ? u[1 + a]/u[0] : 0.0);
      vc[q][a] = vm[a] + (u[0] > 0.0 ? u[4 + a]/u[0] : 0.0);
    }
  }
  // flatten for the device lambda
  Real cc[kSpinNR*6];
  for (int q = 0; q < kSpinNR; ++q) for (int a = 0; a < 3; ++a) {
    cc[6*q + a] = xc[q][a]; cc[6*q + 3 + a] = vc[q][a];
  }
  Real pb[kSpinNR*kSpinB];
  fixred::FixSum<kSpinNR*kSpinB>(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i, Real *t) {
    for (int n = 0; n < kSpinNR*kSpinB; ++n) t[n] = 0.0;
    TDECell c; A.Get(m, k, j, i, c);
    if (!c.ok) return;
    Real d2 = 0.0;
    for (int a = 0; a < 3; ++a) d2 += (c.x[a] - xm[a])*(c.x[a] - xm[a]);
    const bool in[kSpinNR] = {d2 < r2q[0], d2 < r2q[1], d2 < r2q[2], d2 < r2q[2] && c.rho > rthr};
    const Real dm = c.D*c.dV;
    for (int q = 0; q < kSpinNR; ++q) {
      if (!in[q]) continue;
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
      Sym2(u, n, dm, Y);
    }
  }, pb);
  L.clear(); V.clear();
  const char *rn[kSpinNR] = {"r1", "r2", "r3", "rho"};
  const char *ax = "xyz";
  const char *ij[6] = {"xx", "xy", "xz", "yy", "yz", "zz"};
  for (int a = 0; a < 3; ++a) { L.push_back(std::string("xm_") + ax[a]); V.push_back(xm[a]); }
  L.push_back("rho_m"); V.push_back(rmax);
  for (int q = 0; q < kSpinNR; ++q) {
    const std::string p = std::string(rn[q]) + "_";
    const Real *u = pb + q*kSpinB;
    for (int a = 0; a < 3; ++a) { L.push_back(p + "xc_" + ax[a]); V.push_back(xc[q][a]); }
    L.push_back(p + "M"); V.push_back(u[0]);
    for (int a = 0; a < 3; ++a) { L.push_back(p + "corr_DY_" + ax[a]); V.push_back(u[1 + a]); }
    for (int a = 0; a < 3; ++a) { L.push_back(p + "Jspin_D_" + ax[a]); V.push_back(u[4 + a]); }
    for (int a = 0; a < 3; ++a) { L.push_back(p + "Jspin_S_" + ax[a]); V.push_back(u[7 + a]); }
    for (int a = 0; a < 6; ++a) { L.push_back(p + "I_" + ij[a]); V.push_back(u[10 + a]); }
  }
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

void TDEHam(std::vector<std::string> &L, std::vector<Real> &V, Mesh *pm) {
  L.clear(); V.clear();
  if (pm->pmb_pack->pcfc == nullptr) return;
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
  } else if (var == "tde_ham") {
    TDEHam(L, V, pm);
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "file_type = red: unknown variable '" << var << "' (tde_moments, "
              << "tde_tier1, tde_dmde, tde_spin, tde_ham)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

}  // namespace

#endif  // PGEN_DYN_GRMHD_TDE_REDUCTIONS_HPP_
