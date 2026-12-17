//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file z4c_cartoon_test.cpp
//! \brief Unit test of the Z4c Cartoon fill (M1, chat/0003 1.5 + chat/0004 1C).
//!
//! An analytic, exactly axisymmetric 3D field is written on the y = 0 plane (u0, every
//! cell with x > 0, x1/x2 ghosts included). Then
//!   1. the D-002 axis boundary fills x < 0 on u0          -> err_axis   (exact)
//!   2. CartoonFill (K12, K3) fills u_cart                -> err_ghost  (interp order)
//!                                                            err_corner (x < 0, y != 0)
//!   3. the D-008 pi-copy is cross-checked against direct
//!      interpolation at rho for the x < 0 cells            -> err_xcheck (exact)
//!   4. d_y, d_yy, d_xy, d_yz at y = 0 by the Z4c FD
//!      operators on u_cart vs analytic derivatives         -> err_dy ... (FD order)
//! The field has a rotating part (beta^y, Gam^y, A_xy, A_yz, g_xy, g_yz all nonzero on
//! y = 0), so every entry of the parity table and of the rotation is exercised. g-tilde
//! and A-tilde satisfy det = 1 and tr = 0 exactly, so the algebraic constraints on the
//! ghost planes move the ghosts by no more than the interpolation error. Analytic
//! derivatives use hyper-dual numbers (exact first and mixed second derivatives).
//!
//! The exact checks (1, 3) are gates: the pgen exits nonzero if they fail, so a run with
//! a deliberately wrong parity entry (<problem> wrong_parity = <z4c variable name>) must
//! fail. Z4cCartesianPos is also checked against the analytic midpoints (R6).
//! Convergence orders are judged by the pytest driver from the CARTOON_RESULT
//! lines.
//! <problem> ntime > 0 also times the fill against CalcRHS.
//!
//! Frame (D-017): physical (x, y, z) = mesh (x1, -x3, x2); symmetry axis = mesh x2.
//! Every field is built and checked in mesh components; the analytic state is
//! evaluated on the plane at mesh (x1, x2) = (R, z). AnalyticState takes the MESH
//! coordinates (x1, x3, x2) as its (x, y, z) arguments and returns mesh components: a
//! field in mesh coordinates, so its handedness does not matter to the fill.
//!
//! M2a (chat/0009) adds, after the fill checks:
//!   A. ADMToZ4c on rotating axisymmetric ADM data built from AnalyticState
//!      (g = psi^4 g-tilde, K = psi^4 (A-tilde + g-tilde Khat/3)):
//!        err_adm2z4c  chi, g-tilde, Khat, A-tilde on the whole plane    (exact, gate)
//!        err_gam      Gamma-tilde^i = -d_j g-tilde^ij in the interior   (FD order)
//!   B. Schwarzschild, isotropic (psi = 1 + M/2r, K = 0), and
//!   C. Kerr in Kerr-Schild coordinates, spin bh_spin along physical +z = mesh +x2,
//!      mapped to mesh components with D-017 (odd number of y indices -> minus sign);
//!      both centred on the axis at mesh x2 = bh_zc, outside the domain. ADMToZ4c, then
//!      ADMConstraints (Cartoon caches) on the exact ADM data:
//!        err_H_*, err_M_* (max |M_i|), err_Z_* (sqrt max Z) in the interior (FD order)
//!
//! M2f (chat/0010, chat/0013) adds the FastFlow Cartoon point evaluation
//! (z4c/fastflow_cartoon.hpp) on the same rotating field (g = g-tilde, K = A-tilde in
//! u_adm): at physical points with rho = f dx1 (f = 0.03 ... 10) and several azimuths,
//! the physical-frame g, K and d_k g against the analytic values and hyper-dual
//! derivatives:
//!        err_ffg, err_ffK           (interpolation order 2 ng)
//!        err_ffdg_far  (rho >= dx1), err_ffdg_axis (rho < dx1)   (order 2 ng - 1)
//!
//! M2e B2 (chat/0023) adds Z4cWeyl on the exact data B and C (hole off the tetrad origin,
//! so psi4 != 0; with spin Im psi4 != 0). The reference is the vacuum identity
//! psi4 = -(E_ab - i B_ab) q^a q^b/2, q = e_theta - i e_phi, E and B from R_ij, K_ij and
//! D_k K_ij, evaluated in the physical frame (polar axis z) with 8th-order differences of
//! the physical Cartesian data: no Cartoon code, no D-017 mapping.
//!        err_psi4re_*, err_psi4im_*  r psi4 in the interior            (FD order)
//!        max_psi4re_*, max_psi4im_*  size of the reference (must not be 0)
//!
//! M2e B3 (chat/0023) adds the psi4 extraction: WaveExtr on sphere 0, modes from psi_out.
//!   A. u_weyl = sum_l (c_l + i d_l) (r/R)^l exp(R^2 - r^2) -2Y_l0, l = 2 ... 8, on the
//!      active cells only (ghosts = 1e30: MeshBlock ghosts come from the u_weyl exchange,
//!      the axis ghosts from WaveExtr). Exact modes c_l + i d_l:
//!        err_wx_l0    max over l of the m = 0 error     (interpolation order 2 ng)
//!        max_wx_m     largest |m != 0| mode             (round-off, gate)
//!        err_wx_ghost axis ghosts WaveExtr filled, r < 1 (round-off, gate)
//!        err_wx_axis  CartoonScalarPoint at rho = 0.03 ... 1.6 dx1     (order 2 ng);
//!      the last two see a wrong axis parity, which the modes hardly do (psi4 ~ rho^2)
//!   B. the regular l = 2, m = 0 even-parity TT wave (Teukolsky 1982 angular functions,
//!      A = 15 j_2(wr)/(wr)^2 cos p; trace, divergence and wave equation checked
//!      symbolically) with amplitude +-a, Z4cWeyl, exchange, WaveExtr; half the
//!      difference of the two removes the O(a^2) terms. Exact r psi4 in closed form:
//!        err_wx_teuk    error over all (l, m) / the exact (2, 0) mode    (FD order)
//!        max_wx_teuk    the exact (2, 0) mode / a (must not be 0)
//!
//! M2e B5a (chat/0023): H of two Brill-Lindquist punctures (masses 1 and 0.6 on the axis
//! at mesh x2 = bh_zc and -bh_zc, outside the domain), as B (K = 0):
//!        err_H_bl2    psi = 1 + sum m/(2 r)                         (FD order)
//!        err_H_blx    control: psi = product of the (1 + m/(2 r)), not a solution
//!
//! M2e B4 (chat/0023) adds the trackers (trackers of the deck, on the axis): beta^x2 of
//! the rotating field, axis ghosts from CartoonAxisBC, then one position update:
//!        err_trk_vel  max |v + beta(0, x2)|          (interpolation order 2 ng)
//!        max_trk_vel  largest |beta(0, x2)|          (must not be 0)
//!        err_trk_pos  x1, x3, their velocities, and x2 - (x2_0 + dt v) (gate)
//!
//! M2g (D-035, chat/0029): cartoon_deriv = analytic. On the rotating field in u0 (axis
//! ghosts from the D-002 BC), the x3 derivatives from z4c_cartoon_analytic.hpp with FD
//! in-plane derivatives, against the hyper-dual exact ones (<problem> m2g, default true):
//!        err_an_d3                 values only                   (round-off, gate)
//!        err_an_d33, _d13, _d23    every column; _c0 ... _c3 the first four columns
//!                                  (x1 = dx1/2 ...), _far x1 >= 0.25       (FD order)
//!        max_an_{d33,d13}_c0_{val,der,sum}  first column: largest value-term group,
//!                                  derivative-term group and their sum (cancellation)
//!        err_rhs_an (_c0, _far)    CalcRHS analytic - interp on the same state
//!        max_rhs                   size of the RHS (must not be 0)
//! <problem> m2g_flip = true reverses the rotation sense (d3, d13, d23 change sign): the
//! err_an_d3 gate must fail.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "pgen/pgen.hpp"
#include "utils/finite_diff.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/cartesian_ks.hpp"
#include "z4c/z4c.hpp"
#include "z4c/compact_object_tracker.hpp"
#include "z4c/z4c_pos.hpp"
#include "z4c/fastflow_cartoon.hpp"
#include "z4c/z4c_cartoon_analytic.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {

using z4c::Z4c;
using z4c::Z4cCartesianPos;
constexpr Z4c::CartoonMode kAx = Z4c::CartoonMode::axisym;

//----------------------------------------------------------------------------------------
// hyper-dual numbers: v + a e1 + b e2 + ab e1 e2, e1^2 = e2^2 = 0
struct HD {
  Real v, a, b, ab;
  KOKKOS_INLINE_FUNCTION HD() : v(0), a(0), b(0), ab(0) {}
  KOKKOS_INLINE_FUNCTION HD(Real v_) : v(v_), a(0), b(0), ab(0) {}  // NOLINT
  KOKKOS_INLINE_FUNCTION HD(Real v_, Real a_, Real b_, Real ab_)
      : v(v_), a(a_), b(b_), ab(ab_) {}
};
KOKKOS_INLINE_FUNCTION HD operator+(const HD &x, const HD &y) {
  return HD(x.v+y.v, x.a+y.a, x.b+y.b, x.ab+y.ab);
}
KOKKOS_INLINE_FUNCTION HD operator-(const HD &x, const HD &y) {
  return HD(x.v-y.v, x.a-y.a, x.b-y.b, x.ab-y.ab);
}
KOKKOS_INLINE_FUNCTION HD operator-(const HD &x) { return HD(-x.v, -x.a, -x.b, -x.ab); }
KOKKOS_INLINE_FUNCTION HD operator*(const HD &x, const HD &y) {
  return HD(x.v*y.v, x.v*y.a + x.a*y.v, x.v*y.b + x.b*y.v,
            x.v*y.ab + x.a*y.b + x.b*y.a + x.ab*y.v);
}
// f(x) for a scalar function with f, f', f'' at x.v
KOKKOS_INLINE_FUNCTION HD Chain(const HD &x, Real f, Real f1, Real f2) {
  return HD(f, f1*x.a, f1*x.b, f1*x.ab + f2*x.a*x.b);
}
KOKKOS_INLINE_FUNCTION HD operator/(const HD &x, const HD &y) {
  const Real iv = 1.0/y.v;
  return x*Chain(y, iv, -iv*iv, 2.0*iv*iv*iv);
}
KOKKOS_INLINE_FUNCTION Real Exp(Real x) { return Kokkos::exp(x); }
KOKKOS_INLINE_FUNCTION HD Exp(const HD &x) {
  const Real e = Kokkos::exp(x.v);
  return Chain(x, e, e, e);
}
KOKKOS_INLINE_FUNCTION Real Cbrt(Real x) { return Kokkos::cbrt(x); }
KOKKOS_INLINE_FUNCTION HD Cbrt(const HD &x) {
  const Real c = Kokkos::cbrt(x.v);
  return Chain(x, c, c/(3.0*x.v), -2.0*c/(9.0*x.v*x.v));
}
KOKKOS_INLINE_FUNCTION Real Val(Real x) { return x; }
KOKKOS_INLINE_FUNCTION Real Val(const HD &x) { return x.v; }

// physical index (x=0, y=1, z=2) -> mesh component index (x=0, z=1, y=2)
KOKKOS_INLINE_FUNCTION int MeshComp(int p) { return p == 0 ? 0 : (p == 1 ? 2 : 1); }
// mesh component pair (a <= b) -> offset within a symmetric-tensor block
KOKKOS_INLINE_FUNCTION int SymOff(int a, int b) {
  if (a > b) { int t = a; a = b; b = t; }
  return a == 0 ? b : (a == 1 ? 2 + b : 5);
}

//----------------------------------------------------------------------------------------
// The analytic state at physical (x, y, z), in Z4c variable order (mesh components).
// Built only from rotation-equivariant fields R = (x, y, 0), phi = (-y, x, 0), zhat with
// coefficients that are functions of (rho^2, z): exactly axisymmetric and smooth.
template <typename T>
KOKKOS_INLINE_FUNCTION
void AnalyticState(const T &x, const T &y, const T &z, T *u) {
  const T rho2 = x*x + y*y;
  const T e1 = Exp(-(rho2 + z*z)*T(1.0/0.36));                  // w = 0.6
  const T e2 = Exp(-(rho2 + (z - T(0.3))*(z - T(0.3)))*T(1.0/0.49));  // w = 0.7
  const T R[3] = {x, y, T(0.0)};
  const T P[3] = {-y, x, T(0.0)};
  const T Z[3] = {T(0.0), T(0.0), T(1.0)};

  u[Z4c::I_Z4C_CHI]   = T(1.0) - T(0.3)*e1;
  u[Z4c::I_Z4C_KHAT]  = T(0.2)*e2*(T(1.0) + T(0.5)*z);
  u[Z4c::I_Z4C_THETA] = T(0.05)*e1*(rho2 - z);
  u[Z4c::I_Z4C_ALPHA] = T(1.0) - T(0.25)*e2;

  // vectors: b1 R + b2 phi + b3 zhat
  {
    const T b1 = T(0.3)*e1, b2 = T(0.4)*e2*(T(1.0) + z), b3 = T(0.2)*e1*(z - rho2);
    for (int p = 0; p < 3; ++p)
      u[Z4c::I_Z4C_BETAX + MeshComp(p)] = b1*R[p] + b2*P[p] + b3*Z[p];
    const T g1 = T(0.1)*e2, g2 = T(-0.2)*e1, g3 = T(0.15)*e2*z;
    for (int p = 0; p < 3; ++p)
      u[Z4c::I_Z4C_GAMX + MeshComp(p)] = g1*R[p] + g2*P[p] + g3*Z[p];
  }

  // symmetric tensors: c0 delta + c1 RR + c2 PP + c3 ZZ + c4 (RP+PR) + c5 (RZ+ZR)
  //                    + c6 (PZ+ZP)
  T M[3][3], N[3][3];
  {
    const T a0 = T(1.0), a1 = T(0.2)*e1, a2 = T(0.1)*e2, a3 = T(0.15)*e1,
            a4 = T(0.12)*e2, a5 = T(0.1)*e1*z, a6 = T(0.08)*e2;
    const T c0 = T(0.05)*e2, c1 = T(0.1)*e1, c2 = T(-0.07)*e2, c3 = T(0.05)*e1,
            c4 = T(0.09)*e1, c5 = T(0.06)*e2, c6 = T(0.11)*e1;
    for (int p = 0; p < 3; ++p)
    for (int q = 0; q < 3; ++q) {
      const T d = T(p == q ? 1.0 : 0.0);
      const T RR = R[p]*R[q], PP = P[p]*P[q], ZZ = Z[p]*Z[q];
      const T RP = R[p]*P[q] + P[p]*R[q], RZ = R[p]*Z[q] + Z[p]*R[q];
      const T PZ = P[p]*Z[q] + Z[p]*P[q];
      M[p][q] = a0*d + a1*RR + a2*PP + a3*ZZ + a4*RP + a5*RZ + a6*PZ;
      N[p][q] = c0*d + c1*RR + c2*PP + c3*ZZ + c4*RP + c5*RZ + c6*PZ;
    }
  }
  // g-tilde = M / det(M)^(1/3)  (det = 1)
  const T detM = M[0][0]*(M[1][1]*M[2][2] - M[1][2]*M[2][1])
               - M[0][1]*(M[1][0]*M[2][2] - M[1][2]*M[2][0])
               + M[0][2]*(M[1][0]*M[2][1] - M[1][1]*M[2][0]);
  const T s = T(1.0)/Cbrt(detM);
  T g[3][3], gi[3][3];
  for (int p = 0; p < 3; ++p)
  for (int q = 0; q < 3; ++q) g[p][q] = s*M[p][q];
  // inverse of g (det g = 1 analytically; divide anyway for consistency)
  const T detg = g[0][0]*(g[1][1]*g[2][2] - g[1][2]*g[2][1])
               - g[0][1]*(g[1][0]*g[2][2] - g[1][2]*g[2][0])
               + g[0][2]*(g[1][0]*g[2][1] - g[1][1]*g[2][0]);
  gi[0][0] = (g[1][1]*g[2][2] - g[1][2]*g[2][1])/detg;
  gi[0][1] = (g[0][2]*g[2][1] - g[0][1]*g[2][2])/detg;
  gi[0][2] = (g[0][1]*g[1][2] - g[0][2]*g[1][1])/detg;
  gi[1][1] = (g[0][0]*g[2][2] - g[0][2]*g[2][0])/detg;
  gi[1][2] = (g[0][2]*g[1][0] - g[0][0]*g[1][2])/detg;
  gi[2][2] = (g[0][0]*g[1][1] - g[0][1]*g[1][0])/detg;
  gi[1][0] = gi[0][1]; gi[2][0] = gi[0][2]; gi[2][1] = gi[1][2];
  // A-tilde = N - (1/3) g tr(g^-1 N)  (trace free)
  T tr = T(0.0);
  for (int p = 0; p < 3; ++p)
  for (int q = 0; q < 3; ++q) tr = tr + gi[p][q]*N[p][q];
  for (int p = 0; p < 3; ++p)
  for (int q = p; q < 3; ++q) {
    const int o = SymOff(MeshComp(p), MeshComp(q));
    u[Z4c::I_Z4C_GXX + o] = g[p][q];
    u[Z4c::I_Z4C_AXX + o] = N[p][q] - T(1.0/3.0)*g[p][q]*tr;
  }
}

// one Z4c variable of a 5D array as a 4D accessor for the finite_diff templates
struct VarN {
  DvceArray5D<Real> u;
  int n;
  KOKKOS_INLINE_FUNCTION Real operator()(int m, int k, int j, int i) const {
    return u(m,n,k,j,i);
  }
};

struct Errs {
  Real v[Z4c::nz4c];
};

// max over (selected cells) of |u_cart - analytic| per variable
// sel: 0 ghost planes x > 0 (all j, i), 1 ghost planes x > 0 interior (is..ie, js..je),
//      2 ghost planes x < 0, 3 plane 0 (all cells)
Errs GhostErrors(MeshBlockPack *pmbp, DvceArray5D<Real> uc, int sel) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int ng = indcs.ng, is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int n1 = uc.extent_int(4), n2 = uc.extent_int(3);
  const int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;
  const RegionIndcs indcs_ = pmbp->pmesh->mb_indcs;
  Errs e;
  for (int n = 0; n < Z4c::nz4c; ++n) {
    Real emax = 0.0;
    Kokkos::parallel_reduce("cartoon_test_ghost_err",
      Kokkos::MDRangePolicy<Kokkos::Rank<4>>(DevExeSpace(), {0, 0, 0, 0},
                                             {nmb, 2*ng+1, n2, n1}),
    KOKKOS_LAMBDA(const int m, const int kc, const int j, const int i, Real &mx) {
      const Real dx = size.d_view(m).dx1;
      Real x, z, yp;
      Z4cCartesianPos(kAx, size.d_view(m), indcs_, 0, j, i, x, z,
                      yp);
      const int l = kc - ng;
      bool use = false;
      if (sel == 0) use = (l != 0 && x > 0.0);
      if (sel == 1) use = (l != 0 && x > 0.0 && i >= is && i <= ie && j >= js && j <= je);
      if (sel == 2) use = (l != 0 && x < 0.0);
      if (sel == 3) use = (l == 0);
      if (!use) return;
      Real a[Z4c::nz4c];
      AnalyticState<Real>(x, l*dx, z, a);
      mx = Kokkos::fmax(mx, Kokkos::fabs(uc(m,n,kc,j,i) - a[n]));
    }, Kokkos::Max<Real>(emax));
    e.v[n] = emax;
  }
  return e;
}

// max over the interior of the y = 0 plane of |FD derivative - analytic| per variable
// which: 0 d_y, 1 d_yy, 2 d_xy, 3 d_yz
template <int NG>
Errs DerivErrors(MeshBlockPack *pmbp, DvceArray5D<Real> uc, int which) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;
  const RegionIndcs indcs_ = pmbp->pmesh->mb_indcs;
  Errs e;
  for (int n = 0; n < Z4c::nz4c; ++n) {
    Real emax = 0.0;
    Kokkos::parallel_reduce("cartoon_test_deriv_err",
      Kokkos::MDRangePolicy<Kokkos::Rank<3>>(DevExeSpace(), {0, js, is},
                                             {nmb, je+1, ie+1}),
    KOKKOS_LAMBDA(const int m, const int j, const int i, Real &mx) {
      const Real dx = size.d_view(m).dx1, dz = size.d_view(m).dx2;
      Real x, z, yp;
      Z4cCartesianPos(kAx, size.d_view(m), indcs_, 0, j, i, x, z,
                      yp);
      const Real idx[3] = {1.0/dx, 1.0/dz, 1.0/dx};
      VarN q{uc, n};
      const int k = NG;   // y = 0 plane of u_cart
      Real fd;
      // seeds: e1 on the first direction, e2 on y
      HD X(x), Y(0.0), Z(z);
      if (which == 0) {
        fd = Dx<NG>(2, idx, q, m, k, j, i);
        Y = HD(0.0, 1, 1, 0);
      } else if (which == 1) {
        fd = Dxx<NG>(2, idx, q, m, k, j, i);
        Y = HD(0.0, 1, 1, 0);
      } else if (which == 2) {
        fd = Dxy<NG>(0, 2, idx, q, m, k, j, i);
        X = HD(x, 1, 0, 0); Y = HD(0.0, 0, 1, 0);
      } else {
        fd = Dxy<NG>(1, 2, idx, q, m, k, j, i);
        Z = HD(z, 1, 0, 0); Y = HD(0.0, 0, 1, 0);
      }
      HD a[Z4c::nz4c];
      AnalyticState<HD>(X, Y, Z, a);
      const Real ex = (which == 0) ? a[n].b : a[n].ab;
      mx = Kokkos::fmax(mx, Kokkos::fabs(fd - ex));
    }, Kokkos::Max<Real>(emax));
    e.v[n] = emax;
  }
  return e;
}

Real MaxOf(const Errs &e, int &nmax) {
  Real mx = -1.0; nmax = 0;
  for (int n = 0; n < Z4c::nz4c; ++n) if (e.v[n] > mx) { mx = e.v[n]; nmax = n; }
  return mx;
}

void Report(const char *key, const Errs &e) {
  int nmax;
  Real mx = MaxOf(e, nmax);
  if (global_variable::my_rank == 0) {
    std::printf("CARTOON_RESULT %s %.17e %s\n", key, mx, Z4c::Z4c_names[nmax]);
  }
}

template <int NG>
void RunDerivs(MeshBlockPack *pmbp, DvceArray5D<Real> uc) {
  Report("err_dy",  DerivErrors<NG>(pmbp, uc, 0));
  Report("err_dyy", DerivErrors<NG>(pmbp, uc, 1));
  Report("err_dxy", DerivErrors<NG>(pmbp, uc, 2));
  Report("err_dyz", DerivErrors<NG>(pmbp, uc, 3));
}

//----------------------------------------------------------------------------------------
// M2g (D-035): x3 derivatives from the axisymmetric identities (z4c_cartoon_analytic.hpp)
// with in-plane FD derivatives of u0 (y = 0 plane, axis ghosts from the D-002 BC), for
// every Z4c variable. which: 0 d3, 1 d33, 2 d13, 3 d23. part: 0 full, 1 the value terms
// alone (in-plane derivatives set to 0), 2 the derivative terms alone (values set to 0).
// sgn = -1 is the negative control: the rotation sense reversed (d3, d13, d23 change
// sign, d33 does not).
template <int NG>
KOKKOS_INLINE_FUNCTION
void AnalyticX3(const DvceArray5D<Real> &u, const int m, const int k, const int j,
                const int i, const Real idx[3], const Real ox, const Real ox2,
                const int which, const int part, const Real sgn, Real *out) {
  const Real wv = (part == 2) ? 0.0 : 1.0, wd = (part == 1) ? 0.0 : 1.0;
  const Real so = (which == 1) ? 1.0 : sgn;
  auto pick = [&](const Real *d3, const Real *d33, const Real *d13, const Real *d23,
                  int c) {
    return which == 0 ? d3[c] : (which == 1 ? d33[c] : (which == 2 ? d13[c] : d23[c]));
  };
  const int scal[4] = {Z4c::I_Z4C_CHI, Z4c::I_Z4C_KHAT, Z4c::I_Z4C_THETA,
                       Z4c::I_Z4C_ALPHA};
  for (int q = 0; q < 4; ++q) {
    VarN f{u, scal[q]};
    const Real d1 = wd*Dx<NG>(0, idx, f, m, k, j, i);
    out[scal[q]] = (which == 1) ? z4c::CartoonAnalyticScalarD33(d1, ox) : 0.0;
  }
  Real v[6], d1v[6], d2v[6], d3[6], d33[6], d13[6], d23[6];
  const int vecs[2] = {Z4c::I_Z4C_BETAX, Z4c::I_Z4C_GAMX};
  for (int q = 0; q < 2; ++q) {
    for (int c = 0; c < 3; ++c) {
      VarN f{u, vecs[q] + c};
      v[c] = wv*u(m,f.n,k,j,i);
      d1v[c] = wd*Dx<NG>(0, idx, f, m, k, j, i);
      d2v[c] = wd*Dx<NG>(1, idx, f, m, k, j, i);
    }
    z4c::CartoonAnalyticVector(v, d1v, d2v, ox, ox2, d3, d33, d13, d23);
    for (int c = 0; c < 3; ++c) out[vecs[q] + c] = so*pick(d3, d33, d13, d23, c);
  }
  const int tens[2] = {Z4c::I_Z4C_GXX, Z4c::I_Z4C_AXX};
  for (int q = 0; q < 2; ++q) {
    for (int c = 0; c < 6; ++c) {
      VarN f{u, tens[q] + c};
      v[c] = wv*u(m,f.n,k,j,i);
      d1v[c] = wd*Dx<NG>(0, idx, f, m, k, j, i);
      d2v[c] = wd*Dx<NG>(1, idx, f, m, k, j, i);
    }
    z4c::CartoonAnalyticSymTensor(v, d1v, d2v, ox, ox2, d3, d33, d13, d23);
    for (int c = 0; c < 6; ++c) out[tens[q] + c] = so*pick(d3, d33, d13, d23, c);
  }
}

// max over interior cells of |analytic x3 derivative - exact| per variable. col: column
// counted from the axis (0 = x1 = dx1/2), -1 every column, -2 x1 >= 0.25 (a fixed
// distance from the axis, so 1/x1 does not grow with resolution there).
template <int NG>
Errs AnalyticErrors(MeshBlockPack *pmbp, const int which, const int col, const Real sgn) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je, ks = indcs.ks;
  const int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;
  const RegionIndcs indcs_ = pmbp->pmesh->mb_indcs;
  auto u0 = pmbp->pz4c->u0;
  Errs e;
  for (int n = 0; n < Z4c::nz4c; ++n) {
    Real emax = 0.0;
    Kokkos::parallel_reduce("cartoon_test_analytic_err",
      Kokkos::MDRangePolicy<Kokkos::Rank<3>>(DevExeSpace(), {0, js, is},
                                             {nmb, je+1, ie+1}),
    KOKKOS_LAMBDA(const int m, const int j, const int i, Real &mx) {
      const Real dx = size.d_view(m).dx1, dz = size.d_view(m).dx2;
      Real x, z, yp;
      Z4cCartesianPos(kAx, size.d_view(m), indcs_, 0, j, i, x, z, yp);
      const int c = static_cast<int>(Kokkos::floor(x/dx));
      if ((col >= 0 && c != col) || (col == -2 && x < 0.25)) return;
      const Real idx[3] = {1.0/dx, 1.0/dz, 1.0/dx};
      const Real ox = 1.0/x, ox2 = ox*ox;
      Real out[Z4c::nz4c];
      AnalyticX3<NG>(u0, m, ks, j, i, idx, ox, ox2, which, 0, sgn, out);
      HD X(x), Y(0.0), Z(z);
      if (which <= 1) {
        Y = HD(0.0, 1, 1, 0);
      } else if (which == 2) {
        X = HD(x, 1, 0, 0); Y = HD(0.0, 0, 1, 0);
      } else {
        Z = HD(z, 1, 0, 0); Y = HD(0.0, 0, 1, 0);
      }
      HD a[Z4c::nz4c];
      AnalyticState<HD>(X, Y, Z, a);
      const Real ex = (which == 0) ? a[n].b : a[n].ab;
      mx = Kokkos::fmax(mx, Kokkos::fabs(out[n] - ex));
    }, Kokkos::Max<Real>(emax));
    e.v[n] = emax;
  }
  return e;
}

// first column (x1 = dx1/2), over cells and components: res[0] max |value terms|,
// res[1] max |derivative terms|, res[2] max |sum|. The terms grow like 1/dx1 where they
// cancel (odd components); res[0]/res[2] is the loss of digits.
template <int NG>
void AnalyticCancellation(MeshBlockPack *pmbp, const int which, Real res[3]) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je, ks = indcs.ks;
  const int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;
  const RegionIndcs indcs_ = pmbp->pmesh->mb_indcs;
  auto u0 = pmbp->pz4c->u0;
  for (int q = 0; q < 3; ++q) {
    Real rmax = 0.0;
    Kokkos::parallel_reduce("cartoon_test_analytic_cancel",
      Kokkos::MDRangePolicy<Kokkos::Rank<3>>(DevExeSpace(), {0, js, is},
                                             {nmb, je+1, ie+1}),
    KOKKOS_LAMBDA(const int m, const int j, const int i, Real &mx) {
      const Real dx = size.d_view(m).dx1, dz = size.d_view(m).dx2;
      Real x, z, yp;
      Z4cCartesianPos(kAx, size.d_view(m), indcs_, 0, j, i, x, z, yp);
      if (x > dx) return;
      const Real idx[3] = {1.0/dx, 1.0/dz, 1.0/dx};
      const Real ox = 1.0/x, ox2 = ox*ox;
      Real full[Z4c::nz4c], tv[Z4c::nz4c], td[Z4c::nz4c];
      AnalyticX3<NG>(u0, m, ks, j, i, idx, ox, ox2, which, 0, 1.0, full);
      AnalyticX3<NG>(u0, m, ks, j, i, idx, ox, ox2, which, 1, 1.0, tv);
      AnalyticX3<NG>(u0, m, ks, j, i, idx, ox, ox2, which, 2, 1.0, td);
      for (int n = 0; n < Z4c::nz4c; ++n) {
        const Real t = (q == 0) ? tv[n] : ((q == 1) ? td[n] : full[n]);
        mx = Kokkos::fmax(mx, Kokkos::fabs(t));
      }
    }, Kokkos::Max<Real>(rmax));
    res[q] = rmax;
  }
}

// CalcRHS with cartoon_deriv = analytic vs interp on the same u0: max |difference| over
// the interior per variable (col as in AnalyticErrors), and the size of the RHS
template <int NG>
void AnalyticRHS(MeshBlockPack *pmbp) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je, ks = indcs.ks;
  const int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;
  z4c::Z4c *pz4c = pmbp->pz4c;
  const bool save = pz4c->opt.cartoon_analytic;
  pz4c->opt.cartoon_analytic = false;
  pz4c->CalcRHS<NG>(nullptr, 0);
  DvceArray5D<Real> rint("cartoon_test_rhs_interp", pz4c->u_rhs.extent(0),
                         pz4c->u_rhs.extent(1), pz4c->u_rhs.extent(2),
                         pz4c->u_rhs.extent(3), pz4c->u_rhs.extent(4));
  Kokkos::deep_copy(rint, pz4c->u_rhs);
  pz4c->opt.cartoon_analytic = true;
  pz4c->CalcRHS<NG>(nullptr, 0);
  pz4c->opt.cartoon_analytic = save;
  auto ran = pz4c->u_rhs;
  const char *keys[3] = {"err_rhs_an", "err_rhs_an_c0", "err_rhs_an_far"};
  const int cols[3] = {-1, 0, -2};
  for (int q = 0; q < 3; ++q) {
    const int col = cols[q];
    Errs e;
    for (int n = 0; n < Z4c::nz4c; ++n) {
      Real emax = 0.0;
      Kokkos::parallel_reduce("cartoon_test_rhs_an",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>(DevExeSpace(), {0, js, is},
                                               {nmb, je+1, ie+1}),
      KOKKOS_LAMBDA(const int m, const int j, const int i, Real &mx) {
        const Real dx = size.d_view(m).dx1;
        const Real x = size.d_view(m).x1min + (i - is + 0.5)*dx;
        const int c = static_cast<int>(Kokkos::floor(x/dx));
        if ((col >= 0 && c != col) || (col == -2 && x < 0.25)) return;
        mx = Kokkos::fmax(mx, Kokkos::fabs(ran(m,n,ks,j,i) - rint(m,n,ks,j,i)));
      }, Kokkos::Max<Real>(emax));
      e.v[n] = emax;
    }
    Report(keys[q], e);
  }
  Errs sz;
  for (int n = 0; n < Z4c::nz4c; ++n) {
    Real emax = 0.0;
    Kokkos::parallel_reduce("cartoon_test_rhs_size",
      Kokkos::MDRangePolicy<Kokkos::Rank<3>>(DevExeSpace(), {0, js, is},
                                             {nmb, je+1, ie+1}),
    KOKKOS_LAMBDA(const int m, const int j, const int i, Real &mx) {
      mx = Kokkos::fmax(mx, Kokkos::fabs(rint(m,n,ks,j,i)));
    }, Kokkos::Max<Real>(emax));
    sz.v[n] = emax;
  }
  Report("max_rhs", sz);
}

// returns err_an_d3 (an exact check: the values alone, gate)
template <int NG>
Real TestAnalytic(MeshBlockPack *pmbp, const Real sgn) {
  const char *w[4] = {"d3", "d33", "d13", "d23"};
  Real ed3 = 0.0;
  for (int which = 0; which < 4; ++which) {
    char key[64];
    std::snprintf(key, sizeof(key), "err_an_%s", w[which]);
    const Errs e = AnalyticErrors<NG>(pmbp, which, -1, sgn);
    Report(key, e);
    if (which == 0) {
      int nmax;
      ed3 = MaxOf(e, nmax);
    }
    for (int col = 0; col < 4; ++col) {
      std::snprintf(key, sizeof(key), "err_an_%s_c%d", w[which], col);
      Report(key, AnalyticErrors<NG>(pmbp, which, col, sgn));
    }
    std::snprintf(key, sizeof(key), "err_an_%s_far", w[which]);
    Report(key, AnalyticErrors<NG>(pmbp, which, -2, sgn));
  }
  for (int which = 1; which < 3; ++which) {
    Real c[3];
    AnalyticCancellation<NG>(pmbp, which, c);
    if (global_variable::my_rank == 0) {
      std::printf("CARTOON_RESULT max_an_%s_c0_val %.17e all\n", w[which], c[0]);
      std::printf("CARTOON_RESULT max_an_%s_c0_der %.17e all\n", w[which], c[1]);
      std::printf("CARTOON_RESULT max_an_%s_c0_sum %.17e all\n", w[which], c[2]);
    }
  }
  AnalyticRHS<NG>(pmbp);
  return ed3;
}

//----------------------------------------------------------------------------------------
// M2a helpers

// Inverse conformal metric g-tilde^ab of AnalyticState (same frame and the same metric
// construction), in mesh components.
template <typename T>
KOKKOS_INLINE_FUNCTION
void AnalyticConfInv(const T &x, const T &y, const T &z, T gm[3][3]) {
  const T rho2 = x*x + y*y;
  const T e1 = Exp(-(rho2 + z*z)*T(1.0/0.36));
  const T e2 = Exp(-(rho2 + (z - T(0.3))*(z - T(0.3)))*T(1.0/0.49));
  const T R[3] = {x, y, T(0.0)};
  const T P[3] = {-y, x, T(0.0)};
  const T Z[3] = {T(0.0), T(0.0), T(1.0)};
  const T a0 = T(1.0), a1 = T(0.2)*e1, a2 = T(0.1)*e2, a3 = T(0.15)*e1,
          a4 = T(0.12)*e2, a5 = T(0.1)*e1*z, a6 = T(0.08)*e2;
  T M[3][3];
  for (int p = 0; p < 3; ++p)
  for (int q = 0; q < 3; ++q) {
    const T d = T(p == q ? 1.0 : 0.0);
    const T RR = R[p]*R[q], PP = P[p]*P[q], ZZ = Z[p]*Z[q];
    const T RP = R[p]*P[q] + P[p]*R[q], RZ = R[p]*Z[q] + Z[p]*R[q];
    const T PZ = P[p]*Z[q] + Z[p]*P[q];
    M[p][q] = a0*d + a1*RR + a2*PP + a3*ZZ + a4*RP + a5*RZ + a6*PZ;
  }
  const T detM = M[0][0]*(M[1][1]*M[2][2] - M[1][2]*M[2][1])
               - M[0][1]*(M[1][0]*M[2][2] - M[1][2]*M[2][0])
               + M[0][2]*(M[1][0]*M[2][1] - M[1][1]*M[2][0]);
  // g-tilde = M det(M)^(-1/3)  =>  g-tilde^-1 = det(M)^(1/3) M^-1
  const T s = Cbrt(detM)/detM;
  T gi[3][3];
  gi[0][0] = s*(M[1][1]*M[2][2] - M[1][2]*M[2][1]);
  gi[0][1] = s*(M[0][2]*M[2][1] - M[0][1]*M[2][2]);
  gi[0][2] = s*(M[0][1]*M[1][2] - M[0][2]*M[1][1]);
  gi[1][1] = s*(M[0][0]*M[2][2] - M[0][2]*M[2][0]);
  gi[1][2] = s*(M[0][2]*M[1][0] - M[0][0]*M[1][2]);
  gi[2][2] = s*(M[0][0]*M[1][1] - M[0][1]*M[1][0]);
  gi[1][0] = gi[0][1]; gi[2][0] = gi[0][2]; gi[2][1] = gi[1][2];
  for (int p = 0; p < 3; ++p)
  for (int q = 0; q < 3; ++q) gm[MeshComp(p)][MeshComp(q)] = gi[p][q];
}

// Exact vacuum ADM data at mesh (x1, x2, x3) in mesh components (D-017): which = 0
// Schwarzschild isotropic, 1 Kerr-Schild (M = 1, spin a along physical +z = mesh +x2),
// 2 / 3 two punctures at mesh x2 = zc and -zc (M2e B5a).
// Black hole on the axis at mesh x2 = zc. Out: g[6], K[6] (mesh order 00 01 02 11 12 22),
// psi4. flip_k (negative control): K's odd-y components keep the physical sign, an
// inconsistent D-017 mapping that is no longer a solution.
KOKKOS_INLINE_FUNCTION
void ExactVacuum(const int which, const Real a, const Real zc, const Real x1,
                 const Real x2, const Real x3, const bool flip_k, Real *g, Real *K,
                 Real &psi4) {
  const Real x = x1, y = -x3, z = x2 - zc;   // physical, centred
  if (which >= 2) {   // two punctures: 2 Brill-Lindquist, 3 control (not a solution)
    const Real ra = Kokkos::sqrt(x*x + y*y + z*z);
    const Real rb = Kokkos::sqrt(x*x + y*y + (x2 + zc)*(x2 + zc));
    const Real fa = 0.5/ra, fb = 0.3/rb;
    const Real psi = (which == 2) ? 1.0 + fa + fb : (1.0 + fa)*(1.0 + fb);
    psi4 = psi*psi*psi*psi;
    for (int n = 0; n < 6; ++n) { g[n] = 0.0; K[n] = 0.0; }
    g[0] = psi4; g[3] = psi4; g[5] = psi4;
    return;
  }
  if (which == 0) {
    const Real r = Kokkos::sqrt(x*x + y*y + z*z);
    const Real psi = 1.0 + 0.5/r;
    psi4 = psi*psi*psi*psi;
    for (int n = 0; n < 6; ++n) { g[n] = 0.0; K[n] = 0.0; }
    g[0] = psi4; g[3] = psi4; g[5] = psi4;
    return;
  }
  Real alp, bx, by, bz, gxx, gxy, gxz, gyy, gyz, gzz, kxx, kxy, kxz, kyy, kyz, kzz;
  ComputeADMDecomposition(x, y, z, false, a, &alp, &bx, &by, &bz, &psi4,
                          &gxx, &gxy, &gxz, &gyy, &gyz, &gzz,
                          &kxx, &kxy, &kxz, &kyy, &kyz, &kzz);
  // mesh (x1, x2, x3) = physical (x, z, -y): a component gets one minus sign per y index
  g[0] = gxx; g[1] = gxz; g[2] = -gxy; g[3] = gzz; g[4] = -gyz; g[5] = gyy;
  K[0] = kxx; K[1] = kxz; K[2] = -kxy; K[3] = kzz; K[4] = -kyz; K[5] = kyy;
  if (flip_k) { K[2] = -K[2]; K[4] = -K[4]; }
}

// u0 = 0 except alpha = 1 (alpha, beta alias u0 under <z4c>), so Theta = 0 and the
// Gamma ghosts are finite
void ResetZ4c(MeshBlockPack *pmbp) {
  auto u0 = pmbp->pz4c->u0;
  Kokkos::deep_copy(u0, 0.0);
  auto alpha = Kokkos::subview(u0, Kokkos::ALL, static_cast<int>(Z4c::I_Z4C_ALPHA),
                               Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
  Kokkos::deep_copy(alpha, 1.0);
}

template <int NG>
void RunADMToZ4c(MeshBlockPack *pmbp, ParameterInput *pin) {
  pmbp->pz4c->ADMToZ4c<NG>(pmbp, pin);
}
template <int NG>
void RunADMConstraints(MeshBlockPack *pmbp) {
  pmbp->pz4c->ADMConstraints<NG>(pmbp);
}
void CallADMToZ4c(int ng, MeshBlockPack *pmbp, ParameterInput *pin) {
  switch (ng) {
    case 2: RunADMToZ4c<2>(pmbp, pin); break;
    case 3: RunADMToZ4c<3>(pmbp, pin); break;
    case 4: RunADMToZ4c<4>(pmbp, pin); break;
  }
}
void CallADMConstraints(int ng, MeshBlockPack *pmbp) {
  switch (ng) {
    case 2: RunADMConstraints<2>(pmbp); break;
    case 3: RunADMConstraints<3>(pmbp); break;
    case 4: RunADMConstraints<4>(pmbp); break;
  }
}

// A: rotating analytic data through ADMToZ4c. Returns err_adm2z4c (exact); reports
// err_adm2z4c and err_gam.
Real TestADMToZ4c(MeshBlockPack *pmbp, ParameterInput *pin) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int ng = indcs.ng, is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks;
  const int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;
  const RegionIndcs indcs_ = indcs;
  auto u_adm = pmbp->padm->u_adm;
  auto u0 = pmbp->pz4c->u0;
  const int n1 = u0.extent_int(4), n2 = u0.extent_int(3);
  const Real p = pmbp->pz4c->opt.chi_psi_power;
  using adm::ADM;

  ResetZ4c(pmbp);
  par_for("cartoon_test_m2a_admA", DevExeSpace(), 0, nmb-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int j, const int i) {
    Real x, z, yp;
    Z4cCartesianPos(kAx, size.d_view(m), indcs_, 0, j, i, x, z, yp);
    Real a[Z4c::nz4c];
    AnalyticState<Real>(x, 0.0, z, a);
    const Real psi4 = Kokkos::pow(a[Z4c::I_Z4C_CHI], 4.0/p);
    for (int o = 0; o < 6; ++o) {
      u_adm(m,ADM::I_ADM_GXX+o,ks,j,i) = psi4*a[Z4c::I_Z4C_GXX+o];
      u_adm(m,ADM::I_ADM_KXX+o,ks,j,i) = psi4*(a[Z4c::I_Z4C_AXX+o] +
                                         a[Z4c::I_Z4C_GXX+o]*a[Z4c::I_Z4C_KHAT]/3.0);
    }
    u_adm(m,ADM::I_ADM_PSI4,ks,j,i) = psi4;
  });
  CallADMToZ4c(ng, pmbp, pin);

  // pointwise part: chi, g-tilde, Khat, A-tilde everywhere on the plane
  Real ept = 0.0;
  Kokkos::parallel_reduce("cartoon_test_m2a_pt",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>(DevExeSpace(), {0, 0, 0}, {nmb, n2, n1}),
  KOKKOS_LAMBDA(const int m, const int j, const int i, Real &mx) {
    Real x, z, yp;
    Z4cCartesianPos(kAx, size.d_view(m), indcs_, 0, j, i, x, z, yp);
    Real a[Z4c::nz4c];
    AnalyticState<Real>(x, 0.0, z, a);
    Real e = Kokkos::fabs(u0(m,Z4c::I_Z4C_CHI,ks,j,i) - a[Z4c::I_Z4C_CHI]);
    e = Kokkos::fmax(e, Kokkos::fabs(u0(m,Z4c::I_Z4C_KHAT,ks,j,i) - a[Z4c::I_Z4C_KHAT]));
    for (int o = 0; o < 6; ++o) {
      e = Kokkos::fmax(e, Kokkos::fabs(u0(m,Z4c::I_Z4C_GXX+o,ks,j,i) -
                                       a[Z4c::I_Z4C_GXX+o]));
      e = Kokkos::fmax(e, Kokkos::fabs(u0(m,Z4c::I_Z4C_AXX+o,ks,j,i) -
                                       a[Z4c::I_Z4C_AXX+o]));
    }
    mx = Kokkos::fmax(mx, e);
  }, Kokkos::Max<Real>(ept));

  // Gamma-tilde^a = -sum_b d_b g-tilde^ab, b over mesh directions x1 (x), x2 (z), x3 (y)
  Real egam = 0.0;
  Kokkos::parallel_reduce("cartoon_test_m2a_gam",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>(DevExeSpace(), {0, js, is},
                                           {nmb, je+1, ie+1}),
  KOKKOS_LAMBDA(const int m, const int j, const int i, Real &mx) {
    Real x, z, yp;
    Z4cCartesianPos(kAx, size.d_view(m), indcs_, 0, j, i, x, z, yp);
    Real gam[3] = {0.0, 0.0, 0.0};
    for (int b = 0; b < 3; ++b) {
      HD X(x), Y(0.0), Zc(z);
      if (b == 0) X = HD(x, 1, 0, 0);
      if (b == 1) Zc = HD(z, 1, 0, 0);
      if (b == 2) Y = HD(0.0, 1, 0, 0);
      HD gm[3][3];
      AnalyticConfInv<HD>(X, Y, Zc, gm);
      for (int c = 0; c < 3; ++c) gam[c] -= gm[c][b].a;
    }
    Real e = 0.0;
    for (int c = 0; c < 3; ++c) {
      e = Kokkos::fmax(e, Kokkos::fabs(u0(m,Z4c::I_Z4C_GAMX+c,ks,j,i) - gam[c]));
    }
    mx = Kokkos::fmax(mx, e);
  }, Kokkos::Max<Real>(egam));

  if (global_variable::my_rank == 0) {
    std::printf("CARTOON_RESULT err_adm2z4c %.17e all\n", ept);
    std::printf("CARTOON_RESULT err_gam %.17e all\n", egam);
  }
  return ept;
}

// u_adm = the exact vacuum data on the whole plane (all ghosts)
void FillExactVacuum(MeshBlockPack *pmbp, const int which, const Real spin,
                     const Real zc, const bool flip_k) {
  auto &size = pmbp->pmb->mb_size;
  const RegionIndcs indcs_ = pmbp->pmesh->mb_indcs;
  const int ks = indcs_.ks;
  const int nmb = pmbp->nmb_thispack;
  auto u_adm = pmbp->padm->u_adm;
  const int n1 = u_adm.extent_int(4), n2 = u_adm.extent_int(3);
  using adm::ADM;
  par_for("cartoon_test_exact_vac", DevExeSpace(), 0, nmb-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int j, const int i) {
    Real x1, x2, x3;
    Z4cCartesianPos(kAx, size.d_view(m), indcs_, 0, j, i, x1, x2, x3);
    Real g[6], K[6], psi4;
    ExactVacuum(which, spin, zc, x1, x2, x3, flip_k, g, K, psi4);
    for (int o = 0; o < 6; ++o) {
      u_adm(m,ADM::I_ADM_GXX+o,ks,j,i) = g[o];
      u_adm(m,ADM::I_ADM_KXX+o,ks,j,i) = K[o];
    }
    u_adm(m,ADM::I_ADM_PSI4,ks,j,i) = psi4;
  });
}

// B/C: exact vacuum data -> ADMToZ4c -> ADMConstraints; report H, M_i, Z
void TestConstraints(MeshBlockPack *pmbp, ParameterInput *pin, const int which,
                     const char *tag) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int ng = indcs.ng, is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks;
  const int nmb = pmbp->nmb_thispack;
  const Real spin = pin->GetOrAddReal("problem", "bh_spin", 0.6);
  const Real zc = pin->GetOrAddReal("problem", "bh_zc", -4.0);
  const bool flip_k = pin->GetOrAddBoolean("problem", "kerr_flip_k_odd", false);

  ResetZ4c(pmbp);
  FillExactVacuum(pmbp, which, spin, zc, flip_k);
  CallADMToZ4c(ng, pmbp, pin);
  CallADMConstraints(ng, pmbp);

  auto con = pmbp->pz4c->con;
  Real e[3] = {0.0, 0.0, 0.0};   // |H|, |M_i|, Z
  for (int q = 0; q < 3; ++q) {
    Kokkos::parallel_reduce("cartoon_test_m2a_con",
      Kokkos::MDRangePolicy<Kokkos::Rank<3>>(DevExeSpace(), {0, js, is},
                                             {nmb, je+1, ie+1}),
    KOKKOS_LAMBDA(const int m, const int j, const int i, Real &mx) {
      Real v;
      if (q == 0) {
        v = Kokkos::fabs(con.H(m,ks,j,i));
      } else if (q == 1) {
        v = 0.0;
        for (int a = 0; a < 3; ++a) {
          v = Kokkos::fmax(v, Kokkos::fabs(con.M_d(m,a,ks,j,i)));
        }
      } else {
        v = con.Z(m,ks,j,i);
      }
      mx = Kokkos::fmax(mx, v);
    }, Kokkos::Max<Real>(e[q]));
  }
  const Real eh = e[0], em = e[1], ez = e[2];
  if (global_variable::my_rank == 0) {
    std::printf("CARTOON_RESULT err_H_%s %.17e all\n", tag, eh);
    std::printf("CARTOON_RESULT err_M_%s %.17e all\n", tag, em);
    std::printf("CARTOON_RESULT err_Z_%s %.17e all\n", tag, std::sqrt(ez));
  }
}

// Physical-frame exact data at physical (x, y, z), hole at z = zc; u = g, K, each in
// the order xx xy xz yy yz zz
KOKKOS_INLINE_FUNCTION
void PhysVacuum(const int which, const Real a, const Real zc, const Real x, const Real y,
                const Real z, Real *u) {
  if (which == 0) {
    const Real r = Kokkos::sqrt(x*x + y*y + (z - zc)*(z - zc));
    const Real psi = 1.0 + 0.5/r;
    for (int n = 0; n < 12; ++n) u[n] = 0.0;
    u[0] = u[3] = u[5] = psi*psi*psi*psi;
    return;
  }
  Real alp, bx, by, bz, psi4;
  ComputeADMDecomposition(x, y, z - zc, false, a, &alp, &bx, &by, &bz, &psi4,
                          &u[0], &u[1], &u[2], &u[3], &u[4], &u[5],
                          &u[6], &u[7], &u[8], &u[9], &u[10], &u[11]);
}

// Reference r psi4 at physical (x, 0, z): psi4 = -(E_ab - i B_ab) q^a q^b/2 (vacuum),
// E_ab = R_ab + K K_ab - K_ac K^c_b, B_ab = eps_a^cd D_c K_db, q = e_theta - i e_phi,
// triad (e_r, e_theta, e_phi) about the z axis, orthonormalised as in Z4cWeyl (phi
// first, then r, then theta).
KOKKOS_INLINE_FUNCTION
void RefPsi4(const int which, const Real spin, const Real zc, const Real x, const Real z,
             Real &re, Real &im) {
  const Real h = 0.05;
  const Real c1[4] = {4.0/5.0, -1.0/5.0, 4.0/105.0, -1.0/280.0};
  const Real c2[4] = {8.0/5.0, -1.0/5.0, 8.0/315.0, -1.0/560.0};
  Real u[12], du[3][12], ddu[3][3][12], v[12];
  PhysVacuum(which, spin, zc, x, 0.0, z, u);
  for (int d = 0; d < 3; ++d) {
    for (int n = 0; n < 12; ++n) {
      du[d][n] = 0.0;
      ddu[d][d][n] = -205.0/72.0*u[n]/(h*h);
    }
    for (int q = 1; q <= 4; ++q) {
      for (int sg = -1; sg <= 1; sg += 2) {
        Real p[3] = {x, 0.0, z};
        p[d] += sg*q*h;
        PhysVacuum(which, spin, zc, p[0], p[1], p[2], v);
        for (int n = 0; n < 12; ++n) {
          du[d][n] += sg*c1[q-1]*v[n]/h;
          ddu[d][d][n] += c2[q-1]*v[n]/(h*h);
        }
      }
    }
  }
  for (int d = 0; d < 3; ++d)
  for (int e = d + 1; e < 3; ++e) {
    for (int n = 0; n < 12; ++n) ddu[d][e][n] = 0.0;
    for (int q = 1; q <= 4; ++q)
    for (int t = 1; t <= 4; ++t)
    for (int sq = -1; sq <= 1; sq += 2)
    for (int st = -1; st <= 1; st += 2) {
      Real p[3] = {x, 0.0, z};
      p[d] += sq*q*h;
      p[e] += st*t*h;
      PhysVacuum(which, spin, zc, p[0], p[1], p[2], v);
      for (int n = 0; n < 12; ++n) {
        ddu[d][e][n] += sq*st*c1[q-1]*c1[t-1]*v[n]/(h*h);
      }
    }
    for (int n = 0; n < 12; ++n) ddu[e][d][n] = ddu[d][e][n];
  }
  Real g[3][3], K[3][3], gi[3][3];
  for (int a = 0; a < 3; ++a)
  for (int b = 0; b < 3; ++b) {
    g[a][b] = u[SymOff(a, b)];
    K[a][b] = u[6 + SymOff(a, b)];
  }
  const Real det = adm::SpatialDet(u[0], u[1], u[2], u[3], u[4], u[5]);
  adm::SpatialInv(1.0/det, u[0], u[1], u[2], u[3], u[4], u[5], &gi[0][0], &gi[0][1],
                  &gi[0][2], &gi[1][1], &gi[1][2], &gi[2][2]);
  gi[1][0] = gi[0][1]; gi[2][0] = gi[0][2]; gi[2][1] = gi[1][2];
  // Christoffel symbols Gd[c][a][b] (first kind, c lowered), Gu[c][a][b] (second kind)
  Real Gd[3][3][3], Gu[3][3][3];
  for (int c = 0; c < 3; ++c)
  for (int a = 0; a < 3; ++a)
  for (int b = 0; b < 3; ++b) {
    Gd[c][a][b] = 0.5*(du[a][SymOff(b, c)] + du[b][SymOff(a, c)] - du[c][SymOff(a, b)]);
  }
  for (int c = 0; c < 3; ++c)
  for (int a = 0; a < 3; ++a)
  for (int b = 0; b < 3; ++b) {
    Gu[c][a][b] = 0.0;
    for (int d = 0; d < 3; ++d) Gu[c][a][b] += gi[c][d]*Gd[d][a][b];
  }
  Real trK = 0.0;
  for (int a = 0; a < 3; ++a)
  for (int b = 0; b < 3; ++b) trK += gi[a][b]*K[a][b];
  Real E[3][3], DK[3][3][3];
  for (int a = 0; a < 3; ++a)
  for (int b = 0; b < 3; ++b) {
    E[a][b] = trK*K[a][b];
    for (int c = 0; c < 3; ++c)
    for (int d = 0; d < 3; ++d) {
      E[a][b] -= gi[c][d]*K[a][c]*K[d][b];
      // Ricci tensor
      E[a][b] += 0.5*gi[c][d]*(ddu[a][c][SymOff(b, d)] + ddu[b][c][SymOff(a, d)] -
                               ddu[c][d][SymOff(a, b)] - ddu[a][b][SymOff(c, d)]);
      for (int e = 0; e < 3; ++e) {
        E[a][b] += gi[c][d]*(Gu[e][a][c]*Gd[e][b][d] - Gu[e][a][b]*Gd[e][c][d]);
      }
    }
    for (int c = 0; c < 3; ++c) {     // D_c K_ab
      DK[c][a][b] = du[c][6 + SymOff(a, b)];
      for (int d = 0; d < 3; ++d) {
        DK[c][a][b] -= Gu[d][c][a]*K[d][b] + Gu[d][c][b]*K[a][d];
      }
    }
  }
  // B_ab = eps_a^cd D_c K_db with eps^{ecd} = [ecd]/sqrt(det), index e lowered
  Real B[3][3];
  for (int a = 0; a < 3; ++a)
  for (int b = 0; b < 3; ++b) {
    B[a][b] = 0.0;
    for (int e = 0; e < 3; ++e) {
      const int c = (e + 1) % 3, d = (e + 2) % 3;
      B[a][b] += g[a][e]*(DK[c][d][b] - DK[d][c][b])/Kokkos::sqrt(det);
    }
  }
  // triad at (x, 0, z): t[0] = e_phi, t[1] = e_r, t[2] = e_theta (Gram-Schmidt order)
  Real t[3][3];
  t[0][0] = 0.0; t[0][1] = x;   t[0][2] = 0.0;
  t[1][0] = x;   t[1][1] = 0.0; t[1][2] = z;
  t[2][0] = x*z; t[2][1] = 0.0; t[2][2] = -x*x;
  for (int n = 0; n < 3; ++n) {
    for (int o = 0; o < n; ++o) {
      Real dot = 0.0;
      for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) dot += g[a][b]*t[n][a]*t[o][b];
      for (int a = 0; a < 3; ++a) t[n][a] -= dot*t[o][a];
    }
    Real nn = 0.0;
    for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) nn += g[a][b]*t[n][a]*t[n][b];
    for (int a = 0; a < 3; ++a) t[n][a] /= Kokkos::sqrt(nn);
  }
  re = 0.0; im = 0.0;
  for (int a = 0; a < 3; ++a)
  for (int b = 0; b < 3; ++b) {
    const Real qr = t[2][a]*t[2][b] - t[0][a]*t[0][b];      // Re, Im of q^a q^b
    const Real qi = -t[2][a]*t[0][b] - t[0][a]*t[2][b];
    re += -0.5*(E[a][b]*qr + B[a][b]*qi);
    im += -0.5*(E[a][b]*qi - B[a][b]*qr);
  }
  const Real r = Kokkos::sqrt(x*x + z*z);
  re *= r;
  im *= r;
}

// M2e B2: Z4cWeyl (Cartoon cache, polar axis = mesh x2) on the exact data
void TestWeyl(MeshBlockPack *pmbp, ParameterInput *pin, const int which,
              const char *tag) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je, ks = indcs.ks;
  const int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;
  const RegionIndcs indcs_ = indcs;
  const Real spin = pin->GetOrAddReal("problem", "bh_spin", 0.6);
  const Real zc = pin->GetOrAddReal("problem", "bh_zc", -4.0);

  FillExactVacuum(pmbp, which, spin, zc, false);
  switch (indcs.ng) {
    case 2: pmbp->pz4c->Z4cWeyl<2>(pmbp); break;
    case 3: pmbp->pz4c->Z4cWeyl<3>(pmbp); break;
    case 4: pmbp->pz4c->Z4cWeyl<4>(pmbp); break;
  }

  auto weyl = pmbp->pz4c->weyl;
  Real e[4] = {0.0, 0.0, 0.0, 0.0};   // error re, im; size re, im
  for (int q = 0; q < 4; ++q) {
    Kokkos::parallel_reduce("cartoon_test_weyl",
      Kokkos::MDRangePolicy<Kokkos::Rank<3>>(DevExeSpace(), {0, js, is},
                                             {nmb, je+1, ie+1}),
    KOKKOS_LAMBDA(const int m, const int j, const int i, Real &mx) {
      Real x1, x2, x3;
      Z4cCartesianPos(kAx, size.d_view(m), indcs_, ks, j, i, x1, x2, x3);
      Real re, im;
      RefPsi4(which, spin, zc, x1, x2, re, im);   // physical (x, 0, z) = mesh (x1, x2)
      Real v;
      if (q == 0) {
        v = weyl.rpsi4(m,ks,j,i) - re;
      } else if (q == 1) {
        v = weyl.ipsi4(m,ks,j,i) - im;
      } else {
        v = (q == 2) ? re : im;
      }
      // a NaN must not be lost in the max
      mx = Kokkos::fmax(mx, Kokkos::isfinite(v) ? Kokkos::fabs(v) : 1.0e30);
    }, Kokkos::Max<Real>(e[q]));
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, e, 4, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  if (global_variable::my_rank == 0) {
    std::printf("CARTOON_RESULT err_psi4re_%s %.17e all\n", tag, e[0]);
    std::printf("CARTOON_RESULT err_psi4im_%s %.17e all\n", tag, e[1]);
    std::printf("CARTOON_RESULT max_psi4re_%s %.17e all\n", tag, e[2]);
    std::printf("CARTOON_RESULT max_psi4im_%s %.17e all\n", tag, e[3]);
  }
}

// -2Y_l0(theta) = sqrt((2l+1)/(4 pi) (l-2)!/(l+2)!) sin^2(theta) P_l''(cos theta), with
// P_l'' = 3 C^(5/2)_{l-2} (independent of swsh in z4c_wave_extr.cpp)
KOKKOS_INLINE_FUNCTION
Real SwY20(const int l, const Real ct, const Real st) {
  Real cm = 0.0, c = 1.0;          // Gegenbauer C_{-1}, C_0
  for (int n = 1; n <= l - 2; ++n) {
    const Real cn = (2.0*ct*(n + 1.5)*c - (n + 3.0)*cm)/n;
    cm = c;
    c = cn;
  }
  const Real nrm = (2.0*l + 1.0)/(4.0*M_PI*(l + 2.0)*(l + 1.0)*l*(l - 1.0));
  return Kokkos::sqrt(nrm)*st*st*3.0*c;
}

// Regular l = 2, m = 0 TT wave: radial functions A, B, C and
// beta = r (3 C' - (6 B - 3 C - 3 A)/r), all times cos(phase) = 1, as series in (w r)^2.
// TT fixes B = (r A' + 3 A)/3, C = (r B' + 3 B + A)/4.
KOKKOS_INLINE_FUNCTION
void TeukRadial(const Real q, Real &A, Real &B, Real &C, Real &beta) {
  A = B = C = beta = 0.0;
  Real a = 1.0;                    // coefficient of q^k in A, times q^k
  for (int k = 0; k < 30; ++k) {
    if (k > 0) a *= -0.5*q/(k*(2.0*k + 5.0));
    const Real b = (2.0*k + 3.0)/3.0*a;
    const Real c = ((2.0*k + 3.0)*b + a)/4.0;
    A += a; B += b; C += c;
    beta += 6.0*k*c - 6.0*b + 3.0*c + 3.0*a;
  }
}

// exchange the MeshBlock ghosts of u_weyl, then WaveExtr; modes (re, im) on every rank
std::vector<Real> ExtractModes(MeshBlockPack *pmbp) {
  Z4c *pz4c = pmbp->pz4c;
  auto *pb = pz4c->pbval_weyl;
  pb->InitRecv(2);
  pb->PackAndSendCC(pz4c->u_weyl, pz4c->coarse_u_weyl);
  while (pb->RecvAndUnpackCC(pz4c->u_weyl, pz4c->coarse_u_weyl) !=
         TaskStatus::complete) {}
  while (pb->ClearSend() != TaskStatus::complete) {}
  while (pb->ClearRecv() != TaskStatus::complete) {}
  pz4c->WaveExtr(pmbp);
  std::vector<Real> md(pz4c->psi_out, pz4c->psi_out + 2*77);
#if MPI_PARALLEL_ENABLED
  MPI_Bcast(md.data(), 2*77, MPI_ATHENA_REAL, 0, MPI_COMM_WORLD);
#endif
  return md;
}

// Test A field (re, im) at mesh (x1, x2); even in x1
KOKKOS_INLINE_FUNCTION
void WaveField(const Real x1, const Real x2, const Real R, Real *v) {
  const Real r = Kokkos::sqrt(x1*x1 + x2*x2);
  Real rl = (r/R)*Kokkos::exp(R*R - r*r);
  v[0] = 0.0;
  v[1] = 0.0;
  for (int l = 2; l <= 8; ++l) {
    rl *= r/R;
    const Real y = rl*SwY20(l, x2/r, x1/r);
    v[0] += y/l;
    v[1] += y*(0.1*l - 0.55);
  }
}

// Max error of CartoonScalarPoint(u_weyl) against WaveField near the axis (after
// WaveExtr has filled the axis ghosts); 1e30 if a point is on no rank or on several
template <int NG>
Real NearAxisError(MeshBlockPack *pmbp, const Real R) {
  const RegionIndcs indcs_ = pmbp->pmesh->mb_indcs;
  auto size = pmbp->pmb->mb_size;
  const int nmb = pmbp->nmb_thispack;
  auto u_weyl = pmbp->pz4c->u_weyl;
  const auto &ms = pmbp->pmesh->mesh_size;
  const Real x3plane = 0.5*(ms.x3min + ms.x3max), dx1 = ms.dx1;
  Real e = 0.0;
  int nfound = 0;
  Kokkos::parallel_reduce("cartoon_test_wx_axis",
    Kokkos::RangePolicy<>(DevExeSpace(), 0, 5*8),
  KOKKOS_LAMBDA(const int n, Real &mx, int &cnt) {
    const Real f[5] = {0.03, 0.3, 0.6, 1.1, 1.6};
    const Real rho = f[n % 5]*dx1, z = -0.46 + 0.13*(n/5), az = 0.4 + 1.3*(n/5);
    Real v[2], ex[2];
    if (z4c::CartoonScalarPoint<NG>(u_weyl, 2, indcs_, size, nmb, x3plane,
                                    rho*Kokkos::cos(az), rho*Kokkos::sin(az), z, v)) {
      ++cnt;
      WaveField(rho, z, R, ex);
      for (int q = 0; q < 2; ++q) {
        const Real d = v[q] - ex[q];
        mx = Kokkos::fmax(mx, Kokkos::isfinite(d) ? Kokkos::fabs(d) : 1.0e30);
      }
    }
  }, Kokkos::Max<Real>(e), Kokkos::Sum<int>(nfound));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &e, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &nfound, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
  return (nfound == 5*8) ? e : 1.0e30;
}

// M2e B3: psi4 extraction. Returns the larger of the exact errors of test A: the largest
// |m != 0| mode and the axis ghost error.
Real TestWaveExtr(MeshBlockPack *pmbp, ParameterInput *pin) {
  Z4c *pz4c = pmbp->pz4c;
  const RegionIndcs indcs_ = pmbp->pmesh->mb_indcs;
  const int is = indcs_.is, ie = indcs_.ie, js = indcs_.js, je = indcs_.je;
  const int ks = indcs_.ks, nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;
  auto u_weyl = pz4c->u_weyl;
  const Real R = pz4c->cartoon_spheres[0]->radius;

  // A. analytic u_weyl on the active cells; every ghost is a sentinel
  Kokkos::deep_copy(u_weyl, 1.0e30);
  par_for("cartoon_test_wx", DevExeSpace(), 0, nmb-1, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int j, const int i) {
    Real x1, x2, x3;
    Z4cCartesianPos(kAx, size.d_view(m), indcs_, ks, j, i, x1, x2, x3);
    Real v[2];
    WaveField(x1, x2, R, v);
    u_weyl(m,0,ks,j,i) = v[0];
    u_weyl(m,1,ks,j,i) = v[1];
  });
  std::vector<Real> md = ExtractModes(pmbp);
  Real el0 = 0.0, em = 0.0;
  auto upd = [](Real &mx, const Real v) {   // a NaN must not be lost in the max
    mx = std::fmax(mx, std::isfinite(v) ? std::fabs(v) : 1.0e30);
  };
  for (int l = 2; l <= 8; ++l) {
    for (int mm = -l; mm <= l; ++mm) {
      const int n = l*l + mm + l - 4;
      if (mm == 0) {
        upd(el0, md[2*n] - 1.0/l);
        upd(el0, md[2*n+1] - (0.1*l - 0.55));
      } else {
        upd(em, md[2*n]);
        upd(em, md[2*n+1]);
      }
    }
  }

  // the axis ghosts WaveExtr filled, and the interpolation next to the axis
  Real eg = 0.0;
  Kokkos::parallel_reduce("cartoon_test_wx_ghost",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>(DevExeSpace(), {0, js, 0}, {nmb, je+1, is}),
  KOKKOS_LAMBDA(const int m, const int j, const int i, Real &mx) {
    Real x1, x2, x3;
    Z4cCartesianPos(kAx, size.d_view(m), indcs_, ks, j, i, x1, x2, x3);
    if (x1 > 0.0 || x1*x1 + x2*x2 > 1.0) return;
    Real v[2];
    WaveField(x1, x2, R, v);
    for (int q = 0; q < 2; ++q) {
      const Real d = u_weyl(m,q,ks,j,i) - v[q];
      mx = Kokkos::fmax(mx, Kokkos::isfinite(d) ? Kokkos::fabs(d) : 1.0e30);
    }
  }, Kokkos::Max<Real>(eg));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &eg, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  Real ea = 0.0;
  switch (indcs_.ng) {
    case 2: ea = NearAxisError<2>(pmbp, R); break;
    case 3: ea = NearAxisError<3>(pmbp, R); break;
    case 4: ea = NearAxisError<4>(pmbp, R); break;
  }

  // B. linear wave through the whole chain
  const Real w = pin->GetOrAddReal("problem", "wave_omega", 5.0), ph = 0.7;
  const Real amp = pin->GetOrAddReal("problem", "wave_amp", 1.0e-4);
  const Real cp = std::cos(ph), sp = std::sin(ph);
  auto u_adm = pmbp->padm->u_adm;
  const int n1 = u_adm.extent_int(4), n2 = u_adm.extent_int(3);
  using adm::ADM;
  std::vector<Real> tk(2*77, 0.0);
  for (int sg = -1; sg <= 1; sg += 2) {
    const Real a0 = sg*amp;
    par_for("cartoon_test_teuk", DevExeSpace(), 0, nmb-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int j, const int i) {
      Real x1, x2, x3;
      Z4cCartesianPos(kAx, size.d_view(m), indcs_, 0, j, i, x1, x2, x3);
      const Real r = Kokkos::sqrt(x1*x1 + x2*x2);
      // physical (x, 0, z) = mesh (x1, x2); for x1 < 0 both e_theta and h_rtheta flip
      const Real s = x1/r, c = x2/r;
      Real A, B, C, beta;
      TeukRadial(w*w*r*r, A, B, C, beta);
      const Real hrr = A*(2.0 - 3.0*s*s), hrt = -3.0*B*s*c;
      const Real htt = 3.0*C*s*s - A, hpp = -3.0*C*s*s + A*(3.0*s*s - 1.0);
      // mesh order 11 12 13 22 23 33 (D-017: x1 = x, x2 = z, x3 = -y)
      const Real h[6] = {hrr*s*s + 2.0*hrt*s*c + htt*c*c,
                         hrr*s*c + hrt*(c*c - s*s) - htt*s*c, 0.0,
                         hrr*c*c - 2.0*hrt*s*c + htt*s*s, 0.0, hpp};
      const Real del[6] = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0};
      for (int o = 0; o < 6; ++o) {
        u_adm(m,ADM::I_ADM_GXX+o,ks,j,i) = del[o] + a0*cp*h[o];
        u_adm(m,ADM::I_ADM_KXX+o,ks,j,i) = 0.5*a0*w*sp*h[o];   // K = -d_t h/2
      }
      u_adm(m,ADM::I_ADM_PSI4,ks,j,i) = 1.0;
    });
    switch (indcs_.ng) {
      case 2: pz4c->Z4cWeyl<2>(pmbp); break;
      case 3: pz4c->Z4cWeyl<3>(pmbp); break;
      case 4: pz4c->Z4cWeyl<4>(pmbp); break;
    }
    md = ExtractModes(pmbp);
    for (int n = 0; n < 2*77; ++n) tk[n] += 0.5*sg*md[n]/amp;
  }
  // r psi4 = r (-(E_tt - E_pp)/2 + B_phi,theta), E = w^2 h/2, B = curl K; psi4 ~ sin^2
  Real A, B, C, beta;
  TeukRadial(w*w*R*R, A, B, C, beta);
  const Real ex20 = (-0.25*w*w*cp*(6.0*C - 3.0*A)*R + 0.5*w*sp*beta)/
                    (0.25*std::sqrt(15.0/(2.0*M_PI)));
  Real et = 0.0;
  for (int n = 0; n < 2*77; ++n) upd(et, tk[n] - ((n == 2*2) ? ex20 : 0.0));
  if (global_variable::my_rank == 0) {
    std::printf("CARTOON_RESULT err_wx_l0 %.17e all\n", el0);
    std::printf("CARTOON_RESULT max_wx_m %.17e all\n", em);
    std::printf("CARTOON_RESULT err_wx_ghost %.17e all\n", eg);
    std::printf("CARTOON_RESULT err_wx_axis %.17e all\n", ea);
    std::printf("CARTOON_RESULT err_wx_teuk %.17e all\n", et/std::fabs(ex20));
    std::printf("CARTOON_RESULT max_wx_teuk %.17e all\n", std::fabs(ex20));
  }
  return std::fmax(em, eg);
}

// M2e B4: trackers on the axis. Returns the exact error (position update, transverse
// components).
Real TestTrackers(Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  Z4c *pz4c = pmbp->pz4c;
  const RegionIndcs indcs_ = pm->mb_indcs;
  const int ks = indcs_.ks, nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;
  auto u0 = pz4c->u0;
  const int n1 = u0.extent_int(4), n2 = u0.extent_int(3);
  par_for("cartoon_test_trk", DevExeSpace(), 0, nmb-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int j, const int i) {
    Real x, z, yp;
    Z4cCartesianPos(kAx, size.d_view(m), indcs_, 0, j, i, x, z, yp);
    Real a[Z4c::nz4c];
    AnalyticState<Real>(x, 0.0, z, a);
    for (int n = 0; n < Z4c::nz4c; ++n) u0(m,n,ks,j,i) = (x > 0.0) ? a[n] : 1.0e30;
  });
  pz4c->CartoonAxisBC(pmbp, u0, Z4c::CartoonParityTable());

  const Real dt_save = pm->dt;
  pm->dt = 0.01;
  Real ev = 0.0, mv = 0.0, ep = 0.0;
  auto upd = [](Real &mx, const Real v) {   // a NaN must not be lost in the max
    mx = std::fmax(mx, std::isfinite(v) ? std::fabs(v) : 1.0e30);
  };
  for (auto &pt : pz4c->ptracker) {
    const Real z0 = pt->GetPos(1);
    Real a[Z4c::nz4c];
    AnalyticState<Real>(0.0, 0.0, z0, a);
    const Real beta = a[Z4c::I_Z4C_BETAX + MeshComp(2)];
    pt->InterpolateVelocity(pmbp);
    pt->EvolveTracker(pmbp);   // also gives every rank the owner's position, velocity
    pt->WriteTracker();
    upd(ev, pt->GetVel(1) + beta);
    upd(mv, beta);
    upd(ep, pt->GetPos(1) - (z0 + pm->dt*pt->GetVel(1)));
    for (int d = 0; d < 3; d += 2) {
      upd(ep, pt->GetPos(d));
      upd(ep, pt->GetVel(d));
    }
  }
  pm->dt = dt_save;
  if (global_variable::my_rank == 0) {
    std::printf("CARTOON_RESULT err_trk_vel %.17e all\n", ev);
    std::printf("CARTOON_RESULT max_trk_vel %.17e all\n", mv);
    std::printf("CARTOON_RESULT err_trk_pos %.17e all\n", ep);
  }
  return ep;
}

// M2f: FastFlow Cartoon point evaluation against the rotating analytic field
template <int NG>
void TestFastFlowPoint(MeshBlockPack *pmbp) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int ks = indcs.ks;
  const int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;
  const RegionIndcs indcs_ = indcs;
  auto u_adm = pmbp->padm->u_adm;
  const int n1 = u_adm.extent_int(4), n2 = u_adm.extent_int(3);
  using adm::ADM;
  // u_adm on the whole plane (x1 ghosts included): g = g-tilde, K = A-tilde (mesh comps)
  par_for("cartoon_test_m2f_fill", DevExeSpace(), 0, nmb-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int j, const int i) {
    Real x, z, yp;
    Z4cCartesianPos(kAx, size.d_view(m), indcs_, 0, j, i, x, z, yp);
    Real a[Z4c::nz4c];
    AnalyticState<Real>(x, 0.0, z, a);
    for (int o = 0; o < 6; ++o) {
      u_adm(m,ADM::I_ADM_GXX+o,ks,j,i) = a[Z4c::I_Z4C_GXX+o];
      u_adm(m,ADM::I_ADM_KXX+o,ks,j,i) = a[Z4c::I_Z4C_AXX+o];
    }
    u_adm(m,ADM::I_ADM_PSI4,ks,j,i) = 1.0;
  });
  const int gind[6] = {ADM::I_ADM_GXX, ADM::I_ADM_GXY, ADM::I_ADM_GXZ,
                       ADM::I_ADM_GYY, ADM::I_ADM_GYZ, ADM::I_ADM_GZZ};
  const int Kind[6] = {ADM::I_ADM_KXX, ADM::I_ADM_KXY, ADM::I_ADM_KXZ,
                       ADM::I_ADM_KYY, ADM::I_ADM_KYZ, ADM::I_ADM_KZZ};
  const Real dx1 = size.h_view(0).dx1;
  const Real x3plane = 0.5*(pmbp->pmesh->mesh_size.x3min + pmbp->pmesh->mesh_size.x3max);
  const Real zlo = pmbp->pmesh->mesh_size.x2min, zhi = pmbp->pmesh->mesh_size.x2max;
  // points: rho = f dx1, 8 azimuths, 3 heights
  constexpr int NF = 9, NPHI = 8, NZ = 3;
  const Real fr[NF] = {0.03, 0.1, 0.3, 0.6, 0.99, 1.0, 1.5, 3.0, 10.0};
  Real e[4] = {0.0, 0.0, 0.0, 0.0};   // g, K, dg far, dg axis
  for (int q = 0; q < 4; ++q) {
    Kokkos::parallel_reduce("cartoon_test_m2f_pt",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, NF*NPHI*NZ),
    KOKKOS_LAMBDA(const int n, Real &mx) {
      const int f = n % NF, ip = (n/NF) % NPHI, iz = n/(NF*NPHI);
      const Real rho = fr[f]*dx1;
      const Real ph = 0.37 + 2.0*M_PI*ip/NPHI;
      const Real X1 = rho*Kokkos::cos(ph), X3 = rho*Kokkos::sin(ph);
      const Real X2 = zlo + (0.27 + 0.23*iz)*(zhi - zlo);
      Real gp[6], Kp[6], dgp[18];
      if (!z4c::CartoonFastFlowPoint<NG>(u_adm, gind, Kind, indcs_, size, nmb, x3plane,
                                         X1, -X3, X2, gp, Kp, dgp)) return;
      // analytic: AnalyticState takes (x1, x3, x2) and returns mesh components
      const int mc[3] = {0, 2, 1};     // physical index -> mesh index
      const Real sg[3] = {1.0, -1.0, 1.0};   // physical y = -mesh x3
      const int pa[6] = {0, 0, 0, 1, 1, 2}, pb[6] = {0, 1, 2, 1, 2, 2};
      Real v = 0.0;
      if (q < 2) {
        Real a[Z4c::nz4c];
        AnalyticState<Real>(X1, X3, X2, a);
        const int base = (q == 0) ? Z4c::I_Z4C_GXX : Z4c::I_Z4C_AXX;
        for (int c = 0; c < 6; ++c) {
          const int i = pa[c], j = pb[c];
          const Real an = sg[i]*sg[j]*a[base + SymOff(mc[i], mc[j])];
          v = Kokkos::fmax(v, Kokkos::fabs(((q == 0) ? gp[c] : Kp[c]) - an));
        }
      } else {
        if ((q == 2) != (fr[f] >= 1.0)) return;
        for (int k = 0; k < 3; ++k) {     // physical derivative direction
          // d/d(phys k) = sg[k] d/d(mesh mc[k]); AnalyticState args (x1, x3, x2)
          HD A1(X1), A3(X3), A2(X2);
          if (mc[k] == 0) A1 = HD(X1, 1, 0, 0);
          if (mc[k] == 1) A2 = HD(X2, 1, 0, 0);
          if (mc[k] == 2) A3 = HD(X3, 1, 0, 0);
          HD a[Z4c::nz4c];
          AnalyticState<HD>(A1, A3, A2, a);
          for (int c = 0; c < 6; ++c) {
            const int i = pa[c], j = pb[c];
            const Real an = sg[k]*sg[i]*sg[j]*a[Z4c::I_Z4C_GXX + SymOff(mc[i], mc[j])].a;
            v = Kokkos::fmax(v, Kokkos::fabs(dgp[6*k + c] - an));
          }
        }
      }
      mx = Kokkos::fmax(mx, v);
    }, Kokkos::Max<Real>(e[q]));
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, e, 4, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  if (global_variable::my_rank == 0) {
    std::printf("CARTOON_RESULT err_ffg %.17e all\n", e[0]);
    std::printf("CARTOON_RESULT err_ffK %.17e all\n", e[1]);
    std::printf("CARTOON_RESULT err_ffdg_far %.17e all\n", e[2]);
    std::printf("CARTOON_RESULT err_ffdg_axis %.17e all\n", e[3]);
  }
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::Z4cCartoonTest()

void ProblemGenerator::Z4cCartoonTest(ParameterInput *pin, const bool restart) {
  if (restart) return;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  z4c::Z4c *pz4c = pmbp->pz4c;
  if (pz4c == nullptr || !pz4c->IsCartoon()) {
    std::cout << "### FATAL ERROR z4c_cartoon_test requires <z4c> on a 2D "
              << "coord = cylindrical_axisym mesh (2D Cartoon)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  auto &indcs = pmy_mesh_->mb_indcs;
  const int ng = indcs.ng, is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nmb = pmbp->nmb_thispack;
  const int npt = pin->GetOrAddInteger("problem", "npt", 2*ng + 1);
  const Real tol_exact = pin->GetOrAddReal("problem", "tol_exact", 1.0e-12);
  const std::string wrong = pin->GetOrAddString("problem", "wrong_parity", "none");
  const int ntime = pin->GetOrAddInteger("problem", "ntime", 0);

  Z4c::CartoonParity par = Z4c::CartoonParityTable();
  if (wrong != "none") {
    int nw = -1;
    for (int n = 0; n < Z4c::nz4c; ++n) {
      if (wrong == Z4c::Z4c_names[n]) nw = n;
    }
    if (nw < 0) {
      std::cout << "### FATAL ERROR unknown wrong_parity '" << wrong << "'" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    par.p[nw] = -par.p[nw];
    if (global_variable::my_rank == 0) {
      std::printf("CARTOON_TEST deliberately WRONG parity for %s: %+d\n",
                  Z4c::Z4c_names[nw], par.p[nw]);
    }
  }

  // 1. analytic field on the plane, x > 0 only; x < 0 gets a sentinel
  auto u0 = pz4c->u0;
  auto &size = pmbp->pmb->mb_size;
  const RegionIndcs indcs_ = pmbp->pmesh->mb_indcs;
  const int n1 = u0.extent_int(4), n2 = u0.extent_int(3);
  par_for("cartoon_test_init", DevExeSpace(), 0, nmb-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int j, const int i) {
    Real x, z, yp;
    Z4cCartesianPos(kAx, size.d_view(m), indcs_, 0, j, i, x, z,
                    yp);
    Real a[Z4c::nz4c];
    AnalyticState<Real>(x, 0.0, z, a);
    for (int n = 0; n < Z4c::nz4c; ++n) u0(m,n,ks,j,i) = (x > 0.0) ? a[n] : 1.0e30;
  });

  // 2. axis boundary on u0, then compare the x < 0 cells with the analytic field
  pz4c->CartoonAxisBC(pmbp, u0, par);
  Errs eaxis;
  for (int n = 0; n < Z4c::nz4c; ++n) {
    Real emax = 0.0;
    Kokkos::parallel_reduce("cartoon_test_axis_err",
      Kokkos::MDRangePolicy<Kokkos::Rank<3>>(DevExeSpace(), {0, 0, 0}, {nmb, n2, n1}),
    KOKKOS_LAMBDA(const int m, const int j, const int i, Real &mx) {
      Real x, z, yp;
      Z4cCartesianPos(kAx, size.d_view(m), indcs_, 0, j, i, x, z,
                      yp);
      if (x > 0.0) return;
      Real a[Z4c::nz4c];
      AnalyticState<Real>(x, 0.0, z, a);
      mx = Kokkos::fmax(mx, Kokkos::fabs(u0(m,n,ks,j,i) - a[n]));
    }, Kokkos::Max<Real>(emax));
    eaxis.v[n] = emax;
  }

  // 3. fill with the pi-copy for x < 0 (production path), keep a copy, then the direct
  //    interpolation at rho for x < 0, and compare the two on the x < 0 ghost cells
  pz4c->CartoonFill(pmbp, npt, par, true);
  DvceArray5D<Real> udirect("cartoon_udirect", pz4c->u_cart.extent(0),
                            pz4c->u_cart.extent(1), pz4c->u_cart.extent(2),
                            pz4c->u_cart.extent(3), pz4c->u_cart.extent(4));
  Kokkos::deep_copy(udirect, pz4c->u_cart);
  pz4c->CartoonFill(pmbp, npt, par, false);
  auto uc = pz4c->u_cart;
  Real exc = 0.0;
  Kokkos::parallel_reduce("cartoon_test_xcheck",
    Kokkos::MDRangePolicy<Kokkos::Rank<5>>(DevExeSpace(), {0, 0, 0, 0, 0},
                                           {nmb, Z4c::nz4c, 2*ng+1, n2, n1}),
  KOKKOS_LAMBDA(const int m, const int n, const int kc, const int j, const int i,
                Real &mx) {
    Real x, z, yp;
    Z4cCartesianPos(kAx, size.d_view(m), indcs_, 0, j, i, x, z,
                    yp);
    if (x > 0.0 || kc == ng) return;
    mx = Kokkos::fmax(mx, Kokkos::fabs(uc(m,n,kc,j,i) - udirect(m,n,kc,j,i)));
  }, Kokkos::Max<Real>(exc));

  // R6: Z4cCartesianPos returns mesh order (R, z, 0) at the arithmetic midpoints (never
  // the centroids); D-017
  Real epos = 0.0;
  Kokkos::parallel_reduce("cartoon_test_pos",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>(DevExeSpace(), {0, 0, 0}, {nmb, n2, n1}),
  KOKKOS_LAMBDA(const int m, const int j, const int i, Real &mx) {
    Real x, z, yp;
    Z4cCartesianPos(kAx, size.d_view(m), indcs_, 0, j, i, x, z, yp);
    const Real xm = size.d_view(m).x1min + (i - is + 0.5)*size.d_view(m).dx1;
    const Real zm = size.d_view(m).x2min + (j - js + 0.5)*size.d_view(m).dx2;
    mx = Kokkos::fmax(mx, Kokkos::fabs(x - xm) + Kokkos::fabs(yp) + Kokkos::fabs(z - zm));
  }, Kokkos::Max<Real>(epos));

  // 4. report
  std::vector<std::array<int, 4>> clamps;
  pz4c->CartoonClampStats(pmbp, npt, clamps);
  Real chk = 0.0;
  Kokkos::parallel_reduce("cartoon_test_checksum",
    Kokkos::MDRangePolicy<Kokkos::Rank<5>>(DevExeSpace(), {0, 0, 0, 0, 0},
                                           {nmb, Z4c::nz4c, 2*ng+1, n2, n1}),
  KOKKOS_LAMBDA(const int m, const int n, const int kc, const int j, const int i,
                Real &sum) {
    sum += Kokkos::fabs(uc(m,n,kc,j,i));
  }, chk);

  if (global_variable::my_rank == 0) {
    std::printf("CARTOON_RESULT ng %d\nCARTOON_RESULT npt %d\nCARTOON_RESULT nx1 %d\n",
                ng, npt, pmy_mesh_->mesh_indcs.nx1);
    std::printf("CARTOON_RESULT dx %.17e\n", size.h_view(0).dx1);
    std::printf("CARTOON_RESULT checksum %.17e\n", chk);
    std::printf("CARTOON_RESULT err_xcheck %.17e all\n", exc);
    std::printf("CARTOON_RESULT err_pos %.17e all\n", epos);
    for (auto &c : clamps) {
      std::printf("CARTOON_CLAMP l=%d low=%d high=%d total=%d\n", c[0], c[1], c[2], c[3]);
    }
  }
  Report("err_axis", eaxis);
  Report("err_plane0", GhostErrors(pmbp, uc, 3));
  Report("err_ghost", GhostErrors(pmbp, uc, 0));
  Report("err_ghost_int", GhostErrors(pmbp, uc, 1));
  Report("err_corner", GhostErrors(pmbp, uc, 2));
  switch (ng) {
    case 2: RunDerivs<2>(pmbp, uc); break;
    case 3: RunDerivs<3>(pmbp, uc); break;
    case 4: RunDerivs<4>(pmbp, uc); break;
  }

  // 4b. M2g (D-035): analytic x3 derivatives on u0 (analytic field + axis BC) against the
  // exact ones, the first-column 1/x^2 cancellation, and CalcRHS analytic vs interp
  // <problem> m2g_flip = true reverses the rotation sense (negative control: must fail)
  Real ean = 0.0;
  if (pin->GetOrAddBoolean("problem", "m2g", true)) {
    const Real sgn = pin->GetOrAddBoolean("problem", "m2g_flip", false) ? -1.0 : 1.0;
    switch (ng) {
      case 2: ean = TestAnalytic<2>(pmbp, sgn); break;
      case 3: ean = TestAnalytic<3>(pmbp, sgn); break;
      case 4: ean = TestAnalytic<4>(pmbp, sgn); break;
    }
  }

  // 5. optional timing on the production path: the fill vs CalcRHS (which includes one)
  if (ntime > 0) {
    Kokkos::Timer timer;
    Kokkos::fence();
    timer.reset();
    for (int r = 0; r < ntime; ++r) pz4c->CartoonFill(pmbp);
    Kokkos::fence();
    const Real tfill = timer.seconds()/ntime;
    timer.reset();
    for (int r = 0; r < ntime; ++r) {
      switch (ng) {
        case 2: pz4c->CalcRHS<2>(nullptr, 0); break;
        case 3: pz4c->CalcRHS<3>(nullptr, 0); break;
        case 4: pz4c->CalcRHS<4>(nullptr, 0); break;
      }
    }
    Kokkos::fence();
    const Real trhs = timer.seconds()/ntime;
    if (global_variable::my_rank == 0) {
      std::printf("CARTOON_RESULT t_fill_ms %.6e\nCARTOON_RESULT t_calcrhs_ms %.6e\n",
                  1e3*tfill, 1e3*trhs);
      std::printf("CARTOON_RESULT fill_over_rhs_without_fill %.6e\n",
                  tfill/(trhs - tfill));
    }
  }

  // 6. M2a: ADMToZ4c and the ADM constraints under Cartoon (production fill)
  Real eadm = 0.0;
  if (pin->GetOrAddBoolean("problem", "m2a", true)) {
    eadm = TestADMToZ4c(pmbp, pin);
    TestConstraints(pmbp, pin, 0, "schw");
    TestConstraints(pmbp, pin, 1, "kerr");
    TestConstraints(pmbp, pin, 2, "bl2");
    TestConstraints(pmbp, pin, 3, "blx");
  }

  // 7. M2f: FastFlow Cartoon point evaluation (near-axis included)
  if (pin->GetOrAddBoolean("problem", "m2f", true)) {
    switch (ng) {
      case 2: TestFastFlowPoint<2>(pmbp); break;
      case 3: TestFastFlowPoint<3>(pmbp); break;
      case 4: TestFastFlowPoint<4>(pmbp); break;
    }
  }

  // 8. M2e B2: Weyl scalars under Cartoon
  if (pin->GetOrAddBoolean("problem", "m2e", true)) {
    TestWeyl(pmbp, pin, 0, "schw");
    TestWeyl(pmbp, pin, 1, "kerr");
  }

  // 9. M2e B3: psi4 extraction (needs nrad_wave_extraction > 0)
  Real ewxm = 0.0;
  if (pz4c->nrad > 0 && pin->GetOrAddBoolean("problem", "m2e_wave", true)) {
    ewxm = TestWaveExtr(pmbp, pin);
  }

  // 10. M2e B4: compact-object trackers (needs co_0_type)
  Real etrk = 0.0;
  if (!pz4c->ptracker.empty() && pin->GetOrAddBoolean("problem", "m2e_track", true)) {
    etrk = TestTrackers(pmy_mesh_);
  }

  // gates: the exact checks
  int nmax;
  const Real ea = MaxOf(eaxis, nmax);
  bool ok = (ea <= tol_exact) && (exc <= tol_exact) && (epos <= tol_exact) &&
            (eadm <= tol_exact) && (ewxm <= tol_exact) &&
            (etrk <= tol_exact) && (ean <= tol_exact);
  if (global_variable::my_rank == 0) {
    std::printf("CARTOON_TEST %s err_axis=%.3e (%s) err_xcheck=%.3e err_pos=%.3e "
                "err_adm2z4c=%.3e err_wx_exact=%.3e err_trk_pos=%.3e err_an_d3=%.3e "
                "tol=%.1e\n", ok ? "PASS" : "FAIL", ea, Z4c::Z4c_names[nmax], exc, epos,
                eadm, ewxm, etrk, ean, tol_exact);
  }
  if (!ok) std::exit(EXIT_FAILURE);
}
