//========================================================================================
// AthenaK astrophysical fluid dynamics & numerical relativity code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file cfc_kerr.cpp
//! \brief W4 (K-004 Part B; kerr_methods.tex sec. 8): the Kerr path of the CFC step.
//!
//! With <cfc> kerr_background = true every flat-path solver function of cfc.cpp branches
//! here at its top; the task graph, its ghost exchanges and the floors are unchanged.
//!   X:     DL X = 8 pi gt^ij S*_j (eq:cX), MGKerrVectorDriver <cfc_kerr_x>;
//!   Ahat:  Ahat^ij = Ahat0^ij + (Lt X)^ij (eq:mom, eq:G2; Dx<NGHOST> of the exchanged X,
//!          the background's d gt analytic);
//!   psi:   eq:cpsi, MGKerrScalarDriver <cfc_kerr_psi> (kind psi), g_ij = psi^4 gt_ij;
//!   chi:   eq:cchi, MGKerrScalarDriver <cfc_kerr_chi> (kind chi), chi = alpha psi;
//!   beta:  eq:cbeta, MGKerrVectorDriver <cfc_kerr_beta>; beta' = beta0 + b + xidot.
//! The background (kbg_, W1) is refilled about x_BH(t) once per solve (SolveVecXTask), and
//! the flat-named background arrays CFC's shared code reads (u_psi0, u_alpha0_psi0,
//! beta0_u, a0_dd, a0_sq, grad_ap6_0) are derived from it, with a0_dd = Ahat0^ij (upper,
//! like a_dd on this path) and grad_ap6_0 = d(alpha0 psi0^-6) analytic, so that
//! BuildShiftSource's cross terms 2[Ahat^ij d_j dap6 + (Ahat - Ahat0)^ij grad_ap6_0_j] are
//! eq:cbeta's.

#include <climits>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "parameter_input.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "utils/finite_diff.hpp"
#include "mhd/mhd.hpp"
#include "driver/driver.hpp"
#include "cfc.hpp"
#include "kerr_background.hpp"
#include "kerr_mg_ops.hpp"
#include "mg_kerr_scalar.hpp"
#include "mg_kerr_vector.hpp"
#include "kerr_shibata.hpp"

namespace cfc {

namespace {

[[noreturn]] void KerrFatal(const std::string &msg) {
  std::cout << "### FATAL ERROR in CFC (kerr_background): " << msg << std::endl;
  std::exit(EXIT_FAILURE);
}

//! K-024 (b) (RK-046 §2): <cfc> kerr_nonfinite_check (default false). When true, the Kerr
//! metric path is scanned for non-finite values (a bit test, kmg::NonFinite, never through
//! an fmax reduction that would drop a NaN) after the background fill, before and after each
//! of the four solves and after psi^4; the first one found is reported (rank, block, cell,
//! position and r about x_BH) and the run stops with a FATAL. Read-only: bitwise on finite
//! runs. One CFC per process, so a file-scope flag (no change to the shared cfc.hpp).
bool g_nf_check = false;

//! count the non-finite f(m, v, k, j, i) over the pack's interior (+ ghosts) cells, nv
//! variables; on any hit (summed over ranks) report and stop
template <typename F>
void NfScan(const char *what, MeshBlockPack *pp, int nv, bool ghosts, const Real xbh[3],
            const F &f) {
  if (!g_nf_check) return;
  auto &indcs = pp->pmesh->mb_indcs;
  const int ng = ghosts ? indcs.ng : 0;
  const int is = indcs.is - ng, js = indcs.js - ng, ks = indcs.ks - ng;
  const int ni = indcs.nx1 + 2*ng, nj = indcs.nx2 + 2*ng, nk = indcs.nx3 + 2*ng;
  const int nmb = pp->nmb_thispack;
  const long ntot = static_cast<long>(nmb)*nv*nk*nj*ni;
  long cnt = 0, first = LONG_MAX;
  Kokkos::parallel_reduce("cfc_kerr_nfscan", Kokkos::RangePolicy<DevExeSpace>(0, ntot),
  KOKKOS_LAMBDA(const long idx, long &c, long &fi) {
    long r = idx;
    const int i = is + static_cast<int>(r % ni); r /= ni;
    const int j = js + static_cast<int>(r % nj); r /= nj;
    const int k = ks + static_cast<int>(r % nk); r /= nk;
    const int v = static_cast<int>(r % nv); r /= nv;
    const int m = static_cast<int>(r);
    if (kmg::NonFinite(f(m, v, k, j, i))) {
      c += 1;
      if (idx < fi) fi = idx;
    }
  }, Kokkos::Sum<long>(cnt), Kokkos::Min<long>(first));
  long tot = cnt;
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &tot, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
  if (cnt > 0) {
    long r = first;
    const int i = is + static_cast<int>(r % ni); r /= ni;
    const int j = js + static_cast<int>(r % nj); r /= nj;
    const int k = ks + static_cast<int>(r % nk); r /= nk;
    const int v = static_cast<int>(r % nv); r /= nv;
    const int m = static_cast<int>(r);
    const RegionSize &b = pp->pmb->mb_size.h_view(m);
    const Real x = b.x1min + (i - indcs.is + 0.5)*b.dx1;
    const Real y = b.x2min + (j - indcs.js + 0.5)*b.dx2;
    const Real z = b.x3min + (k - indcs.ks + 0.5)*b.dx3;
    const Real rr = std::sqrt((x - xbh[0])*(x - xbh[0]) + (y - xbh[1])*(y - xbh[1])
                              + (z - xbh[2])*(z - xbh[2]));
    std::printf("KERR NONFINITE %s rank= %d count= %ld first: gid= %d lev= %d m= %d v= %d "
                "k,j,i= %d %d %d x= %.6f %.6f %.6f r= %.6e dx= %.6e cycle= %d\n", what,
                global_variable::my_rank, cnt, pp->gids + m,
                pp->pmb->mb_lev.h_view(m), m, v, k, j, i, x, y, z, rr, b.dx1,
                pp->pmesh->ncycle);
    std::fflush(stdout);
  }
  if (tot > 0) {
#if MPI_PARALLEL_ENABLED
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    KerrFatal(std::string("non-finite values in ") + what + " (" + std::to_string(tot)
              + " cells, all ranks; <cfc> kerr_nonfinite_check, K-024).");
  }
}

KOKKOS_INLINE_FUNCTION int KSym(int a, int b) {
  // xx 0, xy 1, xz 2, yy 3, yz 4, zz 5
  const int i = (a < b) ? a : b, j = (a < b) ? b : a;
  return (i == 0) ? j : ((i == 1) ? 2 + j : 5);
}

//! Ahat^ij = Ahat0^ij + (Lt X)^ij (eq:G2), with d_k gt^ij = -gt^ia gt^jb d_k gt_ab from the
//! background (no finite differences of it) and d_k X^j = Dx<NGHOST> of the exchanged X
//! (u_p_x ch. 0-2). Also Ahat^2 = gt_ik gt_jl Ahat^ij Ahat^kl and, cancellation-free,
//! Ahat^2 - Ahat0^2 = gt_ik gt_jl (Ahat - Ahat0)^ij (Ahat + Ahat0)^kl. Interior cells.
template <int NGHOST>
void KerrAhatImpl(MeshBlockPack *pmbp, const DvceArray5D<Real> &kbg,
                  const DvceArray5D<Real> &ux,
                  AthenaTensor<Real, TensorSymm::SYM2, 3, 2> &a_dd, DvceArray5D<Real> &a_sq,
                  DvceArray5D<Real> &da2) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  par_for("cfc_kerr_ahat", DevExeSpace(), 0, pmbp->nmb_thispack-1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const Real idx[] = {1.0/size.d_view(m).dx1, 1.0/size.d_view(m).dx2,
                        1.0/size.d_view(m).dx3};
    Real dX[3][3];   // d_k X^c
    for (int kk = 0; kk < 3; ++kk) {
      for (int c = 0; c < 3; ++c) { dX[kk][c] = Dx<NGHOST>(kk, idx, ux, m, c, k, j, i); }
    }
    const Real divX = dX[0][0] + dX[1][1] + dX[2][2];
    Real X[3];
    for (int c = 0; c < 3; ++c) { X[c] = ux(m, c, k, j, i); }
    Real gu[3][3], gd[3][3];
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        gu[a][b] = kbg(m, kKbgGtu + KSym(a, b), k, j, i);
        gd[a][b] = kbg(m, kKbgGt + KSym(a, b), k, j, i);
      }
    }
    // X^k d_k gt_ab
    Real xdg[3][3];
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        Real s = 0.0;
        for (int kk = 0; kk < 3; ++kk) {
          s += X[kk]*kbg(m, kKbgDGt + 6*kk + KSym(a, b), k, j, i);
        }
        xdg[a][b] = s;
      }
    }
    Real ah[3][3], a0[3][3];
    for (int p = 0; p < 3; ++p) {
      for (int q = p; q < 3; ++q) {
        Real lx = -2.0/3.0*gu[p][q]*divX;
        for (int kk = 0; kk < 3; ++kk) { lx += gu[p][kk]*dX[kk][q] + gu[q][kk]*dX[kk][p]; }
        // -X^k d_k gt^pq = +gt^pa gt^qb X^k d_k gt_ab
        for (int a = 0; a < 3; ++a) {
          for (int b = 0; b < 3; ++b) { lx += gu[p][a]*gu[q][b]*xdg[a][b]; }
        }
        const Real b0 = kbg(m, kKbgAhu + KSym(p, q), k, j, i);
        a0[p][q] = a0[q][p] = b0;
        ah[p][q] = ah[q][p] = b0 + lx;
        a_dd(m, p, q, k, j, i) = b0 + lx;
      }
    }
    // lowered: gt_ia gt_jb A^ab
    Real sq = 0.0, dsq = 0.0;
    for (int p = 0; p < 3; ++p) {
      for (int q = 0; q < 3; ++q) {
        Real lo = 0.0, lsum = 0.0;
        for (int a = 0; a < 3; ++a) {
          for (int b = 0; b < 3; ++b) {
            lo += gd[p][a]*gd[q][b]*ah[a][b];
            lsum += gd[p][a]*gd[q][b]*(ah[a][b] + a0[a][b]);
          }
        }
        sq += lo*ah[p][q];
        dsq += lsum*(ah[p][q] - a0[p][q]);
      }
    }
    a_sq(m, 0, k, j, i) = sq;
    da2(m, 0, k, j, i) = dsq;
  });
}

//! K-034: the face flux of Dt^2 f = d_i(gt^ij d_j f) through the face between the cells at
//! offsets s e_d and (s - 1) e_d (s = 0 the lower face, 1 the upper), gt^ij at the face
//! centre (g, packed xx xy xz yy yz zz): the MG operator's flux (kerr_mg_ops.hpp FluxLoX..Z,
//! a 19-point stencil) with per-direction spacing. f(di, dj, dk) reads the cell at offset.
template <class F>
KOKKOS_INLINE_FUNCTION Real KHamFlux(const F &f, int d, int s, const Real g[6],
                                     const Real dx[3]) {
  int a[3] = {0, 0, 0}, b[3] = {0, 0, 0};
  a[d] = s; b[d] = s - 1;
  Real fl = g[KSym(d, d)]*(f(a[0], a[1], a[2]) - f(b[0], b[1], b[2]))/dx[d];
  for (int e = 0; e < 3; ++e) {
    if (e == d) continue;
    int ap[3] = {a[0], a[1], a[2]}, am[3] = {a[0], a[1], a[2]};
    int bp[3] = {b[0], b[1], b[2]}, bm[3] = {b[0], b[1], b[2]};
    ap[e] += 1; am[e] -= 1; bp[e] += 1; bm[e] -= 1;
    fl += g[KSym(d, e)]*((f(ap[0], ap[1], ap[2]) - f(am[0], am[1], am[2]))
                         + (f(bp[0], bp[1], bp[2]) - f(bm[0], bm[1], bm[2])))*0.25/dx[e];
  }
  return fl;
}

//! K-034 (user 2026-12-04): tde_ham's Kerr form. The Kerr psi equation (eq:cpsi,
//! kerr_mg_ops.hpp KerrPsiRHS) in the residual form about the background psi0, which
//! satisfies Dt^2 psi0 - (Rt/8) psi0 + Ahat0^2 psi0^-7/8 = 0 analytically:
//!   H = Dt^2_FD (psi - psi0) - (Rt/8)(psi - psi0) + 2 pi E*/psi
//!       + (Ahat^2 psi^-7 - Ahat0^2 psi0^-7)/8,
//! E* = tau + D (densitized by sqrt(det g) = psi^6, det gt = 1), Ahat^2 = gt_ia gt_jb Ahat^ij
//! Ahat^ab, Dt^2_FD the MG's flux form with gt^ij evaluated pointwise at the face centres
//! (PointMetric with the psi driver's CoefSource: the same table, hole position kbg_xbh_,
//! blend and tilt). psi = adm.psi4^(1/4), psi0/Rt/gt/d gt/Ahat0/alpha0 from kbg_. Variants
//! of Ahat^ij (upper; the flat TDEHam's three):
//!   X     : the solver's, gt^ia gt^jb psi^2 adm.vK_ab (= Ahat0 + (Lt X));
//!   Lb    : psi^6 (Lt beta_H)^ij/(2 alpha), beta_H = adm.beta_u - frame_vel_u (the hole frame,
//!           where gt is static; the xidot drop-out of the flat form does not hold here since
//!           (Lt v)^ij = gt^ik d_k v^j + gt^jk d_k v^i - v^k d_k gt^ij - 2/3 gt^ij d_k v^k);
//!   Lb_bg : Lb with (Lt beta0)_FD replaced by its identity 2 alpha0 psi0^-6 Ahat0^ij.
//!   H_bg  : Dt^2_FD psi0 - (Rt/8) psi0 + Ahat0^2 psi0^-7/8 (the background's discretisation).
template <int NG>
void KerrHamImpl(MeshBlockPack *pmbp, const DvceArray5D<Real> &kbg, const kmg::CoefSource cs,
                 const AthenaTensor<Real, TensorSymm::NONE, 3, 1> &beta0, const Real fvel[3],
                 DvceArray5D<Real> &q) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  auto &adm = pmbp->padm->adm;
  auto u0 = pmbp->pmhd->u0;
  const bool use_exc = pmbp->pcoord->coord_data.bh_excise;
  auto exc = pmbp->pcoord->excision_floor;
  const Real fv0 = fvel[0], fv1 = fvel[1], fv2 = fvel[2];
  par_for("cfc_kerr_ham", DevExeSpace(), 0, pmbp->nmb_thispack-1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const int kq = k - ks, jq = j - js, iq = i - is;
    if (use_exc && exc(m, k, j, i)) {
      for (int n = 0; n < CFC::kKerrHamN; ++n) q(m, n, kq, jq, iq) = 0.0;
      return;
    }
    const auto &sz = size.d_view(m);
    const Real dx[3] = {sz.dx1, sz.dx2, sz.dx3};
    const Real idx[3] = {1.0/sz.dx1, 1.0/sz.dx2, 1.0/sz.dx3};
    const Real xc[3] = {CellCenterX(i - is, indcs.nx1, sz.x1min, sz.x1max),
                        CellCenterX(j - js, indcs.nx2, sz.x2min, sz.x2max),
                        CellCenterX(k - ks, indcs.nx3, sz.x3min, sz.x3max)};
    // gt^ij at the six face centres (2d: lower, 2d+1: upper)
    Real gf[6][6];
    for (int d = 0; d < 3; ++d) {
      for (int s = 0; s < 2; ++s) {
        Real xf[3] = {xc[0], xc[1], xc[2]};
        xf[d] += (s - 0.5)*dx[d];
        Real gt[6], dgt[3][6];
        kmg::PointMetric(cs, xf[0], xf[1], xf[2], gt, gf[2*d + s], dgt);
      }
    }
    auto ps = [&](int di, int dj, int dk) {
      return Kokkos::pow(adm.psi4(m, k + dk, j + dj, i + di), 0.25);
    };
    auto p0 = [&](int di, int dj, int dk) { return kbg(m, kKbgPsi0, k + dk, j + dj, i + di); };
    auto du = [&](int di, int dj, int dk) { return ps(di, dj, dk) - p0(di, dj, dk); };
    Real lap = 0.0, lap0 = 0.0;
    for (int d = 0; d < 3; ++d) {
      lap += (KHamFlux(du, d, 1, gf[2*d + 1], dx) - KHamFlux(du, d, 0, gf[2*d], dx))*idx[d];
      lap0 += (KHamFlux(p0, d, 1, gf[2*d + 1], dx) - KHamFlux(p0, d, 0, gf[2*d], dx))*idx[d];
    }
    const Real psi = ps(0, 0, 0), pz = p0(0, 0, 0), d0 = psi - pz;
    const Real r8 = 0.125*kbg(m, kKbgRs, k, j, i);
    const Real mat = 2.0*M_PI*(u0(m, IEN, k, j, i) + u0(m, IDN, k, j, i))/psi;
    const Real p2 = psi*psi, p6 = p2*p2*p2, ip7 = 1.0/(p6*psi);
    const Real pz2 = pz*pz, ip0_7 = 1.0/(pz2*pz2*pz2*pz);
    const Real al = adm.alpha(m, k, j, i), ia2 = 0.5/al;
    const Real ap6z = kbg(m, kKbgAlpha0, k, j, i)*pz*ip0_7;   // alpha0 psi0^-6
    Real gu[3][3], gd[3][3], dg[3][3][3];   // gt^ab, gt_ab, d_c gt_ab
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        gu[a][b] = kbg(m, kKbgGtu + KSym(a, b), k, j, i);
        gd[a][b] = kbg(m, kKbgGt + KSym(a, b), k, j, i);
        for (int c = 0; c < 3; ++c) dg[c][a][b] = kbg(m, kKbgDGt + 6*c + KSym(a, b), k, j, i);
      }
    }
    const Real bh[3] = {adm.beta_u(m, 0, k, j, i) - fv0, adm.beta_u(m, 1, k, j, i) - fv1,
                        adm.beta_u(m, 2, k, j, i) - fv2};
    Real b0[3], db[3][3], db0[3][3];   // d_a beta^c
    for (int c = 0; c < 3; ++c) b0[c] = beta0(m, c, k, j, i);
    for (int a = 0; a < 3; ++a) {
      for (int c = 0; c < 3; ++c) {
        db[a][c] = Dx<NG>(a, idx, adm.beta_u, m, c, k, j, i);
        db0[a][c] = Dx<NG>(a, idx, beta0, m, c, k, j, i);
      }
    }
    const Real dv = db[0][0] + db[1][1] + db[2][2], dv0 = db0[0][0] + db0[1][1] + db0[2][2];
    // v^k d_k gt_ab for beta_H and beta0
    Real vdg[3][3], vdg0[3][3];
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        Real s = 0.0, s0 = 0.0;
        for (int c = 0; c < 3; ++c) { s += bh[c]*dg[c][a][b]; s0 += b0[c]*dg[c][a][b]; }
        vdg[a][b] = s; vdg0[a][b] = s0;
      }
    }
    Real aX[3][3], aL[3][3], aB[3][3], a0[3][3];
    for (int p = 0; p < 3; ++p) {
      for (int r = p; r < 3; ++r) {
        // (Lt v)^pr; -v^k d_k gt^pr = +gt^pa gt^rb v^k d_k gt_ab
        Real lb = -2.0/3.0*gu[p][r]*dv, lb0 = -2.0/3.0*gu[p][r]*dv0, xk = 0.0;
        for (int c = 0; c < 3; ++c) {
          lb += gu[p][c]*db[c][r] + gu[r][c]*db[c][p];
          lb0 += gu[p][c]*db0[c][r] + gu[r][c]*db0[c][p];
        }
        for (int a = 0; a < 3; ++a) {
          for (int b = 0; b < 3; ++b) {
            lb += gu[p][a]*gu[r][b]*vdg[a][b];
            lb0 += gu[p][a]*gu[r][b]*vdg0[a][b];
            xk += gu[p][a]*gu[r][b]*adm.vK_dd(m, a, b, k, j, i);
          }
        }
        const Real A0 = kbg(m, kKbgAhu + KSym(p, r), k, j, i);
        a0[p][r] = a0[r][p] = A0;
        aX[p][r] = aX[r][p] = p2*xk;
        aL[p][r] = aL[r][p] = p6*lb*ia2;
        aB[p][r] = aB[r][p] = p6*(lb - (lb0 - 2.0*ap6z*A0))*ia2;
      }
    }
    // squares with gt_ij: |T|^2 = gt_pa gt_rb T^pr T^ab
    auto sq = [&](const Real (&s)[3][3], const Real (&t)[3][3]) {
      Real acc = 0.0;
      for (int p = 0; p < 3; ++p) {
        for (int r = 0; r < 3; ++r) {
          Real lo = 0.0;
          for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) lo += gd[p][a]*gd[r][b]*t[a][b];
          }
          acc += s[p][r]*lo;
        }
      }
      return acc;
    };
    Real dL[3][3], dB[3][3];
    for (int p = 0; p < 3; ++p) {
      for (int r = 0; r < 3; ++r) { dL[p][r] = aL[p][r] - aX[p][r]; dB[p][r] = aB[p][r] - aX[p][r]; }
    }
    const Real aX2 = sq(aX, aX), aL2 = sq(aL, aL), aB2 = sq(aB, aB), a02 = sq(a0, a0);
    const Real bgt = 0.125*a02*ip0_7;
    const Real lin = lap - r8*d0 + mat - bgt;
    q(m, 0, kq, jq, iq) = lin + 0.125*aX2*ip7;
    q(m, 1, kq, jq, iq) = lin + 0.125*aL2*ip7;
    q(m, 2, kq, jq, iq) = lin + 0.125*aB2*ip7;
    q(m, 3, kq, jq, iq) = mat;
    q(m, 4, kq, jq, iq) = sq(dL, dL);
    q(m, 5, kq, jq, iq) = sq(dB, dB);
    q(m, 6, kq, jq, iq) = aX2;
    q(m, 7, kq, jq, iq) = aB2;
    q(m, 8, kq, jq, iq) = lap0 - r8*pz + bgt;
    q(m, 9, kq, jq, iq) = 1.0;
  });
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn void CFC::KerrSetup(ParameterInput *pin)
//! \brief the constructor's Kerr part (after the table load and the D3/D4 radii): the
//! option checks, kbg_, the four Kerr drivers, the first refill

void CFC::KerrSetup(ParameterInput *pin) {
  // ---- options the Kerr path does not support (they assume the flat storage convention
  // or the trumpet's closed forms)
  if (!puncture_enabled_) {
    KerrFatal("needs <cfc> puncture_enabled = true (x_BH(t), M_BH and the split).");
  }
  if (rs_on_) { KerrFatal("<cfc> residual_scale is not supported."); }
  if (pin->DoesParameterExist("dyn_grmhd", "metric_terms") &&
      pin->GetString("dyn_grmhd", "metric_terms") != "cell") {
    KerrFatal("<dyn_grmhd> metric_terms must be cell (the face terms are trumpet-only).");
  }
  if (pin->DoesParameterExist("dyn_grmhd", "trace_diag_ahat") &&
      pin->GetString("dyn_grmhd", "trace_diag_ahat") != "off") {
    KerrFatal("<dyn_grmhd> trace_diag_ahat is not supported.");
  }
  if (pin->DoesParameterExist("dyn_grmhd", "killing_momentum_bg")) {
    KerrFatal("<dyn_grmhd> killing_momentum_bg is not supported.");
  }
  if (pin->DoesParameterExist("mhd", "energy_variable") &&
      pin->GetString("mhd", "energy_variable") != "valencia") {
    KerrFatal("<mhd> energy_variable must be valencia (the Killing variants read the "
              "trumpet background).");
  }
  // K-004 B3: these read the trumpet background or overwrite kill_res/kbg_ell, which
  // AddCoordTermsKerr (dyn_grmhd_kerr.cpp) fills with the Kerr residuals
  if (pin->DoesParameterExist("mhd", "killing_source_diag") &&
      pin->GetBoolean("mhd", "killing_source_diag")) {
    KerrFatal("<mhd> killing_source_diag is not supported.");
  }
  if (pin->DoesParameterExist("dyn_grmhd", "tau_source_K") &&
      pin->GetString("dyn_grmhd", "tau_source_K") != "xcfc") {
    KerrFatal("<dyn_grmhd> tau_source_K must be xcfc.");
  }
  if (pin->DoesParameterExist("dyn_grmhd", "trace_diag") &&
      pin->GetBoolean("dyn_grmhd", "trace_diag")) {
    KerrFatal("<dyn_grmhd> trace_diag is not supported.");
  }
  if (pin->DoesParameterExist("mhd", "tau_budget_every") &&
      pin->GetInteger("mhd", "tau_budget_every") > 0) {
    KerrFatal("<mhd> tau_budget_every is not supported.");
  }
  // proj/tde C-292 (merged 2026-12-04): its restart load refills the trumpet background
  if (si_rst_hist_) { KerrFatal("<cfc> solve_interval_extrap_restart is not supported."); }
  if (!pmy_pack->pmesh->three_d) { KerrFatal("needs a 3D mesh."); }
  // D4 (K-004 B4): for a > 0 the mask is the sphere r < max(r_D4, r_f) about bc_center with
  // r_D4 = 0.75 min_theta r_AH, and no lapse test (the Kerr lapse need not fall below
  // excise_lapse inside r_AH). a = 0 keeps the lapse scheme unchanged.
  if (kerr_table_->a > 0.0) {
    auto &cd = pmy_pack->pcoord->coord_data;
    if (!cd.bh_excise || cd.excision_scheme != ExcisionScheme::lapse) {
      KerrFatal("a > 0 needs <coord> excise = true and excision_scheme = lapse (D4).");
    }
    // <cfc> kerr_mask_c (K-026, RK-048; read only if present, default 0.75 = unchanged):
    // r_D4 = kerr_mask_c * r_AH,min. K-009: the mask stays inside the horizon for c < 1;
    // the 1-cell margin needs c <= 1 - h/r_AH,min (not checked here).
    Real mask_c = 0.75;
    if (pin->DoesParameterExist("cfc", "kerr_mask_c")) {
      mask_c = pin->GetReal("cfc", "kerr_mask_c");
      if (!(mask_c > 0.0 && mask_c < 1.0)) { KerrFatal("<cfc> kerr_mask_c must lie in (0, 1)."); }
    }
    cd.excision_rfloor = mask_c*kerr_r_ah_min_;
    cd.excision_lapse_off = true;
    // also into pin: a regrid rebuilds Coordinates from pin (coordinates.cpp reads these),
    // which otherwise reverted the mask to the lapse test after the first regrid (K-005)
    pin->SetBoolean("coord", "kerr_excision_lapse_off", true);
    pin->SetReal("coord", "kerr_excision_rfloor", cd.excision_rfloor);
    if (global_variable::my_rank == 0) {
      std::cout << "[kerr] D4 excision: r < max(" << cd.excision_rfloor
                << ", r_f) about the hole, lapse mask off" << std::endl;
    }
  } else if (pin->DoesParameterExist("coord", "kerr_excision_lapse_off")) {
    // a = 0 restarted from an a > 0 restart file: drop its D4 keys
    auto &cd = pmy_pack->pcoord->coord_data;
    cd.excision_rfloor = 0.0;
    cd.excision_lapse_off = false;
    pin->SetBoolean("coord", "kerr_excision_lapse_off", false);
    pin->SetReal("coord", "kerr_excision_rfloor", 0.0);
  }
  // M_BH is fixed on this path (the tables are per a, in units of M): accretion is a
  // tally only, as freeze_puncture_mass (R-155)
  if (accrete_to_puncture_ || !freeze_puncture_mass_) {
    accrete_to_puncture_ = false;
    freeze_puncture_mass_ = true;
    pin->SetBoolean("cfc", "accrete_to_puncture", false);
    pin->SetBoolean("cfc", "freeze_puncture_mass", true);
    if (global_variable::my_rank == 0) {
      std::cout << "[kerr] M_BH fixed: accretion is tally-only (freeze_puncture_mass)"
                << std::endl;
    }
  }
  kerr_log_ = pin->GetOrAddInteger("cfc", "kerr_log", 0);
  g_nf_check = pin->GetOrAddBoolean("cfc", "kerr_nonfinite_check", false);
  kerr_seed_guard_ = pin->GetOrAddBoolean("cfc", "kerr_regrid_seed_guard", false);   // K-024
  kerr_resid_prolong_ = pin->GetOrAddBoolean("cfc", "kerr_regrid_residual_prolong", false);   // K-029

  // ---- storage
  const int nmb = std::max(pmy_pack->nmb_thispack, pmy_pack->pmesh->nmb_maxperrank);
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int n1 = indcs.nx1 + 2*indcs.ng;
  const int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*indcs.ng) : 1;
  const int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*indcs.ng) : 1;
  Kokkos::realloc(kbg_, nmb, kKbgN, n3, n2, n1);
  Kokkos::realloc(kerr_da2_, nmb, 1, n3, n2, n1);
  // X and b live in u_p_x/u_p_beta channels 0-2; the eta channel stays 0
  Kokkos::deep_copy(u_p_x, 0.0);
  Kokkos::deep_copy(u_p_beta, 0.0);

  // ---- the drivers (kind defaults so a deck need not repeat them)
  kmg::CoefSource cs;
  cs.mode = 2;
  cs.tab = *kerr_table_;
  cs.m_bh = puncture_mass_;
  for (int a = 0; a < 3; ++a) { cs.xbh[a] = bg_xbh_[a]; }
  cs.blend_r1 = kerr_blend_r1_;
  cs.blend_r2 = kerr_blend_r2_;
  kmg::Manuf mf;
  kmg::VManuf vm;
  pin->GetOrAddString("cfc_kerr_psi", "kind", "psi");
  pin->GetOrAddString("cfc_kerr_chi", "kind", "chi");
  pkx_ = new MGKerrVectorDriver(pmy_pack, pin, "cfc_kerr_x", cs, vm);
  pkbeta_ = new MGKerrVectorDriver(pmy_pack, pin, "cfc_kerr_beta", cs, vm);
  pkpsi_ = new MGKerrScalarDriver(pmy_pack, pin, "cfc_kerr_psi", cs, mf);
  pkchi_ = new MGKerrScalarDriver(pmy_pack, pin, "cfc_kerr_chi", cs, mf);
  // K-005 B1: same background each stage (KerrRefill before the X solve) -> share it
  pkbeta_->coeff_donor_ = pkx_;
  pkchi_->bg_donor_ = pkpsi_;
  if (pkpsi_->kind_ != kmg::kKindPsi || pkchi_->kind_ != kmg::kKindChi) {
    KerrFatal("<cfc_kerr_psi> kind must be psi and <cfc_kerr_chi> kind chi.");
  }
  if (pkx_->src_blob_ || pkbeta_->src_blob_) {
    KerrFatal("<cfc_kerr_x/beta> ssrc = blob is a test option.");
  }
  // K-019 (RK-041): Option C, <cfc_kerr_x|beta> vec_solver = direct (default) | shibata;
  // read without adding the key, so off leaves the pin and the solves unchanged
  auto vsol = [&](const char *b) {
    const std::string v = pin->DoesParameterExist(b, "vec_solver") ?
                          pin->GetString(b, "vec_solver") : std::string("direct");
    if (v != "direct" && v != "shibata") {
      KerrFatal(std::string("<") + b + "> vec_solver must be direct or shibata.");
    }
    return v == "shibata";
  };
  const bool shx = vsol("cfc_kerr_x"), shb = vsol("cfc_kerr_beta");
  if (shx || shb) {
    kshib_com_ = new KerrShibCommon(pmy_pack, pin, shx ? "cfc_kerr_x" : "cfc_kerr_beta", cs);
    if (shx) kshib_x_ = new KerrShibataSolver(pmy_pack, pin, "cfc_kerr_x", kshib_com_, "kX");
    if (shb) {
      kshib_beta_ = new KerrShibataSolver(pmy_pack, pin, "cfc_kerr_beta", kshib_com_, "kbeta");
    }
    if (global_variable::my_rank == 0) {
      std::cout << "[kerr] K-019 Option C (vec_solver = shibata) for" << (shx ? " X" : "")
                << (shb ? " beta" : "") << "; the scalar driver's MG options from <"
                << (shx ? "cfc_kerr_x" : "cfc_kerr_beta") << ">" << std::endl;
    }
  }
  pkx_->SetLogName("kX");
  pkbeta_->SetLogName("kbeta");
  pkpsi_->SetLogName("kpsi");
  pkchi_->SetLogName("kchi");
  pkpsi_->SetMatter(u_tilde, kerr_da2_, delta_psi, indcs.ng);
  pkchi_->SetMatter(u_plus_2s, kerr_da2_, delta_psi, indcs.ng);
  if (cfc_init_use_psi5_ && global_variable::my_rank == 0) {
    std::cout << "[kerr] <cfc> init_use_psi5_source ignored: the Kerr psi equation takes "
              << "E* (u_tilde) at initialisation too" << std::endl;
  }

  KerrRefill(bg_xbh_);
}

//----------------------------------------------------------------------------------------
//! \fn void CFC::KerrRefill(const Real xbh[3])
//! \brief kbg_ about xbh (every cell of the pack, ghosts included), the flat-named
//! background arrays from it, and the drivers' hole position

void CFC::KerrRefill(const Real xbh[3]) {
  Kokkos::Timer tm;
  {
    // CFC's arrays are sized max(nmb_thispack, nmb_maxperrank); follow them after a regrid
    const int nmb = u_psi0.extent_int(0);
    if (kbg_.extent_int(0) != nmb) {
      Kokkos::realloc(kbg_, nmb, kKbgN, kbg_.extent_int(2), kbg_.extent_int(3),
                      kbg_.extent_int(4));
      Kokkos::realloc(kerr_da2_, nmb, 1, kbg_.extent_int(2), kbg_.extent_int(3),
                      kbg_.extent_int(4));
      pkpsi_->SetMatter(u_tilde, kerr_da2_, delta_psi, pmy_pack->pmesh->mb_indcs.ng);
      pkchi_->SetMatter(u_plus_2s, kerr_da2_, delta_psi, pmy_pack->pmesh->mb_indcs.ng);
    }
  }
  FillKerrBackground(pmy_pack, *kerr_table_, puncture_mass_, xbh, kerr_blend_r1_,
                     kerr_blend_r2_, kbg_);
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int n1 = indcs.nx1 + 2*indcs.ng;
  const int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*indcs.ng) : 1;
  const int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*indcs.ng) : 1;
  auto bg = kbg_;
  auto psi0 = u_psi0;
  auto ap0 = u_alpha0_psi0;
  auto b0 = beta0_u;
  auto a0 = a0_dd;
  auto a0s = a0_sq;
  auto g6 = grad_ap6_0;
  par_for("cfc_kerr_refill", DevExeSpace(), 0, pmy_pack->nmb_thispack-1, 0, n3-1, 0, n2-1,
          0, n1-1, KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const Real p = bg(m, kKbgPsi0, k, j, i);
    const Real al = bg(m, kKbgAlpha0, k, j, i);
    psi0(m, 0, k, j, i) = p;
    ap0(m, 0, k, j, i) = al*p;
    for (int a = 0; a < 3; ++a) { b0(m, a, k, j, i) = bg(m, kKbgBeta0 + a, k, j, i); }
    Real s = 0.0;
    for (int a = 0; a < 3; ++a) {
      for (int b = a; b < 3; ++b) {
        const int q = KSym(a, b);
        const Real au = bg(m, kKbgAhu + q, k, j, i);
        a0(m, a, b, k, j, i) = au;
        s += ((a == b) ? 1.0 : 2.0)*au*bg(m, kKbgAhd + q, k, j, i);
      }
    }
    a0s(m, 0, k, j, i) = s;
    const Real p2 = p*p, ip6 = 1.0/(p2*p2*p2);
    for (int a = 0; a < 3; ++a) {
      g6(m, a, k, j, i) = ip6*(bg(m, kKbgDAlpha0 + a, k, j, i)
                               - 6.0*al*bg(m, kKbgDLnPsi0 + a, k, j, i));
    }
  });
  for (int a = 0; a < 3; ++a) {
    pkx_->cs_.xbh[a] = xbh[a];
    pkbeta_->cs_.xbh[a] = xbh[a];
    pkpsi_->cs_.xbh[a] = xbh[a];
    pkchi_->cs_.xbh[a] = xbh[a];
    kbg_xbh_[a] = xbh[a];
    bg_xbh_[a] = xbh[a];
  }
  kbg_valid_ = true;
  {
    auto b = kbg_;
    NfScan("kbg (background, ghosts incl.)", pmy_pack, kKbgN, true, xbh,
           KOKKOS_LAMBDA(int m, int v, int k, int j, int i) { return b(m, v, k, j, i); });
  }
  Kokkos::fence();
  kerr_fill_sec_ += tm.seconds();
  ++kerr_fill_n_;
}

const DvceArray5D<Real> &CFC::KerrBgForSources() {
  if (!kbg_valid_ || kbg_.extent_int(0) < pmy_pack->nmb_thispack) { KerrRefill(bg_xbh_); }
  return kbg_;
}

//----------------------------------------------------------------------------------------
//! \fn void CFC::KerrVectorSourceX()
//! \brief eq:cX's right-hand side 8 pi gt^ij S*_j into p_src (interior; the eta channel
//! 0), and U~ = E*, u_raw, S*_i as the flat step 1 builds them (cons is densitized by
//! sqrt(det g) = psi^6, det gt = 1)

void CFC::KerrVectorSourceX() {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int mg = mg_nghost_;
  auto &adm = pmy_pack->padm->adm;
  auto &cons = pmy_pack->pmhd->u0;
  auto ut = u_tilde;
  auto ur = u_raw;
  auto sd = s_tilde_d;
  auto ps = u_p_src;
  auto bg = kbg_;
  par_for("cfc_kerr_vecX_src", DevExeSpace(), 0, pmy_pack->nmb_thispack-1, ks, ke, js, je,
          is, ie, KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const int mk = k - ks + mg, mj = j - js + mg, mi = i - is + mg;
    ut(m, 0, k, j, i) = cons(m, IEN, k, j, i) + cons(m, IDN, k, j, i);
    const Real detg = adm::SpatialDet(adm.g_dd(m, 0, 0, k, j, i), adm.g_dd(m, 0, 1, k, j, i),
                                      adm.g_dd(m, 0, 2, k, j, i), adm.g_dd(m, 1, 1, k, j, i),
                                      adm.g_dd(m, 1, 2, k, j, i), adm.g_dd(m, 2, 2, k, j, i));
    ur(m, 0, k, j, i) = ut(m, 0, k, j, i)/Kokkos::sqrt(detg);
    Real s[3];
    for (int a = 0; a < 3; ++a) {
      s[a] = cons(m, IM1 + a, k, j, i);
      sd(m, a, k, j, i) = s[a];
    }
    for (int a = 0; a < 3; ++a) {
      Real v = 0.0;
      for (int b = 0; b < 3; ++b) { v += bg(m, kKbgGtu + KSym(a, b), k, j, i)*s[b]; }
      ps(m, a, mk, mj, mi) = 8.0*M_PI*v;
    }
    ps(m, 3, mk, mj, mi) = 0.0;
  });
}

//! eq:cbeta's pointwise part 16 pi alpha psi^-6 gt^ij S*_j into p_src (interior); the
//! cross terms follow in BuildShiftSource (AssembleVectorSource)
void CFC::KerrShiftPointSource() {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int mg = mg_nghost_;
  auto dps = delta_psi;
  auto dap = delta_alpha_psi;
  auto psi0 = u_psi0;
  auto ap0 = u_alpha0_psi0;
  auto sd = s_tilde_d;
  auto ps = u_p_src;
  auto bg = kbg_;
  par_for("cfc_kerr_shift_src", DevExeSpace(), 0, pmy_pack->nmb_thispack-1, ks, ke, js, je,
          is, ie, KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const int mk = k - ks + mg, mj = j - js + mg, mi = i - is + mg;
    const Real psi = dps(m, 0, k, j, i) + psi0(m, 0, k, j, i);
    const Real p2 = psi*psi, p7 = p2*p2*p2*psi;
    const Real ap6 = (dap(m, 0, k, j, i) + ap0(m, 0, k, j, i))/p7;
    for (int a = 0; a < 3; ++a) {
      Real v = 0.0;
      for (int b = 0; b < 3; ++b) { v += bg(m, kKbgGtu + KSym(a, b), k, j, i)*sd(m, b, k, j, i); }
      ps(m, a, mk, mj, mi) = 16.0*M_PI*ap6*v;
    }
  });
}

//----------------------------------------------------------------------------------------
//! \fn void CFC::KerrSolveX(Driver *pdriver, int stage)

void CFC::KerrSolveX(Driver *pdriver, int stage) {
  ComputeVectorCentroidX();
  for (int a = 0; a < 3; ++a) { pkx_->mpo_[a] = r_com_X_[a]; }
  AssembleVectorSource(/*for_shift=*/false);
  if (kshib_x_ != nullptr) {
    // K-019: Option C solves DL V = s with s^i = u_p_src (kerr_shibata.hpp)
    MGScopedTimer pt(MultigridDriver::phase_on, MultigridDriver::phase_solve_sec);
    kshib_x_->Solve(pdriver, stage, pkx_->cs_, u_p_src, mg_nghost_, u_p_x);
  } else {
    {
      auto q = u_p_src;
      NfScan("X source u_p_src", pmy_pack, 3, false, kbg_xbh_,
             KOKKOS_LAMBDA(int m, int v, int k, int j, int i) { return q(m, v, k, j, i); });
    }
    pkx_->LoadSource(u_p_src, mg_nghost_, -1.0);   // the driver solves -DL V = s
    {
      MGScopedTimer pt(MultigridDriver::phase_on, MultigridDriver::phase_solve_sec);
      pkx_->Solve(pdriver, stage);
    }
    pkx_->RetrieveSolution(u_p_x);
    if (g_nf_check && (pkx_->bad_dinv_[0] + pkx_->bad_dinv_[1] + pkx_->bad_dinv_[2] > 0)) {
      std::printf("KERR NF X bad_dinv blocks/root/octets = %ld/%ld/%ld rank= %d\n",
                  pkx_->bad_dinv_[0], pkx_->bad_dinv_[1], pkx_->bad_dinv_[2],
                  global_variable::my_rank);
    }
    auto q = u_p_x;
    NfScan("X solution u_p_x", pmy_pack, 3, false, kbg_xbh_,
           KOKKOS_LAMBDA(int m, int v, int k, int j, int i) { return q(m, v, k, j, i); });
  }
  if (kerr_log_ > 0 && global_variable::my_rank == 0 && stage <= 1 &&
      pmy_pack->pmesh->ncycle % kerr_log_ == 0) {
    std::printf("KERR FILL cycle= %d n= %ld total_s= %.4e per_fill_ms= %.4f "
                "vcoef fill/reuse/copy X= %ld/%ld/%ld beta= %ld/%ld/%ld sbg fill/copy psi= %ld/%ld "
                "chi= %ld/%ld\n",
                pmy_pack->pmesh->ncycle, kerr_fill_n_, kerr_fill_sec_,
                1.0e3*kerr_fill_sec_/static_cast<double>(std::max(kerr_fill_n_, 1L)),
                pkx_->coeff_fills_, pkx_->coeff_reuses_, pkx_->coeff_copies_,
                pkbeta_->coeff_fills_, pkbeta_->coeff_reuses_, pkbeta_->coeff_copies_,
                pkpsi_->bg_fills_, pkpsi_->bg_copies_, pkchi_->bg_fills_,
                pkchi_->bg_copies_);
    if (pkx_->cache_check_ || pkchi_->cache_check_) {
      std::printf("KERR CACHECHECK cycle= %d X= %ld/%ld beta= %ld/%ld chi= %ld/%ld "
                  "(checks/diffs, rank 0)\n", pmy_pack->pmesh->ncycle, pkx_->check_n_,
                  pkx_->check_diff_, pkbeta_->check_n_, pkbeta_->check_diff_,
                  pkchi_->check_n_, pkchi_->check_diff_);
    }
    // K-007 M2: cumulative, rank 0; mg_timers_ (vc, def) accumulate only with mg_verbose > 0
    auto prt = [&](const char *nm, const kmg::SolveTimers &s, const MGTimers &t) {
      using ST = kmg::SolveTimers;
      std::printf("KERR SOLVE cycle= %d drv= %s calls= %ld passes= %ld amr= %.4e bg= %.4e "
                  "matter= %.4e xfer= %.4e oct= %.4e setup= %.4e mom= %.4e zero= %.4e "
                  "smg= %.4e vc= %.4e def= %.4e nsmg= %d nvc= %d\n",
                  pmy_pack->pmesh->ncycle, nm, s.calls, s.passes, s.sec[ST::kAMR],
                  s.sec[ST::kBg], s.sec[ST::kMatter], s.sec[ST::kXfer], s.sec[ST::kOct],
                  s.sec[ST::kSetup], s.sec[ST::kMoments], s.sec[ST::kZero],
                  s.sec[ST::kSolveMG], t.vcycle_sec, t.defect_sec, t.solve_count,
                  t.vcycle_count);
    };
    if (pkx_->solve_timers_) prt("X", pkx_->st_, pkx_->mg_timers_);
    if (pkbeta_->solve_timers_) prt("beta", pkbeta_->st_, pkbeta_->mg_timers_);
    if (pkpsi_->solve_timers_) prt("psi", pkpsi_->st_, pkpsi_->mg_timers_);
    if (pkchi_->solve_timers_) prt("chi", pkchi_->st_, pkchi_->mg_timers_);
  }
}

void CFC::KerrComputeAhat() {
  switch (pmy_pack->pmesh->mb_indcs.ng) {
    case 2: KerrAhatImpl<2>(pmy_pack, kbg_, u_p_x, a_dd, a_sq, kerr_da2_); break;
    case 3: KerrAhatImpl<3>(pmy_pack, kbg_, u_p_x, a_dd, a_sq, kerr_da2_); break;
    case 4: KerrAhatImpl<4>(pmy_pack, kbg_, u_p_x, a_dd, a_sq, kerr_da2_); break;
    default: KerrFatal("needs nghost 2, 3 or 4.");
  }
}

//! K-034: tde_ham's Kerr form into q (see cfc.hpp); kbg_ as the metric was assembled with
void CFC::KerrHamCells(DvceArray5D<Real> &q) {
  // read-only: never refill here (KerrBgForSources would); an invalid kbg_ gives no cells
  if (!kbg_valid_ || kbg_.extent_int(0) < pmy_pack->nmb_thispack) {
    Kokkos::deep_copy(q, 0.0);
    if (global_variable::my_rank == 0) {
      std::cout << "### WARNING tde_ham (Kerr): background not valid at t = "
                << pmy_pack->pmesh->time << "; row is empty" << std::endl;
    }
    return;
  }
  const DvceArray5D<Real> &bg = kbg_;
  const kmg::CoefSource cs = pkpsi_->cs_;   // xbh = kbg_xbh_ (KerrRefill)
  const Real *fv = pmy_pack->padm->frame_vel_u;
  switch (pmy_pack->pmesh->mb_indcs.ng) {
    case 2: KerrHamImpl<2>(pmy_pack, bg, cs, beta0_u, fv, q); break;
    case 3: KerrHamImpl<3>(pmy_pack, bg, cs, beta0_u, fv, q); break;
    case 4: KerrHamImpl<4>(pmy_pack, bg, cs, beta0_u, fv, q); break;
    default: KerrFatal("needs nghost 2, 3 or 4.");
  }
}

//----------------------------------------------------------------------------------------
//! \fn void CFC::KerrSolvePsi(Driver *pdriver, int stage)
//! \brief eq:cpsi. The first call (and the first after a regrid, psi_seeded_ = false)
//! seeds delta psi = det(g)^(1/12) - psi0 from adm (= psi - psi0 for g = psi^4 gt); a
//! restart's first call loads the restored delta_psi into the driver (kerr_psi_warm_).

void CFC::KerrSolvePsi(Driver *pdriver, int stage) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  if (!psi_seeded_) {
    psi_seeded_ = true;
    kerr_psi_warm_ = false;
    const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
    const int ks = indcs.ks, ke = indcs.ke;
    auto &adm = pmy_pack->padm->adm;
    auto dps = delta_psi;
    auto psi0 = u_psi0;
    // fresh start: the pgen's psi_* - 1 on top of psi0 (differencing against psi0 seeds
    // delta psi ~ 1 - psi0 ~ -4 at the hole, which the psi^-7 FAS cannot recover, k004d)
    const bool pg = kerr_pgen_psi_;
    // K-024 (a3): <cfc> kerr_regrid_seed_guard; det(g) of the prolongated ADM metric can be
    // negative next to the hole after a regrid (K-024d: psi4 = -4.1 at r = 0.1, dx 1/32)
    const bool sg = kerr_seed_guard_;
    par_for("cfc_kerr_seed_psi", DevExeSpace(), 0, pmy_pack->nmb_thispack-1, ks, ke, js, je,
            is, ie, KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      const Real detg = adm::SpatialDet(adm.g_dd(m, 0, 0, k, j, i),
                                        adm.g_dd(m, 0, 1, k, j, i),
                                        adm.g_dd(m, 0, 2, k, j, i),
                                        adm.g_dd(m, 1, 1, k, j, i),
                                        adm.g_dd(m, 1, 2, k, j, i),
                                        adm.g_dd(m, 2, 2, k, j, i));
      dps(m, 0, k, j, i) = Kokkos::pow(detg, 1.0/12.0)
                           - (pg ? 1.0 : psi0(m, 0, k, j, i));
      if (sg && kmg::NonFinite(dps(m, 0, k, j, i))) { dps(m, 0, k, j, i) = 0.0; }
    });
    kerr_pgen_psi_ = false;
  }
  if (!kerr_psi_warm_) {
    pkpsi_->SeedInitialGuess(delta_psi, indcs.ng);
    kerr_psi_warm_ = true;
  }
  if (g_nf_check) {
    auto ut = u_tilde;
    auto da = kerr_da2_;
    auto dp = delta_psi;
    NfScan("psi source u_tilde", pmy_pack, 1, false, kbg_xbh_,
           KOKKOS_LAMBDA(int m, int v, int k, int j, int i) { return ut(m, v, k, j, i); });
    NfScan("psi source kerr_da2", pmy_pack, 1, false, kbg_xbh_,
           KOKKOS_LAMBDA(int m, int v, int k, int j, int i) { return da(m, v, k, j, i); });
    NfScan("psi guess delta_psi", pmy_pack, 1, false, kbg_xbh_,
           KOKKOS_LAMBDA(int m, int v, int k, int j, int i) { return dp(m, v, k, j, i); });
  }
  {
    MGScopedTimer pt(MultigridDriver::phase_on, MultigridDriver::phase_solve_sec);
    pkpsi_->Solve(pdriver, stage);
  }
  pkpsi_->RetrieveSolution(delta_psi);
  {
    auto dp = delta_psi;
    NfScan("psi solution delta_psi", pmy_pack, 1, false, kbg_xbh_,
           KOKKOS_LAMBDA(int m, int v, int k, int j, int i) { return dp(m, v, k, j, i); });
  }
  ApplyPsiFloor();
  KerrAssemblePsiMetric(false);
}

//! eq:cchi; seeded like the flat SolveLapse: chi = alpha (adm) x this stage's psi
void CFC::KerrSolveLapse(Driver *pdriver, int stage) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int nmb = pmy_pack->nmb_thispack;
  const int n1 = u_tilde.extent_int(4), n2 = u_tilde.extent_int(3);
  const int n3 = u_tilde.extent_int(2);
  auto ut = u_tilde;
  auto st = s_tilde;
  auto u2 = u_plus_2s;
  par_for("cfc_kerr_u_plus_2s", DevExeSpace(), 0, nmb-1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    u2(m, 0, k, j, i) = ut(m, 0, k, j, i) + 2.0*st(m, 0, k, j, i);
  });
  if (!alpha_psi_seeded_) {
    alpha_psi_seeded_ = true;
    kerr_chi_warm_ = false;
    const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
    const int ks = indcs.ks, ke = indcs.ke;
    auto &adm = pmy_pack->padm->adm;
    auto dps = delta_psi;
    auto dap = delta_alpha_psi;
    auto psi0 = u_psi0;
    auto ap0 = u_alpha0_psi0;
    // fresh start: alpha = alpha0 x the pgen's alpha_* (adm.alpha ~ 1 at the hole)
    const bool pg = kerr_pgen_chi_;
    par_for("cfc_kerr_seed_chi", DevExeSpace(), 0, nmb-1, ks, ke, js, je, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      const Real p0 = psi0(m, 0, k, j, i);
      const Real al = pg ? adm.alpha(m, k, j, i)*ap0(m, 0, k, j, i)/p0 : adm.alpha(m, k, j, i);
      dap(m, 0, k, j, i) = al*(dps(m, 0, k, j, i) + p0) - ap0(m, 0, k, j, i);
    });
    kerr_pgen_chi_ = false;
  }
  if (!kerr_chi_warm_) {
    pkchi_->SeedInitialGuess(delta_alpha_psi, indcs.ng);
    kerr_chi_warm_ = true;
  }
  if (g_nf_check) {
    auto q = u_plus_2s;
    auto da = delta_alpha_psi;
    NfScan("chi source u_plus_2s", pmy_pack, 1, false, kbg_xbh_,
           KOKKOS_LAMBDA(int m, int v, int k, int j, int i) { return q(m, v, k, j, i); });
    NfScan("chi guess delta_alpha_psi", pmy_pack, 1, false, kbg_xbh_,
           KOKKOS_LAMBDA(int m, int v, int k, int j, int i) { return da(m, v, k, j, i); });
  }
  {
    MGScopedTimer pt(MultigridDriver::phase_on, MultigridDriver::phase_solve_sec);
    pkchi_->Solve(pdriver, stage);
  }
  pkchi_->RetrieveSolution(delta_alpha_psi);
  {
    auto da = delta_alpha_psi;
    NfScan("chi solution delta_alpha_psi", pmy_pack, 1, false, kbg_xbh_,
           KOKKOS_LAMBDA(int m, int v, int k, int j, int i) { return da(m, v, k, j, i); });
  }
  ApplyAlphaFloor();
}

//! eq:cbeta (AssembleVectorSource(true) branches to KerrShiftPointSource, then the shared
//! BuildShiftSource cross terms and r_com_beta_)
void CFC::KerrSolveShift(Driver *pdriver, int stage) {
  AssembleVectorSource(/*for_shift=*/true);
  for (int a = 0; a < 3; ++a) { pkbeta_->mpo_[a] = r_com_beta_[a]; }
  if (kshib_beta_ != nullptr) {
    MGScopedTimer pt(MultigridDriver::phase_on, MultigridDriver::phase_solve_sec);
    kshib_beta_->Solve(pdriver, stage, pkbeta_->cs_, u_p_src, mg_nghost_, u_p_beta);
  } else {
    {
      auto q = u_p_src;
      NfScan("beta source u_p_src", pmy_pack, 3, false, kbg_xbh_,
             KOKKOS_LAMBDA(int m, int v, int k, int j, int i) { return q(m, v, k, j, i); });
    }
    pkbeta_->LoadSource(u_p_src, mg_nghost_, -1.0);
    {
      MGScopedTimer pt(MultigridDriver::phase_on, MultigridDriver::phase_solve_sec);
      pkbeta_->Solve(pdriver, stage);
    }
    pkbeta_->RetrieveSolution(u_p_beta);
    auto q = u_p_beta;
    NfScan("beta solution u_p_beta", pmy_pack, 3, false, kbg_xbh_,
           KOKKOS_LAMBDA(int m, int v, int k, int j, int i) { return q(m, v, k, j, i); });
  }
  if (mg_log_vcycles_) LogVcycles(stage);
}

//! beta_u = b (u_p_beta ch. 0-2, exchanged), every cell
void CFC::KerrReconstructShift() {
  auto ub = u_p_beta;
  auto bu = beta_u;
  const int n1 = ub.extent_int(4), n2 = ub.extent_int(3), n3 = ub.extent_int(2);
  par_for("cfc_kerr_reconstruct_shift", DevExeSpace(), 0, pmy_pack->nmb_thispack-1, 0, n3-1,
          0, n2-1, 0, n1-1, KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    for (int a = 0; a < 3; ++a) { bu(m, a, k, j, i) = ub(m, a, k, j, i); }
  });
}

//! psi4 = psi^4 and g_ij = psi^4 gt_ij (gt from kbg_, ghost-inclusive)
void CFC::KerrAssemblePsiMetric(bool with_ghosts) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int gi = with_ghosts ? indcs.ng : 0;
  const int gj = (with_ghosts && indcs.nx2 > 1) ? indcs.ng : 0;
  const int gk = (with_ghosts && indcs.nx3 > 1) ? indcs.ng : 0;
  const int is = indcs.is - gi, ie = indcs.ie + gi;
  const int js = indcs.js - gj, je = indcs.je + gj;
  const int ks = indcs.ks - gk, ke = indcs.ke + gk;
  auto &adm = pmy_pack->padm->adm;
  auto dps = delta_psi;
  auto psi0 = u_psi0;
  auto bg = kbg_;
  par_for("cfc_kerr_assemble_metric", DevExeSpace(), 0, pmy_pack->nmb_thispack-1, ks, ke,
          js, je, is, ie, KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const Real psi = dps(m, 0, k, j, i) + psi0(m, 0, k, j, i);
    const Real p4 = psi*psi*psi*psi;
    adm.psi4(m, k, j, i) = p4;
    for (int a = 0; a < 3; ++a) {
      for (int b = a; b < 3; ++b) {
        adm.g_dd(m, a, b, k, j, i) = p4*bg(m, kKbgGt + KSym(a, b), k, j, i);
      }
    }
  });
  if (g_nf_check) {
    auto p4 = adm.psi4;
    NfScan("psi4 (assembled)", pmy_pack, 1, with_ghosts, kbg_xbh_,
           KOKKOS_LAMBDA(int m, int v, int k, int j, int i) { return p4(m, k, j, i); });
  }
}

//! K_ij = psi^-2 gt_ia gt_jb Ahat^ab, alpha = chi/psi (alpha_floor), beta' = beta0 + b +
//! xidot; interior cells, as AssembleLapseShiftK
void CFC::KerrAssembleADM(Real time) {
  Real xd[3] = {0.0, 0.0, 0.0};
  if (frame_enabled_) { FrameVel(time, xd); }
  const Real x0 = xd[0], x1 = xd[1], x2 = xd[2];
  const Real afl = alpha_floor_;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  auto &adm = pmy_pack->padm->adm;
  auto dps = delta_psi;
  auto dap = delta_alpha_psi;
  auto psi0 = u_psi0;
  auto ap0 = u_alpha0_psi0;
  auto ad = a_dd;
  auto bu = beta_u;
  auto b0 = beta0_u;
  auto bg = kbg_;
  par_for("cfc_kerr_assemble_adm", DevExeSpace(), 0, pmy_pack->nmb_thispack-1, ks, ke, js,
          je, is, ie, KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const Real psi = dps(m, 0, k, j, i) + psi0(m, 0, k, j, i);
    const Real ip2 = 1.0/(psi*psi);
    Real gd[3][3], ah[3][3];
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        gd[a][b] = bg(m, kKbgGt + KSym(a, b), k, j, i);
        ah[a][b] = ad(m, a, b, k, j, i);
      }
    }
    for (int p = 0; p < 3; ++p) {
      for (int q = p; q < 3; ++q) {
        Real lo = 0.0;
        for (int a = 0; a < 3; ++a) {
          for (int b = 0; b < 3; ++b) { lo += gd[p][a]*gd[q][b]*ah[a][b]; }
        }
        adm.vK_dd(m, p, q, k, j, i) = lo*ip2;
      }
    }
    const Real al = (dap(m, 0, k, j, i) + ap0(m, 0, k, j, i))/psi;
    adm.alpha(m, k, j, i) = (al < afl) ? afl : al;
    adm.beta_u(m, 0, k, j, i) = bu(m, 0, k, j, i) + b0(m, 0, k, j, i) + x0;
    adm.beta_u(m, 1, k, j, i) = bu(m, 1, k, j, i) + b0(m, 1, k, j, i) + x1;
    adm.beta_u(m, 2, k, j, i) = bu(m, 2, k, j, i) + b0(m, 2, k, j, i) + x2;
  });
  for (int a = 0; a < 3; ++a) { pmy_pack->padm->frame_vel_u[a] = xd[a]; }
  frame_assembled_ = true;
  KerrLogCorrections();
}

//----------------------------------------------------------------------------------------
//! \fn void CFC::KerrRegridResidual(bool pre)
//! \brief K-029 (RK-052): residual-based ADM transfer across a regrid; see cfc.hpp. Every
//! cell of every MeshBlock of this pack, ghosts included (the refinement prolongates from
//! the parent's ghosts too). A cell with a non-finite or non-positive psi4 before the regrid
//! carries zero residuals (the background). After the regrid psi = psi0 + dpsi is used as
//! is unless it is not positive, where psi0 is used (counted, printed).

void CFC::KerrRegridResidual(Driver *pdriver, bool pre) {
  if (!(kerr_background_ && kerr_resid_prolong_)) return;
  if (!pre && !kerr_resid_pending_) return;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int n1 = indcs.nx1 + 2*indcs.ng;
  const int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*indcs.ng) : 1;
  const int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*indcs.ng) : 1;
  const int nmb = pmy_pack->nmb_thispack;
  if (pre) {
    if (!kbg_valid_ || kbg_.extent_int(0) < nmb) { KerrRefill(bg_xbh_); }
  } else {
    Real xbh[3];
    BHPosition(pmy_pack->pmesh->time, xbh);
    KerrRefill(xbh);
  }
  auto &adm = pmy_pack->padm->adm;
  auto bg = kbg_;
  const Real afl = alpha_floor_;
  long nbad = 0;
  if (pre) {
    const int ks = indcs.ks, js = indcs.js, is = indcs.is;
    Kokkos::parallel_reduce("cfc_kerr_regrid_resid_pre",
      Kokkos::MDRangePolicy<DevExeSpace, Kokkos::Rank<4>>({0, ks, js, is},
                                       {nmb, indcs.ke + 1, indcs.je + 1, indcs.ie + 1}),
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, long &nb) {
      const Real p0 = bg(m, kKbgPsi0, k, j, i);
      const Real q = adm.psi4(m, k, j, i);
      const bool ok = (q > 0.0) && !kmg::NonFinite(q);
      const Real psi = ok ? Kokkos::pow(q, 0.25) : p0;
      if (!ok) nb += 1;
      adm.psi4(m, k, j, i) = psi - p0;
      const Real chi = ok ? adm.alpha(m, k, j, i)*psi : bg(m, kKbgAlpha0, k, j, i)*p0;
      adm.alpha(m, k, j, i) = chi - bg(m, kKbgAlpha0, k, j, i)*p0;
      for (int a = 0; a < 3; ++a) { adm.beta_u(m, a, k, j, i) -= bg(m, kKbgBeta0 + a, k, j, i); }
      for (int a = 0; a < 3; ++a) {
        for (int b = a; b < 3; ++b) {
          const int s = KSym(a, b);
          adm.g_dd(m, a, b, k, j, i) = ok ? adm.g_dd(m, a, b, k, j, i)/q - bg(m, kKbgGt + s, k, j, i)
                                          : 0.0;
          adm.vK_dd(m, a, b, k, j, i) -= bg(m, kKbgK0 + s, k, j, i);
        }
      }
    }, Kokkos::Sum<long>(nbad));
    // the ghosts from the residuals (K-029 fix after G3): the same exchange as
    // ReinitializeMetricForAMR's first step, on residual data
    pbval_adm->InitRecv(adm::ADM::nadm);
    RestADMTask(pdriver, 0);  SendADMTask(pdriver, 0);
    while (RecvADMTask(pdriver, 0) != TaskStatus::complete) {}
    ProlongADMTask(pdriver, 0);
    BCSADMTask(pdriver, 0);
    pbval_adm->ClearSend();
    pbval_adm->ClearRecv();
    kerr_resid_pending_ = true;
  } else {
    Kokkos::parallel_reduce("cfc_kerr_regrid_resid_post",
      Kokkos::MDRangePolicy<DevExeSpace, Kokkos::Rank<4>>({0, 0, 0, 0}, {nmb, n3, n2, n1}),
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, long &nb) {
      const Real p0 = bg(m, kKbgPsi0, k, j, i);
      Real psi = p0 + adm.psi4(m, k, j, i);
      if (!(psi > 0.0)) { psi = p0; nb += 1; }
      const Real p2 = psi*psi, p4 = p2*p2;
      adm.psi4(m, k, j, i) = p4;
      const Real al = (bg(m, kKbgAlpha0, k, j, i)*p0 + adm.alpha(m, k, j, i))/psi;
      adm.alpha(m, k, j, i) = (al < afl) ? afl : al;
      for (int a = 0; a < 3; ++a) { adm.beta_u(m, a, k, j, i) += bg(m, kKbgBeta0 + a, k, j, i); }
      for (int a = 0; a < 3; ++a) {
        for (int b = a; b < 3; ++b) {
          const int s = KSym(a, b);
          adm.g_dd(m, a, b, k, j, i) = p4*(bg(m, kKbgGt + s, k, j, i) + adm.g_dd(m, a, b, k, j, i));
          adm.vK_dd(m, a, b, k, j, i) += bg(m, kKbgK0 + s, k, j, i);
        }
      }
    }, Kokkos::Sum<long>(nbad));
    kerr_resid_pending_ = false;
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &nbad, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
  if (global_variable::my_rank == 0) {
    std::printf("KERR REGRID_RESID %s cycle= %d time= %.10e cells_bg= %ld\n", pre ? "pre" : "post",
                pmy_pack->pmesh->ncycle, pmy_pack->pmesh->time, nbad);
  }
}

//! <cfc> kerr_log = n: once per n-th cycle, max over interior cells of the corrections
//! |delta psi/psi0|, |delta chi/chi0| and |beta_res| (V2: zero to round-off without a star)
void CFC::KerrLogCorrections() {
  const int nc = pmy_pack->pmesh->ncycle;
  if (kerr_log_ <= 0 || nc % kerr_log_ != 0 || nc == kerr_corr_cycle_) return;
  kerr_corr_cycle_ = nc;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nmb = pmy_pack->nmb_thispack;
  auto dps = delta_psi;
  auto dap = delta_alpha_psi;
  auto psi0 = u_psi0;
  auto ap0 = u_alpha0_psi0;
  auto bu = beta_u;
  Real mx[3] = {0.0, 0.0, 0.0};
  Kokkos::parallel_reduce("cfc_kerr_corr",
    Kokkos::MDRangePolicy<DevExeSpace, Kokkos::Rank<4>>({0, ks, js, is},
                                       {nmb, indcs.ke + 1, indcs.je + 1, indcs.ie + 1}),
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, Real &a, Real &b,
                  Real &c) {
      a = Kokkos::fmax(a, Kokkos::fabs(dps(m, 0, k, j, i)/psi0(m, 0, k, j, i)));
      b = Kokkos::fmax(b, Kokkos::fabs(dap(m, 0, k, j, i)/ap0(m, 0, k, j, i)));
      const Real b2 = bu(m, 0, k, j, i)*bu(m, 0, k, j, i) + bu(m, 1, k, j, i)*bu(m, 1, k, j, i)
                    + bu(m, 2, k, j, i)*bu(m, 2, k, j, i);
      c = Kokkos::fmax(c, Kokkos::sqrt(b2));
    }, Kokkos::Max<Real>(mx[0]), Kokkos::Max<Real>(mx[1]), Kokkos::Max<Real>(mx[2]));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, mx, 3, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  if (global_variable::my_rank == 0) {
    std::printf("KERR CORR cycle= %d time= %.10e max|dpsi/psi0|= %.6e max|dchi/chi0|= %.6e "
                "max|beta_res|= %.6e\n", nc, pmy_pack->pmesh->time, mx[0], mx[1], mx[2]);
  }
}

//! FillEmbedADM's Kerr form: psi = psi0, g = psi0^4 gt, alpha = alpha0, beta = beta0 +
//! xidot, K = K0 (kbg_ refilled first: the blocks are new)
void CFC::KerrFillEmbedADM(const DvceArray1D<int> &newmb, Real time) {
  Real xbh[3];
  BHPosition(time, xbh);
  KerrRefill(xbh);
  Real xd[3] = {0.0, 0.0, 0.0};
  if (frame_enabled_) { FrameVel(time, xd); }
  const Real x0 = xd[0], x1 = xd[1], x2 = xd[2];
  const Real afl = alpha_floor_;
  auto &adm = pmy_pack->padm->adm;
  auto bg = kbg_;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int n1 = indcs.nx1 + 2*indcs.ng;
  const int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*indcs.ng) : 1;
  const int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*indcs.ng) : 1;
  par_for("cfc_kerr_embed_adm", DevExeSpace(), 0, pmy_pack->nmb_thispack-1, 0, n3-1, 0,
          n2-1, 0, n1-1, KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    if (newmb(m) == 0) return;
    const Real p = bg(m, kKbgPsi0, k, j, i);
    const Real p4 = p*p*p*p;
    adm.psi4(m, k, j, i) = p4;
    for (int a = 0; a < 3; ++a) {
      for (int b = a; b < 3; ++b) {
        const int q = KSym(a, b);
        adm.g_dd(m, a, b, k, j, i) = p4*bg(m, kKbgGt + q, k, j, i);
        adm.vK_dd(m, a, b, k, j, i) = bg(m, kKbgK0 + q, k, j, i);
      }
    }
    const Real al = bg(m, kKbgAlpha0, k, j, i);
    adm.alpha(m, k, j, i) = (al < afl) ? afl : al;
    adm.beta_u(m, 0, k, j, i) = bg(m, kKbgBeta0 + 0, k, j, i) + x0;
    adm.beta_u(m, 1, k, j, i) = bg(m, kKbgBeta0 + 1, k, j, i) + x1;
    adm.beta_u(m, 2, k, j, i) = bg(m, kKbgBeta0 + 2, k, j, i) + x2;
  });
  for (int a = 0; a < 3; ++a) { pmy_pack->padm->frame_vel_u[a] = xd[a]; }
}

}  // namespace cfc
