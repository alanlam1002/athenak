//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file resistive_qcheck.cpp
//! \brief S3-Q local charge balance and the GR2a(iii) integrated charge budget
//!        (07 v2.21/v2.22 §4.1 "Step 3 gate", DECISIONS 28). Diagnostic only:
//!        <mhd> resistive_qcheck = none (default) | budget | full. It reads the state and
//!        writes its own arrays and files; the evolved state is unchanged.
//!
//! Face currents (densitised, in E~ units, so that an update reads E~ -= dt * w * J):
//!  * J^conv_p (PR stage p = e+1): qflx as applied by CTE in explicit stage e;
//!  * J^ohm_s (PR stage s): the normal component of
//!      sqrt(gamma) (sigma alpha)_side [W E + u x B - (E.u) v]_side,
//!    averaged over the two sides, at the one-sided solutions E^L, E^R of the face solve
//!    (same face metric, B, R and per-side sigma alpha dt as the solve), evaluated before
//!    the face is written; never from impl_src_e or the face increment.
//! With the published Pareschi & Russo (2005) tableaux (imex2 = Table III, imex3 =
//! Table VI), the state after PR stage p is E~^(p) = E~^n + dt sum_j [at_pj (curl h -
//! J^conv)_j - a_pj J^ohm_j], and the step end uses bt_j, b_j. For every active,
//! non-excised cell that had no face written by a boundary operation in this step:
//!   dQ = D(E~^(p)) - D(E~^n),  Pc = -dt D(sum at J^conv),  Po = -dt D(sum a J^ohm),
//!   S = sum_faces (|E~^n| + |E~^(p)|)/dx,  r = |dQ - Pc - Po|/S,
//!   controls C-a = |dQ - Pc + Po|/S (J^ohm sign flipped), C-b = |dQ - 2Pc - Po|/S.
//! Also reported (r', C-a', C-b'): the same with the term-magnitude scale
//!   S' = S + dt D|.|(sum |at| |J^conv| + |a| J^ohm_abs), D|.| = sum_faces |.|/dx,
//!   J^ohm_abs = sqrt(gamma) (sigma alpha) [|W E^d| + (|u_a B_b| + |u_b B_a|)/sqrt(gamma)
//!     + sum_i |u_i E^i| |u^d|/W] (side average; magnitudes before cancellation), which
//!   bounds the round-off of a current that cancels (E ~ -v x B, u || B, sigma dt >> 1).
//! The weighted sums are restricted fine -> coarse exactly as E~ (SMR sync), so a coarse
//! cell uses the area sum of the fine faces' currents.

#include <cinttypes>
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
#include "driver/driver.hpp"
#include "bvals/bvals.hpp"
#include "coordinates/adm.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "dyn_grmhd/resistive/resistive_dyngr.hpp"
#include "dyn_grmhd/resistive/resistive_mesh_util.hpp"
#include "dyn_grmhd/resistive/resistive_em.hpp"
#include "dyn_grmhd/resistive/resistive_implicit.hpp"

namespace resistive {

namespace {
void QFatal(const int line, const std::string &msg) {
  std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << line << std::endl
            << msg << std::endl;
  std::exit(EXIT_FAILURE);
}

DvceFaceFld4D<Real> FaceLike(const std::string &name, int nmb, int n3, int n2, int n1) {
  return DvceFaceFld4D<Real>(name, nmb, n3, n2, n1);
}

void ZeroFace(const DvceFaceFld4D<Real> &f) {
  Kokkos::deep_copy(f.x1f, 0.0);
  Kokkos::deep_copy(f.x2f, 0.0);
  Kokkos::deep_copy(f.x3f, 0.0);
}

void CopyFace(const DvceFaceFld4D<Real> &dst, const DvceFaceFld4D<Real> &src) {
  Kokkos::deep_copy(dst.x1f, src.x1f);
  Kokkos::deep_copy(dst.x2f, src.x2f);
  Kokkos::deep_copy(dst.x3f, src.x3f);
}

// dst += |w| |src| on every face
void AxpyAbs(const DvceFaceFld4D<Real> &dst, const Real w,
             const DvceFaceFld4D<Real> &src) {
  if (w == 0.0) return;
  const Real aw = fabs(w);
  for (int d = 0; d < 3; ++d) {
    auto t = (d == 0) ? dst.x1f : ((d == 1) ? dst.x2f : dst.x3f);
    auto s = (d == 0) ? src.x1f : ((d == 1) ? src.x2f : src.x3f);
    const int nm = t.extent_int(0), nk = t.extent_int(1), nj = t.extent_int(2);
    const int ni = t.extent_int(3);
    par_for("resist_qc_axpya", DevExeSpace(), 0, nm-1, 0, nk-1, 0, nj-1, 0, ni-1,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      t(m, k, j, i) += aw*fabs(s(m, k, j, i));
    });
  }
}

// dst += w*src on every face
void Axpy(const DvceFaceFld4D<Real> &dst, const Real w, const DvceFaceFld4D<Real> &src) {
  if (w == 0.0) return;
  for (int d = 0; d < 3; ++d) {
    auto t = (d == 0) ? dst.x1f : ((d == 1) ? dst.x2f : dst.x3f);
    auto s = (d == 0) ? src.x1f : ((d == 1) ? src.x2f : src.x3f);
    const int nm = t.extent_int(0), nk = t.extent_int(1), nj = t.extent_int(2);
    const int ni = t.extent_int(3);
    par_for("resist_qc_axpy", DevExeSpace(), 0, nm-1, 0, nk-1, 0, nj-1, 0, ni-1,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      t(m, k, j, i) += w*s(m, k, j, i);
    });
  }
}
}  // namespace

//----------------------------------------------------------------------------------------
//! Storage (constructor; pin needed for the SMR sync objects).

void ResistiveDynGR::QCAllocate(ParameterInput *pin) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int nmb = pmy_pack->nmb_thispack;
  const int n1 = indcs.nx1 + 2*indcs.ng;
  const int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng) : 1;
  const int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng) : 1;
  qc_jc.clear();
  qc_jo.clear();
  qc_joa.clear();
  for (int s = 0; s < 4; ++s) {
    qc_jc.push_back(FaceLike("resist_qc_jc", nmb, n3, n2, n1));
    qc_jo.push_back(FaceLike("resist_qc_jo", nmb, n3, n2, n1));
    qc_joa.push_back(FaceLike("resist_qc_joa", nmb, n3, n2, n1));
    ZeroFace(qc_jc[s]);
    ZeroFace(qc_jo[s]);
    ZeroFace(qc_joa[s]);
  }
  qc_ac = FaceLike("resist_qc_ac", nmb, n3, n2, n1);
  qc_ao = FaceLike("resist_qc_ao", nmb, n3, n2, n1);
  qc_aa = FaceLike("resist_qc_aa", nmb, n3, n2, n1);
  qc_snap = FaceLike("resist_qc_snap", nmb, n3, n2, n1);
  qc_excl = DvceArray4D<int>("resist_qc_excl", nmb, n3, n2, n1);
  Kokkos::deep_copy(qc_excl, 0);
  if (multilevel) {
    qc_ac_alias.x1f = DvceArray5D<Real>(qc_ac.x1f.data(), nmb, 1, n3, n2, n1+1);
    qc_ac_alias.x2f = DvceArray5D<Real>(qc_ac.x2f.data(), nmb, 1, n3, n2+1, n1);
    qc_ac_alias.x3f = DvceArray5D<Real>(qc_ac.x3f.data(), nmb, 1, n3+1, n2, n1);
    qc_ao_alias.x1f = DvceArray5D<Real>(qc_ao.x1f.data(), nmb, 1, n3, n2, n1+1);
    qc_ao_alias.x2f = DvceArray5D<Real>(qc_ao.x2f.data(), nmb, 1, n3, n2+1, n1);
    qc_ao_alias.x3f = DvceArray5D<Real>(qc_ao.x3f.data(), nmb, 1, n3+1, n2, n1);
    qc_aa_alias.x1f = DvceArray5D<Real>(qc_aa.x1f.data(), nmb, 1, n3, n2, n1+1);
    qc_aa_alias.x2f = DvceArray5D<Real>(qc_aa.x2f.data(), nmb, 1, n3, n2+1, n1);
    qc_aa_alias.x3f = DvceArray5D<Real>(qc_aa.x3f.data(), nmb, 1, n3+1, n2, n1);
    for (int r = 0; r < 3; ++r) {
      qc_sync[r] = new MeshBoundaryValuesCC(pmy_pack, pin, false);
      qc_sync[r]->InitializeBuffers(1);
    }
  }
  qc_fname = pin->GetString("job", "basename") + ".qchk.txt";
  qc_xname = pin->GetString("job", "basename") + ".qexcl.txt";
}

//----------------------------------------------------------------------------------------
//! Published tableaux, coded from Pareschi & Russo (2005) Tables III and VI (not from
//! the Driver arrays); checked against the Driver's stage counts and diagonal only.

void ResistiveDynGR::QCInit(Driver *d) {
  if (qc_ready) return;
  for (int p = 0; p < 4; ++p) {
    qc_bt[p] = qc_b[p] = 0.0;
    for (int j = 0; j < 4; ++j) qc_at[p][j] = qc_a[p][j] = 0.0;
  }
  Real diag = 0.0;
  if (d->integrator == "imex2") {
    // IMEX-SSP2(3,2,2), stiffly accurate
    qc_m = 3;
    qc_a[0][0] = 0.5;
    qc_a[1][0] = -0.5; qc_a[1][1] = 0.5;
    qc_a[2][1] = 0.5;  qc_a[2][2] = 0.5;
    qc_at[2][1] = 1.0;
    qc_bt[1] = qc_bt[2] = 0.5;
    qc_b[1] = qc_b[2] = 0.5;
    diag = 0.5;
  } else if (d->integrator == "imex3") {
    // IMEX-SSP3(4,3,3), L-stable
    const Real al = 0.24169426078821, be = 0.06042356519705, et = 0.12915286960590;
    qc_m = 4;
    qc_a[0][0] = al;
    qc_a[1][0] = -al; qc_a[1][1] = al;
    qc_a[2][1] = 1.0 - al; qc_a[2][2] = al;
    qc_a[3][0] = be; qc_a[3][1] = et; qc_a[3][2] = 0.5 - be - et - al; qc_a[3][3] = al;
    qc_at[2][1] = 1.0;
    qc_at[3][1] = 0.25; qc_at[3][2] = 0.25;
    qc_bt[1] = qc_bt[2] = 1.0/6.0; qc_bt[3] = 2.0/3.0;
    qc_b[1] = qc_b[2] = 1.0/6.0;  qc_b[3] = 2.0/3.0;
    diag = al;
  } else {
    QFatal(__LINE__, "resistive_qcheck: integrator '" + d->integrator +
           "' has no published tableau here; use imex2 or imex3");
  }
  if (d->nimp_stages != qc_m || d->nexp_stages != qc_m - 1 ||
      std::fabs(d->a_impl - diag) > 1.0e-13) {
    QFatal(__LINE__, "resistive_qcheck: Driver stage counts or diagonal differ from the "
           "published tableau");
  }
  qc_ready = true;
}

//----------------------------------------------------------------------------------------
//! CTE start of explicit stage e: J^conv of PR stage e+1 (slot e), as applied.

void ResistiveDynGR::QCStoreConv(Driver *d, int stage) {
  QCInit(d);
  CopyFace(qc_jc[stage], qflx);
}

//! Step start (CopyE, stage 1): exclusion flags of this step (bit 0) are reset.
void ResistiveDynGR::QCStepStart() {
  if (qc_mode != 2) return;
  auto x = qc_excl;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const int n1 = indcs.nx1 + 2*indcs.ng;
  const int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng) : 1;
  const int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng) : 1;
  par_for("resist_qc_xreset", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    x(m, k, j, i) &= ~1;
  });
}

//----------------------------------------------------------------------------------------
//! J^ohm of implicit (PR) stage s+1 into slot s, from Ohm's law at the one-sided face
//! solutions; called by the face solve before it writes E~ (same index range).

void ResistiveDynGR::QCOhm(Driver *d, int s) {
  QCInit(d);
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int n1 = indcs.nx1 + 2*indcs.ng;
  const int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng) : 1;
  const int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng) : 1;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  auto adm = pmy_pack->padm->adm;
  auto cw = cwork;
  DvceFaceFld4D<Real> bf = pmy_pack->pmhd->b0;
  DvceFaceFld4D<Real> ef = e0;
  DvceFaceFld4D<Real> jo = qc_jo[s];
  DvceFaceFld4D<Real> joa = qc_joa[s];
  const Real adt = d->a_impl*(pmy_pack->pmesh->dt);
  const int nn[3] = {n1, n2, n3};
  const bool xon = excise;
  auto exm = exc;
  for (int dd = 0; dd < 3; ++dd) {
    const int iu = (dd == 0) ? n1 : n1-1;
    const int ju = (dd == 1) ? n2 : n2-1;
    const int ku = (dd == 2) ? n3 : n3-1;
    auto jx = (dd == 0) ? jo.x1f : ((dd == 1) ? jo.x2f : jo.x3f);
    auto ja = (dd == 0) ? joa.x1f : ((dd == 1) ? joa.x2f : joa.x3f);
    auto ex = (dd == 0) ? ef.x1f : ((dd == 1) ? ef.x2f : ef.x3f);
    auto bx = (dd == 0) ? bf.x1f : ((dd == 1) ? bf.x2f : bf.x3f);
    const int d = dd;
    par_for("resist_qc_ohm", DevExeSpace(), 0, nmb1, 0, ku, 0, ju, 0, iu,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      int cL[3] = {i, j, k}, cR[3] = {i, j, k};
      cL[d] = (cL[d] - 1 < 0) ? 0 : cL[d] - 1;
      cR[d] = (cR[d] > nn[d] - 1) ? nn[d] - 1 : cR[d];
      bool xl = false, xr = false;
      if (xon) {
        xl = exm(m, cL[2], cL[1], cL[0]) == 1;
        xr = exm(m, cR[2], cR[1], cR[0]) == 1;
        if (xl && xr) {
          jx(m, k, j, i) = 0.0;
          ja(m, k, j, i) = 0.0;
          return;
        }
      }
      PointMetric pm;
      ZeroMetric(pm);
      AddMetric(adm, m, cL[2], cL[1], cL[0], 0.5, pm);
      AddMetric(adm, m, cR[2], cR[1], cR[0], 0.5, pm);
      const Real sg = SqrtDet(pm.g);
      if (xl) {
        for (int c = 0; c < 3; ++c) cL[c] = cR[c];
      } else if (xr) {
        for (int c = 0; c < 3; ++c) cR[c] = cL[c];
      }
      Real B[3], R[3];
      for (int a = 0; a < 3; ++a) {
        B[a] = 0.5*(cw(m, kWB + a, cL[2], cL[1], cL[0]) +
                    cw(m, kWB + a, cR[2], cR[1], cR[0]));
        R[a] = 0.5*(cw(m, kWR + a, cL[2], cL[1], cL[0]) +
                    cw(m, kWR + a, cR[2], cR[1], cR[0]));
      }
      R[d] = ex(m, k, j, i)/sg;
      B[d] = bx(m, k, j, i)/sg;
      const Real *g = pm.g;
      // covariant B (written out, independent of the solve's helpers)
      const Real Bl[3] = {g[S11]*B[0] + g[S12]*B[1] + g[S13]*B[2],
                          g[S12]*B[0] + g[S22]*B[1] + g[S23]*B[2],
                          g[S13]*B[0] + g[S23]*B[1] + g[S33]*B[2]};
      Real jsum = 0.0, jabs = 0.0;
      for (int side = 0; side < 2; ++side) {
        const int *c = (side == 0) ? cL : cR;
        const Real sdt = cw(m, kWS, c[2], c[1], c[0]);
        if (sdt == 0.0) continue;
        Real u[3], E[3];
        for (int a = 0; a < 3; ++a) u[a] = cw(m, kWU + a, c[2], c[1], c[0]);
        OhmicE(g, sg, sdt, u, B, R, E);  // the one-sided solution returned by the solve
        const Real ul[3] = {g[S11]*u[0] + g[S12]*u[1] + g[S13]*u[2],
                            g[S12]*u[0] + g[S22]*u[1] + g[S23]*u[2],
                            g[S13]*u[0] + g[S23]*u[1] + g[S33]*u[2]};
        const Real W = sqrt(1.0 + ul[0]*u[0] + ul[1]*u[1] + ul[2]*u[2]);
        const Real Eu = ul[0]*E[0] + ul[1]*E[1] + ul[2]*E[2];
        // (u x B)^d = eps^{dab} u_a B_b / sqrt(gamma)
        const int a1 = (d + 1)%3, a2 = (d + 2)%3;
        const Real uxb = (ul[a1]*Bl[a2] - ul[a2]*Bl[a1])/sg;
        // sqrt(gamma) (sigma alpha) [W E + u x B - (E.u) u/W], sigma alpha = sdt/adt
        jsum += sg*(sdt/adt)*(W*E[d] + uxb - Eu*u[d]/W);
        // magnitudes before cancellation: each product of the cross product and of E.u
        const Real xab = (fabs(ul[a1]*Bl[a2]) + fabs(ul[a2]*Bl[a1]))/sg;
        const Real eua = (fabs(ul[0]*E[0]) + fabs(ul[1]*E[1]) + fabs(ul[2]*E[2]))*
                         fabs(u[d])/W;
        jabs += sg*(sdt/adt)*(fabs(W*E[d]) + xab + eua);
      }
      jx(m, k, j, i) = 0.5*jsum;
      ja(m, k, j, i) = 0.5*jabs;
    });
  }
}

//----------------------------------------------------------------------------------------
//! Write detector: snapshot before a ghost exchange, compare after its BCs. Any active
//! face that changes marks its active cells (bit 0: this step, bit 1: ever).

void ResistiveDynGR::QCSnap() {
  CopyFace(qc_snap, e0);
  qc_snapped = true;
}

void ResistiveDynGR::QCDetect() {
  if (!qc_snapped) return;
  qc_snapped = false;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const bool multi_d = pmy_pack->pmesh->multi_d;
  const bool three_d = pmy_pack->pmesh->three_d;
  auto a1 = e0.x1f, a2 = e0.x2f, a3 = e0.x3f;
  auto s1 = qc_snap.x1f, s2 = qc_snap.x2f, s3 = qc_snap.x3f;
  auto x = qc_excl;
  par_for("resist_qc_detect", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    bool w = (a1(m, k, j, i) != s1(m, k, j, i)) || (a1(m, k, j, i+1) != s1(m, k, j, i+1));
    w = w || (a2(m, k, j, i) != s2(m, k, j, i)) || (a3(m, k, j, i) != s3(m, k, j, i));
    if (multi_d) w = w || (a2(m, k, j+1, i) != s2(m, k, j+1, i));
    if (three_d) w = w || (a3(m, k+1, j, i) != s3(m, k+1, j, i));
    if (w) x(m, k, j, i) |= 3;
  });
}

//----------------------------------------------------------------------------------------
//! Checkpoint after PR stage p (or the step end): tableau-weighted sums, SMR sync, the
//! per-cell statistic (full) and, at the step end, the surface fluxes (both modes).

void ResistiveDynGR::QCCheck(Driver *d, int p, bool step_end) {
  QCInit(d);
  const Real dt = pmy_pack->pmesh->dt;
  ZeroFace(qc_ac);
  ZeroFace(qc_ao);
  const bool full = (qc_mode == 2);
  if (full) ZeroFace(qc_aa);
  if (step_end) {
    for (int j = 0; j < qc_m; ++j) {
      Axpy(qc_ac, qc_bt[j], qc_jc[j]);
      Axpy(qc_ao, qc_b[j], qc_jo[j]);
      if (full) {
        AxpyAbs(qc_aa, qc_bt[j], qc_jc[j]);
        AxpyAbs(qc_aa, qc_b[j], qc_joa[j]);
      }
    }
  } else {
    for (int j = 0; j < p; ++j) {
      Axpy(qc_ac, qc_at[p-1][j], qc_jc[j]);
      Axpy(qc_ao, qc_a[p-1][j], qc_jo[j]);
      if (full) {
        AxpyAbs(qc_aa, qc_at[p-1][j], qc_jc[j]);
        AxpyAbs(qc_aa, qc_a[p-1][j], qc_joa[j]);
      }
    }
  }
  if (multilevel) {
    DvceFaceFld5D<Real> *al[3] = {&qc_ac_alias, &qc_ao_alias, &qc_aa_alias};
    for (int r = 0; r < (full ? 3 : 2); ++r) {
      qc_sync[r]->InitFluxRecv(1);
      qc_sync[r]->PackAndSendFluxCC(*al[r]);
      TaskStatus ts;
      do {
        ts = qc_sync[r]->RecvAndUnpackFluxCC(*al[r]);
      } while (ts != TaskStatus::complete);
      qc_sync[r]->ClearFluxSend();
      qc_sync[r]->ClearFluxRecv();
    }
  }
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb = pmy_pack->nmb_thispack;
  const bool multi_d = pmy_pack->pmesh->multi_d;
  const bool three_d = pmy_pack->pmesh->three_d;
  const bool xon = excise;
  auto exm = exc;
  auto &size = pmy_pack->pmb->mb_size;
  // Q(0) on first use: the active charge of E~^n
  if (!qc_q0_set) {
    auto f1 = e1.x1f, f2 = e1.x2f, f3 = e1.x3f;
    Real q0 = 0.0;
    Kokkos::parallel_reduce("resist_qc_q0",
        Kokkos::MDRangePolicy<Kokkos::Rank<4>>(DevExeSpace(), {0, ks, js, is},
                                               {nmb, ke + 1, je + 1, ie + 1}),
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, Real &a) {
      if (xon && exm(m, k, j, i) == 1) return;
      const Real dx1 = size.d_view(m).dx1, dx2 = size.d_view(m).dx2;
      const Real dx3 = size.d_view(m).dx3;
      Real dq = (f1(m, k, j, i+1) - f1(m, k, j, i))/dx1;
      if (multi_d) dq += (f2(m, k, j+1, i) - f2(m, k, j, i))/dx2;
      if (three_d) dq += (f3(m, k+1, j, i) - f3(m, k, j, i))/dx3;
      a += dq*dx1*dx2*dx3;
    }, Kokkos::Sum<Real>(q0));
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &q0, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
    qc_q0 = q0;
    qc_q0_set = true;
  }
  Real out[10] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (qc_mode == 2) {
    auto n1_ = e1.x1f, n2_ = e1.x2f, n3_ = e1.x3f;
    auto p1 = e0.x1f, p2 = e0.x2f, p3 = e0.x3f;
    auto c1 = qc_ac.x1f, c2 = qc_ac.x2f, c3 = qc_ac.x3f;
    auto o1 = qc_ao.x1f, o2 = qc_ao.x2f, o3 = qc_ao.x3f;
    auto t1 = qc_aa.x1f, t2 = qc_aa.x2f, t3 = qc_aa.x3f;
    auto x = qc_excl;
    Real rm = 0.0, cam = 0.0, cbm = 0.0, pcm = 0.0, pom = 0.0, nchk = 0.0, nex = 0.0;
    Real rm2 = 0.0, cam2 = 0.0, cbm2 = 0.0;
    Kokkos::parallel_reduce("resist_qc_cell",
        Kokkos::MDRangePolicy<Kokkos::Rank<4>>(DevExeSpace(), {0, ks, js, is},
                                               {nmb, ke + 1, je + 1, ie + 1}),
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, Real &r_,
                  Real &ca_, Real &cb_, Real &pc_, Real &po_, Real &nc_, Real &nx_,
                  Real &r2_, Real &ca2_, Real &cb2_) {
      if (xon && exm(m, k, j, i) == 1) return;
      if (x(m, k, j, i) & 1) {
        nx_ += 1.0;
        return;
      }
      const Real i1 = 1.0/size.d_view(m).dx1, i2 = 1.0/size.d_view(m).dx2;
      const Real i3 = 1.0/size.d_view(m).dx3;
      Real dq = (p1(m, k, j, i+1) - p1(m, k, j, i))*i1
              - (n1_(m, k, j, i+1) - n1_(m, k, j, i))*i1;
      Real dc = (c1(m, k, j, i+1) - c1(m, k, j, i))*i1;
      Real dn = (o1(m, k, j, i+1) - o1(m, k, j, i))*i1;
      Real s = (fabs(n1_(m, k, j, i+1)) + fabs(n1_(m, k, j, i)) +
                fabs(p1(m, k, j, i+1)) + fabs(p1(m, k, j, i)))*i1;
      Real ta = (t1(m, k, j, i+1) + t1(m, k, j, i))*i1;
      if (multi_d) {
        dq += (p2(m, k, j+1, i) - p2(m, k, j, i))*i2
            - (n2_(m, k, j+1, i) - n2_(m, k, j, i))*i2;
        dc += (c2(m, k, j+1, i) - c2(m, k, j, i))*i2;
        dn += (o2(m, k, j+1, i) - o2(m, k, j, i))*i2;
        s += (fabs(n2_(m, k, j+1, i)) + fabs(n2_(m, k, j, i)) +
              fabs(p2(m, k, j+1, i)) + fabs(p2(m, k, j, i)))*i2;
        ta += (t2(m, k, j+1, i) + t2(m, k, j, i))*i2;
      }
      if (three_d) {
        dq += (p3(m, k+1, j, i) - p3(m, k, j, i))*i3
            - (n3_(m, k+1, j, i) - n3_(m, k, j, i))*i3;
        dc += (c3(m, k+1, j, i) - c3(m, k, j, i))*i3;
        dn += (o3(m, k+1, j, i) - o3(m, k, j, i))*i3;
        s += (fabs(n3_(m, k+1, j, i)) + fabs(n3_(m, k, j, i)) +
              fabs(p3(m, k+1, j, i)) + fabs(p3(m, k, j, i)))*i3;
        ta += (t3(m, k+1, j, i) + t3(m, k, j, i))*i3;
      }
      const Real pc = -dt*dc, po = -dt*dn;
      nc_ += 1.0;
      const Real s2 = s + dt*ta;
      if (s2 > 0.0) {
        const Real is2 = 1.0/s2;
        r2_ = fmax(r2_, fabs(dq - pc - po)*is2);
        ca2_ = fmax(ca2_, fabs(dq - pc + po)*is2);
        cb2_ = fmax(cb2_, fabs(dq - 2.0*pc - po)*is2);
      }
      if (!(s > 0.0)) {
        // E~ = 0 on all faces at both times: the balance must hold exactly
        const Real e = fabs(dq - pc - po);
        r_ = fmax(r_, (e > 0.0) ? 1.0 : 0.0);
        if (!(s2 > 0.0)) r2_ = fmax(r2_, (e > 0.0) ? 1.0 : 0.0);
        return;
      }
      const Real is_ = 1.0/s;
      r_ = fmax(r_, fabs(dq - pc - po)*is_);
      ca_ = fmax(ca_, fabs(dq - pc + po)*is_);
      cb_ = fmax(cb_, fabs(dq - 2.0*pc - po)*is_);
      pc_ = fmax(pc_, fabs(pc)*is_);
      po_ = fmax(po_, fabs(po)*is_);
    }, Kokkos::Max<Real>(rm), Kokkos::Max<Real>(cam), Kokkos::Max<Real>(cbm),
       Kokkos::Max<Real>(pcm), Kokkos::Max<Real>(pom), Kokkos::Sum<Real>(nchk),
       Kokkos::Sum<Real>(nex), Kokkos::Max<Real>(rm2), Kokkos::Max<Real>(cam2),
       Kokkos::Max<Real>(cbm2));
    out[0] = rm; out[1] = cam; out[2] = cbm; out[3] = pcm; out[4] = pom;
    out[5] = nchk; out[6] = nex; out[7] = rm2; out[8] = cam2; out[9] = cbm2;
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, out, 5, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, out + 5, 2, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, out + 7, 3, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
    for (int n = 0; n < 3; ++n) qc_run_max[n] = fmax(qc_run_max[n], out[n]);
    for (int n = 0; n < 3; ++n) qc_run_max[3 + n] = fmax(qc_run_max[3 + n], out[7 + n]);
    for (int n = 0; n < 2; ++n) qc_run_cur[n] = fmax(qc_run_cur[n], out[3 + n]);
  }
  Real phi[2] = {0.0, 0.0};
  if (step_end) {
    Real sc[2], so[2];
    SurfaceSums(qc_ac, sc);
    SurfaceSums(qc_ao, so);
    phi[0] = dt*(sc[0] + so[0]);
    phi[1] = dt*(sc[1] + so[1]);
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, phi, 2, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
    for (int a = 0; a < 2; ++a) {
      qc_phi_int[a] += phi[a];
      qc_phi_abs[a] += fabs(phi[a]);
    }
    if (qc_mode == 2) QCListExcluded();
  }
  if (qc_mode != 2 && !step_end) return;
  if (global_variable::my_rank != 0) return;
  FILE *fp = std::fopen(qc_fname.c_str(), qc_header ? "a" : "w");
  if (fp == nullptr) return;
  if (!qc_header) {
    std::fprintf(fp, "# resistive_qcheck %s, %s: cycle time stage(p, 0 = step end) "
                 "nchk nexcl rmax Camax Cbmax PcmaxS PomaxS phi_out phi_exc "
                 "sum_phi_out sum_phi_exc Q0 rmax' Camax' Cbmax'\n",
                 (qc_mode == 2) ? "full" : "budget",
                 d->integrator.c_str());
    qc_header = true;
  }
  std::fprintf(fp, "%d %.16e %d %.0f %.0f %.6e %.6e %.6e %.6e %.6e %.16e %.16e %.16e "
               "%.16e %.16e %.6e %.6e %.6e\n", pmy_pack->pmesh->ncycle,
               pmy_pack->pmesh->time, step_end ? 0 : p, out[5], out[6], out[0], out[1],
               out[2], out[3], out[4], phi[0], phi[1], qc_phi_int[0], qc_phi_int[1],
               qc_q0,
               out[7], out[8], out[9]);
  std::fclose(fp);
}

//----------------------------------------------------------------------------------------
//! Lists the active cells excluded for the first time (bit 1 set, bit 2 not yet).

void ResistiveDynGR::QCListExcluded() {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb = pmy_pack->nmb_thispack;
  auto x = qc_excl;
  int nnew = 0;
  Kokkos::parallel_reduce("resist_qc_xnew",
      Kokkos::MDRangePolicy<Kokkos::Rank<4>>(DevExeSpace(), {0, ks, js, is},
                                             {nmb, ke + 1, je + 1, ie + 1}),
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, int &a) {
    if ((x(m, k, j, i) & 2) && !(x(m, k, j, i) & 4)) a += 1;
  }, Kokkos::Sum<int>(nnew));
  if (nnew == 0) return;
  auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), qc_excl);
  auto pm = pmy_pack->pmesh;
  std::string fn = qc_xname + ".r" + std::to_string(global_variable::my_rank);
  FILE *fp = std::fopen(fn.c_str(), qc_xheader ? "a" : "w");
  if (fp != nullptr && !qc_xheader) {
    std::fprintf(fp, "# cycle gid level gk gj gi (first exclusion of an active cell)\n");
  }
  qc_xheader = true;
  for (int m = 0; m < nmb; ++m) {
    auto &ll = pm->lloc_eachmb[pmy_pack->gids + m];
    for (int k = ks; k <= ke; ++k) {
      for (int j = js; j <= je; ++j) {
        for (int i = is; i <= ie; ++i) {
          if (!(h(m, k, j, i) & 2) || (h(m, k, j, i) & 4)) continue;
          h(m, k, j, i) |= 4;
          if (fp == nullptr) continue;
          std::fprintf(fp, "%d %d %d %" PRId64 " %" PRId64 " %" PRId64 "\n",
                       pm->ncycle, pmy_pack->gids + m, ll.level,
                       static_cast<int64_t>(ll.lx3*indcs.nx3 + k - ks),
                       static_cast<int64_t>(ll.lx2*indcs.nx2 + j - js),
                       static_cast<int64_t>(ll.lx1*indcs.nx1 + i - is));
        }
      }
    }
  }
  if (fp != nullptr) std::fclose(fp);
  Kokkos::deep_copy(qc_excl, h);
}

//----------------------------------------------------------------------------------------
//! GR2a(iii) budget at a history output: |Q - Q0 + sum phi| / (sum|q~|dV + sum|phi|).
//! Q0 is the active charge at the first call (t = 0 output) or the first step start.

Real ResistiveDynGR::QCBudget(Real q, Real qabs) {
  if (qc_mode == 0) return 0.0;
  if (!qc_q0_set) {
    qc_q0 = q;
    qc_q0_set = true;
  }
  const Real num = q - qc_q0 + qc_phi_int[0] + qc_phi_int[1];
  const Real den = qabs + qc_phi_abs[0] + qc_phi_abs[1];
  return (den > 0.0) ? std::fabs(num)/den : std::fabs(num);
}

}  // namespace resistive
