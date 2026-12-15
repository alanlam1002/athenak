//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file resistive_dyngr_tasks.cpp
//! \brief EOS-dependent part of resistive GRMHD on the dyngr path (07_scoping_v2 §3.3):
//!        task queue, MHLLC/LF fluxes of the total (fluid + EM) conserved variables
//!        and of the charge, the implicit Ohmic step (cell Newton + face closed form,
//!        D2/D5) and the final resistive c2p (D4). Explicitly instantiated for all
//!        dyngr policies.

#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "driver/driver.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/cell_locations.hpp"
#include "coordinates/coordinates.hpp"
#include "mhd/mhd.hpp"
#include "tasklist/numerical_relativity.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "dyn_grmhd/resistive/resistive_dyngr.hpp"
#include "dyn_grmhd/resistive/resistive_mesh_util.hpp"
#include "dyn_grmhd/resistive/resistive_em.hpp"
#include "dyn_grmhd/resistive/resistive_edge.hpp"
#include "dyn_grmhd/resistive/resistive_implicit.hpp"
#include "dyn_grmhd/resistive/resistive_riemann.hpp"
#include "dyn_grmhd/resistive/resistive_probe.hpp"
#include "utils/finite_diff.hpp"

#include "eos/primitive_solver_hyd.hpp"
#include "eos/primitive-solver/idealgas.hpp"
#include "eos/primitive-solver/eos_compose.hpp"
#include "eos/primitive-solver/eos_hybrid.hpp"
#include "eos/primitive-solver/piecewise_polytrope.hpp"
#include "eos/primitive-solver/reset_floor.hpp"

namespace dyngr {

namespace {

// Number of reconstructed hydro primitives: rho, u^1..u^3, p, then scalars.
constexpr int kNW = 5 + MAX_SPECIES;

// One side of a face: total conserved state U (fluid + EM, undensitised) and the
// physical flux F along direction d (undensitised, including lapse and shift).
template <class PSolver>
KOKKOS_INLINE_FUNCTION
void SidePrim(const PSolver &ps, const Real mb, const Real w[kNW], const int nscal,
              Real prim[NPRIM]) {
  for (int n = 0; n < NPRIM; ++n) prim[n] = 0.0;
  prim[PRH] = w[0]/mb;
  prim[PVX] = w[1];
  prim[PVY] = w[2];
  prim[PVZ] = w[3];
  prim[PPR] = w[4];
  for (int n = 0; n < nscal; ++n) prim[PYF + n] = w[5 + n];
  prim[PTM] = ps.GetEOS().GetTemperatureFromP(prim[PRH], prim[PPR], &prim[PYF]);
  ps.GetEOS().ApplyPrimitiveFloor(prim[PRH], &prim[PVX], prim[PPR], prim[PTM],
                                  &prim[PYF]);
}

template <class PSolver>
KOKKOS_INLINE_FUNCTION
void SideState(const PSolver &ps, const Real g_in[NSPMETRIC], const Real sg,
               const Real alpha, const Real beta[3], const int d, const Real mb,
               const Real w[kNW], const int nscal, const Real em[6],
               Real U[NCONS], Real F[NCONS]) {
  Real prim[NPRIM];
  SidePrim(ps, mb, w, nscal, prim);
  Real g[NSPMETRIC];
  for (int n = 0; n < NSPMETRIC; ++n) g[n] = g_in[n];
  Real bz[NMAG] = {0.0, 0.0, 0.0};
  for (int n = 0; n < NCONS; ++n) U[n] = 0.0;
  ps.PrimToCon(prim, U, bz, g);

  const Real u[3] = {prim[PVX], prim[PVY], prim[PVZ]};
  const Real W = sqrt(1.0 + resistive::Dot(g, u, u));
  const Real vn = u[d]/W;
  const Real vt = alpha*vn - beta[d];
  F[CDN] = U[CDN]*vt;
  F[CSX] = U[CSX]*vt;
  F[CSY] = U[CSY]*vt;
  F[CSZ] = U[CSZ]*vt;
  F[CTA] = U[CTA]*vt;
  for (int n = 0; n < nscal; ++n) F[CYD + n] = U[CYD + n]*vt;
  F[CSX + d] += alpha*prim[PPR];
  F[CTA] += alpha*prim[PPR]*vn;

  const Real E[3] = {em[0], em[1], em[2]};
  const Real B[3] = {em[3], em[4], em[5]};
  Real Ed[3], Bd[3], s_em[3], e_em, poy[3];
  resistive::Lower(g, E, Ed);
  resistive::Lower(g, B, Bd);
  resistive::EMParts(g, sg, E, B, s_em, e_em);
  resistive::CrossUp(sg, Ed, Bd, poy);
  for (int a = 0; a < 3; ++a) {
    F[CSX + a] += alpha*(-E[d]*Ed[a] - B[d]*Bd[a] + ((a == d) ? e_em : 0.0))
                - beta[d]*s_em[a];
    U[CSX + a] += s_em[a];
  }
  F[CTA] += alpha*poy[d] - beta[d]*e_em;
  U[CTA] += e_em;
}

KOKKOS_INLINE_FUNCTION
Real CellCharge(const DvceFaceFld4D<Real> &ef, const int m, const int k, const int j,
                const int i, const Real idx1, const Real idx2, const Real idx3,
                const bool multi_d, const bool three_d) {
  Real q = (ef.x1f(m, k, j, i+1) - ef.x1f(m, k, j, i))*idx1;
  if (multi_d) q += (ef.x2f(m, k, j+1, i) - ef.x2f(m, k, j, i))*idx2;
  if (three_d) q += (ef.x3f(m, k+1, j, i) - ef.x3f(m, k, j, i))*idx3;
  return q;
}

KOKKOS_INLINE_FUNCTION
Real FaceAvg(const DvceFaceFld4D<Real> &f, const int d, const int m, const int k,
             const int j, const int i) {
  if (d == 0) return 0.5*(f.x1f(m, k, j, i) + f.x1f(m, k, j, i+1));
  if (d == 1) return 0.5*(f.x2f(m, k, j, i) + f.x2f(m, k, j+1, i));
  return 0.5*(f.x3f(m, k, j, i) + f.x3f(m, k+1, j, i));
}


// Step 3 R0 (07 §3.3 component table): coordinate source terms of the total (fluid +
// EM) stress on a static, non-uniform ADM metric, as AddCoordTermsEOS does for the ideal
// path, with the EM stress of the cell fields (emc, the fluxes' EM state). Densitised;
// active, non-excised cells only.
template <int NG, class PSolver>
void CoordSourceTotal(const PSolver &ps, MeshBlockPack *pp, const Real dt,
                      const DvceArray5D<Real> &emc_, const DvceArray4D<int> &exc,
                      const bool excise) {
  auto &indcs = pp->pmesh->mb_indcs;
  auto &size = pp->pmb->mb_size;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pp->nmb_thispack - 1;
  const int nmhd = pp->pmhd->nmhd, nscal = pp->pmhd->nscalars;
  const Real mb = ps.GetEOS().GetBaryonMass();
  auto adm = pp->padm->adm;
  auto w0_ = pp->pmhd->w0;
  auto u0_ = pp->pmhd->u0;
  const int ndim = pp->pmesh->one_d ? 1 : (pp->pmesh->two_d ? 2 : 3);
  const int imap[3][3] = {{S11, S12, S13}, {S12, S22, S23}, {S13, S23, S33}};
  par_for("resist_coord_src", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    if (excise && exc(m, k, j, i) == 1) return;
    resistive::PointMetric pm;
    resistive::LoadMetric(adm, m, k, j, i, pm);
    const Real sg = resistive::SqrtDet(pm.g);
    Real gu[NSPMETRIC];
    resistive::MetricInverse(pm.g, gu);
    const Real idx[] = {1.0/size.d_view(m).dx1, 1.0/size.d_view(m).dx2,
                        1.0/size.d_view(m).dx3};
    Real da[3] = {0.0, 0.0, 0.0};
    Real dbeta[3][3] = {};
    Real dg[3][3][3] = {};
    for (int c = 0; c < ndim; ++c) {
      da[c] = Dx<NG>(c, idx, adm.alpha, m, k, j, i);
      for (int a = 0; a < 3; ++a) {
        dbeta[c][a] = Dx<NG>(c, idx, adm.beta_u, m, a, k, j, i);
        for (int b = 0; b < 3; ++b) {
          dg[c][a][b] = Dx<NG>(c, idx, adm.g_dd, m, a, b, k, j, i);
        }
      }
    }
    Real prim[NPRIM] = {0.0};
    prim[PRH] = w0_(m, IDN, k, j, i)/mb;
    for (int a = 0; a < 3; ++a) prim[PVX + a] = w0_(m, IVX + a, k, j, i);
    prim[PPR] = w0_(m, IPR, k, j, i);
    for (int n = 0; n < nscal; ++n) prim[PYF + n] = w0_(m, nmhd + n, k, j, i);
    prim[PTM] = ps.GetEOS().GetTemperatureFromP(prim[PRH], prim[PPR], &prim[PYF]);
    const Real H = w0_(m, IDN, k, j, i)*ps.GetEOS().GetEnthalpy(prim[PRH], prim[PTM],
                                                                &prim[PYF]);
    const Real u[3] = {prim[PVX], prim[PVY], prim[PVZ]};
    const Real W = sqrt(1.0 + resistive::Dot(pm.g, u, u));
    Real E[3], B[3], Ed[3], ud[3];
    for (int a = 0; a < 3; ++a) {
      E[a] = emc_(m, resistive::kEX + a, k, j, i);
      B[a] = emc_(m, resistive::kBX + a, k, j, i);
    }
    resistive::Lower(pm.g, u, ud);
    resistive::Lower(pm.g, E, Ed);
    Real s_em[3], e_em;
    resistive::EMParts(pm.g, sg, E, B, s_em, e_em);
    const Real etot = H*W*W - prim[PPR] + e_em;
    Real sd[3], suu[3][3];
    for (int a = 0; a < 3; ++a) {
      sd[a] = H*W*ud[a] + s_em[a];
      for (int b = 0; b < 3; ++b) {
        suu[a][b] = H*u[a]*u[b] + (prim[PPR] + e_em)*gu[imap[a][b]]
                  - E[a]*E[b] - B[a]*B[b];
      }
    }
    Real sen = 0.0;
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        sen += pm.alpha*adm.vK_dd(m, a, b, k, j, i)*suu[a][b]
             - gu[imap[a][b]]*sd[a]*da[b];
      }
    }
    u0_(m, IEN, k, j, i) += dt*sg*sen;
    for (int a = 0; a < 3; ++a) {
      Real sm = 0.0;
      for (int b = 0; b < 3; ++b) {
        for (int c = 0; c < 3; ++c) sm += 0.5*pm.alpha*suu[b][c]*dg[a][b][c];
        sm += sd[b]*dbeta[a][b];
      }
      u0_(m, IM1 + a, k, j, i) += dt*sg*(sm - etot*da[a]);
    }
  });
}
}  // namespace

//----------------------------------------------------------------------------------------
//! Test-only probe dumps (07 v2.9 §3.2.4(e); resistive_probe.hpp).

namespace {
template <class F>
void ProbeFace(resistive::ProbeFile *f, const char *nm, const F &v) {
  const std::string s(nm);
  f->Add((s + "1").c_str(), v.x1f);
  f->Add((s + "2").c_str(), v.x2f);
  f->Add((s + "3").c_str(), v.x3f);
}
}  // namespace

//----------------------------------------------------------------------------------------
//! Resistive task list (replaces the ideal list; branch in QueueDynGRMHDTasks).

template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::QueueResistiveTasks() {
  using namespace mhd;     // NOLINT(build/namespaces)
  using namespace numrel;  // NOLINT(build/namespaces)
  using resistive::ResistiveDynGR;
  using Self = DynGRMHDPS<EOSPolicy, ErrorPolicy>;
  MHD *pmhd = pmy_pack->pmhd;
  NumericalRelativity *pnr = pmy_pack->pnr;
  ResistiveDynGR *pr = presist;

  pnr->QueueTask(&MHD::InitRecv, pmhd, MHD_Recv, "MHD_Recv", Task_Start);
  pnr->QueueTask(&ResistiveDynGR::InitRecv, pr, MHD_RRecv, "MHD_RRecv", Task_Start);

  // stage-1 pre-implicit solves of the ImEx scheme (no-ops for stage > 1)
  pnr->QueueTask(&MHD::CopyCons, pmhd, MHD_CopyU, "MHD_CopyU", Task_Run);
  pnr->QueueTask(&ResistiveDynGR::CopyE, pr, MHD_RCopyE, "MHD_RCopyE", Task_Run);
  pnr->QueueTask(&Self::ResistivePre1, this, MHD_RPre1, "MHD_RPre1", Task_Run,
                 {MHD_CopyU, MHD_RCopyE});
  pnr->QueueTask(&ResistiveDynGR::SendFB1, pr, MHD_RSendFB1, "MHD_RSendFB1", Task_Run,
                 {MHD_RPre1});
  pnr->QueueTask(&ResistiveDynGR::RecvFB1, pr, MHD_RRecvFB1, "MHD_RRecvFB1", Task_Run,
                 {MHD_RSendFB1});
  pnr->QueueTask(&Self::ResistivePre1F, this, MHD_RPre1F, "MHD_RPre1F", Task_Run,
                 {MHD_RRecvFB1});
  pnr->QueueTask(&ResistiveDynGR::SyncSendEP, pr, MHD_RSyncSEP, "MHD_RSyncSEP",
                 Task_Run, {MHD_RPre1F});
  pnr->QueueTask(&ResistiveDynGR::SyncRecvEP, pr, MHD_RSyncREP, "MHD_RSyncREP",
                 Task_Run, {MHD_RSyncSEP});
  pnr->QueueTask(&ResistiveDynGR::SendEP, pr, MHD_RSendEP, "MHD_RSendEP", Task_Run,
                 {MHD_RSyncREP});
  pnr->QueueTask(&ResistiveDynGR::RecvEP, pr, MHD_RRecvEP, "MHD_RRecvEP", Task_Run,
                 {MHD_RSendEP});
  pnr->QueueTask(&ResistiveDynGR::ApplyBCsEP, pr, MHD_RBCsEP, "MHD_RBCsEP", Task_Run,
                 {MHD_RRecvEP});
  pnr->QueueTask(&Self::ResistivePre2, this, MHD_RPre2, "MHD_RPre2", Task_Run,
                 {MHD_RBCsEP});
  pnr->QueueTask(&ResistiveDynGR::SendFB2, pr, MHD_RSendFB2, "MHD_RSendFB2", Task_Run,
                 {MHD_RPre2});
  pnr->QueueTask(&ResistiveDynGR::RecvFB2, pr, MHD_RRecvFB2, "MHD_RRecvFB2", Task_Run,
                 {MHD_RSendFB2});
  pnr->QueueTask(&Self::ResistivePre2F, this, MHD_RPre2F, "MHD_RPre2F", Task_Run,
                 {MHD_RRecvFB2});
  pnr->QueueTask(&ResistiveDynGR::SyncSendEP2, pr, MHD_RSyncSEP2, "MHD_RSyncSEP2",
                 Task_Run, {MHD_RPre2F});
  pnr->QueueTask(&ResistiveDynGR::SyncRecvEP2, pr, MHD_RSyncREP2, "MHD_RSyncREP2",
                 Task_Run, {MHD_RSyncSEP2});
  pnr->QueueTask(&ResistiveDynGR::SendEP2, pr, MHD_RSendEP2, "MHD_RSendEP2", Task_Run,
                 {MHD_RSyncREP2});
  pnr->QueueTask(&ResistiveDynGR::RecvEP2, pr, MHD_RRecvEP2, "MHD_RRecvEP2", Task_Run,
                 {MHD_RSendEP2});
  pnr->QueueTask(&ResistiveDynGR::ApplyBCsEP, pr, MHD_RBCsEP2, "MHD_RBCsEP2", Task_Run,
                 {MHD_RRecvEP2});
  pnr->QueueTask(&Self::ResistiveD4Pre, this, MHD_RD4Pre, "MHD_RD4Pre", Task_Run,
                 {MHD_RBCsEP2});
  pnr->QueueTask(&ResistiveDynGR::RecvDoffPre, pr, MHD_RRecvDoffPre, "MHD_RRecvDoffPre",
                 Task_Run, {MHD_RD4Pre});
  pnr->QueueTask(&Self::ResistiveC2PPre, this, MHD_RC2PPre, "MHD_RC2PPre", Task_Run,
                 {MHD_RRecvDoffPre});

  // explicit stage
  pnr->QueueTask(&Self::ResistiveFluxes, this, MHD_Flux, "MHD_Flux", Task_Run,
                 {MHD_RC2PPre});
  pnr->QueueTask(&ResistiveDynGR::EdgeSolve, pr, MHD_REdge, "MHD_REdge", Task_Run,
                 {MHD_RC2PPre});
  pnr->QueueTask(&MHD::SendFlux, pmhd, MHD_SendFlux, "MHD_SendFlux", Task_Run,
                 {MHD_Flux});
  pnr->QueueTask(&MHD::RecvFlux, pmhd, MHD_RecvFlux, "MHD_RecvFlux", Task_Run,
                 {MHD_SendFlux});
  pnr->QueueTask(&MHD::SendE, pmhd, MHD_SendE, "MHD_SendE", Task_Run, {MHD_REdge});
  pnr->QueueTask(&MHD::RecvE, pmhd, MHD_RecvE, "MHD_RecvE", Task_Run, {MHD_SendE});
  pnr->QueueTask(&ResistiveDynGR::SendH, pr, MHD_RSendH, "MHD_RSendH", Task_Run,
                 {MHD_REdge});
  pnr->QueueTask(&ResistiveDynGR::RecvH, pr, MHD_RRecvH, "MHD_RRecvH", Task_Run,
                 {MHD_RSendH});
  pnr->QueueTask(&MHD::RKUpdate, pmhd, MHD_ExplRK, "MHD_ExplRK", Task_Run,
                 {MHD_RecvFlux});
  pnr->QueueTask(&MHD::CT, pmhd, MHD_CT, "MHD_CT", Task_Run, {MHD_RecvE, MHD_RecvFlux});
  pnr->QueueTask(&ResistiveDynGR::CTE, pr, MHD_RCTE, "MHD_RCTE", Task_Run,
                 {MHD_RRecvH, MHD_RecvFlux});

  // boundary exchange of U, B, E~
  pnr->QueueTask(&Self::ResistiveCoordTerms, this, MHD_RSrc, "MHD_RSrc", Task_Run,
                 {MHD_ExplRK});
  pnr->QueueTask(&MHD::RestrictU, pmhd, MHD_RestU, "MHD_RestU", Task_Run, {MHD_RSrc});
  pnr->QueueTask(&MHD::SendU, pmhd, MHD_SendU, "MHD_SendU", Task_Run, {MHD_RestU});
  pnr->QueueTask(&MHD::RecvU, pmhd, MHD_RecvU, "MHD_RecvU", Task_Run, {MHD_SendU});
  pnr->QueueTask(&ResistiveDynGR::ExcFreezeB, pr, MHD_RExcB, "MHD_RExcB", Task_Run,
                 {MHD_CT});
  pnr->QueueTask(&MHD::RestrictB, pmhd, MHD_RestB, "MHD_RestB", Task_Run, {MHD_RExcB});
  pnr->QueueTask(&MHD::SendB, pmhd, MHD_SendB, "MHD_SendB", Task_Run, {MHD_RestB});
  pnr->QueueTask(&MHD::RecvB, pmhd, MHD_RecvB, "MHD_RecvB", Task_Run, {MHD_SendB});
  pnr->QueueTask(&ResistiveDynGR::SyncSendE, pr, MHD_RSyncSE, "MHD_RSyncSE",
                 Task_Run, {MHD_RCTE});
  pnr->QueueTask(&ResistiveDynGR::SyncRecvE, pr, MHD_RSyncRE, "MHD_RSyncRE",
                 Task_Run, {MHD_RSyncSE});
  pnr->QueueTask(&ResistiveDynGR::SendE, pr, MHD_RSendE, "MHD_RSendE", Task_Run,
                 {MHD_RSyncRE});
  pnr->QueueTask(&ResistiveDynGR::RecvE, pr, MHD_RRecvE, "MHD_RRecvE", Task_Run,
                 {MHD_RSendE});
  pnr->QueueTask(&MHD::Prolongate, pmhd, MHD_Prolong, "MHD_Prolong", Task_Run,
                 {MHD_RecvB, MHD_RecvU, MHD_RRecvE});
  pnr->QueueTask(&MHD::ApplyPhysicalBCs, pmhd, MHD_BCS, "MHD_BCS", Task_Run,
                 {MHD_Prolong});
  pnr->QueueTask(&ResistiveDynGR::ApplyBCsE, pr, MHD_RBCsE, "MHD_RBCsE", Task_Run,
                 {MHD_Prolong});

  // implicit Ohmic step, E~ exchange, final c2p
  pnr->QueueTask(&Self::ResistiveImplicit, this, MHD_RImpl, "MHD_RImpl", Task_Run,
                 {MHD_BCS, MHD_RBCsE});
  pnr->QueueTask(&ResistiveDynGR::SendFBS, pr, MHD_RSendFB, "MHD_RSendFB", Task_Run,
                 {MHD_RImpl});
  pnr->QueueTask(&ResistiveDynGR::RecvFBS, pr, MHD_RRecvFB, "MHD_RRecvFB", Task_Run,
                 {MHD_RSendFB});
  pnr->QueueTask(&Self::ResistiveImplicitF, this, MHD_RImplF, "MHD_RImplF", Task_Run,
                 {MHD_RRecvFB});
  pnr->QueueTask(&ResistiveDynGR::SyncSendEI, pr, MHD_RSyncSEI, "MHD_RSyncSEI",
                 Task_Run, {MHD_RImplF});
  pnr->QueueTask(&ResistiveDynGR::SyncRecvEI, pr, MHD_RSyncREI, "MHD_RSyncREI",
                 Task_Run, {MHD_RSyncSEI});
  pnr->QueueTask(&ResistiveDynGR::SendEI, pr, MHD_RSendEI, "MHD_RSendEI", Task_Run,
                 {MHD_RSyncREI});
  pnr->QueueTask(&ResistiveDynGR::RecvEI, pr, MHD_RRecvEI, "MHD_RRecvEI", Task_Run,
                 {MHD_RSendEI});
  pnr->QueueTask(&ResistiveDynGR::ApplyBCsE, pr, MHD_RBCsEI, "MHD_RBCsEI", Task_Run,
                 {MHD_RRecvEI});
  pnr->QueueTask(&Self::ResistiveD4, this, MHD_RD4, "MHD_RD4", Task_Run, {MHD_RBCsEI});
  pnr->QueueTask(&ResistiveDynGR::RecvDoffStage, pr, MHD_RRecvDoff, "MHD_RRecvDoff",
                 Task_Run, {MHD_RD4});
  pnr->QueueTask(&Self::ConToPrim, this, MHD_C2P, "MHD_C2P", Task_Run, {MHD_RRecvDoff});
  pnr->QueueTask(&MHD::NewTimeStep, pmhd, MHD_Newdt, "MHD_Newdt", Task_Run, {MHD_C2P});

  pnr->QueueTask(&MHD::ClearSend, pmhd, MHD_ClearS, "MHD_ClearS", Task_End);
  pnr->QueueTask(&MHD::ClearRecv, pmhd, MHD_ClearR, "MHD_ClearR", Task_End);
  pnr->QueueTask(&ResistiveDynGR::ClearSend, pr, MHD_RClearS, "MHD_RClearS", Task_End);
  pnr->QueueTask(&ResistiveDynGR::ClearRecv, pr, MHD_RClearR, "MHD_RClearR", Task_End);
}

//----------------------------------------------------------------------------------------
template<class EOSPolicy, class ErrorPolicy>
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistivePre1(Driver *d, int stage) {
  if (stage == 1) ResistiveImplicitCell(d, -1);
  return TaskStatus::complete;
}

template<class EOSPolicy, class ErrorPolicy>
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistivePre1F(Driver *d, int stage) {
  if (stage == 1) ResistiveImplicitFace(d, -1);
  return TaskStatus::complete;
}

template<class EOSPolicy, class ErrorPolicy>
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistivePre2(Driver *d, int stage) {
  if (stage == 1) ResistiveImplicitCell(d, 0);
  return TaskStatus::complete;
}

template<class EOSPolicy, class ErrorPolicy>
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistivePre2F(Driver *d, int stage) {
  if (stage == 1) ResistiveImplicitFace(d, 0);
  return TaskStatus::complete;
}

template<class EOSPolicy, class ErrorPolicy>
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveD4Pre(Driver *d, int stage) {
  if (stage != 1) return TaskStatus::complete;
  ResistiveD4Split();
  if (presist->DoffActive(resistive::ResistiveDynGR::kDoffPre, stage)) {
    return presist->SendDoff(resistive::ResistiveDynGR::kDoffPre);
  }
  return TaskStatus::complete;
}

template<class EOSPolicy, class ErrorPolicy>
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveC2PPre(Driver *d, int stage) {
  if (stage == 1) {
    ResistiveC2P(false, 0);
    if (presist->EDOn()) ResistiveErrDiag(0, false);
    // S3-Q checkpoint after PR stage 2 (the last pre-implicit solve)
    if (presist->qc_mode == 2) presist->QCCheck(d, 2, false);
  }
  return TaskStatus::complete;
}

template<class EOSPolicy, class ErrorPolicy>
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveImplicit(Driver *d, int stage) {
  ResistiveImplicitCell(d, stage);
  return TaskStatus::complete;
}

template<class EOSPolicy, class ErrorPolicy>
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveImplicitF(Driver *d, int stage) {
  ResistiveImplicitFace(d, stage);
  return TaskStatus::complete;
}

template<class EOSPolicy, class ErrorPolicy>
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveD4(Driver *d, int stage) {
  ResistiveD4Split();
  if (presist->DoffActive(resistive::ResistiveDynGR::kDoffStage, stage)) {
    return presist->SendDoff(resistive::ResistiveDynGR::kDoffStage);
  }
  return TaskStatus::complete;
}

template<class EOSPolicy, class ErrorPolicy>
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveConToPrim(Driver *d, int stage) {
  if (stage == 0) {
    // driver initialisation (after the pgen and the U/B exchange): sync E~ ghosts
    presist->CheckConstantMetric();
    // item G (07 v2.17 §4.1): canonical duplicated E~ and B faces after the pgen (B
    // ghosts re-exchanged if B changed); a restart read is only checked
    if (presist->restarted) {
      presist->SyncDuplicated(resistive::ResistiveDynGR::kDupRestart);
    } else if (presist->SyncDuplicated(resistive::ResistiveDynGR::kDupInit)) {
      auto *pmhd = pmy_pack->pmhd;
      (void) pmhd->RestrictU(d, 0);
      (void) pmhd->RestrictB(d, 0);
      (void) pmhd->InitRecv(d, -1);
      (void) pmhd->SendU(d, 0);
      (void) pmhd->SendB(d, 0);
      (void) pmhd->ClearSend(d, -1);
      (void) pmhd->ClearRecv(d, -1);
      (void) pmhd->RecvU(d, 0);
      (void) pmhd->RecvB(d, 0);
      (void) pmhd->Prolongate(d, 0);
      (void) pmhd->ApplyPhysicalBCs(d, 0);
    }
    presist->ExchangeEBlocking();
    // the in-list c2p does the split and the F-A exchange as separate tasks (MHD_RD4,
    // MHD_RRecvDoff); here they run in place (also syncs the pgen/restart dE_c)
    ResistiveD4Split();
    if (presist->params.Offset()) presist->ExchangeDoffBlocking();
  }
  ResistiveC2P(stage > 0, (stage > 0) ? stage : -1);
  if (stage > 0 && presist->EDOn()) ResistiveErrDiag(stage, stage == d->nexp_stages);
  if (stage == 0) presist->RestoreRestartPrims();
  if (presist->Probing()) {
    resistive::ProbeFile f(presist->probe_base, pmy_pack, stage, "C");
    f.Add("u0", pmy_pack->pmhd->u0);
    f.Add("w0", pmy_pack->pmhd->w0);
    f.Add("temp", temperature);
    f.Add("emc", presist->emc);
    f.Add("cw", presist->cwork);
    if (presist->params.Offset()) f.Add("doff", presist->doff);
  }
  if (stage > 0 && presist->qc_mode > 0) {
    // S3-Q checkpoint after PR stage stage+2, or the step end (also GR2a(iii) fluxes)
    if (stage < d->nexp_stages) {
      if (presist->qc_mode == 2) presist->QCCheck(d, stage + 2, false);
    } else {
      presist->QCCheck(d, 0, true);
    }
  }
  if (stage == d->nexp_stages) {
    presist->MaybeWriteHist(pmy_pack->pmesh->time + pmy_pack->pmesh->dt,
                            pmy_pack->pmesh->ncycle + 1);
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! Step 3 R0: coordinate source terms after the explicit update (cf. MHD::MHDSrcTerms);
//! no-op on a uniform metric (Step 1/2 runs unchanged).

template<class EOSPolicy, class ErrorPolicy>
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveCoordTerms(Driver *d,
                                                                   int stage) {
  if (presist->uniform_metric) return TaskStatus::complete;
  const Real bdt = (d->beta[stage-1])*(pmy_pack->pmesh->dt);
  const int ng = pmy_pack->pmesh->mb_indcs.ng;
  if (ng == 2) {
    CoordSourceTotal<2>(eos.ps, pmy_pack, bdt, presist->emc, presist->exc,
                           presist->excise);
  } else if (ng == 3) {
    CoordSourceTotal<3>(eos.ps, pmy_pack, bdt, presist->emc, presist->exc,
                           presist->excise);
  } else {
    CoordSourceTotal<4>(eos.ps, pmy_pack, bdt, presist->emc, presist->exc,
                           presist->excise);
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! Tetrad MHLLC (default) or LF fluxes of (D, S_i, tau, D Y) with the EM stress included,
//! and the convective
//! charge current qflx on every face used by CTE (07 §2.2, §2.3).

template<class EOSPolicy, class ErrorPolicy>
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveFluxes(Driver *pdriver,
                                                               int stage) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const bool multi_d = pmy_pack->pmesh->multi_d;
  const bool three_d = pmy_pack->pmesh->three_d;
  const int act[3] = {1, multi_d ? 1 : 0, three_d ? 1 : 0};
  const int nmhd = pmy_pack->pmhd->nmhd;
  const int nscal = pmy_pack->pmhd->nscalars;
  auto &ps_ = eos.ps;
  const Real mb = ps_.GetEOS().GetBaryonMass();
  auto adm = pmy_pack->padm->adm;
  auto w0_ = pmy_pack->pmhd->w0;
  auto u0_ = pmy_pack->pmhd->u0;
  auto emc_ = presist->emc;
  DvceFaceFld4D<Real> bf = pmy_pack->pmhd->b0;
  DvceFaceFld4D<Real> ef = presist->e0;
  DvceFaceFld4D<Real> qf = presist->qflx;
  auto uflx = pmy_pack->pmhd->uflx;
  auto &mbsize = pmy_pack->pmb->mb_size;
  const bool rusanov = (presist->params.charge_flux == resistive::ChargeFlux::rusanov);
  const bool mhllc = (presist->params.rsolver == resistive::RSolver::mhllc);
  const bool excise = presist->excise;
  const bool xactive = excise && presist->params.exc_flux_active;
  auto exc = presist->exc;
  if (presist->Probing()) {
    resistive::ProbeFile f(presist->probe_base, pmy_pack, stage, "F");
    f.Add("u0", u0_);
    f.Add("w0", w0_);
    f.Add("temp", temperature);
    f.Add("emc", emc_);
    ProbeFace(&f, "e", ef);
    ProbeFace(&f, "b", bf);
  }

  for (int d = 0; d < 3; ++d) {
    if (!act[d]) continue;
    const int il = is, iu = (d == 0) ? ie+1 : ie;
    const int jl = js, ju = (d == 1) ? je+1 : je;
    const int kl = ks, ku = (d == 2) ? ke+1 : ke;
    par_for("resist_flux", DevExeSpace(), 0, nmb1, kl, ku, jl, ju, il, iu,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      const int cR[3] = {i, j, k};
      int cL[3] = {i, j, k};
      cL[d] -= 1;
      int cLL[3] = {cL[0], cL[1], cL[2]}, cRR[3] = {i, j, k};
      cLL[d] -= 1;
      cRR[d] += 1;

      resistive::PointMetric pm;
      resistive::ZeroMetric(pm);
      resistive::AddMetric(adm, m, cL[2], cL[1], cL[0], 0.5, pm);
      resistive::AddMetric(adm, m, cR[2], cR[1], cR[0], 0.5, pm);
      const Real sg = resistive::SqrtDet(pm.g);
      Real gu[NSPMETRIC];
      resistive::MetricInverse(pm.g, gu);

      // PLM (van Leer) to the face; A2: unsloped if the stencil touches an excised cell
      const bool xd = (excise && (exc(m, cLL[2], cLL[1], cLL[0]) == 1 ||
                                   exc(m, cL[2], cL[1], cL[0]) == 1 ||
                                   exc(m, cR[2], cR[1], cR[0]) == 1 ||
                                   exc(m, cRR[2], cRR[1], cRR[0]) == 1));
      Real wl[kNW], wr[kNW], eml[6], emr[6];
      const int nw = 5 + nscal;
      for (int n = 0; n < nw; ++n) {
        const int iv = (n < 5) ? n : nmhd + (n - 5);
        const Real qll = w0_(m, iv, cLL[2], cLL[1], cLL[0]);
        const Real ql = w0_(m, iv, cL[2], cL[1], cL[0]);
        const Real qr = w0_(m, iv, cR[2], cR[1], cR[0]);
        const Real qrr = w0_(m, iv, cRR[2], cRR[1], cRR[0]);
        wl[n] = xd ? ql : ql + 0.5*resistive::VanLeerSlope(ql - qll, qr - ql);
        wr[n] = xd ? qr : qr - 0.5*resistive::VanLeerSlope(qr - ql, qrr - qr);
      }
      for (int n = 0; n < 6; ++n) {
        const Real qll = emc_(m, n, cLL[2], cLL[1], cLL[0]);
        const Real ql = emc_(m, n, cL[2], cL[1], cL[0]);
        const Real qr = emc_(m, n, cR[2], cR[1], cR[0]);
        const Real qrr = emc_(m, n, cRR[2], cRR[1], cRR[0]);
        eml[n] = xd ? ql : ql + 0.5*resistive::VanLeerSlope(ql - qll, qr - ql);
        emr[n] = xd ? qr : qr - 0.5*resistive::VanLeerSlope(qr - ql, qrr - qr);
      }
      if (xactive && xd) {
        const bool xl = exc(m, cL[2], cL[1], cL[0]) == 1;
        const bool xr = exc(m, cR[2], cR[1], cR[0]) == 1;
        if (xl && !xr) {
          for (int n = 0; n < nw; ++n) wl[n] = wr[n];
          for (int n = 0; n < 6; ++n) eml[n] = emr[n];
        } else if (xr && !xl) {
          for (int n = 0; n < nw; ++n) wr[n] = wl[n];
          for (int n = 0; n < 6; ++n) emr[n] = eml[n];
        }
      }
      // face-normal E and B are the staggered face values
      Real en, bn;
      if (d == 0) {
        en = ef.x1f(m, k, j, i); bn = bf.x1f(m, k, j, i);
      } else if (d == 1) {
        en = ef.x2f(m, k, j, i); bn = bf.x2f(m, k, j, i);
      } else {
        en = ef.x3f(m, k, j, i); bn = bf.x3f(m, k, j, i);
      }
      eml[d] = emr[d] = en/sg;
      eml[3+d] = emr[3+d] = bn/sg;

      const Real a = fabs(pm.beta[d]) + pm.alpha*sqrt(resistive::InverseDiag(gu, d));
      Real flx[NCONS];
      if (mhllc) {
        Real priml[NPRIM], primr[NPRIM];
        SidePrim(ps_, mb, wl, nscal, priml);
        SidePrim(ps_, mb, wr, nscal, primr);
        resistive::MHLLCFace(ps_, pm.g, gu, sg, pm.alpha, pm.beta, d, priml, primr,
                             nscal, eml, emr, flx);
      } else {
        Real UL[NCONS], FL[NCONS], UR[NCONS], FR[NCONS];
        SideState(ps_, pm.g, sg, pm.alpha, pm.beta, d, mb, wl, nscal, eml, UL, FL);
        SideState(ps_, pm.g, sg, pm.alpha, pm.beta, d, mb, wr, nscal, emr, UR, FR);
        for (int n = 0; n < NCONS; ++n) {
          flx[n] = 0.5*sg*((FL[n] + FR[n]) - a*(UR[n] - UL[n]));
        }
      }
      auto &fx = (d == 0) ? uflx.x1f : ((d == 1) ? uflx.x2f : uflx.x3f);
      fx(m, IDN, k, j, i) = flx[CDN];
      fx(m, IM1, k, j, i) = flx[CSX];
      fx(m, IM2, k, j, i) = flx[CSY];
      fx(m, IM3, k, j, i) = flx[CSZ];
      fx(m, IEN, k, j, i) = flx[CTA];
      for (int n = 0; n < nscal; ++n) fx(m, nmhd + n, k, j, i) = flx[CYD + n];

      // convective charge current
      const Real idx1 = 1.0/mbsize.d_view(m).dx1;
      const Real idx2 = 1.0/mbsize.d_view(m).dx2;
      const Real idx3 = 1.0/mbsize.d_view(m).dx3;
      // A2: excised q~ is built from frozen faces and is never advected out; the
      // excised side of a face carries zero charge
      Real qL = CellCharge(ef, m, cL[2], cL[1], cL[0], idx1, idx2, idx3,
                           multi_d, three_d);
      Real qR = CellCharge(ef, m, cR[2], cR[1], cR[0], idx1, idx2, idx3,
                           multi_d, three_d);
      if (xd) {
        if (exc(m, cL[2], cL[1], cL[0]) == 1) qL = 0.0;
        if (exc(m, cR[2], cR[1], cR[0]) == 1) qR = 0.0;
      }
      Real qflux;
      if (rusanov) {
        Real ul[3], ur[3];
        for (int c = 0; c < 3; ++c) {
          ul[c] = w0_(m, IVX + c, cL[2], cL[1], cL[0]);
          ur[c] = w0_(m, IVX + c, cR[2], cR[1], cR[0]);
        }
        const Real vl = pm.alpha*ul[d]/sqrt(1.0 + resistive::Dot(pm.g, ul, ul))
                      - pm.beta[d];
        const Real vr = pm.alpha*ur[d]/sqrt(1.0 + resistive::Dot(pm.g, ur, ur))
                      - pm.beta[d];
        qflux = resistive::ChargeFluxRusanov(qL, vl, qR, vr, a);
      } else {
        qflux = resistive::ChargeFluxUpwind(flx[CDN], qL,
                                            u0_(m, IDN, cL[2], cL[1], cL[0]),
                                            qR, u0_(m, IDN, cR[2], cR[1], cR[0]));
      }
      if (d == 0) {
        qf.x1f(m, k, j, i) = qflux;
      } else if (d == 1) {
        qf.x2f(m, k, j, i) = qflux;
      } else {
        qf.x3f(m, k, j, i) = qflux;
      }
    });
  }

  // charge current through faces normal to inactive directions: cell value
  for (int d = 1; d < 3; ++d) {
    if (act[d]) continue;
    const int il = is, iu = ie;
    const int jl = js, ju = (d == 1) ? js+1 : je;
    const int kl = ks, ku = (d == 2) ? ks+1 : ke;
    par_for("resist_qflx_inactive", DevExeSpace(), 0, nmb1, kl, ku, jl, ju, il, iu,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      int c[3] = {i, j, k};
      c[d] = (d == 1) ? js : ks;
      resistive::PointMetric pm;
      resistive::LoadMetric(adm, m, c[2], c[1], c[0], pm);
      const Real idx1 = 1.0/mbsize.d_view(m).dx1;
      const Real idx2 = 1.0/mbsize.d_view(m).dx2;
      const Real idx3 = 1.0/mbsize.d_view(m).dx3;
      const Real q = CellCharge(ef, m, c[2], c[1], c[0], idx1, idx2, idx3,
                                multi_d, three_d);
      Real u[3];
      for (int a = 0; a < 3; ++a) u[a] = w0_(m, IVX + a, c[2], c[1], c[0]);
      const Real W = sqrt(1.0 + resistive::Dot(pm.g, u, u));
      const Real v = pm.alpha*u[d]/W - pm.beta[d];
      if (d == 1) {
        qf.x2f(m, k, j, i) = q*v;
      } else {
        qf.x3f(m, k, j, i) = q*v;
      }
    });
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! Implicit Ohmic step for ImEx stage istage = estage + 2 (IonNeutral::ImpRKUpdate form):
//! add the a_twid sources, then (estage < nexp) solve the cell problem for u^i by
//! Newton-Broyden (07 D5), update every face E~ by the closed form with the adjacent-cell
//! u (D2) and store R = (E~new - E~old)/(a_impl dt) in Driver::impl_src_e.

template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveImplicitCell(Driver *pdriver,
                                                               int estage) {
  const int istage = estage + 2;
  const bool probe = presist->Probing();
  if (probe) {
    auto *pmhd = pmy_pack->pmhd;
    resistive::ProbeFile f(presist->probe_base, pmy_pack, istage, "Ia");
    f.Add("u0", pmhd->u0);
    f.Add("w0", pmhd->w0);
    ProbeFace(&f, "e", presist->e0);
    ProbeFace(&f, "b", pmhd->b0);
    ProbeFace(&f, "f", pmhd->uflx);
    ProbeFace(&f, "q", presist->qflx);
    f.Add("ee1", pmhd->efld.x1e);
    f.Add("ee2", pmhd->efld.x2e);
    f.Add("ee3", pmhd->efld.x3e);
    f.Add("pedge", presist->pedge);
  }
  if (presist->excise) presist->QaccFaceSolve(false);
  presist->AddImexSources(pdriver, istage);
  if (presist->excise) presist->QaccFaceSolve(true);
  if (estage >= pdriver->nexp_stages) return;
  if (probe) {
    resistive::ProbeFile f(presist->probe_base, pmy_pack, istage, "Ib");
    f.Add("u0", pmy_pack->pmhd->u0);
    ProbeFace(&f, "e", presist->e0);
  }

  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int n1 = indcs.nx1 + 2*indcs.ng;
  const int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng) : 1;
  const int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng) : 1;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const int nmhd = pmy_pack->pmhd->nmhd;
  const int nscal = pmy_pack->pmhd->nscalars;
  auto &ps_ = eos.ps;
  const Real mb = ps_.GetEOS().GetBaryonMass();
  auto adm = pmy_pack->padm->adm;
  auto w0_ = pmy_pack->pmhd->w0;
  auto u0_ = pmy_pack->pmhd->u0;
  auto temp_ = temperature;
  auto cw = presist->cwork;
  DvceFaceFld4D<Real> bf = pmy_pack->pmhd->b0;
  DvceFaceFld4D<Real> ef = presist->e0;
  const resistive::Conductivity cond = presist->cond;
  const resistive::NewtonStats nstat = presist->newton;
  const Real tol = presist->params.newton_tol;
  const int maxit = presist->params.newton_maxit;
  const bool fallback =
      (presist->params.newton_fallback == resistive::NewtonFallback::lagged_v);
  const Real adt = pdriver->a_impl*(pmy_pack->pmesh->dt);
  resistive::CellSolveOptions opt;
  opt.form = (presist->params.implicit_residual == resistive::ImplicitResidual::momentum)
             ? resistive::kResidualMomentum : resistive::kResidualC2P;
  // 07 v2.8 §3.2.3 FA + blend (default since 07 v2.9)
  opt.blend = (presist->params.newton_fallback == resistive::NewtonFallback::blend);
  opt.floor_accept = presist->params.floor_accept;
  opt.floor_accept_tol = presist->params.floor_accept_tol;
  const bool proto = presist->params.Prototype();
  // 07 v2.10 §3.2.5: R = E_split = FaceAvg(E~)/sqrt(gamma) + dE_c in the cell solve
  const bool doffon = presist->params.Offset();
  const bool d4fail = doffon || (presist->params.d4 == resistive::D4Mode::resplit);
  auto doff_ = presist->doff;
  const resistive::ProtoLog plog = presist->plog;
  const int ncyc = pmy_pack->pmesh->ncycle;
  const bool dorfail = (ncyc < presist->params.fail_reason_cycles);
  const resistive::RFailCount rfail = presist->rfail;
  const bool rcen = presist->rfail_center_set;
  const Real rc0 = presist->rfail_center[0], rc1 = presist->rfail_center[1];
  const Real rc2 = presist->rfail_center[2];
  auto &mbsize = pmy_pack->pmb->mb_size;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  static_assert(resistive::kRFailReasons == resistive::kNReasons, "rfail reasons");
  const resistive::SigmaMHist hist = presist->hist;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, ks = indcs.ks;
  const int je = (indcs.nx2 > 1) ? indcs.je : js;
  const int ke = (indcs.nx3 > 1) ? indcs.ke : ks;
  auto pst = presist->pst;
  const bool excise = presist->excise;
  auto exc = presist->exc;
  const bool edon = presist->EDOn();
  auto ed_ = presist->ed;

  par_for("resist_impl_cell", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    resistive::PointMetric pm;
    resistive::LoadMetric(adm, m, k, j, i, pm);
    const Real sg = resistive::SqrtDet(pm.g);
    const Real isg = 1.0/sg;
    if (excise && exc(m, k, j, i) == 1) {
      // A2: no cell solve; u = 0 and sigma dt = 0 (the face solves use the active side)
      for (int a = 0; a < 3; ++a) {
        const Real ra = FaceAvg(ef, a, m, k, j, i)*isg;
        cw(m, resistive::kWU + a, k, j, i) = 0.0;
        cw(m, resistive::kWR + a, k, j, i) = ra;
        cw(m, resistive::kWB + a, k, j, i) = FaceAvg(bf, a, m, k, j, i)*isg;
        if (proto) cw(m, resistive::kWE + a, k, j, i) = ra;
      }
      cw(m, resistive::kWS, k, j, i) = 0.0;
      if (proto) cw(m, resistive::kWF, k, j, i) = 0.0;
      return;
    }
    Real gu[NSPMETRIC];
    resistive::MetricInverse(pm.g, gu);
    Real cons[NCONS];
    for (int n = 0; n < NCONS; ++n) cons[n] = 0.0;
    cons[CDN] = u0_(m, IDN, k, j, i)*isg;
    cons[CSX] = u0_(m, IM1, k, j, i)*isg;
    cons[CSY] = u0_(m, IM2, k, j, i)*isg;
    cons[CSZ] = u0_(m, IM3, k, j, i)*isg;
    cons[CTA] = u0_(m, IEN, k, j, i)*isg;
    for (int n = 0; n < nscal; ++n) cons[CYD + n] = u0_(m, nmhd + n, k, j, i)*isg;
    // R: face average (also the face solves' input via kWR); Rs: the cell solve's
    Real B[3], R[3], Rs[3], ug[3];
    for (int a = 0; a < 3; ++a) {
      B[a] = FaceAvg(bf, a, m, k, j, i)*isg;
      R[a] = FaceAvg(ef, a, m, k, j, i)*isg;
      Rs[a] = doffon ? R[a] + doff_(m, a, k, j, i) : R[a];
      ug[a] = w0_(m, IVX + a, k, j, i);
    }
    const Real sdt = cond(w0_(m, IDN, k, j, i)).par*pm.alpha*adt;
    Real prim[NPRIM], E[3];
    resistive::CellSolveResult res = resistive::ResistiveCellSolve(
        ps_, pm.g, gu, sdt, cons, B, Rs, ug, tol, maxit, fallback, prim, E, opt);
    nstat.Record(res.iterations, res.fallback, res.failed);
    if (probe) {
      // 07 v2.9 §3.2.4(e) items 2 and 4: ideal c2p W on the pre-solve totals
      Real cil[NCONS], pil[NPRIM], gd[NSPMETRIC], gi[NSPMETRIC];
      for (int n = 0; n < NCONS; ++n) cil[n] = cons[n];
      for (int n = 0; n < NPRIM; ++n) pil[n] = 0.0;
      for (int n = 0; n < NSPMETRIC; ++n) {
        gd[n] = pm.g[n];
        gi[n] = gu[n];
      }
      const Primitive::SolverResult ri = resistive::detail::IdealC2P(ps_, pil, cil, B,
                                                                     gd, gi);
      const Real uil[3] = {pil[PVX], pil[PVY], pil[PVZ]};
      const Real usl[3] = {prim[PVX], prim[PVY], prim[PVZ]};
      const int fl = (res.converged ? 1 : 0) | (res.fallback ? 2 : 0) |
                     (res.failed ? 4 : 0) | (res.floor ? 8 : 0) | (res.retry ? 16 : 0) |
                     (res.prestep_inadmissible ? 32 : 0) | (res.continued ? 64 : 0) |
                     (res.fa ? 128 : 0) | (res.fa_reject ? 256 : 0) |
                     (res.blend ? 512 : 0) | (res.il ? 1024 : 0) |
                     (res.il_floor ? 2048 : 0) | (res.keep ? 4096 : 0);
      pst(m, resistive::kPReason, k, j, i) = static_cast<Real>(res.reason);
      pst(m, resistive::kPFlags, k, j, i) = static_cast<Real>(fl);
      pst(m, resistive::kPIter, k, j, i) = static_cast<Real>(res.iterations);
      pst(m, resistive::kPWIL, k, j, i) = sqrt(1.0 + resistive::Dot(pm.g, uil, uil));
      pst(m, resistive::kPILErr, k, j, i) = static_cast<Real>(static_cast<int>(ri.error));
      pst(m, resistive::kPWSol, k, j, i) = res.failed ? -1.0
                                         : sqrt(1.0 + resistive::Dot(pm.g, usl, usl));
      for (int a = 0; a < 3; ++a) pst(m, resistive::kPE + a, k, j, i) = E[a];
    }
    if (i >= is && i <= ie && j >= js && j <= je && k >= ks && k <= ke) {
      // b^2/(rho h) from the solved state, or from the pre-solve w0, T and E~ if failed
      Real hp[NPRIM], eh[3];
      for (int n = 0; n < NPRIM; ++n) hp[n] = prim[n];
      for (int a = 0; a < 3; ++a) eh[a] = E[a];
      if (res.failed) {
        hp[PRH] = w0_(m, IDN, k, j, i)/mb;
        hp[PTM] = temp_(m, 0, k, j, i);
        for (int n = 0; n < nscal; ++n) hp[PYF + n] = w0_(m, nmhd + n, k, j, i);
        for (int a = 0; a < 3; ++a) {
          hp[PVX + a] = ug[a];
          eh[a] = Rs[a];
        }
      }
      const Real rho = hp[PRH]*mb;
      const Real rhoh = rho*ps_.GetEOS().GetEnthalpy(hp[PRH], hp[PTM], &hp[PYF]);
      const int bs = resistive::SigmaMHist::Bin(resistive::Dot(pm.g, B, B), rho);
      const int bm = resistive::SigmaMHist::Bin(
          resistive::ComovingB2(pm.g, sg, &hp[PVX], eh, B), rhoh);
      hist.Add(bs, bm, resistive::kHCells);
      if (res.converged) hist.Add(bs, bm, resistive::kHConverged);
      if (res.retry) hist.Add(bs, bm, resistive::kHRetry);
      if (res.fallback) hist.Add(bs, bm, resistive::kHFallback);
      if (res.prestep_inadmissible) hist.Add(bs, bm, resistive::kHPrestep);
      if (res.floor) hist.Add(bs, bm, resistive::kHFloor);
      if (res.continued) hist.Add(bs, bm, resistive::kHContinued);
      if (res.fa) hist.Add(bs, bm, resistive::kHFA);
      if (res.fa_reject) hist.Add(bs, bm, resistive::kHFAReject);
      if (res.blend) hist.Add(bs, bm, resistive::kHBlend);
      if (res.il) hist.Add(bs, bm, resistive::kHIL);
      if (res.il_floor) hist.Add(bs, bm, resistive::kHILFloor);
      if (res.keep) hist.Add(bs, bm, resistive::kHKeep);
      if (edon) {
        // error-policy diagnostic (output only)
        ed_(m, resistive::kESolve, k, j, i) += 1.0;
        if (res.converged) ed_(m, resistive::kEConv, k, j, i) += 1.0;
        if (res.retry) ed_(m, resistive::kERetry, k, j, i) += 1.0;
        if (res.continued) ed_(m, resistive::kECont, k, j, i) += 1.0;
        if (res.prestep_inadmissible) ed_(m, resistive::kEPrestep, k, j, i) += 1.0;
        if (res.floor) ed_(m, resistive::kEFloor, k, j, i) += 1.0;
        if (res.fa) ed_(m, resistive::kEFA, k, j, i) += 1.0;
        if (res.fa_reject) ed_(m, resistive::kEFARej, k, j, i) += 1.0;
        if (res.blend) ed_(m, resistive::kEBlend, k, j, i) += 1.0;
        if (res.il) ed_(m, resistive::kEIL, k, j, i) += 1.0;
        if (res.il_floor) ed_(m, resistive::kEILFloor, k, j, i) += 1.0;
        if (res.failed) ed_(m, resistive::kEFailed, k, j, i) += 1.0;
        if (res.keep) ed_(m, resistive::kEKeep, k, j, i) += 1.0;
        if (res.fallback) ed_(m, resistive::kEFallback, k, j, i) += 1.0;
        ed_(m, resistive::kESBits, k, j, i) = static_cast<Real>(
            (res.converged ? 1 : 0) | (res.fallback ? 2 : 0) | (res.failed ? 4 : 0) |
            (res.floor ? 8 : 0) | (res.retry ? 16 : 0) |
            (res.prestep_inadmissible ? 32 : 0) | (res.continued ? 64 : 0) |
            (res.fa ? 128 : 0) | (res.fa_reject ? 256 : 0) | (res.blend ? 512 : 0) |
            (res.il ? 1024 : 0) | (res.il_floor ? 2048 : 0) | (res.keep ? 4096 : 0) |
            (res.reason << 13));
      }
      if (res.fa_deficit >= 0.0) plog.Add(resistive::kLogFADeficit, bm, res.fa_deficit);
      if (dorfail && res.reason != resistive::kReasonNone) {
        int rb = 0;
        if (rcen) {
          const Real x = CellCenterX(i - is, nx1, mbsize.d_view(m).x1min,
                                     mbsize.d_view(m).x1max) - rc0;
          const Real y = (nx2 > 1) ? CellCenterX(j - js, nx2, mbsize.d_view(m).x2min,
                                                  mbsize.d_view(m).x2max) - rc1 : 0.0;
          const Real z = (nx3 > 1) ? CellCenterX(k - ks, nx3, mbsize.d_view(m).x3min,
                                                  mbsize.d_view(m).x3max) - rc2 : 0.0;
          const Real rr = sqrt(x*x + y*y + z*z)/mbsize.d_view(m).dx1;
          rb = (rr < static_cast<Real>(resistive::kRFailRBins - 1))
               ? static_cast<int>(rr) : resistive::kRFailRBins - 1;
        }
        rfail.Add(res.reason, rb);
      }
    }
    Real u[3] = {ug[0], ug[1], ug[2]};
    if (!res.failed) {
      for (int a = 0; a < 3; ++a) u[a] = prim[PVX + a];
      w0_(m, IDN, k, j, i) = prim[PRH]*mb;
      w0_(m, IVX, k, j, i) = prim[PVX];
      w0_(m, IVY, k, j, i) = prim[PVY];
      w0_(m, IVZ, k, j, i) = prim[PVZ];
      w0_(m, IPR, k, j, i) = prim[PPR];
      for (int n = 0; n < nscal; ++n) w0_(m, nmhd + n, k, j, i) = prim[PYF + n];
      temp_(m, 0, k, j, i) = prim[PTM];
    }
    for (int a = 0; a < 3; ++a) {
      cw(m, resistive::kWU + a, k, j, i) = u[a];
      cw(m, resistive::kWR + a, k, j, i) = R[a];
      cw(m, resistive::kWB + a, k, j, i) = B[a];
    }
    cw(m, resistive::kWS, k, j, i) = sdt;
    if (proto) {
      // flag + cell E for ResistiveC2P (07 v2.8 §3.2.3(d)): FA and blend/IL cells
      const bool flg = res.fa || res.blend || res.il;
      cw(m, resistive::kWF, k, j, i) = static_cast<Real>(
          resistive::kFlagSolved + (flg ? resistive::kFlagFallback : 0) +
          ((d4fail && res.failed) ? resistive::kFlagFailed : 0));
      for (int a = 0; a < 3; ++a) {
        cw(m, resistive::kWE + a, k, j, i) = res.failed ? Rs[a] : E[a];
      }
    }
  });
  if (dorfail) presist->WriteRFail(ncyc + 1, istage);
}

//----------------------------------------------------------------------------------------
//! Face solves of an implicit step, after the F-B exchange of the cell-solve tuple
//! (07 v2.15 §3.2.5(d')): E~ on every face from the two adjacent cells' kWU/kWB/kWR/kWS.

template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveImplicitFace(Driver *pdriver,
                                                               int estage) {
  if (estage >= pdriver->nexp_stages) return;
  const int istage = estage + 2;
  const bool probe = presist->Probing();
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int n1 = indcs.nx1 + 2*indcs.ng;
  const int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng) : 1;
  const int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng) : 1;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  auto adm = pmy_pack->padm->adm;
  auto w0_ = pmy_pack->pmhd->w0;
  auto temp_ = temperature;
  auto cw = presist->cwork;
  DvceFaceFld4D<Real> bf = pmy_pack->pmhd->b0;
  DvceFaceFld4D<Real> ef = presist->e0;
  const Real adt = pdriver->a_impl*(pmy_pack->pmesh->dt);
  auto rs = pdriver->impl_src_e;
  const int s = istage - 1;
  const int nn[3] = {n1, n2, n3};
  const bool excise = presist->excise;
  auto exc = presist->exc;
  if (excise) presist->QaccFaceSolve(false);
  // S3-Q / GR2a(iii): Ohmic face current of this implicit stage, before E~ is written
  if (presist->qc_mode > 0) presist->QCOhm(pdriver, s);
  for (int d = 0; d < 3; ++d) {
    const int iu = (d == 0) ? n1 : n1-1;
    const int ju = (d == 1) ? n2 : n2-1;
    const int ku = (d == 2) ? n3 : n3-1;
    par_for("resist_impl_face", DevExeSpace(), 0, nmb1, 0, ku, 0, ju, 0, iu,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      int cL[3] = {i, j, k}, cR[3] = {i, j, k};
      cL[d] = (cL[d] - 1 < 0) ? 0 : cL[d] - 1;
      cR[d] = (cR[d] > nn[d] - 1) ? nn[d] - 1 : cR[d];
      if (excise) {
        // A2: frozen between two excised cells; one-sided (active side) next to one
        const bool xl = exc(m, cL[2], cL[1], cL[0]) == 1;
        const bool xr = exc(m, cR[2], cR[1], cR[0]) == 1;
        if (xl && xr) {
          rs(s, m, d, k, j, i) = 0.0;
          return;
        }
      }
      resistive::PointMetric pm;
      resistive::ZeroMetric(pm);
      resistive::AddMetric(adm, m, cL[2], cL[1], cL[0], 0.5, pm);
      resistive::AddMetric(adm, m, cR[2], cR[1], cR[0], 0.5, pm);
      const Real sg = resistive::SqrtDet(pm.g);
      if (excise) {
        // face metric from both cells; cell data from the active side only
        const bool xl = exc(m, cL[2], cL[1], cL[0]) == 1;
        const bool xr = exc(m, cR[2], cR[1], cR[0]) == 1;
        if (xl) {
          for (int c = 0; c < 3; ++c) cL[c] = cR[c];
        } else if (xr) {
          for (int c = 0; c < 3; ++c) cR[c] = cL[c];
        }
      }
      Real ul[3], ur[3], B[3], R[3];
      for (int a = 0; a < 3; ++a) {
        ul[a] = cw(m, resistive::kWU + a, cL[2], cL[1], cL[0]);
        ur[a] = cw(m, resistive::kWU + a, cR[2], cR[1], cR[0]);
        B[a] = 0.5*(cw(m, resistive::kWB + a, cL[2], cL[1], cL[0]) +
                    cw(m, resistive::kWB + a, cR[2], cR[1], cR[0]));
        R[a] = 0.5*(cw(m, resistive::kWR + a, cL[2], cL[1], cL[0]) +
                    cw(m, resistive::kWR + a, cR[2], cR[1], cR[0]));
      }
      // each side keeps its own sigma (07 §3.2 step 2 with sigma(rho), Step 1b)
      const Real sdtl = cw(m, resistive::kWS, cL[2], cL[1], cL[0]);
      const Real sdtr = cw(m, resistive::kWS, cR[2], cR[1], cR[0]);
      auto &ex = (d == 0) ? ef.x1f : ((d == 1) ? ef.x2f : ef.x3f);
      auto &bx = (d == 0) ? bf.x1f : ((d == 1) ? bf.x2f : bf.x3f);
      const Real eold = ex(m, k, j, i);
      R[d] = eold/sg;
      B[d] = bx(m, k, j, i)/sg;
      Real E[3];
      resistive::OhmicFaceE(pm.g, sg, sdtl, sdtr, ul, ur, B, R, E);
      const Real enew = sg*E[d];
      rs(s, m, d, k, j, i) = (enew - eold)/adt;
      ex(m, k, j, i) = enew;
    });
  }
  if (excise) presist->QaccFaceSolve(true);
  if (probe) {
    resistive::ProbeFile f(presist->probe_base, pmy_pack, istage, "Ic");
    f.Add("pst", presist->pst);
    f.Add("cw", cw);
    f.Add("w0", w0_);
    f.Add("temp", temp_);
    ProbeFace(&f, "e", ef);
  }
}

//----------------------------------------------------------------------------------------
//! d4 split after a cell solve (07 v2.10 §3.2.5): sets dE_c on active cells (offset,
//! offset_emc; the ghosts follow from the F-A exchange) or re-splits u0 (resplit).
//! No-op for the other resistive_d4 keys.

template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveD4Split() {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int n1 = indcs.nx1 + 2*indcs.ng;
  const int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng) : 1;
  const int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng) : 1;
  const int nmb = pmy_pack->nmb_thispack;
  const int nmhd = pmy_pack->pmhd->nmhd;
  const int nscal = pmy_pack->pmhd->nscalars;
  auto &ps_ = eos.ps;
  const Real mb = ps_.GetEOS().GetBaryonMass();
  auto adm = pmy_pack->padm->adm;
  auto w0_ = pmy_pack->pmhd->w0;
  auto u0_ = pmy_pack->pmhd->u0;
  auto bcc_ = pmy_pack->pmhd->bcc0;
  auto temp_ = temperature;
  auto emc_ = presist->emc;
  DvceFaceFld4D<Real> bf = pmy_pack->pmhd->b0;
  DvceFaceFld4D<Real> ef = presist->e0;
  const int nkji = n3*n2*n1, nji = n2*n1;
  const resistive::SigmaMHist hist = presist->hist;
  // 07 v2.8 §3.2.3(d) prototype: flagged cells (and every solved cell under
  // resistive_d4 = keep) keep their implicit-step fluid state; eps_D4 is logged
  const bool proto = presist->params.Prototype();
  const bool d4keep = (presist->params.d4 == resistive::D4Mode::keep);
  // 07 v2.10 §3.2.5: the fluid split uses E_split = FaceAvg(E~)/sqrt(gamma) + dE_c, with
  // dE_c = E_solve - FaceAvg(E~)/sqrt(gamma) set here after each cell solve (0 where the
  // solve hard-failed). offset_emc also puts E_split into emc. resplit (comparison arm):
  // after a solve, u0 += EM(E_face) - EM(E_solve) at fixed fluid.
  const bool doffon = presist->params.Offset();
  const bool emcsplit = (presist->params.d4 == resistive::D4Mode::offset_emc);
  const bool resplit = (presist->params.d4 == resistive::D4Mode::resplit);
  auto doff_ = presist->doff;
  Kokkos::View<Real, DevMemSpace> rde;
  if (resplit) rde = Kokkos::View<Real, DevMemSpace>("resist_resplit_de");
  auto &mbsize = pmy_pack->pmb->mb_size;
  const bool multi_d = (indcs.nx2 > 1), three_d = (indcs.nx3 > 1);
  const resistive::ProtoLog plog = presist->plog;
  auto cw = presist->cwork;
  const Real sigmax = presist->params.sigma_max;
  const bool ceiling = (sigmax < 0.1*std::numeric_limits<float>::max());
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, ks = indcs.ks;
  const int je = (indcs.nx2 > 1) ? indcs.je : js;
  const int ke = (indcs.nx3 > 1) ? indcs.ke : ks;

  if (doffon || resplit) {
    // set dE_c after a cell solve (0 where it hard-failed), or re-split u0 (resplit)
    const int nmb1 = nmb - 1;
    par_for("resist_d4split", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      const int flag = static_cast<int>(cw(m, resistive::kWF, k, j, i));
      if ((flag & resistive::kFlagSolved) == 0) return;
      const bool sfailed = (flag & resistive::kFlagFailed) != 0;
      resistive::PointMetric pm;
      resistive::LoadMetric(adm, m, k, j, i, pm);
      const Real sg = resistive::SqrtDet(pm.g);
      const Real isg = 1.0/sg;
      Real Ef[3], Es[3], B[3];
      for (int a = 0; a < 3; ++a) {
        B[a] = FaceAvg(bf, a, m, k, j, i)*isg;
        Ef[a] = FaceAvg(ef, a, m, k, j, i)*isg;
        Es[a] = cw(m, resistive::kWE + a, k, j, i);
      }
      if (doffon) {
        // F-A (07 v2.14 §4.1 item F): active cells only; ghosts come from the exchange
        if (i < is || i > ie || j < js || j > je || k < ks || k > ke) return;
        for (int a = 0; a < 3; ++a) doff_(m, a, k, j, i) = sfailed ? 0.0 : Es[a] - Ef[a];
        return;
      }
      if (sfailed) return;
      Real ss_em[3], es_em, sf_em[3], ef_em;
      resistive::EMParts(pm.g, sg, Es, B, ss_em, es_em);
      resistive::EMParts(pm.g, sg, Ef, B, sf_em, ef_em);
      u0_(m, IM1, k, j, i) += (sf_em[0] - ss_em[0])*sg;
      u0_(m, IM2, k, j, i) += (sf_em[1] - ss_em[1])*sg;
      u0_(m, IM3, k, j, i) += (sf_em[2] - ss_em[2])*sg;
      u0_(m, IEN, k, j, i) += (ef_em - es_em)*sg;
      if (i >= is && i <= ie && j >= js && j <= je && k >= ks && k <= ke) {
        Real dv = mbsize.d_view(m).dx1;
        if (multi_d) dv *= mbsize.d_view(m).dx2;
        if (three_d) dv *= mbsize.d_view(m).dx3;
        Kokkos::atomic_add(&rde(), (ef_em - es_em)*sg*dv);
      }
    });
  }

  if (resplit) {
    Real h = 0.0;
    Kokkos::deep_copy(h, rde);
    presist->resplit_de += h;
  }
}

//----------------------------------------------------------------------------------------
//! Final resistive c2p on all cells (07 D4): E = face average of E~/sqrt(gamma), remove
//! the EM part from (S_i, tau), hydro c2p with B = 0. Sets w0, temperature, bcc0 and emc.

template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveC2P(const bool record,
                                                     const int pstage) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int n1 = indcs.nx1 + 2*indcs.ng;
  const int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng) : 1;
  const int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng) : 1;
  const int nmb = pmy_pack->nmb_thispack;
  const int nmhd = pmy_pack->pmhd->nmhd;
  const int nscal = pmy_pack->pmhd->nscalars;
  auto &ps_ = eos.ps;
  const Real mb = ps_.GetEOS().GetBaryonMass();
  auto adm = pmy_pack->padm->adm;
  auto w0_ = pmy_pack->pmhd->w0;
  auto u0_ = pmy_pack->pmhd->u0;
  auto bcc_ = pmy_pack->pmhd->bcc0;
  auto temp_ = temperature;
  auto emc_ = presist->emc;
  DvceFaceFld4D<Real> bf = pmy_pack->pmhd->b0;
  DvceFaceFld4D<Real> ef = presist->e0;
  const int nkji = n3*n2*n1, nji = n2*n1;
  const resistive::SigmaMHist hist = presist->hist;
  // 07 v2.8 §3.2.3(d) prototype: flagged cells (and every solved cell under
  // resistive_d4 = keep) keep their implicit-step fluid state; eps_D4 is logged
  const bool proto = presist->params.Prototype();
  const bool d4keep = (presist->params.d4 == resistive::D4Mode::keep);
  // 07 v2.10 §3.2.5: the fluid split uses E_split = FaceAvg(E~)/sqrt(gamma) + dE_c, with
  // dE_c = E_solve - FaceAvg(E~)/sqrt(gamma) set here after each cell solve (0 where the
  // solve hard-failed). offset_emc also puts E_split into emc. resplit (comparison arm):
  // after a solve, u0 += EM(E_face) - EM(E_solve) at fixed fluid.
  const bool doffon = presist->params.Offset();
  const bool emcsplit = (presist->params.d4 == resistive::D4Mode::offset_emc);
  const bool resplit = (presist->params.d4 == resistive::D4Mode::resplit);
  auto doff_ = presist->doff;
  auto &mbsize = pmy_pack->pmb->mb_size;
  const bool multi_d = (indcs.nx2 > 1), three_d = (indcs.nx3 > 1);
  const resistive::ProtoLog plog = presist->plog;
  auto cw = presist->cwork;
  const Real sigmax = presist->params.sigma_max;
  const bool ceiling = (sigmax < 0.1*std::numeric_limits<float>::max());
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, ks = indcs.ks;
  const int je = (indcs.nx2 > 1) ? indcs.je : js;
  const int ke = (indcs.nx3 > 1) ? indcs.ke : ks;

  if (presist->Probing() && pstage >= 0) {
    // 07 v2.10 §3.2.5: c2p input (totals, solve flags and E, E~, dE_c) to log the
    // admissibility of the fluid split with E_split and with FaceAvg(E~)
    resistive::ProbeFile f(presist->probe_base, pmy_pack, (pstage > 0) ? pstage : 1,
                           (pstage > 0) ? "P" : "Ppre");
    f.Add("u0", u0_);
    f.Add("cw", cw);
    ProbeFace(&f, "e", ef);
    ProbeFace(&f, "b", bf);
    if (doffon) f.Add("doff", doff_);
  }

  // A2: excised cells are reset to the excision state (v = 0) with the current E, B
  const bool excise = presist->excise;
  auto exc = presist->exc;
  const Real dexc = excise ? pmy_pack->pcoord->coord_data.dexcise : 0.0;
  const Real texc = excise ? pmy_pack->pcoord->coord_data.texcise : 0.0;

  // error-policy diagnostic (output only): c2p outcome counts and conserved corrections
  const bool edon = presist->EDOn() && pstage >= 0;
  auto ed_ = presist->ed;
  auto edg_ = presist->edg;

  int nerr = 0;
  Kokkos::parallel_reduce("resist_c2p", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
  KOKKOS_LAMBDA(const int idx, int &sumerr) {
    const int m = idx/nkji;
    int r = idx - m*nkji;
    const int k = r/nji;
    r -= k*nji;
    const int j = r/n1;
    const int i = r - j*n1;
    resistive::PointMetric pm;
    resistive::LoadMetric(adm, m, k, j, i, pm);
    const Real sg = resistive::SqrtDet(pm.g);
    const Real isg = 1.0/sg;
    Real gu[NSPMETRIC];
    resistive::MetricInverse(pm.g, gu);
    Real E[3], B[3], bcc[3];
    for (int a = 0; a < 3; ++a) {
      bcc[a] = FaceAvg(bf, a, m, k, j, i);
      B[a] = bcc[a]*isg;
      E[a] = FaceAvg(ef, a, m, k, j, i)*isg;
    }
    if (doffon) {
      for (int a = 0; a < 3; ++a) E[a] += doff_(m, a, k, j, i);
    }
    Real s_em[3], e_em;
    resistive::EMParts(pm.g, sg, E, B, s_em, e_em);
    Real cons[NCONS], prim[NPRIM];
    for (int n = 0; n < NCONS; ++n) cons[n] = 0.0;
    for (int n = 0; n < NPRIM; ++n) prim[n] = 0.0;
    cons[CDN] = u0_(m, IDN, k, j, i)*isg;
    cons[CSX] = u0_(m, IM1, k, j, i)*isg - s_em[0];
    cons[CSY] = u0_(m, IM2, k, j, i)*isg - s_em[1];
    cons[CSZ] = u0_(m, IM3, k, j, i)*isg - s_em[2];
    cons[CTA] = u0_(m, IEN, k, j, i)*isg - e_em;
    for (int n = 0; n < nscal; ++n) cons[CYD + n] = u0_(m, nmhd + n, k, j, i)*isg;
    Real bz[NMAG] = {0.0, 0.0, 0.0};
    Real g[NSPMETRIC];
    for (int n = 0; n < NSPMETRIC; ++n) g[n] = pm.g[n];
    int flag = 0;
    if (proto) {
      flag = static_cast<int>(cw(m, resistive::kWF, k, j, i));
      cw(m, resistive::kWF, k, j, i) = 0.0;
    }
    const bool edact = edon && i >= is && i <= ie && j >= js && j <= je && k >= ks &&
                       k <= ke;
    const Real edv = edact ? mbsize.d_view(m).dx1*(multi_d ? mbsize.d_view(m).dx2 : 1.0)*
                             (three_d ? mbsize.d_view(m).dx3 : 1.0) : 0.0;
    Real edold[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    if (edact) {
      edold[0] = u0_(m, IDN, k, j, i);
      edold[1] = u0_(m, IM1, k, j, i);
      edold[2] = u0_(m, IM2, k, j, i);
      edold[3] = u0_(m, IM3, k, j, i);
      edold[4] = u0_(m, IEN, k, j, i);
    }
    if (excise && exc(m, k, j, i) == 1) {
      prim[PRH] = dexc/mb;
      prim[PTM] = texc;
      for (int n = 0; n < nscal; ++n) prim[PYF + n] = w0_(m, nmhd + n, k, j, i);
      prim[PPR] = ps_.GetEOS().GetPressure(prim[PRH], prim[PTM], &prim[PYF]);
      ps_.PrimToCon(prim, cons, bz, g);
      w0_(m, IDN, k, j, i) = dexc;
      w0_(m, IVX, k, j, i) = 0.0;
      w0_(m, IVY, k, j, i) = 0.0;
      w0_(m, IVZ, k, j, i) = 0.0;
      w0_(m, IPR, k, j, i) = prim[PPR];
      temp_(m, 0, k, j, i) = texc;
      for (int a = 0; a < 3; ++a) {
        bcc_(m, a, k, j, i) = bcc[a];
        emc_(m, resistive::kEX + a, k, j, i) =
            (doffon && !emcsplit) ? E[a] - doff_(m, a, k, j, i) : E[a];
        emc_(m, resistive::kBX + a, k, j, i) = B[a];
      }
      u0_(m, IDN, k, j, i) = cons[CDN]*sg;
      u0_(m, IM1, k, j, i) = (cons[CSX] + s_em[0])*sg;
      u0_(m, IM2, k, j, i) = (cons[CSY] + s_em[1])*sg;
      u0_(m, IM3, k, j, i) = (cons[CSZ] + s_em[2])*sg;
      u0_(m, IEN, k, j, i) = (cons[CTA] + e_em)*sg;
      for (int n = 0; n < nscal; ++n) u0_(m, nmhd + n, k, j, i) = cons[CYD + n]*sg;
      if (edact) {
        ed_(m, resistive::kEExc, k, j, i) += 1.0;
        ed_(m, resistive::kECode, k, j, i) = resistive::kECExcised;
        const int o = resistive::kGOffCorr + resistive::kGCExc*resistive::kGCStat;
        Kokkos::atomic_add(&edg_(o + resistive::kGCn), 1.0);
        Kokkos::atomic_add(&edg_(o + resistive::kGCdD),
                           (u0_(m, IDN, k, j, i) - edold[0])*edv);
        for (int a = 0; a < 3; ++a) {
          Kokkos::atomic_add(&edg_(o + resistive::kGCdS + a),
                             (u0_(m, IM1 + a, k, j, i) - edold[1 + a])*edv);
        }
        Kokkos::atomic_add(&edg_(o + resistive::kGCdT),
                           (u0_(m, IEN, k, j, i) - edold[4])*edv);
      }
      return;
    }
    const bool solved = (flag & resistive::kFlagSolved) != 0;
    const bool flagged = (flag & resistive::kFlagFallback) != 0;
    const bool keepst = solved && (flagged || d4keep);
    Primitive::SolverResult res;
    if (keepst) {
      // the implicit step's state: w0/temperature as the solve left them
      res.error = Primitive::Error::SUCCESS;
      res.iterations = 0;
      res.cons_floor = res.prim_floor = res.cons_adjusted = false;
      prim[PRH] = w0_(m, IDN, k, j, i)/mb;
      prim[PVX] = w0_(m, IVX, k, j, i);
      prim[PVY] = w0_(m, IVY, k, j, i);
      prim[PVZ] = w0_(m, IVZ, k, j, i);
      prim[PPR] = w0_(m, IPR, k, j, i);
      prim[PTM] = temp_(m, 0, k, j, i);
      for (int n = 0; n < nscal; ++n) prim[PYF + n] = w0_(m, nmhd + n, k, j, i);
    } else {
      res = ps_.ConToPrim(prim, cons, bz, g, gu);
    }
    if (res.error != Primitive::Error::SUCCESS) sumerr++;
    // sigma_M ceiling (decision 10 A): add fluid mass at fixed u, T, Y; E~, B~ untouched
    const Real b2 = resistive::Dot(pm.g, B, B);
    bool ceil_on = false;
    if (ceiling && prim[PRH]*mb < b2/sigmax) {
      ceil_on = true;
      Real Y[MAX_SPECIES] = {0.0};
      for (int n = 0; n < nscal; ++n) Y[n] = prim[PYF + n];
      prim[PRH] = b2/(sigmax*mb);
      prim[PPR] = ps_.GetEOS().GetPressure(prim[PRH], prim[PTM], Y);
      ps_.PrimToCon(prim, cons, bz, g);
      res.cons_adjusted = true;
    }
    if (record && i >= is && i <= ie && j >= js && j <= je && k >= ks && k <= ke) {
      const Real rho = prim[PRH]*mb;
      const Real rhoh = rho*ps_.GetEOS().GetEnthalpy(prim[PRH], prim[PTM], &prim[PYF]);
      const int bs = resistive::SigmaMHist::Bin(b2, rho);
      const int bm = resistive::SigmaMHist::Bin(
          resistive::ComovingB2(pm.g, sg, &prim[PVX], E, B), rhoh);
      if (ceil_on) hist.Add(bs, bm, resistive::kHCeiling);
      if (resistive::Dot(pm.g, E, E) > b2) hist.Add(bs, bm, resistive::kHEgtB);
      if (solved) {
        Real de[3];
        for (int a = 0; a < 3; ++a) {
          // eps_D4 is against the face average (E - dE_c under offset|offset_emc)
          de[a] = (doffon ? E[a] - doff_(m, a, k, j, i) : E[a])
                  - cw(m, resistive::kWE + a, k, j, i);
        }
        const Real eps = sqrt(fmax(resistive::Dot(pm.g, de, de), 0.0))/sqrt(b2);
        plog.Add(flagged ? resistive::kLogEpsFlagged : resistive::kLogEpsUnflagged, bm,
                 eps);
        // A2 layer log: |E - E_solve|/|B| at Chebyshev distance 1-2 from the excision
        if (excise && exc(m, k, j, i) == 2) plog.Add(resistive::kLogExcLayer, bm, eps);
      }
      if (doffon) {
        Real dc[3];
        for (int a = 0; a < 3; ++a) dc[a] = doff_(m, a, k, j, i);
        plog.Add(resistive::kLogDoff, bm,
                 sqrt(fmax(resistive::Dot(pm.g, dc, dc), 0.0))/sqrt(b2));
      }
    }
    w0_(m, IDN, k, j, i) = prim[PRH]*mb;
    w0_(m, IVX, k, j, i) = prim[PVX];
    w0_(m, IVY, k, j, i) = prim[PVY];
    w0_(m, IVZ, k, j, i) = prim[PVZ];
    w0_(m, IPR, k, j, i) = prim[PPR];
    for (int n = 0; n < nscal; ++n) w0_(m, nmhd + n, k, j, i) = prim[PYF + n];
    temp_(m, 0, k, j, i) = prim[PTM];
    for (int a = 0; a < 3; ++a) {
      bcc_(m, a, k, j, i) = bcc[a];
      emc_(m, resistive::kEX + a, k, j, i) =
          (doffon && !emcsplit) ? E[a] - doff_(m, a, k, j, i) : E[a];
      emc_(m, resistive::kBX + a, k, j, i) = B[a];
    }
    if (res.cons_floor || res.cons_adjusted) {
      u0_(m, IDN, k, j, i) = cons[CDN]*sg;
      u0_(m, IM1, k, j, i) = (cons[CSX] + s_em[0])*sg;
      u0_(m, IM2, k, j, i) = (cons[CSY] + s_em[1])*sg;
      u0_(m, IM3, k, j, i) = (cons[CSZ] + s_em[2])*sg;
      u0_(m, IEN, k, j, i) = (cons[CTA] + e_em)*sg;
      for (int n = 0; n < nscal; ++n) u0_(m, nmhd + n, k, j, i) = cons[CYD + n]*sg;
    }
    if (edact) {
      const bool err = (res.error != Primitive::Error::SUCCESS);
      const bool over = res.cons_floor || res.cons_adjusted;
      ed_(m, resistive::kEC2P, k, j, i) += 1.0;
      ed_(m, resistive::kECode, k, j, i) = static_cast<Real>(
          (keepst ? resistive::kECKeepst : 0) | (err ? resistive::kECErr : 0) |
          (res.cons_floor ? resistive::kECConsFloor : 0) |
          (res.prim_floor ? resistive::kECPrimFloor : 0) |
          (ceil_on ? resistive::kECCeil : 0));
      if (err) ed_(m, resistive::kEErr, k, j, i) += 1.0;
      if (res.cons_floor) ed_(m, resistive::kEConsFloor, k, j, i) += 1.0;
      if (res.prim_floor) ed_(m, resistive::kEPrimFloor, k, j, i) += 1.0;
      if (ceil_on) ed_(m, resistive::kECeil, k, j, i) += 1.0;
      if (keepst) ed_(m, resistive::kEKeepst, k, j, i) += 1.0;
      if (err && !over) ed_(m, resistive::kEErrNoCons, k, j, i) += 1.0;
      const int oc = resistive::kGOffCnt;
      if (err) Kokkos::atomic_add(&edg_(oc + resistive::kGCntErr), 1.0);
      if (err && !over) Kokkos::atomic_add(&edg_(oc + resistive::kGCntErrNoCons), 1.0);
      if (err && over) Kokkos::atomic_add(&edg_(oc + resistive::kGCntErrOver), 1.0);
      if (keepst) Kokkos::atomic_add(&edg_(oc + resistive::kGCntKeepst), 1.0);
      if (res.prim_floor) Kokkos::atomic_add(&edg_(oc + resistive::kGCntPrimFloor), 1.0);
      if (over) {
        const Real dd = (u0_(m, IDN, k, j, i) - edold[0])*edv;
        const Real dt = (u0_(m, IEN, k, j, i) - edold[4])*edv;
        ed_(m, resistive::kEDD, k, j, i) += dd;
        ed_(m, resistive::kEDT, k, j, i) += dt;
        const int cc = ceil_on ? resistive::kGCCeil : resistive::kGCFloor;
        const int o = resistive::kGOffCorr + cc*resistive::kGCStat;
        Kokkos::atomic_add(&edg_(o + resistive::kGCn), 1.0);
        Kokkos::atomic_add(&edg_(o + resistive::kGCdD), dd);
        Kokkos::atomic_add(&edg_(o + resistive::kGCdT), dt);
        for (int a = 0; a < 3; ++a) {
          const Real ds = (u0_(m, IM1 + a, k, j, i) - edold[1 + a])*edv;
          ed_(m, resistive::kEDS + a, k, j, i) += ds;
          Kokkos::atomic_add(&edg_(o + resistive::kGCdS + a), ds);
        }
      }
    }
  }, Kokkos::Sum<int>(nerr));
  if (nerr > 0) {
    std::cout << "### WARNING: resistive c2p failed in " << nerr << " cells on rank "
              << global_variable::my_rank << std::endl;
  }
}

//----------------------------------------------------------------------------------------
//! Error-policy diagnostic (<mhd> resistive_errdiag_dt > 0; output only, single rank).
//! After a c2p call (pstage 0: the pre-implicit c2p, else the explicit stage): rebuild
//! (D, S_i, tau) from the accepted primitives (w0, temperature) with the fluid PrimToCon
//! (B = 0) plus EMParts with E_split = FaceAvg(E~)/sqrt(gamma) + dE_c and with
//! E_avg = FaceAvg(E~)/sqrt(gamma), compare with the stored u0 (active, non-excised
//! cells), classify by the c2p/solver outcome, and append one row of global accumulators
//! to <basename>.errdiag.txt. After the last stage of a step at t >= the next dump time,
//! write <basename>.probe.c<cycle>.s<stage>.ED.bin (u0, w0, temperature, the per-cell
//! diagnostic ed, E~ and B faces) and restart the per-cell accumulation.

template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveErrDiag(const int pstage,
                                                          const bool last) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const int nscal = pmy_pack->pmhd->nscalars;
  const int nmhd = pmy_pack->pmhd->nmhd;
  auto &ps_ = eos.ps;
  const Real mb = ps_.GetEOS().GetBaryonMass();
  auto adm = pmy_pack->padm->adm;
  auto w0_ = pmy_pack->pmhd->w0;
  auto u0_ = pmy_pack->pmhd->u0;
  auto temp_ = temperature;
  DvceFaceFld4D<Real> bf = pmy_pack->pmhd->b0;
  DvceFaceFld4D<Real> ef = presist->e0;
  const bool doffon = presist->params.Offset();
  auto doff_ = presist->doff;
  auto ed_ = presist->ed;
  auto edg_ = presist->edg;
  auto &mbsize = pmy_pack->pmb->mb_size;
  const bool multi_d = (indcs.nx2 > 1), three_d = (indcs.nx3 > 1);
  const bool excise = presist->excise;
  auto exc = presist->exc;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, ks = indcs.ks;
  const int je = (indcs.nx2 > 1) ? indcs.je : js;
  const int ke = (indcs.nx3 > 1) ? indcs.ke : ks;
  par_for("resist_errdiag", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    namespace rs = resistive;
    const Real dv = mbsize.d_view(m).dx1*(multi_d ? mbsize.d_view(m).dx2 : 1.0)*
                    (three_d ? mbsize.d_view(m).dx3 : 1.0);
    if (excise && exc(m, k, j, i) == 1) return;
    Kokkos::atomic_add(&edg_(rs::kGOffCnt + rs::kGCntD), u0_(m, IDN, k, j, i)*dv);
    Kokkos::atomic_add(&edg_(rs::kGOffCnt + rs::kGCntT), u0_(m, IEN, k, j, i)*dv);
    rs::PointMetric pm;
    rs::LoadMetric(adm, m, k, j, i, pm);
    const Real sg = rs::SqrtDet(pm.g);
    const Real isg = 1.0/sg;
    Real gu[NSPMETRIC];
    rs::MetricInverse(pm.g, gu);
    Real g[NSPMETRIC];
    for (int n = 0; n < NSPMETRIC; ++n) g[n] = pm.g[n];
    Real prim[NPRIM], cf[NCONS];
    for (int n = 0; n < NPRIM; ++n) prim[n] = 0.0;
    for (int n = 0; n < NCONS; ++n) cf[n] = 0.0;
    prim[PRH] = w0_(m, IDN, k, j, i)/mb;
    prim[PVX] = w0_(m, IVX, k, j, i);
    prim[PVY] = w0_(m, IVY, k, j, i);
    prim[PVZ] = w0_(m, IVZ, k, j, i);
    prim[PPR] = w0_(m, IPR, k, j, i);
    prim[PTM] = temp_(m, 0, k, j, i);
    for (int n = 0; n < nscal; ++n) prim[PYF + n] = w0_(m, nmhd + n, k, j, i);
    Real bz[NMAG] = {0.0, 0.0, 0.0};
    ps_.PrimToCon(prim, cf, bz, g);
    Real B[3], Ea[3], Es[3];
    for (int a = 0; a < 3; ++a) {
      B[a] = FaceAvg(bf, a, m, k, j, i)*isg;
      Ea[a] = FaceAvg(ef, a, m, k, j, i)*isg;
      Es[a] = doffon ? Ea[a] + doff_(m, a, k, j, i) : Ea[a];
    }
    const Real ud = u0_(m, IDN, k, j, i)*isg, ut = u0_(m, IEN, k, j, i)*isg;
    const Real us[3] = {u0_(m, IM1, k, j, i)*isg, u0_(m, IM2, k, j, i)*isg,
                        u0_(m, IM3, k, j, i)*isg};
    Real dsp[3], dav[3], dS[3];
    for (int v = 0; v < 2; ++v) {
      Real s_em[3], e_em;
      rs::EMParts(pm.g, sg, v == 0 ? Es : Ea, B, s_em, e_em);
      for (int a = 0; a < 3; ++a) dS[a] = us[a] - (cf[CSX + a] + s_em[a]);
      Real *o = (v == 0) ? dsp : dav;
      o[0] = fabs(ud - cf[CDN]);
      o[1] = sqrt(fmax(rs::Dot(gu, dS, dS), 0.0));
      o[2] = fabs(ut - (cf[CTA] + e_em));
    }
    const Real etot = fabs(ut + ud);
    const Real fsc = fabs(cf[CDN]) + fabs(cf[CTA]);
    for (int a = 0; a < 3; ++a) {
      ed_(m, rs::kEPS + a, k, j, i) = dsp[a];
      ed_(m, rs::kEPA + a, k, j, i) = dav[a];
    }
    ed_(m, rs::kEEtot, k, j, i) = etot;
    ed_(m, rs::kEFsc, k, j, i) = fsc;
    const Real u[3] = {prim[PVX], prim[PVY], prim[PVZ]};
    const Real rho = prim[PRH]*mb;
    const Real rhoh = rho*ps_.GetEOS().GetEnthalpy(prim[PRH], prim[PTM], &prim[PYF]);
    const Real b2 = rs::Dot(pm.g, B, B);
    ed_(m, rs::kEW, k, j, i) = sqrt(1.0 + rs::Dot(pm.g, u, u));
    ed_(m, rs::kESigb, k, j, i) = rs::ComovingB2(pm.g, sg, u, Es, B)/rhoh;
    ed_(m, rs::kEE2B2, k, j, i) = rs::Dot(pm.g, Es, Es) - b2;
    ed_(m, rs::kEEdB, k, j, i) = rs::Dot(pm.g, Es, B);
    ed_(m, rs::kEB2, k, j, i) = b2;
    const int code = static_cast<int>(ed_(m, rs::kECode, k, j, i));
    const int sb = static_cast<int>(ed_(m, rs::kESBits, k, j, i));
    int c = rs::kGNormal;
    if (code & rs::kECKeepst) {
      c = (sb & 128) ? rs::kGKeepFA
                     : ((sb & (512 | 1024)) ? rs::kGKeepIL : rs::kGKeepOther);
    } else if (code & (rs::kECConsFloor | rs::kECCeil)) {
      c = rs::kGOver;
    } else if (code & rs::kECErr) {
      c = rs::kGErr;
    }
    const int o = c*rs::kGStat;
    const Real ifs = (fsc > 0.0) ? 1.0/fsc : 0.0;
    const Real iet = (etot > 0.0) ? 1.0/etot : 0.0;
    ed_(m, rs::kEAmT, k, j, i) = fmax(ed_(m, rs::kEAmT, k, j, i), dsp[2]*ifs);
    ed_(m, rs::kEAmE, k, j, i) = fmax(ed_(m, rs::kEAmE, k, j, i), dsp[2]*iet);
    if (code & rs::kECKeepst) {
      ed_(m, rs::kEKmT, k, j, i) = fmax(ed_(m, rs::kEKmT, k, j, i), dsp[2]*ifs);
      ed_(m, rs::kEKmE, k, j, i) = fmax(ed_(m, rs::kEKmE, k, j, i), dsp[2]*iet);
      ed_(m, rs::kEKmTa, k, j, i) = fmax(ed_(m, rs::kEKmTa, k, j, i), dav[2]*ifs);
      ed_(m, rs::kEKsT, k, j, i) += dsp[2]*sg*dv;
    }
    Kokkos::atomic_add(&edg_(o + rs::kGSn), 1.0);
    Kokkos::atomic_add(&edg_(o + rs::kGSvol), dv);
    Kokkos::atomic_add(&edg_(o + rs::kGSdD), dsp[0]*sg*dv);
    Kokkos::atomic_add(&edg_(o + rs::kGSdS), dsp[1]*sg*dv);
    Kokkos::atomic_add(&edg_(o + rs::kGSdT), dsp[2]*sg*dv);
    Kokkos::atomic_add(&edg_(o + rs::kGSdTa), dav[2]*sg*dv);
    Kokkos::atomic_max(&edg_(o + rs::kGSmTe), (etot > 0.0) ? dsp[2]/etot : 0.0);
    Kokkos::atomic_max(&edg_(o + rs::kGSmT), dsp[2]*ifs);
    Kokkos::atomic_max(&edg_(o + rs::kGSmD), dsp[0]*ifs);
    Kokkos::atomic_max(&edg_(o + rs::kGSmS), dsp[1]*ifs);
    Kokkos::atomic_max(&edg_(o + rs::kGSmTa), dav[2]*ifs);
    Kokkos::atomic_max(&edg_(o + rs::kGSmSa), dav[1]*ifs);
    const Real rel = dsp[2]*ifs;
    int hb = 0;
    if (rel > 0.0) {
      hb = static_cast<int>(floor(log10(rel))) + 17;
      hb = (hb < 0) ? 0 : ((hb > rs::kGHBins - 1) ? rs::kGHBins - 1 : hb);
    }
    Kokkos::atomic_add(&edg_(rs::kGOffHist + c*rs::kGHBins + hb), 1.0);
  });
  // one row of global accumulators, then reset them
  Mesh *pmesh = pmy_pack->pmesh;
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), edg_);
  const std::string fn = presist->probe_base + ".errdiag.txt";
  FILE *fp = std::fopen(fn.c_str(), presist->ed_header ? "a" : "w");
  if (fp == nullptr) {
    std::cout << "### FATAL ERROR: cannot open " << fn << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (!presist->ed_header) {
    std::fprintf(fp, "# resistive_errdiag: time cycle pstage, then %d accumulators: "
                 "[class 0-5 (normal, overwritten, keep FA, keep blend/IL, keep other, "
                 "c2p error) x (n vol sum|dD|dV sum|dS|dV sum|dtau|dV sum|dtau_avg|dV "
                 "max|dtau|/(tau+D) max|dtau|/F max|dD|/F max|dS|/F max|dtau_avg|/F "
                 "max|dS_avg|/F)] [class x %d bins of log10(|dtau|/F) + 17] "
                 "[floor, ceiling, excision x (n dD dS1 dS2 dS3 dtau), signed, x dV] "
                 "[c2p err, err w/o cons write, err with cons write, keepst, prim_floor, "
                 "sum D dV, sum tau dV (non-excised)]; F = fluid D + |tau|\n",
                 static_cast<int>(resistive::kNEDG),
                 static_cast<int>(resistive::kGHBins));
    presist->ed_header = true;
  }
  std::fprintf(fp, "%.16e %d %d", pmesh->time, pmesh->ncycle, pstage);
  for (int n = 0; n < resistive::kNEDG; ++n) std::fprintf(fp, " %.9e", h(n));
  std::fprintf(fp, "\n");
  if (std::fclose(fp) != 0) {
    std::cout << "### FATAL ERROR: cannot write " << fn << std::endl;
    std::exit(EXIT_FAILURE);
  }
  Kokkos::deep_copy(edg_, 0.0);
  if (last && pmesh->time + pmesh->dt >= presist->ed_next) {
    resistive::ProbeFile f(presist->probe_base, pmy_pack, pstage, "ED");
    f.Add("u0", u0_);
    f.Add("w0", w0_);
    f.Add("temp", temp_);
    f.Add("ed", ed_);
    ProbeFace(&f, "e", ef);
    ProbeFace(&f, "b", bf);
    if (doffon) f.Add("doff", doff_);
    Kokkos::deep_copy(ed_, 0.0);
    while (presist->ed_next <= pmesh->time + pmesh->dt) {
      presist->ed_next += presist->ed_dt;
    }
  }
}

//----------------------------------------------------------------------------------------
//! Initial prim -> cons: fluid part from PrimitiveSolver (B = 0) plus the EM energy and
//! momentum of the face fields b0 and E~ (the pgen sets w0, b0 and presist->e0).

template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistivePrimToCon(int il, int iu, int jl,
                                                            int ju, int kl, int ku) {
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const int nmhd = pmy_pack->pmhd->nmhd;
  const int nscal = pmy_pack->pmhd->nscalars;
  auto &ps_ = eos.ps;
  const Real mb = ps_.GetEOS().GetBaryonMass();
  auto adm = pmy_pack->padm->adm;
  auto w0_ = pmy_pack->pmhd->w0;
  auto u0_ = pmy_pack->pmhd->u0;
  auto bcc_ = pmy_pack->pmhd->bcc0;
  auto temp_ = temperature;
  auto emc_ = presist->emc;
  DvceFaceFld4D<Real> bf = pmy_pack->pmhd->b0;
  DvceFaceFld4D<Real> ef = presist->e0;
  par_for("resist_p2c", DevExeSpace(), 0, nmb1, kl, ku, jl, ju, il, iu,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    resistive::PointMetric pm;
    resistive::LoadMetric(adm, m, k, j, i, pm);
    const Real sg = resistive::SqrtDet(pm.g);
    Real prim[NPRIM], cons[NCONS];
    for (int n = 0; n < NPRIM; ++n) prim[n] = 0.0;
    for (int n = 0; n < NCONS; ++n) cons[n] = 0.0;
    prim[PRH] = w0_(m, IDN, k, j, i)/mb;
    prim[PVX] = w0_(m, IVX, k, j, i);
    prim[PVY] = w0_(m, IVY, k, j, i);
    prim[PVZ] = w0_(m, IVZ, k, j, i);
    prim[PPR] = w0_(m, IPR, k, j, i);
    for (int n = 0; n < nscal; ++n) prim[PYF + n] = w0_(m, nmhd + n, k, j, i);
    prim[PTM] = ps_.GetEOS().GetTemperatureFromP(prim[PRH], prim[PPR], &prim[PYF]);
    ps_.GetEOS().ApplyPrimitiveFloor(prim[PRH], &prim[PVX], prim[PPR], prim[PTM],
                                     &prim[PYF]);
    Real g[NSPMETRIC];
    for (int n = 0; n < NSPMETRIC; ++n) g[n] = pm.g[n];
    Real bz[NMAG] = {0.0, 0.0, 0.0};
    ps_.PrimToCon(prim, cons, bz, g);
    Real E[3], B[3], bcc[3];
    for (int a = 0; a < 3; ++a) {
      bcc[a] = FaceAvg(bf, a, m, k, j, i);
      B[a] = bcc[a]/sg;
      E[a] = FaceAvg(ef, a, m, k, j, i)/sg;
    }
    Real dim[3], dien;
    resistive::EMIncrementDyn(pm.g, sg, E, B, dim, dien);
    u0_(m, IDN, k, j, i) = sg*cons[CDN];
    u0_(m, IM1, k, j, i) = sg*cons[CSX] + dim[0];
    u0_(m, IM2, k, j, i) = sg*cons[CSY] + dim[1];
    u0_(m, IM3, k, j, i) = sg*cons[CSZ] + dim[2];
    u0_(m, IEN, k, j, i) = sg*cons[CTA] + dien;
    for (int n = 0; n < nscal; ++n) u0_(m, nmhd + n, k, j, i) = sg*cons[CYD + n];
    temp_(m, 0, k, j, i) = prim[PTM];
    for (int a = 0; a < 3; ++a) {
      bcc_(m, a, k, j, i) = bcc[a];
      emc_(m, resistive::kEX + a, k, j, i) = E[a];
      emc_(m, resistive::kBX + a, k, j, i) = B[a];
    }
  });
}

#define INSTANTIATE_RESISTIVE(EOSPolicy, ErrorPolicy) \
template void DynGRMHDPS<EOSPolicy, ErrorPolicy>::QueueResistiveTasks(); \
template TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveFluxes(Driver*, int); \
template TaskStatus \
    DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveCoordTerms(Driver*, int); \
template TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistivePre1(Driver*, int); \
template TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistivePre2(Driver*, int); \
template TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveC2PPre(Driver*, int); \
template TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveImplicit(Driver*, int); \
template TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistivePre1F(Driver*, int); \
template TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistivePre2F(Driver*, int); \
template TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveD4Pre(Driver*, int); \
template TaskStatus \
    DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveImplicitF(Driver*, int); \
template TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveD4(Driver*, int); \
template TaskStatus \
    DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveConToPrim(Driver*, int); \
template void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveImplicitCell(Driver*, int); \
template void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveImplicitFace(Driver*, int); \
template void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveD4Split(); \
template void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveC2P(bool, int); \
template void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistiveErrDiag(int, bool); \
template void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ResistivePrimToCon(int, int, int, int, \
                                                                     int, int);

INSTANTIATE_RESISTIVE(Primitive::IdealGas, Primitive::ResetFloor)
INSTANTIATE_RESISTIVE(Primitive::PiecewisePolytrope, Primitive::ResetFloor)
INSTANTIATE_RESISTIVE(Primitive::EOSCompOSE<Primitive::NormalLogs>, Primitive::ResetFloor)
INSTANTIATE_RESISTIVE(Primitive::EOSCompOSE<Primitive::NQTLogs>, Primitive::ResetFloor)
INSTANTIATE_RESISTIVE(Primitive::EOSHybrid<Primitive::NormalLogs>, Primitive::ResetFloor)
INSTANTIATE_RESISTIVE(Primitive::EOSHybrid<Primitive::NQTLogs>, Primitive::ResetFloor)

}  // namespace dyngr
