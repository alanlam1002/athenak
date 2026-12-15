//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file resistive_dyngr.cpp
//! \brief EOS-independent part of resistive GRMHD on the dyngr path: storage, E~
//!        boundary exchange, edge (2D Riemann) solve for e and h, CT update of E~ and
//!        the ImEx bookkeeping of the stiff Ohmic source (07_scoping_v2 §2.2, §3.3).

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <type_traits>
#include <string>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/mesh_refinement.hpp"
#include "driver/driver.hpp"
#include "bvals/bvals.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "mhd/mhd.hpp"
#include "z4c/z4c.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "dyn_grmhd/resistive/resistive_dyngr.hpp"
#include "dyn_grmhd/resistive/resistive_mesh_util.hpp"
#include "dyn_grmhd/resistive/resistive_em.hpp"
#include "dyn_grmhd/resistive/resistive_edge.hpp"
#include "dyn_grmhd/resistive/resistive_probe.hpp"

namespace resistive {

namespace {
void Fatal(const int line, const std::string &msg) {
  std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << line << std::endl
            << msg << std::endl;
  std::exit(EXIT_FAILURE);
}

KOKKOS_INLINE_FUNCTION
Real FaceVal(const DvceFaceFld4D<Real> &f, const int d, const int m, const int c[3]) {
  if (d == 0) return f.x1f(m, c[2], c[1], c[0]);
  if (d == 1) return f.x2f(m, c[2], c[1], c[0]);
  return f.x3f(m, c[2], c[1], c[0]);
}
}  // namespace

//----------------------------------------------------------------------------------------
ResistiveDynGR::ResistiveDynGR(MeshBlockPack *pp, ParameterInput *pin) :
    params(pp->pmhd->resist_params),
    cond(pp->pmhd->resist_params),
    e0("resist_e0", 1, 1, 1, 1),
    e1("resist_e1", 1, 1, 1, 1),
    coarse_e0("resist_ce0", 1, 1, 1, 1),
    qflx("resist_qflx", 1, 1, 1, 1),
    hfld("resist_h", 1, 1, 1, 1),
    emc("resist_emc", 1, 1, 1, 1, 1),
    cwork("resist_cwork", 1, 1, 1, 1, 1),
    doff("resist_doff", 1, 1, 1, 1, 1),
    esrc("resist_esrc", 1, 1, 1, 1),
    esav("resist_esav", 1, 1, 1, 1),
    bsav("resist_bsav", 1, 1, 1, 1),
    pbval_e(nullptr), pbval_ei(nullptr), pbval_ep(nullptr), pbval_ep2(nullptr),
    psync{nullptr, nullptr, nullptr, nullptr},
    e0_alias("resist_e0a", 1, 1, 1, 1, 1),
    pmy_pack(pp),
    multilevel(pp->pmesh->multilevel) {
  // Step 1a/2 scope (07 §4): static refinement, static metric, imex2/imex3, ng >= 2
  if (pp->pmesh->adaptive) {
    Fatal(__LINE__, "<mhd> resistive = true: AMR (refine/derefine of E~) is not "
          "supported yet; static mesh refinement is");
  }
  if (multilevel && pin->DoesParameterExist("mesh_refinement", "prolong_primitives") &&
      pin->GetBoolean("mesh_refinement", "prolong_primitives")) {
    Fatal(__LINE__, "<mhd> resistive = true: <mesh_refinement> prolong_primitives "
          "uses the ideal c2p and is not supported");
  }
  if (pp->pz4c != nullptr || pp->padm == nullptr) {
    Fatal(__LINE__, "<mhd> resistive = true: only a fixed <adm> background is supported "
          "(no <z4c>)");
  }
  std::string integ = pin->GetString("time", "integrator");
  if (integ != "imex2" && integ != "imex3") {
    Fatal(__LINE__, "<mhd> resistive = true: integrator '" + integ + "' not supported; "
          "use imex2 or imex3 (imex2+ has zero-weight implicit stages that need an "
          "explicit Ohmic source, see proposals/)");
  }
  auto &indcs = pp->pmesh->mb_indcs;
  if (indcs.ng < 2) {
    Fatal(__LINE__, "<mhd> resistive = true requires <mesh> nghost >= 2");
  }
  if (pin->DoesBlockExist("mhd_srcterms")) {
    Fatal(__LINE__, "<mhd> resistive = true: <mhd_srcterms> is not supported yet");
  }

  int nmb = std::max((pp->nmb_thispack), (pp->pmesh->nmb_maxperrank));
  int n1 = indcs.nx1 + 2*indcs.ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng) : 1;
  Kokkos::realloc(e0.x1f, nmb, n3, n2, n1+1);
  Kokkos::realloc(e0.x2f, nmb, n3, n2+1, n1);
  Kokkos::realloc(e0.x3f, nmb, n3+1, n2, n1);
  Kokkos::realloc(e1.x1f, nmb, n3, n2, n1+1);
  Kokkos::realloc(e1.x2f, nmb, n3, n2+1, n1);
  Kokkos::realloc(e1.x3f, nmb, n3+1, n2, n1);
  Kokkos::realloc(qflx.x1f, nmb, n3, n2, n1+1);
  Kokkos::realloc(qflx.x2f, nmb, n3, n2+1, n1);
  Kokkos::realloc(qflx.x3f, nmb, n3+1, n2, n1);
  Kokkos::realloc(hfld.x1e, nmb, n3+1, n2+1, n1);
  Kokkos::realloc(hfld.x2e, nmb, n3+1, n2, n1+1);
  Kokkos::realloc(hfld.x3e, nmb, n3, n2+1, n1+1);
  Kokkos::realloc(emc, nmb, kNEMC, n3, n2, n1);
  Kokkos::realloc(cwork, nmb, kNWORK, n3, n2, n1);
  // dE_c = 0 at the pgen (no solve yet); a restart overwrites it
  if (params.Offset()) Kokkos::realloc(doff, nmb, 3, n3, n2, n1);
  // A2 excision (07 v2.19 §4.1): inside the horizon of a non-Minkowski <coord> metric
  {
    auto &cd = pp->pcoord->coord_data;
    excise = cd.bh_excise && !cd.is_minkowski;
    if (excise) {
      rexc = pin->DoesParameterExist("mhd", "resistive_rexcise")
             ? pin->GetReal("mhd", "resistive_rexcise") : cd.rexcise;
      const Real rh = 1.0 + sqrt(1.0 - cd.bh_spin*cd.bh_spin);
      if (!(rexc > 0.0) || !(rexc < rh)) {
        Fatal(__LINE__, "<mhd> resistive_rexcise must be in (0, r_H)");
      }
      Kokkos::realloc(exc, nmb, n3, n2, n1);
      Kokkos::realloc(esav.x1f, nmb, n3, n2, n1+1);
      Kokkos::realloc(esav.x2f, nmb, n3, n2+1, n1);
      Kokkos::realloc(esav.x3f, nmb, n3+1, n2, n1);
      Kokkos::realloc(bsav.x1f, nmb, n3, n2, n1+1);
      Kokkos::realloc(bsav.x2f, nmb, n3, n2+1, n1);
      Kokkos::realloc(bsav.x3f, nmb, n3+1, n2, n1);
    }
  }
  probe_cycles = ProbeCycles(pin);
  probe_base = pin->GetString("job", "basename");
  if (probe_cycles > 0) {
    Kokkos::realloc(pst, nmb, kNPST, n3, n2, n1);
    Kokkos::realloc(pedge, nmb, kNPEDGE, n3+1, n2+1, n1+1);
  }
  // error-policy diagnostic: read without adding the key (default output unchanged)
  if (pin->DoesParameterExist("mhd", "resistive_errdiag_dt")) {
    ed_dt = pin->GetReal("mhd", "resistive_errdiag_dt");
    if (ed_dt > 0.0) {
      if (global_variable::nranks != 1) {
        std::cout << "### FATAL ERROR: <mhd> resistive_errdiag_dt needs a single MPI rank"
                  << std::endl;
        std::exit(EXIT_FAILURE);
      }
      Kokkos::realloc(ed, nmb, kNED, n3, n2, n1);
      Kokkos::realloc(edg, kNEDG);
      ed_next = pp->pmesh->time;
    }
  }
  if (params.freeze_background) {
    if (pp->pmesh->adaptive) {
      std::cout << "### FATAL ERROR: <mhd> resistive_freeze_background is not "
                << "supported with adaptive mesh refinement" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    Kokkos::realloc(esrc.x1f, nmb, n3, n2, n1+1);
    Kokkos::realloc(esrc.x2f, nmb, n3, n2+1, n1);
    Kokkos::realloc(esrc.x3f, nmb, n3+1, n2, n1);
  }

  // K5-run histogram interval: resistive_hist_dt, else the dt of the first hst output
  hist_dt = params.hist_dt;
  for (int n = 1; n < 100 && !(hist_dt > 0.0); ++n) {
    const std::string blk = "output" + std::to_string(n);
    if (pin->DoesBlockExist(blk) && pin->DoesParameterExist(blk, "file_type") &&
        pin->GetString(blk, "file_type") == "hst" &&
        pin->DoesParameterExist(blk, "dt")) {
      hist_dt = pin->GetReal(blk, "dt");
    }
  }
  hist_fname = pin->GetString("job", "basename") + ".rhist.txt";
  rlog_fname = pin->GetString("job", "basename") + ".rlog.txt";
  rfail_fname = pin->GetString("job", "basename") + ".rfail.txt";
  esrc_fname = pin->GetString("job", "basename") + ".esrc.r"
               + std::to_string(global_variable::my_rank);
  hist_next = pp->pmesh->time + hist_dt;
  dup_fname = pin->GetString("job", "basename") + ".rdup.txt";
  pgen_label = pin->GetOrAddString("problem", "pgen_name", "none");
  if (pin->DoesParameterExist("problem", "test")) {
    pgen_label += " (test = " + pin->GetString("problem", "test") + ")";
  }

  pbval_e = new MeshBoundaryValuesFC(pp, pin);
  pbval_e->InitializeBuffers(3);
  pbval_ei = new MeshBoundaryValuesFC(pp, pin);
  pbval_ei->InitializeBuffers(3);
  pbval_ep = new MeshBoundaryValuesFC(pp, pin);
  pbval_ep->InitializeBuffers(3);
  pbval_ep2 = new MeshBoundaryValuesFC(pp, pin);
  pbval_ep2->InitializeBuffers(3);
  if (params.Offset()) {
    for (int r = 0; r < kNDoff; ++r) {
      pbval_doff[r] = new MeshBoundaryValuesCC(pp, pin, false);
      pbval_doff[r]->InitializeBuffers(3);
    }
  }
  // F-B tuple: cwork, w0 (incl. scalars), temperature
  const int nfb = kNWORK + pp->pmhd->nmhd + pp->pmhd->nscalars + 1;
  Kokkos::realloc(fbbuf, nmb, nfb, n3, n2, n1);
  Kokkos::realloc(fbmask, nmb, n3, n2, n1);
  for (int r = 0; r < kNFB; ++r) {
    pbval_fb[r] = new MeshBoundaryValuesCC(pp, pin, false);
    pbval_fb[r]->InitializeBuffers(nfb);
  }
  Kokkos::realloc(dupbuf, nmb, 6, n3, n2, n1);
  pbval_dup = new MeshBoundaryValuesCC(pp, pin, false);
  pbval_dup->InitializeBuffers(6);

  if (multilevel) {
    int nc1 = indcs.cnx1 + 2*indcs.ng;
    int nc2 = (indcs.cnx2 > 1)? (indcs.cnx2 + 2*indcs.ng) : 1;
    int nc3 = (indcs.cnx3 > 1)? (indcs.cnx3 + 2*indcs.ng) : 1;
    Kokkos::realloc(coarse_e0.x1f, nmb, nc3, nc2, nc1+1);
    Kokkos::realloc(coarse_e0.x2f, nmb, nc3, nc2+1, nc1);
    Kokkos::realloc(coarse_e0.x3f, nmb, nc3+1, nc2, nc1);
    if (params.Offset()) Kokkos::realloc(coarse_doff, nmb, 3, nc3, nc2, nc1);
    // sent to coarser neighbours by PackAndSendCC and received from them; never read
    // (the F-B unpack skips coarse/fine ghosts)
    Kokkos::realloc(coarse_fbbuf, nmb, nfb, nc3, nc2, nc1);
    Kokkos::realloc(coarse_dupbuf, nmb, 6, nc3, nc2, nc1);
    // e0 is LayoutRight (nmb,n3,n2,n1[+1]): the same memory read as (nmb,1,n3,n2,n1[+1])
    e0_alias.x1f = DvceArray5D<Real>(e0.x1f.data(), nmb, 1, n3, n2, n1+1);
    e0_alias.x2f = DvceArray5D<Real>(e0.x2f.data(), nmb, 1, n3, n2+1, n1);
    e0_alias.x3f = DvceArray5D<Real>(e0.x3f.data(), nmb, 1, n3+1, n2, n1);
    for (int r = 0; r < kNSync; ++r) {
      psync[r] = new MeshBoundaryValuesCC(pp, pin, false);
      psync[r]->InitializeBuffers(1);
    }
  }
  // S3-Q / GR2a(iii) diagnostic (resistive_qcheck.cpp); off by default
  qc_mode = params.qcheck;
  if (qc_mode > 0) {
    if (params.freeze_background) {
      Fatal(__LINE__, "resistive_qcheck cannot be combined with "
            "resistive_freeze_background");
    }
    QCAllocate(pin);
  }
}

ResistiveDynGR::~ResistiveDynGR() {
  delete pbval_e;
  delete pbval_ei;
  delete pbval_ep;
  delete pbval_ep2;
  for (int r = 0; r < kNDoff; ++r) delete pbval_doff[r];
  for (int r = 0; r < kNFB; ++r) delete pbval_fb[r];
  delete pbval_dup;
  for (int r = 0; r < kNSync; ++r) delete psync[r];
  for (int r = 0; r < 3; ++r) delete qc_sync[r];
}

//----------------------------------------------------------------------------------------
//! Coordinate source terms are not added on the resistive path (Step 1a/2), so the ADM
//! metric must be uniform. Checked once at start-up on all cells including ghosts.
bool ResistiveDynGR::Probing() const {
  return probe_cycles > 0 && pmy_pack->pmesh->ncycle < probe_cycles;
}

void ResistiveDynGR::CheckConstantMetric() {
  if (pmy_pack->padm->is_dynamic) {
    Fatal(__LINE__, "<mhd> resistive = true: a time-dependent ADM metric is not "
          "supported yet");
  }
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int n1 = indcs.nx1 + 2*indcs.ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng) : 1;
  int nmb = pmy_pack->nmb_thispack;
  auto adm = pmy_pack->padm->adm;
  Real maxdev = 0.0;
  Kokkos::parallel_reduce("resist_metric_check",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*n3*n2*n1),
  KOKKOS_LAMBDA(const int idx, Real &md) {
    int m = idx/(n3*n2*n1);
    int r = idx - m*(n3*n2*n1);
    int k = r/(n2*n1);
    r -= k*(n2*n1);
    int j = r/n1;
    int i = r - j*n1;
    PointMetric p, q;
    LoadMetric(adm, m, k, j, i, p);
    LoadMetric(adm, 0, 0, 0, 0, q);
    Real d = fabs(p.alpha - q.alpha);
    for (int n = 0; n < NSPMETRIC; ++n) d = fmax(d, fabs(p.g[n] - q.g[n]));
    for (int a = 0; a < 3; ++a) d = fmax(d, fabs(p.beta[a] - q.beta[a]));
    md = fmax(md, d);
  }, Kokkos::Max<Real>(maxdev));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &maxdev, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  uniform_metric = !(maxdev > 0.0);
  bool usr = false;
  for (int f = 0; f < 6; ++f) {
    usr = usr || (pmy_pack->pmesh->mesh_bcs[f] == BoundaryFlag::user);
  }
  if (usr && user_bc_e == nullptr) {
    Fatal(__LINE__, "<mhd> resistive = true: user (Dirichlet) mesh BCs need the pgen's "
          "E~ ghost hook (ResistiveDynGR::user_bc_e)");
  }
  if (excise) {
    BuildExcisionMask();
    ExcCopy(pmy_pack->pmhd->b0, bsav);
  }
  if (global_variable::my_rank == 0) {
    std::cout << "resistive: ADM metric " << (uniform_metric ? "uniform" : "non-uniform"
              " (coordinate source terms on)") << "; excision "
              << (excise ? "r_KS <= " + std::to_string(rexc) : std::string("off"))
              << std::endl;
  }
}

//----------------------------------------------------------------------------------------
//! A2: excision mask on all cells (incl. ghosts) from the cell-centre Kerr-Schild radius.
void ResistiveDynGR::BuildExcisionMask() {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  int n1 = indcs.nx1 + 2*indcs.ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng) : 1;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  auto &size = pmy_pack->pmb->mb_size;
  const Real spin = pmy_pack->pcoord->coord_data.bh_spin;
  const Real rx = rexc;
  auto exc_ = exc;
  int nexc = 0;
  Kokkos::parallel_reduce("resist_exc_mask",
      Kokkos::MDRangePolicy<Kokkos::Rank<4>>(DevExeSpace(), {0, 0, 0, 0},
                                             {nmb1 + 1, n3, n2, n1}),
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, int &cnt) {
    const Real x = CellCenterX(i - is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    const Real y = CellCenterX(j - js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    const Real z = CellCenterX(k - ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
    const Real r2 = x*x + y*y + z*z, a2 = spin*spin;
    const Real rks = sqrt(0.5*(r2 - a2 + sqrt((r2 - a2)*(r2 - a2) + 4.0*a2*z*z)));
    exc_(m, k, j, i) = (rks <= rx) ? 1 : 0;
    cnt += exc_(m, k, j, i);
  }, Kokkos::Sum<int>(nexc));
  // layer cells (Chebyshev distance 1-2 from an excised cell of this block) -> 2
  const int dk = (n3 > 1) ? 2 : 0, dj = (n2 > 1) ? 2 : 0;
  par_for("resist_exc_layer", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    if (exc_(m, k, j, i) == 1) return;
    bool near = false;
    for (int kk = k - dk; kk <= k + dk; ++kk) {
      for (int jj = j - dj; jj <= j + dj; ++jj) {
        for (int ii = i - 2; ii <= i + 2; ++ii) {
          if (kk < 0 || kk >= n3 || jj < 0 || jj >= n2 || ii < 0 || ii >= n1) continue;
          if (exc_(m, kk, jj, ii) == 1) near = true;
        }
      }
    }
    if (near) exc_(m, k, j, i) = 2;
  });
}

//----------------------------------------------------------------------------------------
// Boundary communication tasks. pbval_e carries E~ after the explicit update and the
// same-level sync of h*, pbval_ei the post-implicit E~, pbval_ep/ep2 the two stage-1
// pre-implicit solves.

TaskStatus ResistiveDynGR::InitRecv(Driver *d, int stage) {
  const int nfb = fbbuf.extent_int(1);
  TaskStatus ts = pbval_e->InitRecv(3);
  if (ts != TaskStatus::complete) return ts;
  ts = pbval_e->InitFluxRecv(3);
  if (ts != TaskStatus::complete) return ts;
  ts = pbval_ei->InitRecv(3);
  if (ts != TaskStatus::complete) return ts;
  if (stage == 1) {
    ts = pbval_ep->InitRecv(3);
    if (ts != TaskStatus::complete) return ts;
    ts = pbval_ep2->InitRecv(3);
    if (ts != TaskStatus::complete) return ts;
  }
  for (int r = 0; r < kNFB; ++r) {
    if (!FBActive(r, stage, d->nexp_stages)) continue;
    ts = pbval_fb[r]->InitRecv(nfb);
    if (ts != TaskStatus::complete) return ts;
  }
  for (int r = 0; r < kNDoff; ++r) {
    if (!DoffActive(r, stage)) continue;
    ts = pbval_doff[r]->InitRecv(3);
    if (ts != TaskStatus::complete) return ts;
  }
  if (multilevel) {
    for (int r = (stage == 1)? 0 : kSyncE; r < kNSync; ++r) {
      ts = psync[r]->InitFluxRecv(1);
      if (ts != TaskStatus::complete) return ts;
    }
  }
  return ts;
}

TaskStatus ResistiveDynGR::ClearSend(Driver *d, int stage) {
  TaskStatus ts = pbval_e->ClearSend();
  if (ts != TaskStatus::complete) return ts;
  ts = pbval_e->ClearFluxSend();
  if (ts != TaskStatus::complete) return ts;
  ts = pbval_ei->ClearSend();
  if (ts != TaskStatus::complete) return ts;
  if (stage == 1) {
    ts = pbval_ep->ClearSend();
    if (ts != TaskStatus::complete) return ts;
    ts = pbval_ep2->ClearSend();
    if (ts != TaskStatus::complete) return ts;
  }
  for (int r = 0; r < kNFB; ++r) {
    if (!FBActive(r, stage, d->nexp_stages)) continue;
    ts = pbval_fb[r]->ClearSend();
    if (ts != TaskStatus::complete) return ts;
  }
  for (int r = 0; r < kNDoff; ++r) {
    if (!DoffActive(r, stage)) continue;
    ts = pbval_doff[r]->ClearSend();
    if (ts != TaskStatus::complete) return ts;
  }
  if (multilevel) {
    for (int r = (stage == 1)? 0 : kSyncE; r < kNSync; ++r) {
      ts = psync[r]->ClearFluxSend();
      if (ts != TaskStatus::complete) return ts;
    }
  }
  return ts;
}

TaskStatus ResistiveDynGR::ClearRecv(Driver *d, int stage) {
  TaskStatus ts = pbval_e->ClearRecv();
  if (ts != TaskStatus::complete) return ts;
  ts = pbval_e->ClearFluxRecv();
  if (ts != TaskStatus::complete) return ts;
  ts = pbval_ei->ClearRecv();
  if (ts != TaskStatus::complete) return ts;
  if (stage == 1) {
    ts = pbval_ep->ClearRecv();
    if (ts != TaskStatus::complete) return ts;
    ts = pbval_ep2->ClearRecv();
    if (ts != TaskStatus::complete) return ts;
  }
  for (int r = 0; r < kNFB; ++r) {
    if (!FBActive(r, stage, d->nexp_stages)) continue;
    ts = pbval_fb[r]->ClearRecv();
    if (ts != TaskStatus::complete) return ts;
  }
  for (int r = 0; r < kNDoff; ++r) {
    if (!DoffActive(r, stage)) continue;
    ts = pbval_doff[r]->ClearRecv();
    if (ts != TaskStatus::complete) return ts;
  }
  if (multilevel) {
    for (int r = (stage == 1)? 0 : kSyncE; r < kNSync; ++r) {
      ts = psync[r]->ClearFluxRecv();
      if (ts != TaskStatus::complete) return ts;
    }
  }
  return ts;
}

TaskStatus ResistiveDynGR::CopyE(Driver *d, int stage) {
  if (stage == 1) {
    qacc_n[0] = qacc[0];
    qacc_n[1] = qacc[1];
    if (qc_mode == 2) QCStepStart();
    Kokkos::deep_copy(DevExeSpace(), e1.x1f, e0.x1f);
    Kokkos::deep_copy(DevExeSpace(), e1.x2f, e0.x2f);
    Kokkos::deep_copy(DevExeSpace(), e1.x3f, e0.x3f);
  }
  return TaskStatus::complete;
}

TaskStatus ResistiveDynGR::SendH(Driver *d, int stage) {
  return pbval_e->PackAndSendFluxFC(hfld);
}
TaskStatus ResistiveDynGR::RecvH(Driver *d, int stage) {
  return pbval_e->RecvAndUnpackFluxFC(hfld);
}
TaskStatus ResistiveDynGR::SendE(Driver *d, int stage) {
  if (qc_mode == 2) QCSnap();
  RestrictE();
  return pbval_e->PackAndSendFC(e0, coarse_e0);
}
TaskStatus ResistiveDynGR::RecvE(Driver *d, int stage) {
  return pbval_e->RecvAndUnpackFC(e0, coarse_e0);
}
TaskStatus ResistiveDynGR::SendEI(Driver *d, int stage) {
  if (qc_mode == 2) QCSnap();
  RestrictE();
  return pbval_ei->PackAndSendFC(e0, coarse_e0);
}
TaskStatus ResistiveDynGR::RecvEI(Driver *d, int stage) {
  return pbval_ei->RecvAndUnpackFC(e0, coarse_e0);
}
TaskStatus ResistiveDynGR::SendEP(Driver *d, int stage) {
  if (stage != 1) return TaskStatus::complete;
  if (qc_mode == 2) QCSnap();
  RestrictE();
  return pbval_ep->PackAndSendFC(e0, coarse_e0);
}
TaskStatus ResistiveDynGR::RecvEP(Driver *d, int stage) {
  if (stage != 1) return TaskStatus::complete;
  return pbval_ep->RecvAndUnpackFC(e0, coarse_e0);
}
TaskStatus ResistiveDynGR::SendEP2(Driver *d, int stage) {
  if (stage != 1) return TaskStatus::complete;
  if (qc_mode == 2) QCSnap();
  RestrictE();
  return pbval_ep2->PackAndSendFC(e0, coarse_e0);
}
TaskStatus ResistiveDynGR::RecvEP2(Driver *d, int stage) {
  if (stage != 1) return TaskStatus::complete;
  return pbval_ep2->RecvAndUnpackFC(e0, coarse_e0);
}

// SMR: fine->coarse sync of the shared faces after each E~ update (before the ghost
// exchange). The CC flux-correction routines overwrite the coarse face with the area
// average of the finer faces, which is the required operation (07 D3).
TaskStatus ResistiveDynGR::SyncSend(int r) {
  if (!multilevel) return TaskStatus::complete;
  return psync[r]->PackAndSendFluxCC(e0_alias);
}
TaskStatus ResistiveDynGR::SyncRecv(int r) {
  if (!multilevel) return TaskStatus::complete;
  return psync[r]->RecvAndUnpackFluxCC(e0_alias);
}
TaskStatus ResistiveDynGR::SyncSendEP(Driver *d, int stage) {
  return (stage == 1)? SyncSend(kSyncEP) : TaskStatus::complete;
}
TaskStatus ResistiveDynGR::SyncRecvEP(Driver *d, int stage) {
  return (stage == 1)? SyncRecv(kSyncEP) : TaskStatus::complete;
}
TaskStatus ResistiveDynGR::SyncSendEP2(Driver *d, int stage) {
  return (stage == 1)? SyncSend(kSyncEP2) : TaskStatus::complete;
}
TaskStatus ResistiveDynGR::SyncRecvEP2(Driver *d, int stage) {
  return (stage == 1)? SyncRecv(kSyncEP2) : TaskStatus::complete;
}
TaskStatus ResistiveDynGR::SyncSendE(Driver *d, int stage) { return SyncSend(kSyncE); }
TaskStatus ResistiveDynGR::SyncRecvE(Driver *d, int stage) { return SyncRecv(kSyncE); }
TaskStatus ResistiveDynGR::SyncSendEI(Driver *d, int stage) { return SyncSend(kSyncEI); }
TaskStatus ResistiveDynGR::SyncRecvEI(Driver *d, int stage) { return SyncRecv(kSyncEI); }

void ResistiveDynGR::RestrictE() {
  if (multilevel) pmy_pack->pmesh->pmr->RestrictFC(e0, coarse_e0);
}

// Fill fine ghost faces at fine/coarse boundaries from the received coarse E~ (the B~
// operators: every fine cell gets the coarse divergence, i.e. q~ piecewise constant).
void ResistiveDynGR::ProlongE() {
  if (!multilevel) return;
  pbval_e->FillCoarseInBndryFC(e0, coarse_e0);
  if (!(pmy_pack->pmesh->strictly_periodic)) {
    MeshBoundaryValues::BFieldBCsCoarse(pmy_pack, pbval_e->b_in, coarse_e0);
  }
  pbval_e->ProlongateFC(e0, coarse_e0);
}

// Physical BCs for E~ use the face-field helpers (outflow copies faces; periodic is
// handled by the exchange). [VERIFY] reflecting walls flip the normal component, which
// is the conducting-wall condition for B but not for E; only periodic/outflow are tested.
TaskStatus ResistiveDynGR::ApplyBCsE(Driver *d, int stage) {
  ProlongE();
  if (!(pmy_pack->pmesh->strictly_periodic)) {
    MeshBoundaryValues::BFieldBCs(pmy_pack, pbval_e->b_in, e0);
    if (user_bc_e != nullptr) {
      // A4 Dirichlet: the pgen sets U, W, B~ and E~ in the user-BC ghosts
      user_bc_e(pmy_pack);
    }
  }
  // S3-Q write detector: active faces changed since the matching Send (none expected)
  if (qc_mode == 2) QCDetect();
  return TaskStatus::complete;
}
TaskStatus ResistiveDynGR::ApplyBCsEP(Driver *d, int stage) {
  if (stage != 1) return TaskStatus::complete;
  return ApplyBCsE(d, stage);
}

void ResistiveDynGR::ExchangeEBlocking() {
  if (multilevel) {
    psync[kSyncE]->InitFluxRecv(1);
    psync[kSyncE]->PackAndSendFluxCC(e0_alias);
    TaskStatus ts;
    do {
      ts = psync[kSyncE]->RecvAndUnpackFluxCC(e0_alias);
    } while (ts != TaskStatus::complete);
    psync[kSyncE]->ClearFluxSend();
    psync[kSyncE]->ClearFluxRecv();
  }
  RestrictE();
  pbval_e->InitRecv(3);
  pbval_e->PackAndSendFC(e0, coarse_e0);
  pbval_e->ClearSend();
  pbval_e->ClearRecv();
  TaskStatus ts = pbval_e->RecvAndUnpackFC(e0, coarse_e0);
  if (ts != TaskStatus::complete) {
    Fatal(__LINE__, "resistive: blocking E~ exchange did not complete");
  }
  ApplyBCsE(nullptr, 0);
}

//----------------------------------------------------------------------------------------
//! Item G (07 v2.17 §4.1). A face shared by two same-level blocks (or wrapped by a
//! periodic boundary) is stored twice: as the high face (ie+1/je+1/ke+1) of the low-side
//! block and as the low face (is/js/ks) of the high-side block. The low-face copy is
//! canonical. Each cell's low-face values (E~, B) are exchanged as a cell-centred tuple,
//! so ghost cell ie+1 (je+1, ke+1) holds the neighbour's is (js, ks) faces.
//! kDupInit: pass 0 counts and overwrites E~ and B, pass 1 recounts (must be 0).

bool ResistiveDynGR::SyncDuplicated(DupMode mode, int64_t cnt_out[2], Real mx_out[2]) {
  auto *pm = pmy_pack->pmesh;
  auto &indcs = pm->mb_indcs;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const int n3 = dupbuf.extent_int(2), n2 = dupbuf.extent_int(3);
  const int n1 = dupbuf.extent_int(4);
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, ks = indcs.ks;
  const int je = (indcs.nx2 > 1) ? indcs.je : js;
  const int ke = (indcs.nx3 > 1) ? indcs.ke : ks;
  const int nd = pm->three_d ? 3 : (pm->multi_d ? 2 : 1);
  auto buf = dupbuf;
  auto e = e0;
  auto b = pmy_pack->pmhd->b0;
  auto &nghbr = pmy_pack->pmb->nghbr;
  auto &mblev = pmy_pack->pmb->mb_lev;
  const int npass = (mode == kDupInit) ? 2 : 1;
  int64_t cnt[2][2] = {{0, 0}, {0, 0}};  // [pass][E, B]
  Real dmax[2][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};  // [pass][E, B, max|B|]
  for (int pass = 0; pass < npass; ++pass) {
    par_for("resist_gsync_pack", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      buf(m, 0, k, j, i) = e.x1f(m, k, j, i);
      buf(m, 1, k, j, i) = e.x2f(m, k, j, i);
      buf(m, 2, k, j, i) = e.x3f(m, k, j, i);
      buf(m, 3, k, j, i) = b.x1f(m, k, j, i);
      buf(m, 4, k, j, i) = b.x2f(m, k, j, i);
      buf(m, 5, k, j, i) = b.x3f(m, k, j, i);
    });
    pbval_dup->InitRecv(6);
    pbval_dup->PackAndSendCC(dupbuf, coarse_dupbuf);
    pbval_dup->ClearSend();
    pbval_dup->ClearRecv();
    if (pbval_dup->RecvAndUnpackCC(dupbuf, coarse_dupbuf) != TaskStatus::complete) {
      Fatal(__LINE__, "resistive: blocking duplicated-face exchange did not complete");
    }
    for (int d = 0; d < nd; ++d) {
      // outer face neighbour (subface 0): x1 4, x2 12, x3 28 (mesh/nghbr_index.hpp)
      const int nn = (d == 0) ? 4 : ((d == 1) ? 12 : 28);
      const int na = (d == 2) ? (je - js + 1) : (ke - ks + 1);
      const int nb = (d == 0) ? (je - js + 1) : (ie - is + 1);
      for (int fld = 0; fld < 2; ++fld) {
        int64_t c = 0;
        Real dm = 0.0, bm = 0.0;
        const bool ef = (fld == 0);
        Kokkos::parallel_reduce("resist_gsync",
            Kokkos::RangePolicy<>(DevExeSpace(), 0, (nmb1 + 1)*na*nb),
        KOKKOS_LAMBDA(const int idx, int64_t &cc, Real &mm, Real &bb) {
          const int m = idx/(na*nb);
          const int p = (idx - m*na*nb)/nb;
          const int q = idx - m*na*nb - p*nb;
          if (nghbr.d_view(m, nn).gid < 0 || nghbr.d_view(m, nn).lev != mblev.d_view(m)) {
            return;
          }
          int k, j, i;
          if (d == 0) {
            k = ks + p; j = js + q; i = ie + 1;
          } else if (d == 1) {
            k = ks + p; j = je + 1; i = is + q;
          } else {
            k = ke + 1; j = js + p; i = is + q;
          }
          const Real v = buf(m, (ef ? 0 : 3) + d, k, j, i);
          Real *own;
          if (d == 0) {
            own = ef ? &e.x1f(m, k, j, i) : &b.x1f(m, k, j, i);
          } else if (d == 1) {
            own = ef ? &e.x2f(m, k, j, i) : &b.x2f(m, k, j, i);
          } else {
            own = ef ? &e.x3f(m, k, j, i) : &b.x3f(m, k, j, i);
          }
          if (!ef) bb = fmax(bb, fabs(v));
          if (*own != v) {
            cc += 1;
            mm = fmax(mm, fabs(*own - v));
          }
        }, Kokkos::Sum<int64_t>(c), Kokkos::Max<Real>(dm), Kokkos::Max<Real>(bm));
        cnt[pass][fld] += c;
        dmax[pass][fld] = fmax(dmax[pass][fld], dm);
        if (!ef) dmax[pass][2] = fmax(dmax[pass][2], bm);
      }
    }
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &cnt[pass][0], 2, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &dmax[pass][0], 3, MPI_ATHENA_REAL, MPI_MAX,
                  MPI_COMM_WORLD);
#endif
    if (mode != kDupInit || pass > 0) continue;
    // B guard (07 v2.17): roundoff only; the pgen's initial B must be periodic
    if (dmax[0][1] > 1.0e-12*dmax[0][2]) {
      char msg[512];
      std::snprintf(msg, sizeof(msg), "resistive item G: initial B not periodic on wrap "
                    "faces (or not continuous across blocks): pgen %s, %" PRId64
                    " duplicated B faces differ, max %.3e > 1e-12 max|B| = %.3e",
                    pgen_label.c_str(), cnt[0][1], dmax[0][1], 1.0e-12*dmax[0][2]);
      Fatal(__LINE__, msg);
    }
    // overwrite with the canonical copies
    for (int d = 0; d < nd; ++d) {
      const int nn = (d == 0) ? 4 : ((d == 1) ? 12 : 28);
      const int na = (d == 2) ? (je - js + 1) : (ke - ks + 1);
      const int nb = (d == 0) ? (je - js + 1) : (ie - is + 1);
      par_for("resist_gsync_set", DevExeSpace(), 0, nmb1, 0, na-1, 0, nb-1,
      KOKKOS_LAMBDA(int m, int p, int q) {
        if (nghbr.d_view(m, nn).gid < 0 || nghbr.d_view(m, nn).lev != mblev.d_view(m)) {
          return;
        }
        if (d == 0) {
          e.x1f(m, ks+p, js+q, ie+1) = buf(m, 0, ks+p, js+q, ie+1);
          b.x1f(m, ks+p, js+q, ie+1) = buf(m, 3, ks+p, js+q, ie+1);
        } else if (d == 1) {
          e.x2f(m, ks+p, je+1, is+q) = buf(m, 1, ks+p, je+1, is+q);
          b.x2f(m, ks+p, je+1, is+q) = buf(m, 4, ks+p, je+1, is+q);
        } else {
          e.x3f(m, ke+1, js+p, is+q) = buf(m, 2, ke+1, js+p, is+q);
          b.x3f(m, ke+1, js+p, is+q) = buf(m, 5, ke+1, js+p, is+q);
        }
      });
    }
  }
  if (mode == kDupDiag) {
    for (int f = 0; f < 2; ++f) {
      cnt_out[f] = cnt[0][f];
      mx_out[f] = dmax[0][f];
    }
    return false;
  }
  if (mode == kDupInit && (cnt[1][0] != 0 || cnt[1][1] != 0)) {
    Fatal(__LINE__, "resistive: duplicated faces still differ after the item G sync");
  }
  if (global_variable::my_rank == 0) {
    if (mode == kDupInit) {
      std::printf("resistive item G: duplicated same-level faces after the pgen: "
                  "pre-sync E~ %" PRId64 " (max %.3e), B %" PRId64 " (max %.3e, max|B| "
                  "%.3e); post-sync E~ %" PRId64 ", B %" PRId64 "\n", cnt[0][0],
                  dmax[0][0], cnt[0][1], dmax[0][1], dmax[0][2], cnt[1][0], cnt[1][1]);
    } else if (cnt[0][0] != 0 || cnt[0][1] != 0) {
      std::printf("### WARNING resistive item G: duplicated same-level faces differ at "
                  "the restart read (not overwritten): E~ %" PRId64 " (max %.3e), B %"
                  PRId64 " (max %.3e)\n", cnt[0][0], dmax[0][0], cnt[0][1], dmax[0][1]);
    } else {
      std::printf("resistive item G: duplicated same-level faces at the restart read: "
                  "E~ 0, B 0\n");
    }
  }
  return (mode == kDupInit) && (cnt[0][1] != 0);
}

//----------------------------------------------------------------------------------------
//! F-A (07 v2.15 §3.2.5(d')): ghost dE_c from the neighbours' active cells, so every
//! copy of a cell carries the same offset. SMR: restrict, exchange, prolongate as for U.
//! Rounds: kDoffPre (stage-1 pre-implicit c2p), kDoffStage (per-stage c2p).

bool ResistiveDynGR::DoffActive(int r, int stage) const {
  if (!params.Offset()) return false;
  return (r == kDoffStage) || (stage == 1);
}

TaskStatus ResistiveDynGR::SendDoff(int r) {
  if (multilevel) pmy_pack->pmesh->pmr->RestrictCC(doff, coarse_doff);
  return pbval_doff[r]->PackAndSendCC(doff, coarse_doff);
}

TaskStatus ResistiveDynGR::RecvDoff(int r) {
  TaskStatus ts = pbval_doff[r]->RecvAndUnpackCC(doff, coarse_doff);
  if (ts != TaskStatus::complete) return ts;
  const bool periodic = pmy_pack->pmesh->strictly_periodic;
  if (multilevel) {
    pbval_doff[r]->FillCoarseInBndryCC(doff, coarse_doff);
    if (!periodic) DoffBCs(coarse_doff, true);
    pbval_doff[r]->ProlongateCC(doff, coarse_doff);
  }
  if (!periodic) DoffBCs(doff, false);
  return TaskStatus::complete;
}

TaskStatus ResistiveDynGR::RecvDoffPre(Driver *d, int stage) {
  if (!DoffActive(kDoffPre, stage)) return TaskStatus::complete;
  return RecvDoff(kDoffPre);
}

TaskStatus ResistiveDynGR::RecvDoffStage(Driver *d, int stage) {
  if (!DoffActive(kDoffStage, stage)) return TaskStatus::complete;
  return RecvDoff(kDoffStage);
}

//! Blocking form for the stage-0 c2p (driver initialisation, outside the task list;
//! called on all ranks at the same point).
void ResistiveDynGR::ExchangeDoffBlocking() {
  pbval_doff[kDoffStage]->InitRecv(3);
  SendDoff(kDoffStage);
  pbval_doff[kDoffStage]->ClearSend();
  pbval_doff[kDoffStage]->ClearRecv();
  if (RecvDoff(kDoffStage) != TaskStatus::complete) {
    Fatal(__LINE__, "resistive: blocking dE_c exchange did not complete");
  }
}

//----------------------------------------------------------------------------------------
//! Physical BCs of the cell vector dE_c: reflect mirrors it and flips the normal
//! component (as E~ under BFieldBCs); every other physical boundary copies the nearest
//! active cell. Same x1 -> x2 -> x3 order as the hydro BCs (corners filled last).

void ResistiveDynGR::DoffBCs(const DvceArray5D<Real> &a, bool coarse) {
  auto *pm = pmy_pack->pmesh;
  auto &indcs = pm->mb_indcs;
  const int ng = indcs.ng;
  const int nx1 = coarse ? indcs.cnx1 : indcs.nx1;
  const int nx2 = coarse ? indcs.cnx2 : indcs.nx2;
  const int nx3 = coarse ? indcs.cnx3 : indcs.nx3;
  const int n1 = nx1 + 2*ng;
  const int n2 = (nx2 > 1) ? nx2 + 2*ng : 1;
  const int n3 = (nx3 > 1) ? nx3 + 2*ng : 1;
  const int lo[3] = {ng, (nx2 > 1) ? ng : 0, (nx3 > 1) ? ng : 0};
  const int hi[3] = {ng + nx1 - 1, lo[1] + nx2 - 1, lo[2] + nx3 - 1};
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  auto bcs = pmy_pack->pmb->mb_bcs;
  auto aa = a;
  const int nd = pm->three_d ? 3 : (pm->multi_d ? 2 : 1);
  for (int d = 0; d < nd; ++d) {
    const BoundaryFlag mlo = pm->mesh_bcs[2*d], mhi = pm->mesh_bcs[2*d + 1];
    auto per = [](BoundaryFlag f) {
      return f == BoundaryFlag::periodic || f == BoundaryFlag::shear_periodic;
    };
    if (per(mlo) && per(mhi)) continue;
    const int na = (d == 2) ? n2 : n3, nb = (d == 0) ? n2 : n1;
    const int l = lo[d], h = hi[d];
    par_for("resist_doffbc", DevExeSpace(), 0, nmb1, 0, na-1, 0, nb-1,
    KOKKOS_LAMBDA(int m, int p, int q) {
      for (int side = 0; side < 2; ++side) {
        const BoundaryFlag f = bcs.d_view(m, 2*d + side);
        if (f == BoundaryFlag::block || f == BoundaryFlag::periodic ||
            f == BoundaryFlag::shear_periodic || f == BoundaryFlag::undef) continue;
        const bool refl = (f == BoundaryFlag::reflect);
        if (f == BoundaryFlag::user) {
          // A4 Dirichlet ghosts carry dE_c = 0 (their U is the exact t = 0 state)
          for (int g = 0; g < ng; ++g) {
            const int ig = (side == 0) ? l - g - 1 : h + g + 1;
            for (int n = 0; n < 3; ++n) {
              if (d == 0) {
                aa(m, n, p, q, ig) = 0.0;
              } else if (d == 1) {
                aa(m, n, p, ig, q) = 0.0;
              } else {
                aa(m, n, ig, p, q) = 0.0;
              }
            }
          }
          continue;
        }
        for (int g = 0; g < ng; ++g) {
          const int ig = (side == 0) ? l - g - 1 : h + g + 1;
          const int ia = refl ? ((side == 0) ? l + g : h - g) : ((side == 0) ? l : h);
          for (int n = 0; n < 3; ++n) {
            Real v;
            if (d == 0) {
              v = aa(m, n, p, q, ia);
            } else if (d == 1) {
              v = aa(m, n, p, ia, q);
            } else {
              v = aa(m, n, ia, p, q);
            }
            if (refl && n == d) v = -v;
            if (d == 0) {
              aa(m, n, p, q, ig) = v;
            } else if (d == 1) {
              aa(m, n, p, ig, q) = v;
            } else {
              aa(m, n, ig, p, q) = v;
            }
          }
        }
      }
    });
  }
}

//----------------------------------------------------------------------------------------
//! F-B (07 v2.15 §3.2.5(d')): after each cell solve, the ghost copies of the complete
//! post-solve tuple (cwork, w0 incl. scalars, temperature) are overwritten with the
//! same-level neighbours' values. Coarse/fine and physical-boundary ghosts keep their
//! own solve tuple: data from coarser/finer neighbours land in coarse_fbbuf or in
//! fbbuf cells outside the mask and are never copied back.
//! Rounds: kFBPre1, kFBPre2 (stage-1 pre-implicit solves), kFBStage (per-stage solve,
//! only while stage < nexp_stages).

bool ResistiveDynGR::FBActive(int r, int stage, int nexp_stages) {
  return (r == kFBStage) ? (stage < nexp_stages) : (stage == 1);
}

void ResistiveDynGR::BuildFBMask() {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const int nnghbr = pmy_pack->pmb->nnghbr;
  const int n3 = fbmask.extent_int(1), n2 = fbmask.extent_int(2);
  const int n1 = fbmask.extent_int(3);
  // receive ranges of same-level neighbours, (bis, bie, bjs, bje, bks, bke) per buffer
  Kokkos::View<int**, DevMemSpace> rng("resist_fbrng", nnghbr, 6);
  auto hrng = Kokkos::create_mirror_view(rng);
  for (int n = 0; n < nnghbr; ++n) {
    const auto &ib = pbval_fb[0]->recvbuf[n].isame[0];
    hrng(n, 0) = ib.bis;
    hrng(n, 1) = ib.bie;
    hrng(n, 2) = ib.bjs;
    hrng(n, 3) = ib.bje;
    hrng(n, 4) = ib.bks;
    hrng(n, 5) = ib.bke;
  }
  Kokkos::deep_copy(rng, hrng);
  auto &nghbr = pmy_pack->pmb->nghbr;
  auto &mblev = pmy_pack->pmb->mb_lev;
  auto msk = fbmask;
  const bool xon = excise;
  auto exm = exc;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, ks = indcs.ks;
  const int je = (indcs.nx2 > 1) ? indcs.je : js;
  const int ke = (indcs.nx3 > 1) ? indcs.ke : ks;
  par_for("resist_fbmask", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    int f = 0;
    const bool active = (i >= is && i <= ie && j >= js && j <= je && k >= ks && k <= ke);
    for (int n = 0; n < nnghbr && !active; ++n) {
      if (nghbr.d_view(m, n).gid < 0 || nghbr.d_view(m, n).lev != mblev.d_view(m)) {
        continue;
      }
      if (i >= rng(n, 0) && i <= rng(n, 1) && j >= rng(n, 2) && j <= rng(n, 3) &&
          k >= rng(n, 4) && k <= rng(n, 5)) {
        f = 1;
      }
    }
    if (xon && exm(m, k, j, i) == 1) f = 0;  // A2: excised cells keep their own tuple
    msk(m, k, j, i) = f;
  });
  fbmask_set = true;
}

TaskStatus ResistiveDynGR::SendFB(int r) {
  auto *pdg = pmy_pack->pdyngr;
  const int ncw = static_cast<int>(kNWORK);
  const int nw = pmy_pack->pmhd->w0.extent_int(1);
  const int nfb = fbbuf.extent_int(1);
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const int n3 = cwork.extent_int(2), n2 = cwork.extent_int(3), n1 = cwork.extent_int(4);
  auto buf = fbbuf;
  auto cw = cwork;
  auto w0_ = pmy_pack->pmhd->w0;
  auto t_ = pdg->temperature;
  par_for("resist_fb_pack", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    for (int n = 0; n < ncw; ++n) buf(m, n, k, j, i) = cw(m, n, k, j, i);
    for (int n = 0; n < nw; ++n) buf(m, ncw + n, k, j, i) = w0_(m, n, k, j, i);
    buf(m, nfb - 1, k, j, i) = t_(m, 0, k, j, i);
  });
  return pbval_fb[r]->PackAndSendCC(fbbuf, coarse_fbbuf);
}

TaskStatus ResistiveDynGR::RecvFB(int r) {
  TaskStatus ts = pbval_fb[r]->RecvAndUnpackCC(fbbuf, coarse_fbbuf);
  if (ts != TaskStatus::complete) return ts;
  if (!fbmask_set) BuildFBMask();
  auto *pdg = pmy_pack->pdyngr;
  const int ncw = static_cast<int>(kNWORK);
  const int nw = pmy_pack->pmhd->w0.extent_int(1);
  const int nfb = fbbuf.extent_int(1);
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const int n3 = cwork.extent_int(2), n2 = cwork.extent_int(3), n1 = cwork.extent_int(4);
  auto buf = fbbuf;
  auto cw = cwork;
  auto w0_ = pmy_pack->pmhd->w0;
  auto t_ = pdg->temperature;
  auto msk = fbmask;
  par_for("resist_fb_unpack", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    if (msk(m, k, j, i) == 0) return;
    for (int n = 0; n < ncw; ++n) cw(m, n, k, j, i) = buf(m, n, k, j, i);
    for (int n = 0; n < nw; ++n) w0_(m, n, k, j, i) = buf(m, ncw + n, k, j, i);
    t_(m, 0, k, j, i) = buf(m, nfb - 1, k, j, i);
  });
  return TaskStatus::complete;
}

TaskStatus ResistiveDynGR::SendFB1(Driver *d, int stage) {
  if (!FBActive(kFBPre1, stage, d->nexp_stages)) return TaskStatus::complete;
  return SendFB(kFBPre1);
}
TaskStatus ResistiveDynGR::RecvFB1(Driver *d, int stage) {
  if (!FBActive(kFBPre1, stage, d->nexp_stages)) return TaskStatus::complete;
  return RecvFB(kFBPre1);
}
TaskStatus ResistiveDynGR::SendFB2(Driver *d, int stage) {
  if (!FBActive(kFBPre2, stage, d->nexp_stages)) return TaskStatus::complete;
  return SendFB(kFBPre2);
}
TaskStatus ResistiveDynGR::RecvFB2(Driver *d, int stage) {
  if (!FBActive(kFBPre2, stage, d->nexp_stages)) return TaskStatus::complete;
  return RecvFB(kFBPre2);
}
TaskStatus ResistiveDynGR::SendFBS(Driver *d, int stage) {
  if (!FBActive(kFBStage, stage, d->nexp_stages)) return TaskStatus::complete;
  return SendFB(kFBStage);
}
TaskStatus ResistiveDynGR::RecvFBS(Driver *d, int stage) {
  if (!FBActive(kFBStage, stage, d->nexp_stages)) return TaskStatus::complete;
  return RecvFB(kFBStage);
}

//----------------------------------------------------------------------------------------
//! EdgeSolve: upwind edge values of e (Faraday, into pmhd->efld) and h (Ampere, into
//! hfld) from four PLM-reconstructed corner states of the cell E, B (07 §2.2).
//! Inactive directions use the same cell with zero slope and zero normal-field jumps.

TaskStatus ResistiveDynGR::EdgeSolve(Driver *d, int stage) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const int act0 = 1;
  const int act1 = pmy_pack->pmesh->multi_d ? 1 : 0;
  const int act2 = pmy_pack->pmesh->three_d ? 1 : 0;
  const int lo0 = is, lo1 = js, lo2 = ks;
  auto emc_ = emc;
  auto adm = pmy_pack->padm->adm;
  DvceFaceFld4D<Real> bf = pmy_pack->pmhd->b0;
  DvceFaceFld4D<Real> ef = e0;
  auto efld = pmy_pack->pmhd->efld;
  auto hf = hfld;
  const bool probe = Probing();
  auto pe = pedge;
  const bool xon = excise;
  auto exm = exc;

  for (int kk = 0; kk < 3; ++kk) {
    int il = is, iu = ie+1, jl = js, ju = je+1, kl = ks, ku = ke+1;
    if (kk == 0) iu = ie;
    if (kk == 1) ju = je;
    if (kk == 2) ku = ke;
    // A2: the DC variant (unsloped states and jumps where the 4x4 stencil touches an
    // excised cell) is a compile-time branch, rerun only on those edges when excising, so
    // the non-excised kernel is unchanged
    auto edge = KOKKOS_LAMBDA(auto dct, int m, int k, int j, int i) {
      constexpr bool kDC = decltype(dct)::value;
      const int act[3] = {act0, act1, act2};
      const int lo[3] = {lo0, lo1, lo2};
      const int a = (kk + 1)%3, b = (kk + 2)%3;
      const int idx[3] = {i, j, k};

      // metric: average of the (up to) four cells sharing the edge (D1)
      PointMetric pm;
      EdgeMetric(adm, m, kk, idx, act, lo, pm);
      if constexpr (kDC) {
        bool dc = false;
        for (int sa = -2; sa < 2; ++sa) {
          for (int sb = -2; sb < 2; ++sb) {
            if ((!act[a] && sa != -1) || (!act[b] && sb != -1)) continue;
            int c[3];
            c[kk] = idx[kk];
            c[a] = act[a] ? idx[a] + sa : lo[a];
            c[b] = act[b] ? idx[b] + sb : lo[b];
            if (exm(m, c[2], c[1], c[0]) == 1) dc = true;
          }
        }
        if (!dc) return;
      }
      Real E4[2][2][3], B4[2][2][3], E40[2][2][3], B40[2][2][3];
      for (int sa = 0; sa < 2; ++sa) {
        for (int sb = 0; sb < 2; ++sb) {
          int c[3];
          c[kk] = idx[kk];
          c[a] = act[a] ? idx[a] - 1 + sa : lo[a];
          c[b] = act[b] ? idx[b] - 1 + sb : lo[b];
          const Real wa = (sa == 0) ? 0.5 : -0.5;
          const Real wb = (sb == 0) ? 0.5 : -0.5;
          for (int n = 0; n < kNEMC; ++n) {
            const Real q = emc_(m, n, c[2], c[1], c[0]);
            Real v = q;
            if (act[a] && !kDC) {
              int cm[3] = {c[0], c[1], c[2]}, cp[3] = {c[0], c[1], c[2]};
              cm[a] -= 1; cp[a] += 1;
              v += wa*VanLeerSlope(q - emc_(m, n, cm[2], cm[1], cm[0]),
                                   emc_(m, n, cp[2], cp[1], cp[0]) - q);
            }
            if (act[b] && !kDC) {
              int cm[3] = {c[0], c[1], c[2]}, cp[3] = {c[0], c[1], c[2]};
              cm[b] -= 1; cp[b] += 1;
              v += wb*VanLeerSlope(q - emc_(m, n, cm[2], cm[1], cm[0]),
                                   emc_(m, n, cp[2], cp[1], cp[0]) - q);
            }
            if (n < 3) {
              E4[sa][sb][n] = v;
              E40[sa][sb][n] = q;
            } else {
              B4[sa][sb][n-3] = v;
              B40[sa][sb][n-3] = q;
            }
          }
        }
      }
      // A2 one-sided edge: excised corner states are replaced by the mean of the active
      // ones (excised cells hold frozen, possibly singular data)
      bool xc[2][2] = {{false, false}, {false, false}};
      if constexpr (kDC) {
        int nact = 0;
        Real Em[3] = {0.0, 0.0, 0.0}, Bm[3] = {0.0, 0.0, 0.0};
        for (int sa = 0; sa < 2; ++sa) {
          for (int sb = 0; sb < 2; ++sb) {
            int c[3];
            c[kk] = idx[kk];
            c[a] = act[a] ? idx[a] - 1 + sa : lo[a];
            c[b] = act[b] ? idx[b] - 1 + sb : lo[b];
            xc[sa][sb] = (exm(m, c[2], c[1], c[0]) == 1);
            if (!xc[sa][sb]) {
              ++nact;
              for (int n = 0; n < 3; ++n) {
                Em[n] += E4[sa][sb][n];
                Bm[n] += B4[sa][sb][n];
              }
            }
          }
        }
        const Real w = (nact > 0) ? 1.0/static_cast<Real>(nact) : 0.0;
        for (int sa = 0; sa < 2; ++sa) {
          for (int sb = 0; sb < 2; ++sb) {
            if (!xc[sa][sb]) continue;
            for (int n = 0; n < 3; ++n) {
              E4[sa][sb][n] = w*Em[n];
              B4[sa][sb][n] = w*Bm[n];
            }
          }
        }
      }
      const Real sg = SqrtDet(pm.g);
      Real gu[NSPMETRIC];
      MetricInverse(pm.g, gu);
      Real fe[2][2], fh[2][2];
      for (int sa = 0; sa < 2; ++sa) {
        for (int sb = 0; sb < 2; ++sb) {
          Real Ed[3], Bd[3];
          Lower(pm.g, E4[sa][sb], Ed);
          Lower(pm.g, B4[sa][sb], Bd);
          fe[sa][sb] = EdgeEMF(pm.alpha, pm.beta[a], pm.beta[b], Ed[kk],
                               sg*B4[sa][sb][a], sg*B4[sa][sb][b]);
          fh[sa][sb] = EdgeAmpere(pm.alpha, pm.beta[a], pm.beta[b], Bd[kk],
                                  sg*E4[sa][sb][a], sg*E4[sa][sb][b]);
        }
      }

      // normal-field jumps: a-face field across b, b-face field across a
      Real jb_a = 0.0, jb_b = 0.0, je_a = 0.0, je_b = 0.0;
      if (act[b]) {
        int cl[3] = {idx[0], idx[1], idx[2]}, cr[3] = {idx[0], idx[1], idx[2]};
        cl[b] = idx[b] - 1;
        int cll[3] = {cl[0], cl[1], cl[2]}, crr[3] = {cr[0], cr[1], cr[2]};
        cll[b] -= 1; crr[b] += 1;
        Real ul = FaceVal(bf, a, m, cl), ur = FaceVal(bf, a, m, cr);
        Real sl = kDC ? 0.0 : VanLeerSlope(ul - FaceVal(bf, a, m, cll), ur - ul);
        Real sr = kDC ? 0.0 : VanLeerSlope(ur - ul, FaceVal(bf, a, m, crr) - ur);
        jb_a = (ur - 0.5*sr) - (ul + 0.5*sl);
        ul = FaceVal(ef, a, m, cl); ur = FaceVal(ef, a, m, cr);
        sl = kDC ? 0.0 : VanLeerSlope(ul - FaceVal(ef, a, m, cll), ur - ul);
        sr = kDC ? 0.0 : VanLeerSlope(ur - ul, FaceVal(ef, a, m, crr) - ur);
        je_a = (ur - 0.5*sr) - (ul + 0.5*sl);
      }
      if (act[a]) {
        int cl[3] = {idx[0], idx[1], idx[2]}, cr[3] = {idx[0], idx[1], idx[2]};
        cl[a] = idx[a] - 1;
        int cll[3] = {cl[0], cl[1], cl[2]}, crr[3] = {cr[0], cr[1], cr[2]};
        cll[a] -= 1; crr[a] += 1;
        Real ul = FaceVal(bf, b, m, cl), ur = FaceVal(bf, b, m, cr);
        Real sl = kDC ? 0.0 : VanLeerSlope(ul - FaceVal(bf, b, m, cll), ur - ul);
        Real sr = kDC ? 0.0 : VanLeerSlope(ur - ul, FaceVal(bf, b, m, crr) - ur);
        jb_b = (ur - 0.5*sr) - (ul + 0.5*sl);
        ul = FaceVal(ef, b, m, cl); ur = FaceVal(ef, b, m, cr);
        sl = kDC ? 0.0 : VanLeerSlope(ul - FaceVal(ef, b, m, cll), ur - ul);
        sr = kDC ? 0.0 : VanLeerSlope(ur - ul, FaceVal(ef, b, m, crr) - ur);
        je_b = (ur - 0.5*sr) - (ul + 0.5*sl);
      }
      if constexpr (kDC) {
        // a-faces across b: corners (0,sb),(1,sb); b-faces: corners (sa,0),(sa,1)
        if ((xc[0][0] && xc[1][0]) || (xc[0][1] && xc[1][1])) { jb_a = 0.0; je_a = 0.0; }
        if ((xc[0][0] && xc[0][1]) || (xc[1][0] && xc[1][1])) { jb_b = 0.0; je_b = 0.0; }
      }
      Real aap, aam, abp, abm;
      LightSpeeds(pm.alpha, pm.beta[a], InverseDiag(gu, a), aap, aam);
      LightSpeeds(pm.alpha, pm.beta[b], InverseDiag(gu, b), abp, abm);
      const Real ev = EdgeUpwind(fe, jb_a, jb_b, aap, aam, abp, abm);
      const Real hv = EdgeUpwind(fh, je_a, je_b, aap, aam, abp, abm);
      if (probe) {
        // 07 v2.9 §3.2.4(e) item 6: unsloped average, sloped average, full value
        Real fe0[2][2];
        for (int sa = 0; sa < 2; ++sa) {
          for (int sb = 0; sb < 2; ++sb) {
            Real Ed[3];
            Lower(pm.g, E40[sa][sb], Ed);
            fe0[sa][sb] = EdgeEMF(pm.alpha, pm.beta[a], pm.beta[b], Ed[kk],
                                  sg*B40[sa][sb][a], sg*B40[sa][sb][b]);
          }
        }
        pe(m, 3*kk + kPEdgeAvg, k, j, i) = EdgeUpwind(fe0, 0.0, 0.0, aap, aam, abp, abm);
        pe(m, 3*kk + kPEdgeSlope, k, j, i) = EdgeUpwind(fe, 0.0, 0.0, aap, aam, abp, abm);
        pe(m, 3*kk + kPEdgeFull, k, j, i) = ev;
      }
      if (kk == 0) {
        efld.x1e(m, k, j, i) = ev;
        hf.x1e(m, k, j, i) = hv;
      } else if (kk == 1) {
        efld.x2e(m, k, j, i) = ev;
        hf.x2e(m, k, j, i) = hv;
      } else {
        efld.x3e(m, k, j, i) = ev;
        hf.x3e(m, k, j, i) = hv;
      }
    };
    par_for("resist_edge", DevExeSpace(), 0, nmb1, kl, ku, jl, ju, il, iu,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      edge(std::false_type(), m, k, j, i);
    });
    if (xon) {
      par_for("resist_edge_dc", DevExeSpace(), 0, nmb1, kl, ku, jl, ju, il, iu,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        edge(std::true_type(), m, k, j, i);
      });
    }
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! A2: save (restore = false) or restore the active E~ faces whose two cells are both
//! excised. Separate kernels, so the CTE kernels are unchanged.

void ResistiveDynGR::ExcFreeze(bool restore) {
  if (restore) {
    ExcCopy(esav, e0);
  } else {
    ExcCopy(e0, esav);
  }
}

//----------------------------------------------------------------------------------------
//! A2: copy the active-range faces whose two cells are both excised from src to dst.

void ResistiveDynGR::ExcCopy(const DvceFaceFld4D<Real> &src,
                             const DvceFaceFld4D<Real> &dst) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const bool multi_d = pmy_pack->pmesh->multi_d;
  const bool three_d = pmy_pack->pmesh->three_d;
  auto exm = exc;
  const int ju = multi_d ? je + 1 : je, ku = three_d ? ke + 1 : ke;
  const int ni[3] = {ie + 1, ie, ie}, nj[3] = {je, ju, je}, nk[3] = {ke, ke, ku};
  for (int d = 0; d < 3; ++d) {
    if (d == 1 && !multi_d) continue;
    if (d == 2 && !three_d) continue;
    auto s = (d == 0) ? src.x1f : ((d == 1) ? src.x2f : src.x3f);
    auto t = (d == 0) ? dst.x1f : ((d == 1) ? dst.x2f : dst.x3f);
    par_for("resist_exccopy", DevExeSpace(), 0, nmb1, ks, nk[d], js, nj[d], is, ni[d],
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      const int im = (d == 0) ? i - 1 : i, jm = (d == 1) ? j - 1 : j;
      const int km = (d == 2) ? k - 1 : k;
      if (exm(m, k, j, i) != 1 || exm(m, km, jm, im) != 1) return;
      t(m, k, j, i) = s(m, k, j, i);
    });
  }
}

//----------------------------------------------------------------------------------------
//! A2: restore B on faces between two excised cells after MHD::CT (task MHD_RExcB).

TaskStatus ResistiveDynGR::ExcFreezeB(Driver *pdriver, int stage) {
  if (excise) ExcCopy(bsav, pmy_pack->pmhd->b0);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! Charge balance (see the header). Rank-local sums.

void ResistiveDynGR::SurfaceSums(const DvceFaceFld4D<Real> &f, Real s[2]) const {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb = pmy_pack->nmb_thispack;
  const bool multi_d = pmy_pack->pmesh->multi_d;
  const bool three_d = pmy_pack->pmesh->three_d;
  auto exm = exc;
  const bool xon = excise;  // s[1] = 0 without excision (exc is a dummy then)
  auto &size = pmy_pack->pmb->mb_size;
  auto &bcs = pmy_pack->pmb->mb_bcs;
  s[0] = s[1] = 0.0;
  for (int d = 0; d < 3; ++d) {
    if (d == 1 && !multi_d) continue;
    if (d == 2 && !three_d) continue;
    auto fv = (d == 0) ? f.x1f : ((d == 1) ? f.x2f : f.x3f);
    const int iu = (d == 0) ? ie + 1 : ie, ju = (d == 1) ? je + 1 : je;
    const int ku = (d == 2) ? ke + 1 : ke;
    const int lo = (d == 0) ? is : ((d == 1) ? js : ks);
    const int hi = (d == 0) ? ie + 1 : ((d == 1) ? je + 1 : ke + 1);
    Real s0 = 0.0, s1 = 0.0;
    Kokkos::parallel_reduce("resist_qsurf",
        Kokkos::MDRangePolicy<Kokkos::Rank<4>>(DevExeSpace(), {0, ks, js, is},
                                               {nmb, ku + 1, ju + 1, iu + 1}),
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, Real &a0,
                  Real &a1) {
      const int n = (d == 0) ? i : ((d == 1) ? j : k);
      const int im = (d == 0) ? i - 1 : i, jm = (d == 1) ? j - 1 : j;
      const int km = (d == 2) ? k - 1 : k;
      const Real dA = (d == 0) ? size.d_view(m).dx2*size.d_view(m).dx3
                    : ((d == 1) ? size.d_view(m).dx1*size.d_view(m).dx3
                                : size.d_view(m).dx1*size.d_view(m).dx2);
      const Real v = fv(m, k, j, i)*dA;
      const BoundaryFlag bl = bcs.d_view(m, 2*d), bh = bcs.d_view(m, 2*d + 1);
      if (n == lo && bl != BoundaryFlag::block && bl != BoundaryFlag::periodic) a0 -= v;
      if (n == hi && bh != BoundaryFlag::block && bh != BoundaryFlag::periodic) a0 += v;
      if (!xon) return;
      const bool xl = exm(m, km, jm, im) == 1, xr = exm(m, k, j, i) == 1;
      if (xr && !xl && n > lo) a1 += v;   // active cell on the low side
      if (xl && !xr && n < hi) a1 -= v;   // active cell on the high side
    }, Kokkos::Sum<Real>(s0), Kokkos::Sum<Real>(s1));
    s[0] += s0;
    s[1] += s1;
  }
}

void ResistiveDynGR::QaccFaceSolve(bool after) {
  Real s[2];
  SurfaceSums(e0, s);
  if (!after) {
    qsurf_pre[0] = s[0];
    qsurf_pre[1] = s[1];
    return;
  }
  for (int a = 0; a < 2; ++a) qacc[a] -= s[a] - qsurf_pre[a];
}

void ResistiveDynGR::ActiveCharge(Real *q, Real *qabs, Real *qmax) const {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb = pmy_pack->nmb_thispack;
  const bool multi_d = pmy_pack->pmesh->multi_d;
  const bool three_d = pmy_pack->pmesh->three_d;
  const bool xon = excise;
  auto exm = exc;
  auto &size = pmy_pack->pmb->mb_size;
  auto e1_ = e0.x1f, e2_ = e0.x2f, e3_ = e0.x3f;
  Real qs = 0.0, qa = 0.0, qm = 0.0;
  Kokkos::parallel_reduce("resist_qact",
      Kokkos::MDRangePolicy<Kokkos::Rank<4>>(DevExeSpace(), {0, ks, js, is},
                                             {nmb, ke + 1, je + 1, ie + 1}),
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, Real &a, Real &aa,
                Real &b) {
    if (xon && exm(m, k, j, i) == 1) return;
    const Real dx1 = size.d_view(m).dx1, dx2 = size.d_view(m).dx2;
    const Real dx3 = size.d_view(m).dx3;
    Real dq = (e1_(m, k, j, i+1) - e1_(m, k, j, i))/dx1;
    if (multi_d) dq += (e2_(m, k, j+1, i) - e2_(m, k, j, i))/dx2;
    if (three_d) dq += (e3_(m, k+1, j, i) - e3_(m, k, j, i))/dx3;
    a += dq*dx1*dx2*dx3;
    aa += fabs(dq)*dx1*dx2*dx3;
    b = fmax(b, fabs(dq));
  }, Kokkos::Sum<Real>(qs), Kokkos::Sum<Real>(qa), Kokkos::Max<Real>(qm));
#if MPI_PARALLEL_ENABLED
  Real sm[2] = {qs, qa};
  MPI_Allreduce(MPI_IN_PLACE, sm, 2, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  qs = sm[0];
  qa = sm[1];
  MPI_Allreduce(MPI_IN_PLACE, &qm, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  *q = qs;
  *qabs = qa;
  *qmax = qm;
}

//----------------------------------------------------------------------------------------
//! CTE: E~ = gam0 E~ + gam1 E~(n) - beta dt [curl h* + qflx]  (same stencil and sign as
//! MHD::CT with e -> h). All three components are updated in every dimensionality
//! because the convective charge current drives E~^1 even in 1D.

TaskStatus ResistiveDynGR::CTE(Driver *pdriver, int stage) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  Real gam0 = pdriver->gam0[stage-1];
  Real gam1 = pdriver->gam1[stage-1];
  Real beta_dt = (pdriver->beta[stage-1])*(pmy_pack->pmesh->dt);
  bool multi_d = pmy_pack->pmesh->multi_d;
  bool three_d = pmy_pack->pmesh->three_d;
  auto h1 = hfld.x1e;
  auto h2 = hfld.x2e;
  auto h3 = hfld.x3e;
  auto &mbsize = pmy_pack->pmb->mb_size;

  // freeze_background: record E~_pre = gam0 E~ + gam1 E~(n) before the first update
  const bool frz = params.freeze_background;
  if (frz && !esrc_set && (pmy_pack->pmesh->ncycle != 0 || stage != 1)) {
    FreezeFile(false);  // restart: esrc recorded by the cycle-0 run
  }
  const bool capture = frz && !esrc_set;
  if (capture) FreezeBackground(gam0, gam1, beta_dt, 0);

  // S3-Q / GR2a(iii): the convective face current of this stage, as applied below
  if (qc_mode > 0) QCStoreConv(pdriver, stage);
  // A2: E~ is frozen on faces between two excised cells (saved here, restored below)
  if (excise) ExcFreeze(false);
  auto ex1 = e0.x1f, ex1o = e1.x1f, q1 = qflx.x1f;
  par_for("CTE-e1", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie+1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real v = gam0*ex1(m,k,j,i) + gam1*ex1o(m,k,j,i);
    if (multi_d) {
      v -= beta_dt*(h3(m,k,j+1,i) - h3(m,k,j,i))/mbsize.d_view(m).dx2;
    }
    if (three_d) {
      v += beta_dt*(h2(m,k+1,j,i) - h2(m,k,j,i))/mbsize.d_view(m).dx3;
    }
    ex1(m,k,j,i) = v - beta_dt*q1(m,k,j,i);
  });

  auto ex2 = e0.x2f, ex2o = e1.x2f, q2 = qflx.x2f;
  par_for("CTE-e2", DevExeSpace(), 0, nmb1, ks, ke, js, je+1, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real v = gam0*ex2(m,k,j,i) + gam1*ex2o(m,k,j,i);
    v += beta_dt*(h3(m,k,j,i+1) - h3(m,k,j,i))/mbsize.d_view(m).dx1;
    if (three_d) {
      v -= beta_dt*(h1(m,k+1,j,i) - h1(m,k,j,i))/mbsize.d_view(m).dx3;
    }
    ex2(m,k,j,i) = v - beta_dt*q2(m,k,j,i);
  });

  auto ex3 = e0.x3f, ex3o = e1.x3f, q3 = qflx.x3f;
  par_for("CTE-e3", DevExeSpace(), 0, nmb1, ks, ke+1, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real v = gam0*ex3(m,k,j,i) + gam1*ex3o(m,k,j,i);
    v -= beta_dt*(h2(m,k,j,i+1) - h2(m,k,j,i))/mbsize.d_view(m).dx1;
    if (multi_d) {
      v += beta_dt*(h1(m,k,j+1,i) - h1(m,k,j,i))/mbsize.d_view(m).dx2;
    }
    ex3(m,k,j,i) = v - beta_dt*q3(m,k,j,i);
  });
  if (excise) {
    ExcFreeze(true);
    Real sq[2];
    SurfaceSums(qflx, sq);
    for (int a = 0; a < 2; ++a) qacc[a] = gam0*qacc[a] + gam1*qacc_n[a] + beta_dt*sq[a];
  }
  if (frz) {
    if (capture) {
      FreezeBackground(gam0, gam1, beta_dt, 1);
      FreezeFile(true);
    }
    FreezeBackground(gam0, gam1, beta_dt, 2);
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! resistive_freeze_background (test only): eta-compensation of the initial state. The
//! discrete explicit E~ RHS of the initial data, -[curl h* + qflx](t=0), is recorded once
//! and subtracted in every later stage, so that the initial equilibrium is an exact
//! discrete steady state (its resistive and numerical diffusion are cancelled) while
//! perturbations evolve normally. mode 0: esrc = E~_pre; 1: esrc = -(E~ - esrc)/(beta
//! dt); 2: E~ += beta dt esrc.

void ResistiveDynGR::FreezeBackground(Real gam0, Real gam1, Real beta_dt, int mode) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  for (int d = 0; d < 3; ++d) {
    auto ex = (d == 0) ? e0.x1f : ((d == 1) ? e0.x2f : e0.x3f);
    auto eo = (d == 0) ? e1.x1f : ((d == 1) ? e1.x2f : e1.x3f);
    auto es = (d == 0) ? esrc.x1f : ((d == 1) ? esrc.x2f : esrc.x3f);
    par_for("resist_freeze", DevExeSpace(), 0, nmb1, ks, ke + (d == 2), js,
            je + (d == 1), is, ie + (d == 0),
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      if (mode == 0) {
        es(m,k,j,i) = gam0*ex(m,k,j,i) + gam1*eo(m,k,j,i);
      } else if (mode == 1) {
        es(m,k,j,i) = -(ex(m,k,j,i) - es(m,k,j,i))/beta_dt;
      } else {
        ex(m,k,j,i) += beta_dt*es(m,k,j,i);
      }
    });
  }
  if (mode == 1) esrc_set = true;
}

//----------------------------------------------------------------------------------------
//! esrc sidecar, one file per rank: magic, nmb, the MeshBlock gids, then x1f/x2f/x3f raw.
//! A restart must use the same MeshBlock decomposition and rank count as the cycle-0 run
//! that wrote it (checked).

void ResistiveDynGR::FreezeFile(bool write) {
  const int magic = 0x45535243;
  int nmb = pmy_pack->nmb_thispack;
  auto &gid = pmy_pack->pmb->mb_gid.h_view;
  auto fail = [&](const char *msg) {
    std::cout << "### FATAL ERROR: <mhd> resistive_freeze_background " << msg << " '"
              << esrc_fname << "' (a restart needs the sidecar written by the cycle-0 "
              << "run with the same decomposition)" << std::endl;
    std::exit(EXIT_FAILURE);
  };
  FILE *fp = std::fopen(esrc_fname.c_str(), write ? "wb" : "rb");
  if (fp == nullptr) fail(write ? "cannot write" : "cannot read");
  bool ok = true;
  if (write) {
    ok = std::fwrite(&magic, sizeof(int), 1, fp) == 1 &&
         std::fwrite(&nmb, sizeof(int), 1, fp) == 1;
    for (int m = 0; m < nmb && ok; ++m) {
      int g = gid(m);
      ok = std::fwrite(&g, sizeof(int), 1, fp) == 1;
    }
  } else {
    int hdr[2] = {0, 0};
    ok = std::fread(hdr, sizeof(int), 2, fp) == 2 && hdr[0] == magic && hdr[1] == nmb;
    for (int m = 0; m < nmb && ok; ++m) {
      int g = -1;
      ok = std::fread(&g, sizeof(int), 1, fp) == 1 && g == gid(m);
    }
  }
  for (int d = 0; d < 3 && ok; ++d) {
    auto es = (d == 0) ? esrc.x1f : ((d == 1) ? esrc.x2f : esrc.x3f);
    auto h = Kokkos::create_mirror_view(es);
    size_t n = h.size();
    if (write) {
      Kokkos::deep_copy(h, es);
      ok = std::fwrite(h.data(), sizeof(Real), n, fp) == n;
    } else {
      ok = std::fread(h.data(), sizeof(Real), n, fp) == n;
      if (ok) Kokkos::deep_copy(es, h);
    }
  }
  if (!write && ok && std::fgetc(fp) != EOF) ok = false;
  std::fclose(fp);
  if (!ok) fail(write ? "write error on" : "mismatched or truncated");
  if (!write) esrc_set = true;
}

//----------------------------------------------------------------------------------------
//! E~ += sum_{s <= istage-2} a_twid[istage-2][s] dt R_s on all faces (IonNeutral form).

void ResistiveDynGR::AddImexSources(Driver *pdriver, int istage) {
  if (istage <= 1) return;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int n1 = indcs.nx1 + 2*indcs.ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng) : 1;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  Real adt[4] = {0.0, 0.0, 0.0, 0.0};
  for (int s = 0; s <= istage-2; ++s) {
    adt[s] = pdriver->a_twid[istage-2][s]*(pmy_pack->pmesh->dt);
  }
  const int ns = istage - 1;
  auto rs = pdriver->impl_src_e;
  auto ex1 = e0.x1f, ex2 = e0.x2f, ex3 = e0.x3f;
  par_for("resist_imex_add", DevExeSpace(), 0, nmb1, 0, n3, 0, n2, 0, n1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    for (int s = 0; s < ns; ++s) {
      const Real w = adt[s];
      if (w == 0.0) continue;
      if (k < n3 && j < n2) ex1(m,k,j,i) += w*rs(s,m,0,k,j,i);
      if (k < n3 && i < n1) ex2(m,k,j,i) += w*rs(s,m,1,k,j,i);
      if (j < n2 && i < n1) ex3(m,k,j,i) += w*rs(s,m,2,k,j,i);
    }
  });
}

//----------------------------------------------------------------------------------------
//! K5-run histogram output: per binning (sigM = B^2/rho, magn = b^2/(rho h)), one row
//! per decade with the counts accumulated since the previous row (cells of the implicit
//! solve, converged, C-retry, fallback (any non-Newton exit), pre-step inadmissible,
//! sigma_M-ceiling activations, floored, E^2 > B^2, converged through the sigma dt
//! continuation; 07 v2.8 §3.2.3(e): FA accepted/rejected, blend, pure IL, IL floored,
//! keep). With FA/blend or d4 keep on (FA + blend is the default since 07 v2.9), also
//! the <basename>.rlog.txt histograms (ProtoLog).

void ResistiveDynGR::MaybeWriteHist(const Real t_end, const int cycle) {
  if (!(hist_dt > 0.0) || t_end < hist_next*(1.0 - 1.0e-12)) return;
  while (hist_next <= t_end*(1.0 + 1.0e-12)) hist_next += hist_dt;
  int64_t h[kHistBinnings][kHistBins][kHNCounters];
  hist.Read(h);
  hist.Reset();
  if (params.Prototype()) MaybeWriteRLog(t_end, cycle);
  if (params.dup_diag) {
    int64_t dc[2];
    Real dm[2];
    SyncDuplicated(kDupDiag, dc, dm);
    if (global_variable::my_rank == 0) {
      FILE *fd = std::fopen(dup_fname.c_str(), dup_header ? "a" : "w");
      if (fd != nullptr) {
        std::fseek(fd, 0, SEEK_END);
        if (std::ftell(fd) == 0) {
          std::fprintf(fd, "# time cycle E_cnt E_max B_cnt B_max (item G duplicated "
                           "same-level faces)\n");
        }
        std::fprintf(fd, "%.10e %d %" PRId64 " %.6e %" PRId64 " %.6e\n", t_end, cycle,
                     dc[0], dm[0], dc[1], dm[1]);
        std::fclose(fd);
      }
    }
    dup_header = true;
  }
  if (global_variable::my_rank != 0) return;
  // a new run overwrites, a restart appends (header only if the file is new)
  FILE *fp = std::fopen(hist_fname.c_str(), hist_header ? "a" : "w");
  if (fp == nullptr) return;
  std::fseek(fp, 0, SEEK_END);
  if (std::ftell(fp) == 0) {
    std::fprintf(fp, "# binning time cycle bin log10_lo cells converged retry fallback "
                     "prestep_inadmissible ceiling floor e_gt_b continued fa fa_reject "
                     "blend il il_floor keep\n");
  }
  hist_header = true;
  const char *label[kHistBinnings] = {"sigM", "magn"};
  for (int s = 0; s < kHistBinnings; ++s) {
    for (int b = 0; b < kHistBins; ++b) {
      std::fprintf(fp, "%s %.10e %d %d %d", label[s], t_end, cycle, b,
                   (b == 0) ? -99 : b - 3);
      for (int c = 0; c < kHNCounters; ++c) std::fprintf(fp, " %" PRId64, h[s][b][c]);
      std::fprintf(fp, "\n");
    }
  }
  std::fclose(fp);
}

//! rlog rows: "set time cycle magn_bin max", then the kLogBins counts (bin 0: < 1e-12,
//! bin 1 + q: [1e-12 10^(q/4), 1e-12 10^((q+1)/4)), last: >= 1e2 or NaN); max is the
//! exact maximum of the set over all magn bins in the interval.
void ResistiveDynGR::MaybeWriteRLog(const Real t_end, const int cycle) {
  int64_t h[kNLogSets][kHistBins][kLogBins];
  Real mx[kNLogSets][kHistBins];
  plog.Read(h, mx);
  plog.Reset();
  Real rde = resplit_de;
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &rde, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  if (global_variable::my_rank != 0) return;
  FILE *fp = std::fopen(rlog_fname.c_str(), rlog_header ? "a" : "w");
  if (fp == nullptr) return;
  std::fseek(fp, 0, SEEK_END);
  if (std::ftell(fp) == 0) {
    std::fprintf(fp, "# set time cycle magn_bin max counts[%d] (bin 0 < 1e-12, bin 1+q "
                     "from 1e-12*10^(q/4), bin %d >= 1e2 or NaN)\n", kLogBins,
                 kLogBins - 1);
  }
  rlog_header = true;
  const char *label[kNLogSets] = {"eps_d4", "eps_d4_flagged", "fa_deficit", "doff",
                                  "exc_layer"};
  for (int s = 0; s < kNLogSets; ++s) {
    if (s == kLogDoff && !params.Offset()) continue;
    if (s == kLogExcLayer && !excise) continue;
    for (int b = 0; b < kHistBins; ++b) {
      std::fprintf(fp, "%s %.10e %d %d %.6e", label[s], t_end, cycle, b, mx[s][b]);
      for (int c = 0; c < kLogBins; ++c) std::fprintf(fp, " %" PRId64, h[s][b][c]);
      std::fprintf(fp, "\n");
    }
  }
  // resistive_d4 = resplit: cumulative volume-integrated EM energy change (since the
  // start of this run segment)
  if (params.d4 == D4Mode::resplit) {
    std::fprintf(fp, "resplit_de %.10e %d -1 %.10e\n", t_end, cycle, rde);
  }
  std::fclose(fp);
}

//----------------------------------------------------------------------------------------
//! rfail rows: "cycle stage reason rbin count" (nonzero counts only; cycle 1-based, stage
//! = ImEx istage, reason = FailReason, rbin = floor(r/dx) from rfail_center or 0).

void ResistiveDynGR::WriteRFail(const int cycle, const int stage) {
  std::vector<int64_t> c(kRFailReasons*kRFailRBins);
  rfail.Read(c.data());
  rfail.Reset();
  if (global_variable::my_rank != 0) return;
  FILE *fp = std::fopen(rfail_fname.c_str(), rfail_header ? "a" : "w");
  if (fp == nullptr) return;
  std::fseek(fp, 0, SEEK_END);
  if (std::ftell(fp) == 0) {
    std::fprintf(fp, "# cycle stage reason rbin count (reason: 1 prestep_inadmissible "
                     "2 all_floored 3 c2p_error 4 no_descent 5 singular_jacobian 6 maxit "
                     "7 continuation_stalled; rbin: r/dx from (%g, %g, %g)%s)\n",
                 rfail_center[0], rfail_center[1], rfail_center[2],
                 rfail_center_set ? "" : ", no centre: single bin 0");
  }
  rfail_header = true;
  for (int r = 0; r < kRFailReasons; ++r) {
    for (int b = 0; b < kRFailRBins; ++b) {
      const int64_t n = c[r*kRFailRBins + b];
      if (n > 0) std::fprintf(fp, "%d %d %d %d %" PRId64 "\n", cycle, stage, r, b, n);
    }
  }
  std::fclose(fp);
}

//----------------------------------------------------------------------------------------
//! Restart state: hist_dt, hist_next, Newton counters, pending histogram counts.

std::size_t ResistiveDynGR::CheckRestartHeader(const char *hdr) {
  uint32_t ver, size;
  std::memcpy(&ver, hdr + 8, sizeof(uint32_t));
  std::memcpy(&size, hdr + 8 + sizeof(uint32_t), sizeof(uint32_t));
  if (std::memcmp(hdr, kRestartMagic, 8) != 0) {
    Fatal(__LINE__, "resistive restart block has no format tag: the restart file was "
          "written by a binary older than the R1 tag (07 v2.6) or without "
          "<mhd> resistive = true; it cannot be read by this binary.");
  }
  if ((ver < 2 || ver > kRestartVersion) || size != RestartStateSize(ver)) {
    Fatal(__LINE__, "resistive restart block format mismatch: file version " +
          std::to_string(ver) + " (" + std::to_string(size) + " bytes), this binary "
          "reads version 2 (" + std::to_string(RestartStateSize(2)) + " bytes) or 3.." +
          std::to_string(kRestartVersion) + " (" +
          std::to_string(RestartStateSize()) + " bytes).");
  }
  return size;
}

uint32_t ResistiveDynGR::RestartFileVersion(const char *hdr) {
  uint32_t ver;
  std::memcpy(&ver, hdr + 8, sizeof(uint32_t));
  return ver;
}

void ResistiveDynGR::PackRestartState(char *buf) const {
  int64_t ns[kNewtonNCounters];
  int64_t h[kHistBinnings][kHistBins][kHNCounters];
  newton.Read(ns);
  hist.Read(h);
  const uint32_t ver = kRestartVersion;
  const uint32_t size = static_cast<uint32_t>(RestartStateSize());
  std::memcpy(buf, kRestartMagic, 8);
  std::memcpy(buf + 8, &ver, sizeof(uint32_t));
  std::memcpy(buf + 8 + sizeof(uint32_t), &size, sizeof(uint32_t));
  buf += RestartHeaderSize();
  std::size_t o = 0;
  std::memcpy(buf + o, &hist_dt, sizeof(Real)); o += sizeof(Real);
  std::memcpy(buf + o, &hist_next, sizeof(Real)); o += sizeof(Real);
  std::memcpy(buf + o, ns, sizeof(ns)); o += sizeof(ns);
  std::memcpy(buf + o, h, sizeof(h)); o += sizeof(h);
  const uint32_t has_doff[2] = {params.Offset() ? 1u : 0u, 0u};
  std::memcpy(buf + o, has_doff, sizeof(has_doff));
}

void ResistiveDynGR::UnpackRestartState(const char *buf, const std::size_t size) {
  int64_t ns[kNewtonNCounters];
  int64_t h[kHistBinnings][kHistBins][kHNCounters];
  Real dt_rst, next_rst;
  std::size_t o = 0;
  std::memcpy(&dt_rst, buf + o, sizeof(Real)); o += sizeof(Real);
  std::memcpy(&next_rst, buf + o, sizeof(Real)); o += sizeof(Real);
  std::memcpy(ns, buf + o, sizeof(ns)); o += sizeof(ns);
  std::memcpy(h, buf + o, sizeof(h)); o += sizeof(h);
  uint32_t has_doff = 0;
  if (size >= o + 2*sizeof(uint32_t)) std::memcpy(&has_doff, buf + o, sizeof(uint32_t));
  if ((has_doff != 0) != params.Offset()) {
    Fatal(__LINE__, std::string("resistive restart: the file ") +
          (has_doff ? "holds" : "has no") + " persistent cell offset dE_c but this run "
          "has <mhd> resistive_d4 " + (params.Offset() ? "= offset|offset_emc" :
          "!= offset|offset_emc") + " (07 v2.10 §3.2.5(e)); restart with the key of "
          "the run that wrote the file.");
  }
  newton.Load(ns);
  hist.Load(h);
  if (dt_rst == hist_dt) hist_next = next_rst;
  hist_header = true;  // continue the run's rhist file (and rlog/rfail, if present)
  rlog_header = true;
  rfail_header = true;
  dup_header = true;
  restarted = true;
}

void ResistiveDynGR::RestoreRestartPrims() {
  if (!rst_prims) return;
  auto *pmhd = pmy_pack->pmhd;
  const int nmb = pmy_pack->nmb_thispack;
  const int nw = pmhd->nmhd + pmhd->nscalars;
  const auto all = Kokkos::ALL;
  const auto mb = std::make_pair(0, nmb);
  Kokkos::deep_copy(Kokkos::subview(pmhd->u0, mb, all, all, all, all), rst_u0);
  Kokkos::deep_copy(Kokkos::subview(pmhd->w0, mb, all, all, all, all),
                    Kokkos::subview(rst_wt, all, std::make_pair(0, nw), all, all, all));
  Kokkos::deep_copy(Kokkos::subview(pmy_pack->pdyngr->temperature, mb, all, all, all,
                                    all),
                    Kokkos::subview(rst_wt, all, std::make_pair(nw, nw + 1), all, all,
                                    all));
  rst_u0 = DvceArray5D<Real>();
  rst_wt = DvceArray5D<Real>();
  rst_prims = false;
}

}  // namespace resistive
