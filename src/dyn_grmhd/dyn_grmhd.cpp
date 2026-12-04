//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dyngr.cpp
//! \brief implementation of functions for DynGRMHD and DynGRMHDPS controlling the task
//! list

#include <math.h>
#include <cstdio>

#include <iostream>
#include <string>
#include <vector>
#include <algorithm>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "tasklist/task_list.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "bvals/bvals.hpp"
#include "mhd/mhd.hpp"
#include "z4c/z4c.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/coordinates.hpp"
#include "z4c/tmunu.hpp"
#include "dyn_grmhd.hpp"
#include "tasklist/numerical_relativity.hpp"

#include "eos/primitive_solver_hyd.hpp"
#include "eos/primitive-solver/idealgas.hpp"
#include "eos/primitive-solver/eos_compose.hpp"
#include "eos/primitive-solver/eos_hybrid.hpp"
#include "eos/primitive-solver/piecewise_polytrope.hpp"
#include "eos/primitive-solver/reset_floor.hpp"

void CfcOptStateChecksum(Mesh *pm, int stage);   // cfc_opt diagnostic (driver.cpp), global
extern int cfcopt_c2p_replay;   // <time> c2p_replay (driver.cpp), default 0 = off

namespace {
// magweb C-111 diagnostic: compare a replayed con2prim result with the reference result,
// bit for bit, per MeshBlock. Counts differing cells of w0, temperature and u0 (interior
// and ghost) and the flat index of the first differing w0 / temperature cell.
struct C2PReplayStats {
  long calls = 0, reps = 0, bad_reps = 0, bad_cells = 0;
};
C2PReplayStats c2pr_stats;

// returns the number of differing cells over all fields; prints one line per differing block
long C2PReplayCompare(Mesh *pm, int stage, int rep, const DvceArray5D<Real> &w,
                      const DvceArray5D<Real> &wr, const DvceArray5D<Real> &t,
                      const DvceArray5D<Real> &tr, const DvceArray5D<Real> &u,
                      const DvceArray5D<Real> &ur) {
  const int nmb = pm->pmb_pack->nmb_thispack;
  auto &id = pm->mb_indcs;
  const int is = id.is, ie = id.ie, js = id.js, je = id.je, ks = id.ks, ke = id.ke;
  const int nk = w.extent_int(2), nj = w.extent_int(3), ni = w.extent_int(4);
  const int ncc = nk*nj*ni;
  const int nvw = w.extent_int(1), nvt = t.extent_int(1), nvu = u.extent_int(1);
  // res: 0 w0 int, 1 w0 ghost, 2 temp int, 3 temp ghost, 4 u0 int, 5 u0 ghost,
  //      6 first w0 flat idx, 7 first temp flat idx (ncc*nv if none)
  DvceArray2D<int> res("c2pr_res", nmb, 8);
  Kokkos::parallel_for("c2pr_cmp", Kokkos::TeamPolicy<>(DevExeSpace(), nmb, Kokkos::AUTO),
  KOKKOS_LAMBDA(const TeamMember_t &tm) {
    const int m = tm.league_rank();
    int c[6] = {0, 0, 0, 0, 0, 0};
    int fw = nvw*ncc, ft = nvt*ncc;
    auto cnt = [&](const DvceArray5D<Real> &a, const DvceArray5D<Real> &b, int nv,
                   int &ci, int &cg, int &first) {
      int si = 0, sg = 0, fm = nv*ncc;
      Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, nv*ncc),
      [&](const int idx, int &acc) {
        int q = idx;
        const int i = q%ni; q /= ni; const int j = q%nj; q /= nj; const int k = q%nk;
        const int v = q/nk;
        const bool in = (i >= is && i <= ie && j >= js && j <= je && k >= ks && k <= ke);
        const bool d = Kokkos::bit_cast<uint64_t>(a(m, v, k, j, i)) !=
                       Kokkos::bit_cast<uint64_t>(b(m, v, k, j, i));
        acc += (d && in) ? 1 : 0;
      }, si);
      Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, nv*ncc),
      [&](const int idx, int &acc) {
        int q = idx;
        const int i = q%ni; q /= ni; const int j = q%nj; q /= nj; const int k = q%nk;
        const int v = q/nk;
        const bool in = (i >= is && i <= ie && j >= js && j <= je && k >= ks && k <= ke);
        const bool d = Kokkos::bit_cast<uint64_t>(a(m, v, k, j, i)) !=
                       Kokkos::bit_cast<uint64_t>(b(m, v, k, j, i));
        acc += (d && !in) ? 1 : 0;
      }, sg);
      Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, nv*ncc),
      [&](const int idx, int &acc) {
        int q = idx;
        const int i = q%ni; q /= ni; const int j = q%nj; q /= nj; const int k = q%nk;
        const int v = q/nk;
        const bool d = Kokkos::bit_cast<uint64_t>(a(m, v, k, j, i)) !=
                       Kokkos::bit_cast<uint64_t>(b(m, v, k, j, i));
        if (d && idx < acc) acc = idx;
      }, Kokkos::Min<int>(fm));
      ci = si; cg = sg; first = fm;
    };
    cnt(w, wr, nvw, c[0], c[1], fw);
    cnt(t, tr, nvt, c[2], c[3], ft);
    int fu = 0;
    cnt(u, ur, nvu, c[4], c[5], fu);
    Kokkos::single(Kokkos::PerTeam(tm), [&]() {
      for (int n = 0; n < 6; ++n) res(m, n) = c[n];
      res(m, 6) = fw; res(m, 7) = ft;
    });
  });
  auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), res);
  long tot = 0;
  for (int m = 0; m < nmb; ++m) {
    long nb = 0;
    for (int n = 0; n < 6; ++n) nb += h(m, n);
    if (nb == 0) continue;
    tot += nb;
    std::string first = "";
    if (h(m, 6) < nvw*ncc) {
      int q = h(m, 6);
      const int i = q%ni; q /= ni; const int j = q%nj; q /= nj; const int k = q%nk;
      const int v = q/nk;
      auto a = Kokkos::create_mirror_view_and_copy(HostMemSpace(),
                                                   Kokkos::subview(w, m, v, k, j, i));
      auto b = Kokkos::create_mirror_view_and_copy(HostMemSpace(),
                                                   Kokkos::subview(wr, m, v, k, j, i));
      char buf[256];
      std::snprintf(buf, sizeof(buf), " first w0 v%d (k%d j%d i%d) ref %.17g new %.17g",
                    v, k, j, i, b(), a());
      first = buf;
    }
    std::printf("C2PREPLAY rank %d cycle %d stage %d rep %d gid %d: w0 %d/%d temp %d/%d "
                "u0 %d/%d (interior/ghost)%s\n", global_variable::my_rank, pm->ncycle,
                stage, rep, pm->pmb_pack->gids + m, h(m, 0), h(m, 1), h(m, 2), h(m, 3),
                h(m, 4), h(m, 5), first.c_str());
  }
  if (tot > 0) std::fflush(stdout);
  return tot;
}
}  // namespace

namespace dyngr {

// A dumb template function containing the switch statement needed to select an EOS.
template<class ErrorPolicy>
DynGRMHD* SelectDynGRMHDEOS(MeshBlockPack *ppack, ParameterInput *pin,
                            DynGRMHD_EOS eos_policy) {
  DynGRMHD* dyn_gr = nullptr;
  bool use_NQT = false;
  switch(eos_policy) {
    case DynGRMHD_EOS::eos_ideal:
      dyn_gr = new DynGRMHDPS<Primitive::IdealGas, ErrorPolicy>(ppack, pin);
      break;
    case DynGRMHD_EOS::eos_piecewise_poly:
      dyn_gr = new DynGRMHDPS<Primitive::PiecewisePolytrope, ErrorPolicy>(ppack, pin);
      break;
    case DynGRMHD_EOS::eos_compose:
      use_NQT = pin->GetOrAddBoolean("mhd", "use_NQT",false);
      if (use_NQT) {
        dyn_gr = new DynGRMHDPS<Primitive::EOSCompOSE<Primitive::NQTLogs>,
                                ErrorPolicy>(ppack, pin);
      } else {
        dyn_gr = new DynGRMHDPS<Primitive::EOSCompOSE<Primitive::NormalLogs>,
                                ErrorPolicy>(ppack, pin);
      }
      break;
    case DynGRMHD_EOS::eos_hybrid:
      use_NQT = pin->GetOrAddBoolean("mhd", "use_NQT",false);
      if (use_NQT) {
        dyn_gr = new DynGRMHDPS<Primitive::EOSHybrid<Primitive::NQTLogs>,
                                ErrorPolicy>(ppack, pin);
      } else {
        dyn_gr = new DynGRMHDPS<Primitive::EOSHybrid<Primitive::NormalLogs>,
                                ErrorPolicy>(ppack, pin);
      }
      break;
  }
  return dyn_gr;
}

DynGRMHD* BuildDynGRMHD(MeshBlockPack *ppack, ParameterInput *pin) {
  std::string eos_string = pin->GetString("mhd", "dyn_eos");
  std::string error_string = pin->GetString("mhd", "dyn_error");
  DynGRMHD_EOS eos_policy;
  DynGRMHD_Error error_policy;

  if (eos_string.compare("ideal") == 0) {
    eos_policy = DynGRMHD_EOS::eos_ideal;
  } else if (eos_string.compare("piecewise_poly") == 0) {
    eos_policy = DynGRMHD_EOS::eos_piecewise_poly;
  } else if (eos_string.compare("compose") == 0) {
    eos_policy = DynGRMHD_EOS::eos_compose;
  } else if (eos_string.compare("hybrid") == 0) {
    eos_policy = DynGRMHD_EOS::eos_hybrid;
  } else {
    std::cout << "### FATAL ERROR in " <<__FILE__ << " at line " << __LINE__
              << std::endl << "<mhd> dyn_eos = '" << eos_string
              << "' not implemented for GR dynamics" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (error_string.compare("reset_floor") == 0) {
    error_policy = DynGRMHD_Error::reset_floor;
  } else {
    std::cout << "### FATAL ERROR in " <<__FILE__ << " at line " << __LINE__
              << std::endl << "<mhd> dyn_error = '" << error_string
              << "' not implemented for GR dynamics" << std::endl;
    std::exit(EXIT_FAILURE);
  }

  DynGRMHD* dyn_gr = nullptr;

  switch (error_policy) {
    case DynGRMHD_Error::reset_floor:
      dyn_gr = SelectDynGRMHDEOS<Primitive::ResetFloor>(ppack, pin, eos_policy);
      break;
  }

  dyn_gr->eos_policy = eos_policy;
  dyn_gr->error_policy = error_policy;

  return dyn_gr;
}

DynGRMHD::DynGRMHD(MeshBlockPack *pp, ParameterInput *pin) :
    temperature("temperature",1,1,1,1,1),
    pmy_pack(pp) {
  std::string rsolver = pin->GetString("mhd", "rsolver");
  if (rsolver.compare("llf") == 0) {
    rsolver_method = DynGRMHD_RSolver::llf_dyngr;
  } else if (rsolver.compare("hlle") == 0) {
    rsolver_method = DynGRMHD_RSolver::hlle_dyngr;
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "<mhd> rsolver = '" << rsolver
              << "' not implemented for GR dynamics" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  std::string fofc = pin->GetOrAddString("mhd", "fofc_method", "llf");
  if (fofc.compare("llf") == 0) {
    fofc_method = DynGRMHD_RSolver::llf_dyngr;
  } else if (fofc.compare("hlle") == 0) {
    fofc_method = DynGRMHD_RSolver::hlle_dyngr;
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "<mhd> fofc_method = '" << fofc
              << "' not implemented for FOFC" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  scratch_level = pin->GetOrAddInteger("mhd", "dyn_scratch", 0);
  enforce_maximum = pin->GetOrAddBoolean("mhd", "enforce_maximum", true);
  dmp_M = pin->GetOrAddReal("mhd", "dmp_M", 1.2);
  scalar_pplimiter = pin->GetOrAddBoolean("mhd", "scalar_pplimiter", true);

  fixed_evolution = pin->GetOrAddBoolean("mhd", "fixed", false);
  {
    std::string tk = pin->GetOrAddString("dyn_grmhd", "tau_source_K", "xcfc");
    if (tk == "xcfc") {
      tau_source_k = 0;
    } else if (tk == "kcfc") {
      tau_source_k = 1;
      if (!pin->DoesBlockExist("cfc")) {   // pcfc is built after DynGRMHD (meshblock_pack.cpp)
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                  << "<dyn_grmhd> tau_source_K = kcfc needs the CFC metric (<cfc> block)" << std::endl;
        std::exit(EXIT_FAILURE);
      }
    } else {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<dyn_grmhd> tau_source_K must be 'xcfc' or 'kcfc', not '" << tk << "'"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }
  gr_dt = pin->GetOrAddBoolean("time", "gr_dt", false);

  // allocate memory for temperature
  {
    int nmb = std::max((pmy_pack->nmb_thispack), (pmy_pack->pmesh->nmb_maxperrank));
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    int ncells1 = indcs.nx1 + 2*(indcs.ng);
    int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
    int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(temperature, nmb, 1, ncells3, ncells2, ncells1);
  }
}

DynGRMHD::~DynGRMHD() {
}

template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::QueueDynGRMHDTasks() {
  using namespace mhd;  // NOLINT(build/namespaces)
  using namespace z4c;  // NOLINT(build/namespaces)
  using namespace numrel; // NOLINT(build/namespaces))
  Z4c *pz4c = pmy_pack->pz4c;
  adm::ADM *padm = pmy_pack->padm;
  MHD *pmhd = pmy_pack->pmhd;
  NumericalRelativity *pnr = pmy_pack->pnr;

  // Start task list
  pnr->QueueTask(&MHD::InitRecv, pmhd, MHD_Recv, "MHD_Recv", Task_Start);

  // Run task list
  pnr->QueueTask(&MHD::CopyCons, pmhd, MHD_CopyU, "MHD_CopyU", Task_Run);

  // Select which CalculateFlux function to add based on rsolver_method.
  // CalcFlux requires metric in flux - must happen before z4ctoadm updates the metric
  if (rsolver_method == DynGRMHD_RSolver::llf_dyngr) {
    pnr->QueueTask(
           &DynGRMHDPS<EOSPolicy, ErrorPolicy>::CalcFluxes<DynGRMHD_RSolver::llf_dyngr>,
           this, MHD_Flux, "MHD_Flux", Task_Run, {MHD_CopyU});
  } else if (rsolver_method == DynGRMHD_RSolver::hlle_dyngr) {
    pnr->QueueTask(
           &DynGRMHDPS<EOSPolicy, ErrorPolicy>::CalcFluxes<DynGRMHD_RSolver::hlle_dyngr>,
           this, MHD_Flux, "MHD_Flux", Task_Run, {MHD_CopyU});
  } else { // put more rsolvers here
    abort();
  }

  // Now the rest of the MHD run tasks
  if (pz4c != nullptr) {
    pnr->QueueTask(&DynGRMHD::SetTmunu, this, MHD_SetTmunu, "MHD_SetTmunu",
                   Task_Run, {MHD_CopyU});
  }
  pnr->QueueTask(&MHD::SendFlux, pmhd, MHD_SendFlux, "MHD_SendFlux",
                 Task_Run, {MHD_Flux});
  pnr->QueueTask(&MHD::RecvFlux, pmhd, MHD_RecvFlux, "MHD_RecvFlux",
                 Task_Run, {MHD_SendFlux});
  if (pz4c != nullptr) {
    pnr->QueueTask(&MHD::RKUpdate, pmhd, MHD_ExplRK, "MHD_ExplRK", Task_Run,
                   {MHD_RecvFlux, MHD_SetTmunu});
  } else {
    pnr->QueueTask(&MHD::RKUpdate, pmhd, MHD_ExplRK, "MHD_ExplRK", Task_Run,
                   {MHD_RecvFlux});
  }
  pnr->QueueTask(&MHD::MHDSrcTerms, pmhd, MHD_AddSrc, "MHD_AddSrc", Task_Run,
                 {MHD_ExplRK});
  pnr->QueueTask(&MHD::RestrictU, pmhd, MHD_RestU, "MHD_RestU", Task_Run, {MHD_AddSrc});
  pnr->QueueTask(&MHD::SendU, pmhd, MHD_SendU, "MHD_SendU", Task_Run, {MHD_RestU});
  pnr->QueueTask(&MHD::RecvU, pmhd, MHD_RecvU, "MHD_RecvU", Task_Run, {MHD_SendU});
  pnr->QueueTask(&MHD::CornerE, pmhd, MHD_EField, "MHD_EField", Task_Run, {MHD_RecvU});
  pnr->QueueTask(&MHD::SendE, pmhd, MHD_SendE, "MHD_SendE", Task_Run, {MHD_EField});
  pnr->QueueTask(&MHD::RecvE, pmhd, MHD_RecvE, "MHD_RecvE", Task_Run, {MHD_SendE});
  pnr->QueueTask(&MHD::CT, pmhd, MHD_CT, "MHD_CT", Task_Run, {MHD_RecvE});
  pnr->QueueTask(&MHD::RestrictB, pmhd, MHD_RestB, "MHD_RestB", Task_Run, {MHD_CT});
  pnr->QueueTask(&MHD::SendB, pmhd, MHD_SendB, "MHD_SendB", Task_Run, {MHD_RestB});
  pnr->QueueTask(&MHD::RecvB, pmhd, MHD_RecvB, "MHD_RecvB", Task_Run, {MHD_SendB});
  pnr->QueueTask(&MHD::Prolongate, pmhd, MHD_Prolong, "MHD_Prolong", Task_Run,
                 {MHD_RecvB});
  pnr->QueueTask(&MHD::ApplyPhysicalBCs, pmhd, MHD_BCS, "MHD_BCS", Task_Run,
                 {MHD_Prolong});
  //pnr->QueueTask(&DynGRMHD::ApplyPhysicalBCs, this, MHD_BCS, "MHD_BCS", Task_Run,
  //                 {MHD_RecvB});
  if (pz4c == nullptr && padm->is_dynamic == true) {
    pnr->QueueTask(&DynGRMHD::SetADMVariables, this, MHD_SetADM, "MHD_SetADM", Task_Run,
                    {MHD_ExplRK});
    // CFC_AssemblePsiG is optional: when a <cfc> block is present, con2prim must wait for
    // the freshly-solved psi/g_dd (see cfc::CFC::QueueCFCTasks) so it inverts against
    // the current stage's metric rather than the previous one; a no-cfc run is
    // unaffected since AddExtraDependencies() only promotes optional deps whose
    // physics module actually exists.
    pnr->QueueTask(&DynGRMHDPS<EOSPolicy, ErrorPolicy>::ConToPrim, this, MHD_C2P,
                   "MHD_C2P", Task_Run, {MHD_BCS, MHD_SetADM},
                   {Z4c_Excise, CFC_AssemblePsiG});
    pnr->QueueTask(&DynGRMHD::UpdateExcisionMasks, this, MHD_Excise, "MHD_Excise",
                   Task_Run, {MHD_SetADM});
  } else {
    pnr->QueueTask(&DynGRMHDPS<EOSPolicy, ErrorPolicy>::ConToPrim, this, MHD_C2P,
                   "MHD_C2P", Task_Run, {MHD_BCS}, {Z4c_Excise, CFC_AssemblePsiG});
  }
  // CFC_AssembleFinal is optional for the same reason: MHD_Newdt should see the final
  // lapse/shift when cfc is active, but is unaffected when it isn't.
  // dyn_grmhd_newdt.cpp's NewTimeStep replaces mhd::MHD::NewTimeStep here -- the
  // latter hardcodes max_dv=1 (speed of light) for any is_dynamical_relativistic_ run,
  // this module's own version can instead use the real GR fast magnetosonic speed
  // (gated on <time>/gr_dt) via this module's primitive-solver EOS.
  pnr->QueueTask(&DynGRMHDPS<EOSPolicy, ErrorPolicy>::NewTimeStep, this, MHD_Newdt,
                 "MHD_Newdt", Task_Run, {MHD_C2P}, {CFC_AssembleFinal});

  // End task list
  pnr->QueueTask(&MHD::ClearSend, pmhd, MHD_ClearS, "MHD_ClearS", Task_End);
  pnr->QueueTask(&MHD::ClearRecv, pmhd, MHD_ClearR, "MHD_ClearR", Task_End);
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus DynGRMHD::ADMMatterSource_(Driver *pdrive, int stage) {
//  \brief
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::PrimToConInit(int is, int ie, int js, int je,
                                                    int ks, int ke) {
  eos.PrimToCons(pmy_pack->pmhd->w0, pmy_pack->pmhd->bcc0, pmy_pack->pmhd->u0,
                 is, ie, js, je, ks, ke);
  if (pmy_pack->ptmunu != nullptr) {
    bool fixed = fixed_evolution;
    fixed_evolution = false;
    SetTmunu(nullptr, 0);
    fixed_evolution = fixed;
  }
}

//----------------------------------------------------------------------------------------
//! \fn  void DynGRMHD::ConvertInternalEnergyToPressure
//  \brief
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ConvertInternalEnergyToPressure(int is, int ie,
    int js, int je, int ks, int ke) {
  int nmb = pmy_pack->nmb_thispack;
  auto &prim = pmy_pack->pmhd->w0;
  auto &eos_ = eos.ps.GetEOS();
  int &nmhd  = pmy_pack->pmhd->nmhd;
  int &nscal = pmy_pack->pmhd->nscalars;

  const Real mb = eos_.GetBaryonMass();

  par_for("coord_src", DevExeSpace(), 0, nmb-1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real n = prim(m, IDN, k, j, i) / mb;
    Real egas = mb*n + prim(m, IEN, k, j, i);
    Real Y[MAX_SPECIES] = {0.};
    for (int s = 0; s < nscal; s++) {
      Y[s] = prim(m, nmhd + s, k, j, i);
    }
    Real T;
    // Note that this is done explicitly rather than with a flooring policy because we
    // don't have the temperature yet, and it's probable that the energy is bunk if the
    // density is. There may be a cleaner way to do this elsewhere.
    if (n < eos_.GetMinimumDensity()) {
      n = eos_.GetMinimumDensity();
      T = eos_.GetMinimumTemperature();
    } else {
      T = eos_.GetTemperatureFromE(n, egas, Y);
    }
    prim(m, IPR, k, j, i) = eos_.GetPressure(n, T, Y);
  });
}

//----------------------------------------------------------------------------------------
//! \fn void DynGRMHDPS::DiagSoundSpeedEnthalpy(DvceArray5D<Real> &out)
//  \brief Diagnostics only: out(m,0) = c_s^2, out(m,1) = specific enthalpy h at the
//  interior cells, from w0 with T from (n, P, Y) as in AddTauSourceKCFC.
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::DiagSoundSpeedEnthalpy(DvceArray5D<Real> &out) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb = pmy_pack->nmb_thispack;
  auto &prim = pmy_pack->pmhd->w0;
  auto &eos_ = eos.ps.GetEOS();
  int nhyd = pmy_pack->pmhd->nmhd;
  int nscal = pmy_pack->pmhd->nscalars;
  const Real mb = eos_.GetBaryonMass();
  par_for("diag_cs2_h", DevExeSpace(), 0, nmb-1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real prim_pt[NPRIM] = {0.0};
    prim_pt[PRH] = prim(m, IDN, k, j, i)/mb;
    for (int s = 0; s < nscal; s++) {
      prim_pt[PYF + s] = prim(m, nhyd + s, k, j, i);
    }
    prim_pt[PPR] = prim(m, IPR, k, j, i);
    prim_pt[PTM] = eos_.GetTemperatureFromP(prim_pt[PRH], prim_pt[PPR], &prim_pt[PYF]);
    Real cs = eos_.GetSoundSpeed(prim_pt[PRH], prim_pt[PTM], &prim_pt[PYF]);
    out(m, 0, k, j, i) = cs*cs;
    out(m, 1, k, j, i) = eos_.GetEnthalpy(prim_pt[PRH], prim_pt[PTM], &prim_pt[PYF]);
  });
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus DynGRMHD::ADMMatterSource_(Driver *pdrive, int stage) {
//  \brief
template<class EOSPolicy, class ErrorPolicy>
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ConToPrim(Driver *pdrive, int stage) {
  if (fixed_evolution) {
    return TaskStatus::complete;
  }

  // Extract the indices
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int &ng = indcs.ng;
  int n1m1 = indcs.nx1 + 2*ng - 1;
  int n2m1 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng - 1) : 0;
  int n3m1 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng - 1) : 0;
  // magweb C-111 replay diagnostic (<time> c2p_replay = N, default 0 = off): keep the
  // con2prim input u0, run con2prim N more times on the same inputs, compare each result
  // bit for bit with the first, then restore the first result (evolution unchanged).
  const int nrep = ::cfcopt_c2p_replay;
  auto &u0 = pmy_pack->pmhd->u0;
  auto &w0 = pmy_pack->pmhd->w0;
  DvceArray5D<Real> u_in, u_ref, w_ref, t_ref;
  if (nrep > 0) {
    u_in = DvceArray5D<Real>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "c2pr_uin"),
                             u0.extent(0), u0.extent(1), u0.extent(2), u0.extent(3),
                             u0.extent(4));
    Kokkos::deep_copy(u_in, u0);
  }
  eos.ConsToPrim(u0, pmy_pack->pmhd->b0, pmy_pack->pmhd->bcc0,
                 w0, temperature, 0, n1m1, 0, n2m1, 0, n3m1, false);
  if (nrep > 0) {
    auto mk = [](const DvceArray5D<Real> &a, const std::string &nm) {
      DvceArray5D<Real> b(Kokkos::view_alloc(Kokkos::WithoutInitializing, nm),
                          a.extent(0), a.extent(1), a.extent(2), a.extent(3), a.extent(4));
      Kokkos::deep_copy(b, a);
      return b;
    };
    u_ref = mk(u0, "c2pr_uref");
    w_ref = mk(w0, "c2pr_wref");
    t_ref = mk(temperature, "c2pr_tref");
    long bad = 0;
    for (int r = 1; r <= nrep; ++r) {
      Kokkos::deep_copy(u0, u_in);
      eos.ConsToPrim(u0, pmy_pack->pmhd->b0, pmy_pack->pmhd->bcc0,
                     w0, temperature, 0, n1m1, 0, n2m1, 0, n3m1, false);
      long nb = C2PReplayCompare(pmy_pack->pmesh, stage, r, w0, w_ref, temperature, t_ref,
                                 u0, u_ref);
      c2pr_stats.reps++;
      if (nb > 0) {c2pr_stats.bad_reps++; c2pr_stats.bad_cells += nb; bad += nb;}
    }
    Kokkos::deep_copy(u0, u_ref);
    Kokkos::deep_copy(w0, w_ref);
    Kokkos::deep_copy(temperature, t_ref);
    c2pr_stats.calls++;
    if (stage == 1 && pmy_pack->pmesh->ncycle % 25 == 0) {
      std::printf("C2PREPLAY_SUM rank %d cycle %d calls %ld reps %ld bad_reps %ld "
                  "bad_cells %ld\n", global_variable::my_rank, pmy_pack->pmesh->ncycle,
                  c2pr_stats.calls, c2pr_stats.reps, c2pr_stats.bad_reps,
                  c2pr_stats.bad_cells);
      std::fflush(stdout);
    }
  }
  ::CfcOptStateChecksum(pmy_pack->pmesh, 100 + stage);   // right after con2prim, stage 100+s
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void DynGRMHDPS::ConToPrimBC(int is, int ie, int js, int je, int ks, int ke)
//  \brief
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ConToPrimBC(int is, int ie, int js, int je,
                                                int ks, int ke) {
  if (fixed_evolution) {
    return;
  }
  eos.ConsToPrim(pmy_pack->pmhd->u0, pmy_pack->pmhd->b0, pmy_pack->pmhd->bcc0,
                 pmy_pack->pmhd->w0, temperature, is, ie, js, je, ks, ke, false);
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus DynGRMHD::ADMMatterSource_(Driver *pdrive, int stage) {
//  \brief
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::AddCoordTerms(const DvceArray5D<Real> &prim,
    const DvceArray5D<Real> &bcc,
    const Real dt, DvceArray5D<Real> &rhs, int nghost) {
  switch (nghost) {
    case 2: AddCoordTermsEOS<2>(prim, bcc, dt, rhs);
            break;
    case 3: AddCoordTermsEOS<3>(prim, bcc, dt, rhs);
            break;
    case 4: AddCoordTermsEOS<4>(prim, bcc, dt, rhs);
            break;
  }
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus DynGRMHD::ApplyPhysicalBCs(Driver *pdrive, int stage)
//  \brief
TaskStatus DynGRMHD::ApplyPhysicalBCs(Driver *pdrive, int stage) {
  // do not apply BCs if domain is strictly periodic
  if (pmy_pack->pmesh->strictly_periodic) return TaskStatus::complete;

  // We need the first physical point on all the boundaries in order to calculate
  // the boundaries. So, we need to perform a ConToPrim at these points.
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  auto pm = pmy_pack->pmesh;
  auto pmhd = pmy_pack->pmhd;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng) : 1;
  int &is = indcs.is;  int &ie  = indcs.ie;
  int &js = indcs.js;  int &je  = indcs.je;
  int &ks = indcs.ks;  int &ke  = indcs.ke;
  // X1-boundary
  ConToPrimBC(is-ng, is+ng, 0, (n2-1), 0, (n3-1));
  ConToPrimBC(ie-ng, ie+ng, 0, (n2-1), 0, (n3-1));
  // X2-boundary
  if (pm->multi_d) {
    ConToPrimBC(0, (n1-1), js-ng, js+ng, 0, (n3-1));
    ConToPrimBC(0, (n1-1), je-ng, je+ng, 0, (n3-1));
  }
  // X3-boundary
  if (pm->three_d) {
    ConToPrimBC(0, (n1-1), 0, (n2-1), ks-ng, ks+ng);
    ConToPrimBC(0, (n1-1), 0, (n2-1), ke-ng, ke+ng);
  }

  // Physical boundaries
  pmhd->pbval_u->HydroBCs((pmy_pack), (pmhd->pbval_u->u_in), pmhd->w0);
  pmhd->pbval_b->BFieldBCs((pmy_pack), (pmhd->pbval_b->b_in), pmhd->b0);

  // User BCs
  if (pmy_pack->pmesh->pgen->user_bcs) {
    (pmy_pack->pmesh->pgen->user_bcs_func)(pmy_pack->pmesh);
  }

  // We now need to do a PrimToCon on all these boundary points.
  // X1-boundary
  PrimToConInit(is-ng, is, 0, (n2-1), 0, (n3-1));
  PrimToConInit(ie, ie+ng, 0, (n2-1), 0, (n3-1));
  // X2-boundary
  if (pm->multi_d) {
    PrimToConInit(0, (n1-1), js-ng, js, 0, (n3-1));
    PrimToConInit(0, (n1-1), je, je+ng, 0, (n3-1));
  }
  // X3-boundary
  if (pm->three_d) {
    PrimToConInit(0, (n1-1), 0, (n2-1), ks-ng, ks);
    PrimToConInit(0, (n1-1), 0, (n2-1), ke, ke+ng);
  }

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus DynGRMHD::SetTmunu(Driver *pdrive, int stage)
//! \brief Add the perfect fluid contribution to the stress-energy tensor. This is assumed
//!  to be the first contribution, so it sets the values rather than adding.
TaskStatus DynGRMHD::SetTmunu(Driver *pdrive, int stage) {
  if (fixed_evolution) {
    return TaskStatus::complete;
  }
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  //auto &size  = pmy_pack->pmb->mb_size;
  int &is = indcs.is; int &ie = indcs.ie;
  int &js = indcs.js; int &je = indcs.je;
  int &ks = indcs.ks; int &ke = indcs.ke;

  int nmb = pmy_pack->nmb_thispack;

  auto &adm = pmy_pack->padm->adm;
  auto &tmunu = pmy_pack->ptmunu->tmunu;
  //auto &nhyd = pmy_pack->pmhd->nmhd;
  //int &nscal = pmy_pack->pmhd->nscalars;
  auto &prim = pmy_pack->pmhd->w0;
  // TODO(JMF): double-check that this needs to be u1, not u0!
  auto &cons = pmy_pack->pmhd->u0;
  auto &bcc = pmy_pack->pmhd->bcc0;

  par_for("dyngr_tmunu_loop",DevExeSpace(),0,nmb-1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    // Calculate the determinant/volume form
    Real detg = adm::SpatialDet(adm.g_dd(m,0,0,k,j,i),adm.g_dd(m,0,1,k,j,i),
                                adm.g_dd(m,0,2,k,j,i),adm.g_dd(m,1,1,k,j,i),
                                adm.g_dd(m,1,2,k,j,i),adm.g_dd(m,2,2,k,j,i));
    Real ivol = 1.0/sqrt(detg);

    // Calculate the lower velocity components
    Real v_d[3] = {0.0};
    Real iW = 0.;
    Real B_d[3] = {0.0};
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        v_d[a] += prim(m, IVX + b, k, j, i)*adm.g_dd(m, a, b, k, j, i);
        iW += prim(m, IVX + a, k, j, i)*prim(m, IVX + b, k, j, i) *
                adm.g_dd(m, a, b, k, j, i);
        B_d[a] += bcc(m, b, k, j, i)*adm.g_dd(m, a, b, k, j, i)*ivol;
      }
    }
    iW = 1.0/sqrt(1. + iW);
    Real Bv = 0.;
    Real Bsq = 0.;
    for (int a = 0; a < 3; ++a) {
      Bv += bcc(m, a, k, j, i) * v_d[a]*ivol;
      Bsq += bcc(m, a, k, j, i) * B_d[a]*ivol;
    }
    Real bsq = (Bsq + Bv*Bv)*(iW*iW);

    tmunu.E(m, k, j, i) = (cons(m, IEN, k, j, i) + cons(m, IDN, k, j, i))*ivol;
    for (int a = 0; a < 3; ++a) {
      tmunu.S_d(m, a, k, j, i) = cons(m, IM1 + a, k, j, i)*ivol;
      for (int b = a; b < 3; ++b) {
        tmunu.S_dd(m, a, b, k, j, i) =
              cons(m, IM1 + a, k, j, i)*ivol*v_d[b]*iW
              - (B_d[a] + Bv*v_d[a])*SQR(iW)*B_d[b]
              + (prim(m, IPR, k, j, i) + 0.5*bsq)*adm.g_dd(m, a, b, k, j, i);
      }
    }
  });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void DynGRMHD::SetADMVariables
//! \brief

TaskStatus DynGRMHD::SetADMVariables(Driver *pdrive, int stage) {
  pmy_pack->padm->SetADMVariables(pmy_pack);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void Z4c::UpdateExcisionMasks
//! \brief

TaskStatus DynGRMHD::UpdateExcisionMasks(Driver *pdrive, int stage) {
  if (pmy_pack->pcoord->coord_data.bh_excise && stage == pdrive->nexp_stages) {
    pmy_pack->pcoord->UpdateExcisionMasks();
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void DynGRMHDPS::AddTauSourceKCFC
//! \brief <dyn_grmhd> tau_source_K = kcfc: replace XCFC's K in the tau source alpha S^ij K_ij by
//! K_ij = (L_beta gamma)^TF_ij / (2 alpha), i.e. add dt sqrt(g) S^ij [ (1/2) (L_beta gamma)^TF_ij
//! - alpha K^XCFC_ij ] to rhs(IEN) after AddCoordTermsEOS has added alpha S^ij K^XCFC_ij.
//! (L_beta gamma)_ij = beta^k d_k gamma_ij + gamma_ik d_j beta^k + gamma_jk d_i beta^k with the same
//! Dx<NGHOST> derivatives and the same S^ij (fluid + field) as AddCoordTermsEOS; TF w.r.t. gamma.
//! Stationary metric: d_t gamma_ij = 0 = -2 alpha K_ij + (L_beta gamma)_ij. The trace (psi's rate)
//! and any time derivative are dropped, as TDE's kcfc (athenak wip/kbg 6a0bec13).
template<class EOSPolicy, class ErrorPolicy> template<int NGHOST>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::AddTauSourceKCFC(const DvceArray5D<Real> &prim,
    const DvceArray5D<Real> &bcc, const Real dt, DvceArray5D<Real> &rhs) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  auto &size  = pmy_pack->pmb->mb_size;
  int &is = indcs.is; int &ie = indcs.ie;
  int &js = indcs.js; int &je = indcs.je;
  int &ks = indcs.ks; int &ke = indcs.ke;
  int nmb = pmy_pack->nmb_thispack;
  auto &adm = pmy_pack->padm->adm;
  auto &eos_ = eos.ps.GetEOS();
  int &nhyd  = pmy_pack->pmhd->nmhd;
  int &nscal = pmy_pack->pmhd->nscalars;
  const Real mb = eos.ps.GetEOS().GetBaryonMass();
  const int imap[3][3] = {
    {S11, S12, S13},
    {S12, S22, S23},
    {S13, S23, S33}
  };
  int ndim = pmy_pack->pmesh->one_d ? 1 : (pmy_pack->pmesh->two_d ? 2 : 3);

  par_for("tau_source_kcfc", DevExeSpace(), 0, nmb-1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real g3d[NSPMETRIC] = {adm.g_dd(m,0,0,k,j,i), adm.g_dd(m,0,1,k,j,i),
                           adm.g_dd(m,0,2,k,j,i), adm.g_dd(m,1,1,k,j,i),
                           adm.g_dd(m,1,2,k,j,i), adm.g_dd(m,2,2,k,j,i)};
    const Real& alpha = adm.alpha(m, k, j, i);
    Real detg = adm::SpatialDet(g3d[S11], g3d[S12], g3d[S13],
                                g3d[S22], g3d[S23], g3d[S33]);
    Real vol = sqrt(detg);
    Real g3u[NSPMETRIC] = {0.};
    adm::SpatialInv(1.0/detg, g3d[S11], g3d[S12], g3d[S13], g3d[S22], g3d[S23], g3d[S33],
                    &g3u[S11], &g3u[S12], &g3u[S13], &g3u[S22], &g3u[S23], &g3u[S33]);
    Real idx[] = {1./size.d_view(m).dx1, 1./size.d_view(m).dx2, 1./size.d_view(m).dx3};
    Real dbeta_du[3][3] = {};
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < ndim; b++) {
        dbeta_du[b][a] = Dx<NGHOST>(b, idx, adm.beta_u, m, a, k, j, i);
      }
    }
    Real dg_ddd[3][3][3] = {};
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        for (int c = 0; c < ndim; ++c) {
          dg_ddd[c][a][b] = Dx<NGHOST>(c, idx, adm.g_dd, m, a, b, k, j, i);
        }
      }
    }
    // S^ij exactly as AddCoordTermsEOS
    Real prim_pt[NPRIM] = {0.0};
    prim_pt[PRH] = prim(m, IDN, k, j, i)/mb;
    prim_pt[PVX] = prim(m, IVX, k, j, i);
    prim_pt[PVY] = prim(m, IVY, k, j, i);
    prim_pt[PVZ] = prim(m, IVZ, k, j, i);
    for (int s = 0; s < nscal; s++) {
      prim_pt[PYF + s] = prim(m, nhyd + s, k, j, i);
    }
    prim_pt[PPR] = prim(m, IPR, k, j, i);
    prim_pt[PTM] = eos_.GetTemperatureFromP(prim_pt[PRH], prim_pt[PPR], &prim_pt[PYF]);
    Real H =
      prim(m, IDN, k, j, i)*eos_.GetEnthalpy(prim_pt[PRH], prim_pt[PTM], &prim_pt[PYF]);
    Real usq = Primitive::SquareVector(&prim_pt[PVX], g3d);
    Real const Wsq = 1.0 + usq;
    Real const W = sqrt(Wsq);
    Real B_u[NMAG] = {bcc(m, IBX, k, j, i)/vol,
                      bcc(m, IBY, k, j, i)/vol,
                      bcc(m, IBZ, k, j, i)/vol};
    Real Bv = 0.0;
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < 3; b++) {
        Bv += adm.g_dd(m,a,b,k,j,i)*prim_pt[PVX + a]*B_u[b];
      }
    }
    Real Bsq = Primitive::SquareVector(B_u, g3d);
    Bv = Bv/W;
    Real bsq = Bv*Bv + Bsq/Wsq;
    Real S_uu[3][3];
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b <= a; b++) {
        S_uu[a][b] = (H + Bsq/Wsq)*prim_pt[PVX + a]*prim_pt[PVX + b]
                      - B_u[a]*B_u[b]/Wsq
                      - Bv*(B_u[a]*prim_pt[PVX + b] + B_u[b]*prim_pt[PVX + a])/W
                      + (prim_pt[PPR] + 0.5*bsq)*g3u[imap[a][b]];
        S_uu[b][a] = S_uu[a][b];
      }
    }
    // (L_beta gamma)_ab and its trace-free part
    Real Lg[3][3], tr = 0.0;
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < 3; b++) {
        Real v = 0.0;
        for (int c = 0; c < 3; c++) {
          v += adm.beta_u(m, c, k, j, i)*dg_ddd[c][a][b]
               + g3d[imap[a][c]]*dbeta_du[b][c] + g3d[imap[b][c]]*dbeta_du[a][c];
        }
        Lg[a][b] = v;
        tr += g3u[imap[a][b]]*v;
      }
    }
    Real ds = 0.0;
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < 3; b++) {
        Real ltf = Lg[a][b] - tr*g3d[imap[a][b]]/3.0;
        ds += S_uu[a][b]*(0.5*ltf - alpha*adm.vK_dd(m, a, b, k, j, i));
      }
    }
    rhs(m, IEN, k, j, i) += dt*vol*ds;
  });
}

template<class EOSPolicy, class ErrorPolicy> template<int NGHOST>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::AddCoordTermsEOS(const DvceArray5D<Real> &prim,
    const DvceArray5D<Real> &bcc,
    const Real dt, DvceArray5D<Real> &rhs) {
  if (fixed_evolution) {
    return;
  }
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  auto &size  = pmy_pack->pmb->mb_size;
  int &is = indcs.is; int &ie = indcs.ie;
  int &js = indcs.js; int &je = indcs.je;
  int &ks = indcs.ks; int &ke = indcs.ke;

  int nmb = pmy_pack->nmb_thispack;

  auto &adm = pmy_pack->padm->adm;
  auto &eos_ = eos.ps.GetEOS();
  //auto &tmunu = pmy_pack->ptmunu->tmunu;

  // fetch flag for smooth excision and
  // excision mask, and target values
  bool smoothing = pmy_pack->pcoord->coord_data.smooth_excision;
  auto &floor = pmy_pack->pcoord->excision_floor;
  Real &dexcise = pmy_pack->pcoord->coord_data.dexcise;
  // Real &pexcise = pmy_pack->pcoord->coord_data.pexcise;
  Real &texcise = pmy_pack->pcoord->coord_data.texcise;
  Real &tdamp = pmy_pack->pcoord->coord_data.tdamp;

  int &nhyd  = pmy_pack->pmhd->nmhd;
  int &nscal = pmy_pack->pmhd->nscalars;

  const Real mb = eos.ps.GetEOS().GetBaryonMass();
  const int imap[3][3] = {
    {S11, S12, S13},
    {S12, S22, S23},
    {S13, S23, S33}
  };

  // Check the number of dimensions to determine which derivatives we need.
  int ndim;
  if (pmy_pack->pmesh->one_d) {
    ndim = 1;
  } else if (pmy_pack->pmesh->two_d) {
    ndim = 2;
  } else {
    ndim = 3;
  }

  par_for("coord_src", DevExeSpace(), 0, nmb-1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    // Extract the metric and coordinate quantities.
    Real g3d[NSPMETRIC] = {adm.g_dd(m,0,0,k,j,i), adm.g_dd(m,0,1,k,j,i),
                           adm.g_dd(m,0,2,k,j,i), adm.g_dd(m,1,1,k,j,i),
                           adm.g_dd(m,1,2,k,j,i), adm.g_dd(m,2,2,k,j,i)};
    const Real& alpha = adm.alpha(m, k, j, i);
    Real detg = adm::SpatialDet(g3d[S11], g3d[S12], g3d[S13],
                                g3d[S22], g3d[S23], g3d[S33]);
    Real vol = sqrt(detg);
    Real g3u[NSPMETRIC] = {0.};
    adm::SpatialInv(1.0/detg, g3d[S11], g3d[S12], g3d[S13], g3d[S22], g3d[S23], g3d[S33],
                    &g3u[S11], &g3u[S12], &g3u[S13], &g3u[S22], &g3u[S23], &g3u[S33]);

    // Calculate the metric derivatives
    Real idx[] = {1./size.d_view(m).dx1, 1./size.d_view(m).dx2, 1./size.d_view(m).dx3};
    Real dalpha_d[3] = {0.};
    for (int a = 0; a < ndim; a++) {
      dalpha_d[a] = Dx<NGHOST>(a, idx, adm.alpha, m, k, j, i);
    }
    Real dbeta_du[3][3] = {};
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < ndim; b++) {
        dbeta_du[b][a] = Dx<NGHOST>(b, idx, adm.beta_u, m, a, k, j, i);
      }
    }
    Real dg_ddd[3][3][3] = {};
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        for (int c = 0; c < ndim; ++c) {
          dg_ddd[c][a][b] = Dx<NGHOST>(c, idx, adm.g_dd, m, a, b, k, j, i);
        }
      }
    }

    // Fluid quantities
    Real prim_pt[NPRIM] = {0.0};
    prim_pt[PRH] = prim(m, IDN, k, j, i)/mb;
    prim_pt[PVX] = prim(m, IVX, k, j, i);
    prim_pt[PVY] = prim(m, IVY, k, j, i);
    prim_pt[PVZ] = prim(m, IVZ, k, j, i);
    for (int s = 0; s < nscal; s++) {
      prim_pt[PYF + s] = prim(m, nhyd + s, k, j, i);
    }
    prim_pt[PPR] = prim(m, IPR, k, j, i);
    prim_pt[PTM] = eos_.GetTemperatureFromP(prim_pt[PRH], prim_pt[PPR], &prim_pt[PYF]);

    // Get the conserved variables. Note that we don't use PrimitiveSolver here --
    // that's because we would need to recalculate quantities used in E and S_d in order
    // to get S_dd.
    Real H =
      prim(m, IDN, k, j, i)*eos_.GetEnthalpy(prim_pt[PRH], prim_pt[PTM], &prim_pt[PYF]);
    Real usq = Primitive::SquareVector(&prim_pt[PVX], g3d);
    Real const Wsq = 1.0 + usq;
    Real const W = sqrt(Wsq);
    Real B_u[NMAG] = {bcc(m, IBX, k, j, i)/vol,
                      bcc(m, IBY, k, j, i)/vol,
                      bcc(m, IBZ, k, j, i)/vol};
    Real Bv = 0.0;
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < 3; b++) {
        Bv += adm.g_dd(m,a,b,k,j,i)*prim_pt[PVX + a]*B_u[b];
      }
    }
    Real Bsq = Primitive::SquareVector(B_u, g3d);
    Bv = Bv/W;
    Real bsq = Bv*Bv + Bsq/Wsq;

    Real E = (H*Wsq + Bsq) - prim_pt[PPR] - 0.5*bsq;
    //Real E = tmunu.E(m,k,j,i);

    Real S_d[3] = {0.0};
    for (int a = 0; a < 3; a++) {
      //S_d[a] = tmunu.S_d(m,a,k,j,i);
      for (int b = 0; b < 3; b++) {
        S_d[a] += ((H*Wsq + Bsq)*prim_pt[PVX + b]/W - Bv*B_u[b])*g3d[imap[a][b]];
      }
    }

    Real S_uu[3][3];
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b <= a; b++) {
        S_uu[a][b] = (H + Bsq/Wsq)*prim_pt[PVX + a]*prim_pt[PVX + b]
                      - B_u[a]*B_u[b]/Wsq
                      - Bv*(B_u[a]*prim_pt[PVX + b] + B_u[b]*prim_pt[PVX + a])/W
                      + (prim_pt[PPR] + 0.5*bsq)*g3u[imap[a][b]];
        /*S_uu[a][b] = 0.0;
        for (int c = 0; c < 3; c++) {
          for (int d = 0; d < 3; d++) {
            S_uu[a][b] += tmunu.S_dd(m,c,d,k,j,i)*g3u[imap[a][c]]*g3u[imap[b][d]];
          }
        }*/
        S_uu[b][a] = S_uu[a][b];
      }
    }

    // Assemble energy RHS
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < 3; b++) {
        rhs(m, IEN, k, j, i) += dt*vol*(alpha*adm.vK_dd(m, a, b, k, j, i)*S_uu[a][b] -
            g3u[imap[a][b]] * S_d[a]*dalpha_d[b]);
      }
    }

    // Assemble momentum RHS
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < 3; b++) {
        for (int c = 0; c < 3; c++) {
          rhs(m,IM1+a, k, j, i) += 0.5*dt*alpha*vol*S_uu[b][c]*dg_ddd[a][b][c];
        }
        rhs(m, IM1+a, k, j, i) += dt*vol*S_d[b]*dbeta_du[a][b];
      }
      rhs(m, IM1+a, k, j, i) -= dt*vol*E*dalpha_d[a];
    }

    // Assemble damping source terms
    if (smoothing) {
      // D = rho*W and tau = E-D are needed for the smooth damping terms
      // inside excised regions, if existing.
      Real D = prim(m, IDN, k, j, i) * W;
      Real tau = E - D;

      // Compute the excised value for the energy.
      // Real tau_ex = (dexcise*eos_.GetEnthalpy(dexcise/mb, texcise, &prim_pt[PYF]))
      //               + Bsq - pexcise - 0.5*bsq - dexcise;
      Real tau_ex = eos_.GetEnergy(dexcise/mb, texcise, &prim_pt[PYF])
                                    + 0.5*Bsq - dexcise;

      rhs(m, IDN, k, j, i) -= (dt*vol*floor(m,k,j,i)*(D-dexcise))/tdamp;
      rhs(m, IM1, k, j, i) -= (dt*floor(m,k,j,i)*vol*S_d[0])/tdamp;
      rhs(m, IM2, k, j, i) -= (dt*floor(m,k,j,i)*vol*S_d[1])/tdamp;
      rhs(m, IM3, k, j, i) -= (dt*floor(m,k,j,i)*vol*S_d[2])/tdamp;
      rhs(m, IEN, k, j, i) -= dt*vol*floor(m,k,j,i)*(tau - tau_ex)/tdamp;
      for (int s = 0; s < nscal; s++) {
        rhs(m, IYF+s, k, j, i) -= (dt*vol*floor(m,k,j,i)*(D-dexcise)*prim_pt[PYF+s])
                                      /tdamp;
      }
    }
  });
  if (tau_source_k == 1) {
    AddTauSourceKCFC<NGHOST>(prim, bcc, dt, rhs);
  }
}

// Instantiated templates
template class DynGRMHDPS<Primitive::IdealGas, Primitive::ResetFloor>;
template class DynGRMHDPS<Primitive::PiecewisePolytrope, Primitive::ResetFloor>;
template class DynGRMHDPS<Primitive::EOSCompOSE<Primitive::NormalLogs>,
                          Primitive::ResetFloor>;
template class DynGRMHDPS<Primitive::EOSCompOSE<Primitive::NQTLogs>,
                          Primitive::ResetFloor>;
template class DynGRMHDPS<Primitive::EOSHybrid<Primitive::NormalLogs>,
                          Primitive::ResetFloor>;
template class DynGRMHDPS<Primitive::EOSHybrid<Primitive::NQTLogs>,
                          Primitive::ResetFloor>;

// Macro for defining CoordTerms templates
#define INSTANTIATE_COORD_TERMS(EOSPolicy, ErrorPolicy) \
template \
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::AddCoordTermsEOS<2>( \
      const DvceArray5D<Real> &prim, \
      const DvceArray5D<Real> &bcc, const Real dt, DvceArray5D<Real> &rhs); \
template \
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::AddCoordTermsEOS<3>( \
      const DvceArray5D<Real> &prim, \
      const DvceArray5D<Real> &bcc, const Real dt, DvceArray5D<Real> &rhs); \
template \
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::AddCoordTermsEOS<4>( \
      const DvceArray5D<Real> &prim, \
      const DvceArray5D<Real> &bcc, const Real dt, DvceArray5D<Real> &rhs);

INSTANTIATE_COORD_TERMS(Primitive::IdealGas, Primitive::ResetFloor);
INSTANTIATE_COORD_TERMS(Primitive::PiecewisePolytrope, Primitive::ResetFloor);
INSTANTIATE_COORD_TERMS(Primitive::EOSCompOSE<Primitive::NormalLogs>,
                        Primitive::ResetFloor);
INSTANTIATE_COORD_TERMS(Primitive::EOSCompOSE<Primitive::NQTLogs>, Primitive::ResetFloor);
INSTANTIATE_COORD_TERMS(Primitive::EOSHybrid<Primitive::NormalLogs>,
                        Primitive::ResetFloor);
INSTANTIATE_COORD_TERMS(Primitive::EOSHybrid<Primitive::NQTLogs>, Primitive::ResetFloor);

#undef INSTANTIATE_COORD_TERMS

} // namespace dyngr
