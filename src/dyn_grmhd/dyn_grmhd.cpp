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
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>
#include <iomanip>
#include <limits>
#include <utility>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "tasklist/task_list.hpp"
#include "mesh/mesh.hpp"
#include "mesh/mesh_refinement.hpp"
#include "eos/eos.hpp"
#include "bvals/bvals.hpp"
#include "mhd/mhd.hpp"
#include "z4c/z4c.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "z4c/tmunu.hpp"
#include "cfc/cfc.hpp"
#include "dyn_grmhd.hpp"
#include "tasklist/numerical_relativity.hpp"

#include "eos/primitive_solver_hyd.hpp"
#include "eos/primitive-solver/idealgas.hpp"
#include "eos/primitive-solver/eos_compose.hpp"
#include "eos/primitive-solver/eos_hybrid.hpp"
#include "eos/primitive-solver/piecewise_polytrope.hpp"
#include "eos/primitive-solver/reset_floor.hpp"

// c2p-det gate (user 2026-12-05): magweb C-111 con2prim replay, ported from athenak
// wip/web-c2preplay 2de8db46 + 8f3aee57 (diagnostic only; <time> c2p_replay = N, default 0 = off)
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
    de_diag("de_diag",1,1,1,1,1),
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
  // <mhd> riemann_frame (R-168, user-approved 2026-10-30): eulerian (default, HLLE_DYNGR) |
  // boosted (HLLE in U's frame at each face, rsolvers/hlle_frame_dyn_grmhd.hpp). Read without
  // GetOrAdd, so a default input's parameter copy is unchanged.
  const std::string rfr = pin->DoesParameterExist("mhd", "riemann_frame") ?
                          pin->GetString("mhd", "riemann_frame") : "eulerian";
  if (rfr == "boosted") {
    auto need = [&](bool ok, const char *what) {
      if (ok) return;
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<mhd> riemann_frame = boosted needs " << what << std::endl;
      std::exit(EXIT_FAILURE);
    };
    need(rsolver_method == DynGRMHD_RSolver::hlle_dyngr, "<mhd> rsolver = hlle");
    const std::string ru = pin->DoesParameterExist("mhd", "riemann_frame_U") ?
                           pin->GetString("mhd", "riemann_frame_U") : "eulerian";
    const std::string rr = pin->DoesParameterExist("mhd", "riemann_frame_recon") ?
                           pin->GetString("mhd", "riemann_frame_recon") : "R1";
    need(ru == "eulerian" || ru == "grid_rest", "riemann_frame_U = eulerian | grid_rest");
    // riemann_frame_solver (R-170 item 3): hlle (default) | hllc; FOFC's fallback stays hlle
    const std::string rs = pin->DoesParameterExist("mhd", "riemann_frame_solver") ?
                           pin->GetString("mhd", "riemann_frame_solver") : "hlle";
    need(rs == "hlle" || rs == "hllc", "riemann_frame_solver = hlle | hllc");
    rf_hllc = (rs == "hllc");
    need(rr == "R1" || rr == "R2", "riemann_frame_recon = R1 | R2");
    rf_on = true;
    rf_ugrid = (ru == "grid_rest");
    rf_r2 = (rr == "R2");
    rsolver_method = DynGRMHD_RSolver::hlle_frame_dyngr;
    rf_err = DvceArray1D<int>("rf_err", 2);
    if (rf_r2) {
      auto &indcs = pmy_pack->pmesh->mb_indcs;
      int nmb = std::max((pmy_pack->nmb_thispack), (pmy_pack->pmesh->nmb_maxperrank));
      Kokkos::realloc(rf_vsave, nmb, 3, (indcs.nx3 > 1) ? indcs.nx3 + 2*indcs.ng : 1,
                      (indcs.nx2 > 1) ? indcs.nx2 + 2*indcs.ng : 1, indcs.nx1 + 2*indcs.ng);
    }
    // U3: the ghost/owner probe of the face fluxes (KillingFaceProbe, Valencia rows)
    kill_probe_cycles = pin->GetOrAddInteger("dyn_grmhd", "killing_probe_cycles", 0);
    if (kill_probe_cycles > 0) {
      const char *bk[6] = {"face_probe_xmin", "face_probe_xmax", "face_probe_ymin",
                           "face_probe_ymax", "face_probe_zmin", "face_probe_zmax"};
      for (int q = 0; q < 6; ++q) {
        fm_probe_box[q] = pin->GetOrAddReal("dyn_grmhd", bk[q], (q % 2) ? 1.0e30 : -1.0e30);
      }
    }
    if (global_variable::my_rank == 0) {
      std::cout << "<mhd> riemann_frame = boosted, riemann_frame_U = " << ru
                << ", riemann_frame_recon = " << rr << ", riemann_frame_solver = " << rs
                << std::endl;
    }
  } else if (pin->DoesParameterExist("mhd", "riemann_frame_solver") ||
             pin->DoesParameterExist("mhd", "riemann_frame_U") ||
             pin->DoesParameterExist("mhd", "riemann_frame_recon")) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<mhd> riemann_frame_solver/_U/_recon need riemann_frame = boosted" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (rfr != "eulerian" && rfr != "boosted") {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<mhd> riemann_frame = '" << rfr << "' (eulerian or boosted)" << std::endl;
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
  fofc_scalar_consistent = pin->GetOrAddBoolean("mhd", "fofc_scalar_consistent", false);

  fixed_evolution = pin->GetOrAddBoolean("mhd", "fixed", false);
  gr_dt = pin->GetOrAddBoolean("time", "gr_dt", false);
  dt_skip_excised = pin->GetOrAddBoolean("time", "dt_skip_excised", false);
  dt_floor_keep_velocity = pin->GetOrAddBoolean("time", "dt_floor_keep_velocity", false);
  dt_lim_report = pin->GetOrAddInteger("time", "dt_limiter_report", 0);
  dt_lim_every = pin->GetOrAddInteger("time", "dt_limiter_report_every", 0);

  // <coord> excision_radius_dynamic (R-112 item 3): only with the lapse excision scheme
  exc_dyn = pin->GetOrAddBoolean("coord", "excision_radius_dynamic", false);
  if (exc_dyn) {
    if (!pin->GetOrAddBoolean("coord", "excise", false) ||
        pin->GetOrAddString("coord", "excision_scheme", "fixed") != "lapse") {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<coord> excision_radius_dynamic needs excise = true and "
                << "excision_scheme = lapse" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    exc_rmax = pin->GetOrAddReal("coord", "excision_rmax", 2.5);
    exc_margin = pin->GetOrAddReal("coord", "excision_margin_cells", 4.0);
    exc_vin = pin->GetOrAddReal("coord", "excision_vin", 0.6);
    // the guard's density: the zone's threshold unless set explicitly
    const Real zr = pin->DoesParameterExist("mhd", "atmosphere_zone_rho") ?
                    pin->GetReal("mhd", "atmosphere_zone_rho") : 0.0;
    exc_rho_thr = pin->GetOrAddReal("coord", "excision_rho_thr", zr);
    if (!(exc_rho_thr > 0.0)) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<coord> excision_radius_dynamic needs excision_rho_thr (or <mhd> "
                << "atmosphere_zone_rho) > 0" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    // the state written by outputs/restart.cpp (absent on a fresh start: r_f grows from 0)
    exc_rf = pin->GetOrAddReal("coord", "excision_rf_state", 0.0);
    exc_abs_total = pin->GetOrAddReal("coord", "excision_absorbed_total", 0.0);
  }

  // allocate memory for temperature
  {
    int nmb = std::max((pmy_pack->nmb_thispack), (pmy_pack->pmesh->nmb_maxperrank));
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    int ncells1 = indcs.nx1 + 2*(indcs.ng);
    int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
    int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(temperature, nmb, 1, ncells3, ncells2, ncells1);
    if (pin->GetOrAddBoolean("mhd", "dual_energy_diag", false)) {
      // <mhd> shell_counters: 13 = the flag sensor's compression theta, 14/15 = the sensor
      // ratio and theta that the last C2P's flag came from (mass_closure.hpp)
      const bool shc = pin->GetOrAddBoolean("mhd", "shell_counters", false);
      Kokkos::realloc(de_diag, nmb, shc ? 16 : 13, ncells3, ncells2, ncells1);
    }
  }
  pmclose = new mclose::MassClosure(pp, pin);
  if (pin->DoesParameterExist("mhd", "dint_tlag")) {   // D-int's lag (SaveRestartScalars)
    dint_tlag = pin->GetReal("mhd", "dint_tlag");
    dint_have = pin->GetBoolean("mhd", "dint_have");
  }
  if (!pmclose->on) { delete pmclose; pmclose = nullptr; }

  // <dyn_grmhd> metric_terms (R-140 item 1; metric_faces.hpp). Default cell: nothing below.
  std::string mt = pin->GetOrAddString("dyn_grmhd", "metric_terms", "cell");
  if (mt == "cell") {
    metric_terms = MetricTerms::cell;
  } else if (mt == "analytic_bg") {
    metric_terms = MetricTerms::analytic_bg;
  } else if (mt == "wellbalanced") {
    metric_terms = MetricTerms::wellbalanced;
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<dyn_grmhd> metric_terms = '" << mt << "' (cell, analytic_bg or "
              << "wellbalanced)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // <dyn_grmhd> killing_momentum_bg (R-178): cell (default: the momentum source as
  // metric_terms gives it) or face_diff (killing_t1 + analytic_bg only, checked below)
  if (pin->DoesParameterExist("dyn_grmhd", "killing_momentum_bg")) {
    const std::string kmb = pin->GetString("dyn_grmhd", "killing_momentum_bg");
    if (kmb != "cell" && kmb != "face_diff") {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<dyn_grmhd> killing_momentum_bg = '" << kmb << "' (cell or face_diff)"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    kill_mom_fd = (kmb == "face_diff");
  }
  if (metric_terms != MetricTerms::cell) {
    face_residual_interp = pin->GetOrAddInteger("dyn_grmhd", "face_residual_interp", 4);
    if (face_residual_interp != 2 && face_residual_interp != 4) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<dyn_grmhd> face_residual_interp must be 2 or 4" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (!pin->GetOrAddBoolean("cfc", "puncture_enabled", false)) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<dyn_grmhd> metric_terms = " << mt << " needs the CFC trumpet "
                << "background (<cfc> puncture_enabled = true)" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    if (indcs.ng < 2) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<dyn_grmhd> metric_terms needs nghost >= 2" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    int nmb = std::max((pmy_pack->nmb_thispack), (pmy_pack->pmesh->nmb_maxperrank));
    int n1 = indcs.nx1 + 2*(indcs.ng);
    int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
    int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(fm_res, nmb, 5, n3, n2, n1);
    Kokkos::realloc(fm_x1, nmb, kFmN, n3, n2, n1 + 1);
    if (n2 > 1) Kokkos::realloc(fm_x2, nmb, kFmN, n3, n2 + 1, n1);
    if (n3 > 1) Kokkos::realloc(fm_x3, nmb, kFmN, n3 + 1, n2, n1);
    // the table: w = sqrt(r_iso/M) in [0, 64] (r_iso <= 4096 M), h = 0.0025 (quintic
    // Hermite; 2e-16 relative in rho and rho - 3/2, mpmath check in c122)
    BuildTrumpetTable(ttab, pin->GetOrAddReal("dyn_grmhd", "metric_table_wmax", 64.0),
                      pin->GetOrAddReal("dyn_grmhd", "metric_table_h", 0.0025));
    fm_probe_cycles = pin->GetOrAddInteger("dyn_grmhd", "face_probe_cycles", 0);
    const char *bk[6] = {"face_probe_xmin", "face_probe_xmax", "face_probe_ymin",
                         "face_probe_ymax", "face_probe_zmin", "face_probe_zmax"};
    for (int q = 0; q < 6; ++q) {
      fm_probe_box[q] = pin->GetOrAddReal("dyn_grmhd", bk[q], (q % 2) ? 1.0e30 : -1.0e30);
    }
    if (global_variable::my_rank == 0) {
      std::cout << "<dyn_grmhd> metric_terms = " << mt << ", face_residual_interp = "
                << face_residual_interp << ", trumpet table n = " << ttab.n << std::endl;
    }
    const int nt = pin->GetOrAddInteger("dyn_grmhd", "metric_table_test", 0);
    if (nt > 0) TrumpetTableTest(nt);
  }

  // <mhd> energy_variable (R-155 item 1, user-approved 2026-10-29; dyn_grmhd_killing.cpp).
  // Read without GetOrAdd, so a default (valencia) input's parameter copy is unchanged.
  std::string ev = pin->DoesParameterExist("mhd", "energy_variable") ?
                   pin->GetString("mhd", "energy_variable") : "valencia";
  if (ev == "valencia") {
    energy_variable = EnergyVariable::valencia;
  } else if (ev == "killing_t1") {
    energy_variable = EnergyVariable::killing_t1;
  } else if (ev == "killing_ta") {
    energy_variable = EnergyVariable::killing_ta;
  } else if (ev == "killing_full") {
    energy_variable = EnergyVariable::killing_full;
  } else if (ev == "killing_fz") {
    // R-190 item 1 (KF_z): killing_full's path with the weights frozen per stage (arm (i)) and
    // the spatial source s_z (AddKillingFullTerms); no chord, no rate, no d_t of anything
    energy_variable = EnergyVariable::killing_full;
    kf_fz = true;
  } else if (ev == "killing_fcfc") {
    // R-191 item 1 (KF_CFC): KF_z's path with the source s_CFC = -(alpha/3) S D_k beta'^k
    energy_variable = EnergyVariable::killing_full;
    kf_fz = true;
    kf_fcfc = true;
  } else if (ev == "killing_fcfc_ta") {
    // R-221 item 1 (KF_CFC-ta-bg): KF_CFC with T = sqrt(g) (alpha tau - beta'^k S_k) (w_D = alpha,
    // the rest-mass work explicit) and the analytic background (kf_bgw, below)
    energy_variable = EnergyVariable::killing_full;
    kf_fz = true;
    kf_fcfc = true;
    kf_rm = true;
    kf_bgw = true;
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<mhd> energy_variable = '" << ev << "' (valencia, killing_t1, "
              << "killing_ta, killing_full, killing_fz, killing_fcfc or killing_fcfc_ta)"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (kill_mom_fd && (energy_variable != EnergyVariable::killing_t1 ||
                      metric_terms != MetricTerms::analytic_bg)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<dyn_grmhd> killing_momentum_bg = face_diff needs <mhd> energy_variable = "
              << "killing_t1 and <dyn_grmhd> metric_terms = analytic_bg" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (energy_variable == EnergyVariable::killing_full) {
    // R-165 item 4: the weights are the current CFC metric's (alpha, beta'), at faces the
    // Riemann solver's own face metric, so no background, frame or puncture condition
    auto need = [&](bool ok, const char *what) {
      if (ok) return;
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<mhd> energy_variable = killing_full needs " << what << std::endl;
      std::exit(EXIT_FAILURE);
    };
    need(metric_terms == MetricTerms::cell, "<dyn_grmhd> metric_terms = cell");
    need(pmy_pack->pmesh->three_d, "a 3D mesh");
    need(pin->DoesBlockExist("cfc"), "CFC (the source assumes gamma_ij = psi^4 delta_ij)");
    need(!pin->DoesParameterExist("mhd", "killing_weights"),
         "no <mhd> killing_weights (its weights are the metric's)");
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    need(indcs.ng >= 2, "nghost >= 2");
    kf_dtg = pin->GetOrAddBoolean("mhd", "killing_full_dtg", false);
    need(!(kf_fz && kf_dtg), "killing_full_dtg = false with killing_fz/fcfc (frozen weights)");
    if (kf_bgw) {   // R-221: killing_fcfc_ta (its rest mass is explicit by definition)
      need(!pin->DoesParameterExist("mhd", "killing_full_rest_mass"),
           "no <mhd> killing_full_rest_mass with killing_fcfc_ta (explicit by definition)");
      if (pin->DoesParameterExist("mhd", "killing_full_bg")) {   // read without GetOrAdd
        const std::string kb = pin->GetString("mhd", "killing_full_bg");
        need(kb == "analytic" || kb == "none", "killing_full_bg = analytic | none");
        kf_bgw = (kb == "analytic");
      }
      if (kf_bgw) {
        int nmbr = std::max((pmy_pack->nmb_thispack), (pmy_pack->pmesh->nmb_maxperrank));
        Kokkos::realloc(kill_res, nmbr, 4, indcs.nx3 + 2*indcs.ng, indcs.nx2 + 2*indcs.ng,
                        indcs.nx1 + 2*indcs.ng);
        Kokkos::realloc(kbg_ell, nmbr, indcs.nx3 + 2*indcs.ng, indcs.nx2 + 2*indcs.ng,
                        indcs.nx1 + 2*indcs.ng);
        if (pin->DoesParameterExist("cfc", "puncture_enabled") &&
            pin->GetBoolean("cfc", "puncture_enabled")) {   // the trumpet at faces and cells
          BuildTrumpetTable(ttab, pin->GetOrAddReal("dyn_grmhd", "metric_table_wmax", 64.0),
                            pin->GetOrAddReal("dyn_grmhd", "metric_table_h", 0.0025));
        }
      }
    }
    // R-194 item 3: read without GetOrAdd, so an input without it is unchanged
    if (!kf_rm && pin->DoesParameterExist("mhd", "killing_full_rest_mass")) {
      const std::string rm = pin->GetString("mhd", "killing_full_rest_mass");
      need(rm == "paired" || rm == "explicit", "killing_full_rest_mass = paired | explicit");
      kf_rm = (rm == "explicit");
      need(!kf_rm || (kf_dtg && !kf_fz),
           "killing_full_dtg = true (arm ii) with killing_full_rest_mass = explicit");
    }
    auto cflag = [&](const char *key) {
      return pin->DoesParameterExist("cfc", key) && pin->GetBoolean("cfc", key);
    };
    if (kf_dtg) {
      // R-174: the residual differenced between stage solves needs a solve every stage, a
      // constant residual scale (the assembly CFC::AssembleADM uses; no ramp), and a
      // background that moves only analytically (no puncture-mass update)
      need(pin->GetOrAddInteger("cfc", "solve_interval", 0) <= 0,
           "<cfc> solve_interval <= 0 with killing_full_dtg (a metric solve every stage)");
      need(!pin->DoesParameterExist("cfc", "residual_scale_t1"),
           "a constant <cfc> residual_scale (no residual_scale_t1 ramp) with killing_full_dtg");
      need(!cflag("puncture_enabled") || cflag("freeze_puncture_mass"),
           "<cfc> freeze_puncture_mass = true with a puncture and killing_full_dtg");
      kf_bgmove = cflag("puncture_enabled") && cflag("puncture_moving");
      if (kf_bgmove) {
        BuildTrumpetTable(ttab, pin->GetOrAddReal("dyn_grmhd", "metric_table_wmax", 64.0),
                          pin->GetOrAddReal("dyn_grmhd", "metric_table_h", 0.0025));
      }
      kf_split_every = pin->GetOrAddInteger("mhd", "killing_full_split_every", 0);
      kf_split_rho = pin->GetOrAddReal("mhd", "killing_full_split_rho", 0.0);
      kf_split_rmin = pin->GetOrAddReal("mhd", "killing_full_split_rmin", 0.0);
      LoadKillingScalars(pin);
    }
    kill_probe_cycles = pin->GetOrAddInteger("dyn_grmhd", "killing_probe_cycles", 0);
    if (kill_probe_cycles > 0) {   // the ghost/owner probe of the T face flux
      const char *bk[6] = {"face_probe_xmin", "face_probe_xmax", "face_probe_ymin",
                           "face_probe_ymax", "face_probe_zmin", "face_probe_zmax"};
      for (int q = 0; q < 6; ++q) {
        fm_probe_box[q] = pin->GetOrAddReal("dyn_grmhd", bk[q], (q % 2) ? 1.0e30 : -1.0e30);
      }
    }
    int nmb = std::max((pmy_pack->nmb_thispack), (pmy_pack->pmesh->nmb_maxperrank));
    Kokkos::realloc(kf_prev, nmb, 10, indcs.nx3 + 2*indcs.ng, indcs.nx2 + 2*indcs.ng,
                    indcs.nx1 + 2*indcs.ng);
    if (kf_split_every > 0) {
      // KFSPLIT: s_T background, residual (all cells, then the masked set), the background's
      // chord effect (all, masked), and the masked L1 of (chord effect - analytic), of analytic;
      // 8-16: the residual's d_t on the masked set (R-177 item 2); 17-22: the hole's work
      // against its force (R-177 addendum; ReportKillingStage)
      Kokkos::realloc(kill_scr, nmb, 23, indcs.nx3, indcs.nx2, indcs.nx1);
    }
    if (global_variable::my_rank == 0) {
      std::cout << "<mhd> energy_variable = killing_full, killing_full_dtg = "
                << (kf_dtg ? "true (arm ii: d_t' g, the residual from the previous stage"
                           : "false (arm i: d_t' g = 0")
                << ((kf_dtg && kf_bgmove) ? ", the moving background analytic)" : ")")
                << std::endl;
    }
  } else if (energy_variable != EnergyVariable::valencia) {
    // the weights (alpha0, beta0) are the BH-frame Killing vector of a stationary background:
    // the hole at rest on the grid and its mass frozen (the comoving version is not approved)
    auto need = [&](bool ok, const char *what) {
      if (ok) return;
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<mhd> energy_variable = " << ev << " needs " << what << std::endl;
      std::exit(EXIT_FAILURE);
    };
    auto flag = [&](const char *key) {
      return pin->DoesParameterExist("cfc", key) && pin->GetBoolean("cfc", key);
    };
    // <mhd> killing_weights (R-158): trumpet (default: the hole's static background) or
    // boost, (alpha0, beta0) = (1, xidot) with xidot the constant frame velocity
    // (<cfc> frame_vel*): d_t' of flat comoving coordinates, T = sqrt(g)(E - xidot.S - D)
    const std::string kw = pin->DoesParameterExist("mhd", "killing_weights") ?
                           pin->GetString("mhd", "killing_weights") : "trumpet";
    need(kw == "trumpet" || kw == "boost" || kw == "comoving",
         "<mhd> killing_weights = trumpet, boost or comoving");
    kill_boost = (kw == "boost");
    kill_comov = (kw == "comoving");
    if (kill_comov) {
      // R-175: the trumpet weights at the comoving hole (any frame: constant, accelerated or
      // the controller), or (1, 0) without a puncture (then Valencia to round-off, gate G1);
      // killing_ta too (R-188 item 5: D's weight alpha0 moves with the hole)
      need(energy_variable == EnergyVariable::killing_t1 ||
           energy_variable == EnergyVariable::killing_ta,
           "energy_variable = killing_t1 or killing_ta with killing_weights = comoving");
      kill_flat = !flag("puncture_enabled");
      if (!kill_flat) {
        need(flag("freeze_puncture_mass"), "<cfc> freeze_puncture_mass = true");
        need(metric_terms == MetricTerms::analytic_bg,
             "<dyn_grmhd> metric_terms = analytic_bg with killing_weights = comoving");
      }
    } else {
      need(!flag("frame_controller"), "a constant frame (<cfc> frame_controller = false)");
    }
    if (kill_comov) {
    } else if (kill_boost) {
      need(!flag("puncture_enabled"), "no puncture (killing_weights = boost: flat background)");
      need(!pin->DoesParameterExist("cfc", "frame_accel1") &&
           !pin->DoesParameterExist("cfc", "frame_accel2") &&
           !pin->DoesParameterExist("cfc", "frame_accel3"),
           "a constant frame velocity (no <cfc> frame_accel*)");
    } else {
      need(flag("puncture_enabled"), "<cfc> puncture_enabled = true (the trumpet background)");
      need(!flag("puncture_moving"), "the BH frame (<cfc> puncture_moving = false)");
      need(flag("freeze_puncture_mass"), "<cfc> freeze_puncture_mass = true");
    }
    // R-171: metric_terms = analytic_bg | wellbalanced allowed (the analytic background at faces;
    // AddKillingTerms then takes the metric derivatives AddCoordTermsFM applied)
    need(metric_terms == MetricTerms::cell || !kill_boost,
         "<dyn_grmhd> metric_terms = cell with killing_weights = boost");
    need(!kill_mom_fd || !(kill_boost || kill_flat),
         "the trumpet weights with <dyn_grmhd> killing_momentum_bg = face_diff");
    need(pmy_pack->pmesh->three_d, "a 3D mesh");
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    need(indcs.ng >= 2, "nghost >= 2");
    int nmb = std::max((pmy_pack->nmb_thispack), (pmy_pack->pmesh->nmb_maxperrank));
    Kokkos::realloc(kill_res, nmb, 5, indcs.nx3 + 2*indcs.ng, indcs.nx2 + 2*indcs.ng,
                    indcs.nx1 + 2*indcs.ng);
    if (kill_comov) {   // the weight-motion source per cell (KCLOSE item "motion")
      Kokkos::realloc(kill_scr, nmb, 1, indcs.nx3, indcs.nx2, indcs.nx1);
    }
    BuildTrumpetTable(ttab, pin->GetOrAddReal("dyn_grmhd", "metric_table_wmax", 64.0),
                      pin->GetOrAddReal("dyn_grmhd", "metric_table_h", 0.0025));
    kill_probe_cycles = pin->GetOrAddInteger("dyn_grmhd", "killing_probe_cycles", 0);
    if (kill_probe_cycles > 0) {
      const char *bk[6] = {"face_probe_xmin", "face_probe_xmax", "face_probe_ymin",
                           "face_probe_ymax", "face_probe_zmin", "face_probe_zmax"};
      for (int q = 0; q < 6; ++q) {
        fm_probe_box[q] = pin->GetOrAddReal("dyn_grmhd", bk[q], (q % 2) ? 1.0e30 : -1.0e30);
      }
    }
    if (global_variable::my_rank == 0) {
      std::cout << "<mhd> energy_variable = " << ev << ", killing_weights = " << kw
                << (kill_flat ? " (no puncture: weights (1, 0))" : "")
                << " (trumpet table n = " << ttab.n << ")" << std::endl;
    }
  }

  // <mhd> killing_source_diag (R-165 item 3(a), dyn_grmhd_killing.cpp): trumpet weights only;
  // a Valencia run takes w from <mhd> killing_closure (t1 | ta)
  kill_diag = pin->DoesParameterExist("mhd", "killing_source_diag") &&
              pin->GetBoolean("mhd", "killing_source_diag");
  if (kill_diag) {
    auto dneed = [&](bool ok, const char *what) {
      if (ok) return;
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<mhd> killing_source_diag needs " << what << std::endl;
      std::exit(EXIT_FAILURE);
    };
    auto dflag = [&](const char *key) {
      return pin->DoesParameterExist("cfc", key) && pin->GetBoolean("cfc", key);
    };
    dneed(!kill_boost, "trumpet weights (not killing_weights = boost)");
    dneed(dflag("puncture_enabled") && !dflag("puncture_moving"),
          "the BH frame (<cfc> puncture_enabled = true, puncture_moving = false)");
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    dneed(pmy_pack->pmesh->three_d && indcs.ng >= 2, "a 3D mesh with nghost >= 2");
    if (energy_variable == EnergyVariable::valencia) {
      const std::string kc = pin->DoesParameterExist("mhd", "killing_closure") ?
                             pin->GetString("mhd", "killing_closure") : "";
      dneed(kc == "t1" || kc == "ta", "<mhd> killing_closure = t1 | ta (a Valencia run)");
      kill_diag_ta = (kc == "ta");
      int nmb = std::max((pmy_pack->nmb_thispack), (pmy_pack->pmesh->nmb_maxperrank));
      Kokkos::realloc(kill_res, nmb, 5, indcs.nx3 + 2*indcs.ng, indcs.nx2 + 2*indcs.ng,
                      indcs.nx1 + 2*indcs.ng);
      BuildTrumpetTable(ttab, pin->GetOrAddReal("dyn_grmhd", "metric_table_wmax", 64.0),
                        pin->GetOrAddReal("dyn_grmhd", "metric_table_h", 0.0025));
    } else {
      kill_diag_ta = (energy_variable == EnergyVariable::killing_ta);
    }
    kill_diag_every = pin->GetOrAddInteger("mhd", "killing_source_diag_every", 25);
    kdiag = DvceArray2D<Real>("kdiag", kKdBins, kKdComp);
  }

  // <mhd> dual_energy_restart_init (R-209, user-approved 2026-11-02): see dyn_grmhd.hpp
  if (pin->DoesParameterExist("mhd", "dual_energy_restart_init")) {
    de_restart_init = pin->GetBoolean("mhd", "dual_energy_restart_init");
  }
  // <dyn_grmhd> tau_source_K (R-194 items 1, 2, 5, user-approved 2026-10-31;
  // dyn_grmhd_killing.cpp AddTauSourceK). Read without GetOrAdd: an input without it is unchanged.
  if (pin->DoesParameterExist("dyn_grmhd", "tau_source_K")) {
    const std::string tk = pin->GetString("dyn_grmhd", "tau_source_K");
    auto kneed = [&](bool ok, const char *what) {
      if (ok) return;
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<dyn_grmhd> tau_source_K = " << tk << " needs " << what << std::endl;
      std::exit(EXIT_FAILURE);
    };
    kneed(tk == "xcfc" || tk == "keff" || tk == "kcfc" || tk == "ktr" || tk == "kcfc_bg" ||
          tk == "keff_bg", "one of xcfc, keff, kcfc, ktr, kcfc_bg, keff_bg");
    tau_source_k = (tk == "keff") ? TauSourceK::keff : ((tk == "kcfc") ? TauSourceK::kcfc :
                   ((tk == "ktr") ? TauSourceK::ktr : ((tk == "kcfc_bg") ? TauSourceK::kcfc_bg :
                   ((tk == "keff_bg") ? TauSourceK::keff_bg : TauSourceK::xcfc))));
  }
  // <dyn_grmhd> trace_diag, trace_diag_ahat (R-197 item 1 and addendum, user-approved
  // 2026-11-01; diagnostics only). Read without GetOrAdd: an input without them is unchanged.
  if (pin->DoesParameterExist("dyn_grmhd", "trace_diag")) {
    trace_diag = pin->GetBoolean("dyn_grmhd", "trace_diag");
  }
  if (pin->DoesParameterExist("dyn_grmhd", "trace_diag_ahat")) {
    const std::string ta = pin->GetString("dyn_grmhd", "trace_diag_ahat");
    if ((ta != "xcfc" && ta != "cfc_lagged") || (ta == "cfc_lagged" && !trace_diag) ||
        (ta == "cfc_lagged" && pin->DoesParameterExist("cfc", "puncture_enabled") &&
         pin->GetBoolean("cfc", "puncture_enabled"))) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<dyn_grmhd> trace_diag_ahat = xcfc | cfc_lagged; cfc_lagged needs "
                << "trace_diag = true and no puncture" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    trace_ahat = (ta == "cfc_lagged");
  }
  if (pin->DoesParameterExist("dyn_grmhd", "trace_diag_held")) {
    trace_held = pin->GetBoolean("dyn_grmhd", "trace_diag_held");
    if (trace_held && !trace_diag) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<dyn_grmhd> trace_diag_held needs trace_diag = true" << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }
  if (trace_diag) {
    trace_every = pin->GetOrAddInteger("dyn_grmhd", "trace_diag_every", 1);
    trace_rhoc = pin->GetOrAddReal("dyn_grmhd", "trace_diag_rhoc", 3.24e-4);
    trace_rmin = pin->GetOrAddReal("dyn_grmhd", "trace_diag_rmin", 2.0);
    trace_rmax = pin->GetOrAddReal("dyn_grmhd", "trace_diag_rmax", 200.0);
  }
  if (tau_source_k != TauSourceK::xcfc || trace_diag) {
    auto kneed = [&](bool ok, const char *what) {
      if (ok) return;
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<dyn_grmhd> tau_source_K needs " << what << std::endl;
      std::exit(EXIT_FAILURE);
    };
    auto kflag = [&](const char *key) {
      return pin->DoesParameterExist("cfc", key) && pin->GetBoolean("cfc", key);
    };
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    kneed(energy_variable == EnergyVariable::valencia, "<mhd> energy_variable = valencia");
    kneed(metric_terms == MetricTerms::cell, "<dyn_grmhd> metric_terms = cell");
    kneed(pin->DoesBlockExist("cfc"), "CFC (gamma_ij = psi^4 delta_ij)");
    kneed(pmy_pack->pmesh->three_d && indcs.ng >= 2, "a 3D mesh with nghost >= 2");
    kneed(!kill_diag, "no <mhd> killing_source_diag");
    if (TskChord()) {
      // the actual d_t ln psi: arm (ii)'s residual chord and the background's analytic rate
      // (as killing_full_dtg, dyn_grmhd.cpp above), as a source term only
      // trace_diag_held (R-282): the diagnostic alone (no keff/ktr/keff_bg) may run with a held
      // residual and an accreting puncture; the solution modes keep both requirements
      const bool held = trace_held && !TskSolChord();
      kneed(held || pin->GetOrAddInteger("cfc", "solve_interval", 0) <= 0,
            "<cfc> solve_interval <= 0 (a metric solve every stage)");
      kneed(!pin->DoesParameterExist("cfc", "residual_scale_t1"),
            "a constant <cfc> residual_scale (no residual_scale_t1 ramp)");
      kneed(held || !kflag("puncture_enabled") || kflag("freeze_puncture_mass"),
            "<cfc> freeze_puncture_mass = true with a puncture");
      kneed(!trace_held || held, "trace_diag_held with no keff/ktr/keff_bg");
      kf_bgmove = kflag("puncture_enabled") && kflag("puncture_moving");
      if (kf_bgmove && ttab.n == 0) {
        BuildTrumpetTable(ttab, pin->GetOrAddReal("dyn_grmhd", "metric_table_wmax", 64.0),
                          pin->GetOrAddReal("dyn_grmhd", "metric_table_h", 0.0025));
      }
      // the restart's chord bookkeeping only where the restart carries kf_prev (KfRst): a
      // trace_diag-only run starts its chord fresh (kf_have_prev false: R unavailable)
      if (KfRst()) LoadKillingScalars(pin);
      int nmb = std::max((pmy_pack->nmb_thispack), (pmy_pack->pmesh->nmb_maxperrank));
      Kokkos::realloc(kf_prev, nmb, 10, indcs.nx3 + 2*indcs.ng, indcs.nx2 + 2*indcs.ng,
                      indcs.nx1 + 2*indcs.ng);
      if (trace_diag) {
        Kokkos::realloc(tr_diag, nmb, kTrN, indcs.nx3 + 2*indcs.ng, indcs.nx2 + 2*indcs.ng,
                        indcs.nx1 + 2*indcs.ng);
      }
    }
    if (global_variable::my_rank == 0) {
      const char *nm[6] = {"xcfc", "keff", "kcfc", "ktr", "kcfc_bg", "keff_bg"};
      std::cout << "<dyn_grmhd> tau_source_K = " << nm[static_cast<int>(tau_source_k)]
                << (TskChord() ? (kf_bgmove ? " (d_t ln psi: the residual chord + the moving "
                                              "background's analytic rate)"
                                            : " (d_t ln psi: the chord of psi^4)") : "")
                << (trace_diag ? "; trace_diag (R, T_ij -> mhd_trace_diag)" : "")
                << (trace_ahat ? "; trace_diag_ahat = cfc_lagged (psi, lapse: Ahat = psi^6 "
                                 "(L beta)/(2 alpha), the previous stage's)" : "")
                << std::endl;
    }
  }

  // <mhd> tau_budget_every (R-184 items 1-4, user-approved 2026-10-30; diagnostics only,
  // dyn_grmhd_taubudget.cpp). Read without GetOrAdd: an input without it is unchanged.
  if (pin->DoesParameterExist("mhd", "tau_budget_every")) {
    tb_every = pin->GetInteger("mhd", "tau_budget_every");
  }
  if (tb_every > 0) {
    auto tneed = [&](bool ok, const char *what) {
      if (ok) return;
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<mhd> tau_budget_every needs " << what << std::endl;
      std::exit(EXIT_FAILURE);
    };
    auto tflag = [&](const char *key) {
      return pin->DoesParameterExist("cfc", key) && pin->GetBoolean("cfc", key);
    };
    const std::string bins = pin->GetOrAddString("mhd", "tau_budget_bins", "star");
    tneed(bins == "star" || bins == "shells", "<mhd> tau_budget_bins = star | shells");
    tb_shells = (bins == "shells");
    tb_rhoc = pin->GetOrAddReal("mhd", "tau_budget_rhoc", 3.24e-4);
    tb_rstar = pin->GetOrAddReal("mhd", "tau_budget_rstar", 0.677);
    tb_tmin = pin->GetOrAddReal("mhd", "tau_budget_tmin", -1.0e30);
    tb_tmax = pin->GetOrAddReal("mhd", "tau_budget_tmax", 1.0e30);
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    tneed(pmy_pack->pmesh->three_d, "a 3D mesh");
    tneed(!kill_boost && !kill_flat, "trumpet weights (not killing_weights = boost / flat)");
    tneed(!tb_shells || tflag("puncture_enabled"), "a puncture with tau_budget_bins = shells");
    if (energy_variable == EnergyVariable::killing_full) {
      // A's background part: the trumpet table (built for a moving background already)
      tneed(tflag("puncture_enabled"), "a puncture with killing_full");
      if (ttab.n == 0) {
        BuildTrumpetTable(ttab, pin->GetOrAddReal("dyn_grmhd", "metric_table_wmax", 64.0),
                          pin->GetOrAddReal("dyn_grmhd", "metric_table_h", 0.0025));
      }
    }
    int nmb = std::max((pmy_pack->nmb_thispack), (pmy_pack->pmesh->nmb_maxperrank));
    Kokkos::realloc(tb_c, nmb, kTbNc, indcs.nx3, indcs.nx2, indcs.nx1);
    if (energy_variable != EnergyVariable::valencia) {
      Kokkos::realloc(tb_fv, nmb, 3, indcs.nx3 + 1, indcs.nx2 + 1, indcs.nx1 + 1);
    }
    if (kill_comov) {
      Kokkos::realloc(tb_u, nmb, 4, indcs.nx3 + 2*indcs.ng, indcs.nx2 + 2*indcs.ng,
                      indcs.nx1 + 2*indcs.ng);
    }
    if (global_variable::my_rank == 0) {
      std::cout << "<mhd> tau_budget_every = " << tb_every << ", bins = " << bins
                << ", t in [" << tb_tmin << ", " << tb_tmax << "]" << std::endl;
    }
  }
}

DynGRMHD::~DynGRMHD() {
  delete pmclose;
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
  if (metric_terms != MetricTerms::cell) {   // the face metric (metric_faces.hpp)
    if (rsolver_method == DynGRMHD_RSolver::llf_dyngr) {
      pnr->QueueTask(
        &DynGRMHDPS<EOSPolicy, ErrorPolicy>::CalcFluxes<DynGRMHD_RSolver::llf_dyngr, true>,
        this, MHD_Flux, "MHD_Flux", Task_Run, {MHD_CopyU});
    } else if (rsolver_method == DynGRMHD_RSolver::hlle_dyngr) {
      pnr->QueueTask(
        &DynGRMHDPS<EOSPolicy, ErrorPolicy>::CalcFluxes<DynGRMHD_RSolver::hlle_dyngr, true>,
        this, MHD_Flux, "MHD_Flux", Task_Run, {MHD_CopyU});
    } else if (rsolver_method == DynGRMHD_RSolver::hlle_frame_dyngr) {
      pnr->QueueTask(&DynGRMHDPS<EOSPolicy, ErrorPolicy>::CalcFluxes<
                       DynGRMHD_RSolver::hlle_frame_dyngr, true>,
                     this, MHD_Flux, "MHD_Flux", Task_Run, {MHD_CopyU});
    } else {
      abort();
    }
  } else if (rsolver_method == DynGRMHD_RSolver::llf_dyngr) {
    pnr->QueueTask(
           &DynGRMHDPS<EOSPolicy, ErrorPolicy>::CalcFluxes<DynGRMHD_RSolver::llf_dyngr>,
           this, MHD_Flux, "MHD_Flux", Task_Run, {MHD_CopyU});
  } else if (rsolver_method == DynGRMHD_RSolver::hlle_dyngr) {
    pnr->QueueTask(
           &DynGRMHDPS<EOSPolicy, ErrorPolicy>::CalcFluxes<DynGRMHD_RSolver::hlle_dyngr>,
           this, MHD_Flux, "MHD_Flux", Task_Run, {MHD_CopyU});
  } else if (rsolver_method == DynGRMHD_RSolver::hlle_frame_dyngr) {
    pnr->QueueTask(
           &DynGRMHDPS<EOSPolicy, ErrorPolicy>::CalcFluxes<DynGRMHD_RSolver::hlle_frame_dyngr>,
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
    // the current stage's metric rather than the previous one -- in the ghost cells too
    // (R-072 M1: psi exchanged and g_dd reassembled there first, so a ghost's metric is
    // its owner's bitwise; waiting on CFC_SolvePsi alone left ghosts one solve stale,
    // C-055); a no-cfc run is
    // unaffected since AddExtraDependencies() only promotes optional deps whose
    // physics module actually exists.
    pnr->QueueTask(&DynGRMHDPS<EOSPolicy, ErrorPolicy>::ConToPrim, this, MHD_C2P,
                   "MHD_C2P", Task_Run, {MHD_BCS, MHD_SetADM},
                   {Z4c_Excise, CFC_AssemblePsiG});
    pnr->QueueTask(&DynGRMHD::UpdateExcisionMasks, this, MHD_Excise, "MHD_Excise",
                   Task_Run, {MHD_SetADM});
    if (eos.zone_unmask) {   // needs the rebuild after the C2P (the branch below)
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<mhd> atmosphere_zone_unmask needs <adm> dynamic = false"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
  } else {
    pnr->QueueTask(&DynGRMHDPS<EOSPolicy, ErrorPolicy>::ConToPrim, this, MHD_C2P,
                   "MHD_C2P", Task_Run, {MHD_BCS}, {Z4c_Excise, CFC_AssemblePsiG});

    // The dynamic excision schemes (lapse/horizon) rebuild excision_floor/_flux from
    // the CURRENT lapse every cycle; only "fixed" is filled once at construction
    // (coordinates.cpp:111).  The branch above queues that refresh, but it is gated
    // on <adm> dynamic=true -- which no CFC fixture sets (all leave <adm> empty, so
    // adm.cpp:34 defaults it false).  The result was that excision_scheme=lapse
    // allocated its masks, never wrote them, and silently excised nothing at all in
    // every CFC run: verified in a TDE run where density inside the nominal excision
    // radius sat at 1.9e-9 instead of dexcise=1e-24, velocities there were nonzero,
    // and no mass ever left the grid.  So queue the refresh here too.
    // Dependencies mirror MHD_Newdt just below: MHD_C2P required, CFC_AssembleFinal
    // optional so that with <cfc> active the mask is built from the fully assembled
    // lapse of this step (and the optional dep is simply dropped when CFC is absent).
    if (pmy_pack->pcoord->coord_data.bh_excise &&
        pmy_pack->pcoord->coord_data.excision_scheme != ExcisionScheme::fixed) {
      // CFC_BCSADM (optional, implies CFC_AssembleFinal): AssembleLapseShiftK writes alpha on
    // the interior only, so the rebuild must wait for the ADM ghost exchange; otherwise the
    // ghost masks (and F1's ghost decisions, atmosphere_zone_unmask) use the previous solve's
    // lapse and differ from their owners at the next cycle's first flux call (R-093 Sec. 1;
    // measured by the C-099 probe at the excision boundary, all ghost depths)
    pnr->QueueTask(&DynGRMHD::UpdateExcisionMasks, this, MHD_Excise, "MHD_Excise",
                     Task_Run, {MHD_C2P}, {CFC_BCSADM});
    }
  }
  // CFC_AssembleFinal is optional for the same reason: MHD_Newdt should see the final
  // lapse/shift when cfc is active, but is unaffected when it isn't.
  // dyn_grmhd_newdt.cpp's NewTimeStep replaces mhd::MHD::NewTimeStep here -- the
  // latter hardcodes max_dv=1 (speed of light) for any is_dynamical_relativistic_ run,
  // this module's own version can instead use the real GR fast magnetosonic speed
  // (gated on <time>/gr_dt) via this module's primitive-solver EOS.
  // With <mhd> atmosphere_zone_unmask the mask rebuild also sets the state of the cells
  // it un-excises, so NewTimeStep must come after it.
  if (eos.zone_unmask && pmy_pack->pcoord->coord_data.bh_excise &&
      pmy_pack->pcoord->coord_data.excision_scheme != ExcisionScheme::fixed) {
    pnr->QueueTask(&DynGRMHDPS<EOSPolicy, ErrorPolicy>::NewTimeStep, this, MHD_Newdt,
                   "MHD_Newdt", Task_Run, {MHD_C2P, MHD_Excise}, {CFC_AssembleFinal});
  } else {
    pnr->QueueTask(&DynGRMHDPS<EOSPolicy, ErrorPolicy>::NewTimeStep, this, MHD_Newdt,
                   "MHD_Newdt", Task_Run, {MHD_C2P}, {CFC_AssembleFinal});
  }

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
  if (eos.de_on) {
    Real err = eos.DualEnergySelfTest(pmy_pack->pmhd->u0, pmy_pack->pmhd->w0);
    if (global_variable::my_rank == 0) {
      std::cout << "dual energy V0 self-test: max relative error of the entropy inversion"
                << " over dense cells = " << err << std::endl;
      std::cout << "dual energy: Y = (K/kmax)^" << eos.de_ypow << ", reconstruct "
                << (eos.de_recon_rhoy ? "rho*Y" : "Y") << ", tracer flux "
                << (eos.de_flux_hll ? "hll" : "mass") << ", shock sensor "
                << (eos.de_sensor == 0 ? "jump" : (eos.de_sensor == 1 ? "jameson" : "vcurv"))
                << ", dilate " << eos.de_dilate << ", second-law guard "
                << (eos.de_second_law ? "on" : "off") << std::endl;
    }
  }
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
  RefreshExcisionMasks();
  eos.de_stage = stage;   // dual_energy_diag per-stage slots only
  eos.MetricProbe(0, stage);   // R-072 item 1 (debug; off unless the probe is set)
  eos.MassLedgerPre(stage);
  if (pmclose != nullptr) pmclose->StagePre(stage);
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
  eos.DrainZone(stage, pdrive->nexp_stages, pdrive->gam0, pmy_pack->pmesh->time,
                pmy_pack->pmesh->ncycle);
  eos.DrainCeil(stage, pdrive->nexp_stages, pdrive->gam0, pmy_pack->pmesh->time,
                pmy_pack->pmesh->ncycle);   // <mhd> atm_ceiling ledger (R-270)
  eos.ShockCounters(stage, pdrive->nexp_stages, pmy_pack->pmesh->ncycle);   // R-112 item 1
  eos.UpdateShockFlags();   // dual_energy_flag_exchange: the owner decides (R-069)
  eos.MassLedgerPost(stage, pdrive->nexp_stages, pdrive->gam0, pdrive->gam1, pdrive->beta,
                     pmy_pack->pmesh->dt, pmy_pack->pmesh->time, pmy_pack->pmesh->ncycle);
  if (pmclose != nullptr) {
    pmclose->StagePost(stage, pdrive->nexp_stages, pdrive->gam0, pdrive->gam1, pdrive->beta,
                       pmy_pack->pmesh->dt, eos.ml_d0, eos.ml_cls, eos.ml_c2p,
                       pmy_pack->pmesh->ncycle, pmy_pack->pmesh->time);
  }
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
  RefreshExcisionMasks();
  eos.ConsToPrim(pmy_pack->pmhd->u0, pmy_pack->pmhd->b0, pmy_pack->pmhd->bcc0,
                 pmy_pack->pmhd->w0, temperature, is, ie, js, je, ks, ke, false);
}

//----------------------------------------------------------------------------------------
//! \fn void DynGRMHDPS::UpdateShockFlags()
//! \brief dual_energy_flag_exchange: the owner's flags after a C2P outside the RK stages
//! (the regrid path, CFC::ReinitializeMetricForAMR)
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::UpdateShockFlags() {
  eos.UpdateShockFlags();
}

//----------------------------------------------------------------------------------------
//! \fn int DynGRMHDPS::RestartStateVars()
//! \brief restart_state (outputs/restart_state.hpp): w0, u0's flag slot(s), bcc0,
//! temperature, and de_streak when dual_energy_shock_persist > 1
template<class EOSPolicy, class ErrorPolicy>
int DynGRMHDPS<EOSPolicy, ErrorPolicy>::RestartStateVars() {
  auto *pmhd = pmy_pack->pmhd;
  const int nw = pmhd->w0.extent_int(1);
  const int nflag = pmhd->u0.extent_int(1) - (pmhd->nmhd + pmhd->nscalars);
  return nw + nflag + 3 + 1 + ((eos.de_persist > 1) ? 1 : 0) + (KfRst() ? 13 : 0) +
         (eos.de_eint ? 1 : 0);
}

//! the same variables as named groups (restart_state.hpp: the file's layout, so a later
//! binary maps them by name)
template<class EOSPolicy, class ErrorPolicy>
std::string DynGRMHDPS<EOSPolicy, ErrorPolicy>::RestartStateLayout() {
  auto *pmhd = pmy_pack->pmhd;
  const int nw = pmhd->w0.extent_int(1);
  const int nflag = pmhd->u0.extent_int(1) - (pmhd->nmhd + pmhd->nscalars);
  std::string s = "dyngr.w0:" + std::to_string(nw);
  if (nflag > 0) s += ",dyngr.flag:" + std::to_string(nflag);
  s += ",dyngr.bcc0:3,dyngr.temp:1";
  if (eos.de_persist > 1) s += ",dyngr.streak:1";
  if (KfRst()) s += ",dyngr.kfprev:10,dyngr.kfbres:3";   // killing_full arm (ii), R-174 (b)
  if (eos.de_eint) s += ",dyngr.rholag:1";   // D-int's lagged rho (AddDIntSource)
  return s;
}

template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::SaveRestartState(DvceArray5D<Real> &dst,
                                                          int ns) {
  auto *pmhd = pmy_pack->pmhd;
  const int nmb = pmy_pack->nmb_thispack;
  const int nw = pmhd->w0.extent_int(1), nu = pmhd->nmhd + pmhd->nscalars;
  const int nflag = pmhd->u0.extent_int(1) - nu;
  auto mb = std::make_pair(0, nmb);
  auto all = Kokkos::ALL;
  int n = ns;
  Kokkos::deep_copy(Kokkos::subview(dst, all, std::make_pair(n, n + nw), all, all, all),
                    Kokkos::subview(pmhd->w0, mb, all, all, all, all));
  n += nw;
  if (nflag > 0) {
    Kokkos::deep_copy(Kokkos::subview(dst, all, std::make_pair(n, n + nflag), all, all, all),
                      Kokkos::subview(pmhd->u0, mb, std::make_pair(nu, nu + nflag), all, all,
                                      all));
    n += nflag;
  }
  Kokkos::deep_copy(Kokkos::subview(dst, all, std::make_pair(n, n + 3), all, all, all),
                    Kokkos::subview(pmhd->bcc0, mb, all, all, all, all));
  n += 3;
  Kokkos::deep_copy(Kokkos::subview(dst, all, std::make_pair(n, n + 1), all, all, all),
                    Kokkos::subview(temperature, mb, all, all, all, all));
  n += 1;
  if (eos.de_persist > 1) {
    auto &stk = eos.de_streak;
    const bool have = stk.extent_int(0) >= nmb && stk.extent_int(1) == dst.extent_int(2) &&
                      stk.extent_int(2) == dst.extent_int(3) &&
                      stk.extent_int(3) == dst.extent_int(4);
    const int nn = n;
    par_for("rst_save_streak", DevExeSpace(), 0, nmb-1, 0, dst.extent_int(2)-1,
            0, dst.extent_int(3)-1, 0, dst.extent_int(4)-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      dst(m, nn, k, j, i) = have ? static_cast<Real>(stk(m, k, j, i)) : 0.0;
    });
    n += 1;
  }
  if (KfRst()) {   // kf_prev (zero before the first stage: kf_have_prev says so)
    Kokkos::deep_copy(Kokkos::subview(dst, all, std::make_pair(n, n + 10), all, all, all),
                      Kokkos::subview(kf_prev, mb, all, all, all, all));
    n += 10;
    // CFC's residual shift u_beta (the moving-background chord's current end): CFC keeps only
    // its multigrid potentials, and a restart has no solve before the first stage (driver.cpp)
    Kokkos::deep_copy(Kokkos::subview(dst, all, std::make_pair(n, n + 3), all, all, all),
                      Kokkos::subview(pmy_pack->pcfc->u_beta, mb, all, all, all, all));
    n += 3;
  }
  if (eos.de_eint) {   // D-int's lagged rho (zero where absent; dint_have says whether it is used)
    auto &rl = dint_rho;
    const bool have = rl.extent_int(0) >= nmb && rl.extent_int(1) == dst.extent_int(2) &&
                      rl.extent_int(2) == dst.extent_int(3) &&
                      rl.extent_int(3) == dst.extent_int(4);
    const int nn = n;
    par_for("rst_save_rholag", DevExeSpace(), 0, nmb-1, 0, dst.extent_int(2)-1,
            0, dst.extent_int(3)-1, 0, dst.extent_int(4)-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      dst(m, nn, k, j, i) = have ? rl(m, k, j, i) : 0.0;
    });
  }
}

template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::LoadRestartState(const DvceArray5D<Real> &src,
                                                          int ns) {
  auto *pmhd = pmy_pack->pmhd;
  const int nmb = pmy_pack->nmb_thispack;
  const int nw = pmhd->w0.extent_int(1), nu = pmhd->nmhd + pmhd->nscalars;
  const int nflag = pmhd->u0.extent_int(1) - nu;
  auto mb = std::make_pair(0, nmb);
  auto all = Kokkos::ALL;
  int n = ns;
  Kokkos::deep_copy(Kokkos::subview(pmhd->w0, mb, all, all, all, all),
                    Kokkos::subview(src, all, std::make_pair(n, n + nw), all, all, all));
  n += nw;
  if (nflag > 0) {
    Kokkos::deep_copy(Kokkos::subview(pmhd->u0, mb, std::make_pair(nu, nu + nflag), all, all,
                                      all),
                      Kokkos::subview(src, all, std::make_pair(n, n + nflag), all, all, all));
    n += nflag;
  }
  Kokkos::deep_copy(Kokkos::subview(pmhd->bcc0, mb, all, all, all, all),
                    Kokkos::subview(src, all, std::make_pair(n, n + 3), all, all, all));
  n += 3;
  Kokkos::deep_copy(Kokkos::subview(temperature, mb, all, all, all, all),
                    Kokkos::subview(src, all, std::make_pair(n, n + 1), all, all, all));
  n += 1;
  if (eos.de_persist > 1) {
    // sized as ComputeShockFlags sizes it (de_shock: w0's extents), so it is kept
    Kokkos::realloc(eos.de_streak, pmhd->w0.extent_int(0), src.extent_int(2),
                    src.extent_int(3), src.extent_int(4));
    auto &stk = eos.de_streak;
    const int nn = n;
    par_for("rst_load_streak", DevExeSpace(), 0, nmb-1, 0, src.extent_int(2)-1,
            0, src.extent_int(3)-1, 0, src.extent_int(4)-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      stk(m, k, j, i) = static_cast<int>(src(m, nn, k, j, i));
    });
    n += 1;
  }
  if (KfRst()) {   // a restart from before R-174 has no group: zero-filled, and kf_have_prev
    Kokkos::deep_copy(Kokkos::subview(kf_prev, mb, all, all, all, all),   // (absent) = false
                      Kokkos::subview(src, all, std::make_pair(n, n + 10), all, all, all));
    n += 10;
    Kokkos::deep_copy(Kokkos::subview(pmy_pack->pcfc->u_beta, mb, all, all, all, all),
                      Kokkos::subview(src, all, std::make_pair(n, n + 3), all, all, all));
    kf_rst_loaded = true;
    kf_bres_stale = kf_pre_rst;   // the first stage's u_beta is no solve (KillingFull store)
    n += 3;
  }
  if (eos.de_eint) {
    Kokkos::realloc(dint_rho, pmhd->w0.extent_int(0), src.extent_int(2), src.extent_int(3),
                    src.extent_int(4));
    auto &rl = dint_rho;
    const int nn = n;
    par_for("rst_load_rholag", DevExeSpace(), 0, nmb-1, 0, src.extent_int(2)-1,
            0, src.extent_int(3)-1, 0, src.extent_int(4)-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      rl(m, k, j, i) = src(m, nn, k, j, i);
    });
    dint_rst_loaded = true;
  }
}

//----------------------------------------------------------------------------------------
//! \fn void DynGRMHDPS::DualEnergyRestartInit()
//! \brief <mhd> dual_energy_restart_init (R-209): the K tracer of a dual-energy run restarted
//! from a dual-energy-off file (same nscalars: the tracer's slot held a passive scalar), from
//! the restored primitives on every cell (ghosts included, as restart_state restores them): Y = DualEnergyY(p/rho^gamma) (as PrimToCons, which also derives
//! the tracer from P and rho), w0's tracer slot = Y and u0's = (densitized D) Y; no other
//! variable changes; then the dual-energy flags from the restored primitives (UpdateShockFlags,
//! as after every C2P). Prints the largest |K(Y)/(p/rho^gamma) - 1| over cells with rho > 0
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::DualEnergyRestartInit() {
  auto *pmhd = pmy_pack->pmhd;
  if (!eos.de_on || eos.de_idx < 0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<mhd> dual_energy_restart_init needs <mhd> dual_energy = true" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  const int iy = pmhd->nmhd + eos.de_idx;
  const Real kmax = eos.de_kmax, gam = eos.de_gamma, yp = eos.de_ypow;
  const bool eint = eos.de_eint;   // D-int: the partner is eps
  auto &w0 = pmhd->w0;
  auto &u0 = pmhd->u0;
  const int nmb = pmy_pack->nmb_thispack;
  par_for("de_restart_init", DevExeSpace(), 0, nmb-1, 0, w0.extent_int(2)-1,
          0, w0.extent_int(3)-1, 0, w0.extent_int(4)-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const Real rho = w0(m, IDN, k, j, i);
    const Real y = !(rho > 0.0) ? 0.0 : (eint ? w0(m, IPR, k, j, i)/((gam - 1.0)*rho) :
        PrimitiveSolverHydro<EOSPolicy, ErrorPolicy>::DualEnergyY(
            w0(m, IPR, k, j, i)/pow(rho, gam), kmax, yp));
    w0(m, iy, k, j, i) = y;
    u0(m, iy, k, j, i) = u0(m, IDN, k, j, i)*y;
  });
  Real err = 0.0;
  Kokkos::parallel_reduce("de_restart_init_chk",
      Kokkos::MDRangePolicy<Kokkos::Rank<4>>(DevExeSpace(), {0, 0, 0, 0},
          {nmb, w0.extent_int(2), w0.extent_int(3), w0.extent_int(4)}),
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, Real &e) {
    const Real rho = w0(m, IDN, k, j, i);
    if (!(rho > 0.0)) return;
    const Real kk = w0(m, IPR, k, j, i)/pow(rho, gam);
    if (!(kk > 0.0) || kk > kmax) return;   // outside the tracer's range [0, kmax]: clipped
    const Real kt = PrimitiveSolverHydro<EOSPolicy, ErrorPolicy>::DualEnergyK(
        w0(m, iy, k, j, i), kmax, yp);
    e = fmax(e, fabs(kt/kk - 1.0));
  }, Kokkos::Max<Real>(err));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &err, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  // the owner's shock flags from the restored primitives (as after a C2P): a DE-off file has
  // no dyngr.flag, and the restored path runs no C2P before the first stage
  eos.UpdateShockFlags();
  if (global_variable::my_rank == 0) {
    std::cout << "DEINIT dual_energy_restart_init: K tracer set from p/rho^gamma on every cell "
              << "(Y = (K/" << kmax << ")^" << yp << "); max |K(Y)/(p/rho^gamma) - 1| = "
              << err << std::endl;
  }
}

//----------------------------------------------------------------------------------------
//! \fn void DynGRMHDPS::LagrangianTagInit(ParameterInput *pin)
//! \brief c194 (R-227 (iii)) <mhd> lagrangian_tags = N with <mhd> lagrangian_tag_rho =
//! "lo0:hi0,lo1:hi1,...": on a restart from a file without the tags (rst_nscal_extra = N),
//! tag n = 1 where lo_n <= rho < hi_n of the restored primitives, else 0, on every cell
//! (ghosts included, as DualEnergyRestartInit): w0's slot n = tag, u0's = (densitized D) tag.
//! No other variable changes. The tags are then advected like any scalar (the upwind mass
//! flux unless scalar_flux_hll) and never enter a hydro flux or decision (their species
//! limits are unreachable, primitive_solver_hyd.hpp lt_n)
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::LagrangianTagInit(ParameterInput *pin) {
  auto *pmhd = pmy_pack->pmhd;
  const int nt = pmhd->rst_nscal_extra;
  std::vector<Real> lo, hi;
  std::istringstream in(pin->GetString("mhd", "lagrangian_tag_rho"));
  for (std::string t; std::getline(in, t, ',');) {
    const auto c = t.find(':');
    if (c == std::string::npos) continue;
    lo.push_back(std::stod(t.substr(0, c)));
    hi.push_back(std::stod(t.substr(c + 1)));
  }
  if (static_cast<int>(lo.size()) != nt || nt != eos.lt_n) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<mhd> lagrangian_tag_rho needs one lo:hi band per tag (lagrangian_tags = "
              << eos.lt_n << ", restart lacked " << nt << ", bands " << lo.size() << ")"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  auto &w0 = pmhd->w0;
  auto &u0 = pmhd->u0;
  const int nmb = pmy_pack->nmb_thispack, nhyd = pmhd->nmhd;
  for (int n = 0; n < nt; ++n) {
    const Real l = lo[n], h = hi[n];
    const int iy = nhyd + n;
    par_for("lagrangian_tag_init", DevExeSpace(), 0, nmb-1, 0, w0.extent_int(2)-1,
            0, w0.extent_int(3)-1, 0, w0.extent_int(4)-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      const Real rho = w0(m, IDN, k, j, i);
      const Real y = (rho >= l && rho < h) ? 1.0 : 0.0;
      w0(m, iy, k, j, i) = y;
      u0(m, iy, k, j, i) = u0(m, IDN, k, j, i)*y;
    });
    if (global_variable::my_rank == 0) {
      std::cout << "LTAG lagrangian_tag_init: tag " << n << " = 1 where " << l
                << " <= rho < " << h << " (restored primitives, every cell)" << std::endl;
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void DynGRMHDPS::ZoneUnmaskPost()
//! \brief <mhd> atmosphere_zone_unmask: zone state for cells the post-C2P mask rebuild
//! un-excised (see PrimitiveSolverHydro::ZoneUnmaskPost)
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ZoneUnmaskPost() {
  const bool mc = (pmclose != nullptr) && eos.zone_unmask;
  if (mc) pmclose->MarkBefore();
  eos.ZoneUnmaskPost(pmy_pack->pmhd->u0, pmy_pack->pmhd->bcc0, pmy_pack->pmhd->w0,
                     temperature, pmy_pack->pmesh->time, pmy_pack->pmesh->ncycle);
  if (mc) pmclose->MarkAfter(mclose::iUnmask);   // MCLOSE item 4, the F1 unmask
}

//----------------------------------------------------------------------------------------
//! \fn void DynGRMHDPS::RefreshExcisionMasks()
//! \brief <coord> excision_mask_refresh: rebuild the lapse-scheme masks from the current
//! lapse before every C2P (see coordinates.cpp).
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::RefreshExcisionMasks() {
  auto &cd = pmy_pack->pcoord->coord_data;
  if (cd.bh_excise && cd.excision_mask_refresh &&
      cd.excision_scheme == ExcisionScheme::lapse) {
    SetExcisionGeometry();
    pmy_pack->pcoord->UpdateExcisionMasks();
  }
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus DynGRMHD::ADMMatterSource_(Driver *pdrive, int stage) {
//  \brief
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::AddCoordTerms(const DvceArray5D<Real> &prim,
    const DvceArray5D<Real> &bcc,
    const Real dt, DvceArray5D<Real> &rhs, int nghost) {
  if (metric_terms != MetricTerms::cell) {   // dyn_grmhd_metric.cpp
    switch (nghost) {
      case 2: AddCoordTermsFM<2>(prim, bcc, dt, rhs);
              break;
      case 3: AddCoordTermsFM<3>(prim, bcc, dt, rhs);
              break;
      case 4: AddCoordTermsFM<4>(prim, bcc, dt, rhs);
              break;
    }
  } else {
    switch (nghost) {
      case 2: AddCoordTermsEOS<2>(prim, bcc, dt, rhs);
              break;
      case 3: AddCoordTermsEOS<3>(prim, bcc, dt, rhs);
              break;
      case 4: AddCoordTermsEOS<4>(prim, bcc, dt, rhs);
              break;
    }
  }
  // <mhd> tau_budget_every (R-184; dyn_grmhd_taubudget.cpp): diagnostic kernels around the source
  const bool tb = !fixed_evolution && TauBudgetOn();
  if (tb) {
    switch (nghost) {
      case 2: TauBudgetPre<2>(prim, bcc, rhs);
              break;
      case 3: TauBudgetPre<3>(prim, bcc, rhs);
              break;
      case 4: TauBudgetPre<4>(prim, bcc, rhs);
              break;
    }
  }
  if ((tau_source_k != TauSourceK::xcfc || trace_diag) && !fixed_evolution) {
    switch (nghost) {   // dyn_grmhd_killing.cpp (R-194; R-197 trace_diag)
      case 2: AddTauSourceK<2>(prim, bcc, dt, rhs);
              break;
      case 3: AddTauSourceK<3>(prim, bcc, dt, rhs);
              break;
      case 4: AddTauSourceK<4>(prim, bcc, dt, rhs);
              break;
    }
  }
  if ((energy_variable != EnergyVariable::valencia || kill_diag) && !fixed_evolution) {
    switch (nghost) {   // dyn_grmhd_killing.cpp
      case 2: AddKillingTerms<2>(prim, bcc, dt, rhs);
              break;
      case 3: AddKillingTerms<3>(prim, bcc, dt, rhs);
              break;
      case 4: AddKillingTerms<4>(prim, bcc, dt, rhs);
              break;
    }
  }
  if (eos.de_on && eos.de_eint && !fixed_evolution) AddDIntSource(prim, dt, rhs);
  if (tb) TauBudgetPost(prim, dt, rhs);
}

//----------------------------------------------------------------------------------------
//! \fn void DynGRMHDPS::AddDIntSource
//! \brief D-int (<mhd> dual_energy_variable = eint; R-223 addendum, R-225 item 2): the pdV source of
//! the internal-energy partner E = sqrt(gamma) W rho eps = D eps (the tracer slot), whose flux is
//! the mass flux times the upwind eps (dual_energy_flux = mass). The first law of an ideal fluid,
//!   d_t E + d_i(E V^i) = -P [d_t(sqrt(gamma) W) + d_i(sqrt(gamma) W V^i)],   V^i = alpha v^i - beta^i,
//! with sqrt(gamma) W = D/rho (D densitized, from the stage's primitives) in the continuity-update form:
//!   d_t(D/rho) = (d_t D)/rho - D d_t rho/rho^2, d_t D = -d_i F_D (the stage's own mass fluxes: no
//!   time difference), and the i-term from the mass-flux face velocities (Jiang et al. 2026):
//!   (sqrt(gamma) W V^i)_face = F_D^i/rho_up (rho of the upwind cell of F_D^i), so
//!   [ ] = sum_a [ D_a(F_D/rho_up) - (1/rho) D_a F_D ] - (D/rho^2) d_t rho,
//! D_a the face difference over dx_a. THE ONE TIME DIFFERENCE: d_t rho = (rho_s - rho_lag)/(t_s - t_lag),
//! rho_s this stage's primitive rho (the previous C2P) at the stage time t_s (SetSourceStage), rho_lag
//! and t_lag those of the previous source call (SSP-RK3: t_s - t_lag = +dt/2 at a step's first stage,
//! +dt, -dt/2). It is zero (not formed) at a fresh start and after a regrid (the MeshBlock key
//! changed); a restart carries rho_lag (dyngr.rholag) and t_lag (<mhd> dint_tlag). Interior cells.
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::AddDIntSource(const DvceArray5D<Real> &prim,
    const Real dt, DvceArray5D<Real> &rhs) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb = pmy_pack->nmb_thispack;
  const bool multi_d = pmy_pack->pmesh->multi_d, three_d = pmy_pack->pmesh->three_d;
  auto *pmr = pmy_pack->pmesh->pmr;
  const int key[3] = {(pmr != nullptr) ? pmr->nmb_created : 0,
                      (pmr != nullptr) ? pmr->nmb_deleted : 0, nmb};
  if (dint_rst_loaded) {   // rho_lag came with the restart, in this pack's MeshBlock order
    for (int q = 0; q < 3; ++q) dint_key[q] = key[q];
    dint_rst_loaded = false;
  }
  const int n3 = prim.extent_int(2), n2 = prim.extent_int(3), n1 = prim.extent_int(4);
  const bool fit = dint_rho.extent_int(0) >= nmb && dint_rho.extent_int(1) == n3 &&
                   dint_rho.extent_int(2) == n2 && dint_rho.extent_int(3) == n1;
  const bool same = key[0] == dint_key[0] && key[1] == dint_key[1] && key[2] == dint_key[2];
  const Real dtl = dint_tsrc - dint_tlag;
  const bool tdo = dint_have && fit && same && dtl != 0.0;
  const Real idtl = tdo ? 1.0/dtl : 0.0;
  if (!fit) Kokkos::realloc(dint_rho, std::max(nmb, pmy_pack->pmesh->nmb_maxperrank), n3, n2, n1);
  auto &rl = dint_rho;
  auto &adm = pmy_pack->padm->adm;
  auto &size = pmy_pack->pmb->mb_size;
  auto &f1 = pmy_pack->pmhd->uflx.x1f;
  auto &f2 = pmy_pack->pmhd->uflx.x2f;
  auto &f3 = pmy_pack->pmhd->uflx.x3f;
  const int iy = pmy_pack->pmhd->nmhd + eos.de_idx;
  par_for("dint_src", DevExeSpace(), 0, nmb-1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const Real rho = prim(m, IDN, k, j, i);
    if (!(rho > 0.0)) return;
    const Real gxx = adm.g_dd(m, 0, 0, k, j, i), gxy = adm.g_dd(m, 0, 1, k, j, i);
    const Real gxz = adm.g_dd(m, 0, 2, k, j, i), gyy = adm.g_dd(m, 1, 1, k, j, i);
    const Real gyz = adm.g_dd(m, 1, 2, k, j, i), gzz = adm.g_dd(m, 2, 2, k, j, i);
    const Real ux = prim(m, IVX, k, j, i), uy = prim(m, IVY, k, j, i);
    const Real uz = prim(m, IVZ, k, j, i);
    const Real usq = gxx*ux*ux + gyy*uy*uy + gzz*uz*uz +
                     2.0*(gxy*ux*uy + gxz*ux*uz + gyz*uy*uz);
    const Real D = sqrt(adm::SpatialDet(gxx, gxy, gxz, gyy, gyz, gzz))*sqrt(1.0 + usq)*rho;
    // sum_a [D_a(F_D/rho_up) - (1/rho) D_a F_D]
    auto up = [](Real F, Real rm, Real rp) { return F/((F > 0.0) ? rm : rp); };
    Real fd = (f1(m, IDN, k, j, i+1) - f1(m, IDN, k, j, i))/size.d_view(m).dx1;
    Real gd = (up(f1(m, IDN, k, j, i+1), rho, prim(m, IDN, k, j, i+1)) -
               up(f1(m, IDN, k, j, i), prim(m, IDN, k, j, i-1), rho))/size.d_view(m).dx1;
    if (multi_d) {
      fd += (f2(m, IDN, k, j+1, i) - f2(m, IDN, k, j, i))/size.d_view(m).dx2;
      gd += (up(f2(m, IDN, k, j+1, i), rho, prim(m, IDN, k, j+1, i)) -
             up(f2(m, IDN, k, j, i), prim(m, IDN, k, j-1, i), rho))/size.d_view(m).dx2;
    }
    if (three_d) {
      fd += (f3(m, IDN, k+1, j, i) - f3(m, IDN, k, j, i))/size.d_view(m).dx3;
      gd += (up(f3(m, IDN, k+1, j, i), rho, prim(m, IDN, k+1, j, i)) -
             up(f3(m, IDN, k, j, i), prim(m, IDN, k-1, j, i), rho))/size.d_view(m).dx3;
    }
    const Real drdt = tdo ? (rho - rl(m, k, j, i))*idtl : 0.0;
    const Real br = gd - fd/rho - D*drdt/(rho*rho);
    rhs(m, iy, k, j, i) -= dt*prim(m, IPR, k, j, i)*br;
  });
  // this call's rho and time become the lag (after the kernel above has read the old ones)
  par_for("dint_lag", DevExeSpace(), 0, nmb-1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    rl(m, k, j, i) = prim(m, IDN, k, j, i);
  });
  dint_tlag = dint_tsrc;
  dint_have = true;
  for (int q = 0; q < 3; ++q) dint_key[q] = key[q];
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
    // the final stage's rebuild is the between-cycles point: the next cycle's r_f is set
    // here and held through all its stages (the per-C2P refresh reuses it)
    UpdateExcisionRadius(pdrive);
    ZoneUnmaskPre();
    SetExcisionGeometry();
    pmy_pack->pcoord->UpdateExcisionMasks();
    ZoneUnmaskPost();
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void DynGRMHD::SetExcisionGeometry()
//! \brief hand the time-dependent excision radius and the hole's position (padm->bc_center,
//! the zone's centre) to Coordinates before a lapse-mask rebuild. No-op unless
//! <coord> excision_radius_dynamic.
void DynGRMHD::SetExcisionGeometry() {
  auto &cd = pmy_pack->pcoord->coord_data;
  cd.excision_dynamic = exc_dyn;
  cd.excision_rf = exc_dyn ? exc_rf : 0.0;
  cd.exc_cx = pmy_pack->padm->bc_center[0];
  cd.exc_cy = pmy_pack->padm->bc_center[1];
  cd.exc_cz = pmy_pack->padm->bc_center[2];
}

//----------------------------------------------------------------------------------------
//! \fn void DynGRMHD::UpdateExcisionRadius(Driver *pdrive)
//! \brief the R-106 rule for the next cycle's r_f (research TIME_DEP_EXCISION_DESIGN.md
//! sec. 2, 6): d_min = distance from the hole to the nearest interior cell with
//! rho > exc_rho_thr (a global min, order-independent), dx = the cell size of the block
//! holding the hole (the finest level there), r_target = min(rmax, d_min - margin dx -
//! vin dt) (>= 0); grow by at most dx per cycle, shrink at once. Aborts if dense gas lies
//! within r_f + 2 dx (cannot happen with margin >= 2; a safety check). Books the rest mass
//! the C2P removed in cells excised only by r < r_f, and prints one EXCDYN line per cycle.
void DynGRMHD::UpdateExcisionRadius(Driver *pdrive) {
  if (!exc_dyn) return;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmb = pmy_pack->nmb_thispack;
  auto &size = pmy_pack->pmb->mb_size;
  auto &w0 = pmy_pack->pmhd->w0;
  const Real cx = pmy_pack->padm->bc_center[0], cy = pmy_pack->padm->bc_center[1];
  const Real cz = pmy_pack->padm->bc_center[2];
  const Real thr = exc_rho_thr;
  const int nkji = nx3*nx2*nx1, nji = nx2*nx1;
  Real d2 = std::numeric_limits<Real>::max();
  Kokkos::parallel_reduce("exc_dmin", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
  KOKKOS_LAMBDA(const int idx, Real &dmin2) {
    const int m = idx/nkji;
    const int k = (idx - m*nkji)/nji + ks;
    const int j = (idx - m*nkji - (k - ks)*nji)/nx1 + js;
    const int i = idx - m*nkji - (k - ks)*nji - (j - js)*nx1 + is;
    if (!(w0(m, IDN, k, j, i) > thr)) return;
    const Real x = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max) - cx;
    const Real y = CellCenterX(j-js, nx2, size.d_view(m).x2min, size.d_view(m).x2max) - cy;
    const Real z = CellCenterX(k-ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max) - cz;
    const Real r2 = x*x + y*y + z*z;
    if (r2 < dmin2) dmin2 = r2;
  }, Kokkos::Min<Real>(d2));
  Real dxh = std::numeric_limits<Real>::max();
  for (int m = 0; m < nmb; ++m) {
    auto &b = size.h_view(m);
    if (cx >= b.x1min && cx < b.x1max && cy >= b.x2min && cy < b.x2max &&
        cz >= b.x3min && cz < b.x3max) {
      dxh = std::min(dxh, b.dx1);
    }
  }
  Real absorbed = DrainAbsorbedAtRf();
#if MPI_PARALLEL_ENABLED
  Real mn[2] = {d2, dxh}, mx[2];
  MPI_Allreduce(mn, mx, 2, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
  d2 = mx[0]; dxh = mx[1];
  MPI_Allreduce(MPI_IN_PLACE, &absorbed, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  exc_abs_total += absorbed;
  const Real dmin = std::sqrt(d2);
  if (!(dxh < std::numeric_limits<Real>::max())) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "excision_radius_dynamic: no MeshBlock contains the hole position" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  Real target = std::min(exc_rmax, dmin - exc_margin*dxh - exc_vin*pmy_pack->pmesh->dt);
  if (!(target > 0.0)) target = 0.0;
  const Real old = exc_rf;
  bool shrink = false, grow = false;
  if (target < old) {
    exc_rf = target; shrink = true; ++exc_nshrink;
  } else {
    exc_rf = std::min(target, old + dxh);
    if (exc_rf > old) { grow = true; ++exc_ngrow; }
  }
  if (exc_rf > 0.0 && dmin < exc_rf + 2.0*dxh) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "excision_radius_dynamic guard: gas with rho > " << thr << " at r = " << dmin
              << " within r_f + 2 dx = " << exc_rf + 2.0*dxh << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (global_variable::my_rank == 0) {
    std::cout << std::setprecision(10) << "EXCDYN cycle=" << pmy_pack->pmesh->ncycle
              << " time=" << pmy_pack->pmesh->time + pmy_pack->pmesh->dt << " r_f=" << exc_rf
              << " r_f_old=" << old << " d_min=" << dmin << " dx=" << dxh << " margin="
              << dmin - exc_rf << " absorbed=" << absorbed << " absorbed_total="
              << exc_abs_total << " shrink=" << shrink << " grow=" << grow << " nshrink="
              << exc_nshrink << " ngrow=" << exc_ngrow << std::endl;
  }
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

  const bool ddon_ = eos.de_diag_on;
  auto &dd_ = de_diag;
  // stage fluxes (densitized; already applied to rhs by MHD::Update before this task)
  auto &fx1_ = pmy_pack->pmhd->uflx.x1f;
  auto &fx2_ = pmy_pack->pmhd->uflx.x2f;
  auto &fx3_ = pmy_pack->pmhd->uflx.x3f;
  const bool md_ = pmy_pack->pmesh->multi_d, d3_ = pmy_pack->pmesh->three_d;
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
    if (ddon_) {
      Real src_ks = 0.0, src_da = 0.0;
      for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
          src_ks += alpha*adm.vK_dd(m, a, b, k, j, i)*S_uu[a][b];
          src_da -= g3u[imap[a][b]] * S_d[a]*dalpha_d[b];
        }
      }
      dd_(m, 6, k, j, i) = src_ks;
      dd_(m, 7, k, j, i) = src_da;
      // internal-energy budget: W (dE - v^a dS_a) - dD (E = tau + D) for the flux
      // divergence and for the sources (D has none); E - v.S = rho (1 + eps) exactly
      Real srcS[3];
      for (int a = 0; a < 3; a++) {
        srcS[a] = -E*dalpha_d[a];
        for (int b = 0; b < 3; b++) {
          srcS[a] += S_d[b]*dbeta_du[a][b];
          for (int c = 0; c < 3; c++) {
            srcS[a] += 0.5*alpha*S_uu[b][c]*dg_ddd[a][b][c];
          }
        }
      }
      auto divf = [&](int n) {
        Real d = (fx1_(m, n, k, j, i+1) - fx1_(m, n, k, j, i))/size.d_view(m).dx1;
        if (md_) d += (fx2_(m, n, k, j+1, i) - fx2_(m, n, k, j, i))/size.d_view(m).dx2;
        if (d3_) d += (fx3_(m, n, k+1, j, i) - fx3_(m, n, k, j, i))/size.d_view(m).dx3;
        return d/vol;
      };
      Real dD = -divf(IDN), dE = -divf(IEN) + dD;
      Real vdS_f = 0.0, vdS_s = 0.0;
      for (int a = 0; a < 3; a++) {
        Real va = prim_pt[PVX + a]/W;
        vdS_f -= va*divf(IM1 + a);
        vdS_s += va*srcS[a];
      }
      Real rho_ = prim(m, IDN, k, j, i);
      Real e_int = W*fmax(H - rho_ - prim_pt[PPR], 1.0e-300);
      dd_(m, 8, k, j, i) = (W*(dE - vdS_f) - dD)/e_int;
      dd_(m, 9, k, j, i) = W*(src_ks + src_da - vdS_s)/e_int;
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
