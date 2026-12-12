//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dyngr_tov.cpp
//  \brief Problem generator for TOV star. Only works when ADM is enabled.

#include <math.h>     // abs(), cos(), exp(), log(), NAN, pow(), sin(), sqrt()

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "z4c/z4c.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "cfc/cfc.hpp"
#include "cfc/cfc_puncture.hpp"
#include "cfc/kerr_torus.hpp"
#include "utils/tov/tov.hpp"
#include "utils/tov/tov_polytrope.hpp"
#include "utils/tov/tov_tabulated.hpp"
#include "utils/tov/tov_piecewise_poly.hpp"

#include <Kokkos_Random.hpp>

// Prototypes for vector potential
template<class TOVEOS>
KOKKOS_INLINE_FUNCTION
static Real A1(const tov::TOVStar& tov_, const TOVEOS& eos, bool isotropic, Real pcut,
               Real magindex, Real x1, Real x2, Real x3);
template<class TOVEOS>
KOKKOS_INLINE_FUNCTION
static Real A2(const tov::TOVStar& tov_, const TOVEOS& eos, bool isotropic, Real pcut,
               Real magindex, Real x1, Real x2, Real x3);

// Prototypes for user-defined BCs and history
void TOVHistory(HistoryData *pdata, Mesh *pm);

// Prototype for the optional tracked-refinement criterion (<problem>
// amr_condition = tde_track). See TDERefineTracker's own comment below.
void TDERefineTracker(MeshBlockPack *pmbp);

namespace {
// R-255 item 6 (C-217): first-return history columns, all optional (absent = no column, the
// hst format unchanged). About the hole x_BH (CFC BHPosition), with the BH-frame coordinate
// velocity V^i = alpha u^i/W - (beta^i - xidot^i):
//   <problem> hist_flux_r1, hist_flux_r2 (> 0): the inward rest-mass flux through the sphere
//     r = R, as the shell average -(1/dR) sum(D V.n dV) over R - dR/2 <= r < R + dR/2,
//     D = u0(IDN) (= sqrt(gamma) rho W), dR = <problem> hist_flux_dr (default 2);
//   <problem> hist_mass_r (> 0): sum(D dV) over r < R.
// Diagnostics only (a reduction into the history columns): the solution is unchanged.
struct HistFluxParams {
  Real r[2] = {0.0, 0.0};
  Real rm = 0.0, dr = 2.0;
  int ncol = 0;
};
HistFluxParams hist_flux;
}  // namespace

namespace {
// Parameters for TDERefineTracker (<problem> amr_condition = tde_track).
struct TDERefineParams {
  Real rad_bh;      // refinement radius around the (fixed) puncture at the origin
  Real rho_frac;    // relative-density cut (rho > rho_frac*rho_max) for the debris
  Real rad_bh_fine; // inner, higher-level radius around the puncture (0 disables)
  int  lev_bh;      // target level within rad_bh
  int  lev_debris;  // target level for cells above the rho_frac*rho_max cut
  int  lev_bh_fine; // target level within rad_bh_fine (must exceed lev_bh)
  Real buffer;      // debris buffer: also refine blocks within this distance of a block
                    // above the cut (0 = off, the block's own maximum only)
  Real deref_frac;  // hysteresis: a debris-level block derefines only once nothing
                    // within buffer exceeds deref_frac*rho_max (= rho_frac: off)
  // <problem> amr_pin_level / amr_pin_box (R-145 item 2, default off): every block that
  // overlaps the grid-fixed box |x_i| < amr_pin_box wants at least amr_pin_level, so a
  // resolution floor (dx 1 over the old +-64 box in the +-128 mesh) is never derefined.
  int  pin_level = -1;
  Real pin_box = 0.0;
  // <problem> amr_level_debris_fine (R-236 item 2, variant A; default -1 = off): a second,
  // star-only debris level above lev_debris for blocks above a second, higher cut
  // rho > amr_density_frac_fine*rho_max (default = amr_density_frac), with its own buffer
  // (amr_buffer_fine, default amr_buffer) and hysteresis (amr_deref_frac_fine, default
  // amr_density_frac_fine*amr_deref_frac/amr_density_frac). With the fine cut equal to the
  // first one, the target level is max(lev_debris, lev_debris_fine): today's refinement
  // with amr_level_debris = lev_debris_fine.
  int  lev_debris_fine = -1;
  Real rho_frac_fine = 0.0;
  Real deref_frac_fine = 0.0;
  Real buffer_fine = 0.0;
  // <problem> amr_debris_bh_cap (K-023, default 0 = off, read only when present): blocks
  // within this distance of the hole take the debris levels (amr_level_debris and
  // amr_level_debris_fine, refinement and hysteresis) at most up to amr_level_bh. The
  // 1/32 A32 smokes give NaN in the Kerr re-solve with h = 1/32 at the puncture (K-023a).
  Real bh_cap = 0.0;
};
TDERefineParams tde_ref;
} // namespace

// <problem> amr_condition = tde_debris (research R-050): absolute-anchored debris
// criterion; see the header. Shares tde_ref's BH-box parameters.
void TDERefineDebris(MeshBlockPack *pmbp);
void TDEDebrisSaveResidence(Mesh *pm, ParameterInput *pin);
void TDEDebrisStageResidence(ParameterInput *pin, bool restart);
#include "tde_debris_refine.hpp"
#include "tde_reductions.hpp"

namespace {
struct TOVParams {
  tov::TOVStar my_tov;
  bool isotropic;
  bool minkowski;
  // Star-center offset (<problem> star_center_x1/2/3, default 0.0 -- every existing
  // fixture is unaffected). Lets the star sit away from the coordinate origin, which
  // the (separate, always-at-x=0) CFC BH puncture background does not move with.
  Real x0, y0, z0;

  TOVParams(tov::TOVStar& tov_star, bool isotropic_, bool minkowski_,
            Real x0_, Real y0_, Real z0_) :
      my_tov(std::move(tov_star)) {
    isotropic = isotropic_;
    minkowski = minkowski_;
    x0 = x0_; y0 = y0_; z0 = z0_;
  }
};

TOVParams *ptov_params;
} // namespace

void SetADMVariablesToTOV(MeshBlockPack *pmbp);
void FinalizeTOV(ParameterInput *pin, Mesh *pm);

template<class TOVEOS>
void SolveTOV(ParameterInput *pin, Mesh* pmy_mesh_) {
  bool isotropic = pin->GetOrAddBoolean("problem", "isotropic", false);
  bool minkowski = pin->GetOrAddBoolean("problem", "minkowski", false);
  Real x0 = pin->GetOrAddReal("problem", "star_center_x1", 0.0);
  Real y0 = pin->GetOrAddReal("problem", "star_center_x2", 0.0);
  Real z0 = pin->GetOrAddReal("problem", "star_center_x3", 0.0);

  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;

  // If the metric is adaptive or dynamical ADM is enabled, we need to regenerate the
  // TOV solution, since it is not stored in the restart file.
  if (pmbp->padm->is_dynamic || pmy_mesh_->adaptive) {
    TOVEOS eos{pin};
    auto my_tov = tov::TOVStar::ConstructTOV(pin, eos, false);
    ptov_params = new TOVParams(my_tov, isotropic, minkowski, x0, y0, z0);
  }
}

template<class TOVEOS>
void SetupTOV(ParameterInput *pin, Mesh* pmy_mesh_) {
  Real v_pert = pin->GetOrAddReal("problem", "v_pert", 0.0);
  Real p_pert = pin->GetOrAddReal("problem", "p_pert", 0.0);
  bool isotropic = pin->GetOrAddBoolean("problem", "isotropic", false);
  Real x0 = pin->GetOrAddReal("problem", "star_center_x1", 0.0);
  Real y0 = pin->GetOrAddReal("problem", "star_center_x2", 0.0);
  Real z0 = pin->GetOrAddReal("problem", "star_center_x3", 0.0);

  // Uniform bulk (center-of-mass) boost of the whole star, for elliptic-orbit
  // setups -- see scripts/tde_elliptical_orbit_ic.py. Distinct from v_pert above
  // (a zero-net-momentum radial pulsation). Default 0.0: has_boost=false skips
  // the Lorentz-factor multiply, keeping every non-boosted fixture bit-for-bit
  // unchanged.
  Real star_vel_x1 = pin->GetOrAddReal("problem", "star_vel_x1", 0.0);
  Real star_vel_x2 = pin->GetOrAddReal("problem", "star_vel_x2", 0.0);
  Real star_vel_x3 = pin->GetOrAddReal("problem", "star_vel_x3", 0.0);
  bool has_boost = (star_vel_x1 != 0.0) || (star_vel_x2 != 0.0) || (star_vel_x3 != 0.0);
  if (has_boost && !isotropic) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "star_vel_x1/2/3 (bulk boost) requires <problem>/isotropic=true "
              << "(CFC's own gauge); the non-isotropic branch's metric assembly is not "
              << "shifted to star_center and was never validated for this feature."
              << std::endl;
    exit(EXIT_FAILURE);
  }

  bool minkowski = pin->GetOrAddBoolean("problem", "minkowski", false);

  // Equilibrium placement of a moving star and/or one inside the CFC puncture
  // background (DEVELOPMENT.md item 69; research R-027/R-028 B). The old placement
  // put the rest-frame TOV profile rho_TOV(|x - x0|) on the grid and set
  // u^i = W v^i with the star's own psi4 only, so after the CFC solve the rest mass
  // was W * psi_bg^6 * M_TOV (measured 1.0314 for the isolated boosted star, 1.141
  // for the parabolic TDE decks) and u^i was ~0.2% low.
  //   boost_contract (default true): Lorentz-contract the profile along v,
  //     rho(x) = rho_TOV(r~), r~^2 = |dx_perp|^2 + W0^2 |dx_par|^2;
  //   bg_conformal_rescale (default true): the puncture background is ~uniform
  //     psi_bg^4 delta_ij over the star, so evaluate the TOV at proper radius
  //     psi_bg(x0)^2 r~ and include psi_bg^4 in W.
  // Rest mass is then M_TOV to O(compactness). Both false reproduces the old
  // placement bit for bit; with no boost and no puncture both are no-ops.
  bool boost_contract = pin->GetOrAddBoolean("problem", "boost_contract", true);
  bool bg_rescale = pin->GetOrAddBoolean("problem", "bg_conformal_rescale", true);
  Real psi_bg = 1.0;
  // read-only: never create a <cfc> block in a deck that has none
  if (pin->DoesParameterExist("cfc", "puncture_enabled") &&
      pin->GetBoolean("cfc", "puncture_enabled")) {
    Real m_bh = pin->DoesParameterExist("cfc", "puncture_mass") ?
                pin->GetReal("cfc", "puncture_mass") : 1.0;
    // distance from the puncture at t = 0 (x_BH(0) = <cfc> puncture_x* when it moves on
    // the grid, Phase 2; the origin otherwise)
    Real xb[3] = {0.0, 0.0, 0.0};
    if (pin->DoesParameterExist("cfc", "puncture_moving") &&
        pin->GetBoolean("cfc", "puncture_moving")) {
      for (int a = 0; a < 3; ++a) {
        std::string key = "puncture_x" + std::to_string(a + 1);
        if (pin->DoesParameterExist("cfc", key)) { xb[a] = pin->GetReal("cfc", key); }
      }
    }
    Real r0 = sqrt(SQR(x0 - xb[0]) + SQR(y0 - xb[1]) + SQR(z0 - xb[2]));
    if (r0 > 0.0) { psi_bg = sqrt(m_bh*cfc::TrumpetIsoToAreal(r0/m_bh)/r0); }
  }
  // <problem> star_vel_mode (RK-034/K-012): eulerian (default; star_vel = the Eulerian
  // v^i, the boost below as before) or coordinate: star_vel = the star's BH-frame
  // coordinate velocity V^i = alpha v^i - beta_BH^i, held on the boost-gate cells
  // through CFC::InitializeMetric (cfc.cpp CoordVelUpdate). Read-only: a deck without
  // the key is untouched and nothing below runs.
  bool coordvel = false;
  Real cv_V[3] = {star_vel_x1, star_vel_x2, star_vel_x3};
  if (pin->DoesParameterExist("problem", "star_vel_mode")) {
    std::string mode = pin->GetString("problem", "star_vel_mode");
    if (mode == "coordinate") {
      coordvel = true;
    } else if (mode != "eulerian") {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<problem> star_vel_mode must be eulerian or coordinate" << std::endl;
      exit(EXIT_FAILURE);
    }
  }
  if (coordvel) {
    cfc::CFC *pcfc = pmy_mesh_->pmb_pack->pcfc;
    if (pcfc == nullptr || !has_boost || v_pert != 0.0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "<problem> star_vel_mode = coordinate needs a <cfc> block, a nonzero "
                << "star_vel and v_pert = 0" << std::endl;
      exit(EXIT_FAILURE);
    }
    // First guess and the TOV shape's contraction: the background Eulerian velocity at
    // the star's centre, v0 = (V + beta0)/alpha0 (beta0 in the BH frame), normed with
    // psi4_bg below as in the eulerian mode.
    Real xc[3] = {x0, y0, z0}, al0, be0[3], ps0;
    pcfc->BackgroundAtPoint(xc, al0, be0, ps0);
    star_vel_x1 = (cv_V[0] + be0[0])/al0;
    star_vel_x2 = (cv_V[1] + be0[1])/al0;
    star_vel_x3 = (cv_V[2] + be0[2])/al0;
    pcfc->EnableCoordVel(cv_V, pin->GetOrAddReal("problem", "star_vel_tol", 1.0e-12),
                         pin->GetOrAddInteger("problem", "star_vel_iter_max", 50));
    if (global_variable::my_rank == 0) {
      std::cout << std::setprecision(12) << "star_vel_mode = coordinate: V = (" << cv_V[0]
                << ", " << cv_V[1] << ", " << cv_V[2] << "); background at the centre "
                << "alpha0 = " << al0 << ", beta0 = (" << be0[0] << ", " << be0[1] << ", "
                << be0[2] << "), psi0 = " << ps0 << "; first-guess Eulerian v0 = ("
                << star_vel_x1 << ", " << star_vel_x2 << ", " << star_vel_x3 << ")"
                << std::setprecision(6) << std::endl;
    }
  }
  const bool rescale = bg_rescale && (psi_bg != 1.0);
  const bool contract = boost_contract && has_boost;
  const bool new_place = rescale || contract;
  const Real len_scale = rescale ? psi_bg*psi_bg : 1.0;     // coordinate -> proper
  const Real psi4_bg = rescale ? SQR(SQR(psi_bg)) : 1.0;
  Real vmag = sqrt(SQR(star_vel_x1) + SQR(star_vel_x2) + SQR(star_vel_x3));
  Real w0sq_m1 = 0.0;                                        // W0^2 - 1
  Real vh1 = 0.0, vh2 = 0.0, vh3 = 0.0;
  if (contract) {
    Real vsq0 = psi4_bg*vmag*vmag;
    w0sq_m1 = vsq0/(1.0 - vsq0);
    vh1 = star_vel_x1/vmag; vh2 = star_vel_x2/vmag; vh3 = star_vel_x3/vmag;
  }
  if (new_place && global_variable::my_rank == 0) {
    std::cout << "TOV placement: psi_bg(x0) = " << psi_bg << (rescale ? " (rescaled)" : "")
              << ", W0 = " << sqrt(1.0 + w0sq_m1) << (contract ? " (contracted)" : "")
              << std::endl;
  }

  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;

  // Use the TOV solver with the specified EOS.
  TOVEOS eos{pin};
  auto my_tov = tov::TOVStar::ConstructTOV(pin, eos);


  constexpr bool use_ye = tov::UsesYe<TOVEOS>;
  Real ye_atmo = pin->GetOrAddReal("mhd", "s0_atmosphere", 0.5);

  //auto& u0_ = pmbp->pmhd->u0;
  auto& w0_ = pmbp->pmhd->w0;
  int& nvars_ = pmbp->pmhd->nmhd;
  int& nscal_ = pmbp->pmhd->nscalars;

  // Capture variables for kernel
  auto &indcs = pmy_mesh_->mb_indcs;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*ng) : 1;
  int &is = indcs.is;
  int &js = indcs.js;
  int &ks = indcs.ks;
  int &ie = indcs.ie;
  int &je = indcs.je;
  int &ke = indcs.ke;
  int nmb1 = pmbp->nmb_thispack - 1;

  auto &size = pmbp->pmb->mb_size;
  auto &adm = pmbp->padm->adm;
  auto &tov_ = my_tov;
  auto &eos_ = eos;
  Kokkos::Random_XorShift64_Pool<> rand_pool64(pmbp->gids);
  par_for("pgen_tov1", DevExeSpace(), 0, nmb1, 0, (n3-1), 0, (n2-1), 0, (n1-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

    // Calculate the rest-mass density, pressure, and mass for a specific isotropic
    // radial coordinate, relative to the star's own center (x0,y0,z0) -- 0 by default,
    // so this is a no-op for every existing fixture. Only the isotropic branch below
    // (mandatory for CFC) also shifts the metric assembly to match; the non-isotropic
    // (Schwarzschild-gauge) branch's own x1v*x1v-type metric terms are NOT shifted,
    // since CFC never uses that branch and star_center is only meant to be combined
    // with isotropic=true.
    Real r = sqrt(SQR(x1v-x0) + SQR(x2v-y0) + SQR(x3v-z0));
    Real s = sqrt(SQR(x1v-x0) + SQR(x2v-y0));
    Real rho, p, mass, alp, r_schw;
    Real r_iso_t = r;
    Real vr = 0.;
    Real p_pert = 0.;
    Real ye = ye_atmo;
    Real vbx = 0., vby = 0., vbz = 0.;
    auto &use_ye_ = use_ye;
    if (!isotropic) {
      tov_.GetPrimitivesAtPoint(eos_, r, rho, p, mass, alp);
      if (r <= tov_.R_edge) {
        Real x = r/tov_.R_edge;
        vr = 0.5*v_pert*(3.0*x - x*x*x);
        auto rand_gen = rand_pool64.get_state();
        p_pert = 2.0*p_pert*(rand_gen.frand() - 0.5);
        rand_pool64.free_state(rand_gen);
        if constexpr (use_ye) {
          ye = eos_.template GetYeFromRho<tov::LocationTag::Device>(rho);
        }
      }
    } else {
      Real rt = r;   // isotropic radius in the star's (proper-scaled) rest frame
      if (new_place) {
        Real dpar = (x1v-x0)*vh1 + (x2v-y0)*vh2 + (x3v-z0)*vh3;
        rt = len_scale*sqrt(r*r + w0sq_m1*dpar*dpar);
      }
      tov_.GetPrimitivesAtIsoPoint(eos_, rt, rho, p, mass, alp);
      r_schw = tov_.FindSchwarzschildR(rt, mass);
      r_iso_t = rt;
      if (r_schw <= tov_.R_edge) {
        Real x = r_schw/tov_.R_edge;
        vr = 0.5*v_pert*(3.0*x - x*x*x);
        vbx = star_vel_x1; vby = star_vel_x2; vbz = star_vel_x3;
        auto rand_gen = rand_pool64.get_state();
        p_pert = 2.0*p_pert*(rand_gen.frand() - 0.5);
        rand_pool64.free_state(rand_gen);
        if constexpr (use_ye) {
          ye = eos_.template GetYeFromRho<tov::LocationTag::Device>(rho);
        }
      }
    }

    // Set hydrodynamic quantities
    //w0_(m,IDN,k,j,i) = fmax(rho, tov_.dfloor);
    //w0_(m,IPR,k,j,i) = fmax(p*(1. + p_pert), tov_.pfloor);
    w0_(m,IDN,k,j,i) = rho;
    w0_(m,IPR,k,j,i) = p*(1. + p_pert);

    // Bulk boost added to the v_pert radial pulsation before one combined
    // Lorentz-factor conversion. vbx/vby/vbz are nonzero only inside the star
    // (same gate v_pert uses), matching its atmosphere-stays-at-rest behavior.
    Real vx_tot = vr*(x1v-x0)/r + vbx;
    Real vy_tot = vr*(x2v-y0)/r + vby;
    Real vz_tot = vr*(x3v-z0)/r + vbz;
    if (has_boost) {
      // gamma_ij = psi4*delta_ij (CFC gauge); psi4 of the star's own isolated TOV
      // field -- same template as xns_rotstar.cpp's Wv assembly.
      Real fmet_local = 1.;
      if (r_iso_t > 0) { fmet_local = r_schw/r_iso_t; }
      Real psi4_local = fmet_local*fmet_local*psi4_bg;
      Real vsq = psi4_local*(vx_tot*vx_tot + vy_tot*vy_tot + vz_tot*vz_tot);
      vsq = fmin(vsq, 0.9999);
      Real lorentz_w = 1.0/sqrt(1.0 - vsq);
      w0_(m,IVX,k,j,i) = lorentz_w*vx_tot;
      w0_(m,IVY,k,j,i) = lorentz_w*vy_tot;
      w0_(m,IVZ,k,j,i) = lorentz_w*vz_tot;
    } else {
      // Bit-identical to the pre-boost expression: vx_tot == vr*(unit)+0.0.
      w0_(m,IVX,k,j,i) = vx_tot;
      w0_(m,IVY,k,j,i) = vy_tot;
      w0_(m,IVZ,k,j,i) = vz_tot;
    }
    auto &nvars = nvars_;
    auto &nscal = nscal_;
    if (use_ye && nscal >= 1) {
      w0_(m,nvars,k,j,i) = ye;
    }

    // Set ADM variables
    adm.alpha(m,k,j,i) = alp;
    if (minkowski) {
      adm.g_dd(m,0,0,k,j,i) = adm.g_dd(m,1,1,k,j,i) = adm.g_dd(m,2,2,k,j,i) = 1.0;
      adm.g_dd(m,0,1,k,j,i) = adm.g_dd(m,0,2,k,j,i) = adm.g_dd(m,1,2,k,j,i) = 0.0;
      adm.alpha(m,k,j,i) = 1.0;
    } else if (!isotropic) {
      // Auxiliary metric quantities
      Real fmet = 0.0;
      if (r > 0) {
        fmet = (1./(1. - 2*mass/r) - 1.)/(r*r);
      }

      adm.g_dd(m,0,0,k,j,i) = x1v*x1v*fmet + 1.0;
      adm.g_dd(m,0,1,k,j,i) = x1v*x2v*fmet;
      adm.g_dd(m,0,2,k,j,i) = x1v*x3v*fmet;
      adm.g_dd(m,1,1,k,j,i) = x2v*x2v*fmet + 1.0;
      adm.g_dd(m,1,2,k,j,i) = x2v*x3v*fmet;
      adm.g_dd(m,2,2,k,j,i) = x3v*x3v*fmet + 1.0;
      Real det = adm::SpatialDet(
              adm.g_dd(m,0,0,k,j,i), adm.g_dd(m,0,1,k,j,i),
              adm.g_dd(m,0,2,k,j,i), adm.g_dd(m,1,1,k,j,i),
              adm.g_dd(m,1,2,k,j,i), adm.g_dd(m,2,2,k,j,i));
      adm.psi4(m,k,j,i) = pow(det, 1./3.);
    } else {
      Real fmet = 1.;
      if (r_iso_t > 0) {
        fmet = r_schw/r_iso_t;
      }
      Real psi4 = fmet*fmet;

      adm.g_dd(m,0,0,k,j,i) = adm.g_dd(m,1,1,k,j,i) = adm.g_dd(m,2,2,k,j,i) = psi4;
      adm.g_dd(m,0,1,k,j,i) = adm.g_dd(m,0,2,k,j,i) = adm.g_dd(m,1,2,k,j,i) = 0.0;
      adm.psi4(m,k,j,i) = psi4;
    }
    adm.beta_u(m,0,k,j,i) = adm.beta_u(m,1,k,j,i) = adm.beta_u(m,2,k,j,i) = 0.0;
    adm.vK_dd(m,0,0,k,j,i) = adm.vK_dd(m,0,1,k,j,i) = adm.vK_dd(m,0,2,k,j,i) = 0.0;
    adm.vK_dd(m,1,1,k,j,i) = adm.vK_dd(m,1,2,k,j,i) = adm.vK_dd(m,2,2,k,j,i) = 0.0;
  });

  // star_vel_mode = coordinate: mark the boost gate's cells (r_schw <= R_edge of the
  // isotropic branch above, the same rt) for CFC::CoordVelUpdate. Off: not run.
  if (coordvel) {
    auto mask = pmbp->pcfc->cv_mask;
    par_for("pgen_tov_cv_mask", DevExeSpace(), 0, nmb1, 0, (n3-1), 0, (n2-1), 0, (n1-1),
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      Real x1v = CellCenterX(i-is, indcs.nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      Real x2v = CellCenterX(j-js, indcs.nx2, size.d_view(m).x2min, size.d_view(m).x2max);
      Real x3v = CellCenterX(k-ks, indcs.nx3, size.d_view(m).x3min, size.d_view(m).x3max);
      Real r = sqrt(SQR(x1v-x0) + SQR(x2v-y0) + SQR(x3v-z0));
      Real rt = r;
      if (new_place) {
        Real dpar = (x1v-x0)*vh1 + (x2v-y0)*vh2 + (x3v-z0)*vh3;
        rt = len_scale*sqrt(r*r + w0sq_m1*dpar*dpar);
      }
      Real rho, p, mass, alp;
      tov_.GetPrimitivesAtIsoPoint(eos_, rt, rho, p, mass, alp);
      Real r_schw = tov_.FindSchwarzschildR(rt, mass);
      mask(m,k,j,i) = (r_schw <= tov_.R_edge) ? 1.0 : 0.0;
    });
  }

  // parse some parameters
  Real b_norm = pin->GetOrAddReal("problem", "b_norm", 0.0);
  Real pcut = pin->GetOrAddReal("problem", "pcut", 1e-6);
  Real magindex = pin->GetOrAddReal("problem", "magindex", 2);

  // If use_pcut_rel = true, we take pcut to be a percentage of pmax rather than
  // an absolute cutoff
  if (pin->GetOrAddBoolean("problem", "use_pcut_rel", false)) {
    Real pmax = eos_.template GetPFromRho<tov::LocationTag::Host>(tov_.rhoc);
    pcut = pcut * pmax;
  }

  // compute vector potential over all faces
  int ncells1 = indcs.nx1 + 2*(indcs.ng);
  int ncells2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*(indcs.ng)) : 1;
  int ncells3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*(indcs.ng)) : 1;
  int nmb = pmbp->nmb_thispack;
  DvceArray4D<Real> a1, a2, a3;
  Kokkos::realloc(a1, nmb, ncells3, ncells2, ncells1);
  Kokkos::realloc(a2, nmb, ncells3, ncells2, ncells1);
  Kokkos::realloc(a3, nmb, ncells3, ncells2, ncells1);

  auto &nghbr = pmbp->pmb->nghbr;
  auto &mblev = pmbp->pmb->mb_lev;

  par_for("pgen_potential", DevExeSpace(), 0,nmb-1,ks,ke+1,js,je+1,is,ie+1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    int nx1 = indcs.nx1;
    Real x1v = CellCenterX(i-is, nx1, x1min, x1max);
    Real x1f = LeftEdgeX(i-is,nx1,x1min,x1max);

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    int nx2 = indcs.nx2;
    Real x2v = CellCenterX(j-js, nx2, x2min, x2max);
    Real x2f = LeftEdgeX(j-js,nx2,x2min,x2max);

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    int nx3 = indcs.nx3;
    Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);
    Real x3f = LeftEdgeX(k-ks,nx3,x3min,x3max);

    Real x1fp1 = LeftEdgeX(i+1-is, nx1, x1min, x1max);
    Real x2fp1 = LeftEdgeX(j+1-js, nx2, x2min, x2max);
    Real x3fp1 = LeftEdgeX(k+1-ks, nx3, x3min, x3max);
    Real dx1 = size.d_view(m).dx1;
    Real dx2 = size.d_view(m).dx2;
    Real dx3 = size.d_view(m).dx3;

    a1(m,k,j,i) = A1(tov_, eos_, isotropic, pcut, magindex, x1v, x2f, x3f);
    a2(m,k,j,i) = A2(tov_, eos_, isotropic, pcut, magindex, x1f, x2v, x3f);
    a3(m,k,j,i) = 0.0;

    // When neighboring MeshBock is at finer level, compute vector potential as sum of
    // values at fine grid resolution.  This guarantees flux on shared fine/coarse
    // faces is identical.

    // Correct A1 at x2-faces, x3-faces, and x2x3-edges
    if ((nghbr.d_view(m,8 ).lev > mblev.d_view(m) && j==js) ||
        (nghbr.d_view(m,9 ).lev > mblev.d_view(m) && j==js) ||
        (nghbr.d_view(m,10).lev > mblev.d_view(m) && j==js) ||
        (nghbr.d_view(m,11).lev > mblev.d_view(m) && j==js) ||
        (nghbr.d_view(m,12).lev > mblev.d_view(m) && j==je+1) ||
        (nghbr.d_view(m,13).lev > mblev.d_view(m) && j==je+1) ||
        (nghbr.d_view(m,14).lev > mblev.d_view(m) && j==je+1) ||
        (nghbr.d_view(m,15).lev > mblev.d_view(m) && j==je+1) ||
        (nghbr.d_view(m,24).lev > mblev.d_view(m) && k==ks) ||
        (nghbr.d_view(m,25).lev > mblev.d_view(m) && k==ks) ||
        (nghbr.d_view(m,26).lev > mblev.d_view(m) && k==ks) ||
        (nghbr.d_view(m,27).lev > mblev.d_view(m) && k==ks) ||
        (nghbr.d_view(m,28).lev > mblev.d_view(m) && k==ke+1) ||
        (nghbr.d_view(m,29).lev > mblev.d_view(m) && k==ke+1) ||
        (nghbr.d_view(m,30).lev > mblev.d_view(m) && k==ke+1) ||
        (nghbr.d_view(m,31).lev > mblev.d_view(m) && k==ke+1) ||
        (nghbr.d_view(m,40).lev > mblev.d_view(m) && j==js && k==ks) ||
        (nghbr.d_view(m,41).lev > mblev.d_view(m) && j==js && k==ks) ||
        (nghbr.d_view(m,42).lev > mblev.d_view(m) && j==je+1 && k==ks) ||
        (nghbr.d_view(m,43).lev > mblev.d_view(m) && j==je+1 && k==ks) ||
        (nghbr.d_view(m,44).lev > mblev.d_view(m) && j==js && k==ke+1) ||
        (nghbr.d_view(m,45).lev > mblev.d_view(m) && j==js && k==ke+1) ||
        (nghbr.d_view(m,46).lev > mblev.d_view(m) && j==je+1 && k==ke+1) ||
        (nghbr.d_view(m,47).lev > mblev.d_view(m) && j==je+1 && k==ke+1)) {
      Real xl = x1v + 0.25*dx1;
      Real xr = x1v - 0.25*dx1;
      a1(m,k,j,i) = 0.5*(A1(tov_, eos_, isotropic, pcut, magindex, xl,x2f,x3f) +
                         A1(tov_, eos_, isotropic, pcut, magindex, xr,x2f,x3f));
    }

    // Correct A2 at x1-faces, x3-faces, and x1x3-edges
    if ((nghbr.d_view(m,0 ).lev > mblev.d_view(m) && i==is) ||
        (nghbr.d_view(m,1 ).lev > mblev.d_view(m) && i==is) ||
        (nghbr.d_view(m,2 ).lev > mblev.d_view(m) && i==is) ||
        (nghbr.d_view(m,3 ).lev > mblev.d_view(m) && i==is) ||
        (nghbr.d_view(m,4 ).lev > mblev.d_view(m) && i==ie+1) ||
        (nghbr.d_view(m,5 ).lev > mblev.d_view(m) && i==ie+1) ||
        (nghbr.d_view(m,6 ).lev > mblev.d_view(m) && i==ie+1) ||
        (nghbr.d_view(m,7 ).lev > mblev.d_view(m) && i==ie+1) ||
        (nghbr.d_view(m,24).lev > mblev.d_view(m) && k==ks) ||
        (nghbr.d_view(m,25).lev > mblev.d_view(m) && k==ks) ||
        (nghbr.d_view(m,26).lev > mblev.d_view(m) && k==ks) ||
        (nghbr.d_view(m,27).lev > mblev.d_view(m) && k==ks) ||
        (nghbr.d_view(m,28).lev > mblev.d_view(m) && k==ke+1) ||
        (nghbr.d_view(m,29).lev > mblev.d_view(m) && k==ke+1) ||
        (nghbr.d_view(m,30).lev > mblev.d_view(m) && k==ke+1) ||
        (nghbr.d_view(m,31).lev > mblev.d_view(m) && k==ke+1) ||
        (nghbr.d_view(m,32).lev > mblev.d_view(m) && i==is && k==ks) ||
        (nghbr.d_view(m,33).lev > mblev.d_view(m) && i==is && k==ks) ||
        (nghbr.d_view(m,34).lev > mblev.d_view(m) && i==ie+1 && k==ks) ||
        (nghbr.d_view(m,35).lev > mblev.d_view(m) && i==ie+1 && k==ks) ||
        (nghbr.d_view(m,36).lev > mblev.d_view(m) && i==is && k==ke+1) ||
        (nghbr.d_view(m,37).lev > mblev.d_view(m) && i==is && k==ke+1) ||
        (nghbr.d_view(m,38).lev > mblev.d_view(m) && i==ie+1 && k==ke+1) ||
        (nghbr.d_view(m,39).lev > mblev.d_view(m) && i==ie+1 && k==ke+1)) {
      Real xl = x2v + 0.25*dx2;
      Real xr = x2v - 0.25*dx2;
      a2(m,k,j,i) = 0.5*(A2(tov_, eos_, isotropic, pcut, magindex, x1f,xl,x3f) +
                         A2(tov_, eos_, isotropic, pcut, magindex, x1f,xr,x3f));
    }
  });

  auto &b0 = pmbp->pmhd->b0;
  par_for("pgen_Bfc", DevExeSpace(), 0,nmb-1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    // Compute face-centered fields from curl(A).
    Real dx1 = size.d_view(m).dx1;
    Real dx2 = size.d_view(m).dx2;
    Real dx3 = size.d_view(m).dx3;

    b0.x1f(m,k,j,i) = b_norm*((a3(m,k,j+1,i) - a3(m,k,j,i))/dx2 -
                       (a2(m,k+1,j,i) - a2(m,k,j,i))/dx3);
    b0.x2f(m,k,j,i) = b_norm*((a1(m,k+1,j,i) - a1(m,k,j,i))/dx3 -
                       (a3(m,k,j,i+1) - a3(m,k,j,i))/dx1);
    b0.x3f(m,k,j,i) = b_norm*((a2(m,k,j,i+1) - a2(m,k,j,i))/dx1 -
                       (a1(m,k,j+1,i) - a1(m,k,j,i))/dx2);

    // Include extra face-component at edge of block in each direction
    if (i==ie) {
      b0.x1f(m,k,j,i+1) = b_norm*((a3(m,k,j+1,i+1) - a3(m,k,j,i+1))/dx2 -
                           (a2(m,k+1,j,i+1) - a2(m,k,j,i+1))/dx3);
    }
    if (j==je) {
      b0.x2f(m,k,j+1,i) = b_norm*((a1(m,k+1,j+1,i) - a1(m,k,j+1,i))/dx3 -
                           (a3(m,k,j+1,i+1) - a3(m,k,j+1,i))/dx1);
    }
    if (k==ke) {
      b0.x3f(m,k+1,j,i) = b_norm*((a2(m,k+1,j,i+1) - a2(m,k+1,j,i))/dx1 -
                           (a1(m,k+1,j+1,i) - a1(m,k+1,j,i))/dx2);
    }
  });

  // Compute cell-centered fields
  auto &bcc_ = pmbp->pmhd->bcc0;
  par_for("pgen_Bcc", DevExeSpace(), 0,nmb-1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    // cell-centered fields are simple linear average of face-centered fields
    Real& w_bx = bcc_(m,IBX,k,j,i);
    Real& w_by = bcc_(m,IBY,k,j,i);
    Real& w_bz = bcc_(m,IBZ,k,j,i);
    w_bx = 0.5*(b0.x1f(m,k,j,i) + b0.x1f(m,k,j,i+1));
    w_by = 0.5*(b0.x2f(m,k,j,i) + b0.x2f(m,k,j+1,i));
    w_bz = 0.5*(b0.x3f(m,k,j,i) + b0.x3f(m,k+1,j,i));
  });

  // Copy the TOV to another object for storage if needed.
  if (pmbp->padm->is_dynamic || pmy_mesh_->adaptive == true) {
    ptov_params = new TOVParams(my_tov, isotropic, minkowski, x0, y0, z0);
  }
}

//----------------------------------------------------------------------------------------
// <problem> test_flow (R-140 item 1, research PHASE1_SPECS.md S-B B.2/B.3; default none):
// a stationary test flow on the fixed trumpet background (BH frame, the hole at the origin;
// run with <cfc> residual_scale = 0 and accrete_to_puncture = false so the metric is the
// analytic background, unchanged in time), replacing the star:
//   michel      -- Michel accretion (polytrope P = K rho^Gamma, critical radius
//                  test_michel_rc, density test_michel_rhoc there), HSW (Hawley, Smarr &
//                  Wilson 1984) eqs. 68-74 in the areal radius R, transformed to the trumpet
//                  slicing: alpha^2 = 1 - 2M/R + C^2/R^4, gamma_RR = 1/alpha^2,
//                  beta^R = alpha C/R^2, C = 3 sqrt3 M^2/4; u^R (slicing-invariant) =
//                  q - W beta^R/alpha with q = W v^R, W = sqrt(1 + gamma_RR q^2); then
//                  v^r_iso = v^R r/(R alpha) (dR/dr_iso = R alpha/r_iso on the trumpet) and
//                  the code primitive u~^i = W v^r x^i/r.
//   hydrostatic -- a static polytropic atmosphere at grid rest (u^i = 0, so
//                  v^i = beta^i/alpha): h alpha_K = const, alpha_K = sqrt(1 - 2M/R), with
//                  rho -> test_hs_rhoinf at infinity.
// Cells with r_iso >= test_hold_rout (both) or R <= test_hold_Rin (hydrostatic) are HELD:
// the user source (TestFlowHold) resets their conserved state every stage to the initial
// primitives' conserved state in the evolved (background) metric. Inside R < test_R_floor
// (default 2.05 M) the floor at rest is used. On a restart (TestFlowRestart) the held state is
// the restart's u0 in the held cells: the hold is the last write to them in a stage. After a
// regrid (the MeshBlock key changes: R-186 item 2, the Mm decks' post-regrid NaN/page fault was
// TestFlowHold reading the t = 0 arrays with the new MeshBlock count) the mask and the held
// primitives are rebuilt from the analytic flow at the new cells (scalars: the current w0) and
// converted again at first use, as at the start.
namespace {
struct MichelPars { Real m, n, k, c1, c2, rc; };

KOKKOS_INLINE_FUNCTION
Real MichelResidual(const MichelPars &p, Real t, Real r) {
  const Real u = p.c1/(pow(t, p.n)*r*r);
  return SQR(1.0 + (p.n + 1.0)*t)*(1.0 - 2.0*p.m/r + u*u) - p.c2;
}

//! T = P/rho of the transonic accretion solution at areal radius r: the lesser root
//! (supersonic) inside r_c, the greater (subsonic) outside (as tests/gr_bondi.cpp)
KOKKOS_INLINE_FUNCTION
Real MichelT(const MichelPars &p, Real r) {
  Real lo = 1.0e-12, hi = 10.0;
  // the residual's minimum in t (golden section in log t)
  Real a = log(lo), b = log(hi);
  const Real gr = 0.5*(sqrt(5.0) - 1.0);
  for (int it = 0; it < 200; ++it) {
    const Real c = b - gr*(b - a), d = a + gr*(b - a);
    if (MichelResidual(p, exp(c), r) < MichelResidual(p, exp(d), r)) { b = d; } else { a = c; }
  }
  const Real tmin = exp(0.5*(a + b));
  Real x0, x1;
  if (r <= p.rc) { x0 = lo; x1 = tmin; } else { x0 = tmin; x1 = hi; }
  const Real f0 = MichelResidual(p, x0, r);
  for (int it = 0; it < 200; ++it) {
    const Real xm = sqrt(x0*x1);
    const Real fm = MichelResidual(p, xm, r);
    if ((fm > 0.0) == (f0 > 0.0)) { x0 = xm; } else { x1 = xm; }
  }
  return sqrt(x0*x1);
}

//! the test flow's parameters (read once: SetupTestFlow, TestFlowRestart)
struct TestFlowPars {
  Real m_bh, gam, n, rho_fl, p_fl, r_out, R_in, R_fl, cC, hs_k, hs_hinf;
  bool michel;
  MichelPars mp;
};

//! the test flow's primitives at (x, y, z) (rho, P, u~^r) and whether the cell is held
KOKKOS_INLINE_FUNCTION
void TestFlowPrim(const TestFlowPars &tp, const Real x, const Real y, const Real z,
                  Real &rho, Real &p, Real &ut, bool &held) {
  const Real m_bh = tp.m_bh, n = tp.n, cC = tp.cC;
  const Real r = sqrt(x*x + y*y + z*z);
  const Real R = m_bh*cfc::TrumpetIsoToAreal(r/m_bh);
  rho = tp.rho_fl; p = tp.p_fl; ut = 0.0;   // ut: u~^r (radial code primitive)
  if (R > tp.R_fl) {
    const Real al = sqrt(fmax(1.0 - 2.0*m_bh/R + cC*cC/(R*R*R*R), 0.0));
    const Real bR = al*cC/(R*R);
    if (tp.michel) {
      const Real t = MichelT(tp.mp, R);
      rho = pow(t/tp.mp.k, n);
      p = rho*t;
      const Real uR = -tp.mp.c1/(pow(t, n)*R*R);
      // q - sqrt(1 + q^2/al^2) bR/al = uR (increasing in q for R > 2M): bisection
      Real qa = uR - 10.0, qb = uR + 10.0;
      for (int it = 0; it < 200; ++it) {
        const Real qm = 0.5*(qa + qb);
        const Real g = qm - sqrt(1.0 + qm*qm/(al*al))*bR/al - uR;
        if (g > 0.0) { qb = qm; } else { qa = qm; }
      }
      const Real q = 0.5*(qa + qb);
      const Real W = sqrt(1.0 + q*q/(al*al));
      ut = W*(q/W)*r/(R*al);
    } else {
      const Real ak = sqrt(1.0 - 2.0*m_bh/R);
      const Real h = tp.hs_hinf/ak;
      rho = pow(fmax(h - 1.0, 0.0)/((n + 1.0)*tp.hs_k), n);
      p = tp.hs_k*pow(rho, tp.gam);
      // grid rest: v^r_iso = beta^r_iso/alpha, beta^r_iso = bR r/(R al)
      const Real vr = (bR*r/(R*al))/al;
      // gamma_ij v^i v^j = psi^4 (v^r)^2, psi^2 = R/r on the trumpet
      const Real W = 1.0/sqrt(1.0 - SQR(R/r)*vr*vr);
      ut = W*vr;
    }
    rho = fmax(rho, tp.rho_fl); p = fmax(p, tp.p_fl);
  }
  held = (r >= tp.r_out || R <= tp.R_in);
}

struct TestFlowState {
  DvceArray5D<Real> hold;   // the initial primitives, then (first TestFlowHold) the conserved
  DvceArray4D<Real> mask;   // 1: held
  int nvar = 0;
  bool cons_ready = false;
  TestFlowPars par{};
  int key[3] = {0, 0, 0};   // the MeshBlock layout the arrays belong to (TestFlowKey)
};
TestFlowState *ptf = nullptr;

//! the MeshBlock layout key (as DynGRMHD::KillingFullStage): blocks created, deleted, in pack
void TestFlowKey(MeshBlockPack *pmbp, int key[3]) {
  auto *pmr = pmbp->pmesh->pmr;
  key[0] = (pmr != nullptr) ? pmr->nmb_created : 0;
  key[1] = (pmr != nullptr) ? pmr->nmb_deleted : 0;
  key[2] = pmbp->nmb_thispack;
}

TestFlowPars TestFlowParams(ParameterInput *pin, const std::string &tf, const bool verbose) {
  TestFlowPars tp{};
  tp.m_bh = pin->GetOrAddReal("cfc", "puncture_mass", 1.0);
  tp.gam = pin->GetOrAddReal("mhd", "gamma", 5.0/3.0);
  tp.n = 1.0/(tp.gam - 1.0);
  tp.rho_fl = pin->GetReal("mhd", "dfloor");
  tp.p_fl = tp.rho_fl*pin->GetReal("mhd", "tfloor");
  tp.r_out = pin->GetOrAddReal("problem", "test_hold_rout", 40.0);
  tp.R_in = pin->GetOrAddReal("problem", "test_hold_Rin", 0.0);
  tp.R_fl = pin->GetOrAddReal("problem", "test_R_floor", 2.05*tp.m_bh);
  tp.cC = 0.75*sqrt(3.0)*tp.m_bh*tp.m_bh;
  tp.michel = (tf == "michel");
  tp.hs_k = 0.0; tp.hs_hinf = 1.0;
  const Real m_bh = tp.m_bh, n = tp.n;
  if (tp.michel) {
    MichelPars &mp = tp.mp;
    mp.m = m_bh; mp.n = n;
    mp.rc = pin->GetOrAddReal("problem", "test_michel_rc", 8.0*m_bh);
    const Real rhoc = pin->GetOrAddReal("problem", "test_michel_rhoc", 1.0e-6);
    const Real uc2 = m_bh/(2.0*mp.rc);                                  // HSW 71
    const Real tc = n/(n + 1.0)*uc2/(1.0 - (n + 3.0)*uc2);              // HSW 74
    mp.k = tc/pow(rhoc, 1.0/n);                                         // T = K rho^(1/n)
    mp.c1 = pow(tc, n)*sqrt(uc2)*SQR(mp.rc);                            // HSW 68
    mp.c2 = SQR(1.0 + (n + 1.0)*tc)*(1.0 - 3.0*m_bh/(2.0*mp.rc));       // HSW 69
    if (verbose && global_variable::my_rank == 0) {
      std::cout << "test_flow michel: r_c=" << mp.rc << " u_c=" << sqrt(uc2) << " T_c=" << tc
                << " K=" << mp.k << " C1=" << mp.c1 << " C2=" << mp.c2 << std::endl;
    }
  } else {
    tp.hs_k = pin->GetOrAddReal("problem", "test_hs_k", 1.0e-2);
    const Real rinf = pin->GetOrAddReal("problem", "test_hs_rhoinf", 1.0e-8);
    tp.hs_hinf = 1.0 + (n + 1.0)*tp.hs_k*pow(rinf, 1.0/n);
  }
  return tp;
}

//! after a regrid: the mask and the held primitives at the new MeshBlocks (the analytic flow;
//! scalars from the current w0), converted at the next use (cons_ready = false)
void TestFlowRebuild(MeshBlockPack *pmbp, const int key[3]) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  auto &w0 = pmbp->pmhd->w0;
  auto &size = pmbp->pmb->mb_size;
  const int n1 = w0.extent_int(4), n2 = w0.extent_int(3), n3 = w0.extent_int(2);
  const int nmb = pmbp->nmb_thispack;
  const int nv = ptf->nvar, nh = pmbp->pmhd->nmhd;
  Kokkos::realloc(ptf->hold, nmb, nv, n3, n2, n1);
  Kokkos::realloc(ptf->mask, nmb, n3, n2, n1);
  auto &mk = ptf->mask;
  auto &h = ptf->hold;
  const TestFlowPars tp = ptf->par;
  par_for("test_flow_rebuild", DevExeSpace(), 0, nmb-1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const Real x = CellCenterX(i - is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    const Real y = CellCenterX(j - js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    const Real z = CellCenterX(k - ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
    const Real r = sqrt(x*x + y*y + z*z);
    Real rho, p, ut;
    bool held;
    TestFlowPrim(tp, x, y, z, rho, p, ut, held);
    mk(m,k,j,i) = held ? 1.0 : 0.0;
    h(m,IDN,k,j,i) = rho;
    h(m,IPR,k,j,i) = p;
    h(m,IVX,k,j,i) = (r > 0.0) ? ut*x/r : 0.0;
    h(m,IVY,k,j,i) = (r > 0.0) ? ut*y/r : 0.0;
    h(m,IVZ,k,j,i) = (r > 0.0) ? ut*z/r : 0.0;
    for (int v = nh; v < nv; ++v) h(m,v,k,j,i) = w0(m,v,k,j,i);
  });
  ptf->cons_ready = false;
  for (int q = 0; q < 3; ++q) ptf->key[q] = key[q];
  if (global_variable::my_rank == 0) {
    std::cout << "test_flow: regrid at cycle " << pmbp->pmesh->ncycle
              << ", hold rebuilt (" << nmb << " MeshBlocks on rank 0)" << std::endl;
  }
}
}  // namespace

void TestFlowHold(Mesh *pm, const Real bdt) {
  if (ptf == nullptr) return;
  MeshBlockPack *pmbp = pm->pmb_pack;
  int key[3];
  TestFlowKey(pmbp, key);
  if (key[0] != ptf->key[0] || key[1] != ptf->key[1] || key[2] != ptf->key[2]) {
    TestFlowRebuild(pmbp, key);
  }
  auto &u0 = pmbp->pmhd->u0;
  auto &w0 = pmbp->pmhd->w0;
  auto &h = ptf->hold;
  auto &mk = ptf->mask;
  const int nv = ptf->nvar;
  if (!ptf->cons_ready) {
    // The held conserved state in the metric the run evolves in (the background, fixed from
    // the CFC initialization on): not the pgen's PrimToConInit, which densitizes with the
    // pgen's initial ADM metric (C-113). Done once; u0 and w0 are restored.
    DvceArray5D<Real> us("tf_usave", u0.extent(0), u0.extent(1), u0.extent(2), u0.extent(3),
                         u0.extent(4));
    DvceArray5D<Real> ws("tf_wsave", w0.extent(0), w0.extent(1), w0.extent(2), w0.extent(3),
                         w0.extent(4));
    Kokkos::deep_copy(us, u0); Kokkos::deep_copy(ws, w0);
    par_for("test_flow_w", DevExeSpace(), 0, pmbp->nmb_thispack-1, 0, u0.extent_int(2)-1,
            0, u0.extent_int(3)-1, 0, u0.extent_int(4)-1,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      if (mk(m,k,j,i) > 0.0) {
        for (int n = 0; n < nv; ++n) w0(m,n,k,j,i) = h(m,n,k,j,i);
      }
    });
    pmbp->pdyngr->PrimToConInit(0, u0.extent_int(4)-1, 0, u0.extent_int(3)-1, 0,
                                u0.extent_int(2)-1);
    par_for("test_flow_u", DevExeSpace(), 0, pmbp->nmb_thispack-1, 0, u0.extent_int(2)-1,
            0, u0.extent_int(3)-1, 0, u0.extent_int(4)-1,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      if (mk(m,k,j,i) > 0.0) {
        for (int n = 0; n < nv; ++n) h(m,n,k,j,i) = u0(m,n,k,j,i);
      }
    });
    Kokkos::deep_copy(u0, us); Kokkos::deep_copy(w0, ws);
    ptf->cons_ready = true;
  }
  par_for("test_flow_hold", DevExeSpace(), 0, pmbp->nmb_thispack-1, 0, u0.extent_int(2)-1,
          0, u0.extent_int(3)-1, 0, u0.extent_int(4)-1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    if (mk(m,k,j,i) > 0.0) {
      for (int n = 0; n < nv; ++n) u0(m,n,k,j,i) = h(m,n,k,j,i);
    }
  });
}

//! restart: rebuild the hold mask (as SetupTestFlow) and take the held conserved state from
//! the restart's u0 (read before UserProblem; ghosts included). Held ghost values are
//! overwritten by the exchange and the BCs before any flux reads them.
void TestFlowRestart(ParameterInput *pin, MeshBlockPack *pmbp) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  auto &u0 = pmbp->pmhd->u0;
  auto &size = pmbp->pmb->mb_size;
  const int n1 = u0.extent_int(4), n2 = u0.extent_int(3), n3 = u0.extent_int(2);
  const int nmb = pmbp->nmb_thispack;
  const Real m_bh = pin->GetOrAddReal("cfc", "puncture_mass", 1.0);
  const Real r_out = pin->GetOrAddReal("problem", "test_hold_rout", 40.0);
  const Real R_in = pin->GetOrAddReal("problem", "test_hold_Rin", 0.0);
  ptf = new TestFlowState;
  ptf->nvar = pmbp->pmhd->nmhd + pmbp->pmhd->nscalars;
  ptf->par = TestFlowParams(pin, pin->GetOrAddString("problem", "test_flow", "none"), false);
  TestFlowKey(pmbp, ptf->key);
  Kokkos::realloc(ptf->hold, nmb, ptf->nvar, n3, n2, n1);
  Kokkos::realloc(ptf->mask, nmb, n3, n2, n1);
  auto &mk = ptf->mask;
  auto &h = ptf->hold;
  const int nv = ptf->nvar;
  par_for("pgen_test_flow_rst", DevExeSpace(), 0, nmb-1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const Real x = CellCenterX(i - is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    const Real y = CellCenterX(j - js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    const Real z = CellCenterX(k - ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
    const Real r = sqrt(x*x + y*y + z*z);
    const Real R = m_bh*cfc::TrumpetIsoToAreal(r/m_bh);
    mk(m,k,j,i) = (r >= r_out || R <= R_in) ? 1.0 : 0.0;
    for (int n = 0; n < nv; ++n) h(m,n,k,j,i) = u0(m,n,k,j,i);
  });
  ptf->cons_ready = true;
}

//! fill w0 with the test flow and build the hold mask (fresh start; before PrimToConInit)
void SetupTestFlow(ParameterInput *pin, MeshBlockPack *pmbp, const std::string &tf) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  auto &w0 = pmbp->pmhd->w0;
  auto &size = pmbp->pmb->mb_size;
  const int n1 = w0.extent_int(4), n2 = w0.extent_int(3), n3 = w0.extent_int(2);
  const int nmb = pmbp->nmb_thispack;
  ptf = new TestFlowState;
  ptf->nvar = pmbp->pmhd->nmhd + pmbp->pmhd->nscalars;
  ptf->par = TestFlowParams(pin, tf, true);
  TestFlowKey(pmbp, ptf->key);
  Kokkos::realloc(ptf->hold, nmb, ptf->nvar, n3, n2, n1);
  Kokkos::realloc(ptf->mask, nmb, n3, n2, n1);
  auto &mk = ptf->mask;
  const TestFlowPars tp = ptf->par;
  par_for("pgen_test_flow", DevExeSpace(), 0, nmb-1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const Real x = CellCenterX(i - is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    const Real y = CellCenterX(j - js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    const Real z = CellCenterX(k - ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
    const Real r = sqrt(x*x + y*y + z*z);
    Real rho, p, ut;
    bool held;
    TestFlowPrim(tp, x, y, z, rho, p, ut, held);
    w0(m,IDN,k,j,i) = rho;
    w0(m,IPR,k,j,i) = p;
    w0(m,IVX,k,j,i) = (r > 0.0) ? ut*x/r : 0.0;
    w0(m,IVY,k,j,i) = (r > 0.0) ? ut*y/r : 0.0;
    w0(m,IVZ,k,j,i) = (r > 0.0) ? ut*z/r : 0.0;
    mk(m,k,j,i) = held ? 1.0 : 0.0;
  });
}

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::UserProblem()
//  \brief Sets initial conditions for TOV star in DynGRMHD
//  Compile with '-D PROBLEM=dyngr_tov' to enroll as user-specific problem generator

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (!pmbp->pcoord->is_dynamical_relativistic) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "TOV star problem can only be run when <adm> block is present"
              << std::endl;
    exit(EXIT_FAILURE);
  }

  user_hist_func = &TOVHistory;
  // R-297/R-298: <outputN> file_type = red, variable = tde_moments | tde_tier1
  TDEReductionInit(pin);
  user_red_func = &TDEReduction;
  // R-255 item 6: the first-return history columns (read without GetOrAdd: absent = off)
  for (int q = 0; q < 2; ++q) {
    const std::string k = "hist_flux_r" + std::to_string(q + 1);
    if (pin->DoesParameterExist("problem", k)) hist_flux.r[q] = pin->GetReal("problem", k);
  }
  if (pin->DoesParameterExist("problem", "hist_mass_r")) {
    hist_flux.rm = pin->GetReal("problem", "hist_mass_r");
  }
  if (pin->DoesParameterExist("problem", "hist_flux_dr")) {
    hist_flux.dr = pin->GetReal("problem", "hist_flux_dr");
  }
  hist_flux.ncol = (hist_flux.r[0] > 0.0) + (hist_flux.r[1] > 0.0) + (hist_flux.rm > 0.0);
  if (hist_flux.ncol > 0 && (pmbp->pcfc == nullptr || !(hist_flux.dr > 0.0))) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<problem> hist_flux_r*/hist_mass_r need CFC (the hole's position) and "
              << "hist_flux_dr > 0" << std::endl;
    exit(EXIT_FAILURE);
  }
  pgen_final_func = &FinalizeTOV;
  pmbp->padm->SetADMVariables = &SetADMVariablesToTOV;

  // Optional tracked refinement for the TDE setup (<problem> amr_condition).
  // Default "none" leaves user_ref_func null, so every existing fixture -- all of
  // which use static refinement -- is completely unaffected.
  const std::string amr_cond = pin->GetOrAddString("problem", "amr_condition", "none");
  if (amr_cond == "tde_track") {
    tde_ref.rad_bh      = pin->GetOrAddReal("problem", "amr_radius_bh", 2.0);
    // Default 1e-2: NANCASCADE_HANDOFF.md Sec 11.6 measured this as the largest
    // fraction that stays affordable (~566 finest-level MeshBlocks in-plane, against
    // ~1200-1275 total at the time). Smaller values (1e-3, 1e-4) refine more of the
    // debris but were only measured without a level cap, which is not implemented
    // here -- do not lower this without adding one.
    tde_ref.rho_frac    = pin->GetOrAddReal("problem", "amr_density_frac", 1.0e-2);
    tde_ref.rad_bh_fine = pin->GetOrAddReal("problem", "amr_radius_bh_fine", 0.0);
    tde_ref.lev_bh      = pin->GetOrAddInteger("problem", "amr_level_bh", 5);
    tde_ref.lev_debris  = pin->GetOrAddInteger("problem", "amr_level_debris", 5);
    tde_ref.lev_bh_fine = pin->GetOrAddInteger("problem", "amr_level_bh_fine", 6);
    // Buffer + hysteresis (C-075): refine before the star's edge reaches a block, so
    // new fine blocks are prolongated from near-floor gas, not across the steep edge.
    tde_ref.buffer      = pin->GetOrAddReal("problem", "amr_buffer", 0.0);
    tde_ref.deref_frac  = pin->GetOrAddReal("problem", "amr_deref_frac", tde_ref.rho_frac);
    if (pin->DoesParameterExist("problem", "amr_pin_level")) {
      tde_ref.pin_level = pin->GetInteger("problem", "amr_pin_level");
      tde_ref.pin_box   = pin->GetReal("problem", "amr_pin_box");
    }
    if (pin->DoesParameterExist("problem", "amr_debris_bh_cap")) {
      tde_ref.bh_cap = pin->GetReal("problem", "amr_debris_bh_cap");
    }
    if (tde_ref.deref_frac > tde_ref.rho_frac) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "amr_deref_frac must not exceed amr_density_frac" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    tde_ref.lev_debris_fine = pin->GetOrAddInteger("problem", "amr_level_debris_fine", -1);
    if (tde_ref.lev_debris_fine >= 0) {
      tde_ref.rho_frac_fine = pin->GetOrAddReal("problem", "amr_density_frac_fine",
                                                tde_ref.rho_frac);
      tde_ref.deref_frac_fine = pin->GetOrAddReal("problem", "amr_deref_frac_fine",
          tde_ref.rho_frac_fine*(tde_ref.deref_frac/tde_ref.rho_frac));
      tde_ref.buffer_fine = pin->GetOrAddReal("problem", "amr_buffer_fine", tde_ref.buffer);
      // the fine cuts nest inside the first ones (a fine-warm block is always warm, so the
      // buffer's block list below is unchanged), and the buffer is on for both or neither
      if (tde_ref.lev_debris_fine <= tde_ref.lev_debris ||
          tde_ref.rho_frac_fine < tde_ref.rho_frac ||
          tde_ref.deref_frac_fine < tde_ref.deref_frac ||
          tde_ref.deref_frac_fine > tde_ref.rho_frac_fine ||
          (tde_ref.buffer_fine > 0.0) != (tde_ref.buffer > 0.0)) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                  << "amr_level_debris_fine needs: amr_level_debris_fine > amr_level_debris, "
                  << "amr_density_frac <= amr_density_frac_fine, amr_deref_frac <= "
                  << "amr_deref_frac_fine <= amr_density_frac_fine, and amr_buffer_fine > 0 "
                  << "exactly when amr_buffer > 0" << std::endl;
        std::exit(EXIT_FAILURE);
      }
    }
    user_ref_func = &TDERefineTracker;
    // amr_bh_debris (R-306 item 3): the debris-aware hole floor for tde_track too; read only
    // when the key exists (off: no keys added, no restart hook)
    TDEBhDebReadParams(pin);
    // amr_abs_cut (R-315): the no-remnant absolute floor; read only when the key exists
    TDEAbsCutReadParams(pin);
    // the floored hold cuts must nest too (fine-warm implies warm: the buffer list relies on it)
    if (tde_abs.on && tde_ref.lev_debris_fine >= 0 &&
        tde_abs.rho_abs_fine*(tde_ref.deref_frac_fine/tde_ref.rho_frac_fine) <
        tde_abs.rho_abs*(tde_ref.deref_frac/tde_ref.rho_frac)) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "amr_abs_cut: amr_abs_rho_fine*amr_deref_frac_fine/amr_density_frac_fine must "
                << "be >= amr_abs_rho*amr_deref_frac/amr_density_frac" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (tde_deb.bhdeb || tde_abs.on) {
      user_rst_save_func = &TDETrackRstSave;
      TDEBhDebStage(pin, restart);
      TDEAbsCutStage(pin, restart);
    }
  } else if (amr_cond == "tde_debris") {
    // BH box (shared with tde_track) and, for amr_dryrun, tde_track's own debris cut
    tde_ref.rad_bh      = pin->GetOrAddReal("problem", "amr_radius_bh", 2.0);
    tde_ref.rho_frac    = pin->GetOrAddReal("problem", "amr_density_frac", 1.0e-2);
    tde_ref.rad_bh_fine = pin->GetOrAddReal("problem", "amr_radius_bh_fine", 0.0);
    tde_ref.lev_bh      = pin->GetOrAddInteger("problem", "amr_level_bh", 5);
    tde_ref.lev_debris  = pin->GetOrAddInteger("problem", "amr_level_debris", 5);
    tde_ref.lev_bh_fine = pin->GetOrAddInteger("problem", "amr_level_bh_fine", 6);
    tde_ref.buffer      = 0.0;
    tde_ref.deref_frac  = tde_ref.rho_frac;
    tde_deb.rho_ref = pin->GetOrAddReal("problem", "amr_rho_ref",
                                        pin->GetReal("problem", "rhoc"));
    tde_deb.core_frac     = pin->GetOrAddReal("problem", "amr_core_frac", 1.0e-2);
    tde_deb.floor_frac    = pin->GetOrAddReal("problem", "amr_rho_floor_frac", 1.0e-6);
    tde_deb.ladder        = pin->GetOrAddBoolean("problem", "amr_ladder", true);
    tde_deb.ladder_factor = pin->GetOrAddReal("problem", "amr_ladder_factor", 8.0);
    tde_deb.width_cells   = pin->GetOrAddReal("problem", "amr_width_cells", 8.0);
    tde_deb.jeans_cells   = pin->GetOrAddReal("problem", "amr_jeans_cells", 4.0);
    tde_deb.lev_core      = pin->GetOrAddInteger("problem", "amr_level_core", 5);
    tde_deb.lev_floor     = pin->GetOrAddInteger("problem", "amr_level_floor", 2);
    tde_deb.lev_stream    = pin->GetOrAddInteger("problem", "amr_level_stream", 5);
    tde_deb.deref_factor  = pin->GetOrAddReal("problem", "amr_deref_factor", 0.5);
    tde_deb.min_residence = pin->GetOrAddInteger("problem", "amr_min_residence", 10);
    // R-301: amr_min_residence counts fine steps. F = fine steps per driver cycle: 1 unless
    // <lts> enable = true (and not dry_run), then the LTS window F_sync = 2^(k_max + hole_m),
    // hole_m = the smallest m in 0..3 with 2^-m <= hole_cfl_factor (wip/lts lts.cpp:181-190).
    // Read without GetOrAdd, so a deck without <lts> is unchanged (F = 1: C-233 exactly).
    {
      int f = 1;
      if (pin->DoesParameterExist("lts", "enable") && pin->GetBoolean("lts", "enable") &&
          !(pin->DoesParameterExist("lts", "dry_run") && pin->GetBoolean("lts", "dry_run"))) {
        const int k = pin->DoesParameterExist("lts", "k_max") ? pin->GetInteger("lts", "k_max")
                                                              : 3;
        const Real hf = pin->DoesParameterExist("lts", "hole_cfl_factor") ?
                        pin->GetReal("lts", "hole_cfl_factor") : 1.0;
        int hm = 0;
        while (hm < 3 && std::ldexp(1.0, -hm) > hf) ++hm;
        f = 1 << (k + hm);
      }
      // test override (c333: a proj/tde binary rejects an <lts> block): <problem>
      // amr_residence_fine_per_cycle = F, read only if present
      if (pin->DoesParameterExist("problem", "amr_residence_fine_per_cycle")) {
        f = pin->GetInteger("problem", "amr_residence_fine_per_cycle");
      }
      tde_deb.fine_per_cycle = f;
    }
    tde_deb.dryrun        = pin->GetOrAddBoolean("problem", "amr_dryrun", false);
    tde_deb.diag_ncycle   = pin->GetOrAddInteger("problem", "amr_diag_ncycle", 50);
    tde_deb.gamma         = pin->GetOrAddReal("mhd", "gamma", 5.0/3.0);
    // binding-aware policy (R-257 item 3(ii); tde_debris_refine.hpp header). Read only when
    // the key exists (default off), so decks without it keep their parameter dump.
    tde_deb.bind = pin->DoesParameterExist("problem", "amr_bind_policy") &&
                   pin->GetBoolean("problem", "amr_bind_policy");
    TDEBhDebReadParams(pin);   // amr_bh_debris (R-306 item 3): read only when the key exists
    if (tde_deb.bind) {
      tde_deb.bind_eunb        = pin->GetReal("problem", "amr_bind_eunb");
      tde_deb.bind_r_unb       = pin->GetOrAddReal("problem", "amr_bind_r_unb", 30.0);
      tde_deb.bind_r_unb2      = pin->GetOrAddReal("problem", "amr_bind_r_unb2", 150.0);
      tde_deb.bind_r_zone      = pin->GetReal("problem", "amr_bind_r_zone");
      tde_deb.bind_width_cells = pin->GetOrAddReal("problem", "amr_bind_width_cells", 4.0);
      tde_deb.bind_lev_unb1    = pin->GetInteger("problem", "amr_bind_lev_unb1");
      tde_deb.bind_lev_unb2    = pin->GetInteger("problem", "amr_bind_lev_unb2");
      tde_deb.bind_lev_min     = pin->GetInteger("problem", "amr_bind_lev_min");
      if (pmbp->pcfc == nullptr || pmbp->padm == nullptr || tde_deb.dryrun) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                  << "amr_bind_policy needs CFC (the hole's position and the frame velocity) "
                  << "and amr_dryrun = false" << std::endl;
        exit(EXIT_FAILURE);
      }
    }
    if (!(tde_deb.ladder_factor > 1.0) || !(tde_deb.deref_factor > 0.0) ||
        tde_deb.deref_factor > 1.0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "tde_debris: need amr_ladder_factor > 1 and 0 < "
                << "amr_deref_factor <= 1" << std::endl;
      exit(EXIT_FAILURE);
    }
    if (tde_deb.lev_stream > tde_deb.lev_core && global_variable::my_rank == 0) {
      std::cout << "### WARNING tde_debris: amr_level_stream > amr_level_core (the design's "
                << "level caps assume L_core >= L_stream; the Jeans cap stays L_core)"
                << std::endl;
    }
    user_ref_func = &TDERefineDebris;
    // C-233: the residence map is restart state (<problem> amr_residence_state)
    user_rst_save_func = &TDEDebrisSaveResidence;
    TDEDebrisStageResidence(pin, restart);
  }

  // initialize primitive variables for restart
  if (restart) {
    // <problem> test_flow (B.2/B.3): the hold resumes from the restart's u0
    const std::string tflow_r = pin->GetOrAddString("problem", "test_flow", "none");
    if (tflow_r == "michel" || tflow_r == "hydrostatic") {
      TestFlowRestart(pin, pmbp);
      user_srcs_func = &TestFlowHold;
    }
    // K-007 W (Kerr path only): the FM torus's parameters and F1 (V4's rho0), and V4
    if (tflow_r == "fm_torus") cfc::KerrFMTorusInit(pin, pmbp, true);
    cfc::KerrV4Setup(pin, pmbp);
    if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_ideal) {
      SolveTOV<tov::PolytropeEOS>(pin, pmy_mesh_);
    } else if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_compose) {
      SolveTOV<tov::TabulatedEOS>(pin, pmy_mesh_);
    } else if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_hybrid) {
      SolveTOV<tov::TabulatedEOS>(pin, pmy_mesh_);
    } else if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_piecewise_poly) {
      SolveTOV<tov::PiecewisePolytropeEOS>(pin, pmy_mesh_);
    }
    return;
  }

  // Select the right TOV template based on the EOS we need.
  if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_ideal) {
    SetupTOV<tov::PolytropeEOS>(pin, pmy_mesh_);
  } else if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_compose) {
    SetupTOV<tov::TabulatedEOS>(pin, pmy_mesh_);
  } else if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_hybrid) {
    SetupTOV<tov::TabulatedEOS>(pin, pmy_mesh_);
  } else if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_piecewise_poly) {
    SetupTOV<tov::PiecewisePolytropeEOS>(pin, pmy_mesh_);
  } else {
    std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Unknown EOS requested for TOV star problem" << std::endl
              << "Defaulting to fixed polytropic EOS" << std::endl;
    SetupTOV<tov::PolytropeEOS>(pin, pmy_mesh_);
  }

  // Mesh block info for loop limits
  auto &indcs = pmy_mesh_->mb_indcs;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*ng) : 1;

  // <problem> star_enabled = false (default true): replace the star by the floor
  // atmosphere at rest everywhere -- the vacuum-puncture tests of Phase 2 M1
  // (DEVELOPMENT.md item 75). Pair with amr_density_frac > 1 so the density tracker
  // does not refine the uniform atmosphere.
  if (!pin->GetOrAddBoolean("problem", "star_enabled", true)) {
    const Real rho_v = pin->GetReal("mhd", "dfloor");
    const Real p_v = rho_v*pin->GetReal("mhd", "tfloor");
    auto &w0v = pmbp->pmhd->w0;
    par_for("pgen_vacuum", DevExeSpace(), 0, pmbp->nmb_thispack-1, 0, n3-1, 0, n2-1,
            0, n1-1, KOKKOS_LAMBDA(int m, int k, int j, int i) {
      w0v(m,IDN,k,j,i) = rho_v;
      w0v(m,IPR,k,j,i) = p_v;
      w0v(m,IVX,k,j,i) = 0.0; w0v(m,IVY,k,j,i) = 0.0; w0v(m,IVZ,k,j,i) = 0.0;
    });
  }

  // <problem> amr_test_stream_rho0 > 0 (unit tests of tde_debris, research R-050 U3/U4;
  // default 0 = off): replace the matter by a Gaussian cylinder along x on the floor,
  // rho = rho0 exp(-r_perp^2/2H^2) exp(-max(|x| - L/2, 0)^2/2H^2), P = kappa rho^Gamma,
  // moving along x with Eulerian speed amr_test_stream_vx (u^x = W v, flat-space W).
  const Real ts_rho0 = pin->GetOrAddReal("problem", "amr_test_stream_rho0", 0.0);
  if (ts_rho0 > 0.0) {
    const Real ts_h = pin->GetOrAddReal("problem", "amr_test_stream_h", 0.35);
    const Real ts_hl = 0.5*pin->GetOrAddReal("problem", "amr_test_stream_length", 8.0);
    const Real ts_vx = pin->GetOrAddReal("problem", "amr_test_stream_vx", 0.0);
    // tde_debris rung 1 (R-140 item 9; research POST_DISRUPTION_PLAN.md 7.3): a homologously
    // stretching filament. amr_test_stream_ts = t_s > 0 adds v^x = (x - x0)/t_s and, with
    // amr_test_stream_q = q, the transverse v^y,z = -q (y, z)/t_s (ballistic in flat space:
    // length ~ 1 + t/t_s, width ~ 1 - q t/t_s); amr_test_stream_x0 = x0 shifts the
    // filament's centre. All three are read only here (absent: the U3/U4 stream above).
    const bool ts_hom = pin->DoesParameterExist("problem", "amr_test_stream_ts") ||
                        pin->DoesParameterExist("problem", "amr_test_stream_x0");
    const Real ts_ts = ts_hom ? pin->GetOrAddReal("problem", "amr_test_stream_ts", 0.0) : 0.0;
    const Real ts_q = ts_hom ? pin->GetOrAddReal("problem", "amr_test_stream_q", 0.0) : 0.0;
    const Real ts_x0 = ts_hom ? pin->GetOrAddReal("problem", "amr_test_stream_x0", 0.0) : 0.0;
    const Real ts_its = (ts_ts > 0.0) ? 1.0/ts_ts : 0.0;
    const Real ts_k = pin->GetReal("problem", "kappa");
    const Real ts_g = pin->GetOrAddReal("mhd", "gamma", 5.0/3.0);
    const Real rho_v = pin->GetReal("mhd", "dfloor");
    const Real p_v = rho_v*pin->GetReal("mhd", "tfloor");
    const Real ts_ux = ts_vx/sqrt(1.0 - ts_vx*ts_vx);
    auto &w0s = pmbp->pmhd->w0;
    auto &size = pmbp->pmb->mb_size;
    const int is = indcs.is, js = indcs.js, ks = indcs.ks;
    const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
    if (!ts_hom) {
    par_for("pgen_test_stream", DevExeSpace(), 0, pmbp->nmb_thispack-1, 0, n3-1, 0, n2-1,
            0, n1-1, KOKKOS_LAMBDA(int m, int k, int j, int i) {
      const Real x = CellCenterX(i - is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      const Real y = CellCenterX(j - js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
      const Real z = CellCenterX(k - ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
      const Real dxe = fmax(fabs(x) - ts_hl, 0.0);
      const Real rho = ts_rho0*exp(-(y*y + z*z + dxe*dxe)/(2.0*ts_h*ts_h));
      w0s(m,IDN,k,j,i) = fmax(rho, rho_v);
      w0s(m,IPR,k,j,i) = fmax(ts_k*pow(rho, ts_g), p_v);
      w0s(m,IVX,k,j,i) = (rho > rho_v) ? ts_ux : 0.0;
      w0s(m,IVY,k,j,i) = 0.0; w0s(m,IVZ,k,j,i) = 0.0;
    });
    } else {
    par_for("pgen_test_stream_hom", DevExeSpace(), 0, pmbp->nmb_thispack-1, 0, n3-1, 0,
            n2-1, 0, n1-1, KOKKOS_LAMBDA(int m, int k, int j, int i) {
      const Real x = CellCenterX(i - is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      const Real y = CellCenterX(j - js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
      const Real z = CellCenterX(k - ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
      const Real dxe = fmax(fabs(x - ts_x0) - ts_hl, 0.0);
      const Real rho = ts_rho0*exp(-(y*y + z*z + dxe*dxe)/(2.0*ts_h*ts_h));
      const Real vx = ts_vx + (x - ts_x0)*ts_its, vy = -ts_q*y*ts_its, vz = -ts_q*z*ts_its;
      const Real w = 1.0/sqrt(1.0 - (vx*vx + vy*vy + vz*vz));
      const bool in = rho > rho_v;
      w0s(m,IDN,k,j,i) = fmax(rho, rho_v);
      w0s(m,IPR,k,j,i) = fmax(ts_k*pow(rho, ts_g), p_v);
      w0s(m,IVX,k,j,i) = in ? w*vx : 0.0;
      w0s(m,IVY,k,j,i) = in ? w*vy : 0.0;
      w0s(m,IVZ,k,j,i) = in ? w*vz : 0.0;
    });
    }
  }

  // <problem> test_flow = michel | hydrostatic (B.2/B.3; see SetupTestFlow)
  const std::string tflow = pin->GetOrAddString("problem", "test_flow", "none");
  if (tflow == "michel" || tflow == "hydrostatic") {
    SetupTestFlow(pin, pmbp, tflow);
    user_srcs_func = &TestFlowHold;
  } else if (tflow == "fm_torus") {   // K-007 W: a Fishbone-Moncrief torus (Kerr path)
    cfc::KerrFMTorusInit(pin, pmbp, false);
  } else if (tflow != "none") {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<problem> test_flow = '" << tflow << "' (none, michel, hydrostatic or "
              << "fm_torus)" << std::endl;
    exit(EXIT_FAILURE);
  }

  cfc::KerrV4Setup(pin, pmbp);   // K-007 W5: <cfc> kerr_v4_dt > 0 only

  // Convert primitives to conserved
  pmbp->pdyngr->PrimToConInit(0, (n1-1), 0, (n2-1), 0, (n3-1));
  if (ptf != nullptr) {   // the held state: the initial primitives (converted at first use)
    auto &w0 = pmbp->pmhd->w0;
    auto &h = ptf->hold;
    const int nv = ptf->nvar;
    par_for("test_flow_store", DevExeSpace(), 0, pmbp->nmb_thispack-1, 0, n3-1, 0, n2-1,
            0, n1-1, KOKKOS_LAMBDA(int m, int k, int j, int i) {
      for (int v = 0; v < nv; ++v) h(m,v,k,j,i) = w0(m,v,k,j,i);
    });
  }

  if (pmbp->pz4c != nullptr) {
    switch (indcs.ng) {
      case 2: pmbp->pz4c->ADMToZ4c<2>(pmbp, pin);
              pmbp->pz4c->ADMConstraints<2>(pmbp);
              break;
      case 3: pmbp->pz4c->ADMToZ4c<3>(pmbp, pin);
              pmbp->pz4c->ADMConstraints<3>(pmbp);
              break;
      case 4: pmbp->pz4c->ADMToZ4c<4>(pmbp, pin);
              pmbp->pz4c->ADMConstraints<4>(pmbp);
              break;
    }
  }

  return;
}

// NOT shifted by star_center_x1/2/3: B = b_norm*curl(A) (dyngr_tov.cpp:360-364) is a
// pure multiplicative scale with no normalization, so b_norm=0 (every existing/planned
// unmagnetized fixture, including the off-center TOV test) makes the resulting field
// identically zero regardless of what A1/A2 evaluate here. Revisit if a magnetized
// off-center star is ever needed.
template<class TOVEOS>
KOKKOS_INLINE_FUNCTION
static Real A1(const tov::TOVStar& tov_, const TOVEOS& eos, bool isotropic, Real pcut,
               Real magindex, Real x1, Real x2, Real x3) {
  Real r = sqrt(SQR(x1) + SQR(x2) + SQR(x3));
  Real p, rho;
  if (!isotropic) {
    tov_.GetPandRho(eos, r, rho, p);
  } else {
    tov_.GetPandRhoIso(eos, r, rho, p);
  }
  return -x2*fmax(p - pcut, 0.0)*pow(1.0 - rho/tov_.rhoc,magindex);
}

template<class TOVEOS>
KOKKOS_INLINE_FUNCTION
static Real A2(const tov::TOVStar& tov_, const TOVEOS& eos, bool isotropic, Real pcut,
               Real magindex, Real x1, Real x2, Real x3) {
  Real r = sqrt(SQR(x1) + SQR(x2) + SQR(x3));
  Real p, rho;
  if (!isotropic) {
    tov_.GetPandRho(eos, r, rho, p);
  } else {
    tov_.GetPandRhoIso(eos, r, rho, p);
  }
  return x1*fmax(p - pcut, 0.0)*pow(1.0 - rho/tov_.rhoc,magindex);
}

// Metric update function
void SetADMVariablesToTOV(MeshBlockPack *pmbp) {
  auto &adm = pmbp->padm->adm;
  auto &size = pmbp->pmb->mb_size;
  auto &indcs = pmbp->pmesh->mb_indcs;
  int &ng = indcs.ng;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  int ie = indcs.ie, je = indcs.je, ke = indcs.ke;
  int nmb = pmbp->nmb_thispack;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*ng) : 1;

  auto& tov_ = ptov_params->my_tov;
  bool isotropic = ptov_params->isotropic;
  bool minkowski = ptov_params->minkowski;
  Real x0 = ptov_params->x0, y0 = ptov_params->y0, z0 = ptov_params->z0;
  par_for("update_adm_vars", DevExeSpace(), 0,nmb-1,0,(n3-1),0,(n2-1),0,(n1-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    int nx1 = indcs.nx1;
    Real x1v = CellCenterX(i-is, nx1, x1min, x1max);

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    int nx2 = indcs.nx2;
    Real x2v = CellCenterX(j-js, nx2, x2min, x2max);

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    int nx3 = indcs.nx3;
    Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);

    // Relative to the star's own center (x0,y0,z0) -- see SetupTOV's own comment.
    Real r = sqrt(SQR(x1v-x0) + SQR(x2v-y0) + SQR(x3v-z0));
    Real s = sqrt(SQR(x1v-x0) + SQR(x2v-y0));

    Real mass, alp, r_schw;
    if (isotropic) {
      tov_.GetMandAlphaIso(r, mass, alp);
      r_schw = tov_.FindSchwarzschildR(r, mass);
    } else {
      tov_.GetMandAlpha(r, mass, alp);
    }

    // Set ADM variables
    adm.alpha(m,k,j,i) = alp;
    if (minkowski) {
      adm.g_dd(m,0,0,k,j,i) = adm.g_dd(m,1,1,k,j,i) = adm.g_dd(m,2,2,k,j,i) = 1.0;
      adm.g_dd(m,0,1,k,j,i) = adm.g_dd(m,0,2,k,j,i) = adm.g_dd(m,1,2,k,j,i) = 0.0;
      adm.alpha(m,k,j,i) = 1.0;
    } else if (!isotropic) {
      // Auxiliary metric quantities
      Real fmet = 0.0;
      if (r > 0) {
        fmet = (1./(1. - 2*mass/r) - 1.)/(r*r);
      }

      adm.g_dd(m,0,0,k,j,i) = x1v*x1v*fmet + 1.0;
      adm.g_dd(m,0,1,k,j,i) = x1v*x2v*fmet;
      adm.g_dd(m,0,2,k,j,i) = x1v*x3v*fmet;
      adm.g_dd(m,1,1,k,j,i) = x2v*x2v*fmet + 1.0;
      adm.g_dd(m,1,2,k,j,i) = x2v*x3v*fmet;
      adm.g_dd(m,2,2,k,j,i) = x3v*x3v*fmet + 1.0;
      Real det = adm::SpatialDet(
              adm.g_dd(m,0,0,k,j,i), adm.g_dd(m,0,1,k,j,i),
              adm.g_dd(m,0,2,k,j,i), adm.g_dd(m,1,1,k,j,i),
              adm.g_dd(m,1,2,k,j,i), adm.g_dd(m,2,2,k,j,i));
      adm.psi4(m,k,j,i) = pow(det, 1./3.);
    } else {
      Real fmet = 1.;
      if (r > 0) {
        fmet = r_schw/r;
      }
      Real psi4 = fmet*fmet;

      adm.g_dd(m,0,0,k,j,i) = adm.g_dd(m,1,1,k,j,i) = adm.g_dd(m,2,2,k,j,i) = psi4;
      adm.g_dd(m,0,1,k,j,i) = adm.g_dd(m,0,2,k,j,i) = adm.g_dd(m,1,2,k,j,i) = 0.0;
      adm.psi4(m,k,j,i) = psi4;
    }
    adm.beta_u(m,0,k,j,i) = adm.beta_u(m,1,k,j,i) = adm.beta_u(m,2,k,j,i) = 0.0;
    adm.vK_dd(m,0,0,k,j,i) = adm.vK_dd(m,0,1,k,j,i) = adm.vK_dd(m,0,2,k,j,i) = 0.0;
    adm.vK_dd(m,1,1,k,j,i) = adm.vK_dd(m,1,2,k,j,i) = adm.vK_dd(m,2,2,k,j,i) = 0.0;
  });
}

//----------------------------------------------------------------------------------------
//! \fn void TDERefineTracker(MeshBlockPack *pmbp)
//! \brief Refinement criterion for the TDE setup: a fine box fixed around the BH
//! puncture (origin), UNIONED with a relative-density REGION criterion
//! rho > amr_density_frac*rho_max that covers the disrupted star's debris.
//!
//! Supersedes an earlier design that tracked a single box of radius amr_radius_star
//! centered on the globally densest cell. That design is sound for an intact star,
//! but degenerates once the star is disrupted (NANCASCADE_HANDOFF.md Sec 10.2,
//! 17.5, 19.4, 21.6): post-disruption the density maximum jumps up to 6.1 code
//! units between clumps agreeing to within 0.5% of each other, and at one point
//! (t=436-437) it thrashed back and forth between two clumps ~4.6 apart in
//! consecutive samples, fully de- and re-refining the tracked box each time. A
//! FIXED density threshold does not fix this either: rho_max itself falls ~526x
//! over a full run, so any fixed cut is either always-on or always-off depending
//! on when you picked it -- hence RELATIVE to rho_max, recomputed every call.
//!
//! The region form is immune to which clump is nominally "the" maximum: every
//! clump above the cut is refined simultaneously, which is the property that
//! kills the thrashing (there is no longer a single tracked target to jump
//! between). Measured (Sec 11.6, in-plane z=0 slice, single time) finest-level
//! MeshBlock cost: amr_density_frac=1e-2 -> 566 (affordable, against ~1200-1275
//! total at the time), 1e-3 -> 1020, 1e-4 -> 1410 (would need a level cap, not
//! implemented here -- 1e-2 is the validated default, see its own doc comment
//! above in ProblemGenerator::UserProblem).
//!
//! This is a fidelity fix for the debris' resolution, not a NaN-cascade fix: Sec
//! 9.6 measured the disruption's growth rate as only weakly resolution-sensitive
//! and NOT convergent (apparent order 0.02-0.24, differences growing under
//! refinement). Treat it as what the debris deserves, not a cure for anything.
//!
//! IMPORTANT ASYMMETRY vs. the tracker this replaced: the old single-box design was
//! naturally bounded no matter how bad the density field got (worst case, one small
//! box in the wrong place). This region design is NOT bounded the same way -- if
//! rho_max itself collapses toward the atmosphere floor (e.g. an unrelated NaN
//! cascade corrupting the whole domain to a near-uniform floor value upstream of
//! this function), "above rho_frac*rho_max" can become true almost everywhere
//! simultaneously, producing a uniform mesh explosion instead of graceful failure.
//! Measured smoke-test finding (2026-09-20): a pre-existing, unrelated cycle-1
//! puncture NaN cascade (present even before this rewrite, at a 2-node/24-rank
//! decomposition -- see NANCASCADE_FOLLOWUP_SESSION_PROMPT.md and the handoff doc's
//! Sec 22 for the bisection) collapsed rho-max to ~1e-25 by cycle 1, and this
//! criterion then asked for 1040 MeshBlocks/rank uniformly on all 24 ranks. Guarded
//! below: a call whose rho_max drops by more than 1e6x from the last trustworthy
//! value disables the density-region criterion for that call (BH box unaffected)
//! rather than acting on a corrupted value.
//!
//! The BH-box half follows dynbbh.cpp's RefineTracker (an analytic-trajectory
//! user_ref_func that needs no z4c object) rather than z4c's
//! CompactObjectTracker, which is unreachable here: <cfc> and <z4c> are mutually
//! exclusive (meshblock_pack.cpp), so pz4c is always nullptr in a CFC run and
//! ptracker never exists. The per-MeshBlock density-maximum reduction follows
//! refinement_criteria.cpp::CheckMinMax's TeamThreadRange pattern.
//!
//! Note this writes refine_flag through h_view, not d_view. dynbbh.cpp's version
//! writes d_view from a host loop, which happens to work only because the two
//! views alias on a CPU-only build; z4c_amr.cpp's RefineTracker uses h_view, and
//! that is the form that is also correct for a GPU build.

void TDERefineTracker(MeshBlockPack *pmbp) {
  Mesh *pmesh       = pmbp->pmesh;
  auto &refine_flag = pmesh->pmr->refine_flag;
  auto &size        = pmbp->pmb->mb_size;
  int nmb           = pmbp->nmb_thispack;
  int mbs           = pmesh->gids_eachrank[global_variable::my_rank];

  // Per-MeshBlock density maximum (this rank's blocks only -- no cross-rank
  // communication needed here, unlike the single global rho_max below), and from
  // it the global rho_max that sets the relative-density cut.
  auto &w0_   = pmbp->pmhd->w0;
  auto &indcs = pmesh->mb_indcs;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nkji = nx3*nx2*nx1, nji = nx2*nx1;

  DvceArray1D<Real> block_rho_max("tde_block_rho_max", nmb);
  par_for_outer("TDEBlockRhoMax", DevExeSpace(), 0, 0, 0, nmb-1,
  KOKKOS_LAMBDA(TeamMember_t tmember, const int m) {
    Real team_max = std::numeric_limits<Real>::lowest();
    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tmember, nkji),
    [=](const int idx, Real &lmax) {
      int k = (idx)/nji;
      int j = (idx - k*nji)/nx1;
      int i = (idx - k*nji - j*nx1) + is;
      j += js; k += ks;
      lmax = fmax(lmax, w0_(m,IDN,k,j,i));
    }, Kokkos::Max<Real>(team_max));
    block_rho_max(m) = team_max;
  });

  Real rho_max = std::numeric_limits<Real>::lowest();
  Kokkos::parallel_reduce("TDERhoMax", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb),
  KOKKOS_LAMBDA(const int &m, Real &lmx) {
    lmx = fmax(lmx, block_rho_max(m));
  }, Kokkos::Max<Real>(rho_max));

#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &rho_max, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif

  // Guard against a collapsed/corrupted rho_max feeding the relative-density
  // criterion. A genuine disruption changes the GLOBAL density max gradually --
  // bounded by the light-crossing time between successive calls, which happen
  // every cycle here -- so a drop of several orders of magnitude in a SINGLE call
  // means the density field itself has been corrupted upstream (e.g. by an
  // unrelated NaN cascade collapsing everything to the atmosphere floor), not real
  // debris physics. Trusting a corrupted, near-uniform-floor rho_max is dangerous
  // specifically for this REGION criterion (unlike the single-target tracker this
  // replaced): once every cell sits within noise of the same floor value, "above
  // rho_frac*rho_max" becomes true almost everywhere simultaneously, producing a
  // uniform, all-ranks mesh explosion rather than the old design's bounded single
  // box. When the guard trips, fall back to the BH-only box for this call (same as
  // rho_max never having been trustworthy) rather than act on it. 1e-6 is a huge
  // margin: even a violent shock does not plausibly drop the surviving global
  // density maximum by six orders of magnitude in one cycle.
  static Real last_good_rho_max = -1.0;
  static bool warned_bad_rho_max = false;
  bool rho_max_ok = std::isfinite(rho_max) && rho_max > 0.0 &&
      (last_good_rho_max < 0.0 || rho_max > 1.0e-6*last_good_rho_max);
  if (rho_max_ok) {
    last_good_rho_max = rho_max;
  } else if (!warned_bad_rho_max && global_variable::my_rank == 0) {
    std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "TDERefineTracker: rho_max=" << rho_max << " looks corrupted (last "
              << "trustworthy value was " << last_good_rho_max << "). Disabling the "
              << "density-region refinement criterion until rho_max recovers; the "
              << "fixed puncture box is unaffected." << std::endl;
    warned_bad_rho_max = true;
  }

  auto block_rho_max_h = Kokkos::create_mirror_view(block_rho_max);
  Kokkos::deep_copy(block_rho_max_h, block_rho_max);

  // puncture position (moves on the grid with <cfc> puncture_moving; Phase 2 M1)
  Real xbh[3] = {0.0, 0.0, 0.0};
  if (pmbp->pcfc != nullptr) { pmbp->pcfc->BHPosition(pmbp->pmesh->time, xbh); }
  // amr_bh_debris (R-306 item 3): amr_level_bh, or the debris level while debris is near
  const int lev_bh_now = TDEBhDebLevel(pmbp, xbh, 50);
  const Real r2_bh      = SQR(tde_ref.rad_bh);
  const Real r2_bh_fine = SQR(tde_ref.rad_bh_fine);
  const bool fine_on    = (tde_ref.lev_debris_fine >= 0);
  Real rho_cut    = tde_ref.rho_frac*rho_max;
  Real rho_dcut   = tde_ref.deref_frac*rho_max;
  Real rho_cut_f  = tde_ref.rho_frac_fine*rho_max;     // used only when fine_on
  Real rho_dcut_f = tde_ref.deref_frac_fine*rho_max;
  // amr_abs_cut (R-315): once latched (no remnant after amr_abs_tmin), each cut is floored at
  // its absolute value and each hold cut at the same value times the hold/refine ratio of its
  // relative cuts, so the hysteresis band is unchanged. Off or not latched: the cuts above.
  if (tde_abs.on && tde_abs_active) {
    rho_cut  = std::fmax(rho_cut, tde_abs.rho_abs);
    rho_dcut = std::fmax(rho_dcut, tde_abs.rho_abs*(tde_ref.deref_frac/tde_ref.rho_frac));
    if (fine_on) {
      rho_cut_f  = std::fmax(rho_cut_f, tde_abs.rho_abs_fine);
      rho_dcut_f = std::fmax(rho_dcut_f,
          tde_abs.rho_abs_fine*(tde_ref.deref_frac_fine/tde_ref.rho_frac_fine));
    }
  }

  // Buffer: the AABBs of every block (all ranks) above the derefinement cut, with a
  // flag for whether it is also above the refinement cut. A block wants the debris
  // level if it lies within `buffer` of a "hot" block, and keeps it (no derefine)
  // while it lies within `buffer` of a "warm" one. With buffer = 0 only the block's
  // own maximum counts, and with deref_frac = rho_frac there is no hysteresis.
  const bool use_buf = (tde_ref.buffer > 0.0);
  // 7 per block: x1min x1max x2min x2max x3min x3max is_hot; with the fine level on, 9:
  // + is_hot_fine is_warm_fine (fine-warm implies warm, so the block list is the same)
  const int nhv = fine_on ? 9 : 7;
  std::vector<Real> hot;
  if (use_buf && rho_max_ok) {
    std::vector<Real> mine;
    for (int m = 0; m < nmb; ++m) {
      if (block_rho_max_h(m) > rho_dcut) {
        const auto &sz = size.h_view(m);
        Real v[9] = {sz.x1min, sz.x1max, sz.x2min, sz.x2max, sz.x3min, sz.x3max,
                     (block_rho_max_h(m) > rho_cut) ? 1.0 : 0.0,
                     (fine_on && block_rho_max_h(m) > rho_cut_f) ? 1.0 : 0.0,
                     (fine_on && block_rho_max_h(m) > rho_dcut_f) ? 1.0 : 0.0};
        mine.insert(mine.end(), v, v + nhv);
      }
    }
#if MPI_PARALLEL_ENABLED
    int nloc = static_cast<int>(mine.size());
    std::vector<int> counts(global_variable::nranks), displs(global_variable::nranks, 0);
    MPI_Allgather(&nloc, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for (int r = 1; r < global_variable::nranks; ++r) displs[r] = displs[r-1] + counts[r-1];
    hot.resize(displs.back() + counts.back());
    MPI_Allgatherv(mine.data(), nloc, MPI_ATHENA_REAL, hot.data(), counts.data(),
                   displs.data(), MPI_ATHENA_REAL, MPI_COMM_WORLD);
#else
    hot = mine;
#endif
  }
  const Real buf2 = SQR(tde_ref.buffer);
  const Real buf2_f = SQR(tde_ref.buffer_fine);
  const Real cap2 = SQR(tde_ref.bh_cap);   // K-023: 0 = off

  for (int m = 0; m < nmb; ++m) {
    Real &x1min = size.h_view(m).x1min;
    Real &x1max = size.h_view(m).x1max;
    Real &x2min = size.h_view(m).x2min;
    Real &x2max = size.h_view(m).x2max;
    Real &x3min = size.h_view(m).x3min;
    Real &x3max = size.h_view(m).x3max;

    // Distance from the puncture to the closest point of this MeshBlock's AABB
    // (0 when the origin is inside it), matching z4c_amr.cpp's RefineTracker.
    auto dist2_to_block = [&](Real px, Real py, Real pz) -> Real {
      Real cx = std::fmax(x1min, std::fmin(px, x1max));
      Real cy = std::fmax(x2min, std::fmin(py, x2max));
      Real cz = std::fmax(x3min, std::fmin(pz, x3max));
      return SQR(px - cx) + SQR(py - cy) + SQR(pz - cz);
    };

    // Per-target requested levels, compared against this block's CURRENT level
    // (the z4c_amr.cpp:84 pattern). A single "refine or derefine" flag is not
    // enough once different targets want different depths: the puncture needs a
    // deeper level than the debris, to widen the gap between the excision
    // surface and the horizon, while refining the DEBRIS that deep would halve
    // dt (the debris sits where alpha~1, so it is what sets the global
    // timestep).
    int level = pmesh->lloc_eachmb[m + mbs].level - pmesh->root_level;
    Real d2_bh = dist2_to_block(xbh[0], xbh[1], xbh[2]);

    int want = -1;
    if (d2_bh < r2_bh)                          { want = std::max(want, lev_bh_now); }
    if (r2_bh_fine > 0.0 && d2_bh < r2_bh_fine) { want = std::max(want, tde_ref.lev_bh_fine); }
    bool deb_hot = false, deb_warm = false;
    bool fin_hot = false, fin_warm = false;   // the fine level (fine_on only)
    if (rho_max_ok && !use_buf) {
      deb_hot  = (block_rho_max_h(m) > rho_cut);
      deb_warm = (block_rho_max_h(m) > rho_dcut);
      if (fine_on) {
        fin_hot  = (block_rho_max_h(m) > rho_cut_f);
        fin_warm = (block_rho_max_h(m) > rho_dcut_f);
      }
    } else if (rho_max_ok) {
      // the scan stops once every answer is known (fin_hot implies deb_hot: nested cuts)
      for (std::size_t h = 0; h + nhv <= hot.size() && !(deb_hot && (!fine_on || fin_hot));
           h += nhv) {
        // squared distance between this block's AABB and block h's AABB
        Real dx = std::fmax(0.0, std::fmax(hot[h+0] - x1max, x1min - hot[h+1]));
        Real dy = std::fmax(0.0, std::fmax(hot[h+2] - x2max, x2min - hot[h+3]));
        Real dz = std::fmax(0.0, std::fmax(hot[h+4] - x3max, x3min - hot[h+5]));
        Real d2 = SQR(dx) + SQR(dy) + SQR(dz);
        if (d2 < buf2) {
          deb_warm = true;
          if (hot[h+6] > 0.5) deb_hot = true;
        }
        if (fine_on && d2 < buf2_f) {
          if (hot[h+8] > 0.5) fin_warm = true;
          if (hot[h+7] > 0.5) fin_hot = true;
        }
      }
    }
    // K-023 amr_debris_bh_cap: near the hole the debris levels stop at the hole's level
    int lev_deb = tde_ref.lev_debris, lev_fin = tde_ref.lev_debris_fine;
    if (cap2 > 0.0 && d2_bh < cap2) {
      lev_deb = std::min(lev_deb, tde_ref.lev_bh);
      lev_fin = std::min(lev_fin, tde_ref.lev_bh);
    }
    if (deb_hot) { want = std::max(want, lev_deb); }
    if (fin_hot) { want = std::max(want, lev_fin); }
    if (tde_ref.pin_level >= 0 && x1min < tde_ref.pin_box && x1max > -tde_ref.pin_box &&
        x2min < tde_ref.pin_box && x2max > -tde_ref.pin_box &&
        x3min < tde_ref.pin_box && x3max > -tde_ref.pin_box) {
      want = std::max(want, tde_ref.pin_level);
    }

    int flag;
    if (want < 0)             { flag = -1; }        // outside every target
    else if (level < want)    { flag =  1; }
    else if (level == want)   { flag =  0; }
    else                      { flag = -1; }
    // hysteresis: a block at or below the debris level near warm gas is held
    if (flag == -1 && deb_warm && level <= lev_deb) { flag = 0; }
    // and a block at or below the fine level near fine-warm gas
    if (flag == -1 && fin_warm && level <= lev_fin) { flag = 0; }
    refine_flag.h_view(m + mbs) = flag;
  }

  refine_flag.template modify<HostMemSpace>();
  refine_flag.template sync<DevExeSpace>();
}

// Cleanup at the end of the run
void FinalizeTOV(ParameterInput *pin, Mesh *pm) {
  // This function is only needed to delete the TOV solver data, which is stored inside
  // the dynamically allocated TOVParams object.
  if (ptov_params != nullptr) {
    delete ptov_params;
  }
  if (ptf != nullptr) {   // <problem> test_flow
    delete ptf;
    ptf = nullptr;
  }
  cfc::KerrTorusFinalize();
}

// History function
void TOVHistory(HistoryData *pdata, Mesh *pm) {
  cfc::KerrV4Diag(pm);   // K-007 W5: inert unless <cfc> kerr_v4_dt > 0; no hst columns
  // Select the number of outputs and create labels for them.
  pdata->nhist = 2;
  pdata->label[0] = "rho-max";
  pdata->label[1] = "alpha-min";
  // Comoving gauge (<cfc> frame_vel*/frame_accel*): append xidot(t) and xi(t), so
  // diagnostics can map grid positions/shift back to the BH frame
  // (x = x' + X, beta = beta' - xidot). Absent otherwise: hst format unchanged.
  cfc::CFC *pcfc_ = pm->pmb_pack->pcfc;
  const bool frame_cols = (pcfc_ != nullptr) && pcfc_->FrameShiftEnabled();
  Real de_stats[4];
  const bool de_cols = (pm->pmb_pack->pdyngr != nullptr) &&
                       pm->pmb_pack->pdyngr->GetDualEnergyStats(de_stats);
  if (frame_cols) {
    pdata->nhist = 8;
    pdata->label[2] = "frame_vel_x1";
    pdata->label[3] = "frame_vel_x2";
    pdata->label[4] = "frame_vel_x3";
    pdata->label[5] = "frame_disp_x1";
    pdata->label[6] = "frame_disp_x2";
    pdata->label[7] = "frame_disp_x3";
  }
  // Phase 2 M2 controller: the tracked gas's grid velocity V', mass and centroid offset
  // from the target (the test-2 diagnostics: V' ~ 0 means the star is pinned)
  const bool ctrl_cols = frame_cols && pcfc_->FrameController();
  if (ctrl_cols) {
    pdata->label[8] = "fc_vg_x1"; pdata->label[9] = "fc_vg_x2";
    pdata->label[10] = "fc_vg_x3"; pdata->label[11] = "fc_mass";
    pdata->label[12] = "fc_offset";
    pdata->nhist = 13;
  }
  if (de_cols) {
    // dual energy (item 70): summed over ranks like every history column
    int b = pdata->nhist;
    pdata->label[b] = "de-ndense"; pdata->label[b+1] = "de-nentropy";
    pdata->label[b+2] = "de-dE"; pdata->label[b+3] = "de-dE-total";
    pdata->nhist += 4;
  }
  // R-255 item 6 (namespace hist_flux): after every other column
  const int hf_b = pdata->nhist;
  if (hist_flux.ncol > 0) {
    int c = hf_b;
    if (hist_flux.r[0] > 0.0) pdata->label[c++] = "mdot_in_r1";
    if (hist_flux.r[1] > 0.0) pdata->label[c++] = "mdot_in_r2";
    if (hist_flux.rm > 0.0) pdata->label[c++] = "mass_in_rm";
    pdata->nhist = c;
  }

  // capture class variables for kernel
  auto &w0_ = pm->pmb_pack->pmhd->w0;
  auto &adm = pm->pmb_pack->padm->adm;

  // loop over all MeshBlocks in this pack
  auto &indcs = pm->pmb_pack->pmesh->mb_indcs;
  int is = indcs.is; int nx1 = indcs.nx1;
  int js = indcs.js; int nx2 = indcs.nx2;
  int ks = indcs.ks; int nx3 = indcs.nx3;
  const int nmkji = (pm->pmb_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji = nx2*nx1;
  // Kokkos::Max/Min overwrite these with their own reduction identities regardless,
  // but they were previously swapped (each seeded with the OTHER's identity) --
  // written correctly here.
  Real rho_max = std::numeric_limits<Real>::lowest();
  Real alpha_min = std::numeric_limits<Real>::max();
  Kokkos::parallel_reduce("TOVHistSums",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &mb_max, Real &mb_alp_min) {
    // compute n,k,j,i indices of thread
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;

    mb_max = fmax(mb_max, w0_(m,IDN,k,j,i));
    mb_alp_min = fmin(mb_alp_min, adm.alpha(m, k, j, i));
  }, Kokkos::Max<Real>(rho_max), Kokkos::Min<Real>(alpha_min));

  // Currently AthenaK only supports MPI_SUM operations between ranks, but we need MPI_MAX
  // and MPI_MIN operations instead. This is a cheap hack to make it work as intended.
#if MPI_PARALLEL_ENABLED
  if (global_variable::my_rank == 0) {
    MPI_Reduce(MPI_IN_PLACE, &rho_max, 1, MPI_ATHENA_REAL, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(MPI_IN_PLACE, &alpha_min, 1, MPI_ATHENA_REAL, MPI_MIN, 0, MPI_COMM_WORLD);
  } else {
    // Non-root: sendbuf/recvbuf must not alias (only MPI_IN_PLACE, root-side,
    // may reuse the same buffer) -- send into a separate throwaway.
    Real rho_max_out, alpha_min_out;
    MPI_Reduce(&rho_max, &rho_max_out, 1, MPI_ATHENA_REAL, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&alpha_min, &alpha_min_out, 1, MPI_ATHENA_REAL, MPI_MIN, 0,
               MPI_COMM_WORLD);
    rho_max = 0.;
    alpha_min = 0.;
  }
#endif

  // store data in hdata array
  pdata->hdata[0] = rho_max;
  pdata->hdata[1] = alpha_min;
  if (frame_cols) {
    // history columns are MPI_SUM-reduced across ranks: only rank 0 contributes
    Real xd[3], x[3];
    pcfc_->FrameVel(pm->time, xd);
    pcfc_->FrameDisp(pm->time, x);
    bool root = (global_variable::my_rank == 0);
    for (int a = 0; a < 3; ++a) {
      pdata->hdata[2 + a] = root ? xd[a] : 0.0;
      pdata->hdata[5 + a] = root ? x[a] : 0.0;
    }
    if (ctrl_cols) {
      const Real *fm = pcfc_->FrameMeasurement();
      for (int a = 0; a < 5; ++a) { pdata->hdata[8 + a] = root ? fm[a] : 0.0; }
    }
  }
  if (de_cols) {
    int b = hf_b - 4;
    for (int a = 0; a < 4; ++a) { pdata->hdata[b + a] = de_stats[a]; }
  }
  if (hist_flux.ncol > 0) {   // per-rank partial sums; the history output sums the ranks
    auto &u0_ = pm->pmb_pack->pmhd->u0;
    auto &size = pm->pmb_pack->pmb->mb_size;
    Real xb[3];
    pcfc_->BHPosition(pm->time, xb);
    const Real *fv = pm->pmb_pack->padm->frame_vel_u;
    const Real bx = xb[0], by = xb[1], bz = xb[2], f0 = fv[0], f1 = fv[1], f2 = fv[2];
    const Real r1 = hist_flux.r[0], r2 = hist_flux.r[1], rm = hist_flux.rm;
    const Real hdr = 0.5*hist_flux.dr;
    Real q1 = 0.0, q2 = 0.0, q3 = 0.0;
    Kokkos::parallel_reduce("TOVHistFlux", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, Real &a1, Real &a2, Real &a3) {
      int m = (idx)/nkji;
      int k = (idx - m*nkji)/nji;
      int j = (idx - m*nkji - k*nji)/nx1;
      int i = (idx - m*nkji - k*nji - j*nx1) + is;
      k += ks;
      j += js;
      const Real x = CellCenterX(i - is, nx1, size.d_view(m).x1min, size.d_view(m).x1max) - bx;
      const Real y = CellCenterX(j - js, nx2, size.d_view(m).x2min, size.d_view(m).x2max) - by;
      const Real z = CellCenterX(k - ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max) - bz;
      const Real r = sqrt(x*x + y*y + z*z);
      const bool s1 = (r1 > 0.0 && r >= r1 - hdr && r < r1 + hdr);
      const bool s2 = (r2 > 0.0 && r >= r2 - hdr && r < r2 + hdr);
      const bool s3 = (rm > 0.0 && r < rm);
      if (!(s1 || s2 || s3)) return;
      const Real dm = u0_(m, IDN, k, j, i)*size.d_view(m).dx1*size.d_view(m).dx2*
                      size.d_view(m).dx3;
      if (s3) a3 += dm;
      if (!(s1 || s2) || !(r > 0.0)) return;
      const Real ux = w0_(m, IVX, k, j, i), uy = w0_(m, IVY, k, j, i), uz = w0_(m, IVZ, k, j, i);
      const Real usq = adm.g_dd(m,0,0,k,j,i)*ux*ux + adm.g_dd(m,1,1,k,j,i)*uy*uy
                     + adm.g_dd(m,2,2,k,j,i)*uz*uz
                     + 2.0*(adm.g_dd(m,0,1,k,j,i)*ux*uy + adm.g_dd(m,0,2,k,j,i)*ux*uz
                            + adm.g_dd(m,1,2,k,j,i)*uy*uz);
      const Real aw = adm.alpha(m,k,j,i)/sqrt(1.0 + usq);
      const Real vx = aw*ux - (adm.beta_u(m,0,k,j,i) - f0);
      const Real vy = aw*uy - (adm.beta_u(m,1,k,j,i) - f1);
      const Real vz = aw*uz - (adm.beta_u(m,2,k,j,i) - f2);
      const Real vr = (vx*x + vy*y + vz*z)/r;
      if (s1) a1 -= dm*vr;
      if (s2) a2 -= dm*vr;
    }, Kokkos::Sum<Real>(q1), Kokkos::Sum<Real>(q2), Kokkos::Sum<Real>(q3));
    int c = hf_b;
    if (r1 > 0.0) pdata->hdata[c++] = q1/hist_flux.dr;
    if (r2 > 0.0) pdata->hdata[c++] = q2/hist_flux.dr;
    if (rm > 0.0) pdata->hdata[c++] = q3;
  }
}

