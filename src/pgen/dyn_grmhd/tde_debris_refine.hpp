#ifndef PGEN_DYN_GRMHD_TDE_DEBRIS_REFINE_HPP_
#define PGEN_DYN_GRMHD_TDE_DEBRIS_REFINE_HPP_
//========================================================================================
// TDE debris refinement criterion (<problem> amr_condition = tde_debris), research R-050
// (athenak_tde_project research/notes/NEXT_TASKS_R050.md B1, DEBRIS_REFINEMENT_DESIGN.md
// §3). Included only by dyngr_tov.cpp. TDERefineTracker (tde_track) is untouched.
//
// Every density threshold is ABSOLUTE, a fraction of rho_ref (<problem> amr_rho_ref,
// default the TOV central density <problem> rhoc) -- no global rho_max is used, so a
// surviving remnant no longer pins the cut. Per MeshBlock the target level is the max of
//   1. core:   block max rho > rho_A = amr_core_frac*rho_ref        -> amr_level_core
//   2. ladder: per cell rho_F < rho <= rho_A (rho_F = amr_rho_floor_frac*rho_ref),
//              L = L_core - ceil(ln(rho_A/rho)/ln f_L), f_L = amr_ladder_factor,
//              floored at amr_level_floor (one level per factor f_L in density)
//   3. width:  cells with rho > rho_F whose 6 face neighbours are all > rho_F (the gate:
//              l -> 0 at a free surface), l = rho/|grad rho| (centred differences),
//              smallest L with dx_L <= l/N_H, N_H = amr_width_cells, capped at
//              amr_level_stream (N_H = 0 disables)
//   4. Jeans:  rho > rho_F, lambda_J = c_s sqrt(pi/rho), c_s^2 = Gamma P/(rho h); smallest
//              L with dx_L <= lambda_J/N_J, N_J = amr_jeans_cells, capped at L_core
//              (N_J = 0 disables)
//   5. BH box: exactly tde_track's (amr_radius_bh/amr_level_bh, optional fine box)
// Hysteresis: want_ref uses the thresholds above, want_deref relaxed ones (densities times
// amr_deref_factor < 1, N_H and N_J divided by it, so want_deref >= want_ref). Flag +1 if level <
// want_ref; -1 if level > want_deref AND the block has sat at its level for >=
// amr_min_residence fine steps (R-301: = cycles without LTS; a window counts F_sync under LTS);
// else 0. Residence (C-233): the first check at which each
// (lx1, lx2, lx3, level) existed, kept for EVERY block of the mesh on every rank (each rank
// replays the same global block list, so the map is identical on all ranks and a block that
// migrates ranks keeps its count; before C-233 it was per rank and migration restarted it),
// and saved in the restart (<problem> amr_residence_state, TDEDebrisSaveResidence): a
// restart continues the counts, so its flags are the continuous run's. A restart without the
// key (older files), or whose block list differs from the one saved (an R1 embed), starts
// every count at its first check, as before.
// Cells at/below rho_F never request refinement (this replaces tde_track's rho_max
// corruption guard); non-finite cells are skipped, with a one-time warning.
// Binding-aware policy (R-257 item 3(ii), user-approved 2026-11-12; <problem> amr_bind_policy,
// default false = bitwise the criterion above). Per cell with rho > rho_F (scaled as above
// for de-refinement), the Killing energy E = alpha W - (beta'^i - xidot^i) u_i - 1 (BH frame;
// beta' the stored shift, which carries xidot = padm->frame_vel_u; u_i = gamma_ij u~^j, u~ the
// primitive velocity; tde_dmde.cells' definition) and r = |x - x_BH(t)| replace the ladder,
// width and Jeans wants of that cell:
//   unbound, E > amr_bind_eunb, and r > amr_bind_r_unb: amr_bind_lev_unb1 for r < amr_bind_r_unb2,
//     else amr_bind_lev_unb2 (no width rule); unbound with r <= amr_bind_r_unb: unchanged;
//   bound, r < amr_bind_r_zone: amr_level_stream;
//   bound, r >= amr_bind_r_zone: max(width rule with N = amr_bind_width_cells capped at
//     amr_level_stream, amr_bind_lev_min).
// The core criterion (block max rho > rho_A) and the BH box are unchanged.
// amr_dryrun = true: the mesh follows tde_track, and tde_debris only computes and logs
// what it would request (sizing on real runs). Diagnostics every amr_diag_ncycle cycles.
//========================================================================================

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct TDEDebrisParams {
  Real rho_ref;               // amr_rho_ref (default <problem> rhoc)
  Real core_frac, floor_frac; // rho_A/rho_ref, rho_F/rho_ref
  Real ladder_factor;         // f_L
  bool ladder;
  Real width_cells, jeans_cells;  // N_H, N_J (0 disables)
  int lev_core, lev_floor, lev_stream;
  Real deref_factor;
  int min_residence;
  int fine_per_cycle = 1;   // R-301: fine steps per driver cycle (1; F_sync under LTS)
  bool dryrun;
  int diag_ncycle;
  Real gamma;                 // ideal-gas Gamma for the Jeans length
  bool bind;                  // amr_bind_policy (R-257 item 3(ii))
  Real bind_eunb, bind_r_unb, bind_r_unb2, bind_r_zone, bind_width_cells;
  int bind_lev_unb1, bind_lev_unb2, bind_lev_min;
  // R-306 (user 2026-12-07: "keep a fine hole if the debris falls straight into that coarse
  // region (or accretion directly on BH)"): <problem> amr_bh_debris (default false). When on,
  // the hole box (amr_radius_bh) is held at amr_level_bh_debris (default 5) instead of
  // amr_level_bh while debris is near the hole: trigger (a) max rho within amr_bh_debris_rwatch
  // (default 2 amr_radius_bh) of the hole >= amr_bh_debris_rho (default 1e-10 amr_rho_ref), or
  // (b) the hole's mass growth rate dM_BH/dt >= amr_bh_debris_dmrate (default 0 = off).
  // Release only after both have stayed below 1/10 of their thresholds for
  // amr_bh_debris_release (default 50 M); the existing residence rule then applies.
  bool bhdeb = false;
  int lev_bh_debris = 5;
  Real bhdeb_rwatch = 4.0, bhdeb_rho = 0.0, bhdeb_dmrate = 0.0, bhdeb_release = 50.0;
};
TDEDebrisParams tde_deb;
// amr_bh_debris state (global scalars, identical on all ranks); saved in the restart as
// <problem> amr_bh_debris_state = "active t_quiet mbh_last t_last" (written only when on)
bool tde_bhdeb_active = false;
Real tde_bhdeb_t_quiet = -1.0;   // time since which both triggers < 1/10 threshold (-1: not quiet)
Real tde_bhdeb_mbh_last = -1.0, tde_bhdeb_t_last = -1.0;
std::string tde_bhdeb_rst_state;

// amr_abs_cut (R-315, user 2026-12-11; default off): the no-remnant absolute density floor for
// tde_track's cuts. Once latched, each cut is max(frac*rho_max, rho_abs) (refine) and
// max(deref_frac*rho_max, rho_abs*deref_frac/frac) (hold), for the debris level and the fine
// level separately, so the refined region stops growing as rho_max falls with no remnant.
// The switch: at each tde_lag row (TDELag, exact global sums: the same on every rank) with
// t >= amr_abs_tmin, a hit is M_bound_Hill < amr_abs_mbound or rH_status == 2 (no Hill root);
// amr_abs_nconsec consecutive hits latch it on for the rest of the run. [M, c340 P32: after
// t_p + 178 a spurious Hill root of ~1e-6 M* at r_H ~ 0.03 M makes status 0 on 98 % of rows,
// with M_bound_Hill = 0, so status alone would not hold.] Needs a tde_lag output. State in
// the restart: <problem> amr_abs_cut_state = "active count t_on t_last" (a key no deck sets,
// C-325); a tde_lag row repeated at a restart (same time) is counted once.
struct TDEAbsCutParams {
  bool on = false;
  Real rho_abs = 0.0, rho_abs_fine = 0.0, tmin = 0.0, mbound = 0.0;
  int nconsec = 2;
};
TDEAbsCutParams tde_abs;
bool tde_abs_active = false;
int tde_abs_count = 0;
Real tde_abs_t_on = -1.0;
Real tde_abs_t_last = -1.0;   // the last row counted: a row repeated at a restart counts once

void TDEAbsCutReadParams(ParameterInput *pin) {
  tde_abs.on = pin->DoesParameterExist("problem", "amr_abs_cut") &&
               pin->GetBoolean("problem", "amr_abs_cut");
  if (!tde_abs.on) return;
  auto need = [&](const char *k) {
    if (!pin->DoesParameterExist("problem", k)) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "amr_abs_cut = true needs <problem> " << k << std::endl;
      std::exit(EXIT_FAILURE);
    }
    return pin->GetReal("problem", k);
  };
  tde_abs.rho_abs = need("amr_abs_rho");
  tde_abs.rho_abs_fine = pin->DoesParameterExist("problem", "amr_abs_rho_fine") ?
                         pin->GetReal("problem", "amr_abs_rho_fine") : tde_abs.rho_abs;
  tde_abs.tmin = need("amr_abs_tmin");
  tde_abs.mbound = need("amr_abs_mbound");
  tde_abs.nconsec = pin->DoesParameterExist("problem", "amr_abs_nconsec") ?
                    pin->GetInteger("problem", "amr_abs_nconsec") : 2;
  // the fine cut nests inside the debris cut (TDERefineTracker's buffer list relies on it)
  if (!(tde_abs.rho_abs > 0.0) || tde_abs.rho_abs_fine < tde_abs.rho_abs ||
      tde_abs.nconsec < 1) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "amr_abs_cut needs amr_abs_rho > 0, amr_abs_rho_fine >= amr_abs_rho and "
              << "amr_abs_nconsec >= 1" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // the switch is fed by the tde_lag reduction: one red output must list it
  bool lag = false;
  for (auto it = pin->block.begin(); it != pin->block.end(); ++it) {
    if (it->block_name.compare(0, 6, "output") != 0) continue;
    if (pin->DoesParameterExist(it->block_name, "file_type") &&
        pin->GetString(it->block_name, "file_type") == "red" &&
        pin->DoesParameterExist(it->block_name, "variable") &&
        pin->GetString(it->block_name, "variable").find("tde_lag") != std::string::npos) {
      lag = true;
    }
  }
  if (!lag) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "amr_abs_cut needs an <output> with file_type = red listing tde_lag" << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

// called by TDELag on every rank with the row's exact global values
void TDEAbsCutUpdate(const Real t, const int status, const Real mbound) {
  if (!tde_abs.on || tde_abs_active) return;
  if (t <= tde_abs_t_last) return;
  tde_abs_t_last = t;
  if (t < tde_abs.tmin) { tde_abs_count = 0; return; }
  const bool hit = (status == 2) || (mbound < tde_abs.mbound);
  tde_abs_count = hit ? tde_abs_count + 1 : 0;
  if (tde_abs_count >= tde_abs.nconsec) {
    tde_abs_active = true;
    tde_abs_t_on = t;
  }
  if (global_variable::my_rank == 0 && (hit || tde_abs_active)) {
    std::cout << std::setprecision(10) << "tde_abscut time=" << t << " rH_status=" << status
              << " M_bound_Hill=" << mbound << " (thr " << tde_abs.mbound << ") hits="
              << tde_abs_count << "/" << tde_abs.nconsec;
    if (tde_abs_active) {
      std::cout << " SWITCH ON rho_abs=" << tde_abs.rho_abs << " rho_abs_fine="
                << tde_abs.rho_abs_fine;
    }
    std::cout << std::setprecision(6) << std::endl;
  }
}

void TDEAbsCutSave(ParameterInput *pin) {
  if (!tde_abs.on) return;
  std::ostringstream os;
  os << std::setprecision(17) << (tde_abs_active ? 1 : 0) << " " << tde_abs_count << " "
     << tde_abs_t_on << " " << tde_abs_t_last;
  pin->SetString("problem", "amr_abs_cut_state", os.str());
}

void TDEAbsCutStage(ParameterInput *pin, bool restart) {
  if (!(restart && tde_abs.on && pin->DoesParameterExist("problem", "amr_abs_cut_state"))) return;
  std::istringstream is(pin->GetString("problem", "amr_abs_cut_state"));
  int a = 0;
  is >> a >> tde_abs_count >> tde_abs_t_on >> tde_abs_t_last;
  tde_abs_active = (a != 0);
  if (global_variable::my_rank == 0) {
    std::cout << "tde_abscut restored from the restart: active=" << a << " hits="
              << tde_abs_count << " t_on=" << tde_abs_t_on << " t_last=" << tde_abs_t_last
              << std::endl;
  }
}

// residence (C-233): key (lx1, lx2, lx3, level) -> the first check at which it existed, on the
// fine-step clock tde_deb_clock (R-301): the clock advances by fine_per_cycle per driver cycle
// between checks, so with F = 1 (no LTS) it equals pmesh->ncycle and every count is the cycle
// count of C-233 exactly; under LTS (a driver cycle = one window of F_sync fine steps) the
// residence is counted in fine steps.
std::map<std::array<int, 4>, int> tde_deb_first_seen;
long tde_deb_clock = 0;          // the fine-step clock at the last check
int tde_deb_clock_cycle = -1;    // pmesh->ncycle at the last check (-1: not started)
// a restart's saved residence, applied at the first check (the mesh is complete then)
std::string tde_deb_rst_state;

// order-dependent hash of the mesh's block list (gid order), to match a saved state to its mesh
uint64_t TDEDebrisTreeHash(const Mesh *pm) {
  uint64_t h = 1469598103934665603ULL;   // FNV-1a over the 4 ints of each block
  for (int g = 0; g < pm->nmb_total; ++g) {
    const LogicalLocation &ll = pm->lloc_eachmb[g];
    const int v[4] = {ll.lx1, ll.lx2, ll.lx3, ll.level};
    for (int q = 0; q < 4; ++q) {
      uint64_t x = static_cast<uint32_t>(v[q]);
      for (int b = 0; b < 4; ++b) { h ^= (x >> (8*b)) & 0xffULL; h *= 1099511628211ULL; }
    }
  }
  return h;
}

// apply a staged restart state to tde_deb_first_seen (first check after the restart)
void TDEDebrisApplyResidence(const Mesh *pm) {
  std::stringstream ss(tde_deb_rst_state);
  tde_deb_rst_state.clear();
  std::string tok;
  long ncyc = -1, nmb = -1, minres = -1, clk = -1;
  unsigned long long hash = 0;
  std::getline(ss, tok, ';');
  // v1 (C-233): "v1 ncycle nmb minres hash", entries in cycles = fine steps (F = 1 when written);
  // v2 (R-301, written only when F > 1): "v2 ncycle clock nmb minres hash", entries on the clock
  bool ok = false;
  if (std::sscanf(tok.c_str(), "v1 %ld %ld %ld %llx", &ncyc, &nmb, &minres, &hash) == 4) {
    clk = ncyc; ok = true;
  } else if (std::sscanf(tok.c_str(), "v2 %ld %ld %ld %ld %llx", &ncyc, &clk, &nmb, &minres,
                         &hash) == 5) {
    ok = true;
  }
  if (!ok) {
    if (global_variable::my_rank == 0)
      std::cout << "### WARNING tde_debris: amr_residence_state unreadable; every residence "
                << "starts now (not bitwise continuous)" << std::endl;
    return;
  }
  if (nmb != pm->nmb_total || hash != TDEDebrisTreeHash(pm)) {
    if (global_variable::my_rank == 0)
      std::cout << "tde_debris: amr_residence_state was saved for another block list (" << nmb
                << " blocks vs " << pm->nmb_total << "; an R1 embed?): every residence "
                << "starts now" << std::endl;
    return;
  }
  // listed: young blocks (c0) and blocks created by the last regrid (c0 = -1: not yet seen);
  // unlisted: resident >= minres cycles at the save
  std::map<std::array<int, 4>, int> listed;
  while (std::getline(ss, tok, ';')) {
    int k[5];
    if (std::sscanf(tok.c_str(), "%d,%d,%d,%d,%d", &k[0], &k[1], &k[2], &k[3], &k[4]) == 5)
      listed[{k[0], k[1], k[2], k[3]}] = k[4];
  }
  tde_deb_first_seen.clear();
  for (int g = 0; g < pm->nmb_total; ++g) {
    const LogicalLocation &ll = pm->lloc_eachmb[g];
    const std::array<int, 4> key = {ll.lx1, ll.lx2, ll.lx3, ll.level};
    auto it = listed.find(key);
    if (it == listed.end()) {
      tde_deb_first_seen[key] = static_cast<int>(clk - minres);
    } else if (it->second >= 0) {
      tde_deb_first_seen[key] = it->second;
    }
  }
  // the clock continues from the saved value (ages kept in fine steps whatever F is now)
  tde_deb_clock = clk;
  tde_deb_clock_cycle = static_cast<int>(ncyc);
  if (global_variable::my_rank == 0)
    std::cout << "tde_debris: residence restored for " << pm->nmb_total << " blocks ("
              << listed.size() << " listed) from cycle " << ncyc << " (clock " << clk
              << ", F = " << tde_deb.fine_per_cycle << ")" << std::endl;
}

// criterion ids for the diagnostics (want_ref attribution, ties in this order)
enum TDEDebCrit {kDebCore = 0, kDebLadder = 1, kDebWidth = 2, kDebJeans = 3, kDebBH = 4,
                 kDebNone = 5, kDebNCrit = 6};

// the BH-frame Killing energy per unit rest mass, E = -u_t - 1 = alpha W - (beta'^i - xidot^i)
// u_i - 1 (tde_dmde.cells; the stored shift beta' carries xidot = padm->frame_vel_u)
template <typename AdmT, typename WT>
KOKKOS_INLINE_FUNCTION
Real TDEBindEnergy(const AdmT &adm, const WT &w0_, const int m, const int k, const int j,
                   const int i, const Real f0, const Real f1, const Real f2) {
  const Real ux = w0_(m,IVX,k,j,i), uy = w0_(m,IVY,k,j,i), uz = w0_(m,IVZ,k,j,i);
  const Real gxx = adm.g_dd(m,0,0,k,j,i), gxy = adm.g_dd(m,0,1,k,j,i);
  const Real gxz = adm.g_dd(m,0,2,k,j,i), gyy = adm.g_dd(m,1,1,k,j,i);
  const Real gyz = adm.g_dd(m,1,2,k,j,i), gzz = adm.g_dd(m,2,2,k,j,i);
  const Real lx = gxx*ux + gxy*uy + gxz*uz;
  const Real ly = gxy*ux + gyy*uy + gyz*uz;
  const Real lz = gxz*ux + gyz*uy + gzz*uz;
  const Real w = sqrt(1.0 + lx*ux + ly*uy + lz*uz);
  return adm.alpha(m,k,j,i)*w - ((adm.beta_u(m,0,k,j,i) - f0)*lx
         + (adm.beta_u(m,1,k,j,i) - f1)*ly + (adm.beta_u(m,2,k,j,i) - f2)*lz) - 1.0;
}

// per-cell target levels (-1: none) for one set of thresholds (scale s = 1 refine,
// s = amr_deref_factor de-refine). gate = all 6 face neighbours above rho_F.
KOKKOS_INLINE_FUNCTION
void TDEDebrisCellWant(const Real rho, const Real prs, const Real grad, const bool gate,
                       const Real rho_a, const Real rho_f, const Real lnf, const bool ladder,
                       const int lcore, const int lfloor, const int lstream,
                       const Real nh, const Real nj, const Real dx_root, const Real gam,
                       int &l_lad, int &l_wid, int &l_jea) {
  l_lad = -1; l_wid = -1; l_jea = -1;
  if (!(rho > rho_f)) return;
  if (ladder && rho <= rho_a) {
    int l = lcore - static_cast<int>(ceil(log(rho_a/rho)/lnf));
    l_lad = (l > lfloor) ? l : lfloor;
  }
  if (nh > 0.0 && gate && grad > 0.0) {
    const Real ell = rho/grad;
    int l = static_cast<int>(ceil(log2(nh*dx_root/ell)));
    l = (l < 0) ? 0 : l;
    l_wid = (l < lstream) ? l : lstream;
  }
  if (nj > 0.0 && prs > 0.0) {
    const Real h = 1.0 + gam/(gam - 1.0)*prs/rho;
    const Real lam = sqrt(gam*prs/(rho*h))*sqrt(M_PI/rho);
    int l = static_cast<int>(ceil(log2(nj*dx_root/lam)));
    l = (l < 0) ? 0 : l;
    l_jea = (l < lcore) ? l : lcore;
  }
}

// per-block reductions: [0] max rho, then {ladder, width, jeans} want for refine (1..3)
// and de-refine (4..6), [7] number of non-finite cells; with amr_bind_policy also
// [8..10] the refine pass's cell counts: unbound coarsened, bound in the zone, bound beyond
constexpr int kDebNRed = 8;
constexpr int kDebNRedBind = 11;

// the binding-aware policy's level for one cell (-1: not a policy cell, keep the
// ladder/width/Jeans wants). sc = 1 refine, amr_deref_factor de-refine (N/sc as above).
KOKKOS_INLINE_FUNCTION
int TDEBindCellWant(const Real e, const Real r, const Real rho, const Real grad,
                    const bool gate, const Real nb, const Real dx_root, const int lstream,
                    const Real eunb, const Real r_unb, const Real r_unb2, const Real r_zone,
                    const int lu1, const int lu2, const int lmin, int &cls) {
  cls = -1;
  if (e > eunb) {
    if (!(r > r_unb)) return -1;
    cls = 0;
    return (r < r_unb2) ? lu1 : lu2;
  }
  if (r < r_zone) { cls = 1; return lstream; }
  cls = 2;
  int l = lmin;
  if (nb > 0.0 && gate && grad > 0.0) {
    int lw = static_cast<int>(ceil(log2(nb*dx_root*grad/rho)));
    lw = (lw < lstream) ? lw : lstream;
    l = (lw > l) ? lw : l;
  }
  return l;
}

void TDEDebrisBlockWants(MeshBlockPack *pmbp, const TDEDebrisParams &p,
                         HostArray2D<Real> &out) {
  Mesh *pmesh = pmbp->pmesh;
  auto &w0_ = pmbp->pmhd->w0;
  auto &indcs = pmesh->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nkji = nx3*nx2*nx1, nji = nx2*nx1;
  const int nmb = pmbp->nmb_thispack;
  const Real dx_root = pmesh->mesh_size.dx1;
  const Real rho_a = p.core_frac*p.rho_ref, rho_f = p.floor_frac*p.rho_ref;
  const Real s = p.deref_factor;
  const Real lnf = log(p.ladder_factor);
  const bool ladder = p.ladder;
  const int lcore = p.lev_core, lfloor = p.lev_floor, lstream = p.lev_stream;
  const Real nh = p.width_cells, nj = p.jeans_cells, gam = p.gamma;
  // binding-aware policy (off: nred = kDebNRed and the lambda below is the original)
  const bool bind = p.bind;
  const int nred = bind ? kDebNRedBind : kDebNRed;
  const Real eunb = p.bind_eunb, r_unb = p.bind_r_unb, r_unb2 = p.bind_r_unb2;
  const Real r_zone = p.bind_r_zone, nb = p.bind_width_cells;
  const int lu1 = p.bind_lev_unb1, lu2 = p.bind_lev_unb2, lmin = p.bind_lev_min;
  Real xb[3] = {0.0, 0.0, 0.0}, fv[3] = {0.0, 0.0, 0.0};
  if (bind) {
    pmbp->pcfc->BHPosition(pmesh->time, xb);
    for (int a = 0; a < 3; ++a) fv[a] = pmbp->padm->frame_vel_u[a];
  }
  const Real bx = xb[0], by = xb[1], bz = xb[2], f0 = fv[0], f1 = fv[1], f2 = fv[2];
  auto &adm = pmbp->padm->adm;

  DvceArray2D<Real> red("tde_debris_red", nmb, nred);
  par_for_outer("TDEDebrisBlockWants", DevExeSpace(), 0, 0, 0, nmb-1,
  KOKKOS_LAMBDA(TeamMember_t tmember, const int m) {
    const Real dx = size.d_view(m).dx1, dy = size.d_view(m).dx2, dz = size.d_view(m).dx3;
    for (int q = 0; q < nred; ++q) {
      Real team_max = (q == 0) ? std::numeric_limits<Real>::lowest() : -1.0;
      Real team_sum = 0.0;
      if (q >= kDebNRed) {   // amr_bind_policy cell counts (refine thresholds)
        const int want_cls = q - kDebNRed;
        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tmember, nkji),
        [=](const int idx, Real &lsum) {
          const int k = idx/nji + ks, j = (idx%nji)/nx1 + js, i = idx%nx1 + is;
          const Real rho = w0_(m,IDN,k,j,i);
          if (!(rho > rho_f) || !Kokkos::isfinite(rho)) return;
          const Real x = CellCenterX(i - is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
          const Real y = CellCenterX(j - js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
          const Real z = CellCenterX(k - ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
          const Real r = sqrt(SQR(x - bx) + SQR(y - by) + SQR(z - bz));
          const Real e = TDEBindEnergy(adm, w0_, m, k, j, i, f0, f1, f2);
          int cls;
          TDEBindCellWant(e, r, rho, 0.0, false, 0.0, dx_root, lstream, eunb, r_unb, r_unb2,
                          r_zone, lu1, lu2, lmin, cls);
          if (cls == want_cls) lsum += 1.0;
        }, Kokkos::Sum<Real>(team_sum));
        Kokkos::single(Kokkos::PerTeam(tmember), [&]() { red(m, q) = team_sum; });
        continue;
      }
      if (q == kDebNRed - 1) {
        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tmember, nkji),
        [=](const int idx, Real &lsum) {
          const int k = idx/nji + ks, j = (idx%nji)/nx1 + js, i = idx%nx1 + is;
          if (!Kokkos::isfinite(w0_(m,IDN,k,j,i))) lsum += 1.0;
        }, Kokkos::Sum<Real>(team_sum));
        Kokkos::single(Kokkos::PerTeam(tmember), [&]() { red(m, q) = team_sum; });
        continue;
      }
      Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tmember, nkji),
      [=](const int idx, Real &lmax) {
        const int k = idx/nji + ks, j = (idx%nji)/nx1 + js, i = idx%nx1 + is;
        const Real rho = w0_(m,IDN,k,j,i);
        if (!Kokkos::isfinite(rho)) return;
        if (q == 0) { lmax = fmax(lmax, rho); return; }
        const Real sc = (q <= 3) ? 1.0 : s;
        const Real rf = sc*rho_f;
        if (!(rho > rf)) return;
        const Real prs = w0_(m,IPR,k,j,i);
        const Real rxp = w0_(m,IDN,k,j,i+1), rxm = w0_(m,IDN,k,j,i-1);
        const Real ryp = w0_(m,IDN,k,j+1,i), rym = w0_(m,IDN,k,j-1,i);
        const Real rzp = w0_(m,IDN,k+1,j,i), rzm = w0_(m,IDN,k-1,j,i);
        const bool gate = (rxp > rf) && (rxm > rf) && (ryp > rf) && (rym > rf) &&
                          (rzp > rf) && (rzm > rf);
        Real grad = 0.0;
        if (gate) {
          const Real gx = (rxp - rxm)/(2.0*dx), gy = (ryp - rym)/(2.0*dy);
          const Real gz = (rzp - rzm)/(2.0*dz);
          grad = sqrt(gx*gx + gy*gy + gz*gz);
          if (!Kokkos::isfinite(grad)) grad = 0.0;
        }
        int la, lw, lj;
        if (bind) {
          const Real x = CellCenterX(i - is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
          const Real y = CellCenterX(j - js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
          const Real z = CellCenterX(k - ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
          const Real r = sqrt(SQR(x - bx) + SQR(y - by) + SQR(z - bz));
          const Real e = TDEBindEnergy(adm, w0_, m, k, j, i, f0, f1, f2);
          int cls;
          const int lb = TDEBindCellWant(e, r, rho, grad, gate, nb/sc, dx_root, lstream, eunb,
                                         r_unb, r_unb2, r_zone, lu1, lu2, lmin, cls);
          if (cls >= 0) {   // a policy cell: its level replaces ladder/width/Jeans
            lmax = fmax(lmax, ((q - 1)%3 == 0) ? static_cast<Real>(lb) : -1.0);
            return;
          }
        }
        // de-refinement: the density thresholds are scaled DOWN (sc < 1, more cells qualify:
        // want_deref >= want_ref), but the resolution tests need MORE cells, N/sc, so that
        // the coarser level still holds >= N cells. sc*N (before R-140 item 9) gave
        // want_deref = want_ref - 1 at sc = 1/2: blocks at want_ref derefined after
        // amr_min_residence and were refined back (c130). sc = 1: N/1 = N exactly.
        TDEDebrisCellWant(rho, prs, grad, gate, sc*rho_a, rf, lnf, ladder, lcore, lfloor,
                          lstream, nh/sc, nj/sc, dx_root, gam, la, lw, lj);
        const int c = (q - 1)%3;
        const int l = (c == 0) ? la : ((c == 1) ? lw : lj);
        lmax = fmax(lmax, static_cast<Real>(l));
      }, Kokkos::Max<Real>(team_max));
      Kokkos::single(Kokkos::PerTeam(tmember), [&]() { red(m, q) = team_max; });
    }
  });
  auto red_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), red);
  out = HostArray2D<Real>("tde_debris_red_h", nmb, nred);
  for (int m = 0; m < nmb; ++m)
    for (int q = 0; q < nred; ++q) out(m, q) = red_h(m, q);
}

//! \fn void TDERefineDebris(MeshBlockPack *pmbp)
//! \brief the tde_debris criterion (header comment). In dry-run mode the flags are only
//! logged; the caller has already set the mesh's flags with TDERefineTracker.
// amr_bh_debris (R-306 item 3; user 2026-12-07): the hole level for this AMR check, shared by
// tde_track (TDERefineTracker, the production criterion) and tde_debris. The triggers are exact
// global scalars (a max over cells, and M_BH from the CFC puncture), identical on all ranks, so
// every rank decides the same level. Returns amr_level_bh when the key is off.
int TDEBhDebLevel(MeshBlockPack *pmbp, const Real xbh[3], const int diag_ncycle) {
  if (!tde_deb.bhdeb) return tde_ref.lev_bh;
  Mesh *pmesh = pmbp->pmesh;
  auto &size = pmbp->pmb->mb_size;
  const int nmb = pmbp->nmb_thispack;
  int lev_bh_now = tde_ref.lev_bh;
  if (!tde_bhdeb_rst_state.empty()) {
    std::istringstream is(tde_bhdeb_rst_state);
    int a = 0; is >> a >> tde_bhdeb_t_quiet >> tde_bhdeb_mbh_last >> tde_bhdeb_t_last;
    tde_bhdeb_active = (a != 0);
    tde_bhdeb_rst_state.clear();
  }
  auto &w0_ = pmbp->pmhd->w0;
  auto &indcs = pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nkji = nx3*nx2*nx1, nji = nx2*nx1;
  const Real rw2 = SQR(tde_deb.bhdeb_rwatch);
  const Real bx = xbh[0], by = xbh[1], bz = xbh[2];
  Real rmax = 0.0;
  Kokkos::parallel_reduce("tde_bhdeb_rho", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
  KOKKOS_LAMBDA(const int idx, Real &mx) {
    const int m = idx/nkji;
    const int k = (idx - m*nkji)/nji;
    const int j = (idx - m*nkji - k*nji)/nx1;
    const int i = idx - m*nkji - k*nji - j*nx1;
    const Real x = CellCenterX(i, nx1, size.d_view(m).x1min, size.d_view(m).x1max) - bx;
    const Real y = CellCenterX(j, nx2, size.d_view(m).x2min, size.d_view(m).x2max) - by;
    const Real z = CellCenterX(k, nx3, size.d_view(m).x3min, size.d_view(m).x3max) - bz;
    if (x*x + y*y + z*z >= rw2) return;
    const Real r = w0_(m, IDN, k + ks, j + js, i + is);
    if (r > mx) mx = r;   // NaN never wins
  }, Kokkos::Max<Real>(rmax));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &rmax, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  Real rate = 0.0;
  const Real tnow = pmesh->time;
  if (pmbp->pcfc != nullptr) {
    const Real mbh = pmbp->pcfc->puncture_mass_;
    if (tde_bhdeb_t_last >= 0.0 && tnow > tde_bhdeb_t_last) {
      rate = (mbh - tde_bhdeb_mbh_last)/(tnow - tde_bhdeb_t_last);
    }
    tde_bhdeb_mbh_last = mbh; tde_bhdeb_t_last = tnow;
  }
  const bool on_a = rmax >= tde_deb.bhdeb_rho;
  const bool on_b = (tde_deb.bhdeb_dmrate > 0.0) && (rate >= tde_deb.bhdeb_dmrate);
  const bool loud = (rmax >= 0.1*tde_deb.bhdeb_rho) ||
                    ((tde_deb.bhdeb_dmrate > 0.0) && (rate >= 0.1*tde_deb.bhdeb_dmrate));
  const bool was = tde_bhdeb_active;
  if (loud) {
    tde_bhdeb_t_quiet = -1.0;
  } else if (tde_bhdeb_t_quiet < 0.0) {
    tde_bhdeb_t_quiet = tnow;
  }
  if (on_a || on_b) {
    tde_bhdeb_active = true;
  } else if (tde_bhdeb_active && tde_bhdeb_t_quiet >= 0.0 &&
             tnow - tde_bhdeb_t_quiet >= tde_deb.bhdeb_release) {
    tde_bhdeb_active = false;
  }
  if (tde_bhdeb_active) lev_bh_now = std::max(tde_ref.lev_bh, tde_deb.lev_bh_debris);
  const bool every = (diag_ncycle > 0 && (pmesh->ncycle % diag_ncycle == 0));
  if (global_variable::my_rank == 0 && (was != tde_bhdeb_active || every)) {
    std::cout << std::setprecision(10) << "tde_bhdeb cycle=" << pmesh->ncycle << " time=" << tnow
              << " rho_watch_max=" << rmax << " (thr " << tde_deb.bhdeb_rho << ") dMbh_dt=" << rate
              << " (thr " << tde_deb.bhdeb_dmrate << ") t_quiet=" << tde_bhdeb_t_quiet
              << " active=" << (tde_bhdeb_active ? 1 : 0) << " hole_level=" << lev_bh_now
              << ((was != tde_bhdeb_active) ? (tde_bhdeb_active ? " SWITCH ON" : " SWITCH OFF") : "")
              << std::setprecision(6) << std::endl;
  }
  return lev_bh_now;
}

//! amr_bh_debris keys (read only when <problem> amr_bh_debris exists and is true)
void TDEBhDebReadParams(ParameterInput *pin) {
  tde_deb.bhdeb = pin->DoesParameterExist("problem", "amr_bh_debris") &&
                  pin->GetBoolean("problem", "amr_bh_debris");
  if (!tde_deb.bhdeb) return;
  auto rd = [&](const char *k, Real d) {
    return pin->DoesParameterExist("problem", k) ? pin->GetReal("problem", k) : d;
  };
  const Real rho_ref = pin->DoesParameterExist("problem", "amr_rho_ref") ?
                       pin->GetReal("problem", "amr_rho_ref") : pin->GetReal("problem", "rhoc");
  tde_deb.lev_bh_debris = pin->DoesParameterExist("problem", "amr_level_bh_debris") ?
                          pin->GetInteger("problem", "amr_level_bh_debris") : 5;
  tde_deb.bhdeb_rwatch = rd("amr_bh_debris_rwatch", 2.0*tde_ref.rad_bh);
  tde_deb.bhdeb_rho = rd("amr_bh_debris_rho", 1.0e-10*rho_ref);
  tde_deb.bhdeb_dmrate = rd("amr_bh_debris_dmrate", 0.0);
  tde_deb.bhdeb_release = rd("amr_bh_debris_release", 50.0);
}

void TDERefineDebrisImpl(MeshBlockPack *pmbp, bool apply) {
  Mesh *pmesh = pmbp->pmesh;
  auto &refine_flag = pmesh->pmr->refine_flag;
  auto &size = pmbp->pmb->mb_size;
  const int nmb = pmbp->nmb_thispack;
  const int mbs = pmesh->gids_eachrank[global_variable::my_rank];
  const TDEDebrisParams &p = tde_deb;

  HostArray2D<Real> red;
  TDEDebrisBlockWants(pmbp, p, red);

  Real xbh[3] = {0.0, 0.0, 0.0};
  if (pmbp->pcfc != nullptr) { pmbp->pcfc->BHPosition(pmesh->time, xbh); }
  const Real r2_bh = SQR(tde_ref.rad_bh), r2_bh_fine = SQR(tde_ref.rad_bh_fine);
  const Real rho_a = p.core_frac*p.rho_ref;

  // amr_bh_debris (R-306 item 3): the hole level now (amr_level_bh unless debris is near)
  const int lev_bh_now = TDEBhDebLevel(pmbp, xbh, p.diag_ncycle);

  // residence (C-233): the first check cycle at which each block existed, for every block of
  // the mesh (identical on all ranks); a staged restart state is applied first
  if (!tde_deb_rst_state.empty()) TDEDebrisApplyResidence(pmesh);
  // R-301: the fine-step clock (= ncycle when F = 1 throughout)
  if (tde_deb_clock_cycle < 0) {
    tde_deb_clock = pmesh->ncycle;
  } else {
    tde_deb_clock += static_cast<long>(tde_deb.fine_per_cycle)*(pmesh->ncycle - tde_deb_clock_cycle);
  }
  tde_deb_clock_cycle = pmesh->ncycle;
  const int clock_now = static_cast<int>(tde_deb_clock);
  static bool warned_nan = false;
  std::map<std::array<int, 4>, int> seen_now;
  for (int g = 0; g < pmesh->nmb_total; ++g) {
    const LogicalLocation &lg = pmesh->lloc_eachmb[g];
    const std::array<int, 4> kg = {lg.lx1, lg.lx2, lg.lx3, lg.level};
    auto ig = tde_deb_first_seen.find(kg);
    seen_now[kg] = (ig == tde_deb_first_seen.end()) ? clock_now : ig->second;
  }

  // wants are clipped to the mesh's max level only when applied; a dry run reports
  // what deeper levels would need (sizing on runs with fewer levels)
  const int maxl = pmesh->max_level - pmesh->root_level;
  const int topl = std::max({maxl, p.lev_core, p.lev_stream, lev_bh_now,
                             (tde_ref.rad_bh_fine > 0.0) ? tde_ref.lev_bh_fine : 0});
  const int cap = apply ? maxl : topl;
  const int nl = topl + 1;
  // diagnostics: [crit][level] blocks whose want_ref was set by crit at that want level,
  // blocks per current level, flags, projected blocks per level (no 2:1 buffers)
  std::vector<Real> d_crit(kDebNCrit*(nl + 1), 0.0), d_lev(nl, 0.0), d_proj(nl, 0.0);
  Real d_flag[3] = {0.0, 0.0, 0.0};   // -1, 0, +1
  Real n_nan = 0.0;
  Real d_bind[3] = {0.0, 0.0, 0.0};   // amr_bind_policy cells: unbound coarsened, zone, beyond

  for (int m = 0; m < nmb; ++m) {
    const LogicalLocation &ll = pmesh->lloc_eachmb[m + mbs];
    const int level = ll.level - pmesh->root_level;
    const std::array<int, 4> key = {ll.lx1, ll.lx2, ll.lx3, ll.level};
    const int residence = clock_now - seen_now[key];   // fine steps (R-301)

    // BH box distance (tde_track's AABB form)
    auto dist2 = [&](const Real px, const Real py, const Real pz) {
      const Real cx = std::fmax(size.h_view(m).x1min, std::fmin(px, size.h_view(m).x1max));
      const Real cy = std::fmax(size.h_view(m).x2min, std::fmin(py, size.h_view(m).x2max));
      const Real cz = std::fmax(size.h_view(m).x3min, std::fmin(pz, size.h_view(m).x3max));
      return SQR(px - cx) + SQR(py - cy) + SQR(pz - cz);
    };
    const Real d2 = dist2(xbh[0], xbh[1], xbh[2]);
    int want_bh = -1;
    if (d2 < r2_bh) want_bh = lev_bh_now;
    if (r2_bh_fine > 0.0 && d2 < r2_bh_fine) want_bh = std::max(want_bh, tde_ref.lev_bh_fine);

    n_nan += red(m, kDebNRed - 1);
    if (p.bind) for (int c = 0; c < 3; ++c) d_bind[c] += red(m, kDebNRed + c);
    const Real bmax = red(m, 0);
    const int core_r = (bmax > rho_a) ? p.lev_core : -1;
    const int core_d = (bmax > p.deref_factor*rho_a) ? p.lev_core : -1;
    const int cand_r[5] = {core_r, static_cast<int>(red(m, 1)), static_cast<int>(red(m, 2)),
                           static_cast<int>(red(m, 3)), want_bh};
    const int cand_d[5] = {core_d, static_cast<int>(red(m, 4)), static_cast<int>(red(m, 5)),
                           static_cast<int>(red(m, 6)), want_bh};
    int want_r = -1, want_d = -1, crit = kDebNone;
    for (int c = 0; c < 5; ++c) {
      if (cand_r[c] > want_r) { want_r = cand_r[c]; crit = c; }
      want_d = std::max(want_d, cand_d[c]);
    }
    want_r = std::min(want_r, cap);
    want_d = std::min(want_d, cap);

    int flag;
    if (level < want_r) {
      flag = 1;
    } else if (level > want_d && residence >= p.min_residence) {
      flag = -1;
    } else {
      flag = 0;
    }
    if (apply) refine_flag.h_view(m + mbs) = flag;

    d_flag[flag + 1] += 1.0;
    d_lev[level] += 1.0;
    d_crit[crit*(nl + 1) + ((want_r >= 0) ? want_r : nl)] += 1.0;
    if (want_r > level) {
      d_proj[want_r] += std::pow(8.0, want_r - level);
    } else {
      const int keep = std::max(want_d, 0);
      const int lt = (level > keep) ? keep : level;
      d_proj[lt] += std::pow(8.0, -(level - lt));
    }
  }
  tde_deb_first_seen.swap(seen_now);

  if (apply) {
    refine_flag.template modify<HostMemSpace>();
    refine_flag.template sync<DevExeSpace>();
  }

#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &n_nan, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  if (n_nan > 0.0 && !warned_nan && global_variable::my_rank == 0) {
    std::cout << "### WARNING tde_debris: " << n_nan << " non-finite density cells skipped "
              << "by the refinement criterion (warned once)" << std::endl;
    warned_nan = true;
  }

  if (p.diag_ncycle > 0 && (pmesh->ncycle % p.diag_ncycle == 0)) {
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, d_crit.data(), d_crit.size(), MPI_ATHENA_REAL, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, d_lev.data(), nl, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, d_proj.data(), nl, MPI_ATHENA_REAL, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, d_flag, 3, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    if (p.bind) {
      MPI_Allreduce(MPI_IN_PLACE, d_bind, 3, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    }
#endif
    if (global_variable::my_rank == 0) {
      static const char *cn[kDebNCrit] = {"core", "ladder", "width", "jeans", "bh", "none"};
      std::ostringstream os;
      os << "tde_debris" << (apply ? "" : " [dryrun]") << " cycle=" << pmesh->ncycle
         << " time=" << std::setprecision(8) << pmesh->time << std::setprecision(6)
         << " blocks/level:";
      for (int l = 0; l < nl; ++l) os << " " << static_cast<long>(d_lev[l]);
      os << " | flags -1/0/+1: " << static_cast<long>(d_flag[0]) << "/"
         << static_cast<long>(d_flag[1]) << "/" << static_cast<long>(d_flag[2])
         << " | projected/level:";
      for (int l = 0; l < nl; ++l) os << " " << static_cast<long>(d_proj[l] + 0.5);
      os << " | want_ref set by (crit: per want level 0.." << topl << ", none):";
      for (int c = 0; c < kDebNCrit; ++c) {
        os << " " << cn[c] << "[";
        for (int l = 0; l <= nl; ++l) {
          os << static_cast<long>(d_crit[c*(nl + 1) + l]) << (l < nl ? "," : "]");
        }
      }
      if (p.bind) {
        os << " | bind cells unbound-coarse/zone/beyond: " << static_cast<long>(d_bind[0])
           << "/" << static_cast<long>(d_bind[1]) << "/" << static_cast<long>(d_bind[2]);
      }
      std::cout << os.str() << std::endl;
    }
  }
}

}  // namespace

//! \fn void TDEDebrisSaveResidence(Mesh *pm, ParameterInput *pin)
//! \brief restart writer hook (C-233): <problem> amr_residence_state = "v1 ncycle nmb_total
//! min_residence hash;" + one "lx1,lx2,lx3,level,c0;" per block that matters: resident fewer
//! than min_residence cycles (c0), or created by this cycle's regrid, after the check (c0 = -1).
//! Every other block is resident >= min_residence. Identical on all ranks.
//! R-301: with F > 1 (LTS) the clock differs from ncycle and the string is "v2 ncycle clock
//! nmb_total min_residence hash;" with c0 on the clock; a v1 string is read as clock = ncycle.
void TDEBhDebSave(Mesh *pm, ParameterInput *pin);
void TDEBhDebStage(ParameterInput *pin, bool restart);
void TDEDebrisSaveResidence(Mesh *pm, ParameterInput *pin) {
  std::ostringstream os;
  // the clock now (it advances at the checks; between checks it is the last check's value
  // plus F per cycle since). With F = 1 it is ncycle and the v1 string is C-233's byte for byte.
  const long clk = (tde_deb_clock_cycle < 0) ? pm->ncycle :
                   tde_deb_clock + static_cast<long>(tde_deb.fine_per_cycle)*
                                   (pm->ncycle - tde_deb_clock_cycle);
  if (clk == pm->ncycle) {
    os << "v1 " << pm->ncycle << " " << pm->nmb_total << " " << tde_deb.min_residence << " "
       << std::hex << TDEDebrisTreeHash(pm) << std::dec << ";";
  } else {
    os << "v2 " << pm->ncycle << " " << clk << " " << pm->nmb_total << " "
       << tde_deb.min_residence << " " << std::hex << TDEDebrisTreeHash(pm) << std::dec << ";";
  }
  long nlist = 0;
  for (int g = 0; g < pm->nmb_total; ++g) {
    const LogicalLocation &ll = pm->lloc_eachmb[g];
    const std::array<int, 4> key = {ll.lx1, ll.lx2, ll.lx3, ll.level};
    auto it = tde_deb_first_seen.find(key);
    int c0;
    if (it == tde_deb_first_seen.end()) {
      c0 = -1;
    } else if (clk - it->second < tde_deb.min_residence) {
      c0 = it->second;
    } else {
      continue;
    }
    os << ll.lx1 << "," << ll.lx2 << "," << ll.lx3 << "," << ll.level << "," << c0 << ";";
    ++nlist;
  }
  if (os.str().size() > 512*1024 && global_variable::my_rank == 0) {
    std::cout << "### WARNING tde_debris: amr_residence_state is " << os.str().size()
              << " bytes (" << nlist << " blocks); the parameter copy is read up to 1 MB"
              << std::endl;
  }
  pin->SetString("problem", "amr_residence_state", os.str());
  TDEBhDebSave(pm, pin);
}

//! amr_bh_debris restart state (written only when on): "active t_quiet mbh_last t_last"
void TDEBhDebSave(Mesh *pm, ParameterInput *pin) {
  if (!tde_deb.bhdeb) return;
  std::ostringstream ob;
  ob << std::setprecision(17) << (tde_bhdeb_active ? 1 : 0) << " " << tde_bhdeb_t_quiet << " "
     << tde_bhdeb_mbh_last << " " << tde_bhdeb_t_last;
  pin->SetString("problem", "amr_bh_debris_state", ob.str());
}

//! tde_track's restart hook (set only when amr_bh_debris or amr_abs_cut is on)
void TDETrackRstSave(Mesh *pm, ParameterInput *pin) {
  TDEBhDebSave(pm, pin);
  TDEAbsCutSave(pin);
}

//! \fn void TDEDebrisStageResidence(ParameterInput *pin, bool restart)
//! \brief at a restart, stage the saved residence for the first check (C-233)
void TDEDebrisStageResidence(ParameterInput *pin, bool restart) {
  tde_deb_rst_state.clear();
  if (restart && pin->DoesParameterExist("problem", "amr_residence_state")) {
    tde_deb_rst_state = pin->GetString("problem", "amr_residence_state");
    if (tde_deb_rst_state.empty()) tde_deb_rst_state = " ";   // unreadable -> warning
  }
  TDEBhDebStage(pin, restart);
}

void TDEBhDebStage(ParameterInput *pin, bool restart) {
  tde_bhdeb_rst_state.clear();
  if (restart && tde_deb.bhdeb && pin->DoesParameterExist("problem", "amr_bh_debris_state")) {
    tde_bhdeb_rst_state = pin->GetString("problem", "amr_bh_debris_state");
  }
}

void TDERefineDebris(MeshBlockPack *pmbp) {
  if (tde_deb.dryrun) {
    TDERefineTracker(pmbp);              // the mesh follows tde_track
    TDERefineDebrisImpl(pmbp, false);    // log only
  } else {
    TDERefineDebrisImpl(pmbp, true);
  }
}

#endif  // PGEN_DYN_GRMHD_TDE_DEBRIS_REFINE_HPP_
