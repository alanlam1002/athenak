#ifndef PGEN_DYN_GRMHD_TDE_THICK_REFINE_HPP_
#define PGEN_DYN_GRMHD_TDE_THICK_REFINE_HPP_
//========================================================================================
// amr_thick (R-321; athenak_tde_project code/notes/THICKNESS_REFINEMENT.md sections 2, 4, 5;
// emulated by code/results/r321/r321_emulate.py block_stats / req_level / variant 'cal'):
// per-block layer-thickness refinement for tde_track (TDERefineTracker). Supersedes the R-317
// global box (wip/thick c6c5aed9). Read only when <problem> amr_thick exists; off (absent or
// false): no keys read or added, no kernels, no MPI, the tracker unchanged. Included only by
// dyngr_tov.cpp, after tde_debris_refine.hpp (TDEDebrisTreeHash).
//
// Keys (<problem>): amr_thick (false), amr_thick_mode = calibrated | gate, amr_thick_gate (0.05,
// in rho_c0 = amr_thick_rhoc0, default <problem> rhoc), amr_thick_ncells N_w (8), amr_thick_cal
// (0.62), amr_thick_cap (1: levels above base), amr_thick_hold (1.0), amr_thick_tend (1e30),
// amr_thick_max_blocks (0: off). base = amr_level_debris_fine if on, else amr_level_debris;
// top = base + cap. Levels are physical (logical level - root_level), as in the tracker.
//
// At every tracker check (collective: every rank calls TDEThickUpdate):
//  1. own want, per local block with rho_blk,max > gate rho_c0 ("gated") and t <= tend:
//     calibrated: the moments of the half-max set (tde_thick_estimator.hpp, exact int64 sums
//     on the device) -> sigma_min, e_min; contained (the set touches both faces along
//     argmax|e_min|) -> none; one face -> sigma doubled (mirror); FWHM = 2.35 sigma/cal;
//     req = min(top, ceil(log2(dx_root N_w/FWHM))); own = req if req > base.
//     gate: own = top.
//  2. buffer: for every block B with own want W_B (any rank), region_B = the level-(W_B - 1)
//     lattice block(s) holding B dilated by one level-(W_B - 1) block (integer logical
//     coordinates, MPI_Allgatherv); every block overlapping region_B with positive volume
//     wants >= W_B. total = max(own, buffer).
//  3. hold: t_last(block) = the latest check time at which total >= level > base (a global map
//     keyed by (lx1, lx2, lx3, logical level), identical on all ranks: the keys updated at a
//     check are gathered); a block with total > level also stamps its 8 children (inherited
//     t_last). effective = max(total, level) while t - t_last < hold, else total.
//  4. guard: n_total = #blocks with level > base and effective >= level (exact integer sum);
//     > amr_thick_max_blocks (> 0) -> the criterion is off for good (restart state).
// The tracker takes want = max(want, effective); its logic, the 2:1 cascade, etc. unchanged.
// Log (rank 0): "TDE_THICK ..." when a count changes, and at least every 100 cycles.
// Restart: <problem> amr_thick_state = "v1 ncycle nmb_total hash off;" + "lx1,lx2,lx3,level,
// t_last;" per held block (a key no deck sets), restored at the first check after a restart.
//========================================================================================
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "tde_thick_estimator.hpp"

namespace {
struct TDEThickParams {
  bool on = false;
  bool gate_mode = false;   // amr_thick_mode = gate
  Real gate = 0.05, rhoc0 = -1.0, ncells = 8.0, cal = 0.62, hold = 1.0, tend = 1.0e30;
  int cap = 1;
  int64_t max_blocks = 0;
};
TDEThickParams tde_thk;
bool tde_thk_off = false;                            // the max-blocks guard tripped
std::map<std::array<int, 4>, Real> tde_thk_tlast;    // global; entries within the hold only
std::vector<int> tde_thk_eff;                        // per local block: the effective want
std::string tde_thk_rst_state;                       // a restart's state, for the first check
int64_t tde_thk_log_last[7] = {-1, -1, -1, -1, -1, -1, -1};
int tde_thk_log_cycle = std::numeric_limits<int>::min();

void TDEThickReadParams(ParameterInput *pin) {
  tde_thk.on = pin->DoesParameterExist("problem", "amr_thick") &&
               pin->GetBoolean("problem", "amr_thick");
  if (!tde_thk.on) return;
  auto has = [&](const char *k) { return pin->DoesParameterExist("problem", k); };
  auto rd = [&](const char *k, Real d) { return has(k) ? pin->GetReal("problem", k) : d; };
  const std::string mode = has("amr_thick_mode") ? pin->GetString("problem", "amr_thick_mode")
                                                 : std::string("calibrated");
  tde_thk.gate = rd("amr_thick_gate", 0.05);
  tde_thk.ncells = rd("amr_thick_ncells", 8.0);
  tde_thk.cal = rd("amr_thick_cal", 0.62);
  tde_thk.hold = rd("amr_thick_hold", 1.0);
  tde_thk.tend = rd("amr_thick_tend", 1.0e30);
  tde_thk.cap = has("amr_thick_cap") ? pin->GetInteger("problem", "amr_thick_cap") : 1;
  tde_thk.max_blocks = has("amr_thick_max_blocks") ?
                       pin->GetInteger("problem", "amr_thick_max_blocks") : 0;
  // rho_c0: the TOV central density (<problem> rhoc, required by the TOV solver)
  if (has("amr_thick_rhoc0")) {
    tde_thk.rhoc0 = pin->GetReal("problem", "amr_thick_rhoc0");
  } else if (has("rhoc")) {
    tde_thk.rhoc0 = pin->GetReal("problem", "rhoc");
  }
  tde_thk.gate_mode = (mode == "gate");
  const int nx3 = pin->GetInteger("mesh", "nx3");
  if ((mode != "calibrated" && mode != "gate") || !(tde_thk.rhoc0 > 0.0) ||
      !(tde_thk.gate >= 0.0) || !(tde_thk.ncells > 0.0) || !(tde_thk.cal > 0.0) ||
      tde_thk.cap < 0 || !(tde_thk.hold >= 0.0) || tde_thk.max_blocks < 0 || nx3 < 2) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "amr_thick needs a 3D mesh, amr_thick_mode = calibrated | gate, rho_c0 > 0 "
              << "(amr_thick_rhoc0, else <problem> rhoc), amr_thick_gate >= 0, _ncells > 0, "
              << "_cal > 0, _cap >= 0, _hold >= 0, _max_blocks >= 0" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (global_variable::my_rank == 0) {
    std::ostringstream os;   // own stream: std::cout's format state is left untouched
    os << std::setprecision(6) << "tde_thick (R-321 per-block): mode=" << mode
       << " gate=" << tde_thk.gate << " rho_c0=" << tde_thk.rhoc0 << " N_w="
       << tde_thk.ncells << " cal=" << tde_thk.cal << " cap=+" << tde_thk.cap
       << " hold=" << tde_thk.hold << " tend=" << tde_thk.tend << " max_blocks="
       << tde_thk.max_blocks;
    std::cout << os.str() << std::endl;
  }
}

//! restart writer (via TDETrackRstSaveAll): the held blocks' t_last and the off flag
void TDEThickSave(Mesh *pm, ParameterInput *pin) {
  if (!tde_thk.on) return;
  std::ostringstream os;
  os << "v1 " << pm->ncycle << " " << pm->nmb_total << " " << std::hex << TDEDebrisTreeHash(pm)
     << std::dec << " " << (tde_thk_off ? 1 : 0) << ";";
  os << std::setprecision(17);
  long n = 0;
  for (const auto &e : tde_thk_tlast) {
    if (!(pm->time - e.second < tde_thk.hold)) continue;
    os << e.first[0] << "," << e.first[1] << "," << e.first[2] << "," << e.first[3] << ","
       << e.second << ";";
    ++n;
  }
  if (os.str().size() > 512*1024 && global_variable::my_rank == 0) {
    std::cout << "### WARNING tde_thick: amr_thick_state is " << os.str().size() << " bytes ("
              << n << " blocks); the parameter copy is read up to 1 MB" << std::endl;
  }
  pin->SetString("problem", "amr_thick_state", os.str());
}

void TDEThickStage(ParameterInput *pin, bool restart) {
  tde_thk_rst_state.clear();
  if (restart && tde_thk.on && pin->DoesParameterExist("problem", "amr_thick_state")) {
    tde_thk_rst_state = pin->GetString("problem", "amr_thick_state");
    if (tde_thk_rst_state.empty()) tde_thk_rst_state = " ";   // unreadable -> warning
  }
}

//! the staged restart state -> tde_thk_tlast, tde_thk_off (first check after the restart)
void TDEThickApplyState(const Mesh *pm) {
  std::stringstream ss(tde_thk_rst_state);
  tde_thk_rst_state.clear();
  std::string tok;
  std::getline(ss, tok, ';');
  long ncyc = -1, nmb = -1;
  unsigned long long hash = 0;
  int off = 0;
  if (std::sscanf(tok.c_str(), "v1 %ld %ld %llx %d", &ncyc, &nmb, &hash, &off) != 4) {
    if (global_variable::my_rank == 0)
      std::cout << "### WARNING tde_thick: amr_thick_state unreadable; no hold restored (not "
                << "bitwise continuous)" << std::endl;
    return;
  }
  // t_last is keyed by the block's location, so it is meaningful on any tree; a mismatch means
  // the mesh is not the one saved (an embed or a changed deck): warn, restore by location
  if (nmb != pm->nmb_total || hash != TDEDebrisTreeHash(pm)) {
    if (global_variable::my_rank == 0)
      std::cout << "### WARNING tde_thick: amr_thick_state was saved for another block list ("
                << nmb << " blocks vs " << pm->nmb_total << "); the holds are restored by "
                << "location (not bitwise continuous)" << std::endl;
  }
  tde_thk_tlast.clear();
  while (std::getline(ss, tok, ';')) {
    int k[4];
    double tl;
    if (std::sscanf(tok.c_str(), "%d,%d,%d,%d,%lf", &k[0], &k[1], &k[2], &k[3], &tl) == 5)
      tde_thk_tlast[{k[0], k[1], k[2], k[3]}] = tl;
  }
  tde_thk_off = (off != 0);
  if (global_variable::my_rank == 0)
    std::cout << "tde_thick: state restored from cycle " << ncyc << ": " << tde_thk_tlast.size()
              << " held blocks, off=" << off << std::endl;
}

//! the per-check update (collective). bmax: the tracker's per-block rho max (device, host).
template <class HV>
void TDEThickUpdate(Mesh *pm, const int base, const DvceArray1D<Real> &bmax, const HV &bmax_h) {
  if (!tde_thk.on) return;
  MeshBlockPack *pmbp = pm->pmb_pack;
  const int nmb = pmbp->nmb_thispack;
  const int mbs = pm->gids_eachrank[global_variable::my_rank];
  tde_thk_eff.assign(nmb, -1);
  if (!tde_thk_rst_state.empty()) TDEThickApplyState(pm);
  if (tde_thk_off) return;

  const Real t = pm->time;
  const int top = base + tde_thk.cap;
  const Real gcut = tde_thk.gate*tde_thk.rhoc0;
  const Real dx0 = pm->mesh_size.dx1;
  const int root = pm->root_level;
  const bool active = (t <= tde_thk.tend);
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nxa[3] = {nx1, nx2, nx3};

  std::vector<char> gated(nmb, 0);
  bool any_gated = false;
  for (int m = 0; m < nmb; ++m) {
    gated[m] = (std::isfinite(bmax_h(m)) && bmax_h(m) > gcut) ? 1 : 0;
    any_gated = any_gated || gated[m];
  }

  // 1. per-block moments of the half-max set (exact int64 sums), only for gated blocks
  std::vector<int64_t> acc_v;
  const bool moments = active && !tde_thk.gate_mode && any_gated && top > base;
  if (moments) {
    const int B = tdethick::ScaleBits(nx1, nx2, nx3);
    if (B < 20) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "amr_thick: MeshBlocks too large for the int64 moment sums" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    const Real scale = std::ldexp(1.0, B);
    DvceArray2D<int64_t> acc("tde_thick_acc", nmb, tdethick::kNAcc);
    auto &w0_ = pmbp->pmhd->w0;
    const DvceArray1D<Real> bm = bmax;
    const int nkj = nx3*nx2;
    Kokkos::parallel_for("TDEThickInit", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb),
    KOKKOS_LAMBDA(const int m) {
      for (int a = 0; a < 3; ++a) { acc(m, 10 + a) = 1 << 30; acc(m, 13 + a) = -1; }
    });
    Kokkos::parallel_for("TDEThickMoments", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkj),
    KOKKOS_LAMBDA(const int r) {
      const int m = r/nkj;
      const int kk = (r - m*nkj)/nx2;
      const int jj = r - m*nkj - kk*nx2;
      const Real bmx = bm(m);
      if (!(bmx > gcut) || !Kokkos::isfinite(bmx)) return;
      const Real half = 0.5*bmx;
      int64_t s[tdethick::kNSum];
      for (int n = 0; n < tdethick::kNSum; ++n) s[n] = 0;
      int imn = nx1, imx = -1;
      for (int ii = 0; ii < nx1; ++ii) {
        const Real rho = w0_(m, IDN, kk + ks, jj + js, ii + is);
        if (!(rho > half)) continue;
        tdethick::AddCell(s, tdethick::Quant(rho, bmx, scale), ii, jj, kk);
        imn = (ii < imn) ? ii : imn;
        imx = ii;
      }
      if (imx < 0) return;
      for (int n = 0; n < tdethick::kNSum; ++n) Kokkos::atomic_add(&acc(m, n), s[n]);
      Kokkos::atomic_min(&acc(m, 10), static_cast<int64_t>(imn));
      Kokkos::atomic_min(&acc(m, 11), static_cast<int64_t>(jj));
      Kokkos::atomic_min(&acc(m, 12), static_cast<int64_t>(kk));
      Kokkos::atomic_max(&acc(m, 13), static_cast<int64_t>(imx));
      Kokkos::atomic_max(&acc(m, 14), static_cast<int64_t>(jj));
      Kokkos::atomic_max(&acc(m, 15), static_cast<int64_t>(kk));
    });
    auto acc_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), acc);
    acc_v.resize(static_cast<std::size_t>(nmb)*tdethick::kNAcc);
    for (int m = 0; m < nmb; ++m) for (int n = 0; n < tdethick::kNAcc; ++n) {
      acc_v[static_cast<std::size_t>(m)*tdethick::kNAcc + n] = acc_h(m, n);
    }
  }

  // own wants and the buffer regions: {W, lo1, lo2, lo3, hi1, hi2, hi3} at logical level
  // root + W - 1 (hi exclusive)
  std::vector<int> own(nmb, -1);
  std::vector<int64_t> mine;
  int64_t n_gated = 0, n_own = 0;
  for (int m = 0; m < nmb; ++m) {
    if (!gated[m]) continue;
    ++n_gated;
    if (!active || top <= base) continue;
    int w = -1;
    if (tde_thk.gate_mode) {
      w = top;
    } else {
      const int64_t *a = acc_v.data() + static_cast<std::size_t>(m)*tdethick::kNAcc;
      const auto &sz = pmbp->pmb->mb_size.h_view(m);
      const double dx[3] = {sz.dx1, sz.dx2, sz.dx3};
      tdethick::Est e;
      tdethick::Estimate(a, nxa, dx, tde_thk.cal, e);
      if (!e.ok || e.spans) continue;
      w = tdethick::ReqLevel(e.fwhm, dx0, tde_thk.ncells, top);
    }
    if (w <= base) continue;
    own[m] = w;
    ++n_own;
    const LogicalLocation &ll = pm->lloc_eachmb[m + mbs];
    const int lr = root + w - 1;
    const int64_t lx[3] = {ll.lx1, ll.lx2, ll.lx3};
    int64_t v[7] = {w, 0, 0, 0, 0, 0, 0};
    for (int a = 0; a < 3; ++a) {
      int64_t lo, hi;
      if (ll.level <= lr) {
        lo = lx[a] << (lr - ll.level); hi = (lx[a] + 1) << (lr - ll.level);
      } else {
        lo = lx[a] >> (ll.level - lr); hi = lo + 1;
      }
      v[1 + a] = lo - 1; v[4 + a] = hi + 1;
    }
    mine.insert(mine.end(), v, v + 7);
  }
  std::vector<int64_t> reg;
#if MPI_PARALLEL_ENABLED
  {
    int nloc = static_cast<int>(mine.size());
    std::vector<int> counts(global_variable::nranks), displs(global_variable::nranks, 0);
    MPI_Allgather(&nloc, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for (int r = 1; r < global_variable::nranks; ++r) displs[r] = displs[r-1] + counts[r-1];
    const int ntot = displs.back() + counts.back();
    if (ntot > 0) {
      reg.resize(ntot);
      MPI_Allgatherv(mine.data(), nloc, MPI_INT64_T, reg.data(), counts.data(), displs.data(),
                     MPI_INT64_T, MPI_COMM_WORLD);
    }
  }
#else
  reg = mine;
#endif

  // 2. buffer and total wants; 3. the hold keys of this check
  std::vector<int> total(nmb, -1), buf(nmb, -1);
  std::vector<int> keys;
  for (int m = 0; m < nmb; ++m) {
    const LogicalLocation &ll = pm->lloc_eachmb[m + mbs];
    const int64_t lx[3] = {ll.lx1, ll.lx2, ll.lx3};
    for (std::size_t r = 0; r + 7 <= reg.size(); r += 7) {
      const int w = static_cast<int>(reg[r]);
      if (w <= buf[m]) continue;
      const int lr = root + w - 1;
      const int f = std::max(lr, ll.level);
      const int sb = f - ll.level, sr = f - lr;
      bool ov = true;
      for (int a = 0; a < 3 && ov; ++a) {
        const int64_t blo = lx[a] << sb, bhi = (lx[a] + 1) << sb;
        const int64_t rlo = reg[r + 1 + a]*(static_cast<int64_t>(1) << sr);
        const int64_t rhi = reg[r + 4 + a]*(static_cast<int64_t>(1) << sr);
        ov = (blo < rhi) && (rlo < bhi);
      }
      if (ov) buf[m] = w;
    }
    total[m] = std::max(own[m], buf[m]);
    const int level = ll.level - root;
    if (level > base && total[m] >= level) {
      keys.insert(keys.end(), {ll.lx1, ll.lx2, ll.lx3, ll.level});
    }
    // a raise: the 8 children inherit this check's t_last (held from creation, so a child
    // whose own estimate differs from the parent's cannot derefine and flip-flop)
    if (total[m] > level && level + 1 > base) {
      for (int c = 0; c < 8; ++c) {
        keys.insert(keys.end(), {2*ll.lx1 + (c & 1), 2*ll.lx2 + ((c >> 1) & 1),
                                 2*ll.lx3 + ((c >> 2) & 1), ll.level + 1});
      }
    }
  }
  std::vector<int> allkeys;
#if MPI_PARALLEL_ENABLED
  {
    int nloc = static_cast<int>(keys.size());
    std::vector<int> counts(global_variable::nranks), displs(global_variable::nranks, 0);
    MPI_Allgather(&nloc, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for (int r = 1; r < global_variable::nranks; ++r) displs[r] = displs[r-1] + counts[r-1];
    const int ntot = displs.back() + counts.back();
    if (ntot > 0) {
      allkeys.resize(ntot);
      MPI_Allgatherv(keys.data(), nloc, MPI_INT, allkeys.data(), counts.data(), displs.data(),
                     MPI_INT, MPI_COMM_WORLD);
    }
  }
#else
  allkeys = keys;
#endif
  for (std::size_t q = 0; q + 4 <= allkeys.size(); q += 4) {
    tde_thk_tlast[{allkeys[q], allkeys[q + 1], allkeys[q + 2], allkeys[q + 3]}] = t;
  }
  for (auto it = tde_thk_tlast.begin(); it != tde_thk_tlast.end();) {
    if (t - it->second < tde_thk.hold) ++it; else it = tde_thk_tlast.erase(it);
  }

  // effective wants and the counts
  int64_t cnt[6] = {n_gated, n_own, 0, 0, 0, 0};   // + buffer, held, total, raise
  for (int m = 0; m < nmb; ++m) {
    const LogicalLocation &ll = pm->lloc_eachmb[m + mbs];
    const int level = ll.level - root;
    int eff = total[m];
    if (level > base) {
      auto it = tde_thk_tlast.find({ll.lx1, ll.lx2, ll.lx3, ll.level});
      if (it != tde_thk_tlast.end() && t - it->second < tde_thk.hold) eff = std::max(eff, level);
    }
    tde_thk_eff[m] = eff;
    if (buf[m] > own[m]) ++cnt[2];
    if (eff > total[m]) ++cnt[3];
    if (level > base && eff >= level) ++cnt[4];
    if (eff > level) ++cnt[5];
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, cnt, 6, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
  bool tripped = false;
  if (tde_thk.max_blocks > 0 && cnt[4] > tde_thk.max_blocks) {
    tripped = true;
    tde_thk_off = true;
    tde_thk_tlast.clear();
    tde_thk_eff.assign(nmb, -1);
    if (global_variable::my_rank == 0) {
      std::cout << "### WARNING tde_thick: " << cnt[4] << " blocks above base held or wanted > "
                << "amr_thick_max_blocks = " << tde_thk.max_blocks << " at cycle " << pm->ncycle
                << " t=" << t << ": the criterion is OFF for the rest of the run" << std::endl;
    }
  }
  int maxlev = 0;
  for (int g = 0; g < pm->nmb_total; ++g) maxlev = std::max(maxlev, pm->lloc_eachmb[g].level);
  maxlev -= root;
  bool changed = tripped || (pm->ncycle - tde_thk_log_cycle >= 100);
  for (int q = 0; q < 6; ++q) changed = changed || (cnt[q] != tde_thk_log_last[q]);
  changed = changed || (maxlev != tde_thk_log_last[6]);
  if (changed) {
    for (int q = 0; q < 6; ++q) tde_thk_log_last[q] = cnt[q];
    tde_thk_log_last[6] = maxlev;
    tde_thk_log_cycle = pm->ncycle;
    if (global_variable::my_rank == 0) {
      std::ostringstream os;
      os << "TDE_THICK t=" << std::setprecision(10) << t << " cycle=" << pm->ncycle
         << " gated=" << cnt[0] << " own=" << cnt[1] << " buffer=" << cnt[2] << " held="
         << cnt[3] << " total=" << cnt[4] << " raise=" << cnt[5] << " maxlev=" << maxlev
         << " base=" << base << " off=" << (tde_thk_off ? 1 : 0);
      std::cout << os.str() << std::endl;
    }
  }
}

//! the level local block m wants from amr_thick (-1: none)
int TDEThickWant(const int m) {
  return (m >= 0 && m < static_cast<int>(tde_thk_eff.size())) ? tde_thk_eff[m] : -1;
}
}  // namespace
#endif  // PGEN_DYN_GRMHD_TDE_THICK_REFINE_HPP_
